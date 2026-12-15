/* Standalone LP64 OpenBLAS interposer. Each symbol has its own cached
 * target because SciPy and unprefixed functions can come from different
 * images. A two-level build instead binds directly to one linked provider. */
#include "ozaki_interpose_common.h"

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#endif

#ifndef OZAKI_OPENBLAS_TWOLEVEL_INTERPOSE
static pthread_mutex_t g_ob_mu = PTHREAD_MUTEX_INITIALIZER;

static void oz_ob_lock(void) { pthread_mutex_lock(&g_ob_mu); }
static void oz_ob_unlock(void) { pthread_mutex_unlock(&g_ob_mu); }

__attribute__((constructor))
static void oz_ob_ctor(void) {
    (void)pthread_atfork(oz_ob_lock, oz_ob_unlock, oz_ob_unlock);
}

typedef struct {
    const char *name;
    const void *wrapper;
    Dl_info self;
} oz_ob_lookup;

static int oz_ob_system_path(const char *path) {
    return !strncmp(path, "/System/Library/", 16) || !strncmp(path, "/usr/lib/", 9);
}

/* Never loop back into an Ozaki wrapper or conflate the two interposers. */
static int oz_ob_skip_image(const oz_ob_lookup *lookup, const char *path, const void *base) {
    if (!path || !*path || (base && base == lookup->self.dli_fbase)) return 1;
    if (lookup->self.dli_fname && !strcmp(path, lookup->self.dli_fname)) return 1;
    const char *name = oz_path_basename(path);
    return oz_contains_icase(name, "libmetal_ozaki") || oz_contains_icase(name, "libozaki") ||
           oz_openblas_name_is_ilp64(path) || oz_contains_icase(path, "Accelerate.framework") ||
           oz_contains_icase(path, "vecLib.framework") || oz_contains_icase(name, "Accelerate") ||
           (oz_ob_system_path(path) && oz_contains_icase(name, "libblas"));
}

/* A lookup can resolve through a dependency. Check and retain the actual
 * owner before publishing a function pointer, including for RTLD_NEXT. */
static void *oz_ob_pin_target(const oz_ob_lookup *lookup, void *sym) {
    Dl_info owner = {0};
    if (!sym || sym == lookup->wrapper || !dladdr(sym, &owner) ||
        oz_ob_skip_image(lookup, owner.dli_fname, owner.dli_fbase)) return NULL;
    void *h = dlopen(owner.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return NULL;
    if (oz_openblas_is_ilp64(h)) {
        dlclose(h);
        return NULL;
    }
    return sym;
}

static void *oz_ob_from_handle(const oz_ob_lookup *lookup, void *h) {
    if (!h) return NULL;
    void *target = oz_ob_pin_target(lookup, dlsym(h, lookup->name));
    dlclose(h); /* oz_ob_pin_target kept one reference on success. */
    return target;
}

static void *oz_ob_find(const oz_ob_lookup *lookup) {
    void *target = oz_ob_pin_target(lookup, dlsym(RTLD_NEXT, lookup->name));
    if (target) return target;

#ifdef __APPLE__
    /* RTLD_LOCAL providers may be invisible to RTLD_NEXT. Search loaded
     * OpenBLAS images before trying other non-system libraries. */
    uint32_t count = _dyld_image_count();
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < count; ++i) {
            const char *path = _dyld_get_image_name(i);
            const struct mach_header *hdr = _dyld_get_image_header(i);
            if (!hdr || hdr->filetype == MH_EXECUTE || oz_ob_skip_image(lookup, path, hdr)) continue;
            int openblas = oz_contains_icase(path, "openblas");
            if (pass == 0 ? !openblas : openblas || oz_ob_system_path(path)) continue;
            target = oz_ob_from_handle(lookup, dlopen(path, RTLD_LAZY | RTLD_NOLOAD));
            if (target) return target;
        }
    }
#endif

    const char *paths[] = {
        getenv("OZAKI_OPENBLAS_DYLIB"), getenv("OPENBLAS_DYLIB"),
        "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
        "/usr/local/opt/openblas/lib/libopenblas.dylib",
        "@rpath/libopenblas.dylib", "libopenblas.dylib"
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        target = oz_ob_from_handle(lookup, oz_open_lp64(paths[i]));
        if (target) return target;
    }
    return NULL;
}

static void *oz_ob_resolve_next(_Atomic(void *) *slot, const char *name, const void *wrapper) {
    void *target = atomic_load_explicit(slot, memory_order_acquire);
    if (target) return target;
    pthread_mutex_lock(&g_ob_mu);
    target = atomic_load_explicit(slot, memory_order_relaxed);
    if (!target) {
        oz_ob_lookup lookup = {.name = name, .wrapper = wrapper};
        dladdr((const void *)(uintptr_t)&oz_ob_resolve_next, &lookup.self);
        target = oz_ob_find(&lookup);
        if (target) atomic_store_explicit(slot, target, memory_order_release);
    }
    pthread_mutex_unlock(&g_ob_mu);
    return target;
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

/* A separate slot per exported function, initialized only on fallback. */
#define OB_ENTRY(name) __attribute__((visibility("default"))) void name
#define OB_TARGET(name)                                                        \
    static _Atomic(void *) slot;                                               \
    target_fn *real = (target_fn *)(uintptr_t)oz_ob_resolve_next(               \
        &slot, #name, (const void *)(uintptr_t)&name);                          \
    if (!real) oz_ob_fatal_unresolved(#name)
#define OB_BIND(name, ...)

#else

#define OB_ENTRY(name) static void wrap_##name
#define OB_TARGET(name)                                                        \
    extern target_fn original_##name __asm("_" #name);                         \
    target_fn *real = original_##name
#define OB_BIND(name, ...)                                                     \
    extern void original_##name(__VA_ARGS__) __asm("_" #name);                 \
    OZ_DYLD_INTERPOSE(wrap_##name, original_##name)

#endif

#define OB_CBLAS(name, S, T, z)                                               \
    OB_ENTRY(name)(OZ_CBLAS_ARGS(int, S, T)) {                                \
        if (g_ozaki_in_interpose++ || !OZ_TRY_CBLAS(#name, z)) {              \
            typedef void target_fn(OZ_CBLAS_ARGS(int, S, T));                 \
            OB_TARGET(name);                                                   \
            real(OZ_CBLAS_PASS);                                               \
        }                                                                      \
        --g_ozaki_in_interpose;                                                \
    }                                                                          \
    OB_BIND(name, OZ_CBLAS_ARGS(int, S, T))

/* gfortran passes hidden lengths for the two transpose characters. */
#define OB_FORTRAN(name, T, z)                                                \
    OB_ENTRY(name)(OZ_F77_ARGS(const, int, T)) {                               \
        if (g_ozaki_in_interpose++ || !OZ_TRY_F77(#name, z)) {                \
            typedef void target_fn(OZ_F77_ARGS(const, int, T), size_t, size_t);\
            OB_TARGET(name);                                                   \
            real(OZ_F77_PASS, 1, 1);                                           \
        }                                                                      \
        --g_ozaki_in_interpose;                                                \
    }                                                                          \
    OB_BIND(name, OZ_F77_ARGS(const, int, T), size_t, size_t)

#if !defined(OZAKI_OPENBLAS_TWOLEVEL_INTERPOSE) || !defined(OZAKI_OPENBLAS_TWOLEVEL_SCIPY)
OB_CBLAS(cblas_dgemm, double, double, 0);
OB_CBLAS(cblas_zgemm, const void *, void, 1);
OB_FORTRAN(dgemm_, double, 0);
OB_FORTRAN(zgemm_, void, 1);
#endif

#if !defined(OZAKI_OPENBLAS_TWOLEVEL_INTERPOSE) || defined(OZAKI_OPENBLAS_TWOLEVEL_SCIPY)
OB_CBLAS(scipy_cblas_dgemm, double, double, 0);
OB_CBLAS(scipy_cblas_zgemm, const void *, void, 1);
OB_FORTRAN(scipy_dgemm_, double, 0);
OB_FORTRAN(scipy_zgemm_, void, 1);
#endif
