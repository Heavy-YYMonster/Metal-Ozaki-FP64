#ifndef OZAKI_INTERPOSE_COMMON_H
#define OZAKI_INTERPOSE_COMMON_H

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "../ozaki_blas_layout.h"
#include "../ozaki_matrix_span.h"
#include "../ozaki_openblas.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define OZAKI_IP_DEFAULT_S 16
#define OZAKI_IP_DEFAULT_MIN_FLOPS (2ULL * 512 * 512 * 512)
#define OZAKI_IP_PATH_CAP 4096

/* dyld4 interposes dlsym lookups too. Keep this guard active across lazy
 * initialization, Metal dispatch and fallback to the original BLAS. */
static _Thread_local int g_ozaki_in_interpose;

_Static_assert(sizeof(ozaki_complex64_t) == 16, "complex ABI");
_Static_assert(sizeof(ozaki_metal_zgemm_options_t) == 48, "ZGEMM options ABI");
_Static_assert(sizeof(ozaki_metal_zgemm_info_t) == 192, "ZGEMM info ABI");

/* Use the public signatures without introducing static symbol references. */
typedef struct {
    ozaki_metal_ctx_t *ctx;
    int is_apple10;
    __typeof__(&ozaki_metal_gemm_options_init) gemm_options_init;
    __typeof__(&ozaki_metal_dgemm_blas) dgemm_blas;
    __typeof__(&ozaki_zgemm_options_init) zgemm_options_init;
    __typeof__(&ozaki_metal_zgemm_blas) zgemm_blas;
} ozaki_ip_runtime_t;

typedef struct {
    int enabled;
    int s;
    int has_explicit_s;
    int force_metal;
    int has_explicit_min_flops;
    int verbose;
    uint64_t min_flops;
} ozaki_ip_config_t;

static ozaki_ip_runtime_t g_ozaki_ip_rt;
static _Atomic int g_ozaki_ip_state; /* 0 = uninitialized, 1 = ready, -1 = unavailable */
static pthread_mutex_t g_ozaki_ip_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_ozaki_ip_loader_dir[OZAKI_IP_PATH_CAP];

static void oz_ip_dirname_of(const char *path, char *out, size_t cap) {
    out[0] = '\0';
    if (!path || !*path) return;
    const char *slash = strrchr(path, '/');
    if (!slash) {
        oz_copy_bounded(out, cap, ".");
        return;
    }
    size_t n = slash == path ? 1 : (size_t)(slash - path);
    if (n >= cap) return;
    memcpy(out, path, n);
    out[n] = '\0';
}

static int oz_ip_join(char *path, const char *dir, const char *name) {
    if (!dir || !*dir) return 0;
    int n = snprintf(path, OZAKI_IP_PATH_CAP, "%s/%s", dir, name);
    return n > 0 && n < OZAKI_IP_PATH_CAP;
}

static int oz_ip_use_shaders(const char *dir) {
    char path[OZAKI_IP_PATH_CAP];
    if (!oz_ip_join(path, dir, "ozaki_gemm_mpp.metal") || access(path, R_OK) ||
        !oz_ip_join(path, dir, "../ozaki_metal_shared.h") || access(path, R_OK)) {
        return 0;
    }
    const char *chosen = realpath(dir, path) ? path : dir;
    return setenv("OZAKI_SHADER_DIR", chosen, 1) == 0;
}

static void oz_ip_find_shaders(void) {
    const char *existing = getenv("OZAKI_SHADER_DIR");
    if (existing && *existing) return;
    char metal_dir[OZAKI_IP_PATH_CAP], path[OZAKI_IP_PATH_CAP];
    oz_ip_dirname_of(getenv("OZAKI_METAL_DYLIB"), metal_dir, sizeof(metal_dir));
    const char *roots[] = {metal_dir, g_ozaki_ip_loader_dir, getenv("OZAKI_BUILD_DIR")};
    const char *dirs[] = {"shaders", "../csrc/metal/shaders"};
    for (size_t i = 0; i < sizeof(roots) / sizeof(*roots); ++i) {
        for (size_t j = 0; j < sizeof(dirs) / sizeof(*dirs); ++j) {
            if (oz_ip_join(path, roots[i], dirs[j]) && oz_ip_use_shaders(path)) return;
        }
    }
    if (!oz_ip_use_shaders("wrappers/python/metal_ozaki/_native/shaders"))
        oz_ip_use_shaders("csrc/metal/shaders");
}

static void oz_ip_atfork_prepare(void) { pthread_mutex_lock(&g_ozaki_ip_mu); }
static void oz_ip_atfork_parent(void) { pthread_mutex_unlock(&g_ozaki_ip_mu); }

static void oz_ip_atfork_child(void) {
    /* Never initialize or reuse a Metal context across fork without exec. */
    g_ozaki_ip_rt.ctx = NULL;
    atomic_store_explicit(&g_ozaki_ip_state, -1, memory_order_relaxed);
    pthread_mutex_unlock(&g_ozaki_ip_mu);
}

/* Set the shader path before main, without any dlopen or Metal calls. */
__attribute__((constructor))
static void oz_ip_ctor(void) {
    Dl_info info = {0};
    if (dladdr((const void *)(uintptr_t)&oz_ip_ctor, &info))
        oz_ip_dirname_of(info.dli_fname, g_ozaki_ip_loader_dir, sizeof(g_ozaki_ip_loader_dir));
    oz_ip_find_shaders();
    (void)pthread_atfork(oz_ip_atfork_prepare, oz_ip_atfork_parent, oz_ip_atfork_child);
}

static int oz_ip_env_flag(const char *name, int default_val) {
    const char *v = getenv(name);
    if (!v || !*v) return default_val;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "off") ||
        !strcasecmp(v, "no")) return 0;
    if (!strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "on") ||
        !strcasecmp(v, "yes")) return 1;
    return default_val;
}

static int oz_ip_parse_u64(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0') return 0;
    while (isspace((unsigned char)*s)) s++;
    if (*s == '\0' || *s == '-') return 0;
    if (*s == '+') s++;
    if (!isdigit((unsigned char)*s)) return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || end == s) return 0;
    while (isspace((unsigned char)*end)) end++;
    if (*end != '\0') return 0;
    *out = (uint64_t)val;
    return 1;
}

static int oz_ip_parse_clamped_s(int *out_explicit) {
    if (out_explicit) *out_explicit = 0;
    const char *v = getenv("OZAKI_S");
    if (!v || v[0] == '\0') return OZAKI_IP_DEFAULT_S;
    errno = 0;
    char *end = NULL;
    long val = strtol(v, &end, 10);
    int saved_errno = errno;
    if (!end || end == v) return OZAKI_IP_DEFAULT_S;
    while (isspace((unsigned char)*end)) end++;
    if (*end != '\0') return OZAKI_IP_DEFAULT_S;
    if (out_explicit) *out_explicit = 1;
    if (saved_errno == ERANGE) {
        return (val == LONG_MIN) ? 1 : OZAKI_MAX_MODULI;
    }
    if (val < 1) return 1;
    if (val > OZAKI_MAX_MODULI) return OZAKI_MAX_MODULI;
    return (int)val;
}

static void oz_ip_read_config(ozaki_ip_config_t *cfg) {
    cfg->enabled = oz_ip_env_flag("OZAKI_EMULATE_FP64", 1);
    cfg->has_explicit_s = 0;
    cfg->s = oz_ip_parse_clamped_s(&cfg->has_explicit_s);
    cfg->force_metal = oz_ip_env_flag("OZAKI_FORCE_METAL", 0);
    cfg->verbose = oz_ip_env_flag("OZAKI_VERBOSE", 0);
    cfg->has_explicit_min_flops = 0;
    cfg->min_flops = OZAKI_IP_DEFAULT_MIN_FLOPS;

    const char *min_env = getenv("OZAKI_MIN_FLOPS");
    uint64_t parsed = 0;
    if (min_env && min_env[0] != '\0' && oz_ip_parse_u64(min_env, &parsed)) {
        cfg->has_explicit_min_flops = 1;
        cfg->min_flops = parsed;
    }
}

static void *oz_ip_open(const char *path, char *resolved) {
    if (!path || !*path || strlen(path) >= OZAKI_IP_PATH_CAP) return NULL;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return NULL;
    void *sym = dlsym(h, "ozaki_metal_dgemm_blas");
    if (!sym) {
        dlclose(h);
        return NULL;
    }
    Dl_info info = {0};
    if (dladdr(sym, &info) && info.dli_fname && *info.dli_fname) path = info.dli_fname;
    oz_copy_bounded(resolved, OZAKI_IP_PATH_CAP, path);
    return h;
}

static void *oz_ip_find_metal(char *resolved) {
    void *h = oz_ip_open(getenv("OZAKI_METAL_DYLIB"), resolved);
    if (h) return h;
    const char *loader = g_ozaki_ip_loader_dir;
    const struct { const char *dir, *name; } paths[] = {
        {loader, "libmetal_ozaki.dylib"},
        {getenv("OZAKI_BUILD_DIR"), "libmetal_ozaki.dylib"},
        {loader, "../wrappers/python/metal_ozaki/_native/libmetal_ozaki.dylib"},
        {loader, "../build/libmetal_ozaki.dylib"},
        {"wrappers/python/metal_ozaki/_native", "libmetal_ozaki.dylib"},
        {"build", "libmetal_ozaki.dylib"},
        {"@rpath", "libmetal_ozaki.dylib"}
    };
    char path[OZAKI_IP_PATH_CAP];
    for (size_t i = 0; i < sizeof(paths) / sizeof(*paths); ++i) {
        if (!oz_ip_join(path, paths[i].dir, paths[i].name)) continue;
        h = oz_ip_open(path, resolved);
        if (h) return h;
    }
    return oz_ip_open("libmetal_ozaki.dylib", resolved);
}

static int oz_ip_load(ozaki_ip_runtime_t *rt, int verbose) {
    char path[OZAKI_IP_PATH_CAP];
    void *h = oz_ip_find_metal(path);
    if (!h) {
        if (verbose) fprintf(stderr, "[ozaki-interpose] unable to load libmetal_ozaki.dylib; passing through\n");
        return 0;
    }

    /* Keep h open while its functions and context are in use. */
#define OZ_IP_SYMBOL(fn) ((__typeof__(&fn))dlsym(h, #fn))
    __typeof__(&ozaki_metal_is_available) available = OZ_IP_SYMBOL(ozaki_metal_is_available);
    __typeof__(&ozaki_metal_create) create = OZ_IP_SYMBOL(ozaki_metal_create);
    __typeof__(&ozaki_metal_active_tile) tile = OZ_IP_SYMBOL(ozaki_metal_active_tile);
    __typeof__(&ozaki_metal_max_safe_k_block) safe_k = OZ_IP_SYMBOL(ozaki_metal_max_safe_k_block);
    __typeof__(&ozaki_metal_int8_lowbit_exact_gt24) lowbit = OZ_IP_SYMBOL(ozaki_metal_int8_lowbit_exact_gt24);
    __typeof__(&ozaki_metal_device_name) device_name = OZ_IP_SYMBOL(ozaki_metal_device_name);
    rt->gemm_options_init = OZ_IP_SYMBOL(ozaki_metal_gemm_options_init);
    rt->dgemm_blas = OZ_IP_SYMBOL(ozaki_metal_dgemm_blas);
    rt->zgemm_options_init = OZ_IP_SYMBOL(ozaki_zgemm_options_init);
    rt->zgemm_blas = OZ_IP_SYMBOL(ozaki_metal_zgemm_blas);
#undef OZ_IP_SYMBOL
    if (!available || !create || !tile || !safe_k || !rt->gemm_options_init || !rt->dgemm_blas) {
        if (verbose) fprintf(stderr, "[ozaki-interpose] missing required DGEMM symbols\n");
        return 0;
    }
    if (!available()) {
        if (verbose) fprintf(stderr, "[ozaki-interpose] Metal device unavailable; passing through\n");
        return 0;
    }
    char error[256] = {0};
    rt->ctx = create(OZAKI_METAL_TILE_AUTO, error, sizeof(error));
    if (!rt->ctx) {
        if (verbose) fprintf(stderr, "[ozaki-interpose] ozaki_metal_create failed: %s\n",
                             error[0] ? error : "unknown error");
        return 0;
    }
    int sm = 0, sn = 0, groups = 0;
    tile(rt->ctx, &sm, &sn, &groups);
    rt->is_apple10 = (sm == 128 && sn == 64 && groups == 4) ||
                     safe_k(rt->ctx) > 1024 || (lowbit && lowbit(rt->ctx));
    if (verbose) {
        char name[128] = {0};
        if (device_name) device_name(rt->ctx, name, sizeof(name));
        fprintf(stderr, "[ozaki-interpose] initialized Metal (%s, apple10=%d, zgemm=%d, lib=%s)\n",
                name[0] ? name : "unknown", rt->is_apple10, rt->zgemm_blas != NULL, path);
    }
    return 1;
}

static int oz_ip_ensure_metal_ready(int verbose) {
    int state = atomic_load_explicit(&g_ozaki_ip_state, memory_order_acquire);
    if (state) return state == 1;
    pthread_mutex_lock(&g_ozaki_ip_mu);
    state = atomic_load_explicit(&g_ozaki_ip_state, memory_order_relaxed);
    if (!state) {
        state = oz_ip_load(&g_ozaki_ip_rt, verbose) ? 1 : -1;
        atomic_store_explicit(&g_ozaki_ip_state, state, memory_order_release);
    }
    pthread_mutex_unlock(&g_ozaki_ip_mu);
    return state == 1;
}

static int oz_ip_trans(char ch) {
    switch (ch) {
        case 'N': case 'n': return OZAKI_NO_TRANS;
        case 'T': case 't': return OZAKI_TRANS;
        case 'C': case 'c': return OZAKI_CONJ_TRANS;
        default: return -1;
    }
}

/* Narrow ILP64 only after checking every dimension. Compare physical
 * slices so padding may alias while active output may not. */
static int oz_ip_geometry(
    int order, int ta, int tb, int is_complex,
    int64_t m, int64_t n, int64_t k,
    const void *a, int64_t lda, const void *b, int64_t ldb, const void *c, int64_t ldc) {
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0 || lda <= 0 || ldb <= 0 || ldc <= 0 ||
        m > INT32_MAX || n > INT32_MAX || k > INT32_MAX ||
        lda > INT32_MAX || ldb > INT32_MAX || ldc > INT32_MAX) return 0;

    oz_blas_layout view;
    if (!oz_blas_shape(order, ta, tb, m, n, k, is_complex) ||
        !oz_blas_strides(order, ta, tb, m, n, k, lda, ldb, ldc, true, &view)) return 0;
    size_t sa, sb, sc;
    const size_t elem = is_complex ? sizeof(ozaki_complex64_t) : sizeof(double);
    return ozaki_matrix_span_bytes(view.a.count, view.a.width, lda, elem, &sa) &&
           ozaki_matrix_span_bytes(view.b.count, view.b.width, ldb, elem, &sb) &&
           ozaki_matrix_span_bytes(view.c.count, view.c.width, ldc, elem, &sc) &&
           !ozaki_matrices_overlap_strided(c, view.c.count, view.c.width, ldc, sc,
                                           a, view.a.count, view.a.width, lda, sa, elem) &&
           !ozaki_matrices_overlap_strided(c, view.c.count, view.c.width, ldc, sc,
                                           b, view.b.count, view.b.width, ldb, sb, elem);
}

/* A failed command buffer can leave some active elements of C updated.
 * Preserve beta's input across a retry without reading any padding. */
static void oz_ip_copy_output(void *dst, size_t dst_step, const void *src, size_t src_step,
                              size_t count, size_t bytes) {
    if (dst_step == bytes && src_step == bytes) {
        memcpy(dst, src, count * bytes);
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        memcpy((unsigned char *)dst + i * dst_step, (const unsigned char *)src + i * src_step, bytes);
    }
}

/* Return one only for a completed Metal operation. On zero the wrapper
 * forwards the unmodified arguments to its original LP64 or ILP64 target. */
static int oz_ip_try_gemm(
    const char *symbol, int is_complex, int order, int ta, int tb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha_ptr, const void *a, int64_t lda, const void *b, int64_t ldb,
    const void *beta_ptr, void *c, int64_t ldc) {
    ozaki_ip_config_t cfg;
    oz_ip_read_config(&cfg);
    if (!cfg.enabled || !alpha_ptr || !beta_ptr) return 0;
    if (!is_complex) {
        if (ta == OZAKI_CONJ_TRANS) ta = OZAKI_TRANS;
        if (tb == OZAKI_CONJ_TRANS) tb = OZAKI_TRANS;
    }
    ozaki_complex64_t alpha = {0}, beta = {0};
    size_t size = is_complex ? sizeof(alpha) : sizeof(double);
    memcpy(&alpha, alpha_ptr, size);
    memcpy(&beta, beta_ptr, size);
    const char *reason = NULL;
    if ((alpha.re == 0 && alpha.im == 0) || !isfinite(alpha.re) || !isfinite(alpha.im) ||
        !isfinite(beta.re) || !isfinite(beta.im)) {
        reason = "scalar alpha/beta";
    } else if (!oz_ip_geometry(order, ta, tb, is_complex, m, n, k, a, lda, b, ldb, c, ldc)) {
        reason = "bounds/layout/overlap";
    } else if ((__uint128_t)(is_complex ? 8 : 2) * m * n * k < cfg.min_flops) {
        reason = "below OZAKI_MIN_FLOPS";
    } else if (!oz_ip_ensure_metal_ready(cfg.verbose)) {
        return 0;
    } else if (is_complex && !g_ozaki_ip_rt.zgemm_blas) {
        reason = "ozaki_metal_zgemm_blas not exported";
    } else if (!g_ozaki_ip_rt.is_apple10 && !cfg.force_metal && !cfg.has_explicit_min_flops) {
        reason = "pre-Apple10 GPU (set OZAKI_FORCE_METAL=1 or OZAKI_MIN_FLOPS to enable)";
    }
    if (reason) {
        if (cfg.verbose) fprintf(stderr, "[ozaki-interpose] bypass %s (%lldx%lldx%lld): %s\n",
                                 symbol, (long long)m, (long long)n, (long long)k, reason);
        return 0;
    }

    /* Geometry bounded the padded span, so the tight copy also fits size_t.
     * If its allocation fails, dispatch the original BLAS before any write. */
    const oz_blas_matrix view = oz_blas_view(order, OZAKI_NO_TRANS, (int)m, (int)n, (int)ldc);
    const size_t width = view.width * size, stride = (size_t)ldc * size;
    void *backup = NULL;
    if (beta.re != 0.0 || beta.im != 0.0) {
        backup = malloc(view.count * width);
        if (!backup) return 0;
        oz_ip_copy_output(backup, width, c, stride, view.count, width);
    }

    const ozaki_ip_runtime_t *rt = &g_ozaki_ip_rt;
    int rc, s;
    double ms;
    if (is_complex) {
        ozaki_metal_zgemm_options_t opts = {0};
        if (rt->zgemm_options_init) rt->zgemm_options_init(&opts);
        opts.s = cfg.has_explicit_s ? cfg.s : 0; /* use the 2M or 4M default */
        opts.backend = OZAKI_BACKEND_METAL;
        ozaki_metal_zgemm_info_t info = {0};
        rc = rt->zgemm_blas(rt->ctx, order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                            beta, c, ldc, &opts, &info);
        s = info.actual_s > 0 ? info.actual_s : opts.s;
        ms = info.profile.native_total_ms;
    } else {
        ozaki_metal_gemm_options_t opts;
        rt->gemm_options_init(&opts);
        opts.s = cfg.s;
        opts.backend = OZAKI_BACKEND_METAL;
        opts.scale_backend = opts.encode_backend = OZAKI_METAL_GPU;
        ozaki_metal_gemm_info_t info = {0};
        rc = rt->dgemm_blas(rt->ctx, order, ta, tb, m, n, k, alpha.re, a, lda, b, ldb,
                            beta.re, c, ldc, &opts, &info);
        s = info.actual_s > 0 ? info.actual_s : opts.s;
        ms = info.profile.native_total_ms;
    }
    if (backup) {
        if (rc != 0) oz_ip_copy_output(c, stride, backup, width, view.count, width);
        free(backup);
    }
    if (cfg.verbose) {
        if (rc == 0)
            fprintf(stderr, "[ozaki-interpose] metal %s (%dx%dx%d, s=%d, %.3f ms)\n",
                    symbol, (int)m, (int)n, (int)k, s, ms);
        else
            fprintf(stderr, "[ozaki-interpose] fallback %s (%dx%dx%d): metal returned rc=%d\n",
                    symbol, (int)m, (int)n, (int)k, rc);
    }
    return rc == 0;
}

/* Only the BLAS ABI varies between wrappers. The ABI macros expand to
 * declarations and argument lists, never to the dispatch policy. */
#define OZ_CBLAS_ARGS(I, S, T)                                                 \
    int order, int ta, int tb, I m, I n, I k, S alpha, const T *a, I lda,      \
    const T *b, I ldb, S beta, T *c, I ldc
#define OZ_CBLAS_PASS order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc
#define OZ_F77_ARGS(Q, I, T)                                                   \
    Q char *ta, Q char *tb, Q I *m, Q I *n, Q I *k, Q T *alpha, Q T *a,      \
    Q I *lda, Q T *b, Q I *ldb, Q T *beta, T *c, Q I *ldc
#define OZ_F77_PASS ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc
#define OZ_SCALAR_PTR(x) _Generic((x), double: &(x), const void *: (x))
#define OZ_TRY_CBLAS(symbol, z)                                                \
    oz_ip_try_gemm(symbol, z, order, ta, tb, m, n, k,                           \
                   OZ_SCALAR_PTR(alpha), a, lda, b, ldb,                       \
                   OZ_SCALAR_PTR(beta), c, ldc)
#define OZ_TRY_F77(symbol, z)                                                  \
    (ta && tb && m && n && k && alpha && lda && ldb && beta && ldc &&          \
     oz_ip_try_gemm(symbol, z, OZAKI_COL_MAJOR, oz_ip_trans(*ta),               \
                    oz_ip_trans(*tb), *m, *n, *k, alpha, a, *lda,               \
                    b, *ldb, beta, c, *ldc))

#define OZ_DYLD_INTERPOSE(wrapper, target)                                     \
    __attribute__((used, section("__DATA,__interpose")))                       \
    static struct { const void *replacement, *original; } entry_##wrapper = {    \
        (const void *)(uintptr_t)&wrapper, (const void *)(uintptr_t)&target     \
    }

#endif
