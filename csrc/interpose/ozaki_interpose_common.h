#ifndef OZAKI_INTERPOSE_COMMON_H
#define OZAKI_INTERPOSE_COMMON_H

#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#endif

#include "ozaki_metal.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef OZAKI_CONJ_TRANS
#define OZAKI_CONJ_TRANS 113
#endif

#define OZAKI_IP_DEFAULT_S         16
#define OZAKI_IP_DEFAULT_MIN_FLOPS (2ULL * 512ULL * 512ULL * 512ULL) /* 2 * 512^3 */
#define OZAKI_IP_PATH_CAP          4096

/*
 * Thread-local re-entrancy guard.
 *
 * CRITICAL on macOS dyld4: DYLD_INTERPOSE applies not only to direct call sites
 * in external images, but also to dlsym() lookups performed by other images
 * (such as libmetal_ozaki.dylib / ozaki_accelerate.c). Holding this guard across
 * lazy Metal initialization, GPU dispatch, and real-BLAS fallback guarantees
 * zero infinite recursion.
 */
static _Thread_local int g_ozaki_in_interpose = 0;

/* Optional Wave-2 ZGEMM ABI mirror (lazily resolved via dlsym). */
typedef struct {
    double re;
    double im;
} ozaki_ip_complex64_t;

typedef struct {
    int      s;
    int      scale_mode;
    int      crt_mode;
    int      backend;
    int      cpu_fallback_backend;
    int      zgemm_algo;
    int      imbalance_delta_bits;
    int      tile_swizzle_log2;
    int      collect_timeline;
    int      pad0;
    uint64_t auto_min_flops;
} ozaki_ip_zgemm_options_t;

typedef struct {
    ozaki_metal_profile_t profile;
    int actual_backend;
    int precision_semantics;
    int actual_s;
    int actual_zgemm_algo;
    int fell_back_nonfinite;
    int fell_back_imbalance;
    int packed_a;
    int packed_b;
    int packed_c;
    int pad0;
} ozaki_ip_zgemm_info_t;

_Static_assert(sizeof(ozaki_ip_complex64_t) == 16, "ozaki_ip_complex64_t size mismatch");
_Static_assert(sizeof(ozaki_ip_zgemm_options_t) == 48, "ozaki_ip_zgemm_options_t size mismatch");
_Static_assert(sizeof(ozaki_ip_zgemm_info_t) == 192, "ozaki_ip_zgemm_info_t size mismatch");

typedef int (*oz_ip_is_available_fn)(void);
typedef ozaki_metal_ctx_t *(*oz_ip_create_fn)(ozaki_metal_tile_t, char *, size_t);
typedef void (*oz_ip_active_tile_fn)(const ozaki_metal_ctx_t *, int *, int *, int *);
typedef int (*oz_ip_max_safe_kb_fn)(const ozaki_metal_ctx_t *);
typedef int (*oz_ip_lowbit_gt24_fn)(const ozaki_metal_ctx_t *);
typedef void (*oz_ip_device_name_fn)(const ozaki_metal_ctx_t *, char *, size_t);
typedef void (*oz_ip_gemm_opts_init_fn)(ozaki_metal_gemm_options_t *);
typedef int (*oz_ip_dgemm_blas_fn)(
    ozaki_metal_ctx_t *,
    ozaki_order_t, ozaki_transpose_t, ozaki_transpose_t,
    int, int, int,
    double, const double *, int,
    const double *, int,
    double, double *, int,
    const ozaki_metal_gemm_options_t *,
    ozaki_metal_gemm_info_t *);

typedef void (*oz_ip_zgemm_opts_init_fn)(ozaki_ip_zgemm_options_t *);
typedef int (*oz_ip_zgemm_blas_fn)(
    ozaki_metal_ctx_t *,
    int, int, int,
    int, int, int,
    ozaki_ip_complex64_t, const ozaki_ip_complex64_t *, int,
    const ozaki_ip_complex64_t *, int,
    ozaki_ip_complex64_t, ozaki_ip_complex64_t *, int,
    const ozaki_ip_zgemm_options_t *,
    ozaki_ip_zgemm_info_t *);

typedef struct {
    void *handle;
    ozaki_metal_ctx_t *ctx;
    int is_apple10;
    char device_name[128];
    char metal_dylib_path[OZAKI_IP_PATH_CAP];

    oz_ip_is_available_fn    is_available;
    oz_ip_create_fn          create;
    oz_ip_active_tile_fn     active_tile;
    oz_ip_max_safe_kb_fn     max_safe_k_block;
    oz_ip_lowbit_gt24_fn     int8_lowbit_exact_gt24;
    oz_ip_device_name_fn     device_name_fn;
    oz_ip_gemm_opts_init_fn  gemm_options_init;
    oz_ip_dgemm_blas_fn      dgemm_blas;
    oz_ip_zgemm_opts_init_fn zgemm_options_init;
    oz_ip_zgemm_blas_fn      zgemm_blas;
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
static _Atomic int g_ozaki_ip_state = 0; /* 0 = uninit, 1 = ready, -1 = unavailable */
static pthread_mutex_t g_ozaki_ip_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_ozaki_ip_loader_dir[OZAKI_IP_PATH_CAP];

static void oz_ip_copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src || src[0] == '\0') {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= cap) len = cap - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static int oz_ip_dirname_of(const char *path, char *out, size_t cap) {
    if (out && cap > 0) out[0] = '\0';
    if (!path || path[0] == '\0' || !out || cap < 2) return 0;
    const char *slash = strrchr(path, '/');
    if (!slash) {
        out[0] = '.';
        out[1] = '\0';
        return 1;
    }
    size_t len = (size_t)(slash - path);
    if (len == 0) {
        out[0] = '/';
        out[1] = '\0';
        return 1;
    }
    if (len >= cap) return 0;
    memcpy(out, path, len);
    out[len] = '\0';
    return 1;
}

static int oz_ip_shader_dir_valid(const char *dir) {
    if (!dir || dir[0] == '\0') return 0;
    char probe_shader[OZAKI_IP_PATH_CAP];
    char probe_hdr[OZAKI_IP_PATH_CAP];
    int n1 = snprintf(probe_shader, sizeof(probe_shader), "%s/ozaki_gemm_mpp.metal", dir);
    int n2 = snprintf(probe_hdr, sizeof(probe_hdr), "%s/../ozaki_metal_shared.h", dir);
    if (n1 <= 0 || (size_t)n1 >= sizeof(probe_shader) ||
        n2 <= 0 || (size_t)n2 >= sizeof(probe_hdr)) {
        return 0;
    }
    return (access(probe_shader, R_OK) == 0 && access(probe_hdr, R_OK) == 0) ? 1 : 0;
}

static void oz_ip_atfork_prepare(void) {
    pthread_mutex_lock(&g_ozaki_ip_mu);
}

static void oz_ip_atfork_parent(void) {
    pthread_mutex_unlock(&g_ozaki_ip_mu);
}

static void oz_ip_atfork_child(void) {
    /*
     * Metal / Objective-C GPU contexts cannot be reused or safely created
     * across fork() without exec() on macOS. Unconditionally disable lazy
     * Metal/ObjC initialization in the forked child even when the parent had
     * state == 0, clear the context pointer, and unlock g_ozaki_ip_mu cleanly.
     */
    g_ozaki_ip_rt.ctx = NULL;
    atomic_store_explicit(&g_ozaki_ip_state, -1, memory_order_relaxed);
    pthread_mutex_unlock(&g_ozaki_ip_mu);
}

/*
 * Lightweight single-threaded constructor: resolves our own loader directory
 * and sets OZAKI_SHADER_DIR (if unset) before main() spawns any threads,
 * avoiding any multi-threaded setenv()/getenv() race. Performs ZERO Metal init
 * and ZERO dlopen() calls so disabled / small processes pay negligible cost.
 */
__attribute__((constructor))
static void oz_ip_ctor(void) {
    g_ozaki_ip_loader_dir[0] = '\0';

    Dl_info dli;
    memset(&dli, 0, sizeof(dli));
    if (dladdr((const void *)(uintptr_t)&oz_ip_ctor, &dli) != 0 &&
        dli.dli_fname && dli.dli_fname[0] != '\0') {
        oz_ip_dirname_of(dli.dli_fname, g_ozaki_ip_loader_dir, sizeof(g_ozaki_ip_loader_dir));
    }

    const char *existing_shader = getenv("OZAKI_SHADER_DIR");
    if (!existing_shader || existing_shader[0] == '\0') {
        const char *metal_dylib = getenv("OZAKI_METAL_DYLIB");
        const char *build_dir = getenv("OZAKI_BUILD_DIR");
        char cand[8][OZAKI_IP_PATH_CAP];
        int ncand = 0;

        if (metal_dylib && metal_dylib[0] != '\0') {
            char metal_dir[OZAKI_IP_PATH_CAP];
            metal_dir[0] = '\0';
            if (oz_ip_dirname_of(metal_dylib, metal_dir, sizeof(metal_dir)) &&
                metal_dir[0] != '\0') {
                int n = snprintf(cand[ncand], sizeof(cand[0]), "%s/shaders", metal_dir);
                if (n > 0 && (size_t)n < sizeof(cand[0])) ncand++;
                n = snprintf(cand[ncand], sizeof(cand[0]), "%s/../csrc/metal/shaders", metal_dir);
                if (n > 0 && (size_t)n < sizeof(cand[0])) ncand++;
            }
        }
        if (g_ozaki_ip_loader_dir[0] != '\0') {
            int n = snprintf(cand[ncand], sizeof(cand[0]), "%s/shaders", g_ozaki_ip_loader_dir);
            if (n > 0 && (size_t)n < sizeof(cand[0])) ncand++;
            n = snprintf(cand[ncand], sizeof(cand[0]), "%s/../csrc/metal/shaders", g_ozaki_ip_loader_dir);
            if (n > 0 && (size_t)n < sizeof(cand[0])) ncand++;
        }
        if (build_dir && build_dir[0] != '\0') {
            int n = snprintf(cand[ncand], sizeof(cand[0]), "%s/shaders", build_dir);
            if (n > 0 && (size_t)n < sizeof(cand[0])) ncand++;
            n = snprintf(cand[ncand], sizeof(cand[0]), "%s/../csrc/metal/shaders", build_dir);
            if (n > 0 && (size_t)n < sizeof(cand[0])) ncand++;
        }
        oz_ip_copy_str(cand[ncand++], sizeof(cand[0]), "wrappers/python/metal_ozaki/_native/shaders");
        oz_ip_copy_str(cand[ncand++], sizeof(cand[0]), "csrc/metal/shaders");

        for (int i = 0; i < ncand; i++) {
            if (oz_ip_shader_dir_valid(cand[i])) {
                char resolved[PATH_MAX];
                const char *chosen = realpath(cand[i], resolved) ? resolved : cand[i];
                (void)setenv("OZAKI_SHADER_DIR", chosen, 1);
                break;
            }
        }
    }

    (void)pthread_atfork(oz_ip_atfork_prepare, oz_ip_atfork_parent, oz_ip_atfork_child);
}

static int oz_ip_strcasecmp_ascii(const char *a, const char *b) {
    while (*a && *b) {
        int ca = tolower((unsigned char)*a++);
        int cb = tolower((unsigned char)*b++);
        if (ca != cb) return ca - cb;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

static int oz_ip_env_flag(const char *name, int default_val) {
    const char *v = getenv(name);
    if (!v || v[0] == '\0') return default_val;
    if (strcmp(v, "0") == 0 ||
        oz_ip_strcasecmp_ascii(v, "false") == 0 ||
        oz_ip_strcasecmp_ascii(v, "off") == 0 ||
        oz_ip_strcasecmp_ascii(v, "no") == 0) {
        return 0;
    }
    if (strcmp(v, "1") == 0 ||
        oz_ip_strcasecmp_ascii(v, "true") == 0 ||
        oz_ip_strcasecmp_ascii(v, "on") == 0 ||
        oz_ip_strcasecmp_ascii(v, "yes") == 0) {
        return 1;
    }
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

static void *oz_ip_try_open_metal_dylib(const char *cand, char *resolved_out, size_t resolved_cap) {
    if (!cand || cand[0] == '\0') return NULL;
    void *h = dlopen(cand, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return NULL;
    void *sym = dlsym(h, "ozaki_metal_dgemm_blas");
    if (!sym) {
        dlclose(h);
        return NULL;
    }
    Dl_info dli;
    memset(&dli, 0, sizeof(dli));
    if (dladdr(sym, &dli) != 0 && dli.dli_fname && dli.dli_fname[0] != '\0') {
        oz_ip_copy_str(resolved_out, resolved_cap, dli.dli_fname);
    } else {
        oz_ip_copy_str(resolved_out, resolved_cap, cand);
    }
    return h;
}

static int oz_ip_ensure_metal_ready(int verbose) {
    int st = atomic_load_explicit(&g_ozaki_ip_state, memory_order_acquire);
    if (st != 0) return (st == 1) ? 1 : 0;

    pthread_mutex_lock(&g_ozaki_ip_mu);
    st = atomic_load_explicit(&g_ozaki_ip_state, memory_order_relaxed);
    if (st != 0) {
        pthread_mutex_unlock(&g_ozaki_ip_mu);
        return (st == 1) ? 1 : 0;
    }

    memset(&g_ozaki_ip_rt, 0, sizeof(g_ozaki_ip_rt));

    const char *env_dylib = getenv("OZAKI_METAL_DYLIB");
    const char *build_dir = getenv("OZAKI_BUILD_DIR");

    char cands[10][OZAKI_IP_PATH_CAP];
    int ncands = 0;

    if (env_dylib && env_dylib[0] != '\0') {
        oz_ip_copy_str(cands[ncands++], sizeof(cands[0]), env_dylib);
    }
    if (g_ozaki_ip_loader_dir[0] != '\0') {
        int n = snprintf(cands[ncands], sizeof(cands[0]), "%s/libmetal_ozaki.dylib",
                         g_ozaki_ip_loader_dir);
        if (n > 0 && (size_t)n < sizeof(cands[0])) ncands++;
    }
    if (build_dir && build_dir[0] != '\0') {
        int n = snprintf(cands[ncands], sizeof(cands[0]), "%s/libmetal_ozaki.dylib", build_dir);
        if (n > 0 && (size_t)n < sizeof(cands[0])) ncands++;
    }
    if (g_ozaki_ip_loader_dir[0] != '\0') {
        int n = snprintf(cands[ncands], sizeof(cands[0]),
                         "%s/../wrappers/python/metal_ozaki/_native/libmetal_ozaki.dylib",
                         g_ozaki_ip_loader_dir);
        if (n > 0 && (size_t)n < sizeof(cands[0])) ncands++;
        n = snprintf(cands[ncands], sizeof(cands[0]),
                     "%s/../build/libmetal_ozaki.dylib", g_ozaki_ip_loader_dir);
        if (n > 0 && (size_t)n < sizeof(cands[0])) ncands++;
    }
    oz_ip_copy_str(cands[ncands++], sizeof(cands[0]),
                   "wrappers/python/metal_ozaki/_native/libmetal_ozaki.dylib");
    oz_ip_copy_str(cands[ncands++], sizeof(cands[0]), "build/libmetal_ozaki.dylib");
    oz_ip_copy_str(cands[ncands++], sizeof(cands[0]), "@rpath/libmetal_ozaki.dylib");
    oz_ip_copy_str(cands[ncands++], sizeof(cands[0]), "libmetal_ozaki.dylib");

    void *h = NULL;
    for (int i = 0; i < ncands; i++) {
        h = oz_ip_try_open_metal_dylib(
            cands[i], g_ozaki_ip_rt.metal_dylib_path, sizeof(g_ozaki_ip_rt.metal_dylib_path));
        if (h) break;
    }

    if (!h) {
        if (verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] unable to load libmetal_ozaki.dylib; passing through\n");
        }
        atomic_store_explicit(&g_ozaki_ip_state, -1, memory_order_release);
        pthread_mutex_unlock(&g_ozaki_ip_mu);
        return 0;
    }

    g_ozaki_ip_rt.handle                 = h;
    g_ozaki_ip_rt.is_available           = (oz_ip_is_available_fn)dlsym(h, "ozaki_metal_is_available");
    g_ozaki_ip_rt.create                 = (oz_ip_create_fn)dlsym(h, "ozaki_metal_create");
    g_ozaki_ip_rt.active_tile            = (oz_ip_active_tile_fn)dlsym(h, "ozaki_metal_active_tile");
    g_ozaki_ip_rt.max_safe_k_block       = (oz_ip_max_safe_kb_fn)dlsym(h, "ozaki_metal_max_safe_k_block");
    g_ozaki_ip_rt.int8_lowbit_exact_gt24 = (oz_ip_lowbit_gt24_fn)dlsym(h, "ozaki_metal_int8_lowbit_exact_gt24");
    g_ozaki_ip_rt.device_name_fn         = (oz_ip_device_name_fn)dlsym(h, "ozaki_metal_device_name");
    g_ozaki_ip_rt.gemm_options_init      = (oz_ip_gemm_opts_init_fn)dlsym(h, "ozaki_metal_gemm_options_init");
    g_ozaki_ip_rt.dgemm_blas             = (oz_ip_dgemm_blas_fn)dlsym(h, "ozaki_metal_dgemm_blas");
    g_ozaki_ip_rt.zgemm_options_init     = (oz_ip_zgemm_opts_init_fn)dlsym(h, "ozaki_zgemm_options_init");
    g_ozaki_ip_rt.zgemm_blas             = (oz_ip_zgemm_blas_fn)dlsym(h, "ozaki_metal_zgemm_blas");

    if (!g_ozaki_ip_rt.is_available || !g_ozaki_ip_rt.create ||
        !g_ozaki_ip_rt.active_tile || !g_ozaki_ip_rt.max_safe_k_block ||
        !g_ozaki_ip_rt.gemm_options_init || !g_ozaki_ip_rt.dgemm_blas) {
        if (verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] libmetal_ozaki.dylib missing required Phase 4 symbols\n");
        }
        atomic_store_explicit(&g_ozaki_ip_state, -1, memory_order_release);
        pthread_mutex_unlock(&g_ozaki_ip_mu);
        return 0;
    }

    if (!g_ozaki_ip_rt.is_available()) {
        if (verbose) {
            fprintf(stderr, "[ozaki-interpose] Metal device unavailable; passing through\n");
        }
        atomic_store_explicit(&g_ozaki_ip_state, -1, memory_order_release);
        pthread_mutex_unlock(&g_ozaki_ip_mu);
        return 0;
    }

    char err_buf[256];
    err_buf[0] = '\0';
    ozaki_metal_ctx_t *ctx = g_ozaki_ip_rt.create(OZAKI_METAL_TILE_AUTO, err_buf, sizeof(err_buf));
    if (!ctx) {
        if (verbose) {
            fprintf(stderr, "[ozaki-interpose] ozaki_metal_create failed: %s\n",
                    err_buf[0] ? err_buf : "unknown error");
        }
        atomic_store_explicit(&g_ozaki_ip_state, -1, memory_order_release);
        pthread_mutex_unlock(&g_ozaki_ip_mu);
        return 0;
    }

    g_ozaki_ip_rt.ctx = ctx;
    int sm = 0, sn = 0, nsg = 0;
    g_ozaki_ip_rt.active_tile(ctx, &sm, &sn, &nsg);
    int max_kb = g_ozaki_ip_rt.max_safe_k_block(ctx);
    int gt24 = g_ozaki_ip_rt.int8_lowbit_exact_gt24
        ? g_ozaki_ip_rt.int8_lowbit_exact_gt24(ctx) : 0;
    g_ozaki_ip_rt.is_apple10 = ((sm == 128 && sn == 64 && nsg == 4) ||
                                max_kb > 1024 || gt24 != 0) ? 1 : 0;

    if (g_ozaki_ip_rt.device_name_fn) {
        g_ozaki_ip_rt.device_name_fn(ctx, g_ozaki_ip_rt.device_name,
                                     sizeof(g_ozaki_ip_rt.device_name));
    }

    if (verbose) {
        fprintf(stderr,
                "[ozaki-interpose] initialized Metal (%s, apple10=%d, zgemm=%d, lib=%s)\n",
                g_ozaki_ip_rt.device_name[0] ? g_ozaki_ip_rt.device_name : "unknown",
                g_ozaki_ip_rt.is_apple10,
                g_ozaki_ip_rt.zgemm_blas ? 1 : 0,
                g_ozaki_ip_rt.metal_dylib_path);
    }

    atomic_store_explicit(&g_ozaki_ip_state, 1, memory_order_release);
    pthread_mutex_unlock(&g_ozaki_ip_mu);
    return 1;
}

static int oz_ip_fortran_trans_to_cblas(char ch, int is_complex) {
    switch (ch) {
        case 'N':
        case 'n':
            return OZAKI_NO_TRANS;
        case 'T':
        case 't':
            return OZAKI_TRANS;
        case 'C':
        case 'c':
            return is_complex ? OZAKI_CONJ_TRANS : OZAKI_TRANS;
        default:
            return -1;
    }
}

static int oz_ip_matrix_span_bytes(
    int64_t outer, int64_t inner, int64_t ld, size_t elem_bytes, size_t *out_bytes)
{
    if (outer <= 0 || inner <= 0 || ld < inner || elem_bytes == 0) return 0;
    __uint128_t span_elems = (__uint128_t)(outer - 1) * (__uint128_t)ld + (__uint128_t)inner;
    __uint128_t span_bytes = span_elems * (__uint128_t)elem_bytes;
    if (span_bytes == 0 || span_bytes > (__uint128_t)SIZE_MAX) return 0;
    *out_bytes = (size_t)span_bytes;
    return 1;
}

static uint64_t oz_ip_gemm_flops_sat(int64_t M, int64_t N, int64_t K, uint64_t factor) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    __uint128_t f = (__uint128_t)factor * (__uint128_t)M * (__uint128_t)N * (__uint128_t)K;
    return (f > (__uint128_t)UINT64_MAX) ? UINT64_MAX : (uint64_t)f;
}

/* Exact byte-level active-slice overlap check for strided 2D submatrices.
 * Matches matrices_overlap_strided in ozaki_metal.mm so disjoint blocked
 * subviews inside a shared allocation (e.g. LAPACK A22 -= L21 @ U12) are
 * accepted for Metal GPU dispatch instead of falsely rejected by bounding-box
 * span overlap. */
static int oz_ip_matrices_overlap_strided(
    const void *p1, int64_t outer1, int64_t inner1, int64_t ld1, size_t bytes1,
    const void *p2, int64_t outer2, int64_t inner2, int64_t ld2, size_t bytes2,
    size_t elem_bytes)
{
    if (!p1 || !p2 || outer1 <= 0 || inner1 <= 0 || outer2 <= 0 || inner2 <= 0 ||
        bytes1 == 0 || bytes2 == 0 || elem_bytes == 0) {
        return 0;
    }
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    if (bytes1 > UINTPTR_MAX - a0 || bytes2 > UINTPTR_MAX - b0) {
        return 1; /* Address-space wrap: reject conservatively */
    }
    const uintptr_t a1 = a0 + bytes1;
    const uintptr_t b1 = b0 + bytes2;
    if (!(a0 < b1 && b0 < a1)) {
        return 0;
    }

    size_t n1 = (size_t)outer1;
    size_t w1 = (size_t)inner1 * elem_bytes;
    size_t s1 = (size_t)ld1 * elem_bytes;
    if (inner1 == ld1) {
        n1 = 1u;
        w1 = bytes1;
        s1 = bytes1;
    }

    size_t n2 = (size_t)outer2;
    size_t w2 = (size_t)inner2 * elem_bytes;
    size_t s2 = (size_t)ld2 * elem_bytes;
    if (inner2 == ld2) {
        n2 = 1u;
        w2 = bytes2;
        s2 = bytes2;
    }

    /* Exact O(1) active-slice intersection when strides match. */
    if (s1 == s2 && n1 > 1u && n2 > 1u) {
        if (b0 < a0) {
            uintptr_t tp = a0; a0 = b0; b0 = tp;
            n1 = n2;
            size_t tw = w1; w1 = w2; w2 = tw;
        }
        const size_t diff = (size_t)(b0 - a0);
        const size_t q = diff / s1;
        const size_t r = diff % s1;
        if (q < n1 && r < w1) {
            return 1;
        }
        if (w2 > s1 - r && (q + 1u) < n1) {
            return 1;
        }
        return 0;
    }

    /* Exact O(min(n1, n2)) active-slice intersection (O(1) if either is contiguous). */
    uintptr_t x0 = a0, y0 = b0, y1 = b1;
    size_t nx = n1, wx = w1, sx = s1;
    size_t ny = n2, wy = w2, sy = s2;
    if (n2 < n1) {
        x0 = b0; nx = n2; wx = w2; sx = s2;
        y0 = a0; y1 = a1; ny = n1; wy = w1; sy = s1;
    }

    size_t i_start = 0u;
    if (y0 > x0 && (size_t)(y0 - x0) >= wx) {
        i_start = ((size_t)(y0 - x0) - wx) / sx + 1u;
    }
    const size_t max_i = (size_t)(y1 - 1u - x0) / sx + 1u;
    const size_t i_end = (max_i < nx) ? max_i : nx;

    for (size_t i = i_start; i < i_end; ++i) {
        const uintptr_t lo = x0 + (uintptr_t)(i * sx);
        const uintptr_t hi = lo + (uintptr_t)wx;
        if (lo >= y1 || hi <= y0) {
            continue;
        }
        if (lo <= y0) {
            return 1;
        }
        const size_t diff = (size_t)(lo - y0);
        const size_t j = diff / sy;
        const size_t r = diff % sy;
        if (j < ny && r < wy) {
            return 1;
        }
        if ((j + 1u) < ny && (sy - r) < wx) {
            return 1;
        }
    }
    return 0;
}

static int oz_ip_validate_gemm_geometry(
    int order, int trans_a, int trans_b, int is_complex,
    int64_t M, int64_t N, int64_t K,
    const void *A, int64_t lda,
    const void *B, int64_t ldb,
    const void *C, int64_t ldc,
    size_t elem_bytes,
    int *out_ta, int *out_tb)
{
    if (order != OZAKI_ROW_MAJOR && order != OZAKI_COL_MAJOR) return 0;

    int ta = trans_a;
    int tb = trans_b;
    if (!is_complex) {
        if (ta == OZAKI_CONJ_TRANS) ta = OZAKI_TRANS;
        if (tb == OZAKI_CONJ_TRANS) tb = OZAKI_TRANS;
        if ((ta != OZAKI_NO_TRANS && ta != OZAKI_TRANS) ||
            (tb != OZAKI_NO_TRANS && tb != OZAKI_TRANS)) {
            return 0;
        }
    } else {
        if ((ta != OZAKI_NO_TRANS && ta != OZAKI_TRANS && ta != OZAKI_CONJ_TRANS) ||
            (tb != OZAKI_NO_TRANS && tb != OZAKI_TRANS && tb != OZAKI_CONJ_TRANS)) {
            return 0;
        }
    }

    /* Strict LP64 / ILP64 bounds check: all dimensions and leading dims in [1, INT32_MAX]. */
    if (M <= 0 || N <= 0 || K <= 0 ||
        lda <= 0 || ldb <= 0 || ldc <= 0 ||
        M > INT32_MAX || N > INT32_MAX || K > INT32_MAX ||
        lda > INT32_MAX || ldb > INT32_MAX || ldc > INT32_MAX) {
        return 0;
    }
    if (!A || !B || !C) return 0;

    int64_t a_outer, a_inner, b_outer, b_inner, c_outer, c_inner;
    if (order == OZAKI_ROW_MAJOR) {
        a_outer = (ta == OZAKI_NO_TRANS) ? M : K;
        a_inner = (ta == OZAKI_NO_TRANS) ? K : M;
        b_outer = (tb == OZAKI_NO_TRANS) ? K : N;
        b_inner = (tb == OZAKI_NO_TRANS) ? N : K;
        c_outer = M;
        c_inner = N;
    } else {
        a_outer = (ta == OZAKI_NO_TRANS) ? K : M;
        a_inner = (ta == OZAKI_NO_TRANS) ? M : K;
        b_outer = (tb == OZAKI_NO_TRANS) ? N : K;
        b_inner = (tb == OZAKI_NO_TRANS) ? K : N;
        c_outer = N;
        c_inner = M;
    }

    size_t a_span = 0, b_span = 0, c_span = 0;
    if (!oz_ip_matrix_span_bytes(a_outer, a_inner, lda, elem_bytes, &a_span) ||
        !oz_ip_matrix_span_bytes(b_outer, b_inner, ldb, elem_bytes, &b_span) ||
        !oz_ip_matrix_span_bytes(c_outer, c_inner, ldc, elem_bytes, &c_span)) {
        return 0;
    }

    /* Reject C overlapping active elements of A or B so fallback handles aliasing cleanly. */
    if (oz_ip_matrices_overlap_strided(
            C, c_outer, c_inner, ldc, c_span,
            A, a_outer, a_inner, lda, a_span, elem_bytes) ||
        oz_ip_matrices_overlap_strided(
            C, c_outer, c_inner, ldc, c_span,
            B, b_outer, b_inner, ldb, b_span, elem_bytes)) {
        return 0;
    }

    *out_ta = ta;
    *out_tb = tb;
    return 1;
}

/*
 * Attempt Metal Ozaki-II DGEMM interception.
 * Returns 1 if Metal completed the operation, or 0 if the caller should forward
 * to the real original BLAS implementation (leaving C 100% untouched).
 *
 * Caller MUST hold g_ozaki_in_interpose > 0 across this call and any fallback.
 */
static int oz_ip_try_dgemm(
    const char *sym_name,
    int order, int trans_a, int trans_b,
    int64_t M, int64_t N, int64_t K,
    double alpha, const double *A, int64_t lda,
    const double *B, int64_t ldb,
    double beta, double *C, int64_t ldc)
{
    ozaki_ip_config_t cfg;
    oz_ip_read_config(&cfg);
    if (!cfg.enabled) {
        return 0;
    }

    if (alpha == 0.0 || !isfinite(alpha) || !isfinite(beta)) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): scalar alpha/beta\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    int ta = 0, tb = 0;
    if (!oz_ip_validate_gemm_geometry(order, trans_a, trans_b, 0,
                                      M, N, K, A, lda, B, ldb, C, ldc,
                                      sizeof(double), &ta, &tb)) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): bounds/layout/overlap\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    uint64_t flops = oz_ip_gemm_flops_sat(M, N, K, 2ULL);
    if (flops < cfg.min_flops) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): flops=%llu < min_flops=%llu\n",
                    sym_name, (long long)M, (long long)N, (long long)K,
                    (unsigned long long)flops, (unsigned long long)cfg.min_flops);
        }
        return 0;
    }

    if (!oz_ip_ensure_metal_ready(cfg.verbose)) {
        return 0;
    }

    if (!g_ozaki_ip_rt.is_apple10 && !cfg.force_metal && !cfg.has_explicit_min_flops) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): pre-Apple10 GPU "
                    "(set OZAKI_FORCE_METAL=1 or OZAKI_MIN_FLOPS to enable)\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    ozaki_metal_gemm_options_t opts;
    g_ozaki_ip_rt.gemm_options_init(&opts);
    opts.s = cfg.s;
    opts.backend = OZAKI_BACKEND_METAL;
    opts.scale_backend = 1;
    opts.encode_backend = 1;

    ozaki_metal_gemm_info_t info;
    memset(&info, 0, sizeof(info));

    int rc = g_ozaki_ip_rt.dgemm_blas(
        g_ozaki_ip_rt.ctx,
        (ozaki_order_t)order, (ozaki_transpose_t)ta, (ozaki_transpose_t)tb,
        (int)M, (int)N, (int)K,
        alpha, A, (int)lda,
        B, (int)ldb,
        beta, C, (int)ldc,
        &opts, &info);

    if (rc == 0) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] metal %s (%lldx%lldx%lld, s=%d, %.3f ms)\n",
                    sym_name, (long long)M, (long long)N, (long long)K,
                    info.actual_s > 0 ? info.actual_s : cfg.s,
                    info.profile.native_total_ms);
        }
        return 1;
    }

    if (cfg.verbose) {
        fprintf(stderr,
                "[ozaki-interpose] fallback %s (%lldx%lldx%lld): metal returned rc=%d\n",
                sym_name, (long long)M, (long long)N, (long long)K, rc);
    }
    return 0;
}

/*
 * Attempt Metal Ozaki-II ZGEMM interception (activates automatically once
 * libmetal_ozaki.dylib exports ozaki_metal_zgemm_blas).
 * Returns 1 if handled on Metal, 0 to forward to the real original BLAS.
 */
static int oz_ip_try_zgemm(
    const char *sym_name,
    int order, int trans_a, int trans_b,
    int64_t M, int64_t N, int64_t K,
    const void *alpha_ptr, const void *A, int64_t lda,
    const void *B, int64_t ldb,
    const void *beta_ptr, void *C, int64_t ldc)
{
    ozaki_ip_config_t cfg;
    oz_ip_read_config(&cfg);
    if (!cfg.enabled) {
        return 0;
    }

    if (!alpha_ptr || !beta_ptr) return 0;
    ozaki_ip_complex64_t alpha, beta;
    memcpy(&alpha, alpha_ptr, sizeof(alpha));
    memcpy(&beta, beta_ptr, sizeof(beta));

    if ((alpha.re == 0.0 && alpha.im == 0.0) ||
        !isfinite(alpha.re) || !isfinite(alpha.im) ||
        !isfinite(beta.re) || !isfinite(beta.im)) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): complex scalar alpha/beta\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    int ta = 0, tb = 0;
    if (!oz_ip_validate_gemm_geometry(order, trans_a, trans_b, 1,
                                      M, N, K, A, lda, B, ldb, C, ldc,
                                      sizeof(ozaki_ip_complex64_t), &ta, &tb)) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): bounds/layout/overlap\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    uint64_t flops = oz_ip_gemm_flops_sat(M, N, K, 8ULL);
    if (flops < cfg.min_flops) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): flops=%llu < min_flops=%llu\n",
                    sym_name, (long long)M, (long long)N, (long long)K,
                    (unsigned long long)flops, (unsigned long long)cfg.min_flops);
        }
        return 0;
    }

    if (!oz_ip_ensure_metal_ready(cfg.verbose)) {
        return 0;
    }

    if (!g_ozaki_ip_rt.zgemm_blas) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): "
                    "ozaki_metal_zgemm_blas not exported\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    if (!g_ozaki_ip_rt.is_apple10 && !cfg.force_metal && !cfg.has_explicit_min_flops) {
        if (cfg.verbose) {
            fprintf(stderr,
                    "[ozaki-interpose] bypass %s (%lldx%lldx%lld): pre-Apple10 GPU\n",
                    sym_name, (long long)M, (long long)N, (long long)K);
        }
        return 0;
    }

    ozaki_ip_zgemm_options_t zopts;
    memset(&zopts, 0, sizeof(zopts));
    if (g_ozaki_ip_rt.zgemm_options_init) {
        g_ozaki_ip_rt.zgemm_options_init(&zopts);
    }
    /* When OZAKI_S is unset, pass s=0 so ZGEMM uses true-FP64 default (2M: 18, 4M: 16). */
    zopts.s = cfg.has_explicit_s ? cfg.s : 0;
    zopts.backend = OZAKI_BACKEND_METAL;

    ozaki_ip_zgemm_info_t zinfo;
    memset(&zinfo, 0, sizeof(zinfo));

    int rc = g_ozaki_ip_rt.zgemm_blas(
        g_ozaki_ip_rt.ctx,
        order, ta, tb,
        (int)M, (int)N, (int)K,
        alpha, (const ozaki_ip_complex64_t *)A, (int)lda,
        (const ozaki_ip_complex64_t *)B, (int)ldb,
        beta, (ozaki_ip_complex64_t *)C, (int)ldc,
        &zopts, &zinfo);

    if (rc == 0) {
        if (cfg.verbose) {
            int reported_s = zinfo.actual_s > 0
                ? zinfo.actual_s
                : (cfg.has_explicit_s ? cfg.s : 0);
            fprintf(stderr,
                    "[ozaki-interpose] metal %s (%lldx%lldx%lld, s=%d, %.3f ms)\n",
                    sym_name, (long long)M, (long long)N, (long long)K,
                    reported_s, zinfo.profile.native_total_ms);
        }
        return 1;
    }

    if (cfg.verbose) {
        fprintf(stderr,
                "[ozaki-interpose] fallback %s (%lldx%lldx%lld): metal zgemm rc=%d\n",
                sym_name, (long long)M, (long long)N, (long long)K, rc);
    }
    return 0;
}

#endif /* OZAKI_INTERPOSE_COMMON_H */
