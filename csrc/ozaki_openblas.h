#ifndef OZAKI_OPENBLAS_H
#define OZAKI_OPENBLAS_H

#include <dlfcn.h>
#include <string.h>
#include <strings.h>

/* The core and the standalone interposer both require LP64. Keep lookup
 * policy in each caller: the interposer must also discard its own symbols. */
static inline int oz_contains_icase(const char *s, const char *needle) {
    if (!s || !needle || !*needle) return 0;
    const size_t n = strlen(needle);
    for (; *s; ++s) {
        if (!strncasecmp(s, needle, n)) return 1;
    }
    return 0;
}

static inline void oz_copy_bounded(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    size_t len = src ? strnlen(src, cap - 1) : 0;
    if (len) memcpy(dst, src, len);
    dst[len] = '\0';
}

static inline const char *oz_path_basename(const char *path) {
    if (!path) return "";
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static inline int oz_openblas_name_is_ilp64(const char *path) {
    const char *base = oz_path_basename(path);
    return oz_contains_icase(base, "openblas64") || oz_contains_icase(base, "ilp64");
}

static inline void *oz_dlsym_first(void *handle, const char *first, const char *second) {
    void *sym = dlsym(handle, first);
    return sym ? sym : dlsym(handle, second);
}

static inline int oz_openblas_is_ilp64(void *handle) {
    typedef char *(*config_fn)(void);
    config_fn config = (config_fn)oz_dlsym_first(
        handle, "scipy_openblas_get_config", "openblas_get_config");
    return config && oz_contains_icase(config(), "USE64BITINT");
}

static inline void *oz_open_lp64(const char *path) {
    if (!path || !*path || oz_openblas_name_is_ilp64(path)) return NULL;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (h && oz_openblas_is_ilp64(h)) {
        dlclose(h);
        return NULL;
    }
    return h;
}

#endif
