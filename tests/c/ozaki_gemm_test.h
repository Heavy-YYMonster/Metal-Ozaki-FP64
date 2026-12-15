#ifndef OZAKI_GEMM_TEST_H
#define OZAKI_GEMM_TEST_H

#include "ozaki_metal.h"
#include "ozaki_zgemm.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double bits_f64(uint64_t u) {
    double x = 0.0;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline size_t get_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : 16384u;
}

static inline size_t round_up_sz(size_t v, size_t align) {
    return ((v + align - 1u) / align) * align;
}

static inline void test_env(const char *name, const char *value) {
    int rc = value ? setenv(name, value, 1) : unsetenv(name);
    CHECK(rc == 0, "set %s=%s", name, value ? value : "(unset)");
}

static inline char *saved_env(const char *key) {
    const char *value = getenv(key);
    if (!value) return NULL;
    char *copy = strdup(value);
    if (!copy) {
        fprintf(stderr, "Cannot save %s before running GEMM tests\n", key);
        exit(EXIT_FAILURE);
    }
    return copy;
}

static inline void restore_env(const char *key, char *saved) {
    test_env(key, saved);
    free(saved);
}

/* A failed fixture allocation would invalidate all subsequent comparisons.
 * Staging OOM tests inject failures inside the library, never here. */
typedef enum { HEAP, PAGE_ALIGNED } storage_kind;

static inline void *test_buffer(size_t bytes, storage_kind storage) {
    void *p = NULL;
    if (storage == PAGE_ALIGNED) {
        const size_t page = get_page_size();
        if (posix_memalign(&p, page, round_up_sz(bytes, page)) != 0) p = NULL;
    } else {
        p = malloc(bytes);
    }
    if (!p) {
        fprintf(stderr, "Cannot allocate %zu bytes for GEMM test\n", bytes);
        exit(EXIT_FAILURE);
    }
    return p;
}

/* Independent BLAS-to-storage conversion. Conjugation does not affect shape. */
typedef struct {
    int outer, inner, ld;
} matrix_view;

static inline matrix_view matrix_dims(
    ozaki_order_t order, ozaki_transpose_t trans, int rows, int cols, int padding)
{
    const int direct = (order == OZAKI_ROW_MAJOR) == (trans == OZAKI_NO_TRANS);
    const int inner = direct ? cols : rows;
    return (matrix_view){direct ? rows : cols, inner, inner + padding};
}

static inline size_t elements(matrix_view v) {
    return (size_t)v.outer * v.ld;
}

/* NoCopy exposes only the caller's active span, without final-row padding. */
static inline size_t active_span(matrix_view v) {
    return elements(v) - (v.ld - v.inner);
}

typedef struct {
    int m, n, k;
    ozaki_order_t order;
    ozaki_transpose_t ta, tb;
    matrix_view a, b, c;
} gemm_layout;

static inline gemm_layout layout(
    int m, int n, int k, ozaki_order_t order, ozaki_transpose_t ta, ozaki_transpose_t tb,
    int pad_a, int pad_b, int pad_c)
{
    return (gemm_layout){
        m, n, k, order, ta, tb,
        matrix_dims(order, ta, m, k, pad_a),
        matrix_dims(order, tb, k, n, pad_b),
        matrix_dims(order, OZAKI_NO_TRANS, m, n, pad_c)
    };
}

static inline gemm_layout row_nn(int m, int n, int k) {
    return layout(m, n, k, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0, 0);
}

/* Enumerate row major then column major, cycling B fastest. */
enum { REAL_LAYOUTS = 8, COMPLEX_LAYOUTS = 18 };

static inline gemm_layout layout_at(
    int index, int count, int m, int n, int k, int pad_a, int pad_b, int pad_c)
{
    const ozaki_transpose_t trans[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const int t = count == REAL_LAYOUTS ? 2 : 3;
    const ozaki_order_t order = index < t * t ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR;
    return layout(m, n, k, order, trans[index / t % t], trans[index % t], pad_a, pad_b, pad_c);
}

#endif
