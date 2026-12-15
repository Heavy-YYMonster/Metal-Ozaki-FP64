#ifndef OZAKI_SME_UTIL_H
#define OZAKI_SME_UTIL_H

#include "ozaki_sme_internal.h"
#include "ozaki_cpu_blas.h"
#include "../ozaki_matrix_span.h"
#include "../ozaki_cpu_threads.h"

#include <math.h>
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

enum {
    SME_RIGHT_TRSM_BLOCK = 64,
    SME_LEFT_TRSM_BLOCK = 64,
    SME_LEFT_TRSM_SLAB = 16384,
    SME_GETRF_PANEL_BLOCK = 32,
    SME_SYRK_LEAF = 64,
    SME_POTRF_LEAF = 64,
    SME_PANEL_TEAM_MAX = 6,
    SME_ALL_TEAM_MAX = 18
};

typedef enum { SME_REAL_UPDATE, SME_PLANAR_UPDATE } sme_update_kind;
__attribute__((visibility("hidden"))) int sme_update(
    sme_update_kind kind, int ta, int tb, int m, int n, int k, double alpha,
    const double *a, int lda, const double *b, int ldb, double beta, double *c, int ldc);

/* Packed LU leaves and recursive GEMMs can be live at the same time.
 * Keep the slots independent, and release the returned lease before exit. */
typedef enum { SME_PANEL, SME_ZGEMM, SME_ZPANEL, SME_CPANEL } sme_scratch_kind;
typedef struct sme_cache sme_cache;
__attribute__((visibility("hidden"))) void *sme_borrow(
    sme_scratch_kind kind, size_t count, sme_cache **lease);
__attribute__((visibility("hidden"))) void sme_release(void *p, sme_cache *lease);

static inline int min_int(int a, int b) { return a < b ? a : b; }

static inline int split_half_aligned(int n, int align) {
    int half = ((n / 2 + align / 2) / align) * align;
    return half > 0 && half < n ? half : n / 2;
}

typedef struct { size_t first, end; } sme_range;

static inline sme_range sme_partition(size_t count, int tid, int nt) {
    return (sme_range){count * (size_t)tid / nt, count * (size_t)(tid + 1) / nt};
}

/* Column-major subviews. A row-major caller interchanges rows and columns.
 * Check pointer arithmetic even if an operand has no aliases. */
static inline bool sme_span(const void *p, int rows, int cols, int ld,
                            size_t elem, size_t *bytes) {
    return p && rows > 0 && cols > 0 && ld >= rows &&
        ozaki_matrix_span_bytes(cols, rows, ld, elem, bytes) &&
        *bytes <= PTRDIFF_MAX && *bytes <= UINTPTR_MAX - (uintptr_t)p;
}

static inline bool sme_disjoint(const void *a, int ra, int ca, int lda,
                                const void *b, int rb, int cb, int ldb, size_t elem) {
    size_t sa, sb;
    return sme_span(a, ra, ca, lda, elem, &sa) && sme_span(b, rb, cb, ldb, elem, &sb) &&
           !ozaki_matrices_overlap_strided(a, ca, ra, lda, sa, b, cb, rb, ldb, sb, elem);
}

static inline bool pivots_valid(const int *ipiv, int count, size_t *bytes) {
    return sme_span(ipiv, count, 1, count, sizeof(int), bytes);
}

/* Factorization writes both outputs. Match the host factorization's
 * disjoint spans even when an individual leaf packs its input. */
static inline bool sme_getrf_valid(int m, int n, const void *a, int ld, size_t elem,
                                   const int *pivots) {
    size_t span, bytes;
    if (!sme_span(a, m, n, ld, elem, &span) ||
        !pivots_valid(pivots, min_int(m, n), &bytes)) return false;
    return (uintptr_t)a + span <= (uintptr_t)pivots || (uintptr_t)pivots + bytes <= (uintptr_t)a;
}

/* FP64 real, complex, and real FP32 panels align columns to 128 bytes.
 * Avoid a 1024-byte stride multiple, which maps adjacent columns to
 * conflicting cache sets. Planar complex FP32 uses its own alignment. */
static inline size_t sme_panel_ld(int rows, size_t elem) {
    const size_t step = 128 / elem;
    const size_t ld = ((size_t)rows + step - 1) & ~(step - 1);
    return ld % (8 * step) ? ld : ld + step;
}

/* The pivots may occupy padding between matrix columns. Pivot indices in
 * [first, end) must be checked before the first in-place swap. */
static inline bool sme_swaps_valid(int n, const void *a, int ld, size_t elem,
                                   int first, int end, const int *pivots) {
    size_t bytes, span;
    if (ld < end || !pivots_valid(pivots, end, &bytes)) return false;
    int rows = end;
    for (int i = first; i < end; ++i) {
        if (pivots[i] < 0 || pivots[i] >= ld) return false;
        if (pivots[i] >= rows) rows = pivots[i] + 1;
    }
    bytes -= (size_t)first * sizeof(int);
    return sme_span(a, rows, n, ld, elem, &span) &&
           !ozaki_matrix_overlaps_pivots(a, rows, n, ld, span, elem, pivots + first, bytes);
}

#if OZAKI_SME_HAVE_GCD_NEON

static inline int sme_panel_threads(void) {
    int sme = 0, neon = 0;
    ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
    return sme + neon > 0 ? min_int(SME_PANEL_TEAM_MAX, sme + neon) : 1;
}

/* Synchronous blocks borrow their context for the lifetime of the team.
 * Never retain these blocks or submit them to an asynchronous queue. */
typedef void (^sme_team_block)(int tid, int nthreads);

static inline void sme_invoke_block(int tid, int nthreads, void *block) {
    ((sme_team_block)block)(tid, nthreads);
}

static inline bool sme_apply_team(int max_threads, sme_team_block block) {
    return ozaki_sme_run_team(max_threads, sme_invoke_block, (void *)block) == 0;
}

/* FP32 panels also run on non-SME devices. The GCD team is capped at eight.
 * A post-fork child cannot safely use inherited queues or pool locks. */
static inline void sme_apply_panel(int limit, ozaki_sme_team_fn fn, void *context) {
    limit = ozaki_cpu_limit_threads(limit);
    if (ozaki_sme_run_team(limit, fn, context) == 0) return;
    if (limit < 2 || !ozaki_cpu_in_owner_process()) {
        fn(0, 1, context);
        return;
    }
    const int nt = min_int(limit, 8);
    ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t tid) {
        fn((int)tid, nt, context);
    });
}

/* Use contiguous partitions for panel columns and TRSM tiles. A zero
 * GCD chunk selects the small FP32 panel team on pre-SME hosts. */
enum { SME_PANEL_TEAM = 0 };
typedef void (^sme_range_block)(size_t first, size_t end);

/* A caller without a GCD fallback can retry serially on a pre-SME CPU. */
static inline bool sme_try_pool_range(size_t count, sme_range_block work) {
    return sme_apply_team(SME_ALL_TEAM_MAX, ^(int tid, int nt) {
        const sme_range r = sme_partition(count, tid, nt);
        if (r.first < r.end) work(r.first, r.end);
    });
}

static inline void sme_each_range(size_t count, bool parallel, size_t gcd_chunk,
                                  sme_range_block work) {
    if (!parallel) {
        work(0, count);
        return;
    }
    if (gcd_chunk == SME_PANEL_TEAM) {
        sme_team_block split = ^(int tid, int nt) {
            const sme_range r = sme_partition(count, tid, nt);
            if (r.first < r.end) work(r.first, r.end);
        };
        sme_apply_panel(SME_ALL_TEAM_MAX, sme_invoke_block, (void *)split);
    } else if (!sme_try_pool_range(count, work)) {
        ozaki_cpu_dispatch_owned((count + gcd_chunk - 1) / gcd_chunk, ^(size_t i) {
            const size_t first = i * gcd_chunk;
            const size_t end = first + gcd_chunk;
            work(first, end < count ? end : count);
        });
    }
}

/* Diagonal tiles use cyclic assignment, unlike the contiguous ranges. */
static inline void sme_each_diag(size_t count, bool parallel, bool fp32,
                                 void (^work)(size_t)) {
    if (!parallel) {
        for (size_t d = 0; d < count; ++d) work(d);
        return;
    }
    sme_team_block cyclic = ^(int tid, int nt) {
        for (size_t d = (size_t)tid; d < count; d += (size_t)nt) work(d);
    };
    if (fp32) {
        sme_apply_panel(SME_ALL_TEAM_MAX, sme_invoke_block, (void *)cyclic);
    } else if (!sme_apply_team(SME_ALL_TEAM_MAX, cyclic)) {
        ozaki_cpu_dispatch_owned(count, work);
    }
}

/* Start parallel copies at 512 KiB for both real and interleaved panels. */
static inline void sme_copy_panel(void *dst, size_t ldd, const void *src, size_t lds,
                                  int m, int n, size_t elem) {
    const bool parallel = n >= 8 && (size_t)m * n >= 524288 / elem;
    sme_each_range(n, parallel, 1, ^(size_t first, size_t end) {
        for (size_t j = first; j < end; ++j) {
            memcpy((unsigned char *)dst + j * ldd * elem,
                   (const unsigned char *)src + j * lds * elem, (size_t)m * elem);
        }
    });
}

/* For large recursive LU panels, pack once outside the recursion. If the
 * panel is already aligned or the copy would exceed its memory budget,
 * the original matrix remains the backing store for the leaf routines. */
static inline int sme_factor_panel(
    int m, int n, void *a, int lda, size_t elem, int (^factor)(void *, int, bool)) {
    if (m < 256 || n <= SME_GETRF_PANEL_BLOCK) return factor(a, lda, false);
    const size_t ld = sme_panel_ld(m, elem);
    const bool real = elem == sizeof(double);
    const size_t capacity = (real ? 24u : 22u) * 1024u * 1024u;
    if (ld == (size_t)lda || (size_t)n > capacity / ld) return factor(a, lda, false);

    sme_cache *lease = NULL;
    void *packed = sme_borrow(real ? SME_PANEL : SME_ZPANEL, ld * (size_t)n, &lease);
    if (!packed) return factor(a, lda, false);
    sme_copy_panel(packed, ld, a, lda, m, n, elem);
    const int info = factor(packed, (int)ld, true);
    sme_copy_panel(a, lda, packed, ld, m, n, elem);
    sme_release(packed, lease);
    return info;
}

/* A generation is reusable once every participant has arrived. Some teams
 * are allowed to shrink. Always wait for the actual width of this team. */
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

static inline void sme_team_barrier_wait(sme_team_barrier_t *b, int *local, int nthreads) {
    if (nthreads <= 1) return;
    const int target = !*local;
    *local = target;
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) + 1 == nthreads) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_store_explicit(&b->sense, target, memory_order_release);
        return;
    }
    unsigned spins = 0;
    while (atomic_load_explicit(&b->sense, memory_order_acquire) != target) {
        if (++spins < 4096u) __asm__ volatile("yield" ::: "memory");
        else if (spins < 32768u) sched_yield();
        else usleep(50);
    }
}
#endif

#endif
