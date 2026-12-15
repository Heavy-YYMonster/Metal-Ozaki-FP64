#ifndef OZAKI_ACCU_LAYOUT_H
#define OZAKI_ACCU_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

/* Shared internal layout and heap-size contract between CPU ACCU reduction
 * (`csrc/ozaki_scaling.c`) and GPU ACCU exact host replay
 * (`csrc/metal/ozaki_metal_scaling.mm`). Not part of the public ABI. */
enum { OZAKI_ACCU_STACK_THRESHOLD = 512 };

typedef struct {
    double   cmax_log2;
    int64_t  key;
    uint64_t u;
    int32_t  s;
    int32_t  pad;
} ozaki_accu_col_state_t;

#ifdef __cplusplus
static_assert(sizeof(ozaki_accu_col_state_t) == 32, "ozaki_accu_col_state_t size mismatch");
#else
_Static_assert(sizeof(ozaki_accu_col_state_t) == 32, "ozaki_accu_col_state_t size mismatch");
#endif

static inline size_t ozaki_accu_checked_add_size(size_t a, size_t b) {
    return (a <= SIZE_MAX - b) ? (a + b) : SIZE_MAX;
}

/* Exact heap bytes concurrently allocated by `ozaki_accu_shifts_from_bound`
 * (`is_u64 != 0`) or `ozaki_accu_shifts_from_bound_i32` (`is_u64 == 0`).
 * Returns SIZE_MAX on invalid dimensions or size_t overflow. */
static inline size_t ozaki_accu_replay_cpu_workspace_bytes_sz(size_t M, size_t N, int is_u64) {
    if (M == 0u || N == 0u) return SIZE_MAX;
    size_t total = 0u;
    if (M > (size_t)OZAKI_ACCU_STACK_THRESHOLD) {
        const size_t row_elem = is_u64 ? sizeof(uint64_t) : sizeof(uint32_t);
        if (M > SIZE_MAX / row_elem) return SIZE_MAX;
        total = ozaki_accu_checked_add_size(total, M * row_elem);
        if (total == SIZE_MAX) return SIZE_MAX;
    }
    if (N > (size_t)OZAKI_ACCU_STACK_THRESHOLD) {
        if (N > SIZE_MAX / sizeof(ozaki_accu_col_state_t)) return SIZE_MAX;
        total = ozaki_accu_checked_add_size(total, N * sizeof(ozaki_accu_col_state_t));
        if (total == SIZE_MAX) return SIZE_MAX;
    }
    return total;
}

static inline size_t ozaki_accu_replay_cpu_workspace_bytes(int M, int N, int is_u64) {
    if (M <= 0 || N <= 0) return SIZE_MAX;
    return ozaki_accu_replay_cpu_workspace_bytes_sz((size_t)M, (size_t)N, is_u64);
}

#endif
