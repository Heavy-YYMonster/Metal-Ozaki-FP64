#ifndef OZAKI_MATRIX_SPAN_H
#define OZAKI_MATRIX_SPAN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Physical slices are rows in row-major storage and columns in column-major
 * storage. Empty GEMM views have zero span. Callers validate ld separately. */
static inline bool ozaki_matrix_span_bytes(
    int64_t count, int64_t width, int64_t ld, size_t element, size_t *bytes) {
    if (count <= 0 || width <= 0 || ld < width) {
        *bytes = 0;
        return true;
    }
    if (!element) return false;
    const size_t limit = SIZE_MAX / element;
    if ((uint64_t)width > limit || (uint64_t)(count - 1) > (limit - width) / ld) {
        return false;
    }
    *bytes = ((size_t)(count - 1) * ld + width) * element;
    return true;
}

typedef struct {
    uintptr_t begin, end;
    size_t count, width, stride;
} ozaki_active_slices;

static inline ozaki_active_slices ozaki_matrix_slices(
    uintptr_t base, size_t count, size_t width, size_t ld, size_t bytes, size_t element) {
    ozaki_active_slices view = {base, base + bytes, 1, bytes, bytes};
    if (count > 1 && width != ld) {
        view.count = count;
        view.width = width * element;
        view.stride = ld * element;
    }
    return view;
}

/* Given a start inside the bounding span, test the current and next slice.
 * A start in padding always has a next slice because the span stops at the
 * last active byte. Only active bytes conflict, even for unaligned views. */
static inline bool ozaki_slice_intersects(ozaki_active_slices view, uintptr_t start, size_t width) {
    const size_t offset = (start - view.begin) % view.stride;
    return offset < view.width || width > view.stride - offset;
}

/* Both spans must have been checked by ozaki_matrix_span_bytes or equivalent. */
static inline bool ozaki_matrices_overlap_strided(
    const void *p, int64_t count_p, int64_t width_p, int64_t ld_p, size_t bytes_p,
    const void *q, int64_t count_q, int64_t width_q, int64_t ld_q, size_t bytes_q,
    size_t element) {
    if (!p || !q || !bytes_p || !bytes_q || !element ||
        count_p <= 0 || width_p <= 0 || count_q <= 0 || width_q <= 0) return false;
    const uintptr_t x = (uintptr_t)p, y = (uintptr_t)q;
    if (bytes_p > UINTPTR_MAX - x || bytes_q > UINTPTR_MAX - y) return true;
    if (x + bytes_p <= y || y + bytes_q <= x) return false;

    ozaki_active_slices a = ozaki_matrix_slices(x, count_p, width_p, ld_p, bytes_p, element);
    ozaki_active_slices b = ozaki_matrix_slices(y, count_q, width_q, ld_q, bytes_q, element);
    if (a.stride == b.stride) {
        /* All later starts have the same offset within the other stride. */
        return x <= y ? ozaki_slice_intersects(a, y, b.width)
                      : ozaki_slice_intersects(b, x, a.width);
    }
    if (a.count > b.count) {
        const ozaki_active_slices tmp = a;
        a = b;
        b = tmp;
    }
    /* Visit only slices of the smaller view that can intersect b's span. */
    size_t first = 0;
    if (a.begin + a.width <= b.begin) {
        first = (b.begin - a.begin - a.width) / a.stride + 1;
    }
    for (size_t i = first; i < a.count; ++i) {
        const uintptr_t start = a.begin + i * a.stride;
        if (start >= b.end) break;
        if (start <= b.begin || ozaki_slice_intersects(b, start, a.width)) return true;
    }
    return false;
}

/* Matrix and pivots have different element types. Compare active bytes so
 * a pivot vector stored in the padding between columns remains legal. */
static inline bool ozaki_matrix_overlaps_pivots(
    const void *a, int rows, int cols, int ld, size_t span, size_t element,
    const int *pivots, size_t bytes) {
    return ozaki_matrices_overlap_strided(
        a, cols, (size_t)rows * element, (size_t)ld * element, span,
        pivots, 1, bytes, bytes, bytes, 1);
}

#endif
