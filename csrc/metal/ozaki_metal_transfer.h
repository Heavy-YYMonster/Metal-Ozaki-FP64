#ifndef OZAKI_METAL_TRANSFER_H
#define OZAKI_METAL_TRANSFER_H

#include "ozaki_metal_dispatch.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_layout.h"
#include "../ozaki_cpu_threads.h"
#include <cstring>

namespace __attribute__((visibility("hidden"))) ozaki {

template<class T>
bool all_finite_strided(int rows, int cols, const T *p, size_t row_stride, size_t col_stride) {
    for (int i = 0; i < rows; ++i) {
        const T *row = p + i * row_stride;
        for (int j = 0; j < cols; ++j) {
            if (!GemmDispatch<T>::finite(row[j * col_stride])) return false;
        }
    }
    return true;
}

// A zero product ignores both operands. Only an active beta requires C
// to be finite for explicit Metal or to be checked for AUTO fallback.
template<class T>
int scale_output(const GemmDispatch<T> &ro, const GemmLayout<T> &layout, int m, int n,
                 T alpha, T beta, T *c, int ldc, uint64_t start,
                 typename GemmDispatch<T>::Info *info, bool c_known_finite = false) {
    bool nonfinite = false;
    if (ro.requested_backend == OZAKI_BACKEND_METAL || ro.requested_backend == OZAKI_BACKEND_AUTO) {
        bool read_c;
        if constexpr (GemmDispatch<T>::real) read_c = beta != 0.0;
        else read_c = beta.re != 0.0 || beta.im != 0.0;
        nonfinite = !ro.finite(alpha) || !ro.finite(beta) || (read_c && !c_known_finite &&
            !all_finite_strided(m, n, c, layout.c_row_stride, layout.c_col_stride));
        if (nonfinite && ro.requested_backend == OZAKI_BACKEND_METAL) return -1;
    }
    const int order = layout.c_row_major ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR;
    return ro.run_cpu(order, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, 0,
                      alpha, nullptr, 1, nullptr, 1, beta, c, ldc, nonfinite, start, info);
}

template<class T>
bool valid_buffer(id<MTLDevice> device, const ozaki_metal_buf_view &view,
                  int count, int width, size_t *bytes = nullptr, void **host = nullptr) {
    if (bytes) *bytes = 0;
    if (host) *host = nullptr;
    auto buf = view.buf;
    if (!buf || buf.device != device || buf.storageMode != MTLStorageModeShared ||
        view.byte_offset % alignof(T) != 0 || !buf.contents) return false;
    size_t span;
    const size_t len = buf.length;
    if (!GemmLayout<T>::span(count, width, view.ld, &span) ||
        view.byte_offset > len || span > len - view.byte_offset) return false;
    if (bytes) *bytes = span;
    if (host) *host = static_cast<char *>(buf.contents) + view.byte_offset;
    return true;
}

// Staging copies preserve physical order. Only complex GEMM fans out large copies.
template<class T>
void copy_vectors(const T *src, size_t src_ld, T *dst, size_t dst_ld, int count, int width) {
    if (count <= 0 || width <= 0) return;
    constexpr bool parallel = std::is_same_v<T, ozaki_complex64_t>;
    const size_t n = count, k = width;
    const size_t bytes = k * sizeof(T);
    if (src_ld == k && dst_ld == k) {
        const size_t size = n * bytes;
        constexpr size_t chunk = 256 * 1024;
        if (parallel && size >= chunk) {
            ozaki_cpu_dispatch_apply(1 + (size - 1) / chunk, ^(size_t block) {
                const size_t offset = block * chunk;
                memcpy(reinterpret_cast<char *>(dst) + offset,
                       reinterpret_cast<const char *>(src) + offset, std::min(chunk, size - offset));
            });
        } else {
            memcpy(dst, src, size);
        }
        return;
    }
    auto rows = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) memcpy(dst + i * dst_ld, src + i * src_ld, bytes);
    };
    if (parallel && n * k >= 16384 && n >= 16) {
        const size_t step = std::max<size_t>(1, 16384 / k);
        ozaki_cpu_dispatch_apply(1 + (n - 1) / step, ^(size_t task) {
            rows(task * step, std::min(n, (task + 1) * step));
        });
    } else {
        rows(0, n);
    }
}

template<class T>
void pack_strided_to_tight(const T *src, int count, int width, int ld, T *dst) {
    copy_vectors(src, ld, dst, width, count, width);
}

template<class T>
void unpack_tight_to_strided(const T *src, int count, int width, T *dst, int ld) {
    copy_vectors(src, width, dst, ld, count, width);
}

template<class T>
void pack_subtile_to_tight(const T *src, int i, int j, int rows, int cols,
                           size_t rs, size_t cs, bool row_major, T *dst) {
    if (rows <= 0 || cols <= 0) return;
    const T *base = src + i * rs + j * cs;
    if (row_major) copy_vectors(base, rs, dst, cols, rows, cols);
    else copy_vectors(base, cs, dst, rows, cols, rows);
}

template<class T>
void unpack_tight_to_subtile(const T *src, T *dst, int i, int j, int rows, int cols,
                             size_t rs, size_t cs, bool row_major) {
    if (rows <= 0 || cols <= 0) return;
    T *base = dst + i * rs + j * cs;
    if (row_major) copy_vectors(src, cols, base, rs, rows, cols);
    else copy_vectors(src, rows, base, cs, cols, rows);
}

} // namespace ozaki
#endif
