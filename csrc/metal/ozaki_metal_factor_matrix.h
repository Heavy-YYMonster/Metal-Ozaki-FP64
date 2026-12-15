#ifndef OZAKI_METAL_FACTOR_MATRIX_H
#define OZAKI_METAL_FACTOR_MATRIX_H

#include "ozaki_metal_common.h"
#include "ozaki_metal_internal.h"
#include "../ozaki_matrix_span.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace solver {

template<class T>
bool valid_span(const T *p, int rows, int cols, int ld, size_t &bytes) {
    return p && rows > 0 && cols > 0 && ld >= rows &&
           ozaki_matrix_span_bytes(cols, rows, ld, sizeof(T), &bytes) &&
           bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}

template<class T>
bool disjoint(const T *a, int rows_a, int cols_a, int lda,
              const T *b, int rows_b, int cols_b, int ldb) {
    size_t span_a, span_b;
    return valid_span(a, rows_a, cols_a, lda, span_a) &&
           valid_span(b, rows_b, cols_b, ldb, span_b) &&
           !ozaki_matrices_overlap_strided(a, cols_a, rows_a, lda, span_a,
                                           b, cols_b, rows_b, ldb, span_b, sizeof(T));
}

// The matrix owns staging storage until every asynchronous job has drained.
template<class T>
class FactorMatrix {
    static constexpr bool real = std::is_same_v<T, double>;
    T *caller = nullptr;
    int rows = 0, cols = 0, caller_ld = 0;
    bool lower_only = false;
    void *storage = nullptr;

    void copy_columns(T *dst, size_t ldd, const T *src, size_t lds) const {
        for (int j = 0; j < cols; ++j) {
            const size_t start = lower_only ? j : 0;
            std::memcpy(dst + j * ldd + start, src + j * lds + start, (rows - start) * sizeof(T));
        }
    }

public:
    T *work_ptr = nullptr;
    int work_ld = 0;
    id<MTLBuffer> work_buf = nil;

    FactorMatrix() = default;
    FactorMatrix(const FactorMatrix &) = delete;
    FactorMatrix &operator=(const FactorMatrix &) = delete;
    ~FactorMatrix() {
        work_buf = nil;
        std::free(storage);
    }

    bool staged() const { return storage != nullptr; }
    bool nocopy_active() const { return work_buf && !staged(); }

    int init(ozaki_metal_ctx_t *ctx, bool want_metal, bool gpu_may_run,
             int m, int n, T *a, int ld, bool lower) {
        work_ptr = caller = a;
        work_ld = caller_ld = ld;
        rows = m;
        cols = n;
        lower_only = lower;
        if (!want_metal || m <= 0 || n <= 0) return 0;
        id<MTLDevice> dev = ozaki_metal_get_device(ctx);
        if (!dev) return real ? -1 : -3;

        // Caller storage ends at the last active element, without trailing padding.
        size_t span;
        if (!valid_span(a, m, n, ld, span)) return -2;
        work_buf = ozaki_mtl_wrap_nocopy_buffer(dev, a, span);
        if (work_buf || !gpu_may_run) return 0;

        // Real factors are tight. Complex factors start each column on a 128-byte boundary.
        work_ld = real ? m : ozaki_mtl_round_up_i(m, 8);
        size_t bytes;
        const size_t page = ozaki_mtl_host_page_size();
        if (!ozaki_mtl_checked_size(SIZE_MAX - (page - 1), sizeof(T), {work_ld, n}, bytes))
            return -2;
        const size_t capacity = ((bytes + page - 1) / page) * page;
        if (capacity > dev.maxBufferLength) return -2;
        void *memory = nullptr;
        if (posix_memalign(&memory, page, capacity) != 0 || !memory) return -2;
        storage = memory;
        work_buf = ozaki_mtl_wrap_nocopy_buffer(dev, memory, capacity);
        if (!work_buf) return -2;
        work_ptr = static_cast<T *>(memory);
        copy_columns(work_ptr, work_ld, caller, caller_ld);
        if (real && capacity > bytes)
            std::memset(static_cast<uint8_t *>(memory) + bytes, 0, capacity - bytes);
        return 0;
    }

    void copy_back() const {
        if (staged()) copy_columns(caller, caller_ld, work_ptr, work_ld);
    }
};

} // namespace solver
} // namespace ozaki

#endif
