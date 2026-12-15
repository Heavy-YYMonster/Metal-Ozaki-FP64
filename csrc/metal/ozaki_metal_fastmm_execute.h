#ifndef OZAKI_METAL_FASTMM_EXECUTE_H
#define OZAKI_METAL_FASTMM_EXECUTE_H

#include "ozaki_metal_fastmm_encode.h"
#include <cmath>
#include <type_traits>

namespace ozaki_fastmm_host {

inline bool zero(double x) { return x == 0; }
inline bool zero(ozaki_complex64_t x) { return x.re == 0 && x.im == 0; }
inline bool finite_value(double x) { return std::isfinite(x); }
inline bool finite_value(ozaki_complex64_t x) {
    return std::isfinite(x.re) && std::isfinite(x.im);
}

template <class T>
bool all_finite(const T *x, int rows, int cols, int stride) {
    for (int i = 0; i < rows; ++i) {
        const T *row = x + size_t(i) * stride;
        for (int j = 0; j < cols; ++j) {
            if (!finite_value(row[j])) return false;
        }
    }
    return true;
}

template <class T>
struct Problem {
    static constexpr bool complex = std::is_same_v<T, ozaki_complex64_t>;
    Shape d;
    T alpha;
    const T *a;
    int lda;
    const T *b;
    int ldb;
    T beta;
    T *c;
    int ldc;
    int s;
};

struct Direct {
    id<MTLBuffer> a, b, c;
};

struct __attribute__((visibility("hidden"))) ExecutionContext {
    const Runtime &rt;
    SmirnovMetalState &st;
    const Limits &limits;
    const FastMMPlan &plan;
    const Direct &direct;
    FastMMWorkspace &workspace;
    ozaki_smirnov_info_t *info;

    template <class T>
    int execute(const Problem<T> &job) const;
};

} // namespace ozaki_fastmm_host

#endif
