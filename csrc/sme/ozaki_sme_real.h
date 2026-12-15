#ifndef OZAKI_SME_REAL_H
#define OZAKI_SME_REAL_H

#include "ozaki_sme_lu.h"
#include "ozaki_cpu_blas.h"

#include <float.h>

#if OZAKI_SME_HAVE_GCD_NEON
/* The two real formats use the same 8 KiB threshold and four-column
 * unrolling. Copy scalar bits, including signed zero and NaN payloads. */
static inline void swap_cols(size_t c, size_t end, void *A, size_t stride,
                             int k1, int k2, const int *ipiv, size_t width) {
    if (stride < 8192) {
        for (; c + 4 <= end; c += 4) {
            unsigned char *base = (unsigned char *)A + c * stride;
            for (int i = k1; i < k2; ++i) {
                const int p = ipiv[i];
                if (p == i) continue;
                sme_swap_entry(base, i, p, width);
                sme_swap_entry(base + stride, i, p, width);
                sme_swap_entry(base + 2 * stride, i, p, width);
                sme_swap_entry(base + 3 * stride, i, p, width);
            }
        }
    }
    for (; c < end; ++c) {
        unsigned char *col = (unsigned char *)A + c * stride;
        for (int i = k1; i < k2; ++i) {
            if (ipiv[i] != i) sme_swap_entry(col, i, ipiv[i], width);
        }
    }
}

static inline int real_laswp(int n, void *A, int lda, int k1, int k2,
                             const int *ipiv, size_t width) {
    if (n <= 0 || k1 == k2) return 0;
    const size_t stride = (size_t)lda * width;
    const bool parallel = n >= 32 && (size_t)n * (k2 - k1) >= 65536;
    const size_t chunk = width == sizeof(float) ? SME_PANEL_TEAM : (n >= 2048 ? 32 : 16);
    sme_each_range(n, parallel, chunk, ^(size_t c, size_t end) {
        if (width == sizeof(float)) {
            swap_cols(c, end, A, stride, k1, k2, ipiv, sizeof(float));
        } else {
            swap_cols(c, end, A, stride, k1, k2, ipiv, sizeof(double));
        }
    });
    return 0;
}
#endif

#endif
