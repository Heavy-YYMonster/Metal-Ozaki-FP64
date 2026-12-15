#include "ozaki_oracle.h"

#include "ozaki_cpu_threads.h"

#ifdef OZAKI_USE_OPENMP
#include <omp.h>
#endif

static void encode_rows_range(
    size_t row_start, size_t row_end, int cols,
    const double *A, const int32_t *row_shifts,
    int s, const uint16_t *moduli,
    int8_t *out_planes, int total_rows, int use_u32_bitops) {
    size_t cols_sz = (size_t)cols;
    size_t total_rows_sz = (size_t)total_rows;
    for (size_t i = row_start; i < row_end; i++) {
        int32_t sh = row_shifts ? row_shifts[i] : 0;
        const double *arow = &A[i * cols_sz];
        for (size_t k = 0; k < cols_sz; k++) {
            int8_t res[OZAKI_MAX_MODULI] = {0};
            int rc = use_u32_bitops
                ? ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(arow[k]), sh, s, moduli,
                                            res, NULL, NULL, NULL)
                : ozaki_native_f64_encode_elem(arow[k], sh, s, moduli,
                                               res, NULL, NULL, NULL);
            if (rc != 0) {
                memset(res, 0, sizeof(res));
            }
            for (int t = 0; t < s; t++) {
                out_planes[((size_t)t * total_rows_sz + i) * cols_sz + k] = res[t];
            }
        }
    }
}

void ozaki_encode_matrix_cpu(
    int rows, int cols,
    const double *A,
    const int32_t *row_shifts,
    int s, const uint16_t *moduli,
    int8_t *out_planes,
    int use_u32_bitops,
    int use_openmp) {
    if (rows <= 0 || cols <= 0 || !A || !moduli || !out_planes || s <= 0 || s > OZAKI_MAX_MODULI) {
        return;
    }

#ifdef OZAKI_USE_OPENMP
    if (use_openmp) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < rows; i++) {
            encode_rows_range((size_t)i, (size_t)i + 1U, cols, A, row_shifts, s, moduli, out_planes, rows, use_u32_bitops);
        }
        return;
    }
#else
    (void)use_openmp;
#endif

    const size_t chunk = 16U;
    const size_t rows_sz = (size_t)rows;
    size_t nchunks = (rows_sz + chunk - 1U) / chunk;
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t c) {
        size_t r0 = c * chunk;
        size_t r1 = (rows_sz - r0 < chunk) ? rows_sz : (r0 + chunk);
        encode_rows_range(r0, r1, cols, A, row_shifts, s, moduli, out_planes, rows, use_u32_bitops);
    });
}
