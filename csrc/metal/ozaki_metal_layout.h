#ifndef OZAKI_METAL_LAYOUT_H
#define OZAKI_METAL_LAYOUT_H

#include "ozaki.h"
#include "ozaki_zgemm.h"
#include "../ozaki_matrix_span.h"
#include <algorithm>
#include <type_traits>

namespace __attribute__((visibility("hidden"))) ozaki {

template<class T>
struct GemmLayout {
    int a_phys_outer, a_phys_inner, b_phys_outer, b_phys_inner, c_phys_outer, c_phys_inner;
    // Row i of op(A) and column j of op(B) are vectors along K.
    uint32_t a_vec_stride, a_elem_stride, b_vec_stride, b_elem_stride;
    uint32_t c_row_stride, c_col_stride;
    bool a_k_contig, b_k_contig, c_row_major, conj_a, conj_b;

    bool init(int order, int ta, int tb, int m, int n, int k, int lda, int ldb, int ldc,
              bool check_ab = true) {
        constexpr bool complex_input = std::is_same_v<T, ozaki_complex64_t>;
        auto valid = [](int t) {
            return t == OZAKI_NO_TRANS || t == OZAKI_TRANS || (complex_input && t == OZAKI_CONJ_TRANS);
        };
        if ((order != OZAKI_ROW_MAJOR && order != OZAKI_COL_MAJOR) ||
            !valid(ta) || !valid(tb) || m < 0 || n < 0 || k < 0) return false;

        c_row_major = order == OZAKI_ROW_MAJOR;
        conj_a = ta == OZAKI_CONJ_TRANS;
        conj_b = tb == OZAKI_CONJ_TRANS;
        a_k_contig = c_row_major == (ta == OZAKI_NO_TRANS);
        b_k_contig = c_row_major != (tb == OZAKI_NO_TRANS);
        a_phys_outer = a_k_contig ? m : k;
        a_phys_inner = a_k_contig ? k : m;
        b_phys_outer = b_k_contig ? n : k;
        b_phys_inner = b_k_contig ? k : n;
        c_phys_outer = c_row_major ? m : n;
        c_phys_inner = c_row_major ? n : m;
        a_vec_stride = a_k_contig ? lda : 1;
        a_elem_stride = a_k_contig ? 1 : lda;
        b_vec_stride = b_k_contig ? ldb : 1;
        b_elem_stride = b_k_contig ? 1 : ldb;
        c_row_stride = c_row_major ? ldc : 1;
        c_col_stride = c_row_major ? 1 : ldc;

        // The complex API permits unused operands to have no backing storage.
        if (complex_input && (!m || !n)) return true;
        if (ldc < std::max(1, c_phys_inner)) return false;
        if (complex_input && (!check_ab || !k)) return true;
        return lda >= std::max(1, a_phys_inner) && ldb >= std::max(1, b_phys_inner);
    }

    static bool span(int count, int width, int ld, size_t *bytes) {
        return ozaki_matrix_span_bytes(count, width, ld, sizeof(T), bytes);
    }

    static bool overlaps(const void *a, int na, int wa, int lda, size_t bytes_a,
                         const void *b, int nb, int wb, int ldb, size_t bytes_b) {
        return ozaki_matrices_overlap_strided(a, na, wa, lda, bytes_a,
                                              b, nb, wb, ldb, bytes_b, sizeof(T));
    }
};

} // namespace ozaki
#endif
