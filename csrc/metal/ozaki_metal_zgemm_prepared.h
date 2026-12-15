#ifndef OZAKI_METAL_ZGEMM_PREPARED_H
#define OZAKI_METAL_ZGEMM_PREPARED_H

#include "ozaki_metal_zgemm_internal.h"

/* ============================================================================
 * Prepared-B ZGEMM Opaque Handle
 * ============================================================================ */

struct ozaki_metal_prepared_b_zgemm {
    ozaki_metal_ctx_t *ctx = nullptr;
    int order = OZAKI_ROW_MAJOR;
    int trans_b = OZAKI_NO_TRANS;
    int K = 0;
    int N = 0;
    int req_algo = OZAKI_ZGEMM_ALGO_AUTO;
    int s_2m = 0;
    int s_4m = 0;
    int crt_mode = OZAKI_CRT_LIMB16;
    int tile_n = 0;
    int n_pad = 0;
    int k_pad = 0;
    int b_phys_outer = 0;
    int b_phys_inner = 0;
    uint32_t b_tight_vec = 1u;
    uint32_t b_tight_elem = 1u;
    bool conj_b = false;
    int b_max_delta_bits = -1;
    bool has_2m = false;
    bool allow_lazy_4m = false;

    mutable std::mutex lazy_4m_mutex;
    mutable bool has_4m = false;
    mutable bool b_has_re = true;
    mutable bool b_has_im = true;
    mutable ozaki_metal_prepared_b_t *pb_re = nullptr;
    mutable ozaki_metal_prepared_b_t *pb_im = nullptr;

    ozaki_z2m_moduli_table_t ztbl = {};
    id<MTLBuffer> buf_B_mod_2m = nil;
    id<MTLBuffer> buf_nu_2m = nil;

    /* Page-aligned host snapshot of tight B (zero GPU mapping cost in prepare_b;
     * zero-copy wrapped via newBufferWithBytesNoCopy lazily if 4M is ever needed). */
    ozaki_complex64_t *b_z_tight_raw = nullptr;
    size_t b_z_tight_alloc_bytes = 0;
};

#endif /* OZAKI_METAL_ZGEMM_PREPARED_H */
