#ifndef OZAKI_CRT_EPILOGUE_METAL_H
#define OZAKI_CRT_EPILOGUE_METAL_H

inline void store_epilogue_quad_rowmajor(
    device uint2 *C_out, size_t c_base,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (ep.beta_kind == 0) {
        C_out[c_base + 0u] = r0;
        C_out[c_base + 1u] = r1;
        C_out[c_base + 2u] = r2;
        C_out[c_base + 3u] = r3;
    } else {
        C_out[c_base + 0u] = apply_beta_u2(r0, C_out[c_base + 0u], ep);
        C_out[c_base + 1u] = apply_beta_u2(r1, C_out[c_base + 1u], ep);
        C_out[c_base + 2u] = apply_beta_u2(r2, C_out[c_base + 2u], ep);
        C_out[c_base + 3u] = apply_beta_u2(r3, C_out[c_base + 3u], ep);
    }
}

inline void store_epilogue_quad_upper_rowmajor(
    device uint2 *C_out, size_t c_base, int row, int col0,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (col0 >= row) {
        store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
        return;
    }
    /* Diagonal quad: strictly skip col < row (never read or write). */
    if (ep.beta_kind == 0) {
        if (col0 + 1 >= row) C_out[c_base + 1u] = r1;
        if (col0 + 2 >= row) C_out[c_base + 2u] = r2;
        if (col0 + 3 >= row) C_out[c_base + 3u] = r3;
    } else {
        if (col0 + 1 >= row) C_out[c_base + 1u] = apply_beta_u2(r1, C_out[c_base + 1u], ep);
        if (col0 + 2 >= row) C_out[c_base + 2u] = apply_beta_u2(r2, C_out[c_base + 2u], ep);
        if (col0 + 3 >= row) C_out[c_base + 3u] = apply_beta_u2(r3, C_out[c_base + 3u], ep);
    }
}

inline uint2 crt_upper_tri_block_xy(uint idx) {
    uint ly = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
    while (((ly + 1u) * (ly + 2u)) >> 1 <= idx) ++ly;
    while ((ly * (ly + 1u)) >> 1 > idx) --ly;
    uint lx = idx - ((ly * (ly + 1u)) >> 1);
    return uint2(ly, lx); /* x = col_block = ly >= y = row_block = lx */
}

inline bool u2_is_nonfinite(uint2 v) {
    return (v.y & 0x7FF00000u) == 0x7FF00000u;
}

inline uint2 apply_beta_unit_u2(uint2 p_val, uint2 c0, int beta_kind) {
    uint2 d_val = (beta_kind == 2) ? uint2(c0.x, c0.y ^ 0x80000000u) : c0;
    return soft_f64_add_u2(p_val, d_val);
}

// The aligned path has already loaded the previous pair only when beta is nonzero.
#define OZAKI_CRT_APPLY_BETA_UNIT_PAIR(First, Second, Previous, BetaKind) \
    if (BetaKind != 0) {                                                 \
        First = apply_beta_unit_u2(First, Previous.xy, BetaKind);         \
        Second = apply_beta_unit_u2(Second, Previous.zw, BetaKind);       \
    }

inline bool store_epilogue_pow2_quad_rowmajor(
    device uint2 *C_out, size_t c_base,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    int beta_kind)
{
    if (beta_kind != 0) {
        r0 = apply_beta_unit_u2(r0, C_out[c_base + 0u], beta_kind);
        r1 = apply_beta_unit_u2(r1, C_out[c_base + 1u], beta_kind);
        r2 = apply_beta_unit_u2(r2, C_out[c_base + 2u], beta_kind);
        r3 = apply_beta_unit_u2(r3, C_out[c_base + 3u], beta_kind);
    }
    C_out[c_base + 0u] = r0;
    C_out[c_base + 1u] = r1;
    C_out[c_base + 2u] = r2;
    C_out[c_base + 3u] = r3;
    return u2_is_nonfinite(r0) || u2_is_nonfinite(r1) ||
           u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
}

inline bool store_epilogue_pow2_quad_upper_rowmajor(
    device uint2 *C_out, size_t c_base, int row, int col0,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    int beta_kind)
{
    if (col0 >= row) {
        return store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, beta_kind);
    }
    bool nf = false;
    if (col0 + 1 >= row) {
        uint2 v = (beta_kind == 0) ? r1 : apply_beta_unit_u2(r1, C_out[c_base + 1u], beta_kind);
        C_out[c_base + 1u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    if (col0 + 2 >= row) {
        uint2 v = (beta_kind == 0) ? r2 : apply_beta_unit_u2(r2, C_out[c_base + 2u], beta_kind);
        C_out[c_base + 2u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    if (col0 + 3 >= row) {
        uint2 v = (beta_kind == 0) ? r3 : apply_beta_unit_u2(r3, C_out[c_base + 3u], beta_kind);
        C_out[c_base + 3u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    return nf;
}

inline void store_colmajor_pow2_epilogue(
    threadgroup const uint2 sh[16][33],
    device uint2 *C_out,
    int M, int N, uint row_blk, uint col_blk,
    constant ozaki_mtl_crt_epilogue_t &ep,
    device atomic_uint *out_nf,
    uint lid)
{
    uint lr = lid & 31u;
    uint row_out = row_blk + lr;
    if (row_out >= (uint)M) return;
    uint sg_id = lid >> 5;
    const int bkind = ep.beta_kind;
    bool nf = false;
    #pragma unroll
    for (uint dc = 0u; dc < 4u; ++dc) {
        uint lc = (sg_id << 2) + dc;
        uint col_out = col_blk + lc;
        if (col_out < (uint)N) {
            uint2 r = sh[lc][lr];
            size_t c_idx = (size_t)col_out * (size_t)ep.c_col_stride + (size_t)row_out;
            if (bkind != 0) {
                r = apply_beta_unit_u2(r, C_out[c_idx], bkind);
            }
            C_out[c_idx] = r;
            nf = nf || u2_is_nonfinite(r);
        }
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

#endif
