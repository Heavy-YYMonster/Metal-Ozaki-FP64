// Dynamic coefficients depend only on dispatch-wide data. If they overflow,
// every lane rejects the same product. Compact stores can instead overflow
// in a single tile. Their flag is output-only until the dispatch completes.
template<class Scale>
inline bool mxp_scale_failed(device const Scale *s) {
    return atomic_load_explicit(&s->bad_flag, memory_order_relaxed) != 0u;
}

template<class Scale>
inline void mxp_fail_scale(device Scale *s) {
    atomic_store_explicit(&s->bad_flag, 1u, memory_order_relaxed);
}

/* Bijective 2D vertical band tile swizzle on [0, tiles_x) x [0, tiles_y). */
inline uint2 mxp_swizzle_tile_xy(uint2 tgid_xy, int tiles_x, int tiles_y, int swizzle_log2) {
    if (swizzle_log2 <= 0 || tiles_x <= 0 || tiles_y <= 0) {
        return tgid_xy;
    }
    const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
    const uint group_x = 1u << sw;
    const uint tx = (uint)tiles_x;
    const uint ty = (uint)tiles_y;

    const uint idx = tgid_xy.y * tx + tgid_xy.x;
    const uint band_tiles = ty * group_x;
    const uint band = idx / band_tiles;
    const uint band_x0 = band << sw;
    const uint in_band = idx - band * band_tiles;
    const uint band_w = (tx - band_x0 < group_x) ? (tx - band_x0) : group_x;

    const uint out_y = in_band / band_w;
    const uint out_x = band_x0 + (in_band - out_y * band_w);
    return uint2(out_x, out_y);
}

/* Bijective compact triangular tile mapping on [0, T*(T+1)/2) -> (tile_x, tile_y).
 * tile_x >= tile_y (ColMajor lower triangle i >= j). */
inline uint mxp_tri_col_prefix(uint k, uint T) {
    return k * T - ((k * (k - 1u)) >> 1);
}

inline uint2 mxp_swizzle_tri_xy(uint idx, int T_in, int swizzle_log2) {
    const uint T = (uint)T_in;
    uint out_x = 0u, out_y = 0u;
    if (swizzle_log2 <= 0) {
        uint y = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
        while (((y + 1u) * (y + 2u)) >> 1 <= idx) ++y;
        while ((y * (y + 1u)) >> 1 > idx) --y;
        out_y = y;
        out_x = idx - ((y * (y + 1u)) >> 1);
    } else {
        const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
        const uint W = 1u << sw;
        const float b_lin = float(2u * T + 1u);
        const float disc = max(0.0f, fma(b_lin, b_lin, -8.0f * float(idx)));
        uint k_est = (uint)max(0.0f, floor((b_lin - sqrt(disc)) * 0.5f));
        if (k_est >= T) k_est = T - 1u;
        uint band = k_est >> sw;
        const uint max_band = (T - 1u) >> sw;
        if (band > max_band) band = max_band;
        while (band < max_band && mxp_tri_col_prefix((band + 1u) << sw, T) <= idx) ++band;
        while (band > 0u && mxp_tri_col_prefix(band << sw, T) > idx) --band;

        const uint x0 = band << sw;
        const uint w_b = (T - x0 < W) ? (T - x0) : W;
        const uint in_band = idx - mxp_tri_col_prefix(x0, T);
        const uint diag_cnt = (w_b * (w_b + 1u)) >> 1;
        if (in_band < diag_cnt) {
            uint ly = (uint)floor((sqrt(fma(8.0f, float(in_band), 1.0f)) - 1.0f) * 0.5f);
            while (((ly + 1u) * (ly + 2u)) >> 1 <= in_band) ++ly;
            while ((ly * (ly + 1u)) >> 1 > in_band) --ly;
            const uint lx = in_band - ((ly * (ly + 1u)) >> 1);
            out_x = x0 + lx;
            out_y = x0 + ly;
        } else {
            const uint rem = in_band - diag_cnt;
            const uint row_off = rem / w_b;
            out_y = x0 + w_b + row_off;
            out_x = x0 + (rem - row_off * w_b);
        }
    }
    return uint2(out_y, out_x);
}

// Expand one compact lower-triangle index into a square tile or one
// half of a rectangular tile. The host supplies tgid.y for the two halves.
template <int SM, int SN>
inline uint2 mxp_rankk_tile(uint2 tgid, int rows, int cols, int swizzle) {
    if constexpr (SM == SN) {
        return mxp_swizzle_tri_xy(tgid.x, cols / SM, swizzle);
    } else if constexpr (SM == 2 * SN) {
        const uint2 tile = mxp_swizzle_tri_xy(tgid.x, cols / SM, swizzle);
        return uint2(tile.x * 2u + tgid.y, tile.y);
    } else if constexpr (SN == 2 * SM) {
        const uint2 tile = mxp_swizzle_tri_xy(tgid.x, cols / SN, swizzle);
        return uint2(tile.x, tile.y * 2u + tgid.y);
    } else {
        return mxp_swizzle_tile_xy(tgid, rows / SN, cols / SM, swizzle);
    }
}

// A simdgroup owns one column. Lanes apply disjoint pivot cycles to that
// column, refreshing the resident FP32 diagonal only in the lane that wrote it.
template <bool Planar, bool UpdateDiag, typename TC, typename Params>
inline void mxp_laswp_col(
    device TC *Cr, device TC *Ci,
    device const uint32_t *offsets, device const uint32_t *rows,
    constant Params &p, device float *diag_r, device float *diag_i,
    uint tgid, uint sg_id, uint sg_count, uint lane, uint sg_size)
{
    const uint col_idx = tgid * sg_count + sg_id;
    if (col_idx >= p.column_count) return;
    const uint column = (col_idx < p.first_col_count)
        ? (p.first_col + col_idx)
        : (p.second_col + (col_idx - p.first_col_count));
    const size_t col_off = (size_t)column * (size_t)p.ld;
    device TC *cr = Cr + col_off;
    if constexpr (Planar) Ci += col_off;
    bool diag_hit = false;
    for (uint c = lane; c < p.cycle_count; c += sg_size) {
        const uint begin = offsets[c];
        const uint end = offsets[c + 1u];
        uint row = rows[begin];
        if (UpdateDiag && row == column) diag_hit = true;
        const TC sr = cr[row];
        TC si;
        if constexpr (Planar) si = Ci[row];
        for (uint i = begin + 1u; i < end; ++i) {
            const uint next = rows[i];
            if (UpdateDiag && next == column) diag_hit = true;
            cr[row] = cr[next];
            if constexpr (Planar) Ci[row] = Ci[next];
            row = next;
        }
        cr[row] = sr;
        if constexpr (Planar) Ci[row] = si;
    }
    if (UpdateDiag && diag_hit) {
        diag_r[column] = static_cast<float>(cr[column]);
        if constexpr (Planar) diag_i[column] = static_cast<float>(Ci[column]);
    }
}

template <typename Element, typename Storage>
inline auto mxp_panel(device Storage *data, int stride, int rows) {
    return tensor<device Element, dextents<int32_t, 2>, tensor_inline>(
        data, dextents<int32_t, 2>(stride, rows));
}

template <typename CT>
inline void mxp_clear(thread CT &acc) {
    #pragma unroll
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    }
}

// The full-tile paths select their beta mode outside the unrolled loop.
// A zero beta must not fetch C, even in a masked edge tile.
enum class MxpBeta { Overwrite, Add, Scale, Dynamic };

template <MxpBeta Mode, typename T, typename Params>
inline float mxp_update(float alpha, float dot, device const T *C, size_t pos, constant Params &p) {
    if constexpr (Mode == MxpBeta::Overwrite) {
        return alpha * dot;
    } else if constexpr (Mode == MxpBeta::Add) {
        return fma(alpha, dot, static_cast<float>(C[pos]));
    } else {
        if constexpr (Mode == MxpBeta::Dynamic) {
            if (p.beta_mode == 1) return fma(alpha, dot, static_cast<float>(C[pos]));
            if (p.beta_mode == 0) return alpha * dot;
        }
        return fma(alpha, dot, p.beta * static_cast<float>(C[pos]));
    }
}
