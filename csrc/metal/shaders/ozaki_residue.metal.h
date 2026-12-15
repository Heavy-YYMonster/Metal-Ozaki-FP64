#ifndef OZAKI_RESIDUE_METAL_H
#define OZAKI_RESIDUE_METAL_H

/* For 2 <= m <= 256 and 0 <= x < 2^32, floor((2^32-1)/m) gives a
 * quotient estimate at most one below floor(x/m). A single subtraction
 * corrects the remainder. */
struct ReciprocalTable { uint value[257]; };

constexpr ReciprocalTable make_reciprocal_table() {
    ReciprocalTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 0xffffffffu / m;
    return table;
}

constant constexpr ReciprocalTable mod_reciprocal = make_reciprocal_table();

/* Precomputed 2^31 mod m for branchless signed int32 modular reduction:
 * as_type<uint>(x) ^ 0x80000000u equals x + 2^31 exactly for every int32_t x
 * including INT32_MIN (-2^31 -> 0). Subtracting bias mod m recovers x mod m. */
struct ModBiasTable { uint value[257]; };

constexpr ModBiasTable make_mod_bias_table() {
    ModBiasTable table = {};
    for (uint m = 2; m <= 255; ++m) table.value[m] = 0x80000000u % m;
    return table;
}

constant constexpr ModBiasTable mod_bias_i32 = make_mod_bias_table();

inline uint reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint pow2_mod_u32(int exp, uint m, uint reciprocal) {
    uint result = 1u, base = 2u;
    for (uint e = (uint)exp; e; e >>= 1) {
        if (e & 1u) result = reduce_u32(result * base, m, reciprocal);
        base = reduce_u32(base * base, m, reciprocal);
    }
    return result;
}

inline int8_t center_mod_u8(uint r, uint m) {
    uint half_ceil = (m + 1u) >> 1u;
    if (r >= half_ceil) {
        return (int8_t)((int32_t)r - (int32_t)m);
    }
    return (int8_t)r;
}

inline int8_t center_i32_odd_fast(int p, int m_i, float inv_m, int hc) {
    int q = (int)rint(float(p) * inv_m);
    int r = p - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)r;
}

inline uint2 swizzle_tile_xy(uint2 tgid_xy, int tiles_n, int tiles_m, int swizzle_log2) {
    if (swizzle_log2 <= 0 || tiles_n <= 0 || tiles_m <= 0) {
        return tgid_xy;
    }
    const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
    const uint group_n = 1u << sw;
    const uint tn = (uint)tiles_n;
    const uint tm = (uint)tiles_m;

    const uint idx = tgid_xy.y * tn + tgid_xy.x;
    const uint band_tiles = tm * group_n;
    const uint band = idx / band_tiles;
    const uint band_x0 = band << sw;
    const uint in_band = idx - band * band_tiles;
    const uint band_w = (tn - band_x0 < group_n) ? (tn - band_x0) : group_n;

    const uint out_y = in_band / band_w;
    const uint out_x = band_x0 + (in_band - out_y * band_w);
    return uint2(out_x, out_y);
}

#endif
