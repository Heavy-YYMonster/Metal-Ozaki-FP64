#include <metal_stdlib>

using namespace metal;

/* ============================================================================
 * Pure-Dyadic Streaming Finite-Ring Smirnov <3, 3, 6; 40> Metal 4 Shaders
 * ============================================================================
 * Clean-room mathematical implementation over Z/mZ (odd m in [3, 255]) using
 * the balanced Smirnov (2013) / Dumas-Pernet-Sedoglavic <3, 3, 6; 40> bilinear
 * tensor:
 *   sum_{r=0}^{39} U[r] (x) V[r] (x) W[r] = 8 * <3, 3, 6>
 * where every entry of U, V, W lies strictly in {-1, 0, +1} and every odd
 * modulus m satisfies gcd(8, m) == 1.
 *
 * Five groups of eight products or ten groups of four share one W pass.
 *
 * Pure integer-only modular arithmetic (zero FP64, zero mulhi in reductions/halving).
 * Final division by 8 mod m uses exact 3-step branchless bit-shift halving:
 *   halve(x, m) = (x & 1) ? ((x + m) >> 1) : (x >> 1).
 */

#include "ozaki_fastmm_params.metal.h"

struct alignas(8) SmirChar8 {
    char4 v0;
    char4 v1;
};
static_assert(sizeof(SmirChar8) == 8, "SmirChar8 size mismatch");

/* Verified 5-group (B=8) Smirnov <3, 3, 6; 40> tables (sum == 8 * delta over Z). */
constant constexpr uint8_t kSmirnovUCnt[5] = {6, 6, 7, 7, 7};
constant constexpr uint8_t kSmirnovUBi[5][7] = {
    {0, 0, 1, 1, 2, 2, 0},
    {0, 0, 1, 1, 2, 2, 0},
    {0, 0, 1, 1, 2, 2, 2},
    {0, 0, 0, 1, 1, 2, 2},
    {0, 0, 1, 1, 1, 2, 2},
};
constant constexpr uint8_t kSmirnovUBk[5][7] = {
    {0, 2, 1, 2, 0, 1, 0},
    {0, 2, 1, 2, 0, 1, 0},
    {0, 2, 1, 2, 0, 1, 2},
    {0, 1, 2, 1, 2, 0, 1},
    {0, 2, 0, 1, 2, 0, 1},
};
constant constexpr int8_t kSmirnovUSign[5][8][7] = {
    {
        { 1, -1,  1, -1, -1,  1,  0},
        { 1,  1,  1, -1, -1, -1,  0},
        { 1,  1,  1,  1,  1, -1,  0},
        { 1, -1,  1,  1,  1,  1,  0},
        {-1, -1,  1, -1,  1,  1,  0},
        {-1, -1,  1,  1, -1,  1,  0},
        {-1,  1,  1, -1,  1, -1,  0},
        {-1,  1,  1,  1, -1, -1,  0},
    },
    {
        {-1,  1,  1, -1, -1,  1,  0},
        {-1, -1,  1,  1,  1, -1,  0},
        { 1,  1, -1,  1,  1,  1,  0},
        {-1,  1,  1,  1,  1,  1,  0},
        { 1,  1,  1,  1, -1,  1,  0},
        { 1,  1,  1, -1,  1,  1,  0},
        {-1,  1, -1, -1,  1,  1,  0},
        {-1,  1, -1,  1, -1,  1,  0},
    },
    {
        { 1,  1,  0,  0, -1,  0, -1},
        {-1, -1,  0,  0, -1,  0, -1},
        { 1, -1,  0,  0,  1,  0, -1},
        { 1, -1,  0,  0, -1,  0,  1},
        { 0,  0, -1,  1,  0, -1,  1},
        { 0,  0, -1, -1,  0, -1, -1},
        { 0,  0, -1, -1,  0,  1,  1},
        { 0,  0,  1, -1,  0, -1,  1},
    },
    {
        { 1,  1,  0,  0,  0, -1, -1},
        { 1, -1,  0,  0,  0,  1, -1},
        { 1,  1,  0,  0,  0,  1,  1},
        {-1,  1,  0,  0,  0,  1, -1},
        { 0,  1,  1,  1,  1,  0,  0},
        { 0, -1,  1,  1, -1,  0,  0},
        { 0,  1, -1,  1, -1,  0,  0},
        { 0, -1, -1,  1,  1,  0,  0},
    },
    {
        { 0,  0, -1, -1,  0, -1, -1},
        { 0,  0, -1,  1,  0, -1,  1},
        { 0,  0, -1,  1,  0,  1, -1},
        { 0,  0, -1, -1,  0,  1,  1},
        {-1,  1,  1,  0, -1,  0,  0},
        {-1, -1, -1,  0, -1,  0,  0},
        { 1, -1,  1,  0, -1,  0,  0},
        {-1, -1,  1,  0,  1,  0,  0},
    },
};

constant constexpr uint8_t kSmirnovVCnt[5] = {15, 15, 10, 10, 10};
constant constexpr uint8_t kSmirnovVBj[5][15] = {
    {0, 2, 3, 4, 5, 0, 1, 3, 4, 5, 0, 1, 3, 4, 5},
    {0, 1, 3, 4, 5, 0, 2, 3, 4, 5, 0, 2, 3, 4, 5},
    {3, 5, 1, 2, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0},
    {0, 4, 0, 1, 2, 3, 4, 5, 1, 2, 0, 0, 0, 0, 0},
    {0, 1, 2, 3, 4, 5, 0, 4, 3, 5, 0, 0, 0, 0, 0},
};
constant constexpr uint8_t kSmirnovVBk[5][15] = {
    {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2},
    {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2},
    {0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0},
    {0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 0, 0, 0, 0, 0},
};
constant constexpr int8_t kSmirnovVSign[5][8][15] = {
    {
        { 0, -1, -1, -1,  0,  0,  1,  0,  1, -1, -1, -1,  1,  0,  0},
        { 0, -1,  1,  1,  0,  0, -1,  0,  1, -1, -1,  1,  1,  0,  0},
        { 0, -1, -1,  1,  0,  0,  1,  0, -1, -1, -1,  1, -1,  0,  0},
        { 0,  1, -1,  1,  0,  0,  1,  0,  1,  1,  1,  1,  1,  0,  0},
        {-1,  1,  0,  0, -1, -1,  1,  1,  0,  0,  0, -1,  0,  1, -1},
        {-1,  1,  0,  0,  1,  1, -1,  1,  0,  0,  0, -1,  0,  1,  1},
        {-1, -1,  0,  0, -1,  1,  1, -1,  0,  0,  0, -1,  0, -1,  1},
        { 1,  1,  0,  0, -1,  1,  1,  1,  0,  0,  0,  1,  0,  1,  1},
    },
    {
        {-1, -1,  1,  0,  0,  1,  1,  0,  0,  1,  0, -1, -1, -1,  0},
        {-1,  1, -1,  0,  0,  1, -1,  0,  0, -1,  0, -1, -1,  1,  0},
        {-1,  1,  1,  0,  0, -1,  1,  0,  0, -1,  0, -1,  1,  1,  0},
        { 1,  1,  1,  0,  0,  1,  1,  0,  0, -1,  0,  1, -1,  1,  0},
        { 0, -1,  0,  1,  1,  0,  1,  1, -1,  0, -1,  1,  0,  0,  1},
        { 0,  1,  0, -1,  1,  0,  1, -1, -1,  0,  1, -1,  0,  0,  1},
        { 0, -1,  0, -1, -1,  0, -1,  1, -1,  0, -1, -1,  0,  0,  1},
        { 0, -1,  0, -1,  1,  0,  1,  1,  1,  0, -1, -1,  0,  0, -1},
    },
    {
        { 1,  1, -1,  1, -1,  1,  1,  1, -1,  1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1,  1, -1, -1,  1,  1,  1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1, -1, -1, -1, -1, -1, -1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1,  1,  1,  1, -1,  1, -1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1,  1,  1, -1, -1, -1,  1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1, -1, -1,  1, -1,  1,  1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  0,  0,  0,  0,  0},
    },
    {
        {-1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  0,  0,  0,  0,  0},
        {-1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  0,  0,  0,  0,  0},
        {-1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  0,  0,  0,  0,  0},
        { 1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  0,  0,  0,  0,  0},
        { 1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  0,  0,  0,  0,  0},
        {-1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  0,  0,  0,  0,  0},
        {-1, -1, -1,  1,  1,  1,  1, -1, -1, -1,  0,  0,  0,  0,  0},
        { 1,  1, -1,  1,  1, -1,  1,  1,  1,  1,  0,  0,  0,  0,  0},
    },
    {
        {-1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  0,  0,  0,  0,  0},
        {-1, -1,  1,  1,  1,  1,  1, -1, -1,  1,  0,  0,  0,  0,  0},
        {-1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  0,  0,  0,  0,  0},
        { 1, -1,  1, -1, -1, -1,  1, -1, -1,  1,  0,  0,  0,  0,  0},
        { 1,  1,  1, -1,  1,  1, -1,  1,  1, -1,  0,  0,  0,  0,  0},
        { 1, -1, -1, -1,  1,  1,  1, -1, -1,  1,  0,  0,  0,  0,  0},
        { 1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  0,  0,  0,  0,  0},
        {-1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  0,  0,  0,  0,  0},
    },
};

/* Four-product quads retain the order of the eight-product groups. */
template <int Capacity>
struct SmirnovQuadTable {
    uint8_t count[10];
    uint8_t row[10][Capacity];
    uint8_t inner[10][Capacity];
    int8_t sign[10][4][Capacity];
};

/* Each quad retains one half of a group's slots and omits all-zero columns.
 * Keep the original term order to preserve the staged accumulation schedule. */
template <int Capacity, int GroupCapacity>
constexpr SmirnovQuadTable<Capacity> make_smirnov_quad_table(
    constant const uint8_t (&count)[5],
    constant const uint8_t (&row)[5][GroupCapacity],
    constant const uint8_t (&inner)[5][GroupCapacity],
    constant const int8_t (&sign)[5][8][GroupCapacity])
{
    SmirnovQuadTable<Capacity> quad = {};
    for (int q = 0; q < 10; ++q) {
        const int group = q / 2;
        const int first_slot = (q % 2) * 4;
        for (int term = 0; term < count[group]; ++term) {
            bool active = false;
            for (int slot = 0; slot < 4; ++slot) {
                active |= sign[group][first_slot + slot][term] != 0;
            }
            if (active) {
                const int index = quad.count[q]++;
                quad.row[q][index] = row[group][term];
                quad.inner[q][index] = inner[group][term];
                for (int slot = 0; slot < 4; ++slot) {
                    quad.sign[q][slot][index] = sign[group][first_slot + slot][term];
                }
            }
        }
    }
    return quad;
}

constant constexpr auto kSmirnovQuadU = make_smirnov_quad_table<6>(
    kSmirnovUCnt, kSmirnovUBi, kSmirnovUBk, kSmirnovUSign);
constant constexpr auto kSmirnovQuadV = make_smirnov_quad_table<10>(
    kSmirnovVCnt, kSmirnovVBj, kSmirnovVBk, kSmirnovVSign);

constant constexpr uint8_t kSmirnovWCnt[5] = {15, 15, 10, 10, 10};
constant constexpr uint8_t kSmirnovWBi[5][15] = {
    {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2},
    {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2},
    {0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 0, 0, 0, 0, 0},
    {0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0},
};
constant constexpr uint8_t kSmirnovWBj[5][15] = {
    {0, 2, 3, 4, 5, 0, 1, 3, 4, 5, 0, 2, 3, 4, 5},
    {0, 1, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 3, 4, 5},
    {1, 2, 3, 5, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0},
    {0, 1, 2, 3, 4, 5, 0, 4, 1, 2, 0, 0, 0, 0, 0},
    {0, 4, 0, 1, 2, 3, 4, 5, 3, 5, 0, 0, 0, 0, 0},
};
constant constexpr int8_t kSmirnovWSign[5][15][8] = {
    {
        { 1, -1, -1, -1,  0,  0,  0,  0},
        {-1, -1, -1,  1, -1, -1,  1, -1},
        {-1,  1, -1, -1,  0,  0,  0,  0},
        { 0,  0,  0,  0, -1, -1, -1,  1},
        { 0,  0,  0,  0,  1, -1,  1,  1},
        { 1,  1, -1,  1,  0,  0,  0,  0},
        { 1, -1,  1,  1,  1, -1,  1,  1},
        { 0,  0,  0,  0,  1,  1, -1,  1},
        { 0,  0,  0,  0, -1,  1,  1,  1},
        {-1, -1, -1,  1,  0,  0,  0,  0},
        { 0,  0,  0,  0, -1,  1, -1, -1},
        { 1,  1, -1,  1,  1, -1, -1, -1},
        { 0,  0,  0,  0,  1,  1,  1, -1},
        { 1, -1,  1,  1,  0,  0,  0,  0},
        {-1,  1,  1,  1,  0,  0,  0,  0},
    },
    {
        { 0,  0,  0,  0, -1,  1, -1, -1},
        { 1, -1,  1, -1, -1,  1,  1,  1},
        {-1,  1,  1, -1,  0,  0,  0,  0},
        {-1, -1,  1,  1,  0,  0,  0,  0},
        { 0,  0,  0,  0,  1,  1,  1, -1},
        { 0,  0,  0,  0, -1, -1,  1, -1},
        { 1, -1, -1,  1,  1,  1,  1, -1},
        { 0,  0,  0,  0,  1, -1, -1, -1},
        { 1,  1,  1,  1,  0,  0,  0,  0},
        { 1, -1,  1, -1,  0,  0,  0,  0},
        { 1, -1, -1,  1,  0,  0,  0,  0},
        { 1,  1,  1,  1,  1,  1, -1,  1},
        { 0,  0,  0,  0,  1, -1,  1,  1},
        { 0,  0,  0,  0, -1, -1, -1,  1},
        { 1,  1, -1, -1,  0,  0,  0,  0},
    },
    {
        { 1,  1,  1, -1,  1, -1,  1,  1},
        { 1,  1,  1, -1,  1, -1,  1,  1},
        {-1, -1, -1,  1, -1,  1, -1, -1},
        { 1,  1,  1, -1,  1, -1,  1,  1},
        { 1, -1,  1,  1,  1,  1,  1, -1},
        {-1,  1,  1,  1,  1,  1, -1,  1},
        {-1,  1,  1,  1, -1, -1,  1, -1},
        {-1, -1,  1, -1, -1,  1,  1,  1},
        { 1, -1,  1,  1, -1, -1, -1,  1},
        {-1, -1,  1, -1,  1, -1, -1, -1},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
    },
    {
        {-1, -1, -1, -1,  1, -1, -1,  1},
        { 1,  1, -1, -1,  1, -1,  1, -1},
        {-1, -1,  1,  1,  1, -1,  1, -1},
        { 1, -1, -1,  1,  1,  1,  1,  1},
        {-1, -1, -1, -1, -1,  1,  1, -1},
        { 1, -1, -1,  1, -1, -1, -1, -1},
        { 1, -1,  1, -1,  1,  1, -1, -1},
        {-1,  1, -1,  1, -1, -1,  1,  1},
        {-1,  1, -1,  1, -1, -1,  1,  1},
        { 1, -1,  1, -1,  1,  1, -1, -1},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
    },
    {
        {-1,  1,  1,  1, -1, -1,  1,  1},
        {-1,  1,  1,  1, -1, -1,  1,  1},
        { 1,  1,  1, -1,  1, -1,  1, -1},
        { 1,  1, -1,  1,  1,  1,  1,  1},
        {-1, -1,  1, -1,  1,  1,  1,  1},
        { 1, -1,  1,  1, -1,  1,  1, -1},
        {-1, -1, -1,  1,  1, -1,  1, -1},
        { 1, -1,  1,  1,  1, -1, -1,  1},
        { 1, -1, -1, -1,  1,  1, -1, -1},
        { 1, -1, -1, -1,  1,  1, -1, -1},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  0,  0,  0},
    },
};

/* Verified 1-pass W table across all 40 permuted slots (max 24 nonzeros/output). */
struct SmirnovAll40Table {
    int8_t sign[40][18];
};

constexpr SmirnovAll40Table make_smirnov_all40_table() {
    SmirnovAll40Table table = {};
    for (int group = 0; group < 5; ++group) {
        for (int term = 0; term < kSmirnovWCnt[group]; ++term) {
            const int column = 6 * kSmirnovWBi[group][term] + kSmirnovWBj[group][term];
            for (int slot = 0; slot < 8; ++slot) {
                table.sign[8 * group + slot][column] = kSmirnovWSign[group][term][slot];
            }
        }
    }
    return table;
}

constant constexpr auto kSmirnovWAll40 = make_smirnov_all40_table();

/* Branchless centered modular reduction for at most 6 (U) or 10 (V) signed terms. */
template <int Terms>
inline char4 smirnov_center_reduce(short4 s, int16_t m) {
    const short4 mv = short4(m);
    const short4 h = short4(m >> 1);
    const short4 m2 = mv + mv;
    const short4 hm = h + mv;
    if constexpr (Terms == 10) {
        const short4 m4 = m2 + m2;
        const short4 h2m = h + m2;
        s = select(s, s - m4, s > h2m);
        s = select(s, s + m4, s < -h2m);
    }
    s = select(s, s - m2, s > hm);
    s = select(s, s + m2, s < -hm);
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

/* All-40 reducer: |s| <= 24*(m-1), so s + 24*m in [24, 48*m - 24] < 64*m <= 16320. */
inline ushort4 reduce_all40_u4(short4 s, uint16_t m) {
    const ushort4 mv  = ushort4(m);
    const ushort4 m2  = mv << 1;
    const ushort4 m4  = mv << 2;
    const ushort4 m8  = mv << 3;
    const ushort4 m16 = mv << 4;
    const ushort4 m32 = mv << 5;
    ushort4 u = ushort4(s + short4(m16 + m8));
    u = select(u, u - m32, u >= m32);
    u = select(u, u - m16, u >= m16);
    u = select(u, u - m8,  u >= m8);
    u = select(u, u - m4,  u >= m4);
    u = select(u, u - m2,  u >= m2);
    u = select(u, u - mv,  u >= mv);
    return u;
}

inline uint16_t reduce_all40_u1(int16_t s, uint16_t m) {
    const uint16_t m2  = m << 1;
    const uint16_t m4  = m << 2;
    const uint16_t m8  = m << 3;
    const uint16_t m16 = m << 4;
    const uint16_t m32 = m << 5;
    uint16_t u = (uint16_t)(s + (int16_t)(m16 + m8));
    if (u >= m32) u -= m32;
    if (u >= m16) u -= m16;
    if (u >= m8)  u -= m8;
    if (u >= m4)  u -= m4;
    if (u >= m2)  u -= m2;
    if (u >= m)   u -= m;
    return u;
}

/* Exact zero-mulhi modular halving & division by 8 for odd m in [3, 255]. */
inline ushort4 halve_mod_odd4(ushort4 x, ushort4 m) {
    return select(x >> 1u, (x + m) >> 1u, (x & ushort4(1u)) != ushort4(0u));
}

inline ushort4 div8_mod_odd4(ushort4 x, ushort4 m) {
    x = halve_mod_odd4(x, m);
    x = halve_mod_odd4(x, m);
    x = halve_mod_odd4(x, m);
    return x;
}

inline uint16_t halve_mod_odd1(uint16_t x, uint16_t m) {
    return ((x & 1u) != 0u) ? (uint16_t)((x + m) >> 1u) : (uint16_t)(x >> 1u);
}

inline uint16_t div8_mod_odd1(uint16_t x, uint16_t m) {
    x = halve_mod_odd1(x, m);
    x = halve_mod_odd1(x, m);
    x = halve_mod_odd1(x, m);
    return x;
}

template <bool BuildU, bool Quad, int Index>
constexpr int smirnov_term_count() {
    if constexpr (Quad) {
        return BuildU ? kSmirnovQuadU.count[Index] : kSmirnovQuadV.count[Index];
    } else {
        return BuildU ? kSmirnovUCnt[Index] : kSmirnovVCnt[Index];
    }
}

template <bool BuildU, bool Quad, int Index>
inline int smirnov_block_row(int term) {
    if constexpr (Quad) {
        return BuildU ? kSmirnovQuadU.row[Index][term] : kSmirnovQuadV.row[Index][term];
    } else {
        return BuildU ? kSmirnovUBi[Index][term] : kSmirnovVBj[Index][term];
    }
}

template <bool BuildU, bool Quad, int Index>
inline int smirnov_block_k(int term) {
    if constexpr (Quad) {
        return BuildU ? kSmirnovQuadU.inner[Index][term] : kSmirnovQuadV.inner[Index][term];
    } else {
        return BuildU ? kSmirnovUBk[Index][term] : kSmirnovVBk[Index][term];
    }
}

template <bool BuildU, bool Quad, int Index>
inline int8_t smirnov_build_sign(int slot, int term) {
    if constexpr (Quad) {
        return BuildU ? kSmirnovQuadU.sign[Index][slot][term] : kSmirnovQuadV.sign[Index][slot][term];
    } else {
        return BuildU ? kSmirnovUSign[Index][slot][term] : kSmirnovVSign[Index][slot][term];
    }
}

/* 8-byte coalesced U/V builder for the eight-slot group and four-slot quad. */
template <bool BuildU, bool Quad, int Index>
inline void smirnov_build_block(
    device const SmirChar8 *input,
    device SmirChar8 *output,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    constexpr int Slots = Quad ? 4 : 8;
    const int rows = BuildU ? p.mb : p.nb;
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int row_index  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || row_index >= rows || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int Terms = smirnov_term_count<BuildU, Quad, Index>();
    SmirChar8 blocks[Terms];
    #pragma unroll
    for (int j = 0; j < Terms; ++j) {
        const size_t row  = (size_t)smirnov_block_row<BuildU, Quad, Index>(j) * (size_t)rows + (size_t)row_index;
        const size_t col8 = (size_t)smirnov_block_k<BuildU, Quad, Index>(j) * (size_t)kb8 + (size_t)kk8;
        blocks[j] = input[plane_base8 + row * row_stride8 + col8];
    }

    const size_t slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t elem_off8    = (size_t)row_index * (size_t)kb8 + (size_t)kk8;
    const size_t wave_base    = (size_t)z * (size_t)Slots;

    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < Terms; ++j) {
            const int8_t sg = smirnov_build_sign<BuildU, Quad, Index>(slot, j);
            if (sg == 1) {
                s0 += short4(blocks[j].v0);
                s1 += short4(blocks[j].v1);
            } else if (sg == -1) {
                s0 -= short4(blocks[j].v0);
                s1 -= short4(blocks[j].v1);
            }
        }
        SmirChar8 out = {
            smirnov_center_reduce<BuildU ? 6 : 10>(s0, m),
            smirnov_center_reduce<BuildU ? 6 : 10>(s1, m)
        };
        output[(wave_base + (size_t)slot) * slot_stride8 + elem_off8] = out;
    }
}

template <int B, bool Vector4, typename Output>
inline void smirnov_reconstruct_w(
    device const uchar4 *products,
    device Output *output,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int nb4 = p.nb >> 2;
    const int jj4 = (int)gid.x;
    const int ii = (int)gid.y;
    const int z = (int)gid.z;
    if (jj4 >= nb4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const size_t slot_stride = (size_t)p.p_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)nb4 + (size_t)jj4;
    const size_t group_stride = (size_t)p.num_slices * (size_t)B;
    const size_t slice_off = (size_t)z * (size_t)B;

    short4 acc[18];
    #pragma unroll
    for (int c = 0; c < 18; ++c) acc[c] = short4(0);

    #pragma unroll
    for (int r = 0; r < 40; ++r) {
        const int group = r / B;
        const int slot = r - group * B;
        const size_t plane = (size_t)group * group_stride + slice_off + (size_t)slot;
        const short4 v = short4(products[plane * slot_stride + elem]);
        #pragma unroll
        for (int c = 0; c < 18; ++c) {
            const int8_t sg = kSmirnovWAll40.sign[r][c];
            if (sg == 1) acc[c] += v;
            else if (sg == -1) acc[c] -= v;
        }
    }

    const int width = Vector4 ? p.N >> 2 : p.N;
    const size_t base = (size_t)t * (size_t)p.M * (size_t)width;

    #pragma unroll
    for (int c = 0; c < 18; ++c) {
        const int bi = c / 6;
        const int bj = c - bi * 6;
        const int row = bi * p.mb + ii;
        if constexpr (Vector4) {
            const int col4 = bj * nb4 + jj4;
            if (row < p.M && col4 < width) {
                const ushort4 u = div8_mod_odd4(reduce_all40_u4(acc[c], m), ushort4(m));
                output[base + (size_t)row * (size_t)width + (size_t)col4] = uchar4(u);
            }
        } else {
            const int col = bj * p.nb + (jj4 << 2);
            if (row >= p.M || col >= width) continue;
            const size_t off = base + (size_t)row * (size_t)width + (size_t)col;
            const int16_t a_arr[4] = {acc[c].x, acc[c].y, acc[c].z, acc[c].w};
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                if (col + lane < width) {
                    output[off + (size_t)lane] =
                        (uint8_t)div8_mod_odd1(reduce_all40_u1(a_arr[lane], m), m);
                }
            }
        }
    }
}

kernel void smirnov_reconstruct_w_all40_b8_vec4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w<8, true>(P_in4, C_rem4, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b4_vec4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w<4, true>(P_in4, C_rem4, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b8(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w<8, false>(P_in4, C_rem, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w<4, false>(P_in4, C_rem, moduli_u32, p, gid);
}


// Keep the group index static so the compiler folds the signed sparse tables.
#define OZAKI_SMIRNOV_BUILD(Name, U, Quad, Index)                         \
    kernel void Name(                                                     \
        device const SmirChar8 *src [[buffer(0)]],                        \
        device SmirChar8 *dst [[buffer(1)]],                              \
        constant uint *moduli [[buffer(2)]],                              \
        constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],             \
        uint3 gid [[thread_position_in_grid]])                            \
    { smirnov_build_block<U, Quad, Index>(src, dst, moduli, p, gid); }

OZAKI_SMIRNOV_BUILD(smirnov_build_u_g0, true, false, 0)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_g0, false, false, 0)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_g1, true, false, 1)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_g1, false, false, 1)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_g2, true, false, 2)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_g2, false, false, 2)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_g3, true, false, 3)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_g3, false, false, 3)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_g4, true, false, 4)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_g4, false, false, 4)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q0, true, true, 0)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q0, false, true, 0)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q1, true, true, 1)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q1, false, true, 1)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q2, true, true, 2)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q2, false, true, 2)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q3, true, true, 3)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q3, false, true, 3)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q4, true, true, 4)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q4, false, true, 4)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q5, true, true, 5)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q5, false, true, 5)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q6, true, true, 6)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q6, false, true, 6)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q7, true, true, 7)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q7, false, true, 7)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q8, true, true, 8)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q8, false, true, 8)
OZAKI_SMIRNOV_BUILD(smirnov_build_u_q9, true, true, 9)
OZAKI_SMIRNOV_BUILD(smirnov_build_v_q9, false, true, 9)
#undef OZAKI_SMIRNOV_BUILD
