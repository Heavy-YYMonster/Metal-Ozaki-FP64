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
 * Round 8 Wave 2 upgrades:
 * - Skewed plane strides (+4096 B) to eliminate power-of-2 L1/L2/DRAM bank aliasing.
 * - 8-byte (2 x char4) coalesced U/V bursts and 8-byte (2 x uchar4) W accum bursts.
 * - Full B in {8 (5 groups), 4 (10 quads), 2 (20 SLC-resident pairs)} coverage.
 * - 3-quad ring P_lo/P_hi streaming accum_w_pair_g0..g4 for barrier-free 2-bank overlap.
 * - Order B Fused 2-Level Smirnov <3,3,6;40> (x) Winograd <2,2,2;7> (<6,6,12;280>):
 *   zero intermediate U/V/P buffers, single tgid.z = B*7 NAX dispatch, 0% bloat at 12K.
 *
 * Pure integer-only modular arithmetic (zero FP64, zero mulhi in reductions/halving).
 * Final division by 8 mod m uses exact 3-step branchless bit-shift halving:
 *   halve(x, m) = (x & 1) ? ((x + m) >> 1) : (x >> 1).
 */

typedef struct {
    uint64_t src_base4;         /* starting char4 offset in A_mod/B_mod */
    uint64_t src_plane_stride4; /* char4 stride between slices (multi-slice wave) */
    uint64_t dst_plane_stride4; /* char4 stride between output U/V planes (with +4KB skew!) */
    uint64_t p_plane_stride4;   /* uchar4 stride between P / Q_wino planes (with +4KB skew!) */
    int32_t  M;                 /* logical M of C_rem */
    int32_t  N;                 /* logical N of C_rem */
    int32_t  mb;                /* sub-block M (1-lvl: M_sm=3*mb; 2-lvl: m2=mb, M_pad=6*mb) */
    int32_t  nb;                /* sub-block N (1-lvl: N_sm=6*nb; 2-lvl: n2=nb, N_pad=12*nb) */
    int32_t  kb;                /* sub-block K (1-lvl: K_sm=3*kb; 2-lvl: k2=kb, K_pad=6*kb) */
    int32_t  src_row_stride4;   /* row stride in char4 of input operand */
    int32_t  slice_begin;       /* first slice index in moduli_u32 / C_rem */
    int32_t  num_slices;        /* odd slices processed concurrently in this wave */
    int32_t  wino_ep_mode;      /* reserved */
    int32_t  c_row_off;         /* reserved */
    int32_t  c_col_off;         /* reserved */
    int32_t  pad0;
} ozaki_mtl_smirnov_params_t;

static_assert(sizeof(ozaki_mtl_smirnov_params_t) == 80,
              "ozaki_mtl_smirnov_params_t size mismatch");

struct alignas(8) SmirChar8 {
    char4 v0;
    char4 v1;
};
static_assert(sizeof(SmirChar8) == 8, "SmirChar8 size mismatch");

struct alignas(8) SmirUchar8 {
    uchar4 v0;
    uchar4 v1;
};
static_assert(sizeof(SmirUchar8) == 8, "SmirUchar8 size mismatch");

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

/* Verified 10-quad (B=4) U/V tables in the identical 40-term permutation order
 * (also generates 20 pairs B=2 via compile-time Half in {0, 1}). */
constant constexpr uint8_t kSmirnovQuadUCnt[10] = {6, 6, 6, 6, 4, 4, 4, 4, 4, 4};
constant constexpr uint8_t kSmirnovQuadUBi[10][6] = {
    {0, 0, 1, 1, 2, 2},
    {0, 0, 1, 1, 2, 2},
    {0, 0, 1, 1, 2, 2},
    {0, 0, 1, 1, 2, 2},
    {0, 0, 2, 2, 0, 0},
    {1, 1, 2, 2, 0, 0},
    {0, 0, 2, 2, 0, 0},
    {0, 0, 1, 1, 0, 0},
    {1, 1, 2, 2, 0, 0},
    {0, 0, 1, 1, 0, 0},
};
constant constexpr uint8_t kSmirnovQuadUBk[10][6] = {
    {0, 2, 1, 2, 0, 1},
    {0, 2, 1, 2, 0, 1},
    {0, 2, 1, 2, 0, 1},
    {0, 2, 1, 2, 0, 1},
    {0, 2, 0, 2, 0, 0},
    {1, 2, 1, 2, 0, 0},
    {0, 1, 0, 1, 0, 0},
    {1, 2, 1, 2, 0, 0},
    {0, 1, 0, 1, 0, 0},
    {0, 2, 0, 2, 0, 0},
};
constant constexpr int8_t kSmirnovQuadUSign[10][4][6] = {
    {
        { 1, -1,  1, -1, -1,  1},
        { 1,  1,  1, -1, -1, -1},
        { 1,  1,  1,  1,  1, -1},
        { 1, -1,  1,  1,  1,  1},
    },
    {
        {-1, -1,  1, -1,  1,  1},
        {-1, -1,  1,  1, -1,  1},
        {-1,  1,  1, -1,  1, -1},
        {-1,  1,  1,  1, -1, -1},
    },
    {
        {-1,  1,  1, -1, -1,  1},
        {-1, -1,  1,  1,  1, -1},
        { 1,  1, -1,  1,  1,  1},
        {-1,  1,  1,  1,  1,  1},
    },
    {
        { 1,  1,  1,  1, -1,  1},
        { 1,  1,  1, -1,  1,  1},
        {-1,  1, -1, -1,  1,  1},
        {-1,  1, -1,  1, -1,  1},
    },
    {
        { 1,  1, -1, -1,  0,  0},
        {-1, -1, -1, -1,  0,  0},
        { 1, -1,  1, -1,  0,  0},
        { 1, -1, -1,  1,  0,  0},
    },
    {
        {-1,  1, -1,  1,  0,  0},
        {-1, -1, -1, -1,  0,  0},
        {-1, -1,  1,  1,  0,  0},
        { 1, -1, -1,  1,  0,  0},
    },
    {
        { 1,  1, -1, -1,  0,  0},
        { 1, -1,  1, -1,  0,  0},
        { 1,  1,  1,  1,  0,  0},
        {-1,  1,  1, -1,  0,  0},
    },
    {
        { 1,  1,  1,  1,  0,  0},
        {-1,  1,  1, -1,  0,  0},
        { 1, -1,  1, -1,  0,  0},
        {-1, -1,  1,  1,  0,  0},
    },
    {
        {-1, -1, -1, -1,  0,  0},
        {-1,  1, -1,  1,  0,  0},
        {-1,  1,  1, -1,  0,  0},
        {-1, -1,  1,  1,  0,  0},
    },
    {
        {-1,  1,  1, -1,  0,  0},
        {-1, -1, -1, -1,  0,  0},
        { 1, -1,  1, -1,  0,  0},
        {-1, -1,  1,  1,  0,  0},
    },
};

constant constexpr uint8_t kSmirnovQuadVCnt[10] = {9, 9, 9, 9, 10, 10, 10, 10, 10, 10};
constant constexpr uint8_t kSmirnovQuadVBj[10][10] = {
    {2, 3, 4, 1, 4, 5, 0, 1, 3, 0},
    {0, 2, 5, 0, 1, 3, 1, 4, 5, 0},
    {0, 1, 3, 0, 2, 5, 2, 3, 4, 0},
    {1, 4, 5, 2, 3, 4, 0, 2, 5, 0},
    {3, 5, 1, 2, 0, 1, 2, 3, 4, 5},
    {3, 5, 1, 2, 0, 1, 2, 3, 4, 5},
    {0, 4, 0, 1, 2, 3, 4, 5, 1, 2},
    {0, 4, 0, 1, 2, 3, 4, 5, 1, 2},
    {0, 1, 2, 3, 4, 5, 0, 4, 3, 5},
    {0, 1, 2, 3, 4, 5, 0, 4, 3, 5},
};
constant constexpr uint8_t kSmirnovQuadVBk[10][10] = {
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 0},
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 0},
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 0},
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 0},
    {0, 0, 1, 1, 2, 2, 2, 2, 2, 2},
    {0, 0, 1, 1, 2, 2, 2, 2, 2, 2},
    {0, 0, 1, 1, 1, 1, 1, 1, 2, 2},
    {0, 0, 1, 1, 1, 1, 1, 1, 2, 2},
    {0, 0, 0, 0, 0, 0, 1, 1, 2, 2},
    {0, 0, 0, 0, 0, 0, 1, 1, 2, 2},
};
constant constexpr int8_t kSmirnovQuadVSign[10][4][10] = {
    {
        {-1, -1, -1,  1,  1, -1, -1, -1,  1,  0},
        {-1,  1,  1, -1,  1, -1, -1,  1,  1,  0},
        {-1, -1,  1,  1, -1, -1, -1,  1, -1,  0},
        { 1, -1,  1,  1,  1,  1,  1,  1,  1,  0},
    },
    {
        {-1,  1, -1, -1,  1,  1, -1,  1, -1,  0},
        {-1,  1,  1,  1, -1,  1, -1,  1,  1,  0},
        {-1, -1, -1,  1,  1, -1, -1, -1,  1,  0},
        { 1,  1, -1,  1,  1,  1,  1,  1,  1,  0},
    },
    {
        {-1, -1,  1,  1,  1,  1, -1, -1, -1,  0},
        {-1,  1, -1,  1, -1, -1, -1, -1,  1,  0},
        {-1,  1,  1, -1,  1, -1, -1,  1,  1,  0},
        { 1,  1,  1,  1,  1, -1,  1, -1,  1,  0},
    },
    {
        {-1,  1,  1,  1,  1, -1, -1,  1,  1,  0},
        { 1, -1,  1,  1, -1, -1,  1, -1,  1,  0},
        {-1, -1, -1, -1,  1, -1, -1, -1,  1,  0},
        {-1, -1,  1,  1,  1,  1, -1, -1, -1,  0},
    },
    {
        { 1,  1, -1,  1, -1,  1,  1,  1, -1,  1},
        { 1,  1, -1,  1,  1, -1, -1,  1,  1,  1},
        { 1,  1, -1,  1, -1, -1, -1, -1, -1, -1},
        { 1,  1, -1,  1,  1,  1,  1, -1,  1, -1},
    },
    {
        { 1,  1, -1,  1,  1,  1, -1, -1, -1,  1},
        { 1,  1, -1,  1, -1, -1,  1, -1,  1,  1},
        { 1,  1, -1,  1,  1, -1,  1,  1, -1, -1},
        { 1,  1, -1,  1, -1,  1, -1,  1,  1, -1},
    },
    {
        {-1, -1, -1,  1, -1,  1, -1,  1, -1, -1},
        {-1, -1,  1, -1,  1,  1,  1,  1, -1, -1},
        {-1, -1, -1, -1,  1, -1, -1, -1, -1, -1},
        { 1,  1, -1, -1,  1,  1, -1,  1,  1,  1},
    },
    {
        { 1,  1,  1,  1,  1,  1, -1, -1,  1,  1},
        {-1, -1,  1,  1,  1, -1, -1,  1, -1, -1},
        {-1, -1, -1,  1,  1,  1,  1, -1, -1, -1},
        { 1,  1, -1,  1,  1, -1,  1,  1,  1,  1},
    },
    {
        {-1, -1,  1, -1,  1, -1, -1,  1,  1, -1},
        {-1, -1,  1,  1,  1,  1,  1, -1, -1,  1},
        {-1,  1, -1, -1,  1, -1,  1, -1, -1,  1},
        { 1, -1,  1, -1, -1, -1,  1, -1, -1,  1},
    },
    {
        { 1,  1,  1, -1,  1,  1, -1,  1,  1, -1},
        { 1, -1, -1, -1,  1,  1,  1, -1, -1,  1},
        { 1,  1,  1,  1,  1, -1,  1, -1, -1,  1},
        {-1,  1,  1, -1, -1,  1,  1, -1, -1,  1},
    },
};

/* Streaming 5-group W tables */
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
constant constexpr uint8_t kSmirnovWFirst[5][15] = {
    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
    {0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};
constant constexpr uint8_t kSmirnovWLast[5][15] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
    {0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0},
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
constant constexpr int8_t kSmirnovWAll40[40][18] = {
    { 1,  0, -1, -1,  0,  0,  1,  1,  0,  0,  0, -1,  0,  0,  1,  0,  1, -1},
    {-1,  0, -1,  1,  0,  0,  1, -1,  0,  0,  0, -1,  0,  0,  1,  0, -1,  1},
    {-1,  0, -1, -1,  0,  0, -1,  1,  0,  0,  0, -1,  0,  0, -1,  0,  1,  1},
    {-1,  0,  1, -1,  0,  0,  1,  1,  0,  0,  0,  1,  0,  0,  1,  0,  1,  1},
    { 0,  0, -1,  0, -1,  1,  0,  1,  0,  1, -1,  0, -1,  0,  1,  1,  0,  0},
    { 0,  0, -1,  0, -1, -1,  0, -1,  0,  1,  1,  0,  1,  0, -1,  1,  0,  0},
    { 0,  0,  1,  0, -1,  1,  0,  1,  0, -1,  1,  0, -1,  0, -1,  1,  0,  0},
    { 0,  0, -1,  0,  1,  1,  0,  1,  0,  1,  1,  0, -1,  0, -1, -1,  0,  0},
    { 0,  1,  0, -1, -1,  0,  0,  0,  1,  0,  1,  1,  1,  1,  0,  0,  0,  1},
    { 0, -1,  0,  1, -1,  0,  0,  0, -1,  0,  1, -1, -1,  1,  0,  0,  0,  1},
    { 0,  1,  0,  1,  1,  0,  0,  0, -1,  0,  1,  1, -1,  1,  0,  0,  0, -1},
    { 0, -1,  0, -1,  1,  0,  0,  0,  1,  0,  1, -1,  1,  1,  0,  0,  0, -1},
    {-1, -1,  0,  0,  0,  1, -1,  0,  1,  1,  0,  0,  0,  1,  0,  1, -1,  0},
    { 1,  1,  0,  0,  0,  1, -1,  0,  1, -1,  0,  0,  0,  1,  0, -1, -1,  0},
    {-1,  1,  0,  0,  0,  1,  1,  0,  1, -1,  0,  0,  0, -1,  0,  1, -1,  0},
    {-1,  1,  0,  0,  0, -1, -1,  0, -1, -1,  0,  0,  0,  1,  0,  1,  1,  0},
    { 0,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  1,  1, -1, -1, -1,  1, -1},
    { 0,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  1, -1,  1,  1, -1, -1, -1},
    { 0,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  1,  1,  1,  1,  1,  1,  1},
    { 0, -1, -1,  0,  0,  0,  0,  0,  0,  1,  0, -1,  1,  1,  1, -1,  1, -1},
    { 0,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  1,  1,  1, -1, -1, -1,  1},
    { 0, -1, -1,  0,  0,  0,  0,  0,  0,  1,  0, -1,  1,  1, -1,  1, -1, -1},
    { 0,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  1,  1, -1,  1,  1, -1, -1},
    { 0,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  1, -1,  1, -1,  1,  1, -1},
    {-1,  1, -1,  1, -1,  1,  1,  0,  0,  0, -1,  0,  0, -1,  1,  0,  0,  0},
    {-1,  1, -1, -1, -1, -1, -1,  0,  0,  0,  1,  0,  0,  1, -1,  0,  0,  0},
    {-1, -1,  1, -1, -1, -1,  1,  0,  0,  0, -1,  0,  0, -1,  1,  0,  0,  0},
    {-1, -1,  1,  1, -1,  1, -1,  0,  0,  0,  1,  0,  0,  1, -1,  0,  0,  0},
    { 1,  1,  1,  1, -1, -1,  1,  0,  0,  0, -1,  0,  0, -1,  1,  0,  0,  0},
    {-1, -1, -1,  1,  1, -1,  1,  0,  0,  0, -1,  0,  0, -1,  1,  0,  0,  0},
    {-1,  1,  1,  1,  1, -1, -1,  0,  0,  0,  1,  0,  0,  1, -1,  0,  0,  0},
    { 1, -1, -1,  1, -1, -1, -1,  0,  0,  0,  1,  0,  0,  1, -1,  0,  0,  0},
    {-1,  0,  0,  0, -1,  0,  1,  1, -1,  1, -1,  1,  0,  0,  0,  1,  0,  1},
    { 1,  0,  0,  0,  1,  0,  1,  1, -1, -1, -1, -1,  0,  0,  0, -1,  0, -1},
    { 1,  0,  0,  0,  1,  0,  1, -1,  1,  1, -1,  1,  0,  0,  0, -1,  0, -1},
    { 1,  0,  0,  0,  1,  0, -1,  1, -1,  1,  1,  1,  0,  0,  0, -1,  0, -1},
    {-1,  0,  0,  0, -1,  0,  1,  1,  1, -1,  1,  1,  0,  0,  0,  1,  0,  1},
    {-1,  0,  0,  0, -1,  0, -1,  1,  1,  1, -1, -1,  0,  0,  0,  1,  0,  1},
    { 1,  0,  0,  0,  1,  0,  1,  1,  1,  1,  1, -1,  0,  0,  0, -1,  0, -1},
    { 1,  0,  0,  0,  1,  0, -1,  1,  1, -1, -1,  1,  0,  0,  0, -1,  0, -1},
};

/* Branchless centered modular reducers (zero mulhi). */
inline char4 center_reduce_k2_s4(short4 s, int16_t m) {
    const short4 mv = short4(m);
    const short4 h  = short4(m >> 1);
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

inline char4 center_reduce_k6_s4(short4 s, int16_t m) {
    const short4 mv = short4(m);
    const short4 m2 = mv + mv;
    const short4 h  = short4(m >> 1);
    const short4 hm = h + mv;
    s = select(s, s - m2, s > hm);
    s = select(s, s + m2, s < -hm);
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

inline char4 center_reduce_k10_s4(short4 s, int16_t m) {
    const short4 mv  = short4(m);
    const short4 m2  = mv + mv;
    const short4 m4  = m2 + m2;
    const short4 h   = short4(m >> 1);
    const short4 hm  = h + mv;
    const short4 h2m = h + m2;
    s = select(s, s - m4, s > h2m);
    s = select(s, s + m4, s < -h2m);
    s = select(s, s - m2, s > hm);
    s = select(s, s + m2, s < -hm);
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

/* Branchless non-negative reductions (zero mulhi). */
inline ushort4 reduce_accum_u4(short4 s, uint16_t m) {
    const ushort4 mv  = ushort4(m);
    const ushort4 m2  = mv << 1;
    const ushort4 m4  = mv << 2;
    const ushort4 m8  = mv << 3;
    const ushort4 m16 = mv << 4;
    ushort4 u = ushort4(s + short4(m8));
    u = select(u, u - m16, u >= m16);
    u = select(u, u - m8,  u >= m8);
    u = select(u, u - m4,  u >= m4);
    u = select(u, u - m2,  u >= m2);
    u = select(u, u - mv,  u >= mv);
    return u;
}

inline uint16_t reduce_accum_u1(int16_t s, uint16_t m) {
    const uint16_t m2  = m << 1;
    const uint16_t m4  = m << 2;
    const uint16_t m8  = m << 3;
    const uint16_t m16 = m << 4;
    uint16_t u = (uint16_t)(s + (int16_t)m8);
    if (u >= m16) u -= m16;
    if (u >= m8)  u -= m8;
    if (u >= m4)  u -= m4;
    if (u >= m2)  u -= m2;
    if (u >= m)   u -= m;
    return u;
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

inline ushort4 add_mod_u4(ushort4 a, ushort4 b, ushort4 mv) {
    ushort4 s = a + b;
    return select(s, s - mv, s >= mv);
}

inline ushort4 sub_mod_u4(ushort4 a, ushort4 b, ushort4 mv) {
    return select(a + mv - b, a - b, a >= b);
}

inline uint16_t add_mod_u1(uint16_t a, uint16_t b, uint16_t m) {
    uint16_t s = (uint16_t)(a + b);
    return (s >= m) ? (uint16_t)(s - m) : s;
}

inline uint16_t sub_mod_u1(uint16_t a, uint16_t b, uint16_t m) {
    return (a >= b) ? (uint16_t)(a - b) : (uint16_t)(a + m - b);
}

/* ============================================================================
 * Stage 1A (B=8): 8-Byte Coalesced Build U_group8 & V_group8
 * ============================================================================ */
template <int G>
inline void smirnov_build_u_impl(
    device const SmirChar8 *A_in8,
    device SmirChar8 *U_out8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t a_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t a_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int UC = (int)kSmirnovUCnt[G];
    SmirChar8 a_blk[UC];
    #pragma unroll
    for (int j = 0; j < UC; ++j) {
        const size_t row  = (size_t)kSmirnovUBi[G][j] * (size_t)p.mb + (size_t)ii;
        const size_t col8 = (size_t)kSmirnovUBk[G][j] * (size_t)kb8 + (size_t)kk8;
        a_blk[j] = A_in8[a_plane_base8 + row * a_row_stride8 + col8];
    }

    const size_t u_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t u_elem_off8    = (size_t)ii * (size_t)kb8 + (size_t)kk8;
    const size_t u_wave_base    = (size_t)z * 8u;

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const int8_t sg = kSmirnovUSign[G][slot][j];
            if (sg == 1) {
                s0 += short4(a_blk[j].v0);
                s1 += short4(a_blk[j].v1);
            } else if (sg == -1) {
                s0 -= short4(a_blk[j].v0);
                s1 -= short4(a_blk[j].v1);
            }
        }
        SmirChar8 out = { center_reduce_k6_s4(s0, m), center_reduce_k6_s4(s1, m) };
        U_out8[(u_wave_base + (size_t)slot) * u_slot_stride8 + u_elem_off8] = out;
    }
}

template <int G>
inline void smirnov_build_v_impl(
    device const SmirChar8 *B_in8,
    device SmirChar8 *V_out8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int jj  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || jj >= p.nb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t b_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t b_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int VC = (int)kSmirnovVCnt[G];
    SmirChar8 b_blk[VC];
    #pragma unroll
    for (int j = 0; j < VC; ++j) {
        const size_t row  = (size_t)kSmirnovVBj[G][j] * (size_t)p.nb + (size_t)jj;
        const size_t col8 = (size_t)kSmirnovVBk[G][j] * (size_t)kb8 + (size_t)kk8;
        b_blk[j] = B_in8[b_plane_base8 + row * b_row_stride8 + col8];
    }

    const size_t v_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t v_elem_off8    = (size_t)jj * (size_t)kb8 + (size_t)kk8;
    const size_t v_wave_base    = (size_t)z * 8u;

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const int8_t sg = kSmirnovVSign[G][slot][j];
            if (sg == 1) {
                s0 += short4(b_blk[j].v0);
                s1 += short4(b_blk[j].v1);
            } else if (sg == -1) {
                s0 -= short4(b_blk[j].v0);
                s1 -= short4(b_blk[j].v1);
            }
        }
        SmirChar8 out = { center_reduce_k10_s4(s0, m), center_reduce_k10_s4(s1, m) };
        V_out8[(v_wave_base + (size_t)slot) * v_slot_stride8 + v_elem_off8] = out;
    }
}

/* ============================================================================
 * Stage 1B (B=4): 8-Byte Coalesced 10-Quad Build U & V
 * ============================================================================ */
template <int Q>
inline void smirnov_build_u_quad_impl(
    device const SmirChar8 *A_in8,
    device SmirChar8 *U_out8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t a_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t a_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int UC = (int)kSmirnovQuadUCnt[Q];
    SmirChar8 a_blk[UC];
    #pragma unroll
    for (int j = 0; j < UC; ++j) {
        const size_t row  = (size_t)kSmirnovQuadUBi[Q][j] * (size_t)p.mb + (size_t)ii;
        const size_t col8 = (size_t)kSmirnovQuadUBk[Q][j] * (size_t)kb8 + (size_t)kk8;
        a_blk[j] = A_in8[a_plane_base8 + row * a_row_stride8 + col8];
    }

    const size_t u_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t u_elem_off8    = (size_t)ii * (size_t)kb8 + (size_t)kk8;
    const size_t u_wave_base    = (size_t)z * 4u;

    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const int8_t sg = kSmirnovQuadUSign[Q][slot][j];
            if (sg == 1) {
                s0 += short4(a_blk[j].v0);
                s1 += short4(a_blk[j].v1);
            } else if (sg == -1) {
                s0 -= short4(a_blk[j].v0);
                s1 -= short4(a_blk[j].v1);
            }
        }
        SmirChar8 out = { center_reduce_k6_s4(s0, m), center_reduce_k6_s4(s1, m) };
        U_out8[(u_wave_base + (size_t)slot) * u_slot_stride8 + u_elem_off8] = out;
    }
}

template <int Q>
inline void smirnov_build_v_quad_impl(
    device const SmirChar8 *B_in8,
    device SmirChar8 *V_out8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int jj  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || jj >= p.nb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t b_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t b_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int VC = (int)kSmirnovQuadVCnt[Q];
    SmirChar8 b_blk[VC];
    #pragma unroll
    for (int j = 0; j < VC; ++j) {
        const size_t row  = (size_t)kSmirnovQuadVBj[Q][j] * (size_t)p.nb + (size_t)jj;
        const size_t col8 = (size_t)kSmirnovQuadVBk[Q][j] * (size_t)kb8 + (size_t)kk8;
        b_blk[j] = B_in8[b_plane_base8 + row * b_row_stride8 + col8];
    }

    const size_t v_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t v_elem_off8    = (size_t)jj * (size_t)kb8 + (size_t)kk8;
    const size_t v_wave_base    = (size_t)z * 4u;

    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const int8_t sg = kSmirnovQuadVSign[Q][slot][j];
            if (sg == 1) {
                s0 += short4(b_blk[j].v0);
                s1 += short4(b_blk[j].v1);
            } else if (sg == -1) {
                s0 -= short4(b_blk[j].v0);
                s1 -= short4(b_blk[j].v1);
            }
        }
        SmirChar8 out = { center_reduce_k10_s4(s0, m), center_reduce_k10_s4(s1, m) };
        V_out8[(v_wave_base + (size_t)slot) * v_slot_stride8 + v_elem_off8] = out;
    }
}

/* ============================================================================
 * Stage 1C (B=2): 8-Byte Coalesced 20-Pair SLC-Resident Build U & V
 * (Derived at compile time from kSmirnovQuad tables — zero extra constant tables)
 * ============================================================================ */
template <int Q, int Half>
inline void smirnov_build_u_pair_impl(
    device const SmirChar8 *A_in8,
    device SmirChar8 *U_out8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t a_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t a_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int UC = (int)kSmirnovQuadUCnt[Q];
    constexpr int s_base = Half * 2;
    short4 acc0_a = short4(0), acc0_b = short4(0);
    short4 acc1_a = short4(0), acc1_b = short4(0);

    #pragma unroll
    for (int j = 0; j < UC; ++j) {
        const int8_t sg0 = kSmirnovQuadUSign[Q][s_base + 0][j];
        const int8_t sg1 = kSmirnovQuadUSign[Q][s_base + 1][j];
        if (sg0 != 0 || sg1 != 0) {
            const size_t row  = (size_t)kSmirnovQuadUBi[Q][j] * (size_t)p.mb + (size_t)ii;
            const size_t col8 = (size_t)kSmirnovQuadUBk[Q][j] * (size_t)kb8 + (size_t)kk8;
            const SmirChar8 v = A_in8[a_plane_base8 + row * a_row_stride8 + col8];
            const short4 v0 = short4(v.v0);
            const short4 v1 = short4(v.v1);
            if (sg0 == 1)      { acc0_a += v0; acc0_b += v1; }
            else if (sg0 == -1){ acc0_a -= v0; acc0_b -= v1; }
            if (sg1 == 1)      { acc1_a += v0; acc1_b += v1; }
            else if (sg1 == -1){ acc1_a -= v0; acc1_b -= v1; }
        }
    }

    const size_t u_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t u_elem_off8    = (size_t)ii * (size_t)kb8 + (size_t)kk8;
    const size_t u_wave_base    = (size_t)z * 2u;

    SmirChar8 o0 = { center_reduce_k6_s4(acc0_a, m), center_reduce_k6_s4(acc0_b, m) };
    SmirChar8 o1 = { center_reduce_k6_s4(acc1_a, m), center_reduce_k6_s4(acc1_b, m) };
    U_out8[(u_wave_base + 0u) * u_slot_stride8 + u_elem_off8] = o0;
    U_out8[(u_wave_base + 1u) * u_slot_stride8 + u_elem_off8] = o1;
}

template <int Q, int Half>
inline void smirnov_build_v_pair_impl(
    device const SmirChar8 *B_in8,
    device SmirChar8 *V_out8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int jj  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || jj >= p.nb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t b_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t b_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    constexpr int VC = (int)kSmirnovQuadVCnt[Q];
    constexpr int s_base = Half * 2;
    short4 acc0_a = short4(0), acc0_b = short4(0);
    short4 acc1_a = short4(0), acc1_b = short4(0);

    #pragma unroll
    for (int j = 0; j < VC; ++j) {
        const int8_t sg0 = kSmirnovQuadVSign[Q][s_base + 0][j];
        const int8_t sg1 = kSmirnovQuadVSign[Q][s_base + 1][j];
        if (sg0 != 0 || sg1 != 0) {
            const size_t row  = (size_t)kSmirnovQuadVBj[Q][j] * (size_t)p.nb + (size_t)jj;
            const size_t col8 = (size_t)kSmirnovQuadVBk[Q][j] * (size_t)kb8 + (size_t)kk8;
            const SmirChar8 v = B_in8[b_plane_base8 + row * b_row_stride8 + col8];
            const short4 v0 = short4(v.v0);
            const short4 v1 = short4(v.v1);
            if (sg0 == 1)      { acc0_a += v0; acc0_b += v1; }
            else if (sg0 == -1){ acc0_a -= v0; acc0_b -= v1; }
            if (sg1 == 1)      { acc1_a += v0; acc1_b += v1; }
            else if (sg1 == -1){ acc1_a -= v0; acc1_b -= v1; }
        }
    }

    const size_t v_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t v_elem_off8    = (size_t)jj * (size_t)kb8 + (size_t)kk8;
    const size_t v_wave_base    = (size_t)z * 2u;

    SmirChar8 o0 = { center_reduce_k10_s4(acc0_a, m), center_reduce_k10_s4(acc0_b, m) };
    SmirChar8 o1 = { center_reduce_k10_s4(acc1_a, m), center_reduce_k10_s4(acc1_b, m) };
    V_out8[(v_wave_base + 0u) * v_slot_stride8 + v_elem_off8] = o0;
    V_out8[(v_wave_base + 1u) * v_slot_stride8 + v_elem_off8] = o1;
}

/* ============================================================================
 * Stage 3A: Single-Pass All-40 W Reconstruction (1-level Smirnov, B in {2,4,8})
 * ============================================================================ */
template <int B>
inline void smirnov_reconstruct_w_all40_vec4_impl(
    device const uchar4 *P_in4,
    device uchar4 *C_rem4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int nb4 = p.nb >> 2;
    const int jj4 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (jj4 >= nb4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const ushort4 mv = ushort4(m);

    const size_t p_slot_stride4 = (size_t)p.p_plane_stride4;
    const size_t p_elem_off4    = (size_t)ii * (size_t)nb4 + (size_t)jj4;
    const size_t g_plane_stride = (size_t)p.num_slices * (size_t)B;
    const size_t z_plane_off    = (size_t)z * (size_t)B;

    short4 acc[18];
    #pragma unroll
    for (int c = 0; c < 18; ++c) acc[c] = short4(0);

    #pragma unroll
    for (int r = 0; r < 40; ++r) {
        const int g_idx = r / B;
        const int sub   = r - g_idx * B;
        const size_t plane = (size_t)g_idx * g_plane_stride + z_plane_off + (size_t)sub;
        const short4 pv    = short4(P_in4[plane * p_slot_stride4 + p_elem_off4]);
        #pragma unroll
        for (int c = 0; c < 18; ++c) {
            const int8_t sg = kSmirnovWAll40[r][c];
            if (sg == 1) {
                acc[c] += pv;
            } else if (sg == -1) {
                acc[c] -= pv;
            }
        }
    }

    const int n4 = p.N >> 2;
    const size_t c_plane_base4 = (size_t)t * (size_t)p.M * (size_t)n4;

    #pragma unroll
    for (int c = 0; c < 18; ++c) {
        const int bi   = c / 6;
        const int bj   = c - bi * 6;
        const int row  = bi * p.mb + ii;
        const int col4 = bj * nb4 + jj4;
        if (row < p.M && col4 < n4) {
            const ushort4 u = div8_mod_odd4(reduce_all40_u4(acc[c], m), mv);
            C_rem4[c_plane_base4 + (size_t)row * (size_t)n4 + (size_t)col4] = uchar4(u);
        }
    }
}

template <int B>
inline void smirnov_reconstruct_w_all40_impl(
    device const uchar4 *P_in4,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int nb4 = p.nb >> 2;
    const int jj4 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (jj4 >= nb4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t p_slot_stride4 = (size_t)p.p_plane_stride4;
    const size_t p_elem_off4    = (size_t)ii * (size_t)nb4 + (size_t)jj4;
    const size_t g_plane_stride = (size_t)p.num_slices * (size_t)B;
    const size_t z_plane_off    = (size_t)z * (size_t)B;

    short4 acc[18];
    #pragma unroll
    for (int c = 0; c < 18; ++c) acc[c] = short4(0);

    #pragma unroll
    for (int r = 0; r < 40; ++r) {
        const int g_idx = r / B;
        const int sub   = r - g_idx * B;
        const size_t plane = (size_t)g_idx * g_plane_stride + z_plane_off + (size_t)sub;
        const short4 pv    = short4(P_in4[plane * p_slot_stride4 + p_elem_off4]);
        #pragma unroll
        for (int c = 0; c < 18; ++c) {
            const int8_t sg = kSmirnovWAll40[r][c];
            if (sg == 1) {
                acc[c] += pv;
            } else if (sg == -1) {
                acc[c] -= pv;
            }
        }
    }

    const size_t c_plane_base = (size_t)t * (size_t)p.M * (size_t)p.N;

    #pragma unroll
    for (int c = 0; c < 18; ++c) {
        const int bi  = c / 6;
        const int bj  = c - bi * 6;
        const int row = bi * p.mb + ii;
        const int col = bj * p.nb + (jj4 << 2);
        if (row >= p.M || col >= p.N) continue;
        const size_t c_off = c_plane_base + (size_t)row * (size_t)p.N + (size_t)col;
        const int16_t a_arr[4] = {acc[c].x, acc[c].y, acc[c].z, acc[c].w};
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            if (col + lane < p.N) {
                C_rem[c_off + (size_t)lane] =
                    (uint8_t)div8_mod_odd1(reduce_all40_u1(a_arr[lane], m), m);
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
    smirnov_reconstruct_w_all40_vec4_impl<8>(P_in4, C_rem4, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b4_vec4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_vec4_impl<4>(P_in4, C_rem4, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b2_vec4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_vec4_impl<2>(P_in4, C_rem4, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b8(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_impl<8>(P_in4, C_rem, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_impl<4>(P_in4, C_rem, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b2(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_impl<2>(P_in4, C_rem, moduli_u32, p, gid);
}

/* ============================================================================
 * Stage 3B: Streaming 5-Group W Accumulate (B=8 single-buf AND B=4 3-quad ring)
 * Includes 4-byte (vec4), 8-byte (vec8), and general unaligned byte-safe paths.
 * ============================================================================ */
template <int G, bool SplitPair>
inline void smirnov_accum_w_impl(
    device const uchar4 *P_lo4,
    device const uchar4 *P_hi4,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int nb4 = p.nb >> 2;
    const int jj4 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (jj4 >= nb4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const ushort4 mv = ushort4(m);

    const size_t p_slot_stride4 = (size_t)p.p_plane_stride4;
    const size_t p_elem_off4    = (size_t)ii * (size_t)nb4 + (size_t)jj4;

    short4 p_blk[8];
    if (!SplitPair) {
        const size_t p_wave_base = (size_t)z * 8u;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            p_blk[slot] = short4(P_lo4[(p_wave_base + (size_t)slot) * p_slot_stride4 + p_elem_off4]);
        }
    } else {
        const size_t p_wave_base = (size_t)z * 4u;
        #pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            p_blk[slot]     = short4(P_lo4[(p_wave_base + (size_t)slot) * p_slot_stride4 + p_elem_off4]);
            p_blk[slot + 4] = short4(P_hi4[(p_wave_base + (size_t)slot) * p_slot_stride4 + p_elem_off4]);
        }
    }

    const size_t c_plane_base = (size_t)t * (size_t)p.M * (size_t)p.N;
    const bool aligned4 = ((p.N & 3) == 0);

    constexpr int WC = (int)kSmirnovWCnt[G];
    #pragma unroll
    for (int wi = 0; wi < WC; ++wi) {
        const int row = (int)kSmirnovWBi[G][wi] * p.mb + ii;
        const int col = (int)kSmirnovWBj[G][wi] * p.nb + (jj4 << 2);
        if (row >= p.M || col >= p.N) continue;

        short4 acc = short4(0);
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int8_t sg = kSmirnovWSign[G][wi][slot];
            if (sg == 1) {
                acc += p_blk[slot];
            } else if (sg == -1) {
                acc -= p_blk[slot];
            }
        }

        const bool is_first = (kSmirnovWFirst[G][wi] != 0u);
        const bool is_last  = (kSmirnovWLast[G][wi]  != 0u);
        const size_t c_off  = c_plane_base + (size_t)row * (size_t)p.N + (size_t)col;

        if (aligned4 && col + 3 < p.N) {
            device uchar4 *c_ptr4 = reinterpret_cast<device uchar4 *>(C_rem + c_off);
            if (!is_first) {
                acc += short4(*c_ptr4);
            }
            ushort4 u = reduce_accum_u4(acc, m);
            if (is_last) {
                u = div8_mod_odd4(u, mv);
            }
            *c_ptr4 = uchar4(u);
        } else {
            const int16_t a_arr[4] = {acc.x, acc.y, acc.z, acc.w};
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                if (col + lane < p.N) {
                    int16_t v = a_arr[lane];
                    if (!is_first) {
                        v = (int16_t)(v + (int16_t)C_rem[c_off + (size_t)lane]);
                    }
                    uint16_t u = reduce_accum_u1(v, m);
                    if (is_last) {
                        u = div8_mod_odd1(u, m);
                    }
                    C_rem[c_off + (size_t)lane] = (uint8_t)u;
                }
            }
        }
    }
}

template <int G, bool SplitPair>
inline void smirnov_accum_w_vec4_impl(
    device const uchar4 *P_lo4,
    device const uchar4 *P_hi4,
    device uchar4 *C_rem4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int nb4 = p.nb >> 2;
    const int jj4 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (jj4 >= nb4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const ushort4 mv = ushort4(m);

    const size_t p_slot_stride4 = (size_t)p.p_plane_stride4;
    const size_t p_elem_off4    = (size_t)ii * (size_t)nb4 + (size_t)jj4;

    short4 p_blk[8];
    if (!SplitPair) {
        const size_t p_wave_base = (size_t)z * 8u;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            p_blk[slot] = short4(P_lo4[(p_wave_base + (size_t)slot) * p_slot_stride4 + p_elem_off4]);
        }
    } else {
        const size_t p_wave_base = (size_t)z * 4u;
        #pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            p_blk[slot]     = short4(P_lo4[(p_wave_base + (size_t)slot) * p_slot_stride4 + p_elem_off4]);
            p_blk[slot + 4] = short4(P_hi4[(p_wave_base + (size_t)slot) * p_slot_stride4 + p_elem_off4]);
        }
    }

    const int n4 = p.N >> 2;
    const size_t c_plane_base4 = (size_t)t * (size_t)p.M * (size_t)n4;

    constexpr int WC = (int)kSmirnovWCnt[G];
    #pragma unroll
    for (int wi = 0; wi < WC; ++wi) {
        const int row  = (int)kSmirnovWBi[G][wi] * p.mb + ii;
        const int col4 = (int)kSmirnovWBj[G][wi] * nb4 + jj4;
        if (row >= p.M || col4 >= n4) continue;

        short4 acc = short4(0);
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int8_t sg = kSmirnovWSign[G][wi][slot];
            if (sg == 1) {
                acc += p_blk[slot];
            } else if (sg == -1) {
                acc -= p_blk[slot];
            }
        }

        const size_t c_off4 = c_plane_base4 + (size_t)row * (size_t)n4 + (size_t)col4;
        if (kSmirnovWFirst[G][wi] == 0u) {
            acc += short4(C_rem4[c_off4]);
        }
        ushort4 u = reduce_accum_u4(acc, m);
        if (kSmirnovWLast[G][wi] != 0u) {
            u = div8_mod_odd4(u, mv);
        }
        C_rem4[c_off4] = uchar4(u);
    }
}

/* 8-byte coalesced W Accumulate for (N & 7) == 0 (cuts thread count & index ALU in half!) */
template <int G, bool SplitPair>
inline void smirnov_accum_w_vec8_impl(
    device const SmirUchar8 *P_lo8,
    device const SmirUchar8 *P_hi8,
    device SmirUchar8 *C_rem8,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int nb8 = p.nb >> 3;
    const int jj8 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (jj8 >= nb8 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const ushort4 mv = ushort4(m);

    const size_t p_slot_stride8 = (size_t)(p.p_plane_stride4 >> 1);
    const size_t p_elem_off8    = (size_t)ii * (size_t)nb8 + (size_t)jj8;

    SmirUchar8 p_blk[8];
    if (!SplitPair) {
        const size_t p_wave_base = (size_t)z * 8u;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            p_blk[slot] = P_lo8[(p_wave_base + (size_t)slot) * p_slot_stride8 + p_elem_off8];
        }
    } else {
        const size_t p_wave_base = (size_t)z * 4u;
        #pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            p_blk[slot]     = P_lo8[(p_wave_base + (size_t)slot) * p_slot_stride8 + p_elem_off8];
            p_blk[slot + 4] = P_hi8[(p_wave_base + (size_t)slot) * p_slot_stride8 + p_elem_off8];
        }
    }

    const int n8 = p.N >> 3;
    const size_t c_plane_base8 = (size_t)t * (size_t)p.M * (size_t)n8;

    constexpr int WC = (int)kSmirnovWCnt[G];
    #pragma unroll
    for (int wi = 0; wi < WC; ++wi) {
        const int row  = (int)kSmirnovWBi[G][wi] * p.mb + ii;
        const int col8 = (int)kSmirnovWBj[G][wi] * nb8 + jj8;
        if (row >= p.M || col8 >= n8) continue;

        short4 acc0 = short4(0);
        short4 acc1 = short4(0);
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int8_t sg = kSmirnovWSign[G][wi][slot];
            if (sg == 1) {
                acc0 += short4(p_blk[slot].v0);
                acc1 += short4(p_blk[slot].v1);
            } else if (sg == -1) {
                acc0 -= short4(p_blk[slot].v0);
                acc1 -= short4(p_blk[slot].v1);
            }
        }

        const size_t c_off8 = c_plane_base8 + (size_t)row * (size_t)n8 + (size_t)col8;
        if (kSmirnovWFirst[G][wi] == 0u) {
            const SmirUchar8 prev = C_rem8[c_off8];
            acc0 += short4(prev.v0);
            acc1 += short4(prev.v1);
        }
        ushort4 u0 = reduce_accum_u4(acc0, m);
        ushort4 u1 = reduce_accum_u4(acc1, m);
        if (kSmirnovWLast[G][wi] != 0u) {
            u0 = div8_mod_odd4(u0, mv);
            u1 = div8_mod_odd4(u1, mv);
        }
        C_rem8[c_off8] = { uchar4(u0), uchar4(u1) };
    }
}

/* ============================================================================
 * Stage 4: Order B Fused 2-Level Smirnov <3,3,6;40> (x) Winograd <2,2,2;7>
 * (<6, 6, 12; 280>, 0.648x FLOPs, 0% bloat at 12K, single tgid.z = B*7 GEMM!)
 * ============================================================================
 * M_pad = 6*m2, N_pad = 12*n2, K_pad = 6*k2 (stored as mb=m2, nb=n2, kb=k2).
 * - Fused build_u7 computes Smirnov U quadrants (u11,u12,u21,u22) in registers,
 *   forms Winograd S1..S4, writes 7 skewed planes [u11,u12,s4,u22,s1,s2,s3].
 * - Fused build_v7 computes Smirnov V quadrants (v11,v12,v21,v22) in registers,
 *   forms Winograd T1..T4, writes 7 skewed planes [v11,v21,v22,t4,t1,t2,t3].
 * - Fused accum_w recombines Q[0..6] -> (p11,p12,p21,p22) in registers and
 *   accumulates Smirnov W signs directly into all 4 quadrants of C_rem!
 */
inline uchar4 smir_wino_recomb_mod4(short4 s, uint16_t m) {
    const ushort4 mv = ushort4(m);
    const ushort4 m2 = mv << 1;
    const ushort4 m4 = mv << 2;
    /* Odd m in [3,255]: s in [-(m-1), 4*(m-1)] => s + m in [1, 5*m - 4] < 8*m. */
    ushort4 u = ushort4(s + short4(m));
    u = select(u, u - m4, u >= m4);
    u = select(u, u - m2, u >= m2);
    u = select(u, u - mv, u >= mv);
    return uchar4(u);
}

/* Helper: 4-slot fused Smirnov-Winograd U7/V7 builder (half the regs & half the
 * simultaneous output streams of 8-slot, cutting L1 thrash 2.1x while writing
 * directly into either B=4 (slot_stride=4) or B=8 (slot_stride=8, gid.z=2*W) layout!) */
template <int Q, int SlotStride, int SlotOff>
inline void smir_wino_build_u7_4slot_impl(
    device const char4 *A_in4,
    device char4 *U7_out4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    int kk4, int ii, int z)
{
    const int k2_4 = p.kb >> 2;
    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t a_rs4 = (size_t)p.src_row_stride4;
    const size_t a_base4 = (size_t)p.src_base4 + (size_t)z * (size_t)p.src_plane_stride4;
    const size_t dp = (size_t)p.dst_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)k2_4 + (size_t)kk4;
    const size_t slot_base = (size_t)z * (size_t)SlotStride + (size_t)SlotOff;
    constexpr int UC = (int)kSmirnovQuadUCnt[Q];

    char4 u11[4], u12[4], u21[4];

    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadUBi[Q][j]) * (size_t)p.mb + (size_t)ii;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadUBk[Q][j]) * (size_t)k2_4 + (size_t)kk4;
            const short4 av   = short4(A_in4[a_base4 + row * a_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadUSign[Q][s][j];
                if (sg == 1) acc[s] += av;
                else if (sg == -1) acc[s] -= av;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u11[s] = center_reduce_k6_s4(acc[s], m);
            U7_out4[((slot_base + (size_t)s) * 7u + 0u) * dp + elem] = u11[s];
        }
    }
    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadUBi[Q][j]) * (size_t)p.mb + (size_t)ii;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadUBk[Q][j] + 1) * (size_t)k2_4 + (size_t)kk4;
            const short4 av   = short4(A_in4[a_base4 + row * a_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadUSign[Q][s][j];
                if (sg == 1) acc[s] += av;
                else if (sg == -1) acc[s] -= av;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u12[s] = center_reduce_k6_s4(acc[s], m);
            U7_out4[((slot_base + (size_t)s) * 7u + 1u) * dp + elem] = u12[s];
        }
    }
    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadUBi[Q][j] + 1) * (size_t)p.mb + (size_t)ii;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadUBk[Q][j]) * (size_t)k2_4 + (size_t)kk4;
            const short4 av   = short4(A_in4[a_base4 + row * a_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadUSign[Q][s][j];
                if (sg == 1) acc[s] += av;
                else if (sg == -1) acc[s] -= av;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u21[s] = center_reduce_k6_s4(acc[s], m);
        }
    }
    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadUBi[Q][j] + 1) * (size_t)p.mb + (size_t)ii;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadUBk[Q][j] + 1) * (size_t)k2_4 + (size_t)kk4;
            const short4 av   = short4(A_in4[a_base4 + row * a_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadUSign[Q][s][j];
                if (sg == 1) acc[s] += av;
                else if (sg == -1) acc[s] -= av;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const char4 u22 = center_reduce_k6_s4(acc[s], m);
            const char4 s1  = center_reduce_k2_s4(short4(u21[s]) + short4(u22), m);
            const char4 s2  = center_reduce_k2_s4(short4(s1)     - short4(u11[s]), m);
            const char4 s3  = center_reduce_k2_s4(short4(u11[s]) - short4(u21[s]), m);
            const char4 s4  = center_reduce_k2_s4(short4(u12[s]) - short4(s2), m);
            const size_t b7 = (slot_base + (size_t)s) * 7u;
            U7_out4[(b7 + 2u) * dp + elem] = s4;
            U7_out4[(b7 + 3u) * dp + elem] = u22;
            U7_out4[(b7 + 4u) * dp + elem] = s1;
            U7_out4[(b7 + 5u) * dp + elem] = s2;
            U7_out4[(b7 + 6u) * dp + elem] = s3;
        }
    }
}

template <int Q, int SlotStride, int SlotOff>
inline void smir_wino_build_v7_4slot_impl(
    device const char4 *B_in4,
    device char4 *V7_out4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    int kk4, int jj, int z)
{
    const int k2_4 = p.kb >> 2;
    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t b_rs4 = (size_t)p.src_row_stride4;
    const size_t b_base4 = (size_t)p.src_base4 + (size_t)z * (size_t)p.src_plane_stride4;
    const size_t dp = (size_t)p.dst_plane_stride4;
    const size_t elem = (size_t)jj * (size_t)k2_4 + (size_t)kk4;
    const size_t slot_base = (size_t)z * (size_t)SlotStride + (size_t)SlotOff;
    constexpr int VC = (int)kSmirnovQuadVCnt[Q];

    char4 v11[4], v12[4], v21[4];

    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadVBj[Q][j]) * (size_t)p.nb + (size_t)jj;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadVBk[Q][j]) * (size_t)k2_4 + (size_t)kk4;
            const short4 bv   = short4(B_in4[b_base4 + row * b_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadVSign[Q][s][j];
                if (sg == 1) acc[s] += bv;
                else if (sg == -1) acc[s] -= bv;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            v11[s] = center_reduce_k10_s4(acc[s], m);
            V7_out4[((slot_base + (size_t)s) * 7u + 0u) * dp + elem] = v11[s];
        }
    }
    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadVBj[Q][j] + 1) * (size_t)p.nb + (size_t)jj;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadVBk[Q][j]) * (size_t)k2_4 + (size_t)kk4;
            const short4 bv   = short4(B_in4[b_base4 + row * b_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadVSign[Q][s][j];
                if (sg == 1) acc[s] += bv;
                else if (sg == -1) acc[s] -= bv;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            v12[s] = center_reduce_k10_s4(acc[s], m);
        }
    }
    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadVBj[Q][j]) * (size_t)p.nb + (size_t)jj;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadVBk[Q][j] + 1) * (size_t)k2_4 + (size_t)kk4;
            const short4 bv   = short4(B_in4[b_base4 + row * b_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadVSign[Q][s][j];
                if (sg == 1) acc[s] += bv;
                else if (sg == -1) acc[s] -= bv;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            v21[s] = center_reduce_k10_s4(acc[s], m);
            V7_out4[((slot_base + (size_t)s) * 7u + 1u) * dp + elem] = v21[s];
        }
    }
    {
        short4 acc[4] = {short4(0), short4(0), short4(0), short4(0)};
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const size_t row  = (size_t)(2 * (int)kSmirnovQuadVBj[Q][j] + 1) * (size_t)p.nb + (size_t)jj;
            const size_t col4 = (size_t)(2 * (int)kSmirnovQuadVBk[Q][j] + 1) * (size_t)k2_4 + (size_t)kk4;
            const short4 bv   = short4(B_in4[b_base4 + row * b_rs4 + col4]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t sg = kSmirnovQuadVSign[Q][s][j];
                if (sg == 1) acc[s] += bv;
                else if (sg == -1) acc[s] -= bv;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const char4 v22 = center_reduce_k10_s4(acc[s], m);
            const char4 t1  = center_reduce_k2_s4(short4(v12[s]) - short4(v11[s]), m);
            const char4 t2  = center_reduce_k2_s4(short4(v22)    - short4(t1), m);
            const char4 t3  = center_reduce_k2_s4(short4(v22)    - short4(v12[s]), m);
            const char4 t4  = center_reduce_k2_s4(short4(t2)     - short4(v21[s]), m);
            const size_t b7 = (slot_base + (size_t)s) * 7u;
            V7_out4[(b7 + 2u) * dp + elem] = v22;
            V7_out4[(b7 + 3u) * dp + elem] = t4;
            V7_out4[(b7 + 4u) * dp + elem] = t1;
            V7_out4[(b7 + 5u) * dp + elem] = t2;
            V7_out4[(b7 + 6u) * dp + elem] = t3;
        }
    }
}

/* B=8 group builders: dispatched with gid.z in [0, 2 * num_slices) so each thread
 * only builds 4 slots (12 regs, 28 output planes) while filling the 56-plane B=8 buffer! */
template <int G>
inline void smir_wino_build_u7_g_impl(
    device const char4 *A_in4,
    device char4 *U7_out4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int k2_4 = p.kb >> 2;
    const int kk4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z2   = (int)gid.z;
    const int z    = z2 >> 1;
    if (kk4 >= k2_4 || ii >= p.mb || z >= p.num_slices) return;
    if ((z2 & 1) == 0) {
        smir_wino_build_u7_4slot_impl<2 * G, 8, 0>(A_in4, U7_out4, moduli_u32, p, kk4, ii, z);
    } else {
        smir_wino_build_u7_4slot_impl<2 * G + 1, 8, 4>(A_in4, U7_out4, moduli_u32, p, kk4, ii, z);
    }
}

template <int G>
inline void smir_wino_build_v7_g_impl(
    device const char4 *B_in4,
    device char4 *V7_out4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int k2_4 = p.kb >> 2;
    const int kk4  = (int)gid.x;
    const int jj   = (int)gid.y;
    const int z2   = (int)gid.z;
    const int z    = z2 >> 1;
    if (kk4 >= k2_4 || jj >= p.nb || z >= p.num_slices) return;
    if ((z2 & 1) == 0) {
        smir_wino_build_v7_4slot_impl<2 * G, 8, 0>(B_in4, V7_out4, moduli_u32, p, kk4, jj, z);
    } else {
        smir_wino_build_v7_4slot_impl<2 * G + 1, 8, 4>(B_in4, V7_out4, moduli_u32, p, kk4, jj, z);
    }
}

template <int Q>
inline void smir_wino_build_u7_q_impl(
    device const char4 *A_in4,
    device char4 *U7_out4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int k2_4 = p.kb >> 2;
    const int kk4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (kk4 >= k2_4 || ii >= p.mb || z >= p.num_slices) return;
    smir_wino_build_u7_4slot_impl<Q, 4, 0>(A_in4, U7_out4, moduli_u32, p, kk4, ii, z);
}

template <int Q>
inline void smir_wino_build_v7_q_impl(
    device const char4 *B_in4,
    device char4 *V7_out4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int k2_4 = p.kb >> 2;
    const int kk4  = (int)gid.x;
    const int jj   = (int)gid.y;
    const int z    = (int)gid.z;
    if (kk4 >= k2_4 || jj >= p.nb || z >= p.num_slices) return;
    smir_wino_build_v7_4slot_impl<Q, 4, 0>(B_in4, V7_out4, moduli_u32, p, kk4, jj, z);
}

/* Fused Winograd Q[0..6] recombination + Smirnov W accumulation (B=8 & B=4 Pair).
 * Uses quadrant-sequential C_rem passes so only 1 accumulator and 10..15 output
 * streams are active per pass (zero register spill, 3x higher L1/DRAM BW!). */
template <int G, bool SplitPair>
inline void smir_wino_accum_w_vec4_impl(
    device const uchar4 *Q_lo4,
    device const uchar4 *Q_hi4,
    device uchar4 *C_rem4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.nb >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (jj4 >= n2_4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const ushort4 mv = ushort4(m);

    const size_t qp = (size_t)p.p_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;

    uchar4 p11[8], p12[8], p21[8], p22[8];
    for (int slot = 0; slot < 8; ++slot) {
        device const uchar4 *src = (!SplitPair || slot < 4) ? Q_lo4 : Q_hi4;
        const size_t b7 = (!SplitPair)
            ? ((size_t)z * 8u + (size_t)slot) * 7u
            : ((size_t)z * 4u + (size_t)(slot & 3)) * 7u;
        const short4 q0 = short4(src[(b7 + 0u) * qp + elem]);
        const short4 q1 = short4(src[(b7 + 1u) * qp + elem]);
        const short4 q2 = short4(src[(b7 + 2u) * qp + elem]);
        const short4 q3 = short4(src[(b7 + 3u) * qp + elem]);
        const short4 q4 = short4(src[(b7 + 4u) * qp + elem]);
        const short4 q5 = short4(src[(b7 + 5u) * qp + elem]);
        const short4 q6 = short4(src[(b7 + 6u) * qp + elem]);
        const short4 u2 = q0 + q5;
        const short4 u3 = u2 + q6;
        const short4 u4 = u2 + q4;
        p11[slot] = smir_wino_recomb_mod4(q0 + q1, m);
        p12[slot] = smir_wino_recomb_mod4(u4 + q2, m);
        p21[slot] = smir_wino_recomb_mod4(u3 - q3, m);
        p22[slot] = smir_wino_recomb_mod4(u3 + q4, m);
    }

    const int n4 = p.N >> 2;
    const size_t c_base4 = (size_t)t * (size_t)p.M * (size_t)n4;
    constexpr int WC = (int)kSmirnovWCnt[G];

    /* Quadrant-sequential passes (only 1 short4 acc + 10..15 C_rem streams per pass!) */
    for (int q = 0; q < 4; ++q) {
        const int rq = q >> 1;
        const int cq = q & 1;
        const int r_off = rq * p.mb + ii;
        const int c_off = cq * n2_4 + jj4;
        for (int wi = 0; wi < WC; ++wi) {
            const int row  = (2 * (int)kSmirnovWBi[G][wi]) * p.mb + r_off;
            const int col4 = (2 * (int)kSmirnovWBj[G][wi]) * n2_4 + c_off;
            if (row >= p.M || col4 >= n4) continue;
            short4 acc = short4(0);
            #pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                const int8_t sg = kSmirnovWSign[G][wi][slot];
                if (sg != 0) {
                    const uchar4 pv = (q == 0) ? p11[slot] :
                                      (q == 1) ? p12[slot] :
                                      (q == 2) ? p21[slot] : p22[slot];
                    if (sg == 1) acc += short4(pv);
                    else         acc -= short4(pv);
                }
            }
            const size_t o = c_base4 + (size_t)row * (size_t)n4 + (size_t)col4;
            if (kSmirnovWFirst[G][wi] == 0u) {
                acc += short4(C_rem4[o]);
            }
            ushort4 u = reduce_accum_u4(acc, m);
            if (kSmirnovWLast[G][wi] != 0u) {
                u = div8_mod_odd4(u, mv);
            }
            C_rem4[o] = uchar4(u);
        }
    }
}

template <int G, bool SplitPair>
inline void smir_wino_accum_w_impl(
    device const uchar4 *Q_lo4,
    device const uchar4 *Q_hi4,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.nb >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (jj4 >= n2_4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t qp = (size_t)p.p_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;

    uchar4 p11[8], p12[8], p21[8], p22[8];
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        device const uchar4 *src = (!SplitPair || slot < 4) ? Q_lo4 : Q_hi4;
        const size_t b7 = (!SplitPair)
            ? ((size_t)z * 8u + (size_t)slot) * 7u
            : ((size_t)z * 4u + (size_t)(slot & 3)) * 7u;
        const short4 q0 = short4(src[(b7 + 0u) * qp + elem]);
        const short4 q1 = short4(src[(b7 + 1u) * qp + elem]);
        const short4 q2 = short4(src[(b7 + 2u) * qp + elem]);
        const short4 q3 = short4(src[(b7 + 3u) * qp + elem]);
        const short4 q4 = short4(src[(b7 + 4u) * qp + elem]);
        const short4 q5 = short4(src[(b7 + 5u) * qp + elem]);
        const short4 q6 = short4(src[(b7 + 6u) * qp + elem]);
        const short4 u2 = q0 + q5;
        const short4 u3 = u2 + q6;
        const short4 u4 = u2 + q4;
        p11[slot] = smir_wino_recomb_mod4(q0 + q1, m);
        p12[slot] = smir_wino_recomb_mod4(u4 + q2, m);
        p21[slot] = smir_wino_recomb_mod4(u3 - q3, m);
        p22[slot] = smir_wino_recomb_mod4(u3 + q4, m);
    }

    const size_t c_base = (size_t)t * (size_t)p.M * (size_t)p.N;

    constexpr int WC = (int)kSmirnovWCnt[G];
    #pragma unroll
    for (int wi = 0; wi < WC; ++wi) {
        const int bi = (int)kSmirnovWBi[G][wi];
        const int bj = (int)kSmirnovWBj[G][wi];
        const int row0 = (2 * bi) * p.mb + ii;
        const int row1 = row0 + p.mb;
        const int col0 = (2 * bj) * p.nb + (jj4 << 2);
        const int col1 = col0 + p.nb;
        if (row0 >= p.M || col0 >= p.N) continue;

        short4 a11 = short4(0), a12 = short4(0), a21 = short4(0), a22 = short4(0);
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int8_t sg = kSmirnovWSign[G][wi][slot];
            if (sg == 1) {
                a11 += short4(p11[slot]);
                a12 += short4(p12[slot]);
                a21 += short4(p21[slot]);
                a22 += short4(p22[slot]);
            } else if (sg == -1) {
                a11 -= short4(p11[slot]);
                a12 -= short4(p12[slot]);
                a21 -= short4(p21[slot]);
                a22 -= short4(p22[slot]);
            }
        }

        const bool is_first = (kSmirnovWFirst[G][wi] != 0u);
        const bool is_last  = (kSmirnovWLast[G][wi]  != 0u);

        const int16_t v11[4] = {a11.x, a11.y, a11.z, a11.w};
        const int16_t v12[4] = {a12.x, a12.y, a12.z, a12.w};
        const int16_t v21[4] = {a21.x, a21.y, a21.z, a21.w};
        const int16_t v22[4] = {a22.x, a22.y, a22.z, a22.w};

        {
            const size_t ro = c_base + (size_t)row0 * (size_t)p.N;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                if (col0 + l < p.N) {
                    int16_t v = v11[l];
                    if (!is_first) v = (int16_t)(v + (int16_t)C_rem[ro + (size_t)(col0 + l)]);
                    uint16_t u = reduce_accum_u1(v, m);
                    if (is_last) u = div8_mod_odd1(u, m);
                    C_rem[ro + (size_t)(col0 + l)] = (uint8_t)u;
                }
                if (col1 + l < p.N) {
                    int16_t v = v12[l];
                    if (!is_first) v = (int16_t)(v + (int16_t)C_rem[ro + (size_t)(col1 + l)]);
                    uint16_t u = reduce_accum_u1(v, m);
                    if (is_last) u = div8_mod_odd1(u, m);
                    C_rem[ro + (size_t)(col1 + l)] = (uint8_t)u;
                }
            }
        }
        if (row1 < p.M) {
            const size_t ro = c_base + (size_t)row1 * (size_t)p.N;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                if (col0 + l < p.N) {
                    int16_t v = v21[l];
                    if (!is_first) v = (int16_t)(v + (int16_t)C_rem[ro + (size_t)(col0 + l)]);
                    uint16_t u = reduce_accum_u1(v, m);
                    if (is_last) u = div8_mod_odd1(u, m);
                    C_rem[ro + (size_t)(col0 + l)] = (uint8_t)u;
                }
                if (col1 + l < p.N) {
                    int16_t v = v22[l];
                    if (!is_first) v = (int16_t)(v + (int16_t)C_rem[ro + (size_t)(col1 + l)]);
                    uint16_t u = reduce_accum_u1(v, m);
                    if (is_last) u = div8_mod_odd1(u, m);
                    C_rem[ro + (size_t)(col1 + l)] = (uint8_t)u;
                }
            }
        }
    }
}

#define OZAKI_DEFINE_SMIRNOV_GROUP_KERNELS(G)                                            \
kernel void smirnov_build_u_g##G(                                                        \
    device const SmirChar8 *A_in8 [[buffer(0)]],                                         \
    device SmirChar8 *U_out8 [[buffer(1)]],                                              \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_build_u_impl<G>(A_in8, U_out8, moduli_u32, p, gid);                          \
}                                                                                        \
kernel void smirnov_build_v_g##G(                                                        \
    device const SmirChar8 *B_in8 [[buffer(0)]],                                         \
    device SmirChar8 *V_out8 [[buffer(1)]],                                              \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_build_v_impl<G>(B_in8, V_out8, moduli_u32, p, gid);                          \
}                                                                                        \
kernel void smirnov_accum_w_g##G(                                                        \
    device const uchar4 *P_in4 [[buffer(0)]],                                            \
    device uint8_t *C_rem [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_accum_w_impl<G, false>(P_in4, P_in4, C_rem, moduli_u32, p, gid);             \
}                                                                                        \
kernel void smirnov_accum_w_vec4_g##G(                                                   \
    device const uchar4 *P_in4 [[buffer(0)]],                                            \
    device uchar4 *C_rem4 [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_accum_w_vec4_impl<G, false>(P_in4, P_in4, C_rem4, moduli_u32, p, gid);       \
}                                                                                        \
kernel void smirnov_accum_w_vec8_g##G(                                                   \
    device const SmirUchar8 *P_in8 [[buffer(0)]],                                        \
    device SmirUchar8 *C_rem8 [[buffer(1)]],                                             \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_accum_w_vec8_impl<G, false>(P_in8, P_in8, C_rem8, moduli_u32, p, gid);       \
}                                                                                        \
kernel void smirnov_accum_w_pair_g##G(                                                   \
    device const uchar4 *P_lo4 [[buffer(0)]],                                            \
    device const uchar4 *P_hi4 [[buffer(1)]],                                            \
    device uint8_t *C_rem [[buffer(2)]],                                                 \
    constant uint *moduli_u32 [[buffer(3)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(4)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_accum_w_impl<G, true>(P_lo4, P_hi4, C_rem, moduli_u32, p, gid);              \
}                                                                                        \
kernel void smirnov_accum_w_pair_vec4_g##G(                                              \
    device const uchar4 *P_lo4 [[buffer(0)]],                                            \
    device const uchar4 *P_hi4 [[buffer(1)]],                                            \
    device uchar4 *C_rem4 [[buffer(2)]],                                                 \
    constant uint *moduli_u32 [[buffer(3)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(4)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_accum_w_vec4_impl<G, true>(P_lo4, P_hi4, C_rem4, moduli_u32, p, gid);        \
}                                                                                        \
kernel void smirnov_accum_w_pair_vec8_g##G(                                              \
    device const SmirUchar8 *P_lo8 [[buffer(0)]],                                        \
    device const SmirUchar8 *P_hi8 [[buffer(1)]],                                        \
    device SmirUchar8 *C_rem8 [[buffer(2)]],                                             \
    constant uint *moduli_u32 [[buffer(3)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(4)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_accum_w_vec8_impl<G, true>(P_lo8, P_hi8, C_rem8, moduli_u32, p, gid);        \
}                                                                                        \
kernel void smir_wino_build_u7_g##G(                                                     \
    device const char4 *A_in4 [[buffer(0)]],                                             \
    device char4 *U7_out4 [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_build_u7_g_impl<G>(A_in4, U7_out4, moduli_u32, p, gid);                    \
}                                                                                        \
kernel void smir_wino_build_v7_g##G(                                                     \
    device const char4 *B_in4 [[buffer(0)]],                                             \
    device char4 *V7_out4 [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_build_v7_g_impl<G>(B_in4, V7_out4, moduli_u32, p, gid);                    \
}                                                                                        \
kernel void smir_wino_accum_w_g##G(                                                      \
    device const uchar4 *Q_in4 [[buffer(0)]],                                            \
    device uint8_t *C_rem [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_accum_w_impl<G, false>(Q_in4, Q_in4, C_rem, moduli_u32, p, gid);           \
}                                                                                        \
kernel void smir_wino_accum_w_vec4_g##G(                                                 \
    device const uchar4 *Q_in4 [[buffer(0)]],                                            \
    device uchar4 *C_rem4 [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_accum_w_vec4_impl<G, false>(Q_in4, Q_in4, C_rem4, moduli_u32, p, gid);     \
}                                                                                        \
kernel void smir_wino_accum_w_pair_g##G(                                                 \
    device const uchar4 *Q_lo4 [[buffer(0)]],                                            \
    device const uchar4 *Q_hi4 [[buffer(1)]],                                            \
    device uint8_t *C_rem [[buffer(2)]],                                                 \
    constant uint *moduli_u32 [[buffer(3)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(4)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_accum_w_impl<G, true>(Q_lo4, Q_hi4, C_rem, moduli_u32, p, gid);            \
}                                                                                        \
kernel void smir_wino_accum_w_pair_vec4_g##G(                                            \
    device const uchar4 *Q_lo4 [[buffer(0)]],                                            \
    device const uchar4 *Q_hi4 [[buffer(1)]],                                            \
    device uchar4 *C_rem4 [[buffer(2)]],                                                 \
    constant uint *moduli_u32 [[buffer(3)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(4)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_accum_w_vec4_impl<G, true>(Q_lo4, Q_hi4, C_rem4, moduli_u32, p, gid);      \
}

#define OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(Q)                                             \
kernel void smirnov_build_u_q##Q(                                                        \
    device const SmirChar8 *A_in8 [[buffer(0)]],                                         \
    device SmirChar8 *U_out8 [[buffer(1)]],                                              \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_build_u_quad_impl<Q>(A_in8, U_out8, moduli_u32, p, gid);                     \
}                                                                                        \
kernel void smirnov_build_v_q##Q(                                                        \
    device const SmirChar8 *B_in8 [[buffer(0)]],                                         \
    device SmirChar8 *V_out8 [[buffer(1)]],                                              \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_build_v_quad_impl<Q>(B_in8, V_out8, moduli_u32, p, gid);                     \
}                                                                                        \
kernel void smir_wino_build_u7_q##Q(                                                     \
    device const char4 *A_in4 [[buffer(0)]],                                             \
    device char4 *U7_out4 [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_build_u7_q_impl<Q>(A_in4, U7_out4, moduli_u32, p, gid);                    \
}                                                                                        \
kernel void smir_wino_build_v7_q##Q(                                                     \
    device const char4 *B_in4 [[buffer(0)]],                                             \
    device char4 *V7_out4 [[buffer(1)]],                                                 \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smir_wino_build_v7_q_impl<Q>(B_in4, V7_out4, moduli_u32, p, gid);                    \
}

#define OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(P, Q, H)                                       \
kernel void smirnov_build_u_p##P(                                                        \
    device const SmirChar8 *A_in8 [[buffer(0)]],                                         \
    device SmirChar8 *U_out8 [[buffer(1)]],                                              \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_build_u_pair_impl<Q, H>(A_in8, U_out8, moduli_u32, p, gid);                  \
}                                                                                        \
kernel void smirnov_build_v_p##P(                                                        \
    device const SmirChar8 *B_in8 [[buffer(0)]],                                         \
    device SmirChar8 *V_out8 [[buffer(1)]],                                              \
    constant uint *moduli_u32 [[buffer(2)]],                                             \
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],                                \
    uint3 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    smirnov_build_v_pair_impl<Q, H>(B_in8, V_out8, moduli_u32, p, gid);                  \
}

OZAKI_DEFINE_SMIRNOV_GROUP_KERNELS(0)
OZAKI_DEFINE_SMIRNOV_GROUP_KERNELS(1)
OZAKI_DEFINE_SMIRNOV_GROUP_KERNELS(2)
OZAKI_DEFINE_SMIRNOV_GROUP_KERNELS(3)
OZAKI_DEFINE_SMIRNOV_GROUP_KERNELS(4)

OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(0)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(1)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(2)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(3)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(4)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(5)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(6)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(7)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(8)
OZAKI_DEFINE_SMIRNOV_QUAD_KERNELS(9)

OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(0,  0, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(1,  0, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(2,  1, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(3,  1, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(4,  2, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(5,  2, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(6,  3, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(7,  3, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(8,  4, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(9,  4, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(10, 5, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(11, 5, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(12, 6, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(13, 6, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(14, 7, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(15, 7, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(16, 8, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(17, 8, 1)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(18, 9, 0)
OZAKI_DEFINE_SMIRNOV_PAIR_KERNELS(19, 9, 1)

/* ============================================================================
 * Smirnov Fusion #3: 1-Pass All-40 Build U/V (1.0x A_mod/B_mod Reads!),
 *                    B=40 All-40 W Reconstruction, and 2-Level All-280 W!
 * ============================================================================ */

template <int G>
inline void smirnov_emit_u_group_all40(
    thread const SmirChar8 (&a)[9],
    device SmirChar8 *U_out8,
    size_t u_wave_base, size_t u_slot_stride8, size_t u_elem_off8, int16_t m)
{
    constexpr int UC = (int)kSmirnovUCnt[G];
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < UC; ++j) {
            const int8_t sg = kSmirnovUSign[G][slot][j];
            if (sg == 1) {
                const int idx = (int)kSmirnovUBi[G][j] * 3 + (int)kSmirnovUBk[G][j];
                s0 += short4(a[idx].v0);
                s1 += short4(a[idx].v1);
            } else if (sg == -1) {
                const int idx = (int)kSmirnovUBi[G][j] * 3 + (int)kSmirnovUBk[G][j];
                s0 -= short4(a[idx].v0);
                s1 -= short4(a[idx].v1);
            }
        }
        SmirChar8 out = { center_reduce_k6_s4(s0, m), center_reduce_k6_s4(s1, m) };
        U_out8[(u_wave_base + (size_t)(G * 8 + slot)) * u_slot_stride8 + u_elem_off8] = out;
    }
}

/* Single-pass U builder: reads all 3x3=9 blocks of A_mod ONCE (18 regs!), emits all 40 U planes! */
kernel void smirnov_build_u_all40(
    device const SmirChar8 *A_in8 [[buffer(0)]],
    device SmirChar8 *U_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int ii  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t a_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t a_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    SmirChar8 a[9];
    #pragma unroll
    for (int bi = 0; bi < 3; ++bi) {
        const size_t row = (size_t)bi * (size_t)p.mb + (size_t)ii;
        #pragma unroll
        for (int bk = 0; bk < 3; ++bk) {
            const size_t col8 = (size_t)bk * (size_t)kb8 + (size_t)kk8;
            a[bi * 3 + bk] = A_in8[a_plane_base8 + row * a_row_stride8 + col8];
        }
    }

    const size_t u_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t u_elem_off8    = (size_t)ii * (size_t)kb8 + (size_t)kk8;
    const size_t u_wave_base    = (size_t)z * 40u;

    smirnov_emit_u_group_all40<0>(a, U_out8, u_wave_base, u_slot_stride8, u_elem_off8, m);
    smirnov_emit_u_group_all40<1>(a, U_out8, u_wave_base, u_slot_stride8, u_elem_off8, m);
    smirnov_emit_u_group_all40<2>(a, U_out8, u_wave_base, u_slot_stride8, u_elem_off8, m);
    smirnov_emit_u_group_all40<3>(a, U_out8, u_wave_base, u_slot_stride8, u_elem_off8, m);
    smirnov_emit_u_group_all40<4>(a, U_out8, u_wave_base, u_slot_stride8, u_elem_off8, m);
}

template <int G>
inline void smirnov_emit_v_group_all40(
    thread const SmirChar8 (&b)[18],
    device SmirChar8 *V_out8,
    size_t v_wave_base, size_t v_slot_stride8, size_t v_elem_off8, int16_t m)
{
    constexpr int VC = (int)kSmirnovVCnt[G];
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        short4 s0 = short4(0);
        short4 s1 = short4(0);
        #pragma unroll
        for (int j = 0; j < VC; ++j) {
            const int8_t sg = kSmirnovVSign[G][slot][j];
            if (sg == 1) {
                const int idx = (int)kSmirnovVBj[G][j] * 3 + (int)kSmirnovVBk[G][j];
                s0 += short4(b[idx].v0);
                s1 += short4(b[idx].v1);
            } else if (sg == -1) {
                const int idx = (int)kSmirnovVBj[G][j] * 3 + (int)kSmirnovVBk[G][j];
                s0 -= short4(b[idx].v0);
                s1 -= short4(b[idx].v1);
            }
        }
        SmirChar8 out = { center_reduce_k10_s4(s0, m), center_reduce_k10_s4(s1, m) };
        V_out8[(v_wave_base + (size_t)(G * 8 + slot)) * v_slot_stride8 + v_elem_off8] = out;
    }
}

/* Single-pass V builder: reads all 6x3=18 blocks of B_mod ONCE (36 regs!), emits all 40 V planes! */
kernel void smirnov_build_v_all40(
    device const SmirChar8 *B_in8 [[buffer(0)]],
    device SmirChar8 *V_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int kb8 = p.kb >> 3;
    const int kk8 = (int)gid.x;
    const int jj  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= kb8 || jj >= p.nb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const int16_t m = (int16_t)moduli_u32[t];

    const size_t b_row_stride8 = (size_t)(p.src_row_stride4 >> 1);
    const size_t b_plane_base8 = (size_t)(p.src_base4 >> 1) +
                                 (size_t)z * (size_t)(p.src_plane_stride4 >> 1);

    SmirChar8 b[18];
    #pragma unroll
    for (int bj = 0; bj < 6; ++bj) {
        const size_t row = (size_t)bj * (size_t)p.nb + (size_t)jj;
        #pragma unroll
        for (int bk = 0; bk < 3; ++bk) {
            const size_t col8 = (size_t)bk * (size_t)kb8 + (size_t)kk8;
            b[bj * 3 + bk] = B_in8[b_plane_base8 + row * b_row_stride8 + col8];
        }
    }

    const size_t v_slot_stride8 = (size_t)(p.dst_plane_stride4 >> 1);
    const size_t v_elem_off8    = (size_t)jj * (size_t)kb8 + (size_t)kk8;
    const size_t v_wave_base    = (size_t)z * 40u;

    smirnov_emit_v_group_all40<0>(b, V_out8, v_wave_base, v_slot_stride8, v_elem_off8, m);
    smirnov_emit_v_group_all40<1>(b, V_out8, v_wave_base, v_slot_stride8, v_elem_off8, m);
    smirnov_emit_v_group_all40<2>(b, V_out8, v_wave_base, v_slot_stride8, v_elem_off8, m);
    smirnov_emit_v_group_all40<3>(b, V_out8, v_wave_base, v_slot_stride8, v_elem_off8, m);
    smirnov_emit_v_group_all40<4>(b, V_out8, v_wave_base, v_slot_stride8, v_elem_off8, m);
}

kernel void smirnov_reconstruct_w_all40_b40_vec4(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_vec4_impl<40>(P_in4, C_rem4, moduli_u32, p, gid);
}

kernel void smirnov_reconstruct_w_all40_b40(
    device const uchar4 *P_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    smirnov_reconstruct_w_all40_impl<40>(P_in4, C_rem, moduli_u32, p, gid);
}

/* Single-pass All-280 (40 x 7) 2-Level Winograd + Smirnov W Reconstruction!
 * Dispatched with gid.z = 4 * num_slices (q = gid.z & 3 selects quadrant C11/C12/C21/C22).
 * Writes C_rem ONCE (0 reads of C_rem!), loads only 2 or 4 of 7 Winograd planes per term! */
inline short4 smir_wino_recomb_quad4(
    device const uchar4 *Q_in4, size_t b7, size_t qp, size_t elem, int q, uint16_t m)
{
    const short4 q0 = short4(Q_in4[(b7 + 0u) * qp + elem]);
    if (q == 0) {
        const short4 q1 = short4(Q_in4[(b7 + 1u) * qp + elem]);
        return short4(smir_wino_recomb_mod4(q0 + q1, m));
    }
    const short4 q5 = short4(Q_in4[(b7 + 5u) * qp + elem]);
    const short4 u2 = q0 + q5;
    if (q == 1) {
        const short4 q2 = short4(Q_in4[(b7 + 2u) * qp + elem]);
        const short4 q4 = short4(Q_in4[(b7 + 4u) * qp + elem]);
        return short4(smir_wino_recomb_mod4(u2 + q4 + q2, m));
    }
    const short4 q6 = short4(Q_in4[(b7 + 6u) * qp + elem]);
    const short4 u3 = u2 + q6;
    if (q == 2) {
        const short4 q3 = short4(Q_in4[(b7 + 3u) * qp + elem]);
        return short4(smir_wino_recomb_mod4(u3 - q3, m));
    }
    const short4 q4 = short4(Q_in4[(b7 + 4u) * qp + elem]);
    return short4(smir_wino_recomb_mod4(u3 + q4, m));
}

template <int B>
inline void smir_wino_reconstruct_w_all280_vec4_impl(
    device const uchar4 *Q_in4,
    device uchar4 *C_rem4,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.nb >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int zq   = (int)gid.z;
    const int z    = zq >> 2;
    const int q    = zq & 3;
    if (jj4 >= n2_4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const ushort4 mv = ushort4(m);

    const size_t qp = (size_t)p.p_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;
    const size_t g_plane_stride = (size_t)p.num_slices * (size_t)B;
    const size_t z_plane_off    = (size_t)z * (size_t)B;

    short4 acc[18];
    #pragma unroll
    for (int c = 0; c < 18; ++c) acc[c] = short4(0);

    #pragma unroll
    for (int r = 0; r < 40; ++r) {
        const int g_idx = r / B;
        const int sub   = r - g_idx * B;
        const size_t b7 = ((size_t)g_idx * g_plane_stride + z_plane_off + (size_t)sub) * 7u;
        const short4 pv = smir_wino_recomb_quad4(Q_in4, b7, qp, elem, q, m);
        #pragma unroll
        for (int c = 0; c < 18; ++c) {
            const int8_t sg = kSmirnovWAll40[r][c];
            if (sg == 1)      acc[c] += pv;
            else if (sg == -1) acc[c] -= pv;
        }
    }

    const int n4 = p.N >> 2;
    const size_t c_base4 = (size_t)t * (size_t)p.M * (size_t)n4;
    const int rq = q >> 1;
    const int cq = q & 1;

    #pragma unroll
    for (int c = 0; c < 18; ++c) {
        const int bi   = c / 6;
        const int bj   = c - bi * 6;
        const int row  = (2 * bi + rq) * p.mb + ii;
        const int col4 = (2 * bj + cq) * n2_4 + jj4;
        if (row < p.M && col4 < n4) {
            const ushort4 u = div8_mod_odd4(reduce_all40_u4(acc[c], m), mv);
            C_rem4[c_base4 + (size_t)row * (size_t)n4 + (size_t)col4] = uchar4(u);
        }
    }
}

template <int B>
inline void smir_wino_reconstruct_w_all280_impl(
    device const uchar4 *Q_in4,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_smirnov_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.nb >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int zq   = (int)gid.z;
    const int z    = zq >> 2;
    const int q    = zq & 3;
    if (jj4 >= n2_4 || ii >= p.mb || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t qp = (size_t)p.p_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;
    const size_t g_plane_stride = (size_t)p.num_slices * (size_t)B;
    const size_t z_plane_off    = (size_t)z * (size_t)B;

    short4 acc[18];
    #pragma unroll
    for (int c = 0; c < 18; ++c) acc[c] = short4(0);

    #pragma unroll
    for (int r = 0; r < 40; ++r) {
        const int g_idx = r / B;
        const int sub   = r - g_idx * B;
        const size_t b7 = ((size_t)g_idx * g_plane_stride + z_plane_off + (size_t)sub) * 7u;
        const short4 pv = smir_wino_recomb_quad4(Q_in4, b7, qp, elem, q, m);
        #pragma unroll
        for (int c = 0; c < 18; ++c) {
            const int8_t sg = kSmirnovWAll40[r][c];
            if (sg == 1)      acc[c] += pv;
            else if (sg == -1) acc[c] -= pv;
        }
    }

    const size_t c_base = (size_t)t * (size_t)p.M * (size_t)p.N;
    const int rq = q >> 1;
    const int cq = q & 1;

    #pragma unroll
    for (int c = 0; c < 18; ++c) {
        const int bi  = c / 6;
        const int bj  = c - bi * 6;
        const int row = (2 * bi + rq) * p.mb + ii;
        const int col = (2 * bj + cq) * p.nb + (jj4 << 2);
        if (row >= p.M || col >= p.N) continue;
        const size_t c_off = c_base + (size_t)row * (size_t)p.N + (size_t)col;
        const int16_t a_arr[4] = {acc[c].x, acc[c].y, acc[c].z, acc[c].w};
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            if (col + lane < p.N) {
                C_rem[c_off + (size_t)lane] =
                    (uint8_t)div8_mod_odd1(reduce_all40_u1(a_arr[lane], m), m);
            }
        }
    }
}

kernel void smir_wino_reconstruct_w_all280_b8_vec4(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ smir_wino_reconstruct_w_all280_vec4_impl<8>(Q_in4, C_rem4, moduli_u32, p, gid); }

kernel void smir_wino_reconstruct_w_all280_b8(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ smir_wino_reconstruct_w_all280_impl<8>(Q_in4, C_rem, moduli_u32, p, gid); }

kernel void smir_wino_reconstruct_w_all280_b4_vec4(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ smir_wino_reconstruct_w_all280_vec4_impl<4>(Q_in4, C_rem4, moduli_u32, p, gid); }

kernel void smir_wino_reconstruct_w_all280_b4(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_smirnov_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ smir_wino_reconstruct_w_all280_impl<4>(Q_in4, C_rem, moduli_u32, p, gid); }
