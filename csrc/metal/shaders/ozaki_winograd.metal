#if !defined(OZAKI_WINO_FUSED_CRT_REAL) && !defined(OZAKI_WINO_FUSED_CRT_Z2M)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef OZAKI_TILE_SM
#define OZAKI_TILE_SM 32
#endif
#ifndef OZAKI_TILE_SN
#define OZAKI_TILE_SN 32
#endif
#ifndef OZAKI_TILE_NSG
#define OZAKI_TILE_NSG 1
#endif

/* ============================================================================
 * Wave 2 Finite-Ring FastMM & Strassen-Winograd <2, 2, 2; 7> Metal 4 Shaders
 * ============================================================================
 * Pure {-1, 0, +1} division-free ring homomorphism over EVERY Z/mZ
 * (including even m_0 = 256, all odd real moduli, and all 2M complex moduli):
 *   S1 = A21 + A22,  S2 = S1 - A11,  S3 = A11 - A21,  S4 = A12 - S2
 *   T1 = B12 - B11,  T2 = B22 - T1,  T3 = B22 - B12,  T4 = T2 - B21
 *   M1 = A11*B11, M2 = A12*B21, M3 = S4*B22, M4 = A22*T4,
 *   M5 = S1*T1,   M6 = S2*T2,   M7 = S3*T3
 *   C11 = M1+M2, C12 = M1+M6+M5+M3, C21 = M1+M6+M7-M4, C22 = M1+M6+M7+M5
 *
 * Includes:
 * 1. Skewed-plane fastmm_gemm_mod_u8_{aligned,general}: exact 63.53 TOPS NAX
 *    GEMM with configurable a/b/c plane strides (+4096B cache-color skew to
 *    eliminate power-of-2 L1/L2/DRAM bank aliasing in U/V/P!).
 * 2. 1-pass fused wino_build_a7 / wino_build_b7 + wino_recombine_q7[_vec4]
 *    for single-dispatch tgid.z = 7*W 63.53 TOPS Winograd-7 (OZAKI_WINO_MODE=1).
 * 3. 1-pass fused wino_build_s4_batched / wino_build_t4_batched + batched
 *    tgid.z = W fused-epilogue Winograd-7 GEMMs (OZAKI_WINO_MODE=0).
 * 4. Individual wino_build_s1..s4 / t1..t4 retained for lean slice-0 aliasing.
 *
 * Strictly zero FP64 in Metal shaders (MTLLanguageVersion4_0, MTLMathModeSafe).
 */

typedef struct {
    uint64_t a_plane_stride; /* byte stride between batch planes in A_ptr */
    uint64_t b_plane_stride; /* byte stride between batch planes in B_ptr */
    uint64_t c_plane_stride; /* byte stride between batch planes in C_rem */
    int32_t  M;
    int32_t  N;
    int32_t  K_pad;
    int32_t  k_offset;
    int32_t  k_len;
    int32_t  accumulate_rem;
    int32_t  swizzle_log2;
    int32_t  pad0;
    int32_t  pad1;
} ozaki_mtl_fastmm_gemm_params_t;

static_assert(sizeof(ozaki_mtl_fastmm_gemm_params_t) == 64,
              "ozaki_mtl_fastmm_gemm_params_t size mismatch");

typedef struct {
    uint64_t src_base8;        /* starting 8-byte vector index into A_mod / B_mod */
    uint64_t src_plane_stride8;/* 8-byte stride between slices in A_mod / B_mod */
    uint64_t dst_plane_stride8;/* 8-byte stride between output planes (with +4KB skew!) */
    int32_t  rows;             /* m2 (for S/A7) or n2 (for T/B7) */
    int32_t  k2_8;             /* k2 >> 3 (k2 is a multiple of 32) */
    int32_t  src_row_stride8;  /* row stride in 8-byte vectors (K_pad >> 3) */
    int32_t  slice_begin;      /* first slice index in moduli_u32 */
    int32_t  num_slices;       /* slices batched in tgid.z */
    uint32_t m_val;            /* single-slice modulus (used by single-expr builders) */
} ozaki_mtl_wino_build_params_t;

static_assert(sizeof(ozaki_mtl_wino_build_params_t) == 48,
              "ozaki_mtl_wino_build_params_t size mismatch");

typedef struct {
    uint64_t q_plane_stride4;  /* uchar4 stride between Q[0..6] planes (with +4KB skew!) */
    int32_t  M;                /* logical M of C_rem */
    int32_t  N;                /* logical N of C_rem */
    int32_t  m2;               /* quadrant M */
    int32_t  n2;               /* quadrant N (multiple of 32) */
    int32_t  slice_begin;      /* first slice index in moduli_u32 & C_rem */
    int32_t  num_slices;       /* slices batched in gid.z */
} ozaki_mtl_wino_recomb_params_t;

static_assert(sizeof(ozaki_mtl_wino_recomb_params_t) == 32,
              "ozaki_mtl_wino_recomb_params_t size mismatch");

typedef struct {
    uint64_t a_off;            /* byte offset of slice 0 operand into A_ptr */
    uint64_t b_off;            /* byte offset of slice 0 operand into B_ptr */
    uint64_t a_slice_stride;   /* byte stride between batched slices in A_ptr */
    uint64_t b_slice_stride;   /* byte stride between batched slices in B_ptr */
    uint64_t tmp_slice_stride; /* byte stride between batched slices in T_tmp */
    uint64_t c_plane_off;      /* byte offset of slice_begin into C_rem */
    int32_t  M;                /* logical M of C_rem */
    int32_t  N;                /* logical N of C_rem */
    int32_t  m2;               /* quadrant M (multiple of tile_m) */
    int32_t  n2;               /* quadrant N (multiple of tile_n) */
    int32_t  k2;               /* quadrant K (multiple of 32) */
    int32_t  k_offset;         /* K block start inside [0, k2) */
    int32_t  k_len;            /* K block length (<= safe_k_block) */
    int32_t  a_row_stride;     /* row stride of A operand in int8 elements */
    int32_t  b_row_stride;     /* row stride of B operand in int8 elements */
    int32_t  c_row_off;        /* target quadrant row offset in C_rem (0 or m2) */
    int32_t  c_col_off;        /* target quadrant col offset in C_rem (0 or n2) */
    int32_t  swizzle_log2;     /* tile swizzle log2 */
    int32_t  slice_begin;      /* first slice index in moduli_u32 */
    int32_t  accum_q_in;       /* 0 = single-K; 1 = add Q_acc[r,c] before epilogue */
    int32_t  ep_mode;          /* 0..4 for kblock_epilogue */
    int32_t  pad0;
} ozaki_mtl_wino_gemm_params_t;

static_assert(sizeof(ozaki_mtl_wino_gemm_params_t) == 112,
              "ozaki_mtl_wino_gemm_params_t size mismatch");

struct alignas(8) WinoChar8 {
    char4 v0;
    char4 v1;
};
static_assert(sizeof(WinoChar8) == 8, "WinoChar8 size mismatch");

struct alignas(8) WinoUchar8 {
    uchar4 v0;
    uchar4 v1;
};
static_assert(sizeof(WinoUchar8) == 8, "WinoUchar8 size mismatch");

/* Precomputed reciprocal & bias tables matching ozaki_gemm_mpp.metal */
struct WinoReciprocalTable { uint value[257]; };
constexpr WinoReciprocalTable wino_make_reciprocal_table() {
    WinoReciprocalTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 0xffffffffu / m;
    return table;
}
constant constexpr WinoReciprocalTable wino_mod_reciprocal = wino_make_reciprocal_table();

struct WinoModBiasTable { uint value[257]; };
constexpr WinoModBiasTable wino_make_mod_bias_table() {
    WinoModBiasTable table = {};
    for (uint m = 2; m <= 255; ++m) table.value[m] = 0x80000000u % m;
    return table;
}
constant constexpr WinoModBiasTable wino_mod_bias_i32 = wino_make_mod_bias_table();

inline uint wino_reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint wino_add_mod(uint a, uint b, uint m) {
    uint s = a + b;
    return (s >= m) ? (s - m) : s;
}

inline uint wino_sub_mod(uint a, uint b, uint m) {
    return (a >= b) ? (a - b) : (a + m - b);
}

inline uint2 wino_swizzle_tile_xy(uint2 tgid_xy, int tiles_n, int tiles_m, int swizzle_log2) {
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

/* ============================================================================
 * 1. Skewed-Plane FastMM NAX INT8 GEMM (63.53 TOPS + Zero Cache-Set Aliasing!)
 * ============================================================================ */
kernel void fastmm_gemm_mod_u8_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_fastmm_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = wino_swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
    const size_t a_off = (size_t)tgid.z * (size_t)p.a_plane_stride;
    const size_t b_off = (size_t)tgid.z * (size_t)p.b_plane_stride;
    const size_t c_off = (size_t)tgid.z * (size_t)p.c_plane_stride;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N));
    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint m_val = moduli_u32[tgid.z];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)(as_type<uint>(cT[i]) & 255u);
            }
        }
    } else {
        const uint recip = wino_mod_reciprocal.value[m_val];
        const uint bias  = wino_mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint r = wino_reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                r = (r >= bias) ? (r - bias) : (r + m_val - bias);
                const size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)r;
            }
        }
    }
}

kernel void fastmm_gemm_mod_u8_general(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_fastmm_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = wino_swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
    const size_t a_off = (size_t)tgid.z * (size_t)p.a_plane_stride + (size_t)p.k_offset;
    const size_t b_off = (size_t)tgid.z * (size_t)p.b_plane_stride + (size_t)p.k_offset;
    const size_t c_off = (size_t)tgid.z * (size_t)p.c_plane_stride;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.k_len, p.M), array<int32_t, 2>{1, p.K_pad});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.k_len, p.N), array<int32_t, 2>{1, p.K_pad});
    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint m_val = moduli_u32[tgid.z];
    const uint recip = wino_mod_reciprocal.value[m_val];
    const uint bias  = wino_mod_bias_i32.value[m_val];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    const bool accum = (p.accumulate_rem != 0);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
            uint r;
            if (m_val == 256u) {
                r = as_type<uint>(cT[i]) & 255u;
            } else {
                r = wino_reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                r = (r >= bias) ? (r - bias) : (r + m_val - bias);
            }
            if (accum) {
                const uint prev = (uint)C_rem[pos];
                r = (m_val == 256u) ? ((prev + r) & 255u) : wino_add_mod(prev, r, m_val);
            }
            C_rem[pos] = (uint8_t)r;
        }
    }
}

/* ============================================================================
 * 2. Modular Helpers & Single-Pass Fused Winograd Builders (S4, T4, A7, B7)
 * ============================================================================ */
inline char4 wino_center_reduce_k2_s4(short4 s, short4 mv, short4 h, uint32_t m_val) {
    if (m_val == 256u) return as_type<char4>(uchar4(s));
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

inline char4 wino_center_reduce_k4_s4(short4 s, short4 mv, short4 h, uint32_t m_val) {
    if (m_val == 256u) return as_type<char4>(uchar4(s));
    const short4 m2 = mv + mv;
    const short4 hm = h + mv;
    s = select(s, s - m2, s > hm);
    s = select(s, s + m2, s < -hm);
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

inline WinoChar8 wino_c8_add(WinoChar8 a, WinoChar8 b, short4 mv, short4 h, uint32_t m_val) {
    return {
        wino_center_reduce_k2_s4(short4(a.v0) + short4(b.v0), mv, h, m_val),
        wino_center_reduce_k2_s4(short4(a.v1) + short4(b.v1), mv, h, m_val)
    };
}

inline WinoChar8 wino_c8_sub(WinoChar8 a, WinoChar8 b, short4 mv, short4 h, uint32_t m_val) {
    return {
        wino_center_reduce_k2_s4(short4(a.v0) - short4(b.v0), mv, h, m_val),
        wino_center_reduce_k2_s4(short4(a.v1) - short4(b.v1), mv, h, m_val)
    };
}

/* Single-pass fused S1..S4 builder (reads A ONCE, writes 4 skewed S planes/slice!) */
kernel void wino_build_s4_batched(
    device const WinoChar8 *A_in8 [[buffer(0)]],
    device WinoChar8 *S_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_build_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int kk8 = (int)gid.x;
    const int rr  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= p.k2_8 || rr >= p.rows || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint32_t m_val = moduli_u32[t];
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));

    const size_t base = (size_t)p.src_base8 + (size_t)z * (size_t)p.src_plane_stride8;
    const size_t rs8  = (size_t)p.src_row_stride8;
    const size_t r0   = (size_t)rr * rs8;
    const size_t r1   = (size_t)(p.rows + rr) * rs8;
    const size_t c0   = (size_t)kk8;
    const size_t c1   = (size_t)(p.k2_8 + kk8);

    const WinoChar8 a11 = A_in8[base + r0 + c0];
    const WinoChar8 a12 = A_in8[base + r0 + c1];
    const WinoChar8 a21 = A_in8[base + r1 + c0];
    const WinoChar8 a22 = A_in8[base + r1 + c1];

    const WinoChar8 s1 = wino_c8_add(a21, a22, mv, h, m_val);
    const WinoChar8 s2 = wino_c8_sub(s1,  a11, mv, h, m_val);
    const WinoChar8 s3 = wino_c8_sub(a11, a21, mv, h, m_val);
    const WinoChar8 s4 = wino_c8_sub(a12, s2,  mv, h, m_val);

    const size_t dp = (size_t)p.dst_plane_stride8;
    const size_t elem = (size_t)rr * (size_t)p.k2_8 + (size_t)kk8;
    const size_t z_off = (size_t)z * (size_t)4u;
    /* Layout: [4][num_slices] so all W slices of S_k are contiguous for tgid.z = W! */
    const size_t ws = (size_t)p.num_slices;
    S_out8[(0u * ws + (size_t)z) * dp + elem] = s1;
    S_out8[(1u * ws + (size_t)z) * dp + elem] = s2;
    S_out8[(2u * ws + (size_t)z) * dp + elem] = s3;
    S_out8[(3u * ws + (size_t)z) * dp + elem] = s4;
    (void)z_off;
}

/* Single-pass fused T1..T4 builder (reads transposed B ONCE, writes 4 skewed T planes/slice!) */
kernel void wino_build_t4_batched(
    device const WinoChar8 *B_in8 [[buffer(0)]],
    device WinoChar8 *T_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_build_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int kk8 = (int)gid.x;
    const int rr  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= p.k2_8 || rr >= p.rows || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint32_t m_val = moduli_u32[t];
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));

    const size_t base = (size_t)p.src_base8 + (size_t)z * (size_t)p.src_plane_stride8;
    const size_t rs8  = (size_t)p.src_row_stride8;
    const size_t r0   = (size_t)rr * rs8;
    const size_t r1   = (size_t)(p.rows + rr) * rs8;
    const size_t c0   = (size_t)kk8;
    const size_t c1   = (size_t)(p.k2_8 + kk8);

    const WinoChar8 b11 = B_in8[base + r0 + c0];
    const WinoChar8 b12 = B_in8[base + r1 + c0];
    const WinoChar8 b21 = B_in8[base + r0 + c1];
    const WinoChar8 b22 = B_in8[base + r1 + c1];

    const WinoChar8 t1 = wino_c8_sub(b12, b11, mv, h, m_val);
    const WinoChar8 t2 = wino_c8_sub(b22, t1,  mv, h, m_val);
    const WinoChar8 t3 = wino_c8_sub(b22, b12, mv, h, m_val);
    const WinoChar8 t4 = wino_c8_sub(t2,  b21, mv, h, m_val);

    const size_t dp = (size_t)p.dst_plane_stride8;
    const size_t elem = (size_t)rr * (size_t)p.k2_8 + (size_t)kk8;
    const size_t ws = (size_t)p.num_slices;
    T_out8[(0u * ws + (size_t)z) * dp + elem] = t1;
    T_out8[(1u * ws + (size_t)z) * dp + elem] = t2;
    T_out8[(2u * ws + (size_t)z) * dp + elem] = t3;
    T_out8[(3u * ws + (size_t)z) * dp + elem] = t4;
}

/* Single-pass fused A7 builder: outputs [A11, A12, S4, A22, S1, S2, S3] for single tgid.z=7*W GEMM! */
kernel void wino_build_a7_batched(
    device const WinoChar8 *A_in8 [[buffer(0)]],
    device WinoChar8 *A7_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_build_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int kk8 = (int)gid.x;
    const int rr  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= p.k2_8 || rr >= p.rows || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint32_t m_val = moduli_u32[t];
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));

    const size_t base = (size_t)p.src_base8 + (size_t)z * (size_t)p.src_plane_stride8;
    const size_t rs8  = (size_t)p.src_row_stride8;
    const size_t r0   = (size_t)rr * rs8;
    const size_t r1   = (size_t)(p.rows + rr) * rs8;
    const size_t c0   = (size_t)kk8;
    const size_t c1   = (size_t)(p.k2_8 + kk8);

    const WinoChar8 a11 = A_in8[base + r0 + c0];
    const WinoChar8 a12 = A_in8[base + r0 + c1];
    const WinoChar8 a21 = A_in8[base + r1 + c0];
    const WinoChar8 a22 = A_in8[base + r1 + c1];

    const WinoChar8 s1 = wino_c8_add(a21, a22, mv, h, m_val);
    const WinoChar8 s2 = wino_c8_sub(s1,  a11, mv, h, m_val);
    const WinoChar8 s3 = wino_c8_sub(a11, a21, mv, h, m_val);
    const WinoChar8 s4 = wino_c8_sub(a12, s2,  mv, h, m_val);

    const size_t dp = (size_t)p.dst_plane_stride8;
    const size_t elem = (size_t)rr * (size_t)p.k2_8 + (size_t)kk8;
    const size_t z7 = (size_t)z * 7u;
    A7_out8[(z7 + 0u) * dp + elem] = a11;
    A7_out8[(z7 + 1u) * dp + elem] = a12;
    A7_out8[(z7 + 2u) * dp + elem] = s4;
    A7_out8[(z7 + 3u) * dp + elem] = a22;
    A7_out8[(z7 + 4u) * dp + elem] = s1;
    A7_out8[(z7 + 5u) * dp + elem] = s2;
    A7_out8[(z7 + 6u) * dp + elem] = s3;
}

/* Single-pass fused B7 builder: outputs [B11, B21, B22, T4, T1, T2, T3] for single tgid.z=7*W GEMM! */
kernel void wino_build_b7_batched(
    device const WinoChar8 *B_in8 [[buffer(0)]],
    device WinoChar8 *B7_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_build_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int kk8 = (int)gid.x;
    const int rr  = (int)gid.y;
    const int z   = (int)gid.z;
    if (kk8 >= p.k2_8 || rr >= p.rows || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint32_t m_val = moduli_u32[t];
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));

    const size_t base = (size_t)p.src_base8 + (size_t)z * (size_t)p.src_plane_stride8;
    const size_t rs8  = (size_t)p.src_row_stride8;
    const size_t r0   = (size_t)rr * rs8;
    const size_t r1   = (size_t)(p.rows + rr) * rs8;
    const size_t c0   = (size_t)kk8;
    const size_t c1   = (size_t)(p.k2_8 + kk8);

    const WinoChar8 b11 = B_in8[base + r0 + c0];
    const WinoChar8 b12 = B_in8[base + r1 + c0];
    const WinoChar8 b21 = B_in8[base + r0 + c1];
    const WinoChar8 b22 = B_in8[base + r1 + c1];

    const WinoChar8 t1 = wino_c8_sub(b12, b11, mv, h, m_val);
    const WinoChar8 t2 = wino_c8_sub(b22, t1,  mv, h, m_val);
    const WinoChar8 t3 = wino_c8_sub(b22, b12, mv, h, m_val);
    const WinoChar8 t4 = wino_c8_sub(t2,  b21, mv, h, m_val);

    const size_t dp = (size_t)p.dst_plane_stride8;
    const size_t elem = (size_t)rr * (size_t)p.k2_8 + (size_t)kk8;
    const size_t z7 = (size_t)z * 7u;
    B7_out8[(z7 + 0u) * dp + elem] = b11;
    B7_out8[(z7 + 1u) * dp + elem] = b21;
    B7_out8[(z7 + 2u) * dp + elem] = b22;
    B7_out8[(z7 + 3u) * dp + elem] = t4;
    B7_out8[(z7 + 4u) * dp + elem] = t1;
    B7_out8[(z7 + 5u) * dp + elem] = t2;
    B7_out8[(z7 + 6u) * dp + elem] = t3;
}

/* ============================================================================
 * 3. Single-Pass Q[0..6] -> C_rem Winograd-7 Recombination (ALL m in [2, 256])
 * ============================================================================ */
inline uchar4 wino_recomb_mod4(short4 s, uint16_t m) {
    if (m == 256u) {
        return uchar4(s);
    }
    const ushort4 mv = ushort4(m);
    const ushort4 m2 = mv << 1;
    const ushort4 m4 = mv << 2;
    /* s in [-(m-1), 4*(m-1)] => s + m in [1, 5*m - 4] < 8*m */
    ushort4 u = ushort4(s + short4(m));
    u = select(u, u - m4, u >= m4);
    u = select(u, u - m2, u >= m2);
    u = select(u, u - mv, u >= mv);
    return uchar4(u);
}

inline uchar4 wino_acc_mod4(uchar4 prev, uchar4 r_new, uint16_t m) {
    if (m == 256u) {
        return prev + r_new;
    }
    const ushort4 mv = ushort4(m);
    ushort4 sum = ushort4(prev) + ushort4(r_new);
    sum = select(sum, sum - mv, sum >= mv);
    return uchar4(sum);
}

inline WinoUchar8 wino_acc_mod8(WinoUchar8 prev, WinoUchar8 r_new, uint16_t m) {
    return { wino_acc_mod4(prev.v0, r_new.v0, m), wino_acc_mod4(prev.v1, r_new.v1, m) };
}

inline uint8_t wino_acc_mod1(uint8_t prev, uint8_t r_new, uint16_t m) {
    const uint sum = (uint)prev + (uint)r_new;
    return (uint8_t)(sum >= (uint)m ? sum - (uint)m : sum);
}

template <bool Accum>
inline void wino_recombine_q7_vec8_impl(
    device const WinoUchar8 *Q_in8,
    device WinoUchar8 *C_rem8,
    constant uint *moduli_u32,
    constant ozaki_mtl_wino_recomb_params_t &p,
    uint3 gid)
{
    const int n2_8 = p.n2 >> 3;
    const int jj8  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (jj8 >= n2_8 || ii >= p.m2 || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t qp8 = (size_t)(p.q_plane_stride4 >> 1);
    const size_t elem = (size_t)ii * (size_t)n2_8 + (size_t)jj8;
    const size_t z7 = (size_t)z * 7u;

    const WinoUchar8 q0 = Q_in8[(z7 + 0u) * qp8 + elem];
    const WinoUchar8 q1 = Q_in8[(z7 + 1u) * qp8 + elem];
    const WinoUchar8 q2 = Q_in8[(z7 + 2u) * qp8 + elem];
    const WinoUchar8 q3 = Q_in8[(z7 + 3u) * qp8 + elem];
    const WinoUchar8 q4 = Q_in8[(z7 + 4u) * qp8 + elem];
    const WinoUchar8 q5 = Q_in8[(z7 + 5u) * qp8 + elem];
    const WinoUchar8 q6 = Q_in8[(z7 + 6u) * qp8 + elem];

    const short4 u2a = short4(q0.v0) + short4(q5.v0);
    const short4 u3a = u2a + short4(q6.v0);
    const short4 u4a = u2a + short4(q4.v0);
    const short4 u2b = short4(q0.v1) + short4(q5.v1);
    const short4 u3b = u2b + short4(q6.v1);
    const short4 u4b = u2b + short4(q4.v1);

    const WinoUchar8 c11 = { wino_recomb_mod4(short4(q0.v0) + short4(q1.v0), m),
                             wino_recomb_mod4(short4(q0.v1) + short4(q1.v1), m) };
    const WinoUchar8 c12 = { wino_recomb_mod4(u4a + short4(q2.v0), m),
                             wino_recomb_mod4(u4b + short4(q2.v1), m) };
    const WinoUchar8 c21 = { wino_recomb_mod4(u3a - short4(q3.v0), m),
                             wino_recomb_mod4(u3b - short4(q3.v1), m) };
    const WinoUchar8 c22 = { wino_recomb_mod4(u3a + short4(q4.v0), m),
                             wino_recomb_mod4(u3b + short4(q4.v1), m) };

    const int n8 = p.N >> 3;
    const size_t c_base8 = (size_t)t * (size_t)p.M * (size_t)n8;
    const int r1 = p.m2 + ii;
    const int c1 = n2_8 + jj8;

    if (ii < p.M && jj8 < n8) {
        const size_t pos = c_base8 + (size_t)ii * (size_t)n8 + (size_t)jj8;
        C_rem8[pos] = Accum ? wino_acc_mod8(C_rem8[pos], c11, m) : c11;
    }
    if (ii < p.M && c1 < n8) {
        const size_t pos = c_base8 + (size_t)ii * (size_t)n8 + (size_t)c1;
        C_rem8[pos] = Accum ? wino_acc_mod8(C_rem8[pos], c12, m) : c12;
    }
    if (r1 < p.M && jj8 < n8) {
        const size_t pos = c_base8 + (size_t)r1 * (size_t)n8 + (size_t)jj8;
        C_rem8[pos] = Accum ? wino_acc_mod8(C_rem8[pos], c21, m) : c21;
    }
    if (r1 < p.M && c1 < n8) {
        const size_t pos = c_base8 + (size_t)r1 * (size_t)n8 + (size_t)c1;
        C_rem8[pos] = Accum ? wino_acc_mod8(C_rem8[pos], c22, m) : c22;
    }
}

kernel void wino_recombine_q7_vec8(
    device const WinoUchar8 *Q_in8 [[buffer(0)]],
    device WinoUchar8 *C_rem8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec8_impl<false>(Q_in8, C_rem8, moduli_u32, p, gid); }

kernel void wino_recombine_q7_vec8_acc(
    device const WinoUchar8 *Q_in8 [[buffer(0)]],
    device WinoUchar8 *C_rem8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec8_impl<true>(Q_in8, C_rem8, moduli_u32, p, gid); }

template <bool Accum>
inline void wino_recombine_q7_vec4_impl(
    device const uchar4 *Q_in4,
    device uchar4 *C_rem4,
    constant uint *moduli_u32,
    constant ozaki_mtl_wino_recomb_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.n2 >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (jj4 >= n2_4 || ii >= p.m2 || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t qp = (size_t)p.q_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;
    const size_t z7 = (size_t)z * 7u;

    const short4 q0 = short4(Q_in4[(z7 + 0u) * qp + elem]);
    const short4 q1 = short4(Q_in4[(z7 + 1u) * qp + elem]);
    const short4 q2 = short4(Q_in4[(z7 + 2u) * qp + elem]);
    const short4 q3 = short4(Q_in4[(z7 + 3u) * qp + elem]);
    const short4 q4 = short4(Q_in4[(z7 + 4u) * qp + elem]);
    const short4 q5 = short4(Q_in4[(z7 + 5u) * qp + elem]);
    const short4 q6 = short4(Q_in4[(z7 + 6u) * qp + elem]);

    const short4 u2  = q0 + q5;
    const short4 u3  = u2 + q6;
    const short4 u4  = u2 + q4;
    const uchar4 c11 = wino_recomb_mod4(q0 + q1, m);
    const uchar4 c12 = wino_recomb_mod4(u4 + q2, m);
    const uchar4 c21 = wino_recomb_mod4(u3 - q3, m);
    const uchar4 c22 = wino_recomb_mod4(u3 + q4, m);

    const int n4 = p.N >> 2;
    const size_t c_base4 = (size_t)t * (size_t)p.M * (size_t)n4;
    const int r1 = p.m2 + ii;
    const int c1 = n2_4 + jj4;

    if (ii < p.M && jj4 < n4) {
        const size_t pos = c_base4 + (size_t)ii * (size_t)n4 + (size_t)jj4;
        C_rem4[pos] = Accum ? wino_acc_mod4(C_rem4[pos], c11, m) : c11;
    }
    if (ii < p.M && c1 < n4) {
        const size_t pos = c_base4 + (size_t)ii * (size_t)n4 + (size_t)c1;
        C_rem4[pos] = Accum ? wino_acc_mod4(C_rem4[pos], c12, m) : c12;
    }
    if (r1 < p.M && jj4 < n4) {
        const size_t pos = c_base4 + (size_t)r1 * (size_t)n4 + (size_t)jj4;
        C_rem4[pos] = Accum ? wino_acc_mod4(C_rem4[pos], c21, m) : c21;
    }
    if (r1 < p.M && c1 < n4) {
        const size_t pos = c_base4 + (size_t)r1 * (size_t)n4 + (size_t)c1;
        C_rem4[pos] = Accum ? wino_acc_mod4(C_rem4[pos], c22, m) : c22;
    }
}

kernel void wino_recombine_q7_vec4(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec4_impl<false>(Q_in4, C_rem4, moduli_u32, p, gid); }

kernel void wino_recombine_q7_vec4_acc(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec4_impl<true>(Q_in4, C_rem4, moduli_u32, p, gid); }

template <bool Accum>
inline void wino_recombine_q7_impl(
    device const uchar4 *Q_in4,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_wino_recomb_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.n2 >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (jj4 >= n2_4 || ii >= p.m2 || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t qp = (size_t)p.q_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;
    const size_t z7 = (size_t)z * 7u;

    const short4 q0 = short4(Q_in4[(z7 + 0u) * qp + elem]);
    const short4 q1 = short4(Q_in4[(z7 + 1u) * qp + elem]);
    const short4 q2 = short4(Q_in4[(z7 + 2u) * qp + elem]);
    const short4 q3 = short4(Q_in4[(z7 + 3u) * qp + elem]);
    const short4 q4 = short4(Q_in4[(z7 + 4u) * qp + elem]);
    const short4 q5 = short4(Q_in4[(z7 + 5u) * qp + elem]);
    const short4 q6 = short4(Q_in4[(z7 + 6u) * qp + elem]);

    const short4 u2  = q0 + q5;
    const short4 u3  = u2 + q6;
    const short4 u4  = u2 + q4;
    const uchar4 c11 = wino_recomb_mod4(q0 + q1, m);
    const uchar4 c12 = wino_recomb_mod4(u4 + q2, m);
    const uchar4 c21 = wino_recomb_mod4(u3 - q3, m);
    const uchar4 c22 = wino_recomb_mod4(u3 + q4, m);

    const size_t c_base = (size_t)t * (size_t)p.M * (size_t)p.N;
    const int col0 = jj4 << 2;
    const int col1 = p.n2 + col0;
    const int r1   = p.m2 + ii;

    const uint8_t a11[4] = {c11.x, c11.y, c11.z, c11.w};
    const uint8_t a12[4] = {c12.x, c12.y, c12.z, c12.w};
    const uint8_t a21[4] = {c21.x, c21.y, c21.z, c21.w};
    const uint8_t a22[4] = {c22.x, c22.y, c22.z, c22.w};

    if (ii < p.M) {
        const size_t ro = c_base + (size_t)ii * (size_t)p.N;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (col0 + l < p.N) {
                const size_t pos = ro + (size_t)(col0 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a11[l], m) : a11[l];
            }
            if (col1 + l < p.N) {
                const size_t pos = ro + (size_t)(col1 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a12[l], m) : a12[l];
            }
        }
    }
    if (r1 < p.M) {
        const size_t ro = c_base + (size_t)r1 * (size_t)p.N;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (col0 + l < p.N) {
                const size_t pos = ro + (size_t)(col0 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a21[l], m) : a21[l];
            }
            if (col1 + l < p.N) {
                const size_t pos = ro + (size_t)(col1 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a22[l], m) : a22[l];
            }
        }
    }
}

kernel void wino_recombine_q7(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_impl<false>(Q_in4, C_rem, moduli_u32, p, gid); }

kernel void wino_recombine_q7_acc(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_impl<true>(Q_in4, C_rem, moduli_u32, p, gid); }

/* ============================================================================
 * 4. Individual Single-Expr Builders (for ultra-low-scratch slice-0 aliasing)
 * ============================================================================ */
template <int ExprId>
inline char4 wino_eval_char4(
    char4 q11, char4 q12, char4 q21, char4 q22,
    uint32_t m_val, short4 mv, short4 h)
{
    short4 s;
    if (ExprId == 0)      s = short4(q21) + short4(q22);
    else if (ExprId == 1) s = short4(q21) + short4(q22) - short4(q11);
    else if (ExprId == 2) s = short4(q11) - short4(q21);
    else if (ExprId == 3) s = short4(q11) + short4(q12) - short4(q21) - short4(q22);
    else if (ExprId == 4) s = short4(q12) - short4(q11);
    else if (ExprId == 5) s = short4(q11) - short4(q12) + short4(q22);
    else if (ExprId == 6) s = short4(q22) - short4(q12);
    else                  s = short4(q11) - short4(q12) - short4(q21) + short4(q22);

    if (ExprId == 3 || ExprId == 7) {
        return wino_center_reduce_k4_s4(s, mv, h, m_val);
    }
    return wino_center_reduce_k2_s4(s, mv, h, m_val);
}

template <int ExprId>
inline void wino_build_expr_impl(
    device const WinoChar8 *src8,
    device WinoChar8 *dst8,
    constant ozaki_mtl_wino_build_params_t &p,
    uint2 gid)
{
    const int kk8 = (int)gid.x;
    const int rr  = (int)gid.y;
    if (kk8 >= p.k2_8 || rr >= p.rows) return;

    const size_t rs8  = (size_t)p.src_row_stride8;
    const size_t base = (size_t)p.src_base8;
    const size_t r0   = (size_t)rr * rs8;
    const size_t r1   = (size_t)(p.rows + rr) * rs8;
    const size_t c0   = (size_t)kk8;
    const size_t c1   = (size_t)(p.k2_8 + kk8);

    constexpr bool is_b = (ExprId >= 4);
    WinoChar8 q11 = {char4(0), char4(0)};
    WinoChar8 q12 = {char4(0), char4(0)};
    WinoChar8 q21 = {char4(0), char4(0)};
    WinoChar8 q22 = {char4(0), char4(0)};

    if (!is_b) {
        if (ExprId == 1 || ExprId == 2 || ExprId == 3) q11 = src8[base + r0 + c0];
        if (ExprId == 3)                               q12 = src8[base + r0 + c1];
        if (ExprId == 0 || ExprId == 1 || ExprId == 2 || ExprId == 3) q21 = src8[base + r1 + c0];
        if (ExprId == 0 || ExprId == 1 || ExprId == 3) q22 = src8[base + r1 + c1];
    } else {
        if (ExprId == 4 || ExprId == 5 || ExprId == 7) q11 = src8[base + r0 + c0];
        if (ExprId == 4 || ExprId == 5 || ExprId == 6 || ExprId == 7) q12 = src8[base + r1 + c0];
        if (ExprId == 7)                               q21 = src8[base + r0 + c1];
        if (ExprId == 5 || ExprId == 6 || ExprId == 7) q22 = src8[base + r1 + c1];
    }

    const uint32_t m_val = p.m_val;
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));

    WinoChar8 out = {
        wino_eval_char4<ExprId>(q11.v0, q12.v0, q21.v0, q22.v0, m_val, mv, h),
        wino_eval_char4<ExprId>(q11.v1, q12.v1, q21.v1, q22.v1, m_val, mv, h)
    };
    dst8[(size_t)rr * (size_t)p.k2_8 + (size_t)kk8] = out;
}

#define OZAKI_DEFINE_WINO_BUILD(NAME, ID)                                          \
kernel void NAME(                                                                  \
    device const WinoChar8 *src8 [[buffer(0)]],                                    \
    device WinoChar8 *dst8 [[buffer(1)]],                                          \
    constant ozaki_mtl_wino_build_params_t &p [[buffer(2)]],                       \
    uint2 gid [[thread_position_in_grid]])                                         \
{                                                                                  \
    wino_build_expr_impl<ID>(src8, dst8, p, gid);                                  \
}

OZAKI_DEFINE_WINO_BUILD(wino_build_s1, 0)
OZAKI_DEFINE_WINO_BUILD(wino_build_s2, 1)
OZAKI_DEFINE_WINO_BUILD(wino_build_s3, 2)
OZAKI_DEFINE_WINO_BUILD(wino_build_s4, 3)
OZAKI_DEFINE_WINO_BUILD(wino_build_t1, 4)
OZAKI_DEFINE_WINO_BUILD(wino_build_t2, 5)
OZAKI_DEFINE_WINO_BUILD(wino_build_t3, 6)
OZAKI_DEFINE_WINO_BUILD(wino_build_t4, 7)

/* ============================================================================
 * 5. Batched Zero-Q[7] Fused-Epilogue Winograd-7 GEMMs (tgid.z = wave slices!)
 * ============================================================================ */
template <int EpMode, bool Aligned>
inline void wino_apply_epilogue_elem(
    uint q, int r, int c, uint m_val,
    device uint8_t *T_tmp,
    device uint8_t *C_rem,
    size_t c_plane_off,
    constant ozaki_mtl_wino_gemm_params_t &p)
{
    const size_t tmp_pos = (size_t)r * (size_t)p.n2 + (size_t)c;
    if (EpMode == 0) {
        T_tmp[tmp_pos] = (uint8_t)q;
    } else if (EpMode == 1) {
        const int orow = p.c_row_off + r;
        const int ocol = p.c_col_off + c;
        if (Aligned || (orow < p.M && ocol < p.N)) {
            const uint t0 = (uint)T_tmp[tmp_pos];
            const size_t cpos = c_plane_off + (size_t)orow * (size_t)p.N + (size_t)ocol;
            C_rem[cpos] = (m_val == 256u)
                ? (uint8_t)(t0 + q)
                : (uint8_t)wino_add_mod(t0, q, m_val);
        }
    } else if (EpMode == 2) {
        const uint t0 = (uint)T_tmp[tmp_pos];
        T_tmp[tmp_pos] = (m_val == 256u)
            ? (uint8_t)(t0 + q)
            : (uint8_t)wino_add_mod(t0, q, m_val);
    } else if (EpMode == 3) {
        const int orow = p.c_row_off + r;
        const int ocol = p.c_col_off + c;
        if (Aligned || (orow < p.M && ocol < p.N)) {
            const uint t0 = (uint)T_tmp[tmp_pos];
            const size_t cpos = c_plane_off + (size_t)orow * (size_t)p.N + (size_t)ocol;
            C_rem[cpos] = (m_val == 256u)
                ? (uint8_t)(t0 - q)
                : (uint8_t)wino_sub_mod(t0, q, m_val);
        }
    } else {
        const int col12 = p.n2 + c;
        if (Aligned || (r < p.M && col12 < p.N)) {
            const size_t pos12 = c_plane_off + (size_t)r * (size_t)p.N + (size_t)col12;
            const uint c12 = (uint)C_rem[pos12];
            C_rem[pos12] = (m_val == 256u)
                ? (uint8_t)(c12 + q)
                : (uint8_t)wino_add_mod(c12, q, m_val);
        }
        const int row22 = p.m2 + r;
        if (Aligned || (row22 < p.M && col12 < p.N)) {
            const uint t0 = (uint)T_tmp[tmp_pos];
            const size_t pos22 = c_plane_off + (size_t)row22 * (size_t)p.N + (size_t)col12;
            C_rem[pos22] = (m_val == 256u)
                ? (uint8_t)(t0 + q)
                : (uint8_t)wino_add_mod(t0, q, m_val);
        }
    }
}

template <int EpMode, bool Aligned, typename CoopT>
inline void wino_run_epilogue(
    thread CoopT &cT,
    uint2 tile,
    uint m_val,
    device uint8_t *T_tmp,
    device uint8_t *C_rem,
    size_t c_plane_off,
    constant ozaki_mtl_wino_gemm_params_t &p)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint q = as_type<uint>(cT[i]) & 255u;
                wino_apply_epilogue_elem<EpMode, Aligned>(
                    q, base_row + idx[1], base_col + idx[0], 256u, T_tmp, C_rem, c_plane_off, p);
            }
        }
    } else {
        const uint recip = wino_mod_reciprocal.value[m_val];
        const uint bias  = wino_mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint r = wino_reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                const uint q = (r >= bias) ? (r - bias) : (r + m_val - bias);
                wino_apply_epilogue_elem<EpMode, Aligned>(
                    q, base_row + idx[1], base_col + idx[0], m_val, T_tmp, C_rem, c_plane_off, p);
            }
        }
    }
}

template <int EpMode, bool AStrided, bool BStrided, bool Aligned>
inline void wino_gemm_single_k_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *T_tmp_base,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_wino_gemm_params_t &p,
    uint3 tgid)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = wino_swizzle_tile_xy(tgid.xy, p.n2 / SN, p.m2 / SM, p.swizzle_log2);
    const size_t z = (size_t)tgid.z;
    const size_t a_off = (size_t)p.a_off + z * (size_t)p.a_slice_stride;
    const size_t b_off = (size_t)p.b_off + z * (size_t)p.b_slice_stride;
    device uint8_t *T_tmp = T_tmp_base + z * (size_t)p.tmp_slice_stride;
    const size_t c_plane_off = (size_t)p.c_plane_off + z * (size_t)p.M * (size_t)p.N;
    const uint m_val = moduli_u32[p.slice_begin + (int)tgid.z];

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    if (AStrided && BStrided) {
        auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            A_ptr + a_off, dextents<int32_t, 2>(p.k2, p.m2), array<int32_t, 2>{1, p.a_row_stride});
        auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            B_ptr + b_off, dextents<int32_t, 2>(p.k2, p.n2), array<int32_t, 2>{1, p.b_row_stride});
        auto mA = A.slice(0, (int)(tile.y * SM));
        auto mB = B.slice(0, (int)(tile.x * SN));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);
        wino_run_epilogue<EpMode, Aligned>(cT, tile, m_val, T_tmp, C_rem, c_plane_off, p);
    } else if (AStrided && !BStrided) {
        auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            A_ptr + a_off, dextents<int32_t, 2>(p.k2, p.m2), array<int32_t, 2>{1, p.a_row_stride});
        auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            B_ptr + b_off, dextents<int32_t, 2>(p.k2, p.n2));
        auto mA = A.slice(0, (int)(tile.y * SM));
        auto mB = B.slice(0, (int)(tile.x * SN));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);
        wino_run_epilogue<EpMode, Aligned>(cT, tile, m_val, T_tmp, C_rem, c_plane_off, p);
    } else if (!AStrided && BStrided) {
        auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            A_ptr + a_off, dextents<int32_t, 2>(p.k2, p.m2));
        auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            B_ptr + b_off, dextents<int32_t, 2>(p.k2, p.n2), array<int32_t, 2>{1, p.b_row_stride});
        auto mA = A.slice(0, (int)(tile.y * SM));
        auto mB = B.slice(0, (int)(tile.x * SN));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);
        wino_run_epilogue<EpMode, Aligned>(cT, tile, m_val, T_tmp, C_rem, c_plane_off, p);
    } else {
        auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            A_ptr + a_off, dextents<int32_t, 2>(p.k2, p.m2));
        auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            B_ptr + b_off, dextents<int32_t, 2>(p.k2, p.n2));
        auto mA = A.slice(0, (int)(tile.y * SM));
        auto mB = B.slice(0, (int)(tile.x * SN));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);
        wino_run_epilogue<EpMode, Aligned>(cT, tile, m_val, T_tmp, C_rem, c_plane_off, p);
    }
}

#define OZAKI_DEFINE_WINO_GEMM(NAME, EP, ASTR, BSTR, ALN)                           \
kernel void NAME(                                                                   \
    device int8_t *A_ptr [[buffer(0)]],                                             \
    device int8_t *B_ptr [[buffer(1)]],                                             \
    device uint8_t *T_tmp [[buffer(2)]],                                            \
    device uint8_t *C_rem [[buffer(3)]],                                            \
    constant uint *moduli_u32 [[buffer(4)]],                                        \
    constant ozaki_mtl_wino_gemm_params_t &p [[buffer(5)]],                         \
    uint3 tgid [[threadgroup_position_in_grid]])                                    \
{                                                                                   \
    wino_gemm_single_k_impl<EP, ASTR, BSTR, ALN>(A_ptr, B_ptr, T_tmp, C_rem, moduli_u32, p, tgid); \
}

OZAKI_DEFINE_WINO_GEMM(wino_gemm_q0_store_tmp,       0, true,  true,  true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q1_add_c_aligned,   1, true,  true,  true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q1_add_c_general,   1, true,  true,  false)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q56_acc_tmp,        2, false, false, true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q2_add_c_aligned,   1, false, true,  true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q2_add_c_general,   1, false, true,  false)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q3_sub_c_aligned,   3, true,  false, true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q3_sub_c_general,   3, true,  false, false)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q4_dual_c_aligned,  4, false, false, true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q4_dual_c_general,  4, false, false, false)

/* Multi-K-block fallback kernels (Apple8/M2 when k2 > max_safe_k_block) */
kernel void wino_gemm_kblock_accum(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *Q_acc_base [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_wino_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = wino_swizzle_tile_xy(tgid.xy, p.n2 / SN, p.m2 / SM, p.swizzle_log2);
    const size_t z = (size_t)tgid.z;
    const size_t a_off = (size_t)p.a_off + z * (size_t)p.a_slice_stride + (size_t)p.k_offset;
    const size_t b_off = (size_t)p.b_off + z * (size_t)p.b_slice_stride + (size_t)p.k_offset;
    device uint8_t *Q_acc = Q_acc_base + z * (size_t)p.tmp_slice_stride;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.k_len, p.m2), array<int32_t, 2>{1, p.a_row_stride});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.k_len, p.n2), array<int32_t, 2>{1, p.b_row_stride});

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint m_val = moduli_u32[p.slice_begin + (int)tgid.z];
    const uint recip = wino_mod_reciprocal.value[m_val];
    const uint bias  = wino_mod_bias_i32.value[m_val];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    const bool acc = (p.accum_q_in != 0);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const size_t pos = (size_t)(base_row + idx[1]) * (size_t)p.n2 + (size_t)(base_col + idx[0]);
            uint q;
            if (m_val == 256u) {
                q = as_type<uint>(cT[i]) & 255u;
            } else {
                uint r = wino_reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                q = (r >= bias) ? (r - bias) : (r + m_val - bias);
            }
            if (acc) {
                const uint prev = (uint)Q_acc[pos];
                q = (m_val == 256u) ? ((prev + q) & 255u) : wino_add_mod(prev, q, m_val);
            }
            Q_acc[pos] = (uint8_t)q;
        }
    }
}

kernel void wino_gemm_kblock_epilogue(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *T_tmp_base [[buffer(2)]],
    device uint8_t *C_rem [[buffer(3)]],
    device const uint8_t *Q_acc_base [[buffer(4)]],
    constant uint *moduli_u32 [[buffer(5)]],
    constant ozaki_mtl_wino_gemm_params_t &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = wino_swizzle_tile_xy(tgid.xy, p.n2 / SN, p.m2 / SM, p.swizzle_log2);
    const size_t z = (size_t)tgid.z;
    const size_t a_off = (size_t)p.a_off + z * (size_t)p.a_slice_stride + (size_t)p.k_offset;
    const size_t b_off = (size_t)p.b_off + z * (size_t)p.b_slice_stride + (size_t)p.k_offset;
    device uint8_t *T_tmp = T_tmp_base + z * (size_t)p.tmp_slice_stride;
    device const uint8_t *Q_acc = Q_acc_base + z * (size_t)p.tmp_slice_stride;
    const size_t c_plane_off = (size_t)p.c_plane_off + z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.k_len, p.m2), array<int32_t, 2>{1, p.a_row_stride});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.k_len, p.n2), array<int32_t, 2>{1, p.b_row_stride});

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint m_val = moduli_u32[p.slice_begin + (int)tgid.z];
    const uint recip = wino_mod_reciprocal.value[m_val];
    const uint bias  = wino_mod_bias_i32.value[m_val];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    const bool acc = (p.accum_q_in != 0);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int r = base_row + idx[1];
            const int c = base_col + idx[0];
            uint q;
            if (m_val == 256u) {
                q = as_type<uint>(cT[i]) & 255u;
            } else {
                uint rem = wino_reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                q = (rem >= bias) ? (rem - bias) : (rem + m_val - bias);
            }
            if (acc) {
                const uint prev = (uint)Q_acc[(size_t)r * (size_t)p.n2 + (size_t)c];
                q = (m_val == 256u) ? ((prev + q) & 255u) : wino_add_mod(prev, q, m_val);
            }
            if (p.ep_mode == 0) {
                wino_apply_epilogue_elem<0, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else if (p.ep_mode == 1) {
                wino_apply_epilogue_elem<1, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else if (p.ep_mode == 2) {
                wino_apply_epilogue_elem<2, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else if (p.ep_mode == 3) {
                wino_apply_epilogue_elem<3, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else {
                wino_apply_epilogue_elem<4, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            }
        }
    }
}

/* ============================================================================
 * 6. Winograd Fusion #1: Direct FP64 Encode -> Winograd A7/B7 (Real & Z2M)
 *    Zero A_mod / B_mod allocation or DRAM round-trip!
 * ============================================================================ */

typedef struct {
    uint64_t dst_plane_stride_vec; /* Real: char4 stride; Z2M: char2 stride */
    int32_t  rows;                 /* logical M (A) or N (B) */
    int32_t  cols;                 /* logical K */
    int32_t  half_rows;            /* m2 (A) or n2 (B) */
    int32_t  half_cols;            /* k2 (multiple of 32) */
    uint32_t vec_stride;           /* A: lda; B: 1 */
    uint32_t elem_stride;          /* A: 1; B: ldb */
    int32_t  slice_begin;          /* Real: slice idx; Z2M: complex modulus idx (0..s-1) */
    int32_t  num_slices;           /* Real: # slices; Z2M: # complex moduli */
    uint32_t std_mod_tag;          /* Real: 0/1; Z2M: 1 if slice_begin+num_slices <= 18 */
    int32_t  pad0;
    int32_t  pad1;
    int32_t  pad2;
    int32_t  pad3;
} ozaki_mtl_wino_fused_enc_params_t;

static_assert(sizeof(ozaki_mtl_wino_fused_enc_params_t) == 64,
              "ozaki_mtl_wino_fused_enc_params_t size mismatch");

typedef struct {
    uint32_t m[22];
    uint32_t r[22];
} ozaki_mtl_wino_z2m_moduli_buf_t;

static_assert(sizeof(ozaki_mtl_wino_z2m_moduli_buf_t) == 176,
              "ozaki_mtl_wino_z2m_moduli_buf_t size mismatch");

struct WinoPow2ModTable { uint value[257]; };
constexpr WinoPow2ModTable wino_make_pow2_mod_table(uint shift) {
    WinoPow2ModTable table = {};
    for (uint m = 2; m <= 256; ++m) {
        uint r = 1u % m;
        for (uint i = 0; i < shift; ++i) r = (r << 1) % m;
        table.value[m] = r;
    }
    return table;
}
constant constexpr WinoPow2ModTable wino_enc_r16 = wino_make_pow2_mod_table(16u);
constant constexpr WinoPow2ModTable wino_enc_r32 = wino_make_pow2_mod_table(32u);
constant constexpr WinoPow2ModTable wino_enc_r48 = wino_make_pow2_mod_table(48u);

struct WinoFloatInvTable { float value[257]; };
constexpr WinoFloatInvTable wino_make_finv_table() {
    WinoFloatInvTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 1.0f / float(m);
    return table;
}
constant constexpr WinoFloatInvTable wino_enc_finv = wino_make_finv_table();

constant uint WINO_ENC_FLAG_SIGN      = 1u;
constant uint WINO_ENC_FLAG_ZERO      = 2u;
constant uint WINO_ENC_FLAG_BIG_SHIFT = 4u;

struct WinoEncElem {
    uint u_hi;
    uint u_lo;
    uint flags;
    int  total_shift;
};

inline WinoEncElem wino_zero_enc_elem() {
    WinoEncElem z = {0u, 0u, WINO_ENC_FLAG_ZERO, 0};
    return z;
}

inline WinoEncElem wino_prep_u2(uint2 p, int sh) {
    uint sign = (p.y >> 31) & 1u;
    uint bexp = (p.y >> 20) & 0x7FFu;
    uint frac_hi = p.y & 0xFFFFFu;
    uint lo32 = p.x;

    if (bexp == 0u && frac_hi == 0u && lo32 == 0u) {
        return wino_zero_enc_elem();
    }

    int exp_unbiased;
    uint hi21;
    if (bexp == 0u) {
        exp_unbiased = -1022;
        hi21 = frac_hi;
    } else {
        exp_unbiased = (int)bexp - 1023;
        hi21 = (1u << 20) | frac_hi;
    }

    int total_shift = exp_unbiased - 52 + sh;
    if (total_shift <= -53) {
        return wino_zero_enc_elem();
    }
    if (total_shift > 24) {
        WinoEncElem out = {hi21, lo32, sign | WINO_ENC_FLAG_BIG_SHIFT, total_shift};
        return out;
    }

    uint u_hi = hi21;
    uint u_lo = lo32;
    uint lshift = 0u;
    if (total_shift < 0) {
        int rsh = -total_shift;
        if (rsh >= 32) {
            u_lo = hi21 >> (uint)(rsh - 32);
            u_hi = 0u;
        } else {
            u_lo = (lo32 >> (uint)rsh) | (hi21 << (uint)(32 - rsh));
            u_hi = hi21 >> (uint)rsh;
        }
        if (u_lo == 0u && u_hi == 0u) {
            return wino_zero_enc_elem();
        }
    } else if (total_shift <= 11) {
        if (total_shift > 0) {
            uint sh_l = (uint)total_shift;
            u_hi = (hi21 << sh_l) | (lo32 >> (32u - sh_l));
            u_lo = lo32 << sh_l;
        }
    } else {
        lshift = (uint)total_shift;
    }
    WinoEncElem out = {u_hi, u_lo, sign | (lshift << 3), total_shift};
    return out;
}

inline uint wino_pow2_mod_u32(int exp, uint m, uint recip) {
    uint result = 1u, base = 2u;
    for (uint e = (uint)exp; e; e >>= 1) {
        if (e & 1u) result = wino_reduce_u32(result * base, m, recip);
        base = wino_reduce_u32(base * base, m, recip);
    }
    return result;
}

inline int8_t wino_enc_mod256_fast(uint u_lo, bool is_neg) {
    return (int8_t)(is_neg ? (0u - u_lo) : u_lo);
}

inline int8_t wino_enc_mod_fast_odd(
    uint u_hi, uint u_lo, bool is_neg,
    int m_i, float inv_m, uint r48, uint r32, uint r16, int hc)
{
    ushort2 hi16 = as_type<ushort2>(u_hi);
    ushort2 lo16 = as_type<ushort2>(u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    int q = (int)rint(float(sum) * inv_m);
    int r = (int)sum - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)(is_neg ? -r : r);
}

inline int8_t wino_enc_mod_fast_even(
    uint u_hi, uint u_lo, bool is_neg,
    uint m, uint recip, uint r48, uint r32, uint r16, uint half_ceil)
{
    ushort2 hi16 = as_type<ushort2>(u_hi);
    ushort2 lo16 = as_type<ushort2>(u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    uint e = wino_reduce_u32(sum, m, recip);
    if (is_neg && e != 0u) e = m - e;
    return (e >= half_ceil) ? (int8_t)((int32_t)e - (int32_t)m) : (int8_t)e;
}

inline int8_t wino_enc_mod256_general(WinoEncElem el) {
    if ((el.flags & (WINO_ENC_FLAG_ZERO | WINO_ENC_FLAG_BIG_SHIFT)) != 0u) return 0;
    uint lshift = el.flags >> 3;
    uint e = (el.u_lo << lshift) & 255u;
    if ((el.flags & WINO_ENC_FLAG_SIGN) != 0u && e != 0u) e = 256u - e;
    return (e >= 128u) ? (int8_t)((int32_t)e - 256) : (int8_t)e;
}

inline uint wino_enc_mod_general_u32(
    WinoEncElem el, uint m, uint recip, uint r48, uint r32, uint r16)
{
    if ((el.flags & WINO_ENC_FLAG_ZERO) != 0u) return 0u;
    ushort2 hi16 = as_type<ushort2>(el.u_hi);
    ushort2 lo16 = as_type<ushort2>(el.u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    uint e = wino_reduce_u32(sum, m, recip);
    if ((el.flags & WINO_ENC_FLAG_BIG_SHIFT) != 0u) {
        uint p2 = wino_pow2_mod_u32(el.total_shift, m, recip);
        e = wino_reduce_u32(e * p2, m, recip);
    } else {
        uint lshift = el.flags >> 3;
        if (lshift != 0u) e = wino_reduce_u32(e << lshift, m, recip);
    }
    if ((el.flags & WINO_ENC_FLAG_SIGN) != 0u && e != 0u) e = m - e;
    return e;
}

inline int8_t wino_enc_mod_general(
    WinoEncElem el, uint m, uint recip, uint r48, uint r32, uint r16, uint half_ceil)
{
    if (m == 256u) return wino_enc_mod256_general(el);
    uint e = wino_enc_mod_general_u32(el, m, recip, r48, r32, r16);
    return (e >= half_ceil) ? (int8_t)((int32_t)e - (int32_t)m) : (int8_t)e;
}

/* Compile-time standard Real Ozaki-II moduli (exact match to ozaki_encode.metal s=14/16) */
constant constexpr int kWinoRealMi16[16] = {
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191
};
constant constexpr int kWinoRealHc16[16] = {
    128, 128, 127, 126, 124, 120, 117, 115, 114, 112, 109, 106, 100, 99, 97, 96
};
constant constexpr float kWinoRealInv16[16] = {
    0x1p-8f, 0x1.010102p-8f, 0x1.03091cp-8f, 0x1.05198p-8f,
    0x1.0953f4p-8f, 0x1.12358ep-8f, 0x1.194538p-8f, 0x1.1e2ef4p-8f,
    0x1.20b47p-8f, 0x1.25e228p-8f, 0x1.2e025cp-8f, 0x1.3698ep-8f,
    0x1.49539ep-8f, 0x1.4cab88p-8f, 0x1.539094p-8f, 0x1.571ed4p-8f
};
constant constexpr uint kWinoRealR16_16[16] = {
    0u, 1u, 9u, 25u, 81u, 50u, 63u, 42u, 160u, 197u, 2u, 126u, 65u, 132u, 109u, 23u
};
constant constexpr uint kWinoRealR32_16[16] = {
    0u, 1u, 81u, 123u, 139u, 110u, 8u, 161u, 176u, 7u, 4u, 51u, 46u, 88u, 108u, 147u
};
constant constexpr uint kWinoRealR48_16[16] = {
    0u, 1u, 223u, 63u, 144u, 3u, 38u, 121u, 12u, 41u, 8u, 96u, 5u, 190u, 192u, 134u
};

inline char4 wino_enc_quad4_mod256(thread const uint *ul, uint sm4) {
    return char4(
        wino_enc_mod256_fast(ul[0], (sm4 & 1u) != 0u),
        wino_enc_mod256_fast(ul[1], (sm4 & 2u) != 0u),
        wino_enc_mod256_fast(ul[2], (sm4 & 4u) != 0u),
        wino_enc_mod256_fast(ul[3], (sm4 & 8u) != 0u));
}

inline char4 wino_enc_quad4_fast_odd(
    thread const uint *uh, thread const uint *ul, uint sm4,
    int m_i, float inv_m, uint r48, uint r32, uint r16, int hc)
{
    return char4(
        wino_enc_mod_fast_odd(uh[0], ul[0], (sm4 & 1u) != 0u, m_i, inv_m, r48, r32, r16, hc),
        wino_enc_mod_fast_odd(uh[1], ul[1], (sm4 & 2u) != 0u, m_i, inv_m, r48, r32, r16, hc),
        wino_enc_mod_fast_odd(uh[2], ul[2], (sm4 & 4u) != 0u, m_i, inv_m, r48, r32, r16, hc),
        wino_enc_mod_fast_odd(uh[3], ul[3], (sm4 & 8u) != 0u, m_i, inv_m, r48, r32, r16, hc));
}

inline char4 wino_enc_quad4_fast(
    thread const uint *uh, thread const uint *ul, uint sm4,
    uint m_val, int m_i, float inv_m, int hc,
    uint recip, uint r48, uint r32, uint r16, uint half_ceil)
{
    if (m_val == 256u) {
        return wino_enc_quad4_mod256(ul, sm4);
    }
    if ((m_val & 1u) != 0u) {
        return wino_enc_quad4_fast_odd(uh, ul, sm4, m_i, inv_m, r48, r32, r16, hc);
    }
    return char4(
        wino_enc_mod_fast_even(uh[0], ul[0], (sm4 & 1u) != 0u, m_val, recip, r48, r32, r16, half_ceil),
        wino_enc_mod_fast_even(uh[1], ul[1], (sm4 & 2u) != 0u, m_val, recip, r48, r32, r16, half_ceil),
        wino_enc_mod_fast_even(uh[2], ul[2], (sm4 & 4u) != 0u, m_val, recip, r48, r32, r16, half_ceil),
        wino_enc_mod_fast_even(uh[3], ul[3], (sm4 & 8u) != 0u, m_val, recip, r48, r32, r16, half_ceil));
}

/* Zero-stack scalar slow-path quadrant helpers (never allocate WinoEncElem arrays!) */
inline char4 wino_enc_row4_slow_real(
    device const uint2 *A_u2, size_t row_off, int row, int col0, int rows, int cols, int mu,
    uint m_val, uint recip, uint r48, uint r32, uint r16, uint hc)
{
    int8_t v0 = (row < rows && col0 + 0 < cols) ? wino_enc_mod_general(wino_prep_u2(A_u2[row_off + (size_t)(col0 + 0)], mu), m_val, recip, r48, r32, r16, hc) : 0;
    int8_t v1 = (row < rows && col0 + 1 < cols) ? wino_enc_mod_general(wino_prep_u2(A_u2[row_off + (size_t)(col0 + 1)], mu), m_val, recip, r48, r32, r16, hc) : 0;
    int8_t v2 = (row < rows && col0 + 2 < cols) ? wino_enc_mod_general(wino_prep_u2(A_u2[row_off + (size_t)(col0 + 2)], mu), m_val, recip, r48, r32, r16, hc) : 0;
    int8_t v3 = (row < rows && col0 + 3 < cols) ? wino_enc_mod_general(wino_prep_u2(A_u2[row_off + (size_t)(col0 + 3)], mu), m_val, recip, r48, r32, r16, hc) : 0;
    return char4(v0, v1, v2, v3);
}

inline char4 wino_enc_col4_slow_real(
    device const uint2 *B_u2, size_t e_str, int n_idx, int k0, int rows, int cols, int sh,
    uint m_val, uint recip, uint r48, uint r32, uint r16, uint hc)
{
    int8_t v0 = (n_idx < rows && k0 + 0 < cols) ? wino_enc_mod_general(wino_prep_u2(B_u2[(size_t)(k0 + 0) * e_str + (size_t)n_idx], sh), m_val, recip, r48, r32, r16, hc) : 0;
    int8_t v1 = (n_idx < rows && k0 + 1 < cols) ? wino_enc_mod_general(wino_prep_u2(B_u2[(size_t)(k0 + 1) * e_str + (size_t)n_idx], sh), m_val, recip, r48, r32, r16, hc) : 0;
    int8_t v2 = (n_idx < rows && k0 + 2 < cols) ? wino_enc_mod_general(wino_prep_u2(B_u2[(size_t)(k0 + 2) * e_str + (size_t)n_idx], sh), m_val, recip, r48, r32, r16, hc) : 0;
    int8_t v3 = (n_idx < rows && k0 + 3 < cols) ? wino_enc_mod_general(wino_prep_u2(B_u2[(size_t)(k0 + 3) * e_str + (size_t)n_idx], sh), m_val, recip, r48, r32, r16, hc) : 0;
    return char4(v0, v1, v2, v3);
}

inline void wino_emit_a7_c4(
    char4 a11, char4 a12, char4 a21, char4 a22,
    uint m_val, device char4 *A7_out4, size_t z7, size_t dp, size_t elem)
{
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));
    const char4 s1 = wino_center_reduce_k2_s4(short4(a21) + short4(a22), mv, h, m_val);
    const char4 s2 = wino_center_reduce_k2_s4(short4(s1)  - short4(a11), mv, h, m_val);
    const char4 s3 = wino_center_reduce_k2_s4(short4(a11) - short4(a21), mv, h, m_val);
    const char4 s4 = wino_center_reduce_k2_s4(short4(a12) - short4(s2),  mv, h, m_val);
    A7_out4[(z7 + 0u) * dp + elem] = a11;
    A7_out4[(z7 + 1u) * dp + elem] = a12;
    A7_out4[(z7 + 2u) * dp + elem] = s4;
    A7_out4[(z7 + 3u) * dp + elem] = a22;
    A7_out4[(z7 + 4u) * dp + elem] = s1;
    A7_out4[(z7 + 5u) * dp + elem] = s2;
    A7_out4[(z7 + 6u) * dp + elem] = s3;
}

inline void wino_emit_b7_c4(
    char4 b11, char4 b12, char4 b21, char4 b22,
    uint m_val, device char4 *B7_out4, size_t z7, size_t dp, size_t elem)
{
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));
    const char4 t1 = wino_center_reduce_k2_s4(short4(b12) - short4(b11), mv, h, m_val);
    const char4 t2 = wino_center_reduce_k2_s4(short4(b22) - short4(t1),  mv, h, m_val);
    const char4 t3 = wino_center_reduce_k2_s4(short4(b22) - short4(b12), mv, h, m_val);
    const char4 t4 = wino_center_reduce_k2_s4(short4(t2)  - short4(b21), mv, h, m_val);
    B7_out4[(z7 + 0u) * dp + elem] = b11;
    B7_out4[(z7 + 1u) * dp + elem] = b21;
    B7_out4[(z7 + 2u) * dp + elem] = b22;
    B7_out4[(z7 + 3u) * dp + elem] = t4;
    B7_out4[(z7 + 4u) * dp + elem] = t1;
    B7_out4[(z7 + 5u) * dp + elem] = t2;
    B7_out4[(z7 + 6u) * dp + elem] = t3;
}

/* Fused Real FP64 A -> Winograd A7[num_slices * 7, m2, k2] (TG = (32, 4, 1), 128B writes, 0 stack!) */
kernel void wino_fused_encode_a7_real(
    device const uint2 *A_u2 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device char4 *A7_out4 [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_wino_fused_enc_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int k2_4 = p.half_cols >> 2;
    const int kk4  = (int)gid.x;
    const int rr   = (int)gid.y;
    if (kk4 >= k2_4 || rr >= p.half_rows) return;

    const int r0 = rr;
    const int r1 = p.half_rows + rr;
    const int c0 = kk4 << 2;
    const int c1 = p.half_cols + c0;
    const int mu0 = (r0 < p.rows) ? mu_A[r0] : 0;
    const int mu1 = (r1 < p.rows) ? mu_A[r1] : 0;
    const size_t ro0 = (size_t)r0 * (size_t)p.vec_stride;
    const size_t ro1 = (size_t)r1 * (size_t)p.vec_stride;

    uint uh[16], ul[16];
    uint sign_mask = 0u;
    uint any_shift = 0u;
    uint all_zero  = WINO_ENC_FLAG_ZERO;

    const bool fast_vec = ((p.vec_stride & 1u) == 0u && r1 < p.rows && c1 + 3 < p.cols);
    if (fast_vec) {
        device const uint4 *A_u4 = reinterpret_cast<device const uint4 *>(A_u2);
        const size_t ro0_4 = ro0 >> 1;
        const size_t ro1_4 = ro1 >> 1;
        const size_t c0_4  = (size_t)(c0 >> 1);
        const size_t c1_4  = (size_t)(c1 >> 1);
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const uint4 w11 = A_u4[ro0_4 + c0_4 + (size_t)pair];
            const uint4 w12 = A_u4[ro0_4 + c1_4 + (size_t)pair];
            const uint4 w21 = A_u4[ro1_4 + c0_4 + (size_t)pair];
            const uint4 w22 = A_u4[ro1_4 + c1_4 + (size_t)pair];
            const int l0 = pair * 2;
            const int l1 = l0 + 1;

            const WinoEncElem e11a = wino_prep_u2(w11.xy, mu0), e11b = wino_prep_u2(w11.zw, mu0);
            const WinoEncElem e12a = wino_prep_u2(w12.xy, mu0), e12b = wino_prep_u2(w12.zw, mu0);
            const WinoEncElem e21a = wino_prep_u2(w21.xy, mu1), e21b = wino_prep_u2(w21.zw, mu1);
            const WinoEncElem e22a = wino_prep_u2(w22.xy, mu1), e22b = wino_prep_u2(w22.zw, mu1);

            uh[0  + l0] = e11a.u_hi; ul[0  + l0] = e11a.u_lo; uh[0  + l1] = e11b.u_hi; ul[0  + l1] = e11b.u_lo;
            uh[4  + l0] = e12a.u_hi; ul[4  + l0] = e12a.u_lo; uh[4  + l1] = e12b.u_hi; ul[4  + l1] = e12b.u_lo;
            uh[8  + l0] = e21a.u_hi; ul[8  + l0] = e21a.u_lo; uh[8  + l1] = e21b.u_hi; ul[8  + l1] = e21b.u_lo;
            uh[12 + l0] = e22a.u_hi; ul[12 + l0] = e22a.u_lo; uh[12 + l1] = e22b.u_hi; ul[12 + l1] = e22b.u_lo;

            sign_mask |= ((e11a.flags & WINO_ENC_FLAG_SIGN) << (0  + l0)) | ((e11b.flags & WINO_ENC_FLAG_SIGN) << (0  + l1));
            sign_mask |= ((e12a.flags & WINO_ENC_FLAG_SIGN) << (4  + l0)) | ((e12b.flags & WINO_ENC_FLAG_SIGN) << (4  + l1));
            sign_mask |= ((e21a.flags & WINO_ENC_FLAG_SIGN) << (8  + l0)) | ((e21b.flags & WINO_ENC_FLAG_SIGN) << (8  + l1));
            sign_mask |= ((e22a.flags & WINO_ENC_FLAG_SIGN) << (12 + l0)) | ((e22b.flags & WINO_ENC_FLAG_SIGN) << (12 + l1));

            any_shift |= (e11a.flags | e11b.flags | e12a.flags | e12b.flags |
                          e21a.flags | e21b.flags | e22a.flags | e22b.flags);
            all_zero  &= (e11a.flags & e11b.flags & e12a.flags & e12b.flags &
                          e21a.flags & e21b.flags & e22a.flags & e22b.flags);
        }
    } else {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 v11 = (r0 < p.rows && c0 + l < p.cols) ? A_u2[ro0 + (size_t)(c0 + l)] : uint2(0u);
            const uint2 v12 = (r0 < p.rows && c1 + l < p.cols) ? A_u2[ro0 + (size_t)(c1 + l)] : uint2(0u);
            const uint2 v21 = (r1 < p.rows && c0 + l < p.cols) ? A_u2[ro1 + (size_t)(c0 + l)] : uint2(0u);
            const uint2 v22 = (r1 < p.rows && c1 + l < p.cols) ? A_u2[ro1 + (size_t)(c1 + l)] : uint2(0u);

            const WinoEncElem e11 = wino_prep_u2(v11, mu0);
            const WinoEncElem e12 = wino_prep_u2(v12, mu0);
            const WinoEncElem e21 = wino_prep_u2(v21, mu1);
            const WinoEncElem e22 = wino_prep_u2(v22, mu1);

            uh[0  + l] = e11.u_hi; ul[0  + l] = e11.u_lo;
            uh[4  + l] = e12.u_hi; ul[4  + l] = e12.u_lo;
            uh[8  + l] = e21.u_hi; ul[8  + l] = e21.u_lo;
            uh[12 + l] = e22.u_hi; ul[12 + l] = e22.u_lo;

            sign_mask |= ((e11.flags & WINO_ENC_FLAG_SIGN) << (0  + l));
            sign_mask |= ((e12.flags & WINO_ENC_FLAG_SIGN) << (4  + l));
            sign_mask |= ((e21.flags & WINO_ENC_FLAG_SIGN) << (8  + l));
            sign_mask |= ((e22.flags & WINO_ENC_FLAG_SIGN) << (12 + l));

            any_shift |= (e11.flags | e12.flags | e21.flags | e22.flags);
            all_zero  &= (e11.flags & e12.flags & e21.flags & e22.flags);
        }
    }

    const size_t dp   = (size_t)p.dst_plane_stride_vec;
    const size_t elem = (size_t)rr * (size_t)k2_4 + (size_t)kk4;

    if ((all_zero & WINO_ENC_FLAG_ZERO) != 0u) {
        const size_t total_p = (size_t)p.num_slices * 7u;
        for (size_t pl = 0u; pl < total_p; ++pl) {
            A7_out4[pl * dp + elem] = char4(0);
        }
        return;
    }

    if ((any_shift & ~(WINO_ENC_FLAG_SIGN | WINO_ENC_FLAG_ZERO)) == 0u) {
        if (p.std_mod_tag != 0u) {
            int z = 0;
            if (p.slice_begin == 0 && p.num_slices > 0) {
                const char4 a11 = wino_enc_quad4_mod256(ul + 0,  (sign_mask >> 0)  & 15u);
                const char4 a12 = wino_enc_quad4_mod256(ul + 4,  (sign_mask >> 4)  & 15u);
                const char4 a21 = wino_enc_quad4_mod256(ul + 8,  (sign_mask >> 8)  & 15u);
                const char4 a22 = wino_enc_quad4_mod256(ul + 12, (sign_mask >> 12) & 15u);
                wino_emit_a7_c4(a11, a12, a21, a22, 256u, A7_out4, 0u, dp, elem);
                z = 1;
            }
            for (; z < p.num_slices; ++z) {
                const int t = p.slice_begin + z;
                const int m_i = kWinoRealMi16[t];
                const int hc  = kWinoRealHc16[t];
                const float inv_m = kWinoRealInv16[t];
                const uint r48 = kWinoRealR48_16[t];
                const uint r32 = kWinoRealR32_16[t];
                const uint r16 = kWinoRealR16_16[t];
                const char4 a11 = wino_enc_quad4_fast_odd(uh + 0,  ul + 0,  (sign_mask >> 0)  & 15u, m_i, inv_m, r48, r32, r16, hc);
                const char4 a12 = wino_enc_quad4_fast_odd(uh + 4,  ul + 4,  (sign_mask >> 4)  & 15u, m_i, inv_m, r48, r32, r16, hc);
                const char4 a21 = wino_enc_quad4_fast_odd(uh + 8,  ul + 8,  (sign_mask >> 8)  & 15u, m_i, inv_m, r48, r32, r16, hc);
                const char4 a22 = wino_enc_quad4_fast_odd(uh + 12, ul + 12, (sign_mask >> 12) & 15u, m_i, inv_m, r48, r32, r16, hc);
                wino_emit_a7_c4(a11, a12, a21, a22, (uint)m_i, A7_out4, (size_t)z * 7u, dp, elem);
            }
            return;
        }
        for (int z = 0; z < p.num_slices; ++z) {
            const uint m_val = moduli_u32[p.slice_begin + z];
            const int m_i = (int)m_val;
            const int hc  = (int)((m_val + 1u) >> 1u);
            const float inv_m = wino_enc_finv.value[m_val];
            const uint recip = wino_mod_reciprocal.value[m_val];
            const uint r48 = wino_enc_r48.value[m_val];
            const uint r32 = wino_enc_r32.value[m_val];
            const uint r16 = wino_enc_r16.value[m_val];
            const uint half_ceil = (m_val + 1u) >> 1u;

            const char4 a11 = wino_enc_quad4_fast(uh + 0,  ul + 0,  (sign_mask >> 0)  & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            const char4 a12 = wino_enc_quad4_fast(uh + 4,  ul + 4,  (sign_mask >> 4)  & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            const char4 a21 = wino_enc_quad4_fast(uh + 8,  ul + 8,  (sign_mask >> 8)  & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            const char4 a22 = wino_enc_quad4_fast(uh + 12, ul + 12, (sign_mask >> 12) & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            wino_emit_a7_c4(a11, a12, a21, a22, m_val, A7_out4, (size_t)z * 7u, dp, elem);
        }
        return;
    }

    /* Zero-array scalar slow path for total_shift >= 12 / big_shift */
    for (int z = 0; z < p.num_slices; ++z) {
        const uint m_val = moduli_u32[p.slice_begin + z];
        const uint recip = wino_mod_reciprocal.value[m_val];
        const uint r48 = wino_enc_r48.value[m_val];
        const uint r32 = wino_enc_r32.value[m_val];
        const uint r16 = wino_enc_r16.value[m_val];
        const uint hc  = (m_val + 1u) >> 1u;
        const char4 a11 = wino_enc_row4_slow_real(A_u2, ro0, r0, c0, p.rows, p.cols, mu0, m_val, recip, r48, r32, r16, hc);
        const char4 a12 = wino_enc_row4_slow_real(A_u2, ro0, r0, c1, p.rows, p.cols, mu0, m_val, recip, r48, r32, r16, hc);
        const char4 a21 = wino_enc_row4_slow_real(A_u2, ro1, r1, c0, p.rows, p.cols, mu1, m_val, recip, r48, r32, r16, hc);
        const char4 a22 = wino_enc_row4_slow_real(A_u2, ro1, r1, c1, p.rows, p.cols, mu1, m_val, recip, r48, r32, r16, hc);
        wino_emit_a7_c4(a11, a12, a21, a22, m_val, A7_out4, (size_t)z * 7u, dp, elem);
    }
}

/* Fused Real FP64 B (RowMajor K x N) -> Transposed Winograd B7[num_slices * 7, n2, k2]
 * Dispatched with TG = (32, 16, 1) covering 128 K cols (32 x char4 = 128B full-line writes!)
 * x 16 N rows (16 x uint2 = 128B full-line reads!).
 * Reuses a single XOR-swizzled 16 KB tile[4][16][32] across B11, B12, B21, B22 (0 bank conflicts!). */
kernel void wino_fused_encode_b7_real(
    device const uint2 *B_u2 [[buffer(0)]],
    device const int32_t *nu_B [[buffer(1)]],
    device char4 *B7_out4 [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_wino_fused_enc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    threadgroup int sh_tg[2][16];

    if (tid.y == 0u && tid.x < 16u) {
        const int n0 = (int)(tgid.y * 16u + tid.x);
        const int n1 = p.half_rows + n0;
        sh_tg[0][tid.x] = (n0 < p.rows) ? nu_B[n0] : 0;
        sh_tg[1][tid.x] = (n1 < p.rows) ? nu_B[n1] : 0;
    }

    uint uh[16], ul[16];
    uint sign_mask = 0u;
    uint any_shift = 0u;
    uint all_zero  = WINO_ENC_FLAG_ZERO;

    const size_t e_str = (size_t)p.elem_stride;
    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const uint sw_col = tid.x ^ tid.y;

    /* q=0: B11 (n0, k0), q=1: B12 (n1, k0), q=2: B21 (n0, k1), q=3: B22 (n1, k1) */
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int n_off = ((q & 1) != 0) ? p.half_rows : 0;
        const int k_off = ((q & 2) != 0) ? p.half_cols : 0;
        const int load_n = n_off + (int)(tgid.y * 16u + v_load);
        const bool n_ok = (load_n < p.rows);
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint lk = step * 32u + k_sub;
            const int load_k = k_off + (int)(tgid.x * 128u + lk);
            const uint k4 = lk >> 2;
            tile[lk & 3u][v_load][k4 ^ v_load] = (n_ok && load_k < p.cols)
                ? B_u2[(size_t)load_k * e_str + (size_t)load_n] : uint2(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sh = sh_tg[q & 1][tid.y];
        const int base_idx = q * 4;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const WinoEncElem el = wino_prep_u2(tile[l][tid.y][sw_col], sh);
            uh[base_idx + l] = el.u_hi;
            ul[base_idx + l] = el.u_lo;
            sign_mask |= ((el.flags & WINO_ENC_FLAG_SIGN) << (base_idx + l));
            any_shift |= el.flags;
            all_zero  &= el.flags;
        }
        if (q < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int k2_4 = p.half_cols >> 2;
    const int kk4  = (int)(tgid.x * 32u + tid.x);
    const int jj   = (int)(tgid.y * 16u + tid.y);
    if (kk4 >= k2_4 || jj >= p.half_rows) return;

    const size_t dp   = (size_t)p.dst_plane_stride_vec;
    const size_t elem = (size_t)jj * (size_t)k2_4 + (size_t)kk4;

    if ((all_zero & WINO_ENC_FLAG_ZERO) != 0u) {
        const size_t total_p = (size_t)p.num_slices * 7u;
        for (size_t pl = 0u; pl < total_p; ++pl) {
            B7_out4[pl * dp + elem] = char4(0);
        }
        return;
    }

    if ((any_shift & ~(WINO_ENC_FLAG_SIGN | WINO_ENC_FLAG_ZERO)) == 0u) {
        if (p.std_mod_tag != 0u) {
            int z = 0;
            if (p.slice_begin == 0 && p.num_slices > 0) {
                const char4 b11 = wino_enc_quad4_mod256(ul + 0,  (sign_mask >> 0)  & 15u);
                const char4 b12 = wino_enc_quad4_mod256(ul + 4,  (sign_mask >> 4)  & 15u);
                const char4 b21 = wino_enc_quad4_mod256(ul + 8,  (sign_mask >> 8)  & 15u);
                const char4 b22 = wino_enc_quad4_mod256(ul + 12, (sign_mask >> 12) & 15u);
                wino_emit_b7_c4(b11, b12, b21, b22, 256u, B7_out4, 0u, dp, elem);
                z = 1;
            }
            for (; z < p.num_slices; ++z) {
                const int t = p.slice_begin + z;
                const int m_i = kWinoRealMi16[t];
                const int hc  = kWinoRealHc16[t];
                const float inv_m = kWinoRealInv16[t];
                const uint r48 = kWinoRealR48_16[t];
                const uint r32 = kWinoRealR32_16[t];
                const uint r16 = kWinoRealR16_16[t];
                const char4 b11 = wino_enc_quad4_fast_odd(uh + 0,  ul + 0,  (sign_mask >> 0)  & 15u, m_i, inv_m, r48, r32, r16, hc);
                const char4 b12 = wino_enc_quad4_fast_odd(uh + 4,  ul + 4,  (sign_mask >> 4)  & 15u, m_i, inv_m, r48, r32, r16, hc);
                const char4 b21 = wino_enc_quad4_fast_odd(uh + 8,  ul + 8,  (sign_mask >> 8)  & 15u, m_i, inv_m, r48, r32, r16, hc);
                const char4 b22 = wino_enc_quad4_fast_odd(uh + 12, ul + 12, (sign_mask >> 12) & 15u, m_i, inv_m, r48, r32, r16, hc);
                wino_emit_b7_c4(b11, b12, b21, b22, (uint)m_i, B7_out4, (size_t)z * 7u, dp, elem);
            }
            return;
        }
        for (int z = 0; z < p.num_slices; ++z) {
            const uint m_val = moduli_u32[p.slice_begin + z];
            const int m_i = (int)m_val;
            const int hc  = (int)((m_val + 1u) >> 1u);
            const float inv_m = wino_enc_finv.value[m_val];
            const uint recip = wino_mod_reciprocal.value[m_val];
            const uint r48 = wino_enc_r48.value[m_val];
            const uint r32 = wino_enc_r32.value[m_val];
            const uint r16 = wino_enc_r16.value[m_val];
            const uint half_ceil = (m_val + 1u) >> 1u;

            const char4 b11 = wino_enc_quad4_fast(uh + 0,  ul + 0,  (sign_mask >> 0)  & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            const char4 b12 = wino_enc_quad4_fast(uh + 4,  ul + 4,  (sign_mask >> 4)  & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            const char4 b21 = wino_enc_quad4_fast(uh + 8,  ul + 8,  (sign_mask >> 8)  & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            const char4 b22 = wino_enc_quad4_fast(uh + 12, ul + 12, (sign_mask >> 12) & 15u, m_val, m_i, inv_m, hc, recip, r48, r32, r16, half_ceil);
            wino_emit_b7_c4(b11, b12, b21, b22, m_val, B7_out4, (size_t)z * 7u, dp, elem);
        }
        return;
    }

    /* Zero-array scalar slow path for total_shift >= 12 / big_shift */
    const int n0 = jj;
    const int n1 = p.half_rows + jj;
    const int k0 = kk4 << 2;
    const int k1 = p.half_cols + k0;
    const int sh0 = sh_tg[0][tid.y];
    const int sh1 = sh_tg[1][tid.y];
    for (int z = 0; z < p.num_slices; ++z) {
        const uint m_val = moduli_u32[p.slice_begin + z];
        const uint recip = wino_mod_reciprocal.value[m_val];
        const uint r48 = wino_enc_r48.value[m_val];
        const uint r32 = wino_enc_r32.value[m_val];
        const uint r16 = wino_enc_r16.value[m_val];
        const uint hc  = (m_val + 1u) >> 1u;
        const char4 b11 = wino_enc_col4_slow_real(B_u2, e_str, n0, k0, p.rows, p.cols, sh0, m_val, recip, r48, r32, r16, hc);
        const char4 b12 = wino_enc_col4_slow_real(B_u2, e_str, n1, k0, p.rows, p.cols, sh1, m_val, recip, r48, r32, r16, hc);
        const char4 b21 = wino_enc_col4_slow_real(B_u2, e_str, n0, k1, p.rows, p.cols, sh0, m_val, recip, r48, r32, r16, hc);
        const char4 b22 = wino_enc_col4_slow_real(B_u2, e_str, n1, k1, p.rows, p.cols, sh1, m_val, recip, r48, r32, r16, hc);
        wino_emit_b7_c4(b11, b12, b21, b22, m_val, B7_out4, (size_t)z * 7u, dp, elem);
    }
}

/* Compile-time 2-rint 2M Gaussian-CRT encode constants (exact match to ozaki_zgemm.metal) */
constant constexpr int kWinoZ2mMi18[18] = {
    241, 233, 229, 221, 205, 197, 193, 181, 173, 157, 149, 137, 113, 109, 101, 97, 89, 73
};
constant constexpr int kWinoZ2mHc18[18] = {
    121, 117, 115, 111, 103, 99, 97, 91, 87, 79, 75, 69, 57, 55, 51, 49, 45, 37
};
constant constexpr float kWinoZ2mInv18[18] = {
    0x1.0fef02p-8f, 0x1.194538p-8f, 0x1.1e2ef4p-8f, 0x1.288b02p-8f, 0x1.3fb014p-8f, 0x1.4cab88p-8f,
    0x1.539094p-8f, 0x1.6a13cep-8f, 0x1.7ad220p-8f, 0x1.a16d40p-8f, 0x1.b7d6c4p-8f, 0x1.de5d6ep-8f,
    0x1.21fb78p-7f, 0x1.2c9fb4p-7f, 0x1.446f86p-7f, 0x1.51d07ep-7f, 0x1.702e06p-7f, 0x1.c0e070p-7f
};
constant constexpr uint kWinoZ2mRt18[18] = {
    64u, 89u, 107u, 21u, 32u, 14u, 81u, 19u, 80u, 28u, 44u, 37u, 15u, 33u, 10u, 22u, 34u, 27u
};
constant constexpr uint kWinoZ2mR16_18[18] = {
    225u, 63u, 42u, 120u, 141u, 132u, 109u, 14u, 142u, 67u, 125u, 50u, 109u, 27u, 88u, 61u, 32u, 55u
};
constant constexpr uint kWinoZ2mR32_18[18] = {
    15u, 8u, 161u, 35u, 201u, 88u, 108u, 15u, 96u, 93u, 129u, 34u, 16u, 75u, 68u, 35u, 45u, 32u
};
constant constexpr uint kWinoZ2mR48_18[18] = {
    1u, 38u, 121u, 1u, 51u, 190u, 192u, 29u, 138u, 108u, 33u, 56u, 49u, 63u, 25u, 1u, 16u, 8u
};
constant constexpr uint kWinoZ2mR16r_18[18] = {
    181u, 15u, 143u, 89u, 2u, 75u, 144u, 85u, 115u, 149u, 136u, 69u, 53u, 19u, 72u, 81u, 20u, 25u
};
constant constexpr uint kWinoZ2mR32r_18[18] = {
    237u, 13u, 52u, 72u, 77u, 50u, 63u, 104u, 68u, 92u, 14u, 25u, 14u, 77u, 74u, 91u, 17u, 61u
};
constant constexpr uint kWinoZ2mR48r_18[18] = {
    64u, 120u, 123u, 21u, 197u, 99u, 112u, 8u, 141u, 41u, 111u, 17u, 57u, 8u, 48u, 22u, 10u, 70u
};

inline int8_t wino_z2m_center_i32_odd_fast(int p, int m_i, float inv_m, int hc) {
    int q = (int)rint(float(p) * inv_m);
    int r = p - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)r;
}

inline void wino_z2m_enc_pair_fast(
    uint r_hi, uint r_lo, bool sr, uint i_hi, uint i_lo, bool si,
    int t, thread int8_t &out_p, thread int8_t &out_m)
{
    ushort2 rh = as_type<ushort2>(r_hi);
    ushort2 rl = as_type<ushort2>(r_lo);
    ushort2 ih = as_type<ushort2>(i_hi);
    ushort2 il = as_type<ushort2>(i_lo);
    uint sum_re = (uint)rh.y * kWinoZ2mR48_18[t]  + (uint)rh.x * kWinoZ2mR32_18[t]  + (uint)rl.y * kWinoZ2mR16_18[t]  + (uint)rl.x;
    uint sum_im = (uint)ih.y * kWinoZ2mR48r_18[t] + (uint)ih.x * kWinoZ2mR32r_18[t] + (uint)il.y * kWinoZ2mR16r_18[t] + (uint)il.x * kWinoZ2mRt18[t];
    int sre = sr ? -(int)sum_re : (int)sum_re;
    int sim = si ? -(int)sum_im : (int)sum_im;
    int m_i = kWinoZ2mMi18[t];
    float inv_m = kWinoZ2mInv18[t];
    int hc = kWinoZ2mHc18[t];
    out_p = wino_z2m_center_i32_odd_fast(sre + sim, m_i, inv_m, hc);
    out_m = wino_z2m_center_i32_odd_fast(sre - sim, m_i, inv_m, hc);
}

inline void wino_z2m_enc_pair_general(
    WinoEncElem er, WinoEncElem ei,
    uint m, uint rt, uint recip, uint r48, uint r32, uint r16, uint hc,
    thread int8_t &out_p, thread int8_t &out_m)
{
    uint ar  = wino_enc_mod_general_u32(er, m, recip, r48, r32, r16);
    uint rai = wino_reduce_u32(rt * wino_enc_mod_general_u32(ei, m, recip, r48, r32, r16), m, recip);
    uint up  = ar + rai; if (up >= m) up -= m;
    uint um  = (ar >= rai) ? (ar - rai) : (ar + m - rai);
    out_p = (up >= hc) ? (int8_t)((int32_t)up - (int32_t)m) : (int8_t)up;
    out_m = (um >= hc) ? (int8_t)((int32_t)um - (int32_t)m) : (int8_t)um;
}

inline void wino_z2m_enc_row2_slow(
    device const uint4 *A_u4, size_t row_off, int row, int col0, int rows, int cols, int mu,
    uint m, uint rt, uint recip, uint r48, uint r32, uint r16, uint hc,
    thread char2 &out_p, thread char2 &out_m)
{
    int8_t p0 = 0, m0 = 0, p1 = 0, m1 = 0;
    if (row < rows && col0 < cols) {
        const uint4 z0 = A_u4[row_off + (size_t)col0];
        wino_z2m_enc_pair_general(wino_prep_u2(z0.xy, mu), wino_prep_u2(z0.zw, mu),
                                  m, rt, recip, r48, r32, r16, hc, p0, m0);
    }
    if (row < rows && col0 + 1 < cols) {
        const uint4 z1 = A_u4[row_off + (size_t)(col0 + 1)];
        wino_z2m_enc_pair_general(wino_prep_u2(z1.xy, mu), wino_prep_u2(z1.zw, mu),
                                  m, rt, recip, r48, r32, r16, hc, p1, m1);
    }
    out_p = char2(p0, p1);
    out_m = char2(m0, m1);
}

inline void wino_z2m_enc_col2_slow(
    device const uint4 *B_u4, size_t e_str, int n_idx, int k0, int rows, int cols, int sh,
    uint m, uint rt, uint recip, uint r48, uint r32, uint r16, uint hc,
    thread char2 &out_p, thread char2 &out_m)
{
    int8_t p0 = 0, m0 = 0, p1 = 0, m1 = 0;
    if (n_idx < rows && k0 < cols) {
        const uint4 z0 = B_u4[(size_t)k0 * e_str + (size_t)n_idx];
        wino_z2m_enc_pair_general(wino_prep_u2(z0.xy, sh), wino_prep_u2(z0.zw, sh),
                                  m, rt, recip, r48, r32, r16, hc, p0, m0);
    }
    if (n_idx < rows && k0 + 1 < cols) {
        const uint4 z1 = B_u4[(size_t)(k0 + 1) * e_str + (size_t)n_idx];
        wino_z2m_enc_pair_general(wino_prep_u2(z1.xy, sh), wino_prep_u2(z1.zw, sh),
                                  m, rt, recip, r48, r32, r16, hc, p1, m1);
    }
    out_p = char2(p0, p1);
    out_m = char2(m0, m1);
}

inline char2 wino_center_reduce_k2_s2_odd(short2 s, short2 mv, short2 h) {
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char2(s);
}

inline void wino_stage_a7_c2_odd(
    char2 a11, char2 a12, char2 a21, char2 a22,
    uint m_val, threadgroup char2 *stage, uint row_stride, uint ry, uint kx)
{
    const short2 mv = short2((int16_t)m_val);
    const short2 h  = short2((int16_t)(m_val >> 1));
    const char2 s1 = wino_center_reduce_k2_s2_odd(short2(a21) + short2(a22), mv, h);
    const char2 s2 = wino_center_reduce_k2_s2_odd(short2(s1)  - short2(a11), mv, h);
    const char2 s3 = wino_center_reduce_k2_s2_odd(short2(a11) - short2(a21), mv, h);
    const char2 s4 = wino_center_reduce_k2_s2_odd(short2(a12) - short2(s2),  mv, h);
    const uint base = ry * 64u + kx;
    stage[0u * row_stride + base] = a11;
    stage[1u * row_stride + base] = a12;
    stage[2u * row_stride + base] = s4;
    stage[3u * row_stride + base] = a22;
    stage[4u * row_stride + base] = s1;
    stage[5u * row_stride + base] = s2;
    stage[6u * row_stride + base] = s3;
}

inline void wino_stage_b7_c2_odd(
    char2 b11, char2 b12, char2 b21, char2 b22,
    uint m_val, threadgroup char2 *stage, uint row_stride, uint ry, uint kx)
{
    const short2 mv = short2((int16_t)m_val);
    const short2 h  = short2((int16_t)(m_val >> 1));
    const char2 t1 = wino_center_reduce_k2_s2_odd(short2(b12) - short2(b11), mv, h);
    const char2 t2 = wino_center_reduce_k2_s2_odd(short2(b22) - short2(t1),  mv, h);
    const char2 t3 = wino_center_reduce_k2_s2_odd(short2(b22) - short2(b12), mv, h);
    const char2 t4 = wino_center_reduce_k2_s2_odd(short2(t2)  - short2(b21), mv, h);
    const uint base = ry * 64u + kx;
    stage[0u * row_stride + base] = b11;
    stage[1u * row_stride + base] = b21;
    stage[2u * row_stride + base] = b22;
    stage[3u * row_stride + base] = t4;
    stage[4u * row_stride + base] = t1;
    stage[5u * row_stride + base] = t2;
    stage[6u * row_stride + base] = t3;
}

/* Fused Complex Z2M FP64 A -> Winograd A7[2*num_slices*7, m2, k2]
 * Dispatched with TG = (64, 4, 1) (256 threads, 4 rows x 128 K cols):
 * stages char2 in 3.5 KB threadgroup mem and flushes exact 128B full-line char4 writes!
 * Zero slow-path arrays, 100% uniform barrier execution. */
kernel void wino_fused_encode_a7_z2m(
    device const uint4 *A_u4 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device char4 *A7_out4 [[buffer(2)]],
    constant ozaki_mtl_wino_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_wino_fused_enc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup char2 stage[7u * 4u * 64u];

    const int k2_2 = p.half_cols >> 1;
    const int k2_4 = p.half_cols >> 2;
    const int kk2  = (int)(tgid.x * 64u + tid.x);
    const int rr   = (int)(tgid.y * 4u + tid.y);
    const bool in_bounds = (kk2 < k2_2 && rr < p.half_rows);

    const int r0 = rr;
    const int r1 = p.half_rows + rr;
    const int c0 = kk2 << 1;
    const int c1 = p.half_cols + c0;
    const int mu0 = (in_bounds && r0 < p.rows) ? mu_A[r0] : 0;
    const int mu1 = (in_bounds && r1 < p.rows) ? mu_A[r1] : 0;
    const size_t ro0 = (size_t)r0 * (size_t)p.vec_stride;
    const size_t ro1 = (size_t)r1 * (size_t)p.vec_stride;

    uint uh[16], ul[16];
    uint sign_mask = 0u;
    uint any_shift = 0u;
    uint all_zero  = WINO_ENC_FLAG_ZERO;

    if (in_bounds) {
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint4 z11 = (r0 < p.rows && c0 + l < p.cols) ? A_u4[ro0 + (size_t)(c0 + l)] : uint4(0u);
            const uint4 z12 = (r0 < p.rows && c1 + l < p.cols) ? A_u4[ro0 + (size_t)(c1 + l)] : uint4(0u);
            const uint4 z21 = (r1 < p.rows && c0 + l < p.cols) ? A_u4[ro1 + (size_t)(c0 + l)] : uint4(0u);
            const uint4 z22 = (r1 < p.rows && c1 + l < p.cols) ? A_u4[ro1 + (size_t)(c1 + l)] : uint4(0u);

            const WinoEncElem er11 = wino_prep_u2(z11.xy, mu0), ei11 = wino_prep_u2(z11.zw, mu0);
            const WinoEncElem er12 = wino_prep_u2(z12.xy, mu0), ei12 = wino_prep_u2(z12.zw, mu0);
            const WinoEncElem er21 = wino_prep_u2(z21.xy, mu1), ei21 = wino_prep_u2(z21.zw, mu1);
            const WinoEncElem er22 = wino_prep_u2(z22.xy, mu1), ei22 = wino_prep_u2(z22.zw, mu1);

            const int o = l * 2;
            uh[0  + o] = er11.u_hi; ul[0  + o] = er11.u_lo; uh[1  + o] = ei11.u_hi; ul[1  + o] = ei11.u_lo;
            uh[4  + o] = er12.u_hi; ul[4  + o] = er12.u_lo; uh[5  + o] = ei12.u_hi; ul[5  + o] = ei12.u_lo;
            uh[8  + o] = er21.u_hi; ul[8  + o] = er21.u_lo; uh[9  + o] = ei21.u_hi; ul[9  + o] = ei21.u_lo;
            uh[12 + o] = er22.u_hi; ul[12 + o] = er22.u_lo; uh[13 + o] = ei22.u_hi; ul[13 + o] = ei22.u_lo;

            sign_mask |= ((er11.flags & WINO_ENC_FLAG_SIGN) << (0  + o)) | ((ei11.flags & WINO_ENC_FLAG_SIGN) << (1  + o));
            sign_mask |= ((er12.flags & WINO_ENC_FLAG_SIGN) << (4  + o)) | ((ei12.flags & WINO_ENC_FLAG_SIGN) << (5  + o));
            sign_mask |= ((er21.flags & WINO_ENC_FLAG_SIGN) << (8  + o)) | ((ei21.flags & WINO_ENC_FLAG_SIGN) << (9  + o));
            sign_mask |= ((er22.flags & WINO_ENC_FLAG_SIGN) << (12 + o)) | ((ei22.flags & WINO_ENC_FLAG_SIGN) << (13 + o));

            any_shift |= (er11.flags | ei11.flags | er12.flags | ei12.flags |
                          er21.flags | ei21.flags | er22.flags | ei22.flags);
            all_zero  &= (er11.flags & ei11.flags & er12.flags & ei12.flags &
                          er21.flags & ei21.flags & er22.flags & ei22.flags);
        }
    }

    const bool use_fast = ((any_shift & ~(WINO_ENC_FLAG_SIGN | WINO_ENC_FLAG_ZERO)) == 0u && p.std_mod_tag != 0u);
    const bool is_zero  = (!in_bounds || (all_zero & WINO_ENC_FLAG_ZERO) != 0u);

    const uint flat = tid.y * 64u + tid.x;
    const uint sg   = flat >> 5;
    const uint lane = flat & 31u;
    const size_t dp4 = (size_t)p.dst_plane_stride_vec;
    threadgroup const char4 *stage4 = reinterpret_cast<threadgroup const char4 *>(stage);

    for (int z = 0; z < p.num_slices; ++z) {
        const int t = p.slice_begin + z;
        const uint m_val = use_fast ? (uint)kWinoZ2mMi18[t] : mbuf.m[t];
        char2 a11p = char2(0), a12p = char2(0), a21p = char2(0), a22p = char2(0);
        char2 a11m = char2(0), a12m = char2(0), a21m = char2(0), a22m = char2(0);

        if (!is_zero) {
            if (use_fast) {
                int8_t p0, m0, p1, m1;
                wino_z2m_enc_pair_fast(uh[0],  ul[0],  (sign_mask & (1u<<0))!=0u,  uh[1],  ul[1],  (sign_mask & (1u<<1))!=0u,  t, p0, m0);
                wino_z2m_enc_pair_fast(uh[2],  ul[2],  (sign_mask & (1u<<2))!=0u,  uh[3],  ul[3],  (sign_mask & (1u<<3))!=0u,  t, p1, m1);
                a11p = char2(p0, p1); a11m = char2(m0, m1);
                wino_z2m_enc_pair_fast(uh[4],  ul[4],  (sign_mask & (1u<<4))!=0u,  uh[5],  ul[5],  (sign_mask & (1u<<5))!=0u,  t, p0, m0);
                wino_z2m_enc_pair_fast(uh[6],  ul[6],  (sign_mask & (1u<<6))!=0u,  uh[7],  ul[7],  (sign_mask & (1u<<7))!=0u,  t, p1, m1);
                a12p = char2(p0, p1); a12m = char2(m0, m1);
                wino_z2m_enc_pair_fast(uh[8],  ul[8],  (sign_mask & (1u<<8))!=0u,  uh[9],  ul[9],  (sign_mask & (1u<<9))!=0u,  t, p0, m0);
                wino_z2m_enc_pair_fast(uh[10], ul[10], (sign_mask & (1u<<10))!=0u, uh[11], ul[11], (sign_mask & (1u<<11))!=0u, t, p1, m1);
                a21p = char2(p0, p1); a21m = char2(m0, m1);
                wino_z2m_enc_pair_fast(uh[12], ul[12], (sign_mask & (1u<<12))!=0u, uh[13], ul[13], (sign_mask & (1u<<13))!=0u, t, p0, m0);
                wino_z2m_enc_pair_fast(uh[14], ul[14], (sign_mask & (1u<<14))!=0u, uh[15], ul[15], (sign_mask & (1u<<15))!=0u, t, p1, m1);
                a22p = char2(p0, p1); a22m = char2(m0, m1);
            } else {
                const uint rt = mbuf.r[t];
                const uint recip = wino_mod_reciprocal.value[m_val];
                const uint r48 = wino_enc_r48.value[m_val];
                const uint r32 = wino_enc_r32.value[m_val];
                const uint r16 = wino_enc_r16.value[m_val];
                const uint hc  = (m_val + 1u) >> 1u;
                wino_z2m_enc_row2_slow(A_u4, ro0, r0, c0, p.rows, p.cols, mu0, m_val, rt, recip, r48, r32, r16, hc, a11p, a11m);
                wino_z2m_enc_row2_slow(A_u4, ro0, r0, c1, p.rows, p.cols, mu0, m_val, rt, recip, r48, r32, r16, hc, a12p, a12m);
                wino_z2m_enc_row2_slow(A_u4, ro1, r1, c0, p.rows, p.cols, mu1, m_val, rt, recip, r48, r32, r16, hc, a21p, a21m);
                wino_z2m_enc_row2_slow(A_u4, ro1, r1, c1, p.rows, p.cols, mu1, m_val, rt, recip, r48, r32, r16, hc, a22p, a22m);
            }
        }

        const size_t z14 = (size_t)(2 * z) * 7u;

        wino_stage_a7_c2_odd(a11p, a12p, a21p, a22p, m_val, stage, 4u * 64u, tid.y, tid.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = sg; idx < 28u; idx += 8u) {
            const uint pl = idx >> 2;
            const uint ry = idx & 3u;
            const int out_r  = (int)(tgid.y * 4u + ry);
            const int out_k4 = (int)(tgid.x * 32u + lane);
            if (out_r < p.half_rows && out_k4 < k2_4) {
                A7_out4[(z14 + pl) * dp4 + (size_t)out_r * (size_t)k2_4 + (size_t)out_k4] =
                    stage4[idx * 32u + lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        wino_stage_a7_c2_odd(a11m, a12m, a21m, a22m, m_val, stage, 4u * 64u, tid.y, tid.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = sg; idx < 28u; idx += 8u) {
            const uint pl = idx >> 2;
            const uint ry = idx & 3u;
            const int out_r  = (int)(tgid.y * 4u + ry);
            const int out_k4 = (int)(tgid.x * 32u + lane);
            if (out_r < p.half_rows && out_k4 < k2_4) {
                A7_out4[(z14 + 7u + pl) * dp4 + (size_t)out_r * (size_t)k2_4 + (size_t)out_k4] =
                    stage4[idx * 32u + lane];
            }
        }
        if (z + 1 < p.num_slices) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* Fused Complex Z2M FP64 B (RowMajor K x N) -> Transposed Winograd B7[2*num_slices*7, n2, k2]
 * Dispatched with TG = (64, 8, 1) (512 threads, 8 N rows x 128 K cols):
 * 128B full-line reads along N (8 x uint4) via tile[2][8][65] (16.25 KB), then reuses
 * tile as 7 KB char2 stage buffer to flush exact 128B full-line char4 writes along K! */
kernel void wino_fused_encode_b7_z2m(
    device const uint4 *B_u4 [[buffer(0)]],
    device const int32_t *nu_B [[buffer(1)]],
    device char4 *B7_out4 [[buffer(2)]],
    constant ozaki_mtl_wino_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_wino_fused_enc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint4 tile[2][8][65];
    threadgroup int sh_tg[2][8];

    if (tid.y == 0u && tid.x < 8u) {
        const int n0 = (int)(tgid.y * 8u + tid.x);
        const int n1 = p.half_rows + n0;
        sh_tg[0][tid.x] = (n0 < p.rows) ? nu_B[n0] : 0;
        sh_tg[1][tid.x] = (n1 < p.rows) ? nu_B[n1] : 0;
    }

    uint uh[16], ul[16];
    uint sign_mask = 0u;
    uint any_shift = 0u;
    uint all_zero  = WINO_ENC_FLAG_ZERO;

    const size_t e_str = (size_t)p.elem_stride;
    const uint flat  = tid.y * 64u + tid.x;
    const uint n_loc = flat & 7u;
    const uint k_sub = flat >> 3;

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int n_off = ((q & 1) != 0) ? p.half_rows : 0;
        const int k_off = ((q & 2) != 0) ? p.half_cols : 0;
        const int load_n = n_off + (int)(tgid.y * 8u + n_loc);
        const bool n_ok = (load_n < p.rows);
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            const uint lk = step * 64u + k_sub;
            const int load_k = k_off + (int)(tgid.x * 128u + lk);
            tile[lk & 1u][n_loc][lk >> 1] = (n_ok && load_k < p.cols)
                ? B_u4[(size_t)load_k * e_str + (size_t)load_n] : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sh = sh_tg[q & 1][tid.y];
        const int base_idx = q * 4;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint4 zv = tile[l][tid.y][tid.x];
            const WinoEncElem er = wino_prep_u2(zv.xy, sh);
            const WinoEncElem ei = wino_prep_u2(zv.zw, sh);
            uh[base_idx + l * 2 + 0] = er.u_hi; ul[base_idx + l * 2 + 0] = er.u_lo;
            uh[base_idx + l * 2 + 1] = ei.u_hi; ul[base_idx + l * 2 + 1] = ei.u_lo;
            sign_mask |= ((er.flags & WINO_ENC_FLAG_SIGN) << (base_idx + l * 2 + 0));
            sign_mask |= ((ei.flags & WINO_ENC_FLAG_SIGN) << (base_idx + l * 2 + 1));
            any_shift |= (er.flags | ei.flags);
            all_zero  &= (er.flags & ei.flags);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int k2_2 = p.half_cols >> 1;
    const int k2_4 = p.half_cols >> 2;
    const int kk2  = (int)(tgid.x * 64u + tid.x);
    const int jj   = (int)(tgid.y * 8u + tid.y);
    const bool in_bounds = (kk2 < k2_2 && jj < p.half_rows);

    const bool use_fast = ((any_shift & ~(WINO_ENC_FLAG_SIGN | WINO_ENC_FLAG_ZERO)) == 0u && p.std_mod_tag != 0u);
    const bool is_zero  = (!in_bounds || (all_zero & WINO_ENC_FLAG_ZERO) != 0u);

    const int n0 = jj;
    const int n1 = p.half_rows + jj;
    const int k0 = kk2 << 1;
    const int k1 = p.half_cols + k0;
    const int sh0 = sh_tg[0][tid.y];
    const int sh1 = sh_tg[1][tid.y];

    const uint sg   = flat >> 5;
    const uint lane = flat & 31u;
    const size_t dp4 = (size_t)p.dst_plane_stride_vec;
    threadgroup char2 *stage = reinterpret_cast<threadgroup char2 *>(&tile[0][0][0]);
    threadgroup const char4 *stage4 = reinterpret_cast<threadgroup const char4 *>(&tile[0][0][0]);

    for (int z = 0; z < p.num_slices; ++z) {
        const int t = p.slice_begin + z;
        const uint m_val = use_fast ? (uint)kWinoZ2mMi18[t] : mbuf.m[t];
        char2 b11p = char2(0), b12p = char2(0), b21p = char2(0), b22p = char2(0);
        char2 b11m = char2(0), b12m = char2(0), b21m = char2(0), b22m = char2(0);

        if (!is_zero) {
            if (use_fast) {
                int8_t p0, m0, p1, m1;
                wino_z2m_enc_pair_fast(uh[0],  ul[0],  (sign_mask & (1u<<0))!=0u,  uh[1],  ul[1],  (sign_mask & (1u<<1))!=0u,  t, p0, m0);
                wino_z2m_enc_pair_fast(uh[2],  ul[2],  (sign_mask & (1u<<2))!=0u,  uh[3],  ul[3],  (sign_mask & (1u<<3))!=0u,  t, p1, m1);
                b11p = char2(p0, p1); b11m = char2(m0, m1);
                wino_z2m_enc_pair_fast(uh[4],  ul[4],  (sign_mask & (1u<<4))!=0u,  uh[5],  ul[5],  (sign_mask & (1u<<5))!=0u,  t, p0, m0);
                wino_z2m_enc_pair_fast(uh[6],  ul[6],  (sign_mask & (1u<<6))!=0u,  uh[7],  ul[7],  (sign_mask & (1u<<7))!=0u,  t, p1, m1);
                b12p = char2(p0, p1); b12m = char2(m0, m1);
                wino_z2m_enc_pair_fast(uh[8],  ul[8],  (sign_mask & (1u<<8))!=0u,  uh[9],  ul[9],  (sign_mask & (1u<<9))!=0u,  t, p0, m0);
                wino_z2m_enc_pair_fast(uh[10], ul[10], (sign_mask & (1u<<10))!=0u, uh[11], ul[11], (sign_mask & (1u<<11))!=0u, t, p1, m1);
                b21p = char2(p0, p1); b21m = char2(m0, m1);
                wino_z2m_enc_pair_fast(uh[12], ul[12], (sign_mask & (1u<<12))!=0u, uh[13], ul[13], (sign_mask & (1u<<13))!=0u, t, p0, m0);
                wino_z2m_enc_pair_fast(uh[14], ul[14], (sign_mask & (1u<<14))!=0u, uh[15], ul[15], (sign_mask & (1u<<15))!=0u, t, p1, m1);
                b22p = char2(p0, p1); b22m = char2(m0, m1);
            } else {
                const uint rt = mbuf.r[t];
                const uint recip = wino_mod_reciprocal.value[m_val];
                const uint r48 = wino_enc_r48.value[m_val];
                const uint r32 = wino_enc_r32.value[m_val];
                const uint r16 = wino_enc_r16.value[m_val];
                const uint hc  = (m_val + 1u) >> 1u;
                wino_z2m_enc_col2_slow(B_u4, e_str, n0, k0, p.rows, p.cols, sh0, m_val, rt, recip, r48, r32, r16, hc, b11p, b11m);
                wino_z2m_enc_col2_slow(B_u4, e_str, n1, k0, p.rows, p.cols, sh1, m_val, rt, recip, r48, r32, r16, hc, b12p, b12m);
                wino_z2m_enc_col2_slow(B_u4, e_str, n0, k1, p.rows, p.cols, sh0, m_val, rt, recip, r48, r32, r16, hc, b21p, b21m);
                wino_z2m_enc_col2_slow(B_u4, e_str, n1, k1, p.rows, p.cols, sh1, m_val, rt, recip, r48, r32, r16, hc, b22p, b22m);
            }
        }

        const size_t z14 = (size_t)(2 * z) * 7u;

        wino_stage_b7_c2_odd(b11p, b12p, b21p, b22p, m_val, stage, 8u * 64u, tid.y, tid.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = sg; idx < 56u; idx += 16u) {
            const uint pl = idx >> 3;
            const uint ry = idx & 7u;
            const int out_n  = (int)(tgid.y * 8u + ry);
            const int out_k4 = (int)(tgid.x * 32u + lane);
            if (out_n < p.half_rows && out_k4 < k2_4) {
                B7_out4[(z14 + pl) * dp4 + (size_t)out_n * (size_t)k2_4 + (size_t)out_k4] =
                    stage4[idx * 32u + lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        wino_stage_b7_c2_odd(b11m, b12m, b21m, b22m, m_val, stage, 8u * 64u, tid.y, tid.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = sg; idx < 56u; idx += 16u) {
            const uint pl = idx >> 3;
            const uint ry = idx & 7u;
            const int out_n  = (int)(tgid.y * 8u + ry);
            const int out_k4 = (int)(tgid.x * 32u + lane);
            if (out_n < p.half_rows && out_k4 < k2_4) {
                B7_out4[(z14 + 7u + pl) * dp4 + (size_t)out_n * (size_t)k2_4 + (size_t)out_k4] =
                    stage4[idx * 32u + lane];
            }
        }
        if (z + 1 < p.num_slices) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#elif defined(OZAKI_WINO_FUSED_CRT_REAL)

/* ============================================================================
 * 7. Winograd Fusion #2A: Direct Winograd Q7[s*7, m2, n2] -> Real CRT -> FP64 C
 *    Compiled appended to ozaki_crt.metal (reuses exact CRT constants & RNE!).
 *    Zero C_rem allocation, zero C_rem write, zero C_rem read!
 * ============================================================================ */

typedef struct {
    uint64_t q_plane_stride; /* byte stride between Q7 planes */
    int32_t  M;
    int32_t  N;
    int32_t  m2;
    int32_t  n2;
    int32_t  s;
    int32_t  pad0;
} ozaki_mtl_wino_fused_crt_params_t;

static_assert(sizeof(ozaki_mtl_wino_fused_crt_params_t) == 32,
              "ozaki_mtl_wino_fused_crt_params_t size mismatch");

constant constexpr uint kWinoRealStdMod16[16] = {
    256u, 255u, 253u, 251u, 247u, 239u, 233u, 229u,
    227u, 223u, 217u, 211u, 199u, 197u, 193u, 191u
};

inline uint wino_crt_recomb_mod1(int s, uint m) {
    if (m == 256u) return (uint)s & 255u;
    uint u = (uint)(s + (int)m);
    const uint m4 = m << 2;
    const uint m2 = m << 1;
    if (u >= m4) u -= m4;
    if (u >= m2) u -= m2;
    if (u >= m)  u -= m;
    return u;
}

inline uint wino_q7_recomb_quad1(
    device const uint8_t *Q7, size_t base_plane, size_t qp, size_t elem, int qid, uint m)
{
    const int q0 = (int)Q7[(base_plane + 0u) * qp + elem];
    if (qid == 0) {
        const int q1 = (int)Q7[(base_plane + 1u) * qp + elem];
        return wino_crt_recomb_mod1(q0 + q1, m);
    }
    const int q5 = (int)Q7[(base_plane + 5u) * qp + elem];
    const int u2 = q0 + q5;
    if (qid == 1) {
        const int q2 = (int)Q7[(base_plane + 2u) * qp + elem];
        const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
        return wino_crt_recomb_mod1(u2 + q4 + q2, m);
    }
    const int q6 = (int)Q7[(base_plane + 6u) * qp + elem];
    const int u3 = u2 + q6;
    if (qid == 2) {
        const int q3 = (int)Q7[(base_plane + 3u) * qp + elem];
        return wino_crt_recomb_mod1(u3 - q3, m);
    }
    const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
    return wino_crt_recomb_mod1(u3 + q4, m);
}

/* Fast 4-quadrant fused Q7 -> Real CRT for s=14 (alpha=1, beta=0 OR general epilogue).
 * Dispatched with TG = (128, 1, 1) so each TG reads 128B full L1 cache lines from Q7! */
template <bool UseEp>
inline void wino_fused_q7_crt_const_s14_impl(
    device const uint8_t *Q7,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint2 *C_out,
    constant ozaki_mtl_wino_fused_crt_params_t &wp,
    constant ozaki_mtl_crt_epilogue_t &ep,
    uint2 gid)
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    if (jj >= wp.n2 || ii >= wp.m2) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint p11_0=0u, p11_1=0u, p11_2=0u, p11_3=0u, p11_4=0u, p11_5=0u, p11_6=0u;
    uint p12_0=0u, p12_1=0u, p12_2=0u, p12_3=0u, p12_4=0u, p12_5=0u, p12_6=0u;
    uint p21_0=0u, p21_1=0u, p21_2=0u, p21_3=0u, p21_4=0u, p21_5=0u, p21_6=0u;
    uint p22_0=0u, p22_1=0u, p22_2=0u, p22_3=0u, p22_4=0u, p22_5=0u, p22_6=0u;
    float a11 = 0.0f, a12 = 0.0f, a21 = 0.0f, a22 = 0.0f;

    #pragma unroll
    for (int t = 0; t < 14; ++t) {
        const size_t b7 = (size_t)t * 7u;
        const int q0 = (int)Q7[(b7 + 0u) * qp + elem];
        const int q1 = (int)Q7[(b7 + 1u) * qp + elem];
        const int q2 = (int)Q7[(b7 + 2u) * qp + elem];
        const int q3 = (int)Q7[(b7 + 3u) * qp + elem];
        const int q4 = (int)Q7[(b7 + 4u) * qp + elem];
        const int q5 = (int)Q7[(b7 + 5u) * qp + elem];
        const int q6 = (int)Q7[(b7 + 6u) * qp + elem];
        const int u2 = q0 + q5;
        const int u3 = u2 + q6;
        const int u4 = u2 + q4;
        const uint m = kWinoRealStdMod16[t];
        const uint r11 = wino_crt_recomb_mod1(q0 + q1, m);
        const uint r12 = wino_crt_recomb_mod1(u4 + q2, m);
        const uint r21 = wino_crt_recomb_mod1(u3 - q3, m);
        const uint r22 = wino_crt_recomb_mod1(u3 + q4, m);

        const uint w0 = kS14_W[t][0], w1 = kS14_W[t][1], w2 = kS14_W[t][2], w3 = kS14_W[t][3];
        const uint w4 = kS14_W[t][4], w5 = kS14_W[t][5], w6 = kS14_W[t][6];
        const float qw = kS14_Q[t];

        p11_0 += r11*w0; p11_1 += r11*w1; p11_2 += r11*w2; p11_3 += r11*w3; p11_4 += r11*w4; p11_5 += r11*w5; p11_6 += r11*w6; a11 = fma(float(r11), qw, a11);
        p12_0 += r12*w0; p12_1 += r12*w1; p12_2 += r12*w2; p12_3 += r12*w3; p12_4 += r12*w4; p12_5 += r12*w5; p12_6 += r12*w6; a12 = fma(float(r12), qw, a12);
        p21_0 += r21*w0; p21_1 += r21*w1; p21_2 += r21*w2; p21_3 += r21*w3; p21_4 += r21*w4; p21_5 += r21*w5; p21_6 += r21*w6; a21 = fma(float(r21), qw, a21);
        p22_0 += r22*w0; p22_1 += r22*w1; p22_2 += r22*w2; p22_3 += r22*w3; p22_4 += r22*w4; p22_5 += r22*w5; p22_6 += r22*w6; a22 = fma(float(r22), qw, a22);
    }

    const int r0 = ii, r1 = wp.m2 + ii, c0 = jj, c1 = wp.n2 + jj;
    const int mu0 = (r0 < wp.M) ? mu_A[r0] : 0;
    const int mu1 = (r1 < wp.M) ? mu_A[r1] : 0;
    const int nu0 = (c0 < wp.N) ? nu_B[c0] : 0;
    const int nu1 = (c1 < wp.N) ? nu_B[c1] : 0;
    const size_t ldc = (size_t)ep.c_row_stride;

    if (r0 < wp.M && c0 < wp.N) {
        const size_t idx = (size_t)r0 * ldc + (size_t)c0;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s14(p11_0, p11_1, p11_2, p11_3, p11_4, p11_5, p11_6, a11, clamp_f64_scale(-((int64_t)mu0 + (int64_t)nu0)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s14(p11_0, p11_1, p11_2, p11_3, p11_4, p11_5, p11_6, a11, -(mu0 + nu0), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
    if (r0 < wp.M && c1 < wp.N) {
        const size_t idx = (size_t)r0 * ldc + (size_t)c1;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s14(p12_0, p12_1, p12_2, p12_3, p12_4, p12_5, p12_6, a12, clamp_f64_scale(-((int64_t)mu0 + (int64_t)nu1)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s14(p12_0, p12_1, p12_2, p12_3, p12_4, p12_5, p12_6, a12, -(mu0 + nu1), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
    if (r1 < wp.M && c0 < wp.N) {
        const size_t idx = (size_t)r1 * ldc + (size_t)c0;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s14(p21_0, p21_1, p21_2, p21_3, p21_4, p21_5, p21_6, a21, clamp_f64_scale(-((int64_t)mu1 + (int64_t)nu0)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s14(p21_0, p21_1, p21_2, p21_3, p21_4, p21_5, p21_6, a21, -(mu1 + nu0), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
    if (r1 < wp.M && c1 < wp.N) {
        const size_t idx = (size_t)r1 * ldc + (size_t)c1;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s14(p22_0, p22_1, p22_2, p22_3, p22_4, p22_5, p22_6, a22, clamp_f64_scale(-((int64_t)mu1 + (int64_t)nu1)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s14(p22_0, p22_1, p22_2, p22_3, p22_4, p22_5, p22_6, a22, -(mu1 + nu1), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
}

template <bool UseEp>
inline void wino_fused_q7_crt_const_s16_impl(
    device const uint8_t *Q7,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint2 *C_out,
    constant ozaki_mtl_wino_fused_crt_params_t &wp,
    constant ozaki_mtl_crt_epilogue_t &ep,
    uint2 gid)
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    if (jj >= wp.n2 || ii >= wp.m2) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint p11_0=0u, p11_1=0u, p11_2=0u, p11_3=0u, p11_4=0u, p11_5=0u, p11_6=0u, p11_7=0u;
    uint p12_0=0u, p12_1=0u, p12_2=0u, p12_3=0u, p12_4=0u, p12_5=0u, p12_6=0u, p12_7=0u;
    uint p21_0=0u, p21_1=0u, p21_2=0u, p21_3=0u, p21_4=0u, p21_5=0u, p21_6=0u, p21_7=0u;
    uint p22_0=0u, p22_1=0u, p22_2=0u, p22_3=0u, p22_4=0u, p22_5=0u, p22_6=0u, p22_7=0u;
    float a11 = 0.0f, a12 = 0.0f, a21 = 0.0f, a22 = 0.0f;

    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const size_t b7 = (size_t)t * 7u;
        const int q0 = (int)Q7[(b7 + 0u) * qp + elem];
        const int q1 = (int)Q7[(b7 + 1u) * qp + elem];
        const int q2 = (int)Q7[(b7 + 2u) * qp + elem];
        const int q3 = (int)Q7[(b7 + 3u) * qp + elem];
        const int q4 = (int)Q7[(b7 + 4u) * qp + elem];
        const int q5 = (int)Q7[(b7 + 5u) * qp + elem];
        const int q6 = (int)Q7[(b7 + 6u) * qp + elem];
        const int u2 = q0 + q5;
        const int u3 = u2 + q6;
        const int u4 = u2 + q4;
        const uint m = kWinoRealStdMod16[t];
        const uint r11 = wino_crt_recomb_mod1(q0 + q1, m);
        const uint r12 = wino_crt_recomb_mod1(u4 + q2, m);
        const uint r21 = wino_crt_recomb_mod1(u3 - q3, m);
        const uint r22 = wino_crt_recomb_mod1(u3 + q4, m);

        const uint w0 = kS16_W[t][0], w1 = kS16_W[t][1], w2 = kS16_W[t][2], w3 = kS16_W[t][3];
        const uint w4 = kS16_W[t][4], w5 = kS16_W[t][5], w6 = kS16_W[t][6], w7 = kS16_W[t][7];
        const float qw = kS16_Q[t];

        p11_0 += r11*w0; p11_1 += r11*w1; p11_2 += r11*w2; p11_3 += r11*w3; p11_4 += r11*w4; p11_5 += r11*w5; p11_6 += r11*w6; p11_7 += r11*w7; a11 = fma(float(r11), qw, a11);
        p12_0 += r12*w0; p12_1 += r12*w1; p12_2 += r12*w2; p12_3 += r12*w3; p12_4 += r12*w4; p12_5 += r12*w5; p12_6 += r12*w6; p12_7 += r12*w7; a12 = fma(float(r12), qw, a12);
        p21_0 += r21*w0; p21_1 += r21*w1; p21_2 += r21*w2; p21_3 += r21*w3; p21_4 += r21*w4; p21_5 += r21*w5; p21_6 += r21*w6; p21_7 += r21*w7; a21 = fma(float(r21), qw, a21);
        p22_0 += r22*w0; p22_1 += r22*w1; p22_2 += r22*w2; p22_3 += r22*w3; p22_4 += r22*w4; p22_5 += r22*w5; p22_6 += r22*w6; p22_7 += r22*w7; a22 = fma(float(r22), qw, a22);
    }

    const int r0 = ii, r1 = wp.m2 + ii, c0 = jj, c1 = wp.n2 + jj;
    const int mu0 = (r0 < wp.M) ? mu_A[r0] : 0;
    const int mu1 = (r1 < wp.M) ? mu_A[r1] : 0;
    const int nu0 = (c0 < wp.N) ? nu_B[c0] : 0;
    const int nu1 = (c1 < wp.N) ? nu_B[c1] : 0;
    const size_t ldc = (size_t)ep.c_row_stride;

    if (r0 < wp.M && c0 < wp.N) {
        const size_t idx = (size_t)r0 * ldc + (size_t)c0;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s16(p11_0, p11_1, p11_2, p11_3, p11_4, p11_5, p11_6, p11_7, a11, clamp_f64_scale(-((int64_t)mu0 + (int64_t)nu0)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s16(p11_0, p11_1, p11_2, p11_3, p11_4, p11_5, p11_6, p11_7, a11, -(mu0 + nu0), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
    if (r0 < wp.M && c1 < wp.N) {
        const size_t idx = (size_t)r0 * ldc + (size_t)c1;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s16(p12_0, p12_1, p12_2, p12_3, p12_4, p12_5, p12_6, p12_7, a12, clamp_f64_scale(-((int64_t)mu0 + (int64_t)nu1)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s16(p12_0, p12_1, p12_2, p12_3, p12_4, p12_5, p12_6, p12_7, a12, -(mu0 + nu1), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
    if (r1 < wp.M && c0 < wp.N) {
        const size_t idx = (size_t)r1 * ldc + (size_t)c0;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s16(p21_0, p21_1, p21_2, p21_3, p21_4, p21_5, p21_6, p21_7, a21, clamp_f64_scale(-((int64_t)mu1 + (int64_t)nu0)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s16(p21_0, p21_1, p21_2, p21_3, p21_4, p21_5, p21_6, p21_7, a21, -(mu1 + nu0), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
    if (r1 < wp.M && c1 < wp.N) {
        const size_t idx = (size_t)r1 * ldc + (size_t)c1;
        if (!UseEp) C_out[idx] = crt_limb16_const_finish_s16(p22_0, p22_1, p22_2, p22_3, p22_4, p22_5, p22_6, p22_7, a22, clamp_f64_scale(-((int64_t)mu1 + (int64_t)nu1)));
        else {
            uint2 pv = crt_limb16_const_finish_ep_s16(p22_0, p22_1, p22_2, p22_3, p22_4, p22_5, p22_6, p22_7, a22, -(mu1 + nu1), ep);
            C_out[idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[idx], ep);
        }
    }
}

kernel void wino_fused_q7_crt_const_s14_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_s14_impl<false>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_q7_crt_const_ep_s14_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_s14_impl<true>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_q7_crt_const_s16_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_s16_impl<false>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_q7_crt_const_ep_s16_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_s16_impl<true>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

/* General fused Q7 -> Real CRT for ANY s in [1..24], ANY alpha/beta/ldc (gid.z in 0..3) */
kernel void wino_fused_q7_crt_general_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj  = (int)gid.x;
    const int ii  = (int)gid.y;
    const int qid = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || qid >= 4) return;
    const int row = ((qid >> 1) * wp.m2) + ii;
    const int col = ((qid & 1)  * wp.n2) + jj;
    if (row >= wp.M || col >= wp.N) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint partial[OZAKI_MTL_MAX_LIMBS] = {};
    float f_approx = 0.0f;
    for (int t = 0; t < p.s; ++t) {
        const uint ct = wino_q7_recomb_quad1(Q7, (size_t)t * 7u, qp, elem, qid, p.m[t]);
        for (int k = 0; k < p.Mi_yi_nlimbs[t]; ++k) {
            partial[k] += ct * (uint)p.Mi_yi_limbs[t][k];
        }
        f_approx = fma((float)ct, p.q_weight_f32[t], f_approx);
    }

    uint16_t Y[OZAKI_MTL_MAX_LIMBS];
    uint carry = 0u;
    int nY = p.M_nlimbs;
    for (int k = 0; k < nY; ++k) {
        uint value = partial[k] + carry;
        Y[k] = (uint16_t)value;
        carry = value >> 16;
    }
    if (carry && nY < OZAKI_MTL_MAX_LIMBS) Y[nY++] = (uint16_t)carry;
    nY = trim_limbs(Y, nY);

    int q = (int)floor(f_approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MTL_MAX_LIMBS];
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; ++l) Q[l] = 0u;
    int nQ = 0;
    if (q > 0) {
        limbs_add_mul_u16(Q, &nQ, p.M_limbs, p.M_nlimbs, (uint16_t)q);
    }

    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; ++l) mag[l] = 0u;
    int sign = 0, nmag = 0;
    if (limbs_cmp_tt(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        limbs_sub_tt(Y, nY, Q, nQ, mag, &nmag);
    } else {
        sign = 1;
        limbs_sub_tt(Q, nQ, Y, nY, mag, &nmag);
    }
    if (limbs_cmp(mag, nmag, p.M_half_limbs, p.M_half_nlimbs) > 0) {
        limbs_sub_ct(p.M_limbs, p.M_nlimbs, mag, nmag, mag, &nmag);
        sign ^= 1;
    }

    const int scale = -(mu_A[row] + nu_B[col]);
    const uint2 p_val = limbs_mul_alpha_to_f64_rne_u2(sign, mag, nmag, scale, ep);
    const size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    C_out[c_idx] = (ep.beta_kind == 0) ? p_val : apply_beta_u2(p_val, C_out[c_idx], ep);
}

#elif defined(OZAKI_WINO_FUSED_CRT_Z2M)

/* ============================================================================
 * 8. Winograd Fusion #2B: Direct Winograd Q7[2*s*7, m2, n2] -> Z2M CRT -> C
 *    Compiled appended to ozaki_zgemm.metal (reuses exact Z2M CRT constants!).
 *    Zero C_rem allocation, zero C_rem write, zero C_rem read!
 * ============================================================================ */

typedef struct {
    uint64_t q_plane_stride; /* byte stride between Q7 planes */
    int32_t  M;
    int32_t  N;
    int32_t  m2;
    int32_t  n2;
    int32_t  s;
    int32_t  pad0;
} ozaki_mtl_wino_fused_crt_params_t;

static_assert(sizeof(ozaki_mtl_wino_fused_crt_params_t) == 32,
              "ozaki_mtl_wino_fused_crt_params_t size mismatch");

inline uint wino_z2m_recomb_mod1(int s, uint m) {
    uint u = (uint)(s + (int)m);
    const uint m4 = m << 2;
    const uint m2 = m << 1;
    if (u >= m4) u -= m4;
    if (u >= m2) u -= m2;
    if (u >= m)  u -= m;
    return u;
}

inline void wino_z2m_recomb_4quads(
    device const uint8_t *Q7, size_t base_plane, size_t qp, size_t elem, uint m,
    thread uint &r11, thread uint &r12, thread uint &r21, thread uint &r22)
{
    const int q0 = (int)Q7[(base_plane + 0u) * qp + elem];
    const int q1 = (int)Q7[(base_plane + 1u) * qp + elem];
    const int q2 = (int)Q7[(base_plane + 2u) * qp + elem];
    const int q3 = (int)Q7[(base_plane + 3u) * qp + elem];
    const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
    const int q5 = (int)Q7[(base_plane + 5u) * qp + elem];
    const int q6 = (int)Q7[(base_plane + 6u) * qp + elem];
    const int u2 = q0 + q5;
    const int u3 = u2 + q6;
    const int u4 = u2 + q4;
    r11 = wino_z2m_recomb_mod1(q0 + q1, m);
    r12 = wino_z2m_recomb_mod1(u4 + q2, m);
    r21 = wino_z2m_recomb_mod1(u3 - q3, m);
    r22 = wino_z2m_recomb_mod1(u3 + q4, m);
}

inline uint wino_z2m_recomb_quad1(
    device const uint8_t *Q7, size_t base_plane, size_t qp, size_t elem, int qid, uint m)
{
    const int q0 = (int)Q7[(base_plane + 0u) * qp + elem];
    if (qid == 0) {
        return wino_z2m_recomb_mod1(q0 + (int)Q7[(base_plane + 1u) * qp + elem], m);
    }
    const int u2 = q0 + (int)Q7[(base_plane + 5u) * qp + elem];
    if (qid == 1) {
        return wino_z2m_recomb_mod1(u2 + (int)Q7[(base_plane + 4u) * qp + elem]
                                       + (int)Q7[(base_plane + 2u) * qp + elem], m);
    }
    const int u3 = u2 + (int)Q7[(base_plane + 6u) * qp + elem];
    if (qid == 2) {
        return wino_z2m_recomb_mod1(u3 - (int)Q7[(base_plane + 3u) * qp + elem], m);
    }
    return wino_z2m_recomb_mod1(u3 + (int)Q7[(base_plane + 4u) * qp + elem], m);
}

/* Fast 2-quadrant-pair fused Q7 -> Z2M CRT for s=15/16/18 (alpha=(1,0), beta=(0,0)).
 * gid.z in {0: (C11, C12), 1: (C21, C22)} keeps live registers <= 48 (zero spill, max occupancy!)
 * while TG = (128, 1, 1) reads exact 128B full L1 cache lines from Q7! */
inline void wino_z2m_recomb_half2(
    device const uint8_t *Q7, size_t base_plane, size_t qp, size_t elem, int half_z, uint m,
    thread uint &ra, thread uint &rb)
{
    const int q0 = (int)Q7[(base_plane + 0u) * qp + elem];
    const int q5 = (int)Q7[(base_plane + 5u) * qp + elem];
    const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
    const int u2 = q0 + q5;
    if (half_z == 0) {
        const int q1 = (int)Q7[(base_plane + 1u) * qp + elem];
        const int q2 = (int)Q7[(base_plane + 2u) * qp + elem];
        ra = wino_z2m_recomb_mod1(q0 + q1, m);
        rb = wino_z2m_recomb_mod1(u2 + q4 + q2, m);
    } else {
        const int q3 = (int)Q7[(base_plane + 3u) * qp + elem];
        const int q6 = (int)Q7[(base_plane + 6u) * qp + elem];
        const int u3 = u2 + q6;
        ra = wino_z2m_recomb_mod1(u3 - q3, m);
        rb = wino_z2m_recomb_mod1(u3 + q4, m);
    }
}

kernel void wino_fused_z2m_q7_crt_fast_s15_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    const int hz = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || hz >= 2) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint pre_a0=0u, pre_a1=0u, pre_a2=0u, pre_a3=0u, pre_a4=0u, pre_a5=0u, pre_a6=0u;
    uint pim_a0=0u, pim_a1=0u, pim_a2=0u, pim_a3=0u, pim_a4=0u, pim_a5=0u, pim_a6=0u;
    uint pre_b0=0u, pre_b1=0u, pre_b2=0u, pre_b3=0u, pre_b4=0u, pre_b5=0u, pre_b6=0u;
    uint pim_b0=0u, pim_b1=0u, pim_b2=0u, pim_b3=0u, pim_b4=0u, pim_b5=0u, pim_b6=0u;
    float apre_a = 0.0f, apim_a = 0.0f, apre_b = 0.0f, apim_b = 0.0f;

    #pragma unroll
    for (int t = 0; t < 15; ++t) {
        const uint mt = (uint)kZ2mEncMi18[t];
        uint cap, cbp, cam, cbm;
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t)     * 7u, qp, elem, hz, mt, cap, cbp);
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t + 1) * 7u, qp, elem, hz, mt, cam, cbm);
        const uint sp_a = cap + cam, dm_a = cap + mt - cam;
        const uint sp_b = cbp + cbm, dm_b = cbp + mt - cbm;

        pre_a0 += sp_a * kZ2mS15_Wre[t][0]; pim_a0 += dm_a * kZ2mS15_Wim[t][0];
        pre_a1 += sp_a * kZ2mS15_Wre[t][1]; pim_a1 += dm_a * kZ2mS15_Wim[t][1];
        pre_a2 += sp_a * kZ2mS15_Wre[t][2]; pim_a2 += dm_a * kZ2mS15_Wim[t][2];
        pre_a3 += sp_a * kZ2mS15_Wre[t][3]; pim_a3 += dm_a * kZ2mS15_Wim[t][3];
        pre_a4 += sp_a * kZ2mS15_Wre[t][4]; pim_a4 += dm_a * kZ2mS15_Wim[t][4];
        pre_a5 += sp_a * kZ2mS15_Wre[t][5]; pim_a5 += dm_a * kZ2mS15_Wim[t][5];
        pre_a6 += sp_a * kZ2mS15_Wre[t][6]; pim_a6 += dm_a * kZ2mS15_Wim[t][6];
        apre_a = fma(float(sp_a), kZ2mS15_Qre[t], apre_a);
        apim_a = fma(float(dm_a), kZ2mS15_Qim[t], apim_a);

        pre_b0 += sp_b * kZ2mS15_Wre[t][0]; pim_b0 += dm_b * kZ2mS15_Wim[t][0];
        pre_b1 += sp_b * kZ2mS15_Wre[t][1]; pim_b1 += dm_b * kZ2mS15_Wim[t][1];
        pre_b2 += sp_b * kZ2mS15_Wre[t][2]; pim_b2 += dm_b * kZ2mS15_Wim[t][2];
        pre_b3 += sp_b * kZ2mS15_Wre[t][3]; pim_b3 += dm_b * kZ2mS15_Wim[t][3];
        pre_b4 += sp_b * kZ2mS15_Wre[t][4]; pim_b4 += dm_b * kZ2mS15_Wim[t][4];
        pre_b5 += sp_b * kZ2mS15_Wre[t][5]; pim_b5 += dm_b * kZ2mS15_Wim[t][5];
        pre_b6 += sp_b * kZ2mS15_Wre[t][6]; pim_b6 += dm_b * kZ2mS15_Wim[t][6];
        apre_b = fma(float(sp_b), kZ2mS15_Qre[t], apre_b);
        apim_b = fma(float(dm_b), kZ2mS15_Qim[t], apim_b);
    }

    const int row = hz * wp.m2 + ii;
    if (row >= wp.M) return;
    const int mu = mu_A[row];
    const size_t row_off = (size_t)row * (size_t)ep.c_row_stride;
    if (jj < wp.N) {
        const int sc = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[jj]));
        uint2 r_re = z2m_crt_const_finish_s15(pre_a0, pre_a1, pre_a2, pre_a3, pre_a4, pre_a5, pre_a6, apre_a, sc);
        uint2 r_im = z2m_crt_const_finish_s15(pim_a0, pim_a1, pim_a2, pim_a3, pim_a4, pim_a5, pim_a6, apim_a, sc);
        C_out[row_off + (size_t)jj] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
    }
    const int c1 = wp.n2 + jj;
    if (c1 < wp.N) {
        const int sc = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[c1]));
        uint2 r_re = z2m_crt_const_finish_s15(pre_b0, pre_b1, pre_b2, pre_b3, pre_b4, pre_b5, pre_b6, apre_b, sc);
        uint2 r_im = z2m_crt_const_finish_s15(pim_b0, pim_b1, pim_b2, pim_b3, pim_b4, pim_b5, pim_b6, apim_b, sc);
        C_out[row_off + (size_t)c1] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
    }
}

kernel void wino_fused_z2m_q7_crt_fast_s16_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    const int hz = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || hz >= 2) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint pre_a0=0u, pre_a1=0u, pre_a2=0u, pre_a3=0u, pre_a4=0u, pre_a5=0u, pre_a6=0u, pre_a7=0u;
    uint pim_a0=0u, pim_a1=0u, pim_a2=0u, pim_a3=0u, pim_a4=0u, pim_a5=0u, pim_a6=0u, pim_a7=0u;
    uint pre_b0=0u, pre_b1=0u, pre_b2=0u, pre_b3=0u, pre_b4=0u, pre_b5=0u, pre_b6=0u, pre_b7=0u;
    uint pim_b0=0u, pim_b1=0u, pim_b2=0u, pim_b3=0u, pim_b4=0u, pim_b5=0u, pim_b6=0u, pim_b7=0u;
    float apre_a = 0.0f, apim_a = 0.0f, apre_b = 0.0f, apim_b = 0.0f;

    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint mt = (uint)kZ2mEncMi18[t];
        uint cap, cbp, cam, cbm;
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t)     * 7u, qp, elem, hz, mt, cap, cbp);
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t + 1) * 7u, qp, elem, hz, mt, cam, cbm);
        const uint sp_a = cap + cam, dm_a = cap + mt - cam;
        const uint sp_b = cbp + cbm, dm_b = cbp + mt - cbm;

        pre_a0 += sp_a * kZ2mS16_Wre[t][0]; pim_a0 += dm_a * kZ2mS16_Wim[t][0];
        pre_a1 += sp_a * kZ2mS16_Wre[t][1]; pim_a1 += dm_a * kZ2mS16_Wim[t][1];
        pre_a2 += sp_a * kZ2mS16_Wre[t][2]; pim_a2 += dm_a * kZ2mS16_Wim[t][2];
        pre_a3 += sp_a * kZ2mS16_Wre[t][3]; pim_a3 += dm_a * kZ2mS16_Wim[t][3];
        pre_a4 += sp_a * kZ2mS16_Wre[t][4]; pim_a4 += dm_a * kZ2mS16_Wim[t][4];
        pre_a5 += sp_a * kZ2mS16_Wre[t][5]; pim_a5 += dm_a * kZ2mS16_Wim[t][5];
        pre_a6 += sp_a * kZ2mS16_Wre[t][6]; pim_a6 += dm_a * kZ2mS16_Wim[t][6];
        pre_a7 += sp_a * kZ2mS16_Wre[t][7]; pim_a7 += dm_a * kZ2mS16_Wim[t][7];
        apre_a = fma(float(sp_a), kZ2mS16_Qre[t], apre_a);
        apim_a = fma(float(dm_a), kZ2mS16_Qim[t], apim_a);

        pre_b0 += sp_b * kZ2mS16_Wre[t][0]; pim_b0 += dm_b * kZ2mS16_Wim[t][0];
        pre_b1 += sp_b * kZ2mS16_Wre[t][1]; pim_b1 += dm_b * kZ2mS16_Wim[t][1];
        pre_b2 += sp_b * kZ2mS16_Wre[t][2]; pim_b2 += dm_b * kZ2mS16_Wim[t][2];
        pre_b3 += sp_b * kZ2mS16_Wre[t][3]; pim_b3 += dm_b * kZ2mS16_Wim[t][3];
        pre_b4 += sp_b * kZ2mS16_Wre[t][4]; pim_b4 += dm_b * kZ2mS16_Wim[t][4];
        pre_b5 += sp_b * kZ2mS16_Wre[t][5]; pim_b5 += dm_b * kZ2mS16_Wim[t][5];
        pre_b6 += sp_b * kZ2mS16_Wre[t][6]; pim_b6 += dm_b * kZ2mS16_Wim[t][6];
        pre_b7 += sp_b * kZ2mS16_Wre[t][7]; pim_b7 += dm_b * kZ2mS16_Wim[t][7];
        apre_b = fma(float(sp_b), kZ2mS16_Qre[t], apre_b);
        apim_b = fma(float(dm_b), kZ2mS16_Qim[t], apim_b);
    }

    const int row = hz * wp.m2 + ii;
    if (row >= wp.M) return;
    const int mu = mu_A[row];
    const size_t row_off = (size_t)row * (size_t)ep.c_row_stride;
    if (jj < wp.N) {
        const int sc = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[jj]));
        uint2 r_re = z2m_crt_const_finish_s16(pre_a0, pre_a1, pre_a2, pre_a3, pre_a4, pre_a5, pre_a6, pre_a7, apre_a, sc);
        uint2 r_im = z2m_crt_const_finish_s16(pim_a0, pim_a1, pim_a2, pim_a3, pim_a4, pim_a5, pim_a6, pim_a7, apim_a, sc);
        C_out[row_off + (size_t)jj] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
    }
    const int c1 = wp.n2 + jj;
    if (c1 < wp.N) {
        const int sc = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[c1]));
        uint2 r_re = z2m_crt_const_finish_s16(pre_b0, pre_b1, pre_b2, pre_b3, pre_b4, pre_b5, pre_b6, pre_b7, apre_b, sc);
        uint2 r_im = z2m_crt_const_finish_s16(pim_b0, pim_b1, pim_b2, pim_b3, pim_b4, pim_b5, pim_b6, pim_b7, apim_b, sc);
        C_out[row_off + (size_t)c1] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
    }
}

kernel void wino_fused_z2m_q7_crt_fast_s18_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    const int hz = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || hz >= 2) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint pre_a0=0u, pre_a1=0u, pre_a2=0u, pre_a3=0u, pre_a4=0u, pre_a5=0u, pre_a6=0u, pre_a7=0u, pre_a8=0u;
    uint pim_a0=0u, pim_a1=0u, pim_a2=0u, pim_a3=0u, pim_a4=0u, pim_a5=0u, pim_a6=0u, pim_a7=0u, pim_a8=0u;
    uint pre_b0=0u, pre_b1=0u, pre_b2=0u, pre_b3=0u, pre_b4=0u, pre_b5=0u, pre_b6=0u, pre_b7=0u, pre_b8=0u;
    uint pim_b0=0u, pim_b1=0u, pim_b2=0u, pim_b3=0u, pim_b4=0u, pim_b5=0u, pim_b6=0u, pim_b7=0u, pim_b8=0u;
    float apre_a = 0.0f, apim_a = 0.0f, apre_b = 0.0f, apim_b = 0.0f;

    #pragma unroll
    for (int t = 0; t < 18; ++t) {
        const uint mt = (uint)kZ2mEncMi18[t];
        uint cap, cbp, cam, cbm;
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t)     * 7u, qp, elem, hz, mt, cap, cbp);
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t + 1) * 7u, qp, elem, hz, mt, cam, cbm);
        const uint sp_a = cap + cam, dm_a = cap + mt - cam;
        const uint sp_b = cbp + cbm, dm_b = cbp + mt - cbm;

        pre_a0 += sp_a * kZ2mS18_Wre[t][0]; pim_a0 += dm_a * kZ2mS18_Wim[t][0];
        pre_a1 += sp_a * kZ2mS18_Wre[t][1]; pim_a1 += dm_a * kZ2mS18_Wim[t][1];
        pre_a2 += sp_a * kZ2mS18_Wre[t][2]; pim_a2 += dm_a * kZ2mS18_Wim[t][2];
        pre_a3 += sp_a * kZ2mS18_Wre[t][3]; pim_a3 += dm_a * kZ2mS18_Wim[t][3];
        pre_a4 += sp_a * kZ2mS18_Wre[t][4]; pim_a4 += dm_a * kZ2mS18_Wim[t][4];
        pre_a5 += sp_a * kZ2mS18_Wre[t][5]; pim_a5 += dm_a * kZ2mS18_Wim[t][5];
        pre_a6 += sp_a * kZ2mS18_Wre[t][6]; pim_a6 += dm_a * kZ2mS18_Wim[t][6];
        pre_a7 += sp_a * kZ2mS18_Wre[t][7]; pim_a7 += dm_a * kZ2mS18_Wim[t][7];
        pre_a8 += sp_a * kZ2mS18_Wre[t][8]; pim_a8 += dm_a * kZ2mS18_Wim[t][8];
        apre_a = fma(float(sp_a), kZ2mS18_Qre[t], apre_a);
        apim_a = fma(float(dm_a), kZ2mS18_Qim[t], apim_a);

        pre_b0 += sp_b * kZ2mS18_Wre[t][0]; pim_b0 += dm_b * kZ2mS18_Wim[t][0];
        pre_b1 += sp_b * kZ2mS18_Wre[t][1]; pim_b1 += dm_b * kZ2mS18_Wim[t][1];
        pre_b2 += sp_b * kZ2mS18_Wre[t][2]; pim_b2 += dm_b * kZ2mS18_Wim[t][2];
        pre_b3 += sp_b * kZ2mS18_Wre[t][3]; pim_b3 += dm_b * kZ2mS18_Wim[t][3];
        pre_b4 += sp_b * kZ2mS18_Wre[t][4]; pim_b4 += dm_b * kZ2mS18_Wim[t][4];
        pre_b5 += sp_b * kZ2mS18_Wre[t][5]; pim_b5 += dm_b * kZ2mS18_Wim[t][5];
        pre_b6 += sp_b * kZ2mS18_Wre[t][6]; pim_b6 += dm_b * kZ2mS18_Wim[t][6];
        pre_b7 += sp_b * kZ2mS18_Wre[t][7]; pim_b7 += dm_b * kZ2mS18_Wim[t][7];
        pre_b8 += sp_b * kZ2mS18_Wre[t][8]; pim_b8 += dm_b * kZ2mS18_Wim[t][8];
        apre_b = fma(float(sp_b), kZ2mS18_Qre[t], apre_b);
        apim_b = fma(float(dm_b), kZ2mS18_Qim[t], apim_b);
    }

    const int row = hz * wp.m2 + ii;
    if (row >= wp.M) return;
    const int mu = mu_A[row];
    const size_t row_off = (size_t)row * (size_t)ep.c_row_stride;
    if (jj < wp.N) {
        const int sc = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[jj]));
        uint2 r_re = z2m_crt_const_finish_s18(pre_a0, pre_a1, pre_a2, pre_a3, pre_a4, pre_a5, pre_a6, pre_a7, pre_a8, apre_a, sc);
        uint2 r_im = z2m_crt_const_finish_s18(pim_a0, pim_a1, pim_a2, pim_a3, pim_a4, pim_a5, pim_a6, pim_a7, pim_a8, apim_a, sc);
        C_out[row_off + (size_t)jj] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
    }
    const int c1 = wp.n2 + jj;
    if (c1 < wp.N) {
        const int sc = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[c1]));
        uint2 r_re = z2m_crt_const_finish_s18(pre_b0, pre_b1, pre_b2, pre_b3, pre_b4, pre_b5, pre_b6, pre_b7, pre_b8, apre_b, sc);
        uint2 r_im = z2m_crt_const_finish_s18(pim_b0, pim_b1, pim_b2, pim_b3, pim_b4, pim_b5, pim_b6, pim_b7, pim_b8, apim_b, sc);
        C_out[row_off + (size_t)c1] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
    }
}

/* General fused Q7 -> Z2M CRT for ANY s in [1..22], ANY complex alpha/beta/ldc (gid.z in 0..3) */
kernel void wino_fused_z2m_q7_crt_epilogue_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj  = (int)gid.x;
    const int ii  = (int)gid.y;
    const int qid = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || qid >= 4) return;
    const int row = ((qid >> 1) * wp.m2) + ii;
    const int col = ((qid & 1)  * wp.n2) + jj;
    if (row >= wp.M || col >= wp.N) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint partial_re[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint partial_im[OZAKI_MTL_Z2M_MAX_LIMBS];
    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) {
        partial_re[k] = 0u;
        partial_im[k] = 0u;
    }
    float approx_re = 0.0f;
    float approx_im = 0.0f;

    for (int t = 0; t < p.s; ++t) {
        const uint mt = p.m[t];
        const uint cp = wino_z2m_recomb_quad1(Q7, (size_t)(2 * t)     * 7u, qp, elem, qid, mt);
        const uint cm = wino_z2m_recomb_quad1(Q7, (size_t)(2 * t + 1) * 7u, qp, elem, qid, mt);
        const uint recip = z2m_recip.value[mt];
        const uint cr = z2m_reduce_u32(p.inv2[t]  * (cp + cm), mt, recip);
        const uint ci = z2m_reduce_u32(p.inv2r[t] * (cp + mt - cm), mt, recip);
        const int nlim = p.Mi_yi_nlimbs[t];
        for (int k = 0; k < nlim; ++k) {
            const uint w = (uint)p.Mi_yi_limbs[t][k];
            partial_re[k] += cr * w;
            partial_im[k] += ci * w;
        }
        const float qw = p.q_weight_f32[t];
        approx_re = fma((float)cr, qw, approx_re);
        approx_im = fma((float)ci, qw, approx_im);
    }

    uint16_t mag_r[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint16_t mag_i[OZAKI_MTL_Z2M_MAX_LIMBS];
    int sign_r = 0, nmag_r = 0;
    int sign_i = 0, nmag_i = 0;
    z2m_crt_limb16_finish(partial_re, approx_re, p, mag_r, sign_r, nmag_r);
    z2m_crt_limb16_finish(partial_im, approx_im, p, mag_i, sign_i, nmag_i);

    const int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);
    const bool has_ar = (ep.alpha_re_kind != 0);
    const bool has_ai = (ep.alpha_im_kind != 0);
    uint2 p_re, p_im;
    if (!has_ar && !has_ai) {
        p_re = uint2(0u, 0u);
        p_im = uint2(0u, 0u);
    } else if (has_ar && !has_ai) {
        p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        p_im = z2m_limbs_mul_alpha_rne_u2(
            sign_i, mag_i, nmag_i, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    } else if (!has_ar && has_ai) {
        p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_i, mag_i, nmag_i, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, true);
        p_im = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, false);
    } else {
        p_re = z2m_limbs_mul_add_alpha_rne_u2(
            sign_r, mag_r, nmag_r, sign_i, mag_i, nmag_i, scale64, ep, true);
        p_im = z2m_limbs_mul_add_alpha_rne_u2(
            sign_i, mag_i, nmag_i, sign_r, mag_r, nmag_r, scale64, ep, false);
    }

    const size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        C_out[c_idx] = uint4(p_re.x, p_re.y, p_im.x, p_im.y);
        return;
    }

    const uint4 c0 = C_out[c_idx];
    const uint2 c0_re = c0.xy;
    const uint2 c0_im = c0.zw;
    uint2 out_re, out_im;
    if (ep.beta_kind == 1) {
        out_re = z2m_soft_f64_add_u2(p_re, c0_re);
        out_im = z2m_soft_f64_add_u2(p_im, c0_im);
    } else if (ep.beta_kind == 2) {
        out_re = z2m_soft_f64_add_u2(p_re, uint2(c0_re.x, c0_re.y ^ 0x80000000u));
        out_im = z2m_soft_f64_add_u2(p_im, uint2(c0_im.x, c0_im.y ^ 0x80000000u));
    } else if (ep.beta_kind == 3) {
        const uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        out_re = z2m_soft_f64_add_u2(p_re, z2m_soft_f64_mul_u2(br, c0_re));
        out_im = z2m_soft_f64_add_u2(p_im, z2m_soft_f64_mul_u2(br, c0_im));
    } else {
        const uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        const uint2 bi = uint2(ep.beta_im_lo, ep.beta_im_hi);
        const uint2 bi_c0i = z2m_soft_f64_mul_u2(bi, c0_im);
        const uint2 d_re = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_re),
            uint2(bi_c0i.x, bi_c0i.y ^ 0x80000000u));
        const uint2 d_im = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_im),
            z2m_soft_f64_mul_u2(bi, c0_re));
        out_re = z2m_soft_f64_add_u2(p_re, d_re);
        out_im = z2m_soft_f64_add_u2(p_im, d_im);
    }
    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
}
#endif
