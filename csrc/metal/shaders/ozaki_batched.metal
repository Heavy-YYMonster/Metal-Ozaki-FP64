#include "ozaki_metal_shared.h"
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

#include "ozaki_encode_element.metal.h"
#include "ozaki_fast_scale.metal.h"
#include "ozaki_soft_f64.metal.h"
#include "ozaki_crt_f64.metal.h"
#include "ozaki_crt_reconstruction.metal.h"

// tgid.z indexes batch * s + modulus. Status bit 0 rejects a non-finite
// input. Bit 1 defers ambiguous shifts for exact repair on the CPU.
constant int kAmbiguousShift = (-2147483647 - 1);

// Each operand has its own error bound. A nonfinite input and an
// ambiguous shift must remain distinguishable to the CPU repair pass.
template <bool Transposed>
inline int batch_shift(int peak, float total, constant ozaki_batched_prod_params_t &p,
                       device atomic_uint *status_flag)
{
    const float inv_minus = Transposed ? p.inv_one_minus_margin_trans : p.inv_one_minus_margin_direct;
    const float inv_plus = Transposed ? p.inv_one_plus_margin_trans : p.inv_one_plus_margin_direct;
    int shift;
    const uint flag = fast_scale_shift(peak, total, p.half_budget_int, p.half_budget_frac,
                                       inv_minus, inv_plus, p.fp32_margin, p.max_norm_square,
                                       p.allow_gpu_accept, shift);
    if (flag) atomic_fetch_or_explicit(status_flag, flag, memory_order_relaxed);
    return flag == 2u ? kAmbiguousShift : shift;
}

template <uint Threads>
inline void scan_batch_row(device const uint2 *row_ptr, constant ozaki_batched_op_desc_t &op,
                           uint tid, thread int &cur_peak, thread float &cur_sum)
{
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    if ((op.flags & 1u) != 0u) {
        device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
        const uint pairs = (uint)op.k_len >> 1;
        for (uint k = tid; k < pairs; k += Threads) {
            uint4 v = row_u4[k];
            fast_accum_branchless(v.xy, max_u, sum0, extreme);
            fast_accum_branchless(v.zw, max_u, sum1, extreme);
        }
        if (((uint)op.k_len & 1u) != 0u && tid == 0u) {
            fast_accum_branchless(row_ptr[op.k_len - 1], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = tid; k < pairs; k += Threads) {
                uint4 v = row_u4[k];
                fast_scale_accum(v.xy, cur_peak, cur_sum);
                fast_scale_accum(v.zw, cur_peak, cur_sum);
            }
            if (((uint)op.k_len & 1u) != 0u && tid == 0u) {
                fast_scale_accum(row_ptr[op.k_len - 1], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    } else {
        for (uint k = tid; k < (uint)op.k_len; k += Threads) {
            fast_accum_branchless(row_ptr[k], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = tid; k < (uint)op.k_len; k += Threads) {
                fast_scale_accum(row_ptr[k], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0, -2 * cur_peak);
        }
    }
}

inline float batch_simd_norm(int cur_peak, float cur_sum, int global_peak)
{
    float scaled = 0.0f;
    if (global_peak != zero_exponent && global_peak <= 1023 && cur_peak != zero_exponent) {
        int sh = cur_peak - global_peak;
        scaled = (sh >= -50) ? ldexp(cur_sum, 2 * sh) : 0.0f;
    }
    return simd_sum(scaled);
}

/* Stage 1 (Direct, large K > 2048): 256 threads/row with uint4 fast path.
 * Grid: (vecs, B, 1), TG: (256, 1, 1) */
kernel void batched_prod_scale_direct_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    uint vec = tgid.x;
    uint b = tgid.y;
    if ((int)vec >= op.vecs || (int)b >= p.batch_count) return;
    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;

    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    scan_batch_row<256>(row_ptr, op, tid, cur_peak, cur_sum);
    threadgroup int sg_peaks[32];
    threadgroup float sg_sums[32];
    float total;
    int global_peak = fast_scale_reduce_row(cur_peak, cur_sum, simd_id, simd_lane, simd_groups,
                                            tid == 0u, sg_peaks, sg_sums, total);
    if (tid == 0u) {
        shifts_out[(size_t)b * op.vecs + vec] = batch_shift<false>(global_peak, total, p, status_flag);
    }
}

/* Stage 1 (Direct, K <= 2048): 1 SIMD group (32 threads) per row, 4 rows/TG,
 * ZERO threadgroup_barriers, ZERO shared memory, 16B uint4 loads when aligned.
 * Grid: (ceil(vecs/4), B, 1), TG: (32, 4, 1) */
kernel void batched_prod_scale_direct_simd_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint vec = tgid.x * 4u + tid.y;
    const uint b = tgid.y;
    if ((int)vec >= op.vecs || (int)b >= p.batch_count) return;
    const uint lane = tid.x;
    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;

    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    scan_batch_row<32>(row_ptr, op, lane, cur_peak, cur_sum);
    int global_peak = simd_max(cur_peak);
    float total = batch_simd_norm(cur_peak, cur_sum, global_peak);
    if (lane == 0u) {
        shifts_out[(size_t)b * op.vecs + vec] = batch_shift<false>(global_peak, total, p, status_flag);
    }
}

template <uint Lanes>
inline void scan_batch_column(device const uint2 *mat, constant ozaki_batched_op_desc_t &op,
                              uint col, uint k_lane, thread int &cur_peak, thread float &cur_sum)
{
    const size_t ld_s = (size_t)op.ld;
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    uint k = k_lane;
    const uint k_lim = (uint)op.k_len;
    for (; k + Lanes < k_lim; k += 2u * Lanes) {
        fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)col], max_u, sum0, extreme);
        fast_accum_branchless(mat[(size_t)(k + Lanes) * ld_s + (size_t)col], max_u, sum1, extreme);
    }
    if (k < k_lim) {
        fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)col], max_u, sum0, extreme);
    }
    if (extreme != 0u) {
        for (uint ke = k_lane; ke < k_lim; ke += Lanes) {
            fast_scale_accum(mat[(size_t)ke * ld_s + (size_t)col], cur_peak, cur_sum);
        }
    } else if (max_u != 0u) {
        cur_peak = (int)(max_u >> 20) - 1023;
        cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
    }
}

// Merge two sums of squares in the exponent of their largest element.
// Keep the same 50-bit cutoff and reduction order for standalone and fused scans.
inline float batch_merge_norm(int a, float x, int b, float y, int peak)
{
    if (peak == zero_exponent || peak > 1023) return 0.0f;
    float sa = (a != zero_exponent && a - peak >= -50) ? ldexp(x, 2 * (a - peak)) : 0.0f;
    float sb = (b != zero_exponent && b - peak >= -50) ? ldexp(y, 2 * (b - peak)) : 0.0f;
    return sa + sb;
}

// Each threadgroup owns 16 columns. After the barriers, the first SIMD
// group holds two partials per column. Only the first 16 lanes publish.
template <uint Threads>
inline void reduce_batch_columns(uint tid, threadgroup int (&peaks)[Threads],
                                 threadgroup float (&sums)[Threads], thread int &peak, thread float &sum)
{
    peaks[tid] = peak;
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = Threads / 2u; off >= 32u; off >>= 1) {
        if (tid < off) {
            int a = peaks[tid], b = peaks[tid + off];
            float x = sums[tid], y = sums[tid + off];
            int largest = max(a, b);
            peaks[tid] = largest;
            sums[tid] = batch_merge_norm(a, x, b, y, largest);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u) {
        int a = peaks[tid];
        float x = sums[tid];
        int b = simd_shuffle_down(a, 16u);
        float y = simd_shuffle_down(x, 16u);
        if (tid < 16u) {
            peak = max(a, b);
            sum = batch_merge_norm(a, x, b, y, peak);
        }
    }
}

template <uint Threads>
inline void batched_scale_trans(
    device const uint2 *X, device int32_t *shifts_out, device atomic_uint *status_flag,
    constant ozaki_batched_prod_params_t &p, constant ozaki_batched_op_desc_t &op,
    uint2 tgid, uint tid, threadgroup int (&tg_peaks)[Threads], threadgroup float (&tg_sums)[Threads])
{
    constexpr uint lanes = Threads / 16u;
    uint col_local = tid & 15u;
    uint k_lane = tid >> 4;
    uint col = tgid.x * 16u + col_local;
    uint b = tgid.y;
    if ((int)b >= p.batch_count) return;
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;

    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    if ((int)col < op.vecs) {
        scan_batch_column<lanes>(mat, op, col, k_lane, cur_peak, cur_sum);
    }
    reduce_batch_columns<Threads>(tid, tg_peaks, tg_sums, cur_peak, cur_sum);
    if (tid < 16u && (int)col < op.vecs) {
        shifts_out[(size_t)b * op.vecs + col] = batch_shift<true>(cur_peak, cur_sum, p, status_flag);
    }
}


/* Stage 1 (Transposed, K > 256): 16 cols x 16 k_lanes (256 threads), 2x unrolled MLP +
 * simd_shuffle_down on final off=16 step (3 barriers instead of 4).
 * Grid: (ceil(vecs/16), B, 1), TG: (256, 1, 1) */
kernel void batched_prod_scale_trans_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup int peaks[256];
    threadgroup float sums[256];
    batched_scale_trans<256>(X, shifts_out, status_flag, p, op, tgid, tid, peaks, sums);
}

/* Stage 1 (Transposed, K <= 256): 16 cols x 8 k_lanes (128 threads), 1 KB shared mem,
 * only 2 barriers + simd_shuffle_down (2x TG occupancy for small K).
 * Grid: (ceil(vecs/16), B, 1), TG: (128, 1, 1) */
kernel void batched_prod_scale_trans_128_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup int peaks[128];
    threadgroup float sums[128];
    batched_scale_trans<128>(X, shifts_out, status_flag, p, op, tgid, tid, peaks, sums);
}

/* Stage 1c: Vectorized 128-col coalesced finiteness check across [batch_count, rows, cols].
 * Grid: (ceil(cols/128), ceil(rows/4), batch_count), TG: (32, 4, 1) */
kernel void batched_prod_check_finite_u2(
    device const uint2 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_batched_finite_desc_t &d [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint b = tgid.z;
    if (b >= d.batch_count) return;
    uint row = tgid.y * 4u + tid.y;
    uint blk_col = tgid.x * 128u;
    bool bad = false;
    if (row < d.rows) {
        device const uint2 *row_ptr = values + (size_t)b * (size_t)d.batch_stride + (size_t)row * (size_t)d.ld;
        uint c0 = blk_col + tid.x;
        if (blk_col + 127u < d.cols) {
            uint2 b0 = row_ptr[c0 + 0u];
            uint2 b1 = row_ptr[c0 + 32u];
            uint2 b2 = row_ptr[c0 + 64u];
            uint2 b3 = row_ptr[c0 + 96u];
            bad = (((b0.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b1.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b2.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b3.y & 0x7FF00000u) == 0x7FF00000u));
        } else {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint c = c0 + (k << 5);
                if (c < d.cols) {
                    uint2 bv = row_ptr[c];
                    bad |= ((bv.y & 0x7FF00000u) == 0x7FF00000u);
                }
            }
        }
    }
    if (simd_any(bad)) {
        if (simd_is_first()) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
    }
}

inline int8_t batch_odd(EncElem x, bool sign, int t) {
    return encode_one_mod_fast_odd(x.u_hi, x.u_lo, sign, kStdMi24[t], kStdInv24[t],
                                   kStdR48_24[t], kStdR32_24[t], kStdR16_24[t], kStdHc24[t]);
}

// Emit four K-elements across the standard residue planes.
inline void emit_real_quad_prod(
    EncElem e0, EncElem e1, EncElem e2, EncElem e3,
    int s, device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if ((e0.flags & e1.flags & e2.flags & e3.flags & ENC_FLAG_ZERO) != 0u) {
        for (int t = 0; t < s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        return;
    }
    const uint any_shift = (e0.flags | e1.flags | e2.flags | e3.flags) & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO);
    if (any_shift == 0u) {
        const bool s0 = (e0.flags & ENC_FLAG_SIGN) != 0u;
        const bool s1 = (e1.flags & ENC_FLAG_SIGN) != 0u;
        const bool s2 = (e2.flags & ENC_FLAG_SIGN) != 0u;
        const bool s3 = (e3.flags & ENC_FLAG_SIGN) != 0u;
        out_c4[dst_c4] = char4(
            (int8_t)(s0 ? (0u - e0.u_lo) : e0.u_lo),
            (int8_t)(s1 ? (0u - e1.u_lo) : e1.u_lo),
            (int8_t)(s2 ? (0u - e2.u_lo) : e2.u_lo),
            (int8_t)(s3 ? (0u - e3.u_lo) : e3.u_lo));
        if (s == 16) {
            #pragma unroll
            for (int t = 1; t < 16; ++t) {
                out_c4[size_t(t) * plane_stride_c4 + dst_c4] = char4(
                    batch_odd(e0, s0, t), batch_odd(e1, s1, t), batch_odd(e2, s2, t), batch_odd(e3, s3, t));
            }
        } else if (s == 14) {
            #pragma unroll
            for (int t = 1; t < 14; ++t) {
                out_c4[size_t(t) * plane_stride_c4 + dst_c4] = char4(
                    batch_odd(e0, s0, t), batch_odd(e1, s1, t), batch_odd(e2, s2, t), batch_odd(e3, s3, t));
            }
        } else {
            for (int t = 1; t < s; ++t) {
                out_c4[size_t(t) * plane_stride_c4 + dst_c4] = char4(
                    batch_odd(e0, s0, t), batch_odd(e1, s1, t), batch_odd(e2, s2, t), batch_odd(e3, s3, t));
            }
        }
        return;
    }
    out_c4[dst_c4] = char4(encode_one_mod256(e0), encode_one_mod256(e1),
                               encode_one_mod256(e2), encode_one_mod256(e3));
    for (int t = 1; t < s; ++t) {
        uint m = (uint)kStdMi24[t];
        uint recip = mod_reciprocal.value[m];
        out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
            center_mod_u8(mod_general_u32(e0, m, recip, kStdR48_24[t], kStdR32_24[t], kStdR16_24[t]), m),
            center_mod_u8(mod_general_u32(e1, m, recip, kStdR48_24[t], kStdR32_24[t], kStdR16_24[t]), m),
            center_mod_u8(mod_general_u32(e2, m, recip, kStdR48_24[t], kStdR32_24[t], kStdR16_24[t]), m),
            center_mod_u8(mod_general_u32(e3, m, recip, kStdR48_24[t], kStdR32_24[t], kStdR16_24[t]), m));
    }
}

inline bool fused_batch_row_shift(int cur_peak, float cur_sum, uint lane,
                                  constant ozaki_batched_prod_params_t &p,
                                  device atomic_uint *status_flag, device int32_t *dst, thread int &sh)
{
    int peak = simd_max(cur_peak);
    float total = batch_simd_norm(cur_peak, cur_sum, peak);
    uint ok = 1u;
    sh = 0;
    if (lane == 0u) {
        sh = batch_shift<false>(peak, total, p, status_flag);
        *dst = sh;
        ok = (peak <= 1023 && sh != kAmbiguousShift) ? 1u : 0u;
    }
    sh = simd_broadcast_first(sh);
    return simd_broadcast_first(ok) != 0u;
}

/* Stage 1+2 Fused (Direct, K <= 2048): Single-pass scale + encode, 1 SIMD group per row,
 * ZERO barriers, ZERO shared mem. For K <= 128, keeps entire row in registers (zero L1 re-read!);
 * for 128 < K <= 2048, Pass 2 encodes straight from hot 128 KB L1D cache with 128B writes.
 * Grid: (ceil(vecs_pad/4), B, 1), TG: (32, 4, 1) */
kernel void batched_prod_fused_se_direct_simd_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const int vec = (int)(tgid.x * 4u + tid.y);
    const int b = (int)tgid.y;
    if (vec >= op.vecs_pad || b >= p.batch_count) return;
    const uint lane = tid.x;
    const int k_pad4 = op.k_pad >> 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;
    const size_t row_dst_c4 = (size_t)vec * (size_t)k_pad4;

    if (vec >= op.vecs) {
        for (int k4 = (int)lane; k4 < k_pad4; k4 += 32) {
            const size_t dst = row_dst_c4 + (size_t)k4;
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst] = char4(0);
        }
        return;
    }

    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;
    const bool u4_ok = (op.flags & 1u) != 0u;

    /* Register-resident fast path for K <= 128 (k_pad4 <= 32): single load per element! */
    if (op.k_pad <= 128) {
        const int k0 = (int)(lane << 2);
        uint2 v0 = uint2(0u), v1 = uint2(0u), v2 = uint2(0u), v3 = uint2(0u);
        if (k0 + 3 < op.k_len) {
            if (u4_ok) {
                device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
                uint4 q01 = row_u4[lane << 1];
                uint4 q23 = row_u4[(lane << 1) + 1u];
                v0 = q01.xy; v1 = q01.zw; v2 = q23.xy; v3 = q23.zw;
            } else {
                v0 = row_ptr[k0 + 0]; v1 = row_ptr[k0 + 1];
                v2 = row_ptr[k0 + 2]; v3 = row_ptr[k0 + 3];
            }
        } else if (k0 < op.k_len) {
            v0 = row_ptr[k0];
            v1 = (k0 + 1 < op.k_len) ? row_ptr[k0 + 1] : uint2(0u);
            v2 = (k0 + 2 < op.k_len) ? row_ptr[k0 + 2] : uint2(0u);
        }

        int cur_peak = zero_exponent;
        float cur_sum = 0.0f;
        uint max_u = 0u, extreme = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        fast_accum_branchless(v0, max_u, sum0, extreme);
        fast_accum_branchless(v1, max_u, sum1, extreme);
        fast_accum_branchless(v2, max_u, sum0, extreme);
        fast_accum_branchless(v3, max_u, sum1, extreme);
        if (extreme != 0u) {
            fast_scale_accum(v0, cur_peak, cur_sum);
            fast_scale_accum(v1, cur_peak, cur_sum);
            fast_scale_accum(v2, cur_peak, cur_sum);
            fast_scale_accum(v3, cur_peak, cur_sum);
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }

        int sh;
        if (!fused_batch_row_shift(cur_peak, cur_sum, lane, p, status_flag,
                                   shifts_out + (size_t)b * op.vecs + vec, sh) || (int)lane >= k_pad4) return;
        const size_t dst = row_dst_c4 + (size_t)lane;
        if (k0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst] = char4(0);
            return;
        }
        emit_real_quad_prod(prep_encode_u2(v0, sh), prep_encode_u2(v1, sh),
                            prep_encode_u2(v2, sh), prep_encode_u2(v3, sh),
                            p.s, out_c4, plane_stride_c4, dst);
        return;
    }

    /* L1-hot two-pass path for 128 < K <= 2048 (ZERO barriers!) */
    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    scan_batch_row<32>(row_ptr, op, lane, cur_peak, cur_sum);
    int sh;
    if (!fused_batch_row_shift(cur_peak, cur_sum, lane, p, status_flag,
                               shifts_out + (size_t)b * op.vecs + vec, sh)) return;

    device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
    for (int k4 = (int)lane; k4 < k_pad4; k4 += 32) {
        const size_t dst = row_dst_c4 + (size_t)k4;
        const int k0 = k4 << 2;
        if (k0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst] = char4(0);
            continue;
        }
        uint2 v0, v1, v2, v3;
        if (k0 + 3 < op.k_len) {
            if (u4_ok) {
                uint4 q01 = row_u4[k4 << 1];
                uint4 q23 = row_u4[(k4 << 1) + 1];
                v0 = q01.xy; v1 = q01.zw; v2 = q23.xy; v3 = q23.zw;
            } else {
                v0 = row_ptr[k0 + 0]; v1 = row_ptr[k0 + 1];
                v2 = row_ptr[k0 + 2]; v3 = row_ptr[k0 + 3];
            }
        } else {
            v0 = row_ptr[k0];
            v1 = (k0 + 1 < op.k_len) ? row_ptr[k0 + 1] : uint2(0u);
            v2 = (k0 + 2 < op.k_len) ? row_ptr[k0 + 2] : uint2(0u);
            v3 = uint2(0u);
        }
        emit_real_quad_prod(prep_encode_u2(v0, sh), prep_encode_u2(v1, sh),
                            prep_encode_u2(v2, sh), prep_encode_u2(v3, sh),
                            p.s, out_c4, plane_stride_c4, dst);
    }
}

inline void publish_batch_columns(
    int peak, float sum, uint tid, uint3 tgid,
    constant ozaki_batched_prod_params_t &p, constant ozaki_batched_op_desc_t &op,
    device atomic_uint *status_flag, device int32_t *shifts_out,
    threadgroup int (&sh_tile)[16], threadgroup uint (&ok_tile)[16])
{
    if (tid < 16u) {
        int col = (int)(tgid.y * 16u + tid);
        if (col < op.vecs) {
            int sh = batch_shift<true>(peak, sum, p, status_flag);
            shifts_out[(size_t)tgid.z * op.vecs + col] = sh;
            sh_tile[tid] = sh;
            ok_tile[tid] = (peak <= 1023 && sh != kAmbiguousShift) ? 1u : 0u;
        } else {
            sh_tile[tid] = 0;
            ok_tile[tid] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Swizzled 128-wide transposed tile. The multi-tile caller must return all
// lanes to its barrier, including lanes outside the last padded column.
template <bool Fused>
inline void encode_batch_tile(
    threadgroup uint2 (&tile)[4][16][32], threadgroup int (&sh_tile)[16],
    threadgroup const uint *ok_tile, device char4 *out_c4, int c4,
    constant ozaki_batched_prod_params_t &p, constant ozaki_batched_op_desc_t &op,
    uint3 tgid, uint3 tid)
{
    const int k_pad4 = op.k_pad >> 2;
    if (c4 >= k_pad4) return;
    const int col0 = c4 << 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    #pragma clang loop unroll(disable)
    for (uint v_pass = 0u; v_pass < 2u; ++v_pass) {
        const uint v_loc = tid.y + v_pass * 8u;
        const int v_idx = (int)(tgid.y * 16u + v_loc);
        if (v_idx >= op.vecs_pad) continue;
        const size_t dst_c4 = (size_t)v_idx * (size_t)k_pad4 + (size_t)c4;
        if (v_idx >= op.vecs || col0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
            continue;
        }
        if constexpr (Fused) {
            if (ok_tile[v_loc] == 0u) continue;
        }
        const int sh = sh_tile[v_loc];
        const uint sw_col = tid.x ^ v_loc;
        emit_real_quad_prod(
            prep_encode_u2(tile[0][v_loc][sw_col], sh),
            (col0 + 1 < op.k_len) ? prep_encode_u2(tile[1][v_loc][sw_col], sh) : EncElem{0u, 0u, ENC_FLAG_ZERO, 0},
            (col0 + 2 < op.k_len) ? prep_encode_u2(tile[2][v_loc][sw_col], sh) : EncElem{0u, 0u, ENC_FLAG_ZERO, 0},
            (col0 + 3 < op.k_len) ? prep_encode_u2(tile[3][v_loc][sw_col], sh) : EncElem{0u, 0u, ENC_FLAG_ZERO, 0},
            p.s, out_c4, plane_stride_c4, dst_c4);
    }
}

/* Stage 1+2 Fused (Transposed, K <= 128): Single-pass load into 16KB XOR-swizzled tile,
 * simultaneous scale + 128B full-cache-line coalesced transposed encode (ZERO L1 re-read!).
 * Grid: (1, ceil(vecs_pad/16), B), TG: (32, 8, 1) */
kernel void batched_prod_fused_se_trans_128_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    threadgroup int tg_peaks[256];
    threadgroup float tg_sums[256];
    threadgroup int sh_tile[16];
    threadgroup uint ok_tile[16];

    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;
    const uint tid_lin = tid.y * 32u + tid.x;
    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4); /* == tid_lin >> 4 */
    const int load_v  = (int)(tgid.y * 16u + v_load);
    const bool v_ok   = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint lk = step * 16u + k_sub;
        const uint k4 = lk >> 2;
        uint2 v = (v_ok && (int)lk < op.k_len)
            ? mat[(size_t)lk * ld_s + (size_t)load_v] : uint2(0u, 0u);
        tile[lk & 3u][v_load][k4 ^ v_load] = v;
        if (v_ok && (int)lk < op.k_len) {
            if ((step & 1u) == 0u) fast_accum_branchless(v, max_u, sum0, extreme);
            else                   fast_accum_branchless(v, max_u, sum1, extreme);
        }
    }
    if (v_ok) {
        if (extreme != 0u) {
            #pragma unroll
            for (uint step = 0u; step < 8u; ++step) {
                const uint lk = step * 16u + k_sub;
                if ((int)lk < op.k_len) {
                    uint2 v = tile[lk & 3u][v_load][(lk >> 2) ^ v_load];
                    fast_scale_accum(v, cur_peak, cur_sum);
                }
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    }

    reduce_batch_columns<256>(tid_lin, tg_peaks, tg_sums, cur_peak, cur_sum);
    publish_batch_columns(cur_peak, cur_sum, tid_lin, tgid, p, op, status_flag,
                          shifts_out, sh_tile, ok_tile);

    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * p.s * plane_stride_c4;
    encode_batch_tile<true>(tile, sh_tile, ok_tile, out_c4, (int)tid.x, p, op, tgid, tid);
}

/* Stage 1+2 Fused (Transposed, 128 < K <= 512): L1-hot scale + tiled 128B coalesced encode.
 * Grid: (1, ceil(vecs_pad/16), B), TG: (32, 8, 1) */
kernel void batched_prod_fused_se_trans_multi_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    threadgroup int tg_peaks[256];
    threadgroup float tg_sums[256];
    threadgroup int sh_tile[16];
    threadgroup uint ok_tile[16];

    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;
    const uint tid_lin = tid.y * 32u + tid.x;
    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const int load_v  = (int)(tgid.y * 16u + v_load);
    const bool v_ok   = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    if (v_ok) {
        scan_batch_column<16>(mat, op, (uint)load_v, k_sub, cur_peak, cur_sum);
    }
    reduce_batch_columns<256>(tid_lin, tg_peaks, tg_sums, cur_peak, cur_sum);
    publish_batch_columns(cur_peak, cur_sum, tid_lin, tgid, p, op, status_flag,
                          shifts_out, sh_tile, ok_tile);

    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * p.s * plane_stride_c4;
    for (int k_blk = 0; k_blk < op.k_pad; k_blk += 128) {
        #pragma unroll
        for (uint step = 0u; step < 8u; ++step) {
            const uint lk = step * 16u + k_sub;
            const int gk = k_blk + (int)lk;
            const uint k4 = lk >> 2;
            tile[lk & 3u][v_load][k4 ^ v_load] = (v_ok && gk < op.k_len)
                ? mat[(size_t)gk * ld_s + (size_t)load_v] : uint2(0u, 0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int c4 = (k_blk >> 2) + (int)tid.x;
        encode_batch_tile<true>(tile, sh_tile, ok_tile, out_c4, c4, p, op, tgid, tid);
        if (k_blk + 128 < op.k_pad) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* Stage 2 (Direct): Encode K-contiguous operand [B, vecs, K] -> [B*s, vecs_pad, K_pad].
 * Uses 16B uint4 loads when aligned + 128B full-cache-line writes (TG=(32,4,1)).
 * Threads: (K_pad/4, vecs_pad, B) */
kernel void batched_prod_encode_direct(
    device const uint2 *X [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    int k4 = (int)gid.x;
    int vec = (int)gid.y;
    int b = (int)gid.z;
    int k_pad4 = op.k_pad >> 2;
    if (k4 >= k_pad4 || vec >= op.vecs_pad || b >= p.batch_count) return;

    size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    size_t dst_c4 = (size_t)vec * (size_t)k_pad4 + (size_t)k4;
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    int k0 = k4 << 2;
    if (vec >= op.vecs || k0 >= op.k_len) {
        for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        return;
    }

    int sh = shifts[(size_t)b * (size_t)op.vecs + (size_t)vec];
    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;
    uint2 v0, v1, v2, v3;
    if (k0 + 3 < op.k_len) {
        if ((op.flags & 1u) != 0u) {
            device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
            uint4 q01 = row_u4[k4 << 1];
            uint4 q23 = row_u4[(k4 << 1) + 1];
            v0 = q01.xy; v1 = q01.zw; v2 = q23.xy; v3 = q23.zw;
        } else {
            v0 = row_ptr[k0 + 0]; v1 = row_ptr[k0 + 1];
            v2 = row_ptr[k0 + 2]; v3 = row_ptr[k0 + 3];
        }
    } else {
        v0 = row_ptr[k0];
        v1 = (k0 + 1 < op.k_len) ? row_ptr[k0 + 1] : uint2(0u);
        v2 = (k0 + 2 < op.k_len) ? row_ptr[k0 + 2] : uint2(0u);
        v3 = uint2(0u);
    }
    emit_real_quad_prod(prep_encode_u2(v0, sh), prep_encode_u2(v1, sh), prep_encode_u2(v2, sh), prep_encode_u2(v3, sh),
                        p.s, out_c4, plane_stride_c4, dst_c4);
}

/* Stage 2 (Transposed 128B): 128B full-cache-line read AND 128B full-cache-line write
 * transposed encoder (0 bank conflicts via XOR-swizzled 16KB tile[4][16][32]).
 * Grid: (ceil(K_pad/128), ceil(vecs_pad/16), B), TG: (32, 8, 1) */
kernel void batched_prod_encode_trans_128(
    device const uint2 *X [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    if (status_flag[0] != 0u) return;
    threadgroup uint2 tile[4][16][32];
    threadgroup int sh_tile[16];
    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;

    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const int load_v  = (int)(tgid.y * 16u + v_load);
    const bool v_ok   = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint lk = step * 16u + k_sub;
        const int gk = (int)(tgid.x * 128u + lk);
        const uint k4 = lk >> 2;
        tile[lk & 3u][v_load][k4 ^ v_load] = (v_ok && gk < op.k_len)
            ? mat[(size_t)gk * ld_s + (size_t)load_v] : uint2(0u, 0u);
    }
    if (tid.y == 0u && tid.x < 16u) {
        sh_tile[tid.x] = v_ok ? shifts[(size_t)b * (size_t)op.vecs + (size_t)load_v] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c4 = (int)(tgid.x * 32u + tid.x);
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * p.s * plane_stride_c4;
    encode_batch_tile<false>(tile, sh_tile, nullptr, out_c4, c4, p, op, tgid, tid);
}

/* Stage 2 (Transposed 64B, K_pad <= 64): 128B coalesced read + 64B coalesced write
 * (0 bank conflicts via tile[4][16][17]).
 * Grid: (ceil(K_pad/64), ceil(vecs_pad/16), B), TG: (16, 16, 1) */
kernel void batched_prod_encode_trans_64(
    device const uint2 *X [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    if (status_flag[0] != 0u) return;
    threadgroup uint2 tile[4][16][17];
    threadgroup int sh_tile[16];
    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;

    const int load_v = (int)(tgid.y * 16u + tid.x);
    const bool v_ok = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        const uint lk = tid.y + step * 16u;
        const int gk = (int)(tgid.x * 64u + lk);
        tile[lk & 3u][tid.x][lk >> 2] = (v_ok && gk < op.k_len)
            ? mat[(size_t)gk * ld_s + (size_t)load_v] : uint2(0u, 0u);
    }
    if (tid.y == 0u) {
        sh_tile[tid.x] = v_ok ? shifts[(size_t)b * (size_t)op.vecs + (size_t)load_v] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k_pad4 = op.k_pad >> 2;
    const int c4 = (int)(tgid.x * 16u + tid.x);
    const int v_idx = (int)(tgid.y * 16u + tid.y);
    if (v_idx >= op.vecs_pad || c4 >= k_pad4) return;
    const int col0 = c4 << 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    const size_t dst_c4 = (size_t)v_idx * (size_t)k_pad4 + (size_t)c4;
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    if (v_idx >= op.vecs || col0 >= op.k_len) {
        for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        return;
    }
    const int sh = sh_tile[tid.y];
    emit_real_quad_prod(
        prep_encode_u2(tile[0][tid.y][tid.x], sh),
        (col0 + 1 < op.k_len) ? prep_encode_u2(tile[1][tid.y][tid.x], sh) : EncElem{0u, 0u, ENC_FLAG_ZERO, 0},
        (col0 + 2 < op.k_len) ? prep_encode_u2(tile[2][tid.y][tid.x], sh) : EncElem{0u, 0u, ENC_FLAG_ZERO, 0},
        (col0 + 3 < op.k_len) ? prep_encode_u2(tile[3][tid.y][tid.x], sh) : EncElem{0u, 0u, ENC_FLAG_ZERO, 0},
        p.s, out_c4, plane_stride_c4, dst_c4);
}

/* Stage 3: Production Batched MPP INT8 GEMM (tgid.z = b * s + t).
 * Supports both default (64x64/2sg on Apple10) and 32x32/1sg micro-tile specialization,
 * cache-set-staggered plane strides, and zero-mulhi FP32-rint mod reduction for K <= 1024
 * (exhaustively verified 0 mismatches across all 17 odd moduli in kStdMi24[1..17]). */
template <int SM, int SN, int NSG, bool Aligned>
inline void batched_prod_gemm_mod_u8_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    device const uint32_t *status_flag,
    constant ozaki_batched_prod_params_t &p,
    uint3 tgid)
{
    if (status_flag[0] != 0u) return;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N_pad / SN, p.M_pad / SM, p.swizzle_log2);
    const size_t a_off = (size_t)tgid.z * (size_t)p.a_plane_stride;
    const size_t b_off = (size_t)tgid.z * (size_t)p.b_plane_stride;
    const size_t c_off = (size_t)tgid.z * (size_t)p.c_plane_stride;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint t = tgid.z % (uint)p.s;
    const uint m_val = (uint)kStdMi24[t];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int r_idx = base_row + idx[1];
                int c_idx = base_col + idx[0];
                if (Aligned || (r_idx < p.M && c_idx < p.N)) {
                    C_rem[c_off + (size_t)r_idx * (size_t)p.N + (size_t)c_idx] =
                        (uint8_t)(as_type<uint>(cT[i]) & 255u);
                }
            }
        }
    } else if (p.K <= 1024) {
        const int m_i = kStdMi24[t];
        const float inv_m = kStdInv24[t];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int r_idx = base_row + idx[1];
                int c_idx = base_col + idx[0];
                if (Aligned || (r_idx < p.M && c_idx < p.N)) {
                    int x = cT[i];
                    int q = (int)rint(float(x) * inv_m);
                    int r = x - q * m_i;
                    r += (r < 0) ? m_i : 0;
                    C_rem[c_off + (size_t)r_idx * (size_t)p.N + (size_t)c_idx] = (uint8_t)r;
                }
            }
        }
    } else {
        const uint recip = mod_reciprocal.value[m_val];
        const uint bias = mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int r_idx = base_row + idx[1];
                int c_idx = base_col + idx[0];
                if (Aligned || (r_idx < p.M && c_idx < p.N)) {
                    uint r = reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                    r = (r >= bias) ? (r - bias) : (r + m_val - bias);
                    C_rem[c_off + (size_t)r_idx * (size_t)p.N + (size_t)c_idx] = (uint8_t)r;
                }
            }
        }
    }
}

kernel void batched_prod_gemm_mod_u8_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<OZAKI_TILE_SM, OZAKI_TILE_SN, OZAKI_TILE_NSG, true>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

kernel void batched_prod_gemm_mod_u8_general(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<OZAKI_TILE_SM, OZAKI_TILE_SN, OZAKI_TILE_NSG, false>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

kernel void batched_prod_gemm_mod_u8_aligned_32x32(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<32, 32, 1, true>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

kernel void batched_prod_gemm_mod_u8_general_32x32(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<32, 32, 1, false>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

/* ============================================================================
 * Stage 4 Helpers: Bit-Exact Soft-FP64 Epilogue & Multi-Word RNE (Zero double!)
 * ============================================================================ */

inline void bp_store_vec4_fast(
    device uint2 *C_out, size_t c_base, uint32_t c_vec4_aligned,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3)
{
    if (c_vec4_aligned != 0u) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t o4 = c_base >> 1;
        C_out4[o4 + 0u] = uint4(r0.x, r0.y, r1.x, r1.y);
        C_out4[o4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
    } else {
        C_out[c_base + 0u] = r0;
        C_out[c_base + 1u] = r1;
        C_out[c_base + 2u] = r2;
        C_out[c_base + 3u] = r3;
    }
}

inline uint2 bp_pack_fast(int sign, int sc, uint w0, uint w1, uint w2, uint w3, uint w4) {
    // Select the significand window before rounding. This keeps the full RNE
    // path out of each highest-word branch in the four-output kernel.
    int top;
    uint hi, mid, lo, tail;
    if (w4)      { top = 4; hi = w4; mid = w3; lo = w2; tail = w1 | w0; }
    else if (w3) { top = 3; hi = w3; mid = w2; lo = w1; tail = w0; }
    else if (w2) { top = 2; hi = w2; mid = w1; lo = w0; tail = 0u; }
    else if (w1) { top = 1; hi = w1; mid = w0; lo = 0u; tail = 0u; }
    else if (w0) { top = 0; hi = w0; mid = 0u; lo = 0u; tail = 0u; }
    else return uint2(0u);
    return round_crt_words(sign, top, hi, mid, lo, tail, clamp_f64_scale((int64_t)sc));
}

template <typename Tables, int Lane>
inline uint2 bp_finish_fast(thread const uint4 (&partial)[Tables::limbs], float approx, int sc) {
    auto magnitude = crt_reduce<Tables, Lane>(partial, approx);
    return bp_pack_fast(magnitude.sign, sc, crt_word<0>(magnitude), crt_word<1>(magnitude),
                        crt_word<2>(magnitude), crt_word<3>(magnitude), crt_word<4>(magnitude));
}

// Keep the four output words in scalar registers for the eight-limb identity CRT.
template <typename Tables>
inline uint2 bp_finish_fast_8(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7,
                              float approx, int scale) {
    int q = int(floor(approx + 0.5f));
    int carry = 0;
    const uint a0 = crt_digit<Tables, 0>(p0, q, carry);
    const uint a1 = crt_digit<Tables, 1>(p1, q, carry);
    const uint a2 = crt_digit<Tables, 2>(p2, q, carry);
    const uint a3 = crt_digit<Tables, 3>(p3, q, carry);
    const uint a4 = crt_digit<Tables, 4>(p4, q, carry);
    const uint a5 = crt_digit<Tables, 5>(p5, q, carry);
    const uint a6 = crt_digit<Tables, 6>(p6, q, carry);
    const uint a7 = crt_digit<Tables, 7>(p7, q, carry);
    uint w0 = a0 | (a1 << 16), w1 = a2 | (a3 << 16);
    uint w2 = a4 | (a5 << 16), w3 = a6 | (a7 << 16);
    int sign = carry < 0;
    if (sign) {
        const uint64_t n0 = uint64_t(~w0) + 1ULL;
        const uint64_t n1 = uint64_t(~w1) + (n0 >> 32);
        const uint64_t n2 = uint64_t(~w2) + (n1 >> 32);
        w0 = uint(n0);
        w1 = uint(n1);
        w2 = uint(n2);
        w3 = (~w3) + uint(n2 >> 32);
    }
    const uint h0 = Tables::template half_word<0>(), h1 = Tables::template half_word<1>();
    const uint h2 = Tables::template half_word<2>(), h3 = Tables::template half_word<3>();
    const bool exceeds_half = (w3 != h3) ? w3 > h3 : (w2 != h2) ? w2 > h2 : (w1 != h1) ? w1 > h1 : w0 > h0;
    if (exceeds_half) {
        const uint64_t s0 = uint64_t(Tables::template modulus_word<0>()) - w0;
        const uint64_t s1 = uint64_t(Tables::template modulus_word<1>()) - w1 - (s0 >> 63);
        const uint64_t s2 = uint64_t(Tables::template modulus_word<2>()) - w2 - (s1 >> 63);
        const uint64_t s3 = uint64_t(Tables::template modulus_word<3>()) - w3 - (s2 >> 63);
        w0 = uint(s0);
        w1 = uint(s1);
        w2 = uint(s2);
        w3 = uint(s3);
        sign ^= 1;
    }
    return bp_pack_fast(sign, scale, w0, w1, w2, w3, 0u);
}

template <typename Tables>
inline uint2 bp_finish_epilogue(thread const uint (&partial)[Tables::limbs], float approx, int sc,
                                constant ozaki_mtl_crt_epilogue_t &ep) {
    auto magnitude = crt_reduce<Tables, 0>(partial, approx);
    if constexpr (CrtMagnitude<Tables::limbs>::word_count <= 4) {
        return u32x4_mul_alpha_to_f64_rne_u2(magnitude.sign, crt_word<0>(magnitude),
            crt_word<1>(magnitude), crt_word<2>(magnitude), crt_word<3>(magnitude), sc, ep);
    } else {
        return u32x5_mul_alpha_to_f64_rne_u2(magnitude.sign, crt_word<0>(magnitude),
            crt_word<1>(magnitude), crt_word<2>(magnitude), crt_word<3>(magnitude), crt_word<4>(magnitude), sc, ep);
    }
}

// Stage 4a: fast vec4 output for alpha=1, beta=0 and N divisible by four.
template <typename Tables>
inline void bp_crt_vec4(device const uint8_t *C_rem, device const int32_t *mu_A,
                        device const int32_t *nu_B, device uint2 *C_out,
                        device const uint32_t *status_flag, constant ozaki_batched_prod_params_t &p,
                        uint3 gid) {
    if (status_flag[0] != 0u) return;
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2;
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return;
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem);
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B);
    size_t ps4 = (size_t)(p.c_plane_stride >> 2);
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    size_t bp = (size_t)b * (size_t)Tables::moduli;
    uint2 r0, r1, r2, r3;
    if constexpr (Tables::limbs == 8) {
        size_t rem_idx = bp * ps4 + idx4;
        uint4 p0(0u), p1(0u), p2(0u), p3(0u), p4(0u), p5(0u), p6(0u), p7(0u);
        float4 approx(0.0f);
        #pragma unroll
        for (int t = 0; t < Tables::moduli; ++t) {
            const uint4 res = uint4(C_rem4[rem_idx]);
            rem_idx += ps4;
            p0 += res * Tables::template weight<0>(t);
            p1 += res * Tables::template weight<1>(t);
            p2 += res * Tables::template weight<2>(t);
            p3 += res * Tables::template weight<3>(t);
            p4 += res * Tables::template weight<4>(t);
            p5 += res * Tables::template weight<5>(t);
            p6 += res * Tables::template weight<6>(t);
            p7 += res * Tables::template weight<7>(t);
            approx = fma(float4(res), Tables::quotient_weight(t), approx);
        }
        const int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row];
        const int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4];
        r0 = bp_finish_fast_8<Tables>(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x,
                                     approx.x, -(mu + nu4.x));
        r1 = bp_finish_fast_8<Tables>(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y,
                                     approx.y, -(mu + nu4.y));
        r2 = bp_finish_fast_8<Tables>(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z,
                                     approx.z, -(mu + nu4.z));
        r3 = bp_finish_fast_8<Tables>(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w,
                                     approx.w, -(mu + nu4.w));
    } else {
        uint4 partial[Tables::limbs] = {};
        float4 approx(0.0f);
        crt_accumulate<Tables>(C_rem4 + bp * ps4, ps4, idx4, partial, approx);
        const int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row];
        const int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4];
        r0 = bp_finish_fast<Tables, 0>(partial, approx.x, -(mu + nu4.x));
        r1 = bp_finish_fast<Tables, 1>(partial, approx.y, -(mu + nu4.y));
        r2 = bp_finish_fast<Tables, 2>(partial, approx.z, -(mu + nu4.z));
        r3 = bp_finish_fast<Tables, 3>(partial, approx.w, -(mu + nu4.w));
    }
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2);
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3);
}

// Stage 4b: general epilogue for any alpha, beta and output width.
template <typename Tables>
inline void bp_crt_epilogue(device const uint8_t *C_rem, device const int32_t *mu_A,
                            device const int32_t *nu_B, device uint2 *C_out,
                            device const uint32_t *status_flag, constant ozaki_batched_prod_params_t &p,
                            constant ozaki_mtl_crt_epilogue_t &ep, uint3 gid) {
    if (status_flag[0] != 0u) return;
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z;
    if (col >= p.N || row >= p.M || b >= p.batch_count) return;
    size_t ps = (size_t)p.c_plane_stride;
    size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
    size_t bp = (size_t)b * (size_t)Tables::moduli;
    uint partial[Tables::limbs] = {};
    float approx = 0.0f;
    crt_accumulate<Tables>(C_rem + bp * ps, ps, idx, partial, approx);

    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]);
    uint2 pv = bp_finish_epilogue<Tables>(partial, approx, sc, ep);
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col;
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : apply_beta_u2(pv, C_out[c_idx], ep);
}

#define OZAKI_BP_CRT_KERNELS(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    bp_crt_vec4<CrtTables<S>>(C_rem, mu_A, nu_B, C_out, status_flag, p, gid); \
} \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    bp_crt_epilogue<CrtTables<S>>(C_rem, mu_A, nu_B, C_out, status_flag, p, ep, gid); \
}

OZAKI_BP_CRT_KERNELS(8)
OZAKI_BP_CRT_KERNELS(9)
OZAKI_BP_CRT_KERNELS(10)
OZAKI_BP_CRT_KERNELS(11)
OZAKI_BP_CRT_KERNELS(12)
OZAKI_BP_CRT_KERNELS(14)
OZAKI_BP_CRT_KERNELS(15)
OZAKI_BP_CRT_KERNELS(16)
OZAKI_BP_CRT_KERNELS(17)
OZAKI_BP_CRT_KERNELS(18)
#undef OZAKI_BP_CRT_KERNELS
