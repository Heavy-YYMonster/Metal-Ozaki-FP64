#ifndef OZAKI_FAST_SCALE_METAL_H
#define OZAKI_FAST_SCALE_METAL_H

constant int zero_exponent = -32768;

inline void fast_scale_accum(uint2 bits, thread int &cur_peak, thread float &cur_sum) {
    uint stored_exp = (bits.y >> 20) & 0x7FFu;
    if (stored_exp != 0u) {
        if (stored_exp == 0x7FFu) {
            cur_peak = 1024;
            cur_sum = 0.0f;
            return;
        }
        if (cur_peak > 1023) return;
        int exponent = (int)stored_exp - 1023;
        uint mant23 = ((bits.y & 0xFFFFFu) << 3) | (bits.x >> 29);
        if (exponent > cur_peak) {
            if (cur_peak != zero_exponent) {
                int shift = cur_peak - exponent;
                cur_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
            }
            cur_peak = exponent;
            float value = as_type<float>(0x3F800000u | mant23);
            cur_sum = fma(value, value, cur_sum);
        } else {
            int delta = exponent - cur_peak;
            if (delta >= -40) {
                float value = as_type<float>(((uint)(delta + 127) << 23) | mant23);
                cur_sum = fma(value, value, cur_sum);
            }
        }
        return;
    }

    /* Zero or subnormal binary64 */
    uint hi = bits.y & 0xFFFFFu;
    if ((hi | bits.x) == 0u) return;
    if (cur_peak > 1023) return;
    int exponent = (hi != 0u) ? (63 - (int)clz(hi) - 1074) : (31 - (int)clz(bits.x) - 1074);
    int cut = (exponent + 1074) - 23;
    uint64_t sig = ((uint64_t)hi << 32) | (uint64_t)bits.x;
    uint top24 = (uint)(cut >= 0 ? (sig >> cut) : (sig << -cut));
    uint mant23 = top24 & 0x7FFFFFu;
    if (exponent > cur_peak) {
        if (cur_peak != zero_exponent) {
            int shift = cur_peak - exponent;
            cur_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
        }
        cur_peak = exponent;
        float value = as_type<float>(0x3F800000u | mant23);
        cur_sum = fma(value, value, cur_sum);
    } else {
        int delta = exponent - cur_peak;
        if (delta >= -40) {
            float value = as_type<float>(((uint)(delta + 127) << 23) | mant23);
            cur_sum = fma(value, value, cur_sum);
        }
    }
}

/* Branchless 4-instruction FP64 -> FP32 square-norm accumulator for the normal finite range
 * exp in [-54, +54] (stored_exp in [969, 1077]). For <= 65536 elements per thread:
 *   min nonzero fv^2 = 2^-108 > 2^-126 (strictly normal FP32, zero subnormal underflow)
 *   max sum <= 65536 * 2^110 = 2^126 < FLT_MAX (zero overflow).
 * Exact +/-0.0 stays in the fast path; any subnormal, extreme exponent, Inf, or NaN sets
 * extreme = 1u so the thread replays its slice with exact fast_scale_accum. */
inline void fast_accum_branchless(uint2 bits, thread uint &max_u, thread float &sum_sq, thread uint &extreme) {
    uint u = bits.y & 0x7FFFFFFFu;
    uint se = u >> 20;
    bool is_zero = ((u | bits.x) == 0u);
    bool in_range = ((se - 969u) <= 108u);
    extreme |= (!is_zero && !in_range) ? 1u : 0u;
    uint f_bits = in_range ? (((u - (896u << 20)) << 3) | (bits.x >> 29)) : 0u;
    float fv = as_type<float>(f_bits);
    sum_sq = fma(fv, fv, sum_sq);
    max_u = max(max_u, in_range ? u : 0u);
}

inline void split_half_log2_f32(float x, thread int &int_part, thread float &frac_part) {
    int e = 0;
    float m = frexp(x, e);
    int is_odd = e & 1;
    int q = (e - is_odd) / 2;
    if (is_odd != 0) m *= 2.0f;
    int_part = q;
    frac_part = 0.5f * log2(m);
}

template <uint Threads>
inline void fast_scale_scan_u4(
    device const uint2 *row_ptr, device const uint4 *row_u4, uint length, uint tid,
    thread int &cur_peak, thread float &cur_sum)
{
    const uint pairs = length >> 1;
    if (length <= 65536u) {
        uint max_u = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint extreme = 0u;
        for (uint k = tid; k < pairs; k += Threads) {
            uint4 v = row_u4[k];
            fast_accum_branchless(v.xy, max_u, sum0, extreme);
            fast_accum_branchless(v.zw, max_u, sum1, extreme);
        }
        if ((length & 1u) != 0u && tid == 0u) {
            fast_accum_branchless(row_ptr[length - 1u], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = tid; k < pairs; k += Threads) {
                uint4 v = row_u4[k];
                fast_scale_accum(v.xy, cur_peak, cur_sum);
                fast_scale_accum(v.zw, cur_peak, cur_sum);
            }
            if ((length & 1u) != 0u && tid == 0u) {
                fast_scale_accum(row_ptr[length - 1u], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    } else {
        for (uint k = tid; k < pairs; k += Threads) {
            uint4 v = row_u4[k];
            fast_scale_accum(v.xy, cur_peak, cur_sum);
            fast_scale_accum(v.zw, cur_peak, cur_sum);
        }
        if ((length & 1u) != 0u && tid == 0u) {
            fast_scale_accum(row_ptr[length - 1u], cur_peak, cur_sum);
        }
    }
}

inline int fast_scale_reduce_row(
    int cur_peak, float cur_sum, uint simd_id, uint simd_lane, uint simd_groups, bool write_row,
    threadgroup int (&sg_peaks)[32], threadgroup float (&sg_sums)[32], thread float &total_sum)
{
    int sg_peak = simd_max(cur_peak);
    if (simd_lane == 0u) sg_peaks[simd_id] = sg_peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int global_peak = sg_peaks[0];
    for (uint s = 1u; s < simd_groups; ++s) {
        global_peak = max(global_peak, sg_peaks[s]);
    }

    float scaled_sum = 0.0f;
    if (global_peak != zero_exponent && global_peak <= 1023 && cur_peak != zero_exponent) {
        int shift = cur_peak - global_peak;
        scaled_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
    }
    float sg_sum = simd_sum(scaled_sum);
    if (simd_lane == 0u) sg_sums[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    total_sum = 0.0f;
    if (write_row && global_peak != zero_exponent && global_peak <= 1023) {
        for (uint s = 0u; s < simd_groups; ++s) {
            total_sum += sg_sums[s];
        }
    }
    return global_peak;
}

/* Return the existing FAST status bits and the certified shift, before the
 * caller publishes its outputs and atomically reports status. */
inline uint fast_scale_shift(int exponent, float norm_square, int half_budget_int, float half_budget_frac,
                             float inv_one_minus_margin, float inv_one_plus_margin, float fp32_margin,
                             float max_norm_square, uint allow_gpu_accept, thread int &shift) {
    shift = 0;
    if (exponent > 1023) return 1u;
    if (exponent == zero_exponent && norm_square == 0.0f) return 0u;
    if (allow_gpu_accept == 0u || exponent < -1074
            || !(norm_square >= 1.0f && norm_square <= max_norm_square)) {
        return 2u;
    }
    int q_hi = 0, q_lo = 0;
    float f_hi = 0.0f, f_lo = 0.0f;
    split_half_log2_f32(norm_square * inv_one_minus_margin, q_hi, f_hi);
    split_half_log2_f32(norm_square * inv_one_plus_margin, q_lo, f_lo);
    int fl_lo = (half_budget_int - exponent - q_hi)
              + (int)floor(half_budget_frac - f_hi - fp32_margin);
    int fl_hi = (half_budget_int - exponent - q_lo)
              + (int)floor(half_budget_frac - f_lo + fp32_margin);
    if (fl_lo != fl_hi) return 2u;
    shift = fl_lo;
    return 0u;
}

template <typename Params>
inline uint fast_scale_shift(int exponent, float norm_square, constant Params &p, thread int &shift) {
    return fast_scale_shift(exponent, norm_square, p.half_budget_int, p.half_budget_frac,
                            p.inv_one_minus_margin, p.inv_one_plus_margin, p.fp32_margin,
                            p.max_norm_square, p.allow_gpu_accept, shift);
}

#endif
