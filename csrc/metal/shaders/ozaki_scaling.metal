#include <metal_stdlib>

using namespace metal;

constant uint scale_threads = 256;
constant uint scale_column_span = 16;
constant int zero_exponent = -32768;

struct scale_input {
    uint vectors;
    uint length;
    uint element_stride;
    uint vector_stride;
    uint vectors_padded;
    uint length_padded;
};

struct fast_scale_stats {
    int exponent;
    float norm_square;
};

struct finite_check_input {
    uint32_t rows;
    uint32_t cols;
    uint32_t row_stride;
    uint32_t col_stride;
};

struct scale_col_chunk_input {
    uint vectors;
    uint length;
    uint element_stride;
    uint vector_stride;
    uint chunk_k;
    uint chunks;
};

struct scale_finalize_input {
    uint vectors;
    int  half_budget_int;
    float half_budget_frac;
    float inv_one_minus_margin;
    float inv_one_plus_margin;
    float fp32_margin;
    float max_norm_square;
    uint allow_gpu_accept;
};

struct accu_reduce_input {
    uint32_t M;
    uint32_t N;
    int32_t  budget_int;
    float    budget_frac;
    float    fp32_margin;
    uint32_t allow_gpu_accept;
    uint32_t is_u64;
    uint32_t pad0;
};

struct accu_col_chunk_input {
    uint32_t M;
    uint32_t N;
    uint32_t chunk_m;
    uint32_t chunks;
};

struct accu_global_state {
    int32_t  k0;
    uint32_t pad0;
    uint64_t max_u;
};

static_assert(sizeof(scale_input) == 24, "scale_input size mismatch");
static_assert(sizeof(fast_scale_stats) == 8, "fast_scale_stats size mismatch");
static_assert(sizeof(finite_check_input) == 16, "finite_check_input size mismatch");
static_assert(sizeof(scale_col_chunk_input) == 24, "scale_col_chunk_input size mismatch");
static_assert(sizeof(scale_finalize_input) == 32, "scale_finalize_input size mismatch");
static_assert(sizeof(accu_reduce_input) == 32, "accu_reduce_input size mismatch");
static_assert(sizeof(accu_col_chunk_input) == 16, "accu_col_chunk_input size mismatch");
static_assert(sizeof(accu_global_state) == 16, "accu_global_state size mismatch");

inline int binary64_binade(uint2 bits) {
    uint stored_exp = (bits.y >> 20) & 0x7ffu;
    if (stored_exp != 0u) return (int)stored_exp - 1023;

    uint hi = bits.y & 0xfffffu;
    if (hi != 0u) return 63 - (int)clz(hi) - 1074;
    if (bits.x != 0u) return 31 - (int)clz(bits.x) - 1074;
    return zero_exponent;
}

inline uint64_t binary64_significand(uint2 bits, int exponent) {
    uint hi = bits.y & 0xfffffu;
    if (exponent >= -1022) hi |= 0x100000u;
    return ((uint64_t)hi << 32) | (uint64_t)bits.x;
}

inline int binary64_significand_top(int exponent) {
    return exponent >= -1022 ? 52 : exponent + 1074;
}

inline uint2 scale_load(device const uint2 *values, constant scale_input &p, uint vector, uint k) {
    return values[(size_t)vector * p.vector_stride + (size_t)k * p.element_stride];
}

inline int scale_max_binade(device const uint2 *values, constant scale_input &p,
                            uint vector, uint tid, uint span, threadgroup int *peaks) {
    int peak = zero_exponent;
    if (vector < p.vectors) {
        for (uint k = tid / span; k < p.length; k += scale_threads / span) {
            peak = max(peak, binary64_binade(scale_load(values, p, vector, k)));
        }
    }
    peaks[tid] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = scale_threads / 2; offset >= span; offset >>= 1) {
        if (tid < offset) peaks[tid] = max(peaks[tid], peaks[tid + offset]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return peaks[tid % span];
}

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

kernel void ozaki_fast_scale_stats(
    device const uint2 *values [[buffer(0)]],
    device fast_scale_stats *out [[buffer(1)]],
    constant scale_input &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
    /* Adjacent lanes read adjacent vectors when element_stride > vector_stride (transposed/col-major). */
    if (p.element_stride <= p.vector_stride) {
        uint vector = group;
        int cur_peak = zero_exponent;
        float cur_sum = 0.0f;
        if (vector < p.vectors) {
            device const uint2 *row_ptr = values + (size_t)vector * p.vector_stride;
            if (p.element_stride == 1u) {
                if (p.length <= 65536u) {
                    uint max_u = 0u;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    uint extreme = 0u;
                    const uint k_unroll_end = (p.length > 3u * scale_threads)
                        ? (p.length - 3u * scale_threads) : 0u;
                    uint k = tid;
                    for (; k < k_unroll_end; k += 4u * scale_threads) {
                        uint2 b0 = row_ptr[k];
                        uint2 b1 = row_ptr[k + scale_threads];
                        uint2 b2 = row_ptr[k + 2u * scale_threads];
                        uint2 b3 = row_ptr[k + 3u * scale_threads];
                        fast_accum_branchless(b0, max_u, sum0, extreme);
                        fast_accum_branchless(b1, max_u, sum1, extreme);
                        fast_accum_branchless(b2, max_u, sum0, extreme);
                        fast_accum_branchless(b3, max_u, sum1, extreme);
                    }
                    for (; k < p.length; k += scale_threads) {
                        fast_accum_branchless(row_ptr[k], max_u, sum0, extreme);
                    }
                    if (extreme != 0u) {
                        for (uint r = tid; r < p.length; r += scale_threads) {
                            fast_scale_accum(row_ptr[r], cur_peak, cur_sum);
                        }
                    } else if (max_u != 0u) {
                        cur_peak = (int)(max_u >> 20) - 1023;
                        cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
                    }
                } else {
                    const uint k_unroll_end = (p.length > 3u * scale_threads)
                        ? (p.length - 3u * scale_threads) : 0u;
                    uint k = tid;
                    for (; k < k_unroll_end; k += 4u * scale_threads) {
                        uint2 b0 = row_ptr[k];
                        uint2 b1 = row_ptr[k + scale_threads];
                        uint2 b2 = row_ptr[k + 2u * scale_threads];
                        uint2 b3 = row_ptr[k + 3u * scale_threads];
                        fast_scale_accum(b0, cur_peak, cur_sum);
                        fast_scale_accum(b1, cur_peak, cur_sum);
                        fast_scale_accum(b2, cur_peak, cur_sum);
                        fast_scale_accum(b3, cur_peak, cur_sum);
                    }
                    for (; k < p.length; k += scale_threads) {
                        fast_scale_accum(row_ptr[k], cur_peak, cur_sum);
                    }
                }
            } else {
                for (uint k = tid; k < p.length; k += scale_threads) {
                    fast_scale_accum(row_ptr[(size_t)k * p.element_stride], cur_peak, cur_sum);
                }
            }
        }

        threadgroup int sg_peaks[32];
        threadgroup float sg_sums[32];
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

        if (tid == 0u && vector < p.vectors) {
            float total_sum = 0.0f;
            if (global_peak != zero_exponent && global_peak <= 1023) {
                for (uint s = 0u; s < simd_groups; ++s) {
                    total_sum += sg_sums[s];
                }
            }
            out[vector] = {global_peak, total_sum};
        }
        return;
    }

    /* Transposed / column-major layout: 16 adjacent lanes read 16 adjacent columns (128B cache line). */
    constexpr uint k_lanes = scale_threads / scale_column_span; /* 16 */
    uint col_lane = tid & (scale_column_span - 1u);
    uint k_lane = tid / scale_column_span;
    uint vector = group * scale_column_span + col_lane;
    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    if (vector < p.vectors) {
        const size_t v_off = (size_t)vector * p.vector_stride;
        const size_t e_str = (size_t)p.element_stride;
        if (p.length <= 65536u) {
            uint max_u = 0u;
            float sum0 = 0.0f, sum1 = 0.0f;
            uint extreme = 0u;
            const uint k_unroll_end = (p.length > 3u * k_lanes) ? (p.length - 3u * k_lanes) : 0u;
            uint k = k_lane;
            for (; k < k_unroll_end; k += 4u * k_lanes) {
                uint2 b0 = values[v_off + (size_t)k * e_str];
                uint2 b1 = values[v_off + (size_t)(k + k_lanes) * e_str];
                uint2 b2 = values[v_off + (size_t)(k + 2u * k_lanes) * e_str];
                uint2 b3 = values[v_off + (size_t)(k + 3u * k_lanes) * e_str];
                fast_accum_branchless(b0, max_u, sum0, extreme);
                fast_accum_branchless(b1, max_u, sum1, extreme);
                fast_accum_branchless(b2, max_u, sum0, extreme);
                fast_accum_branchless(b3, max_u, sum1, extreme);
            }
            for (; k < p.length; k += k_lanes) {
                fast_accum_branchless(values[v_off + (size_t)k * e_str], max_u, sum0, extreme);
            }
            if (extreme != 0u) {
                for (uint r = k_lane; r < p.length; r += k_lanes) {
                    fast_scale_accum(values[v_off + (size_t)r * e_str], cur_peak, cur_sum);
                }
            } else if (max_u != 0u) {
                cur_peak = (int)(max_u >> 20) - 1023;
                cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
            }
        } else {
            const uint k_unroll_end = (p.length > 3u * k_lanes) ? (p.length - 3u * k_lanes) : 0u;
            uint k = k_lane;
            for (; k < k_unroll_end; k += 4u * k_lanes) {
                uint2 b0 = values[v_off + (size_t)k * e_str];
                uint2 b1 = values[v_off + (size_t)(k + k_lanes) * e_str];
                uint2 b2 = values[v_off + (size_t)(k + 2u * k_lanes) * e_str];
                uint2 b3 = values[v_off + (size_t)(k + 3u * k_lanes) * e_str];
                fast_scale_accum(b0, cur_peak, cur_sum);
                fast_scale_accum(b1, cur_peak, cur_sum);
                fast_scale_accum(b2, cur_peak, cur_sum);
                fast_scale_accum(b3, cur_peak, cur_sum);
            }
            for (; k < p.length; k += k_lanes) {
                fast_scale_accum(values[v_off + (size_t)k * e_str], cur_peak, cur_sum);
            }
        }
    }

    threadgroup int tg_peaks[k_lanes][scale_column_span + 1u];
    threadgroup float tg_sums[k_lanes][scale_column_span + 1u];
    tg_peaks[k_lane][col_lane] = cur_peak;
    tg_sums[k_lane][col_lane] = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_lane == 0u && vector < p.vectors) {
        int global_peak = tg_peaks[0][col_lane];
        for (uint j = 1u; j < k_lanes; ++j) {
            global_peak = max(global_peak, tg_peaks[j][col_lane]);
        }
        float total_sum = 0.0f;
        if (global_peak != zero_exponent && global_peak <= 1023) {
            for (uint j = 0u; j < k_lanes; ++j) {
                int pj = tg_peaks[j][col_lane];
                if (pj != zero_exponent) {
                    int shift = pj - global_peak;
                    if (shift >= -50) {
                        total_sum += ldexp(tg_sums[j][col_lane], 2 * shift);
                    }
                }
            }
        }
        out[vector] = {global_peak, total_sum};
    }
}

kernel void ozaki_accu_scale_exponents(
    device const uint2 *values [[buffer(0)]],
    device int *out [[buffer(1)]],
    constant scale_input &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint span = (p.element_stride > p.vector_stride) ? scale_column_span : 1u;
    uint vector = group * span + tid % span;
    threadgroup int peaks[scale_threads];
    int peak = scale_max_binade(values, p, vector, tid, span, peaks);
    if (tid < span && vector < p.vectors) {
        out[vector] = peak == zero_exponent ? 0 : (peak > 1023 ? zero_exponent : 6 - peak);
    }
}

kernel void ozaki_accu_scale_quantize(
    device const uint2 *values [[buffer(0)]],
    device const int *shifts [[buffer(1)]],
    device char *out [[buffer(2)]],
    constant scale_input &p [[buffer(3)]],
    uint2 xy [[thread_position_in_grid]]) {
    bool vectors_across = (p.element_stride > p.vector_stride);
    uint vector = vectors_across ? xy.x : xy.y;
    uint k = vectors_across ? xy.y : xy.x;
    if (vector >= p.vectors_padded || k >= p.length_padded) return;

    uint q = 0;
    if (vector < p.vectors && k < p.length) {
        uint2 bits = scale_load(values, p, vector, k);
        int exponent = binary64_binade(bits);
        if (exponent != zero_exponent) {
            int scaled_exponent = exponent + shifts[vector];
            q = 1;
            if (scaled_exponent >= 0) {
                uint64_t sig = binary64_significand(bits, exponent);
                int cut = binary64_significand_top(exponent) - scaled_exponent;
                if (cut > 0) {
                    uint64_t mask = (1ULL << cut) - 1ULL;
                    q = (uint)(sig >> cut) + (uint)((sig & mask) != 0ULL);
                } else {
                    q = (uint)(sig << -cut);
                }
            }
        }
    }
    /* Negating both [0,128] operands keeps their exact product in signed INT8. */
    out[(size_t)vector * p.length_padded + k] = (char)(-(int)q);
}

kernel void ozaki_accu_scale_add_block(
    device const int32_t *partial [[buffer(0)]],
    device uint64_t *bound [[buffer(1)]],
    constant uint &accumulate [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    uint64_t value = (uint64_t)partial[index];
    bound[index] = accumulate != 0u ? bound[index] + value : value;
}

kernel void ozaki_check_finite_strided(
    device const uint2 *values [[buffer(0)]],
    device atomic_uint *nonfinite_flag [[buffer(1)]],
    constant finite_check_input &p [[buffer(2)]],
    uint2 xy [[thread_position_in_grid]]) {
    bool rows_across = (p.col_stride > p.row_stride);
    uint row = rows_across ? xy.x : xy.y;
    uint col = rows_across ? xy.y : xy.x;
    if (row >= p.rows || col >= p.cols) return;

    uint2 bits = values[(size_t)row * (size_t)p.row_stride + (size_t)col * (size_t)p.col_stride];
    if ((bits.y & 0x7FF00000u) == 0x7FF00000u) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
    }
}

/* 16-byte wide vectorized row scanner. Host only dispatches when element_stride == 1,
 * (vector_stride & 1) == 0, and byte_offset % 16 == 0. */
kernel void ozaki_fast_scale_stats_row_u4(
    device const uint2 *values [[buffer(0)]],
    device fast_scale_stats *out [[buffer(1)]],
    constant scale_input &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
    uint vector = group;
    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    if (vector < p.vectors) {
        device const uint2 *row_ptr = values + (size_t)vector * (size_t)p.vector_stride;
        device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
        const uint pairs = p.length >> 1;
        if (p.length <= 65536u) {
            uint max_u = 0u;
            float sum0 = 0.0f, sum1 = 0.0f;
            uint extreme = 0u;
            for (uint k = tid; k < pairs; k += scale_threads) {
                uint4 v = row_u4[k];
                fast_accum_branchless(v.xy, max_u, sum0, extreme);
                fast_accum_branchless(v.zw, max_u, sum1, extreme);
            }
            if ((p.length & 1u) != 0u && tid == 0u) {
                fast_accum_branchless(row_ptr[p.length - 1u], max_u, sum0, extreme);
            }
            if (extreme != 0u) {
                for (uint k = tid; k < pairs; k += scale_threads) {
                    uint4 v = row_u4[k];
                    fast_scale_accum(v.xy, cur_peak, cur_sum);
                    fast_scale_accum(v.zw, cur_peak, cur_sum);
                }
                if ((p.length & 1u) != 0u && tid == 0u) {
                    fast_scale_accum(row_ptr[p.length - 1u], cur_peak, cur_sum);
                }
            } else if (max_u != 0u) {
                cur_peak = (int)(max_u >> 20) - 1023;
                cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
            }
        } else {
            for (uint k = tid; k < pairs; k += scale_threads) {
                uint4 v = row_u4[k];
                fast_scale_accum(v.xy, cur_peak, cur_sum);
                fast_scale_accum(v.zw, cur_peak, cur_sum);
            }
            if ((p.length & 1u) != 0u && tid == 0u) {
                fast_scale_accum(row_ptr[p.length - 1u], cur_peak, cur_sum);
            }
        }
    }

    threadgroup int sg_peaks[32];
    threadgroup float sg_sums[32];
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

    if (tid == 0u && vector < p.vectors) {
        float total_sum = 0.0f;
        if (global_peak != zero_exponent && global_peak <= 1023) {
            for (uint s = 0u; s < simd_groups; ++s) {
                total_sum += sg_sums[s];
            }
        }
        out[vector] = {global_peak, total_sum};
    }
}

/* 2D chunked column scanner for transposed/col-major layouts (element_stride > vector_stride).
 * Dispatched with TG=(32, 8, 1), grid=(ceil(vectors/32), chunks, 1): each warp reads 32
 * contiguous vectors (256B = 2 full 128B cache lines) per sequential row. */
kernel void ozaki_fast_scale_stats_col_chunked(
    device const uint2 *values [[buffer(0)]],
    device fast_scale_stats *partials [[buffer(1)]],
    constant scale_col_chunk_input &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
    const uint v = tgid.x * 32u + tid.x;
    const uint chunk = tgid.y;
    const uint k0 = chunk * p.chunk_k;
    const uint k1 = min(p.length, k0 + p.chunk_k);
    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;

    if (v < p.vectors && k0 < k1) {
        const size_t v_off = (size_t)v * (size_t)p.vector_stride;
        const size_t e_str = (size_t)p.element_stride;
        const uint chunk_len = k1 - k0;
        const uint k_unroll_end = (k1 > 24u) ? (k1 - 24u) : 0u;
        uint k = k0 + tid.y;
        if (chunk_len <= 65536u) {
            uint max_u = 0u;
            float sum0 = 0.0f, sum1 = 0.0f;
            uint extreme = 0u;
            for (; k < k_unroll_end; k += 32u) {
                uint2 b0 = values[v_off + (size_t)k * e_str];
                uint2 b1 = values[v_off + (size_t)(k + 8u) * e_str];
                uint2 b2 = values[v_off + (size_t)(k + 16u) * e_str];
                uint2 b3 = values[v_off + (size_t)(k + 24u) * e_str];
                fast_accum_branchless(b0, max_u, sum0, extreme);
                fast_accum_branchless(b1, max_u, sum1, extreme);
                fast_accum_branchless(b2, max_u, sum0, extreme);
                fast_accum_branchless(b3, max_u, sum1, extreme);
            }
            for (; k < k1; k += 8u) {
                fast_accum_branchless(values[v_off + (size_t)k * e_str], max_u, sum0, extreme);
            }
            if (extreme != 0u) {
                for (uint r = k0 + tid.y; r < k1; r += 8u) {
                    fast_scale_accum(values[v_off + (size_t)r * e_str], cur_peak, cur_sum);
                }
            } else if (max_u != 0u) {
                cur_peak = (int)(max_u >> 20) - 1023;
                cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
            }
        } else {
            for (; k < k_unroll_end; k += 32u) {
                uint2 b0 = values[v_off + (size_t)k * e_str];
                uint2 b1 = values[v_off + (size_t)(k + 8u) * e_str];
                uint2 b2 = values[v_off + (size_t)(k + 16u) * e_str];
                uint2 b3 = values[v_off + (size_t)(k + 24u) * e_str];
                fast_scale_accum(b0, cur_peak, cur_sum);
                fast_scale_accum(b1, cur_peak, cur_sum);
                fast_scale_accum(b2, cur_peak, cur_sum);
                fast_scale_accum(b3, cur_peak, cur_sum);
            }
            for (; k < k1; k += 8u) {
                fast_scale_accum(values[v_off + (size_t)k * e_str], cur_peak, cur_sum);
            }
        }
    }

    threadgroup int tg_peaks[8][33];
    threadgroup float tg_sums[8][33];
    tg_peaks[tid.y][tid.x] = cur_peak;
    tg_sums[tid.y][tid.x] = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.y == 0u && v < p.vectors && chunk < p.chunks) {
        int global_peak = tg_peaks[0][tid.x];
        for (uint j = 1u; j < 8u; ++j) {
            global_peak = max(global_peak, tg_peaks[j][tid.x]);
        }
        float total_sum = 0.0f;
        if (global_peak != zero_exponent && global_peak <= 1023) {
            for (uint j = 0u; j < 8u; ++j) {
                int pj = tg_peaks[j][tid.x];
                if (pj != zero_exponent) {
                    int shift = pj - global_peak;
                    if (shift >= -50) {
                        total_sum += ldexp(tg_sums[j][tid.x], 2 * shift);
                    }
                }
            }
        }
        partials[(size_t)chunk * (size_t)p.vectors + (size_t)v] = {global_peak, total_sum};
    }
}

kernel void ozaki_fast_scale_stats_col_reduce(
    device const fast_scale_stats *partials [[buffer(0)]],
    device fast_scale_stats *out [[buffer(1)]],
    constant scale_col_chunk_input &p [[buffer(2)]],
    uint v [[thread_position_in_grid]]) {
    if (v >= p.vectors) return;
    int global_peak = partials[v].exponent;
    for (uint c = 1u; c < p.chunks; ++c) {
        global_peak = max(global_peak, partials[(size_t)c * (size_t)p.vectors + (size_t)v].exponent);
    }
    float total_sum = 0.0f;
    if (global_peak != zero_exponent && global_peak <= 1023) {
        for (uint c = 0u; c < p.chunks; ++c) {
            fast_scale_stats pc = partials[(size_t)c * (size_t)p.vectors + (size_t)v];
            if (pc.exponent != zero_exponent) {
                int shift = pc.exponent - global_peak;
                if (shift >= -50) {
                    total_sum += ldexp(pc.norm_square, 2 * shift);
                }
            }
        }
    }
    out[v] = {global_peak, total_sum};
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

/* On-GPU shift finalizer (pure FP32 + exact integer exponent split; zero double).
 * status_flag bits: bit0 (1u) = non-finite, bit1 (2u) = floor-boundary ambiguous (replay host). */
kernel void ozaki_fast_scale_finalize(
    device const fast_scale_stats *stats [[buffer(0)]],
    device int32_t *shifts [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant scale_finalize_input &p [[buffer(3)]],
    uint v [[thread_position_in_grid]]) {
    if (v >= p.vectors) return;
    fast_scale_stats stat = stats[v];
    if (stat.exponent > 1023) {
        shifts[v] = 0;
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        return;
    }
    if (stat.exponent == zero_exponent && stat.norm_square == 0.0f) {
        shifts[v] = 0;
        return;
    }
    if (p.allow_gpu_accept == 0u || stat.exponent < -1074
            || !(stat.norm_square >= 1.0f && stat.norm_square <= p.max_norm_square)) {
        shifts[v] = 0;
        atomic_fetch_or_explicit(status_flag, 2u, memory_order_relaxed);
        return;
    }
    int q_hi = 0, q_lo = 0;
    float f_hi = 0.0f, f_lo = 0.0f;
    split_half_log2_f32(stat.norm_square * p.inv_one_minus_margin, q_hi, f_hi);
    split_half_log2_f32(stat.norm_square * p.inv_one_plus_margin, q_lo, f_lo);
    int fl_lo = (p.half_budget_int - stat.exponent - q_hi)
              + (int)floor(p.half_budget_frac - f_hi - p.fp32_margin);
    int fl_hi = (p.half_budget_int - stat.exponent - q_lo)
              + (int)floor(p.half_budget_frac - f_lo + p.fp32_margin);
    if (fl_lo == fl_hi) {
        shifts[v] = fl_lo;
    } else {
        shifts[v] = 0;
        atomic_fetch_or_explicit(status_flag, 2u, memory_order_relaxed);
    }
}

/* ============================================================================
 * On-GPU ACCU shift reduction kernels (zero double, exact integer + FP32
 * interval-certified floors mirroring ozaki_fast_scale_finalize).
 *
 * status_flag bitmask contract:
 *   bit0 (1u) = non-finite in A, B, or C0 (C stays 100% untouched)
 *   bit1 (2u) = floor-boundary ambiguous (col-only on i32 allows O(N) host resolve)
 *   bit2 (4u) = k0/row ambiguous or u64 col ambiguous (full host replay on U)
 * ============================================================================ */

inline void accu_normalize_u64(uint64_t u, thread int &exp_out, thread uint32_t &norm32_out,
                               thread bool &has_rem_out) {
    uint32_t hi = (uint32_t)(u >> 32);
    if (hi != 0u) {
        uint32_t lz = clz(hi);
        uint64_t shifted = u << lz;
        exp_out = 63 - (int)lz;
        norm32_out = (uint32_t)(shifted >> 32);
        has_rem_out = ((norm32_out & 0xFFu) != 0u) || ((uint32_t)shifted != 0u);
    } else {
        uint32_t lo = (uint32_t)u;
        uint32_t lz = clz(lo);
        exp_out = 31 - (int)lz;
        norm32_out = lo << lz;
        has_rem_out = ((norm32_out & 0xFFu) != 0u);
    }
}

inline void accu_mantissa_bounds(uint32_t norm32, bool has_rem,
                                 thread float &m_lo, thread float &m_hi) {
    uint32_t top24 = norm32 >> 8;
    m_lo = ldexp((float)top24, -23);
    m_hi = has_rem ? ldexp((float)(top24 + 1u), -23) : m_lo;
}

inline uint64_t accu_i32_key(int32_t raw, int row_shift) {
    if (raw <= 0) return 0ULL;
    uint32_t u = (uint32_t)raw;
    uint32_t lz = clz(u);
    uint32_t biased_e = (uint32_t)((31 - (int)lz) + row_shift + 0x40000000);
    return ((uint64_t)biased_e << 32) | (uint64_t)(u << lz);
}

inline uint64_t accu_u64_key(uint64_t u, int row_shift) {
    if (u == 0ULL) return 0ULL;
    uint32_t hi = (uint32_t)(u >> 32);
    int e;
    uint32_t norm32;
    if (hi != 0u) {
        uint32_t lz = clz(hi);
        e = 63 - (int)lz;
        norm32 = (uint32_t)((u << lz) >> 32);
    } else {
        uint32_t lo = (uint32_t)u;
        uint32_t lz = clz(lo);
        e = 31 - (int)lz;
        norm32 = lo << lz;
    }
    uint32_t biased_e = (uint32_t)(e + row_shift + 0x40000000);
    return ((uint64_t)biased_e << 32) | (uint64_t)norm32;
}

kernel void ozaki_accu_row_max_i32(
    device const int32_t *partial [[buffer(0)]],
    device uint64_t *row_max [[buffer(1)]],
    constant accu_reduce_input &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
    int local_max = 0;
    if (row < p.M) {
        device const int32_t *row_ptr = partial + (size_t)row * (size_t)p.N;
        if ((p.N & 3u) == 0u) {
            device const int4 *row_i4 = reinterpret_cast<device const int4 *>(row_ptr);
            const uint quads = p.N >> 2;
            for (uint j = tid; j < quads; j += scale_threads) {
                int4 v = row_i4[j];
                int m01 = max(v.x, v.y);
                int m23 = max(v.z, v.w);
                local_max = max(local_max, max(m01, m23));
            }
        } else {
            for (uint j = tid; j < p.N; j += scale_threads) {
                local_max = max(local_max, row_ptr[j]);
            }
        }
    }

    threadgroup int sg_max[32];
    int sgm = simd_max(local_max);
    if (simd_lane == 0u) sg_max[simd_id] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u && row < p.M) {
        int rmax = sg_max[0];
        for (uint s = 1u; s < simd_groups; ++s) {
            rmax = max(rmax, sg_max[s]);
        }
        row_max[row] = (rmax > 0) ? (uint64_t)(uint32_t)rmax : 0ULL;
    }
}

kernel void ozaki_accu_row_max_u64(
    device const uint64_t *bound [[buffer(0)]],
    device uint64_t *row_max [[buffer(1)]],
    constant accu_reduce_input &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint64_t local_max = 0ULL;
    if (row < p.M) {
        device const uint64_t *row_ptr = bound + (size_t)row * (size_t)p.N;
        if ((p.N & 1u) == 0u) {
            device const ulong2 *row_u2 = reinterpret_cast<device const ulong2 *>(row_ptr);
            const uint pairs = p.N >> 1;
            for (uint j = tid; j < pairs; j += scale_threads) {
                ulong2 v = row_u2[j];
                local_max = max(local_max, max(v.x, v.y));
            }
        } else {
            for (uint j = tid; j < p.N; j += scale_threads) {
                local_max = max(local_max, row_ptr[j]);
            }
        }
    }

    threadgroup uint64_t tg_max[scale_threads];
    tg_max[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = scale_threads / 2; offset >= 1u; offset >>= 1) {
        if (tid < offset) {
            tg_max[tid] = max(tg_max[tid], tg_max[tid + offset]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && row < p.M) {
        row_max[row] = tg_max[0];
    }
}

/* Single-threadgroup reduction of row_max[M] -> global max_U -> k0 -> mu_tmp[M] + mu[M],
 * and full A/B exponent non-finite checks (a_alpha[i] < -1017 || b_beta[j] < -1017). */
kernel void ozaki_accu_row_shifts(
    device const uint64_t *row_max [[buffer(0)]],
    device const int32_t *a_alpha [[buffer(1)]],
    device const int32_t *b_beta [[buffer(2)]],
    device int32_t *row_shift_out [[buffer(3)]],
    device int32_t *mu_out [[buffer(4)]],
    device accu_global_state *global_out [[buffer(5)]],
    device atomic_uint *status_flag [[buffer(6)]],
    constant accu_reduce_input &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint64_t local_max = 0ULL;
    uint local_nf = 0u;
    for (uint i = tid; i < p.M; i += scale_threads) {
        local_max = max(local_max, row_max[i]);
        if (a_alpha[i] < -1017) local_nf = 1u;
    }
    for (uint j = tid; j < p.N; j += scale_threads) {
        if (b_beta[j] < -1017) local_nf = 1u;
    }
    if (local_nf != 0u) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
    }

    threadgroup uint64_t tg_max[scale_threads];
    tg_max[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = scale_threads / 2; offset >= 1u; offset >>= 1) {
        if (tid < offset) {
            tg_max[tid] = max(tg_max[tid], tg_max[tid + offset]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup int tg_k0;
    if (tid == 0u) {
        const uint64_t max_u = tg_max[0];
        int k0 = 0;
        if (p.allow_gpu_accept == 0u) {
            atomic_fetch_or_explicit(status_flag, 6u, memory_order_relaxed);
        } else if (max_u > 0ULL) {
            int e = 0;
            uint32_t norm32 = 0u;
            bool has_rem = false;
            accu_normalize_u64(max_u, e, norm32, has_rem);
            float m_lo = 1.0f, m_hi = 1.0f;
            accu_mantissa_bounds(norm32, has_rem, m_lo, m_hi);
            int diff = p.budget_int - e;
            int r = diff & 1;
            int q = (diff - r) >> 1;
            float base = 0.5f * ((float)r + p.budget_frac);
            int k0_lo = q + (int)floor(base - 0.5f * log2(m_hi) - p.fp32_margin);
            int k0_hi = q + (int)floor(base - 0.5f * log2(m_lo) + p.fp32_margin);
            k0 = k0_lo;
            if (k0_lo != k0_hi) {
                atomic_fetch_or_explicit(status_flag, 6u, memory_order_relaxed);
            }
        }
        tg_k0 = k0;
        global_out[0] = {k0, 0u, max_u};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k0 = tg_k0;
    uint local_amb = 0u;
    for (uint i = tid; i < p.M; i += scale_threads) {
        uint64_t rmax = row_max[i];
        int mu_tmp = k0;
        if (rmax > 0ULL && p.allow_gpu_accept != 0u) {
            int e = 0;
            uint32_t norm32 = 0u;
            bool has_rem = false;
            accu_normalize_u64(rmax, e, norm32, has_rem);
            float m_lo = 1.0f, m_hi = 1.0f;
            accu_mantissa_bounds(norm32, has_rem, m_lo, m_hi);
            int base_int = p.budget_int - e - 2 * k0;
            int b_lo = base_int + (int)floor(p.budget_frac - log2(m_hi) - p.fp32_margin);
            int b_hi = base_int + (int)floor(p.budget_frac - log2(m_lo) + p.fp32_margin);
            int c_lo = max(0, b_lo);
            int c_hi = max(0, b_hi);
            mu_tmp = k0 + c_lo;
            if (c_lo != c_hi) {
                local_amb = 1u;
            }
        }
        row_shift_out[i] = mu_tmp + k0;
        mu_out[i] = mu_tmp + a_alpha[i];
    }
    if (local_amb != 0u) {
        atomic_fetch_or_explicit(status_flag, 6u, memory_order_relaxed);
    }
}

/* 2D coalesced column reduction over row-major partial[M, N] (int32 fast path).
 * Dispatched with TG=(32, 8, 1), grid=(ceil(N/32), chunks, 1). */
kernel void ozaki_accu_col_shifts_chunked_i32(
    device const int32_t *partial [[buffer(0)]],
    device const int32_t *row_shift [[buffer(1)]],
    device uint64_t *partials [[buffer(2)]],
    constant accu_col_chunk_input &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
    const uint j = tgid.x * 32u + tid.x;
    const uint chunk = tgid.y;
    const uint i0 = chunk * p.chunk_m;
    const uint i1 = min(p.M, i0 + p.chunk_m);
    uint64_t best_key = 0ULL;

    if (j < p.N && i0 < i1) {
        const size_t stride = (size_t)p.N;
        const uint i_unroll_end = (i1 > 24u) ? (i1 - 24u) : 0u;
        uint i = i0 + tid.y;
        for (; i < i_unroll_end; i += 32u) {
            best_key = max(best_key, accu_i32_key(partial[(size_t)i * stride + (size_t)j], row_shift[i]));
            best_key = max(best_key, accu_i32_key(partial[(size_t)(i + 8u) * stride + (size_t)j], row_shift[i + 8u]));
            best_key = max(best_key, accu_i32_key(partial[(size_t)(i + 16u) * stride + (size_t)j], row_shift[i + 16u]));
            best_key = max(best_key, accu_i32_key(partial[(size_t)(i + 24u) * stride + (size_t)j], row_shift[i + 24u]));
        }
        for (; i < i1; i += 8u) {
            best_key = max(best_key, accu_i32_key(partial[(size_t)i * stride + (size_t)j], row_shift[i]));
        }
    }

    threadgroup uint64_t tg_keys[8][33];
    tg_keys[tid.y][tid.x] = best_key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.y == 0u && j < p.N && chunk < p.chunks) {
        uint64_t col_best = tg_keys[0][tid.x];
        for (uint r = 1u; r < 8u; ++r) {
            col_best = max(col_best, tg_keys[r][tid.x]);
        }
        partials[(size_t)chunk * (size_t)p.N + (size_t)j] = col_best;
    }
}

/* 2D coalesced column reduction over row-major bound[M, N] (multi-K-block uint64 path). */
kernel void ozaki_accu_col_shifts_chunked_u64(
    device const uint64_t *bound [[buffer(0)]],
    device const int32_t *row_shift [[buffer(1)]],
    device uint64_t *partials [[buffer(2)]],
    constant accu_col_chunk_input &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
    const uint j = tgid.x * 32u + tid.x;
    const uint chunk = tgid.y;
    const uint i0 = chunk * p.chunk_m;
    const uint i1 = min(p.M, i0 + p.chunk_m);
    uint64_t best_key = 0ULL;

    if (j < p.N && i0 < i1) {
        const size_t stride = (size_t)p.N;
        const uint i_unroll_end = (i1 > 24u) ? (i1 - 24u) : 0u;
        uint i = i0 + tid.y;
        for (; i < i_unroll_end; i += 32u) {
            best_key = max(best_key, accu_u64_key(bound[(size_t)i * stride + (size_t)j], row_shift[i]));
            best_key = max(best_key, accu_u64_key(bound[(size_t)(i + 8u) * stride + (size_t)j], row_shift[i + 8u]));
            best_key = max(best_key, accu_u64_key(bound[(size_t)(i + 16u) * stride + (size_t)j], row_shift[i + 16u]));
            best_key = max(best_key, accu_u64_key(bound[(size_t)(i + 24u) * stride + (size_t)j], row_shift[i + 24u]));
        }
        for (; i < i1; i += 8u) {
            best_key = max(best_key, accu_u64_key(bound[(size_t)i * stride + (size_t)j], row_shift[i]));
        }
    }

    threadgroup uint64_t tg_keys[8][33];
    tg_keys[tid.y][tid.x] = best_key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.y == 0u && j < p.N && chunk < p.chunks) {
        uint64_t col_best = tg_keys[0][tid.x];
        for (uint r = 1u; r < 8u; ++r) {
            col_best = max(col_best, tg_keys[r][tid.x]);
        }
        partials[(size_t)chunk * (size_t)p.N + (size_t)j] = col_best;
    }
}

kernel void ozaki_accu_col_reduce(
    device const uint64_t *partials [[buffer(0)]],
    device const int32_t *b_beta [[buffer(1)]],
    device const accu_global_state *global_st [[buffer(2)]],
    device uint64_t *col_max_out [[buffer(3)]],
    device int32_t *nu_out [[buffer(4)]],
    device atomic_uint *status_flag [[buffer(5)]],
    constant accu_reduce_input &p [[buffer(6)]],
    constant accu_col_chunk_input &cp [[buffer(7)]],
    uint j [[thread_position_in_grid]]) {
    if (j >= p.N) return;
    uint64_t col_best = partials[j];
    for (uint c = 1u; c < cp.chunks; ++c) {
        col_best = max(col_best, partials[(size_t)c * (size_t)p.N + (size_t)j]);
    }
    col_max_out[j] = col_best;

    const int k0 = global_st[0].k0;
    const int beta_j = b_beta[j];
    if (col_best == 0ULL) {
        nu_out[j] = k0 + beta_j;
        return;
    }
    if (p.allow_gpu_accept == 0u) {
        nu_out[j] = k0 + beta_j;
        atomic_fetch_or_explicit(status_flag, 6u, memory_order_relaxed);
        return;
    }

    int total_e = (int)(uint32_t)(col_best >> 32) - 0x40000000;
    uint32_t norm32 = (uint32_t)col_best;
    bool has_rem = (p.is_u64 != 0u) || ((norm32 & 0xFFu) != 0u);
    float m_lo = 1.0f, m_hi = 1.0f;
    accu_mantissa_bounds(norm32, has_rem, m_lo, m_hi);
    int base_int = p.budget_int - total_e;
    int b_lo = base_int + (int)floor(p.budget_frac - log2(m_hi) - p.fp32_margin);
    int b_hi = base_int + (int)floor(p.budget_frac - log2(m_lo) + p.fp32_margin);
    int c_lo = max(0, b_lo);
    int c_hi = max(0, b_hi);
    nu_out[j] = k0 + beta_j + c_lo;
    if (c_lo != c_hi) {
        atomic_fetch_or_explicit(status_flag, (p.is_u64 != 0u) ? 6u : 2u, memory_order_relaxed);
    }
}
