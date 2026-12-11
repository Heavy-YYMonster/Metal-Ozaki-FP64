#include "ozaki_metal_scaling.h"

#include "../ozaki_scaling.h"
#include "../ozaki_accu_layout.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

static constexpr uint32_t scale_threads = 256;
static constexpr uint32_t scale_column_span = 16;
static constexpr uint32_t scale_2d_threads = 128;
static constexpr int32_t zero_exponent = -32768;

struct scale_input {
    uint32_t vectors;
    uint32_t length;
    uint32_t element_stride;
    uint32_t vector_stride;
    uint32_t vectors_padded;
    uint32_t length_padded;
};

struct fast_scale_stats {
    int32_t exponent;
    float norm_square;
};

struct finite_check_input {
    uint32_t rows;
    uint32_t cols;
    uint32_t row_stride;
    uint32_t col_stride;
};

struct scale_col_chunk_input {
    uint32_t vectors;
    uint32_t length;
    uint32_t element_stride;
    uint32_t vector_stride;
    uint32_t chunk_k;
    uint32_t chunks;
};

struct scale_finalize_input {
    uint32_t vectors;
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin;
    float    inv_one_plus_margin;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t allow_gpu_accept;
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

static_assert(sizeof(scale_input) == 24 && sizeof(fast_scale_stats) == 8 && sizeof(finite_check_input) == 16);
static_assert(sizeof(scale_col_chunk_input) == 24 && sizeof(scale_finalize_input) == 32);
static_assert(sizeof(accu_reduce_input) == 32 && sizeof(accu_col_chunk_input) == 16 && sizeof(accu_global_state) == 16);

struct ozaki_metal_scaling {
    id<MTLDevice> device;
    id<MTLComputePipelineState> fast_stats;
    id<MTLComputePipelineState> fast_stats_row_u4;
    id<MTLComputePipelineState> fast_stats_col_chunked;
    id<MTLComputePipelineState> fast_stats_col_reduce;
    id<MTLComputePipelineState> fast_finalize;
    id<MTLComputePipelineState> accu_exponents;
    id<MTLComputePipelineState> accu_quantize;
    id<MTLComputePipelineState> accu_add_block;
    id<MTLComputePipelineState> accu_row_max_i32;
    id<MTLComputePipelineState> accu_row_max_u64;
    id<MTLComputePipelineState> accu_row_shifts;
    id<MTLComputePipelineState> accu_col_chunked_i32;
    id<MTLComputePipelineState> accu_col_chunked_u64;
    id<MTLComputePipelineState> accu_col_reduce;
    id<MTLComputePipelineState> check_finite;
    id<MTLBuffer> a_scan;
    id<MTLBuffer> b_scan;
    id<MTLBuffer> a_partials;
    id<MTLBuffer> b_partials;
    id<MTLBuffer> a_coarse;
    id<MTLBuffer> b_coarse;
    id<MTLBuffer> partial;
    id<MTLBuffer> bound;
    id<MTLBuffer> nonfinite_flag;
    id<MTLBuffer> accu_row_max;
    id<MTLBuffer> accu_row_shift;
    id<MTLBuffer> accu_col_max;
    id<MTLBuffer> accu_global;
    id<MTLBuffer> accu_mu_out;
    id<MTLBuffer> accu_nu_out;
};

static id<MTLComputePipelineState> make_scaling_pso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                    NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
}

ozaki_metal_scaling *ozaki_metal_scaling_create(id<MTLDevice> dev, id<MTLLibrary> lib) {
    if (!dev || !lib) return nullptr;
    auto *scaling = new (std::nothrow) ozaki_metal_scaling{};
    if (!scaling) return nullptr;

    scaling->device = dev;
    scaling->fast_stats = make_scaling_pso(dev, lib, @"ozaki_fast_scale_stats");
    scaling->fast_stats_row_u4 = make_scaling_pso(dev, lib, @"ozaki_fast_scale_stats_row_u4");
    scaling->fast_stats_col_chunked = make_scaling_pso(dev, lib, @"ozaki_fast_scale_stats_col_chunked");
    scaling->fast_stats_col_reduce = make_scaling_pso(dev, lib, @"ozaki_fast_scale_stats_col_reduce");
    scaling->fast_finalize = make_scaling_pso(dev, lib, @"ozaki_fast_scale_finalize");
    scaling->accu_exponents = make_scaling_pso(dev, lib, @"ozaki_accu_scale_exponents");
    scaling->accu_quantize = make_scaling_pso(dev, lib, @"ozaki_accu_scale_quantize");
    scaling->accu_add_block = make_scaling_pso(dev, lib, @"ozaki_accu_scale_add_block");
    scaling->accu_row_max_i32 = make_scaling_pso(dev, lib, @"ozaki_accu_row_max_i32");
    scaling->accu_row_max_u64 = make_scaling_pso(dev, lib, @"ozaki_accu_row_max_u64");
    scaling->accu_row_shifts = make_scaling_pso(dev, lib, @"ozaki_accu_row_shifts");
    scaling->accu_col_chunked_i32 = make_scaling_pso(dev, lib, @"ozaki_accu_col_shifts_chunked_i32");
    scaling->accu_col_chunked_u64 = make_scaling_pso(dev, lib, @"ozaki_accu_col_shifts_chunked_u64");
    scaling->accu_col_reduce = make_scaling_pso(dev, lib, @"ozaki_accu_col_reduce");
    scaling->check_finite = make_scaling_pso(dev, lib, @"ozaki_check_finite_strided");
    return scaling;
}

void ozaki_metal_scaling_destroy(ozaki_metal_scaling *scaling) {
    delete scaling;
}

void ozaki_metal_scaling_trim(ozaki_metal_scaling *s) {
    ozaki_metal_scaling_trim_oversize(s, 0);
}

void ozaki_metal_scaling_trim_oversize(ozaki_metal_scaling *s, size_t limit) {
    if (!s) return;
    id<MTLBuffer> __strong *buffers[] = {
        &s->a_scan, &s->b_scan, &s->a_partials, &s->b_partials, &s->a_coarse,
        &s->b_coarse, &s->partial, &s->bound, &s->nonfinite_flag,
        &s->accu_row_max, &s->accu_row_shift, &s->accu_col_max,
        &s->accu_global, &s->accu_mu_out, &s->accu_nu_out,
    };
    for (auto *buffer : buffers) {
        if ((*buffer).length >= limit) *buffer = nil;
    }
}

size_t ozaki_metal_scaling_bytes(const ozaki_metal_scaling *s) {
    if (!s) return 0;
    return s->a_scan.length + s->b_scan.length + s->a_partials.length + s->b_partials.length
         + s->a_coarse.length + s->b_coarse.length
         + s->partial.length + s->bound.length + s->nonfinite_flag.length
         + s->accu_row_max.length + s->accu_row_shift.length + s->accu_col_max.length
         + s->accu_global.length + s->accu_mu_out.length + s->accu_nu_out.length;
}

static bool ensure_scale_buffer(id<MTLDevice> dev, id<MTLBuffer> __strong &buffer,
                                size_t size, MTLStorageMode storage) {
    if (buffer && buffer.length >= size) return true;
    if (size > dev.maxBufferLength) return false;
    buffer = nil;
    MTLResourceOptions options = (storage == MTLStorageModeShared)
        ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> larger = [dev newBufferWithLength:size options:options];
    if (!larger) return false;
    buffer = larger;
    return true;
}

static uint32_t reduction_span(const scale_input &p) {
    return (p.element_stride > p.vector_stride) ? scale_column_span : 1u;
}

static bool valid_strided_view(id<MTLDevice> dev,
                               const ozaki_metal_strided_view &v,
                               uint32_t vectors, uint32_t length) {
    if (!dev || !v.buf || vectors == 0u || length == 0u) return false;
    if (v.buf.device != dev ||
        v.buf.storageMode != MTLStorageModeShared ||
        !v.buf.contents) {
        return false;
    }
    if ((v.byte_offset % sizeof(double)) != 0) return false;
    const size_t buf_len = (size_t)v.buf.length;
    if (v.byte_offset >= buf_len) return false;
    const size_t avail_elems = (buf_len - v.byte_offset) / sizeof(double);
    if (avail_elems == 0) return false;
    const size_t v_span = (size_t)(vectors - 1u);
    const size_t e_span = (size_t)(length - 1u);
    if (v_span > 0 && v.vec_stride > (avail_elems - 1u) / v_span) return false;
    const size_t v_max = v_span * (size_t)v.vec_stride;
    if (v_max >= avail_elems) return false;
    const size_t rem = avail_elems - 1u - v_max;
    if (e_span > 0 && v.elem_stride > rem / e_span) return false;
    return true;
}

static bool valid_shared_shift_buf(id<MTLDevice> dev, id<MTLBuffer> buf, uint32_t count) {
    if (!dev || !buf || count == 0u) return false;
    if (buf.device != dev ||
        buf.storageMode != MTLStorageModeShared ||
        !buf.contents) {
        return false;
    }
    return (size_t)buf.length >= (size_t)count * sizeof(int32_t);
}

static void dispatch_scale_scan(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                id<MTLBuffer> values, size_t values_offset,
                                id<MTLBuffer> result, const scale_input &p) {
    const uint32_t span = reduction_span(p);
    [enc setComputePipelineState:pso];
    [enc setBuffer:values offset:values_offset atIndex:0];
    [enc setBuffer:result offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((p.vectors + span - 1) / span, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scale_threads, 1, 1)];
}

static void dispatch_finite_check(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                  const ozaki_metal_strided_view &view,
                                  id<MTLBuffer> flag_buf, uint32_t rows, uint32_t cols) {
    const finite_check_input p = {rows, cols, view.vec_stride, view.elem_stride};
    const bool rows_across = (p.col_stride > p.row_stride);
    const MTLSize grid = rows_across ? MTLSizeMake(rows, cols, 1)
                                     : MTLSizeMake(cols, rows, 1);
    [enc setComputePipelineState:pso];
    [enc setBuffer:view.buf offset:view.byte_offset atIndex:0];
    [enc setBuffer:flag_buf offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
}

static bool submit_scale_commands(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

static uint32_t choose_col_chunks(const ozaki_metal_scaling *s, const scale_input &p) {
    if (p.element_stride <= p.vector_stride) return 1u;
    if (!s->fast_stats_col_chunked || !s->fast_stats_col_reduce
            || s->fast_stats_col_chunked.maxTotalThreadsPerThreadgroup < scale_threads
            || s->fast_stats_col_reduce.maxTotalThreadsPerThreadgroup < scale_threads) {
        return 1u;
    }
    if (p.length >= 1024u && p.vectors >= 64u) return 8u;
    if (p.length >= 512u && p.vectors >= 64u) return 4u;
    if (p.length >= 256u && p.vectors >= 64u) return 2u;
    return 1u;
}

static bool can_use_row_u4(const ozaki_metal_scaling *s, const scale_input &p,
                           const ozaki_metal_strided_view &v) {
    return p.element_stride == 1u
        && p.element_stride <= p.vector_stride
        && (p.vector_stride & 1u) == 0u
        && (v.byte_offset & 15u) == 0u
        && s->fast_stats_row_u4 != nil
        && s->fast_stats_row_u4.maxTotalThreadsPerThreadgroup >= scale_threads;
}

static uint32_t compute_fast_lane_terms(
    const scale_input &p, bool row_u4, uint32_t chunks, uint32_t row_threads = scale_threads) {
    if (row_u4) {
        const uint32_t t = (row_threads > 0u) ? row_threads : scale_threads;
        const uint32_t pairs = p.length >> 1;
        return 2u * ((pairs + t - 1u) / t) + (p.length & 1u);
    }
    if (p.element_stride <= p.vector_stride) {
        return (p.length + scale_threads - 1u) / scale_threads;
    }
    if (chunks > 1u) {
        const uint32_t chunk_k = (p.length + chunks - 1u) / chunks;
        return (chunk_k + 7u) / 8u + chunks;
    }
    const uint32_t lanes = scale_threads / scale_column_span;
    return (p.length + lanes - 1u) / lanes;
}

static void dispatch_fast_scan_primary(
    id<MTLComputeCommandEncoder> enc, const ozaki_metal_scaling *s,
    const ozaki_metal_strided_view &v, id<MTLBuffer> scan_out, id<MTLBuffer> partials_out,
    const scale_input &p, bool row_u4, uint32_t chunks) {
    if (row_u4) {
        [enc setComputePipelineState:s->fast_stats_row_u4];
        [enc setBuffer:v.buf offset:v.byte_offset atIndex:0];
        [enc setBuffer:scan_out offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(p.vectors, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(scale_threads, 1, 1)];
        return;
    }
    if (chunks > 1u) {
        const uint32_t chunk_k = (p.length + chunks - 1u) / chunks;
        const scale_col_chunk_input cp = {
            p.vectors, p.length, p.element_stride, p.vector_stride, chunk_k, chunks
        };
        [enc setComputePipelineState:s->fast_stats_col_chunked];
        [enc setBuffer:v.buf offset:v.byte_offset atIndex:0];
        [enc setBuffer:partials_out offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.vectors + 31u) / 32u, chunks, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return;
    }
    dispatch_scale_scan(enc, s->fast_stats, v.buf, v.byte_offset, scan_out, p);
}

static void dispatch_fast_scan_col_reduce(
    id<MTLComputeCommandEncoder> enc, const ozaki_metal_scaling *s,
    id<MTLBuffer> partials, id<MTLBuffer> scan_out, const scale_input &p, uint32_t chunks) {
    const uint32_t chunk_k = (p.length + chunks - 1u) / chunks;
    const scale_col_chunk_input cp = {
        p.vectors, p.length, p.element_stride, p.vector_stride, chunk_k, chunks
    };
    [enc setComputePipelineState:s->fast_stats_col_reduce];
    [enc setBuffer:partials offset:0 atIndex:0];
    [enc setBuffer:scan_out offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(p.vectors, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(scale_threads, p.vectors), 1, 1)];
}

static scale_finalize_input make_finalize_input(
    uint32_t vectors, uint32_t length, uint32_t lane_terms, double log2_budget) {
    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const double gpu_rel_margin = 0x1p-21 * ((double)lane_terms + 16.0);
    const double host_margin = 0x1p-46 * (double)length + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);
    float inv_minus = 1.0f;
    float inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 4.0 * (double)length;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) {
        max_ns_f = std::nextafterf(max_ns_f, 0.0f);
    }
    const float fp32_margin = (float)(host_margin + 0x1p-20);
    return {
        vectors, half_int, half_frac, inv_minus, inv_plus,
        fp32_margin, max_ns_f, allow_gpu ? 1u : 0u
    };
}

static void dispatch_fast_finalize(
    id<MTLComputeCommandEncoder> enc, const ozaki_metal_scaling *s,
    id<MTLBuffer> scan_buf, id<MTLBuffer> shifts_buf, id<MTLBuffer> status_flag,
    const scale_finalize_input &fp) {
    [enc setComputePipelineState:s->fast_finalize];
    [enc setBuffer:scan_buf offset:0 atIndex:0];
    [enc setBuffer:shifts_buf offset:0 atIndex:1];
    [enc setBuffer:status_flag offset:0 atIndex:2];
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(fp.vectors, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(scale_threads, fp.vectors), 1, 1)];
}

static uint32_t finish_fast_scaling_with_terms(
    uint32_t vectors, uint32_t length, uint32_t vec_stride, uint32_t elem_stride,
    uint32_t lane_terms, const fast_scale_stats *gpu,
    const double *values, double log2_budget, int32_t *shifts) {
    uint32_t host_vectors = 0;

    /* Truncating a 53-bit significand to 24 contributes <2^-22 relative square error.
     * Positive FP32 accumulation adds at most lane_terms + 7 rounding steps and the
     * dropped terms total <K*2^-80. This margin encloses their combined error since
     * the exact scaled square sum is >=1. Only accept a shift when its floor is
     * invariant over the interval, leaving additional room for the CPU reference's
     * sequential FP64 sum and host log2/arithmetic. Ambiguous vectors replay the
     * original CPU method with its original order. */
    const double gpu_rel_margin = 0x1p-21 * ((double)lane_terms + 16.0);
    const double host_margin = 0x1p-46 * (double)length + 0x1p-32;
    for (uint32_t i = 0; i < vectors; i++) {
        const auto &stat = gpu[i];
        if (stat.exponent == zero_exponent && stat.norm_square == 0.0f) {
            shifts[i] = 0;
            continue;
        }

        const double norm_square = stat.norm_square;
        if (gpu_rel_margin < 0.25 && stat.exponent >= -1074 && stat.exponent <= 1023
                && norm_square >= 1.0 && norm_square <= 4.0 * (double)length) {
            const double bias = 0.5 * log2_budget - stat.exponent;
            const double low = std::floor(
                bias - 0.5 * std::log2(norm_square / (1.0 - gpu_rel_margin)) - host_margin);
            const double high = std::floor(
                bias - 0.5 * std::log2(norm_square / (1.0 + gpu_rel_margin)) + host_margin);
            if (low == high) {
                shifts[i] = (int32_t)low;
                continue;
            }
        }
        ++host_vectors;
        shifts[i] = ozaki_fast_shift_vector((int)length, values + (size_t)i * (size_t)vec_stride,
                                            elem_stride, log2_budget);
    }
    return host_vectors;
}

static int gpu_fast_shifts(ozaki_metal_scaling *s, id<MTLCommandQueue> queue,
                           const ozaki_metal_strided_view &a_view,
                           const ozaki_metal_strided_view &b_view,
                           const ozaki_metal_strided_view *opt_c_finite_view,
                           const scale_input &pa, const scale_input &pb, double log2_budget,
                           int32_t *mu, int32_t *nu, ozaki_metal_scaling_stats *stats,
                           bool reuse_fast_a) {
    const bool a_u4 = !reuse_fast_a && can_use_row_u4(s, pa, a_view);
    const bool b_u4 = can_use_row_u4(s, pb, b_view);
    const uint32_t a_chunks = reuse_fast_a || a_u4 ? 1u : choose_col_chunks(s, pa);
    const uint32_t b_chunks = b_u4 ? 1u : choose_col_chunks(s, pb);
    const size_t a_size = reuse_fast_a ? 0 : (size_t)pa.vectors * sizeof(fast_scale_stats);
    const size_t b_size = (size_t)pb.vectors * sizeof(fast_scale_stats);
    const size_t a_part_size = (a_chunks > 1u) ? ((size_t)a_chunks * a_size) : 0;
    const size_t b_part_size = (b_chunks > 1u) ? ((size_t)b_chunks * b_size) : 0;
    const size_t c_flag_size = opt_c_finite_view ? sizeof(uint32_t) : 0;
    if (!b_view.buf.contents
            || s->fast_stats.maxTotalThreadsPerThreadgroup < scale_threads
            || (!reuse_fast_a &&
                (!a_view.buf.contents ||
                 !ensure_scale_buffer(s->device, s->a_scan, a_size, MTLStorageModeShared)))
            || !ensure_scale_buffer(s->device, s->b_scan, b_size, MTLStorageModeShared)
            || (a_part_size > 0
                && !ensure_scale_buffer(s->device, s->a_partials, a_part_size, MTLStorageModePrivate))
            || (b_part_size > 0
                && !ensure_scale_buffer(s->device, s->b_partials, b_part_size, MTLStorageModePrivate))
            || (opt_c_finite_view &&
                (s->check_finite.maxTotalThreadsPerThreadgroup < scale_2d_threads
                 || !ensure_scale_buffer(s->device, s->nonfinite_flag, sizeof(uint32_t),
                                         MTLStorageModeShared)))) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    if (opt_c_finite_view) {
        *static_cast<uint32_t *>(s->nonfinite_flag.contents) = 0u;
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cb
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
    if (!enc) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    if (!reuse_fast_a) {
        dispatch_fast_scan_primary(enc, s, a_view, s->a_scan, s->a_partials, pa, a_u4, a_chunks);
    }
    dispatch_fast_scan_primary(enc, s, b_view, s->b_scan, s->b_partials, pb, b_u4, b_chunks);
    if (opt_c_finite_view) {
        dispatch_finite_check(enc, s->check_finite, *opt_c_finite_view,
                              s->nonfinite_flag, pa.vectors, pb.vectors);
    }
    [enc endEncoding];

    if (a_chunks > 1u || b_chunks > 1u) {
        id<MTLComputeCommandEncoder> red_enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!red_enc) return OZAKI_METAL_SCALING_ERROR;
        if (a_chunks > 1u) {
            dispatch_fast_scan_col_reduce(red_enc, s, s->a_partials, s->a_scan, pa, a_chunks);
        }
        if (b_chunks > 1u) {
            dispatch_fast_scan_col_reduce(red_enc, s, s->b_partials, s->b_scan, pb, b_chunks);
        }
        [red_enc endEncoding];
    }

    if (!submit_scale_commands(cb)) {
        return OZAKI_METAL_SCALING_ERROR;
    }

    const auto *a_stats = reuse_fast_a ? nullptr
        : static_cast<const fast_scale_stats *>(s->a_scan.contents);
    const auto *b_stats = static_cast<const fast_scale_stats *>(s->b_scan.contents);
    if (a_stats) {
        for (uint32_t i = 0; i < pa.vectors; ++i) {
            if (a_stats[i].exponent > 1023) return OZAKI_METAL_SCALING_NONFINITE;
        }
    }
    for (uint32_t j = 0; j < pb.vectors; ++j) {
        if (b_stats[j].exponent > 1023) return OZAKI_METAL_SCALING_NONFINITE;
    }
    if (opt_c_finite_view && *static_cast<const uint32_t *>(s->nonfinite_flag.contents) != 0u) {
        return OZAKI_METAL_SCALING_NONFINITE;
    }

    uint32_t host_a = 0;
    if (a_stats) {
        const auto *a_host = reinterpret_cast<const double *>(
            static_cast<const uint8_t *>(a_view.buf.contents) + a_view.byte_offset);
        const uint32_t a_terms = compute_fast_lane_terms(pa, a_u4, a_chunks);
        host_a = finish_fast_scaling_with_terms(
            pa.vectors, pa.length, pa.vector_stride, pa.element_stride, a_terms,
            a_stats, a_host, log2_budget, mu);
    }
    const auto *b_host = reinterpret_cast<const double *>(
        static_cast<const uint8_t *>(b_view.buf.contents) + b_view.byte_offset);
    const uint32_t b_terms = compute_fast_lane_terms(pb, b_u4, b_chunks);
    uint32_t host_b = finish_fast_scaling_with_terms(
        pb.vectors, pb.length, pb.vector_stride, pb.element_stride, b_terms,
        b_stats, b_host, log2_budget, nu);
    if (stats) *stats = {a_size + b_size + a_part_size + b_part_size + c_flag_size, host_a + host_b};
    return OZAKI_METAL_SCALING_OK;
}

int ozaki_metal_encode_fast_shifts_cb(
    ozaki_metal_scaling *s, id<MTLCommandBuffer> cb,
    int M, int N, int K,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view,
    const ozaki_moduli_table_t *table,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    ozaki_metal_fast_scale_plan *out_plan) {
    if (out_plan) *out_plan = {};
    if (!s || !cb || !table || !buf_mu || !buf_nu || !out_plan
            || M <= 0 || N <= 0 || K <= 0 || !a_view.buf || !b_view.buf
            || !s->fast_finalize || s->fast_finalize.maxTotalThreadsPerThreadgroup < scale_threads
            || !s->fast_stats || s->fast_stats.maxTotalThreadsPerThreadgroup < scale_threads) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }
    if (cb.device != s->device
            || !valid_strided_view(s->device, a_view, (uint32_t)M, (uint32_t)K)
            || !valid_strided_view(s->device, b_view, (uint32_t)N, (uint32_t)K)
            || (opt_c_finite_view
                && !valid_strided_view(s->device, *opt_c_finite_view, (uint32_t)M, (uint32_t)N))
            || !valid_shared_shift_buf(s->device, buf_mu, (uint32_t)M)
            || !valid_shared_shift_buf(s->device, buf_nu, (uint32_t)N)) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const double log2_budget = ozaki_scaling_log2_budget(table);
    if (!std::isfinite(log2_budget)) return OZAKI_METAL_SCALING_FALLBACK;

    const scale_input pa = {(uint32_t)M, (uint32_t)K, a_view.elem_stride, a_view.vec_stride, 0, 0};
    const scale_input pb = {(uint32_t)N, (uint32_t)K, b_view.elem_stride, b_view.vec_stride, 0, 0};
    const bool a_u4 = can_use_row_u4(s, pa, a_view);
    const bool b_u4 = can_use_row_u4(s, pb, b_view);
    const uint32_t a_chunks = a_u4 ? 1u : choose_col_chunks(s, pa);
    const uint32_t b_chunks = b_u4 ? 1u : choose_col_chunks(s, pb);

    const size_t a_size = (size_t)pa.vectors * sizeof(fast_scale_stats);
    const size_t b_size = (size_t)pb.vectors * sizeof(fast_scale_stats);
    const size_t a_part_size = (a_chunks > 1u) ? ((size_t)a_chunks * a_size) : 0;
    const size_t b_part_size = (b_chunks > 1u) ? ((size_t)b_chunks * b_size) : 0;

    if (!ensure_scale_buffer(s->device, s->a_scan, a_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->b_scan, b_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->nonfinite_flag, sizeof(uint32_t),
                                    MTLStorageModeShared)
            || (a_part_size > 0
                && !ensure_scale_buffer(s->device, s->a_partials, a_part_size, MTLStorageModePrivate))
            || (b_part_size > 0
                && !ensure_scale_buffer(s->device, s->b_partials, b_part_size, MTLStorageModePrivate))
            || (opt_c_finite_view && s->check_finite.maxTotalThreadsPerThreadgroup < scale_2d_threads)) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    *static_cast<uint32_t *>(s->nonfinite_flag.contents) = 0u;

    id<MTLComputeCommandEncoder> scan_enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!scan_enc) return OZAKI_METAL_SCALING_ERROR;
    dispatch_fast_scan_primary(scan_enc, s, a_view, s->a_scan, s->a_partials, pa, a_u4, a_chunks);
    dispatch_fast_scan_primary(scan_enc, s, b_view, s->b_scan, s->b_partials, pb, b_u4, b_chunks);
    if (opt_c_finite_view) {
        dispatch_finite_check(scan_enc, s->check_finite, *opt_c_finite_view,
                              s->nonfinite_flag, pa.vectors, pb.vectors);
    }
    [scan_enc endEncoding];

    if (a_chunks > 1u || b_chunks > 1u) {
        id<MTLComputeCommandEncoder> red_enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!red_enc) return OZAKI_METAL_SCALING_ERROR;
        if (a_chunks > 1u) {
            dispatch_fast_scan_col_reduce(red_enc, s, s->a_partials, s->a_scan, pa, a_chunks);
        }
        if (b_chunks > 1u) {
            dispatch_fast_scan_col_reduce(red_enc, s, s->b_partials, s->b_scan, pb, b_chunks);
        }
        [red_enc endEncoding];
    }

    const uint32_t a_terms = compute_fast_lane_terms(pa, a_u4, a_chunks);
    const uint32_t b_terms = compute_fast_lane_terms(pb, b_u4, b_chunks);
    const scale_finalize_input fa = make_finalize_input(pa.vectors, pa.length, a_terms, log2_budget);
    const scale_finalize_input fb = make_finalize_input(pb.vectors, pb.length, b_terms, log2_budget);

    id<MTLComputeCommandEncoder> fin_enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!fin_enc) return OZAKI_METAL_SCALING_ERROR;
    dispatch_fast_finalize(fin_enc, s, s->a_scan, buf_mu, s->nonfinite_flag, fa);
    dispatch_fast_finalize(fin_enc, s, s->b_scan, buf_nu, s->nonfinite_flag, fb);
    [fin_enc endEncoding];

    out_plan->valid = true;
    out_plan->a_vectors = pa.vectors;
    out_plan->b_vectors = pb.vectors;
    out_plan->length = pa.length;
    out_plan->a_elem_stride = pa.element_stride;
    out_plan->a_vec_stride = pa.vector_stride;
    out_plan->b_elem_stride = pb.element_stride;
    out_plan->b_vec_stride = pb.vector_stride;
    out_plan->a_lane_terms = a_terms;
    out_plan->b_lane_terms = b_terms;
    out_plan->log2_budget = log2_budget;
    out_plan->active_bytes = a_size + b_size + a_part_size + b_part_size + sizeof(uint32_t);
    out_plan->status_flag = s->nonfinite_flag;
    return OZAKI_METAL_SCALING_OK;
}

int ozaki_metal_resolve_fast_shifts_cb(
    ozaki_metal_scaling *s,
    const ozaki_metal_fast_scale_plan &plan,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    int32_t *mu, int32_t *nu,
    ozaki_metal_scaling_stats *stats) {
    if (stats) *stats = {plan.active_bytes, 0};
    if (!s || !plan.valid || !plan.status_flag) return OZAKI_METAL_SCALING_ERROR;
    const uint32_t flag = *static_cast<const uint32_t *>(plan.status_flag.contents);
    if (flag == 0u) {
        return OZAKI_METAL_SCALING_OK;
    }
    if ((flag & 1u) != 0u) {
        return OZAKI_METAL_SCALING_NONFINITE;
    }
    /* Finite, but >=1 vector was near a floor boundary or exceeded fast margin:
     * run exact host resolution over GPU stats and replay encode/GEMM/CRT. */
    if (!mu || !nu
            || !valid_strided_view(s->device, a_view, plan.a_vectors, plan.length)
            || !valid_strided_view(s->device, b_view, plan.b_vectors, plan.length)) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const auto *a_stats = static_cast<const fast_scale_stats *>(s->a_scan.contents);
    const auto *b_stats = static_cast<const fast_scale_stats *>(s->b_scan.contents);
    const auto *a_host = reinterpret_cast<const double *>(
        static_cast<const uint8_t *>(a_view.buf.contents) + a_view.byte_offset);
    const auto *b_host = reinterpret_cast<const double *>(
        static_cast<const uint8_t *>(b_view.buf.contents) + b_view.byte_offset);
    const uint32_t host_a = finish_fast_scaling_with_terms(
        plan.a_vectors, plan.length, plan.a_vec_stride, plan.a_elem_stride,
        plan.a_lane_terms, a_stats, a_host, plan.log2_budget, mu);
    const uint32_t host_b = finish_fast_scaling_with_terms(
        plan.b_vectors, plan.length, plan.b_vec_stride, plan.b_elem_stride,
        plan.b_lane_terms, b_stats, b_host, plan.log2_budget, nu);
    if (stats) *stats = {plan.active_bytes, host_a + host_b};
    return OZAKI_METAL_SCALING_AMBIGUOUS;
}

int ozaki_metal_prepare_fused_plan(
    ozaki_metal_scaling *s,
    int M, int N, int K, int M_pad, int N_pad, int K_pad, int mod_s,
    uint32_t a_vec_stride, uint32_t b_vec_stride, uint32_t b_elem_stride,
    size_t b_byte_offset,
    bool b_on_cpu, bool b_fused_direct,
    const ozaki_moduli_table_t *table,
    ozaki_metal_fast_scale_plan *out_plan,
    ozaki_mtl_fused_se_params_t *out_fused_a,
    ozaki_mtl_fused_se_params_t *out_fused_b,
    id<MTLBuffer> __strong *out_a_scan,
    id<MTLBuffer> __strong *out_b_scan,
    uint32_t a_fused_threads) {
    if (out_plan) *out_plan = {};
    if (out_fused_a) *out_fused_a = {};
    if (out_fused_b) *out_fused_b = {};
    if (out_a_scan) *out_a_scan = nil;
    if (out_b_scan) *out_b_scan = nil;
    if (!s || !s->device || !table || !out_plan || !out_fused_a || !out_a_scan
            || (b_fused_direct && (!out_fused_b || !out_b_scan))
            || M <= 0 || N <= 0 || K <= 0 || M_pad < M || N_pad < N || K_pad < K || mod_s <= 0) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }
    if (!b_on_cpu && !b_fused_direct
            && (!s->fast_finalize || s->fast_finalize.maxTotalThreadsPerThreadgroup < scale_threads
                || !s->fast_stats || s->fast_stats.maxTotalThreadsPerThreadgroup < scale_threads)) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }
    const double log2_budget = ozaki_scaling_log2_budget(table);
    if (!std::isfinite(log2_budget)) return OZAKI_METAL_SCALING_FALLBACK;

    const scale_input pa = {(uint32_t)M, (uint32_t)K, 1u, a_vec_stride, 0, 0};
    const scale_input pb = {(uint32_t)N, (uint32_t)K, b_elem_stride, b_vec_stride, 0, 0};
    const uint32_t a_threads = (a_fused_threads > 0u) ? a_fused_threads : scale_threads;
    const uint32_t a_terms = compute_fast_lane_terms(pa, true, 1u, a_threads);
    const bool b_row_u4 = b_fused_direct
        || (!b_on_cpu && pb.element_stride == 1u && pb.element_stride <= pb.vector_stride
            && (pb.vector_stride & 1u) == 0u && (b_byte_offset & 15u) == 0u
            && s->fast_stats_row_u4 != nil
            && s->fast_stats_row_u4.maxTotalThreadsPerThreadgroup >= scale_threads);
    const uint32_t b_chunks = (b_on_cpu || b_row_u4) ? 1u : choose_col_chunks(s, pb);
    const uint32_t b_terms = b_on_cpu ? 0u : compute_fast_lane_terms(pb, b_row_u4, b_chunks);

    const size_t a_size = (size_t)pa.vectors * sizeof(fast_scale_stats);
    const size_t b_size = b_on_cpu ? 0u : ((size_t)pb.vectors * sizeof(fast_scale_stats));
    const size_t b_part_size = (!b_on_cpu && b_chunks > 1u) ? ((size_t)b_chunks * b_size) : 0u;

    if (!ensure_scale_buffer(s->device, s->a_scan, a_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->nonfinite_flag, sizeof(uint32_t),
                                    MTLStorageModeShared)
            || (b_size > 0 && !ensure_scale_buffer(s->device, s->b_scan, b_size, MTLStorageModeShared))
            || (b_part_size > 0
                && !ensure_scale_buffer(s->device, s->b_partials, b_part_size, MTLStorageModePrivate))) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    *static_cast<uint32_t *>(s->nonfinite_flag.contents) = 0u;

    const scale_finalize_input fa = make_finalize_input(pa.vectors, pa.length, a_terms, log2_budget);
    out_fused_a->rows = (uint32_t)M;
    out_fused_a->cols = (uint32_t)K;
    out_fused_a->rows_pad = (uint32_t)M_pad;
    out_fused_a->cols_pad = (uint32_t)K_pad;
    out_fused_a->row_offset = 0u;
    out_fused_a->total_rows = (uint32_t)M;
    out_fused_a->vec_stride = a_vec_stride;
    out_fused_a->s = (uint32_t)mod_s;
    out_fused_a->half_budget_int = fa.half_budget_int;
    out_fused_a->half_budget_frac = fa.half_budget_frac;
    out_fused_a->inv_one_minus_margin = fa.inv_one_minus_margin;
    out_fused_a->inv_one_plus_margin = fa.inv_one_plus_margin;
    out_fused_a->fp32_margin = fa.fp32_margin;
    out_fused_a->max_norm_square = fa.max_norm_square;
    out_fused_a->allow_gpu_accept = fa.allow_gpu_accept;
    out_fused_a->pad0 = 0u;

    if (b_fused_direct && out_fused_b) {
        const scale_finalize_input fb = make_finalize_input(pb.vectors, pb.length, b_terms, log2_budget);
        out_fused_b->rows = (uint32_t)N;
        out_fused_b->cols = (uint32_t)K;
        out_fused_b->rows_pad = (uint32_t)N_pad;
        out_fused_b->cols_pad = (uint32_t)K_pad;
        out_fused_b->row_offset = 0u;
        out_fused_b->total_rows = (uint32_t)N;
        out_fused_b->vec_stride = b_vec_stride;
        out_fused_b->s = (uint32_t)mod_s;
        out_fused_b->half_budget_int = fb.half_budget_int;
        out_fused_b->half_budget_frac = fb.half_budget_frac;
        out_fused_b->inv_one_minus_margin = fb.inv_one_minus_margin;
        out_fused_b->inv_one_plus_margin = fb.inv_one_plus_margin;
        out_fused_b->fp32_margin = fb.fp32_margin;
        out_fused_b->max_norm_square = fb.max_norm_square;
        out_fused_b->allow_gpu_accept = fb.allow_gpu_accept;
        out_fused_b->pad0 = 0u;
    }

    out_plan->valid = true;
    out_plan->a_vectors = pa.vectors;
    out_plan->b_vectors = pb.vectors;
    out_plan->length = pa.length;
    out_plan->a_elem_stride = 1u;
    out_plan->a_vec_stride = a_vec_stride;
    out_plan->b_elem_stride = b_elem_stride;
    out_plan->b_vec_stride = b_vec_stride;
    out_plan->a_lane_terms = a_terms;
    out_plan->b_lane_terms = b_terms;
    out_plan->log2_budget = log2_budget;
    out_plan->active_bytes = a_size + b_size + b_part_size + sizeof(uint32_t);
    out_plan->status_flag = s->nonfinite_flag;
    *out_a_scan = s->a_scan;
    if (out_b_scan && !b_on_cpu) *out_b_scan = s->b_scan;
    return OZAKI_METAL_SCALING_OK;
}

int ozaki_metal_encode_fast_b_only_cb(
    ozaki_metal_scaling *s, id<MTLCommandBuffer> cb,
    const ozaki_metal_fast_scale_plan &plan,
    const ozaki_metal_strided_view &b_view,
    id<MTLBuffer> buf_nu) {
    if (!s || !s->device || !cb || cb.device != s->device
            || !plan.valid || !plan.status_flag
            || plan.status_flag.device != s->device
            || plan.status_flag.storageMode != MTLStorageModeShared
            || !plan.status_flag.contents
            || plan.status_flag.length < sizeof(uint32_t)
            || !valid_strided_view(s->device, b_view, plan.b_vectors, plan.length)
            || b_view.vec_stride != plan.b_vec_stride
            || b_view.elem_stride != plan.b_elem_stride
            || !valid_shared_shift_buf(s->device, buf_nu, plan.b_vectors)) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const scale_input pb = {
        plan.b_vectors, plan.length, plan.b_elem_stride, plan.b_vec_stride, 0, 0
    };
    const bool b_u4 = can_use_row_u4(s, pb, b_view);
    const uint32_t b_chunks = b_u4 ? 1u : choose_col_chunks(s, pb);
    const size_t b_size = (size_t)plan.b_vectors * sizeof(fast_scale_stats);
    if (!s->b_scan || s->b_scan.length < b_size
            || (b_chunks > 1u && (!s->b_partials || s->b_partials.length < (size_t)b_chunks * b_size))) {
        return OZAKI_METAL_SCALING_ERROR;
    }

    id<MTLComputeCommandEncoder> scan_enc = [cb computeCommandEncoder];
    if (!scan_enc) return OZAKI_METAL_SCALING_ERROR;
    dispatch_fast_scan_primary(scan_enc, s, b_view, s->b_scan, s->b_partials, pb, b_u4, b_chunks);
    [scan_enc endEncoding];

    if (b_chunks > 1u) {
        id<MTLComputeCommandEncoder> red_enc = [cb computeCommandEncoder];
        if (!red_enc) return OZAKI_METAL_SCALING_ERROR;
        dispatch_fast_scan_col_reduce(red_enc, s, s->b_partials, s->b_scan, pb, b_chunks);
        [red_enc endEncoding];
    }

    const scale_finalize_input fb = make_finalize_input(
        pb.vectors, pb.length, plan.b_lane_terms, plan.log2_budget);
    id<MTLComputeCommandEncoder> fin_enc = [cb computeCommandEncoder];
    if (!fin_enc) return OZAKI_METAL_SCALING_ERROR;
    dispatch_fast_finalize(fin_enc, s, s->b_scan, buf_nu, plan.status_flag, fb);
    [fin_enc endEncoding];
    return OZAKI_METAL_SCALING_OK;
}

int ozaki_metal_resolve_fast_shifts_partial(
    ozaki_metal_scaling *s,
    const ozaki_metal_fast_scale_plan &plan,
    const double *a_host,
    const double *b_host,
    bool b_resolved_on_cpu,
    int32_t *mu, int32_t *nu,
    ozaki_metal_scaling_stats *stats) {
    if (stats) *stats = {plan.active_bytes, 0};
    if (!s || !s->device || !plan.valid || !plan.status_flag
            || plan.status_flag.device != s->device
            || plan.status_flag.storageMode != MTLStorageModeShared
            || !plan.status_flag.contents
            || plan.status_flag.length < sizeof(uint32_t)) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const uint32_t flag = *static_cast<const uint32_t *>(plan.status_flag.contents);
    if (flag == 0u) {
        return OZAKI_METAL_SCALING_OK;
    }
    if ((flag & 1u) != 0u) {
        return OZAKI_METAL_SCALING_NONFINITE;
    }
    if (!a_host || !mu || !s->a_scan || !s->a_scan.contents
            || (!b_resolved_on_cpu && (!b_host || !nu || !s->b_scan || !s->b_scan.contents))) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const auto *a_stats = static_cast<const fast_scale_stats *>(s->a_scan.contents);
    const uint32_t host_a = finish_fast_scaling_with_terms(
        plan.a_vectors, plan.length, plan.a_vec_stride, plan.a_elem_stride,
        plan.a_lane_terms, a_stats, a_host, plan.log2_budget, mu);
    uint32_t host_b = 0;
    if (!b_resolved_on_cpu) {
        const auto *b_stats = static_cast<const fast_scale_stats *>(s->b_scan.contents);
        host_b = finish_fast_scaling_with_terms(
            plan.b_vectors, plan.length, plan.b_vec_stride, plan.b_elem_stride,
            plan.b_lane_terms, b_stats, b_host, plan.log2_budget, nu);
    }
    if (stats) *stats = {plan.active_bytes, host_a + host_b};
    return OZAKI_METAL_SCALING_AMBIGUOUS;
}

static void dispatch_accu_quantization(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                       id<MTLBuffer> values, size_t values_offset,
                                       id<MTLBuffer> shifts, id<MTLBuffer> result,
                                       const scale_input &p) {
    const bool vectors_across = (p.element_stride > p.vector_stride);
    const MTLSize grid = vectors_across ? MTLSizeMake(p.vectors_padded, p.length_padded, 1)
                                        : MTLSizeMake(p.length_padded, p.vectors_padded, 1);
    [enc setComputePipelineState:pso];
    [enc setBuffer:values offset:values_offset atIndex:0];
    [enc setBuffer:shifts offset:0 atIndex:1];
    [enc setBuffer:result offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
}

static bool encode_accu_add_block(id<MTLCommandBuffer> cb, const ozaki_metal_scaling *s,
                                  size_t count, uint32_t accumulate) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:s->accu_add_block];
    [enc setBuffer:s->partial offset:0 atIndex:0];
    [enc setBuffer:s->bound offset:0 atIndex:1];
    [enc setBytes:&accumulate length:sizeof(accumulate) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(s->accu_add_block.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    return true;
}

static uint32_t round_scale_dim(uint32_t v, uint32_t tile) {
    return ((v + tile - 1) / tile) * tile;
}

static uint32_t choose_accu_col_chunks(uint32_t M, uint32_t N) {
    if (M >= 1024u && N >= 32u) return 16u;
    if (M >= 512u && N >= 32u) return 8u;
    if (M >= 256u && N >= 32u) return 4u;
    if (M >= 128u && N >= 32u) return 2u;
    return 1u;
}

static accu_reduce_input make_accu_reduce_input(
    uint32_t M, uint32_t N, double log2_budget, bool is_u64) {
    const bool allow_gpu = std::isfinite(log2_budget) && std::fabs(log2_budget) <= 1e6;
    int32_t budget_int = 0;
    float budget_frac = 0.0f;
    if (allow_gpu) {
        const double fl = std::floor(log2_budget);
        budget_int = (int32_t)fl;
        budget_frac = (float)(log2_budget - fl);
    }
    /* Covers budget_frac FP32 rounding (<= 2^-24), MSL safe-math log2 (<= 3 ULP),
     * FP32 subtraction rounding (<= 2*2^-24), and host FP64 log2(u)+S rounding. */
    const float fp32_margin = 0x1p-20f;
    return {
        M, N, budget_int, budget_frac, fp32_margin,
        allow_gpu ? 1u : 0u, is_u64 ? 1u : 0u, 0u
    };
}

static bool has_accu_reduce_psos(const ozaki_metal_scaling *s, bool use_i32_fast) {
    if (!s || !s->accu_exponents || !s->accu_quantize || !s->accu_row_shifts || !s->accu_col_reduce) {
        return false;
    }
    if (s->accu_exponents.maxTotalThreadsPerThreadgroup < scale_threads
            || s->accu_quantize.maxTotalThreadsPerThreadgroup < scale_2d_threads
            || s->accu_row_shifts.maxTotalThreadsPerThreadgroup < scale_threads
            || s->accu_col_reduce.maxTotalThreadsPerThreadgroup < scale_threads) {
        return false;
    }
    if (use_i32_fast) {
        return s->accu_row_max_i32 != nil
            && s->accu_col_chunked_i32 != nil
            && s->accu_row_max_i32.maxTotalThreadsPerThreadgroup >= scale_threads
            && s->accu_col_chunked_i32.maxTotalThreadsPerThreadgroup >= scale_threads;
    }
    return s->accu_add_block != nil
        && s->accu_row_max_u64 != nil
        && s->accu_col_chunked_u64 != nil
        && s->accu_row_max_u64.maxTotalThreadsPerThreadgroup >= scale_threads
        && s->accu_col_chunked_u64.maxTotalThreadsPerThreadgroup >= scale_threads;
}

static int encode_accu_shifts_core(
    ozaki_metal_scaling *s, id<MTLCommandBuffer> cb,
    id<MTLComputePipelineState> pso_gemm_raw_block,
    int sm, int sn, int nsg, int max_safe_k_block,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view,
    scale_input pa, scale_input pb, double log2_budget,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    size_t extra_active_bytes,
    ozaki_metal_accu_scale_plan *out_plan) {
    if (out_plan) *out_plan = {};
    if (!s || !cb || !pso_gemm_raw_block || !buf_mu || !buf_nu || !out_plan
            || sm <= 0 || sn <= 0 || nsg <= 0 || max_safe_k_block < 32
            || (opt_c_finite_view
                && (!s->check_finite || s->check_finite.maxTotalThreadsPerThreadgroup < scale_2d_threads))) {
        ozaki_metal_scaling_trim(s);
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    pa.vectors_padded = round_scale_dim(pa.vectors, (uint32_t)sm);
    pb.vectors_padded = round_scale_dim(pb.vectors, (uint32_t)sn);
    pa.length_padded = pb.length_padded = round_scale_dim(pa.length, 32);
    const size_t count = (size_t)pa.vectors * (size_t)pb.vectors;
    if (pa.vectors_padded > INT_MAX || pb.vectors_padded > INT_MAX
            || pa.length_padded > INT_MAX || count > UINT32_MAX
            || (int64_t)pa.vectors_padded * (int64_t)pa.length_padded > INT32_MAX
            || (int64_t)pb.vectors_padded * (int64_t)pb.length_padded > INT32_MAX) {
        ozaki_metal_scaling_trim(s);
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    const int kb = std::min(max_safe_k_block, 65536) / 32 * 32;
    const int k_padded = (int)pa.length_padded;
    /* For K <= 65536 and single safe K-block, coarse quantized entries <= 128 guarantee
     * U_ij <= 65536 * 128^2 = 2^30 < INT32_MAX, so s->partial holds exact U with zero
     * overflow, avoiding s->bound and accu_add_block completely. */
    const bool use_i32_fast = (pa.length <= 65536u) && (k_padded <= kb);
    if (!has_accu_reduce_psos(s, use_i32_fast)) {
        ozaki_metal_scaling_trim(s);
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    const uint32_t col_chunks = choose_accu_col_chunks(pa.vectors, pb.vectors);
    const uint32_t chunk_m = (pa.vectors + col_chunks - 1u) / col_chunks;

    const size_t a_scan_size = (size_t)pa.vectors * sizeof(int32_t);
    const size_t b_scan_size = (size_t)pb.vectors * sizeof(int32_t);
    const size_t a_size = (size_t)pa.vectors_padded * (size_t)pa.length_padded;
    const size_t b_size = (size_t)pb.vectors_padded * (size_t)pb.length_padded;
    const size_t partial_size = count * sizeof(int32_t);
    const size_t bound_size = use_i32_fast ? 0u : (count * sizeof(uint64_t));
    const size_t row_max_size = (size_t)pa.vectors * sizeof(uint64_t);
    const size_t row_shift_size = (size_t)pa.vectors * sizeof(int32_t);
    const size_t col_partials_size = (size_t)col_chunks * (size_t)pb.vectors * sizeof(uint64_t);
    const size_t col_max_size = (size_t)pb.vectors * sizeof(uint64_t);
    const size_t global_size = sizeof(accu_global_state);
    const size_t flag_size = sizeof(uint32_t);

    const size_t max_buf = (size_t)s->device.maxBufferLength;
    const uint64_t rec_ws = (uint64_t)s->device.recommendedMaxWorkingSetSize;
    const uint64_t default_budget = (rec_ws > 0ULL) ? ((rec_ws / 4ULL) * 3ULL) : UINT64_MAX;
    const uint64_t total_accu_bytes =
        (uint64_t)a_scan_size + (uint64_t)b_scan_size + (uint64_t)a_size + (uint64_t)b_size +
        (uint64_t)partial_size + (uint64_t)bound_size + (uint64_t)row_max_size +
        (uint64_t)row_shift_size + (uint64_t)col_partials_size + (uint64_t)col_max_size +
        (uint64_t)global_size + (uint64_t)flag_size + (uint64_t)extra_active_bytes;
    if (a_scan_size > max_buf || b_scan_size > max_buf ||
            a_size > max_buf || b_size > max_buf ||
            partial_size > max_buf || bound_size > max_buf ||
            row_max_size > max_buf || row_shift_size > max_buf ||
            col_partials_size > max_buf || col_max_size > max_buf ||
            (default_budget != UINT64_MAX && total_accu_bytes > default_budget)) {
        ozaki_metal_scaling_trim(s);
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    if (!ensure_scale_buffer(s->device, s->a_scan, a_scan_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->b_scan, b_scan_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->a_coarse, a_size, MTLStorageModePrivate)
            || !ensure_scale_buffer(s->device, s->b_coarse, b_size, MTLStorageModePrivate)
            || !ensure_scale_buffer(s->device, s->partial, partial_size, MTLStorageModePrivate)
            || (bound_size > 0
                && !ensure_scale_buffer(s->device, s->bound, bound_size, MTLStorageModePrivate))
            || !ensure_scale_buffer(s->device, s->accu_row_max, row_max_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->accu_row_shift, row_shift_size, MTLStorageModePrivate)
            || !ensure_scale_buffer(s->device, s->b_partials, col_partials_size, MTLStorageModePrivate)
            || !ensure_scale_buffer(s->device, s->accu_col_max, col_max_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->accu_global, global_size, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->nonfinite_flag, flag_size, MTLStorageModeShared)) {
        /* Release any partially allocated GPU ACCU buffers before host fallback
         * so GPU scratch and host ACCU scratch never coexist. */
        ozaki_metal_scaling_trim(s);
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    *static_cast<uint32_t *>(s->nonfinite_flag.contents) = 0u;

    /* 1. Coarse exponents (A & B) + optional pre-write C0 finiteness check (concurrent). */
    id<MTLComputeCommandEncoder> scan_enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!scan_enc) return OZAKI_METAL_SCALING_ERROR;
    dispatch_scale_scan(scan_enc, s->accu_exponents, a_view.buf, a_view.byte_offset, s->a_scan, pa);
    dispatch_scale_scan(scan_enc, s->accu_exponents, b_view.buf, b_view.byte_offset, s->b_scan, pb);
    if (opt_c_finite_view) {
        dispatch_finite_check(scan_enc, s->check_finite, *opt_c_finite_view,
                              s->nonfinite_flag, pa.vectors, pb.vectors);
    }
    [scan_enc endEncoding];

    /* 2. Coarse INT8 quantization of A & B (concurrent). */
    id<MTLComputeCommandEncoder> quant_enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!quant_enc) return OZAKI_METAL_SCALING_ERROR;
    dispatch_accu_quantization(quant_enc, s->accu_quantize, a_view.buf, a_view.byte_offset,
                               s->a_scan, s->a_coarse, pa);
    dispatch_accu_quantization(quant_enc, s->accu_quantize, b_view.buf, b_view.byte_offset,
                               s->b_scan, s->b_coarse, pb);
    [quant_enc endEncoding];

    /* 3. Coarse INT8 GEMM (single K-block int32 fast path vs multi-K-block uint64 path). */
    for (int k0 = 0; k0 < k_padded;) {
        const int k_len = std::min(kb, k_padded - k0);
        ozaki_mtl_gemm_params_t gp = {};
        gp.M = (int32_t)pa.vectors;
        gp.N = (int32_t)pb.vectors;
        gp.M_pad = (int32_t)pa.vectors_padded;
        gp.N_pad = (int32_t)pb.vectors_padded;
        gp.K_pad = k_padded;
        gp.k_offset = k0;
        gp.k_len = k_len;
        if (!ozaki_metal_encode_raw_k_block(cb, pso_gemm_raw_block, sm, sn, nsg, 1,
                                            s->a_coarse, s->b_coarse, s->partial, gp)) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        if (!use_i32_fast && !encode_accu_add_block(cb, s, count, k0 != 0 ? 1U : 0U)) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        k0 += k_len;
    }

    const accu_reduce_input rp = make_accu_reduce_input(pa.vectors, pb.vectors, log2_budget, !use_i32_fast);
    const accu_col_chunk_input cp = {pa.vectors, pb.vectors, chunk_m, col_chunks};

    /* 4. Per-row max over U (int32 partial or uint64 bound). */
    id<MTLComputeCommandEncoder> rmax_enc = [cb computeCommandEncoder];
    if (!rmax_enc) return OZAKI_METAL_SCALING_ERROR;
    [rmax_enc setComputePipelineState:use_i32_fast ? s->accu_row_max_i32 : s->accu_row_max_u64];
    [rmax_enc setBuffer:use_i32_fast ? s->partial : s->bound offset:0 atIndex:0];
    [rmax_enc setBuffer:s->accu_row_max offset:0 atIndex:1];
    [rmax_enc setBytes:&rp length:sizeof(rp) atIndex:2];
    [rmax_enc dispatchThreadgroups:MTLSizeMake(pa.vectors, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(scale_threads, 1, 1)];
    [rmax_enc endEncoding];

    /* 5. Global max_U -> k0 -> row shifts (mu_tmp + k0), final mu, and A/B non-finite check. */
    id<MTLComputeCommandEncoder> rsh_enc = [cb computeCommandEncoder];
    if (!rsh_enc) return OZAKI_METAL_SCALING_ERROR;
    [rsh_enc setComputePipelineState:s->accu_row_shifts];
    [rsh_enc setBuffer:s->accu_row_max offset:0 atIndex:0];
    [rsh_enc setBuffer:s->a_scan offset:0 atIndex:1];
    [rsh_enc setBuffer:s->b_scan offset:0 atIndex:2];
    [rsh_enc setBuffer:s->accu_row_shift offset:0 atIndex:3];
    [rsh_enc setBuffer:buf_mu offset:0 atIndex:4];
    [rsh_enc setBuffer:s->accu_global offset:0 atIndex:5];
    [rsh_enc setBuffer:s->nonfinite_flag offset:0 atIndex:6];
    [rsh_enc setBytes:&rp length:sizeof(rp) atIndex:7];
    [rsh_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(scale_threads, 1, 1)];
    [rsh_enc endEncoding];

    /* 6. 2D coalesced chunked column reduction over U. */
    id<MTLComputeCommandEncoder> cchk_enc = [cb computeCommandEncoder];
    if (!cchk_enc) return OZAKI_METAL_SCALING_ERROR;
    [cchk_enc setComputePipelineState:use_i32_fast ? s->accu_col_chunked_i32 : s->accu_col_chunked_u64];
    [cchk_enc setBuffer:use_i32_fast ? s->partial : s->bound offset:0 atIndex:0];
    [cchk_enc setBuffer:s->accu_row_shift offset:0 atIndex:1];
    [cchk_enc setBuffer:s->b_partials offset:0 atIndex:2];
    [cchk_enc setBytes:&cp length:sizeof(cp) atIndex:3];
    [cchk_enc dispatchThreadgroups:MTLSizeMake((pb.vectors + 31u) / 32u, col_chunks, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [cchk_enc endEncoding];

    /* 7. Final column reduction -> nu[j] (with interval-certified ambiguity detection). */
    id<MTLComputeCommandEncoder> cred_enc = [cb computeCommandEncoder];
    if (!cred_enc) return OZAKI_METAL_SCALING_ERROR;
    [cred_enc setComputePipelineState:s->accu_col_reduce];
    [cred_enc setBuffer:s->b_partials offset:0 atIndex:0];
    [cred_enc setBuffer:s->b_scan offset:0 atIndex:1];
    [cred_enc setBuffer:s->accu_global offset:0 atIndex:2];
    [cred_enc setBuffer:s->accu_col_max offset:0 atIndex:3];
    [cred_enc setBuffer:buf_nu offset:0 atIndex:4];
    [cred_enc setBuffer:s->nonfinite_flag offset:0 atIndex:5];
    [cred_enc setBytes:&rp length:sizeof(rp) atIndex:6];
    [cred_enc setBytes:&cp length:sizeof(cp) atIndex:7];
    [cred_enc dispatchThreads:MTLSizeMake(pb.vectors, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(scale_threads, pb.vectors), 1, 1)];
    [cred_enc endEncoding];

    out_plan->valid = true;
    out_plan->is_u64 = !use_i32_fast;
    out_plan->M = pa.vectors;
    out_plan->N = pb.vectors;
    out_plan->K = pa.length;
    out_plan->log2_budget = log2_budget;
    out_plan->active_bytes = (size_t)total_accu_bytes;
    out_plan->max_workspace_bytes = (default_budget != UINT64_MAX) ? (size_t)default_budget : 0u;
    out_plan->status_flag = s->nonfinite_flag;
    out_plan->buf_mu = buf_mu;
    return OZAKI_METAL_SCALING_OK;
}

int ozaki_metal_encode_accu_scale_single_cb(
    ozaki_metal_scaling *s, id<MTLCommandBuffer> cb,
    id<MTLComputePipelineState> pso_gemm_raw_block,
    int sm, int sn, int nsg, int max_safe_k_block,
    int M, int N, int K,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view,
    const ozaki_moduli_table_t *table,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    ozaki_metal_accu_scale_plan *out_plan) {
    if (out_plan) *out_plan = {};
    if (!s || !cb || !table || !buf_mu || !buf_nu || !out_plan
            || M <= 0 || N <= 0 || K <= 0 || !a_view.buf || !b_view.buf) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }
    if (cb.device != s->device
            || !valid_strided_view(s->device, a_view, (uint32_t)M, (uint32_t)K)
            || !valid_strided_view(s->device, b_view, (uint32_t)N, (uint32_t)K)
            || (opt_c_finite_view
                && !valid_strided_view(s->device, *opt_c_finite_view, (uint32_t)M, (uint32_t)N))
            || !valid_shared_shift_buf(s->device, buf_mu, (uint32_t)M)
            || !valid_shared_shift_buf(s->device, buf_nu, (uint32_t)N)) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const double log2_budget = ozaki_scaling_log2_budget(table);
    if (!std::isfinite(log2_budget)) return OZAKI_METAL_SCALING_FALLBACK;

    const scale_input pa = {(uint32_t)M, (uint32_t)K, a_view.elem_stride, a_view.vec_stride, 0, 0};
    const scale_input pb = {(uint32_t)N, (uint32_t)K, b_view.elem_stride, b_view.vec_stride, 0, 0};
    return encode_accu_shifts_core(
        s, cb, pso_gemm_raw_block, sm, sn, nsg, max_safe_k_block,
        a_view, b_view, opt_c_finite_view, pa, pb, log2_budget,
        buf_mu, buf_nu, 0u, out_plan);
}

int ozaki_metal_resolve_accu_shifts_cb(
    ozaki_metal_scaling *s, id<MTLCommandQueue> queue,
    const ozaki_metal_accu_scale_plan &plan,
    int32_t *mu, int32_t *nu,
    ozaki_metal_scaling_stats *stats) {
    size_t peak_bytes = plan.active_bytes;
    if (stats) *stats = {peak_bytes, 0};
    if (!s || !s->device || !plan.valid || !plan.status_flag
            || plan.status_flag.device != s->device
            || plan.status_flag.storageMode != MTLStorageModeShared
            || !plan.status_flag.contents
            || plan.status_flag.length < sizeof(uint32_t)) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const uint32_t flag = *static_cast<const uint32_t *>(plan.status_flag.contents);
    if (flag == 0u) {
        return OZAKI_METAL_SCALING_OK;
    }
    if ((flag & 1u) != 0u) {
        return OZAKI_METAL_SCALING_NONFINITE;
    }
    if (!mu || !nu || !s->a_scan || !s->a_scan.contents || !s->b_scan || !s->b_scan.contents) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    const auto *a_alpha = static_cast<const int32_t *>(s->a_scan.contents);
    const auto *b_beta  = static_cast<const int32_t *>(s->b_scan.contents);

    /* Fast O(N) exact resolution when only a column boost hit the FP32 floor-ambiguity
     * band on the int32 fast path: k0 and all mu_tmp[i] are certified exact, and
     * accu_col_max[j] preserves all 31 bits of the winning coarse dot product. */
    bool resolved_fast_col = false;
    if ((flag & 4u) == 0u && !plan.is_u64 && std::isfinite(plan.log2_budget)
            && s->accu_global && s->accu_global.contents
            && s->accu_col_max && s->accu_col_max.contents
            && plan.buf_mu && plan.buf_mu.contents) {
        const auto *gst = static_cast<const accu_global_state *>(s->accu_global.contents);
        const auto *col_max = static_cast<const uint64_t *>(s->accu_col_max.contents);
        const int32_t k0 = gst->k0;
        const int32_t *gpu_mu = static_cast<const int32_t *>(plan.buf_mu.contents);
        if (mu != gpu_mu) {
            std::memcpy(mu, gpu_mu, (size_t)plan.M * sizeof(int32_t));
        }
        bool all_exact = true;
        for (uint32_t j = 0; j < plan.N; ++j) {
            const uint64_t key = col_max[j];
            if (key == 0ULL) {
                nu[j] = k0 + b_beta[j];
                continue;
            }
            const int32_t total_e = (int32_t)(uint32_t)(key >> 32) - 0x40000000;
            const uint32_t norm32 = (uint32_t)key;
            const double cmax_log2 = std::log2((double)norm32) + (double)(total_e - 31);
            const int32_t b_lo = (int32_t)std::floor(plan.log2_budget - cmax_log2 - 0x1p-38);
            const int32_t b_hi = (int32_t)std::floor(plan.log2_budget - cmax_log2 + 0x1p-38);
            const int32_t c_lo = std::max<int32_t>(0, b_lo);
            const int32_t c_hi = std::max<int32_t>(0, b_hi);
            if (c_lo != c_hi) {
                all_exact = false;
                break;
            }
            nu[j] = k0 + b_beta[j] + c_lo;
        }
        resolved_fast_col = all_exact;
    }

    if (!resolved_fast_col) {
        /* Rare exact host replay: blit Private U (partial or bound) to a transient Shared
         * staging buffer and run bit-exact ozaki_accu_shifts_from_bound[_i32]. */
        if (!queue || queue.device != s->device || plan.M == 0u || plan.N == 0u
                || plan.M > (uint32_t)INT_MAX || plan.N > (uint32_t)INT_MAX) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        if ((size_t)plan.M > SIZE_MAX / (size_t)plan.N) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        const size_t count = (size_t)plan.M * (size_t)plan.N;
        const size_t elem_size = plan.is_u64 ? sizeof(uint64_t) : sizeof(int32_t);
        if (count > SIZE_MAX / elem_size) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        const size_t blit_bytes = count * elem_size;
        const size_t cpu_replay_bytes =
            ozaki_accu_replay_cpu_workspace_bytes((int)plan.M, (int)plan.N, plan.is_u64 ? 1 : 0);
        if (cpu_replay_bytes == SIZE_MAX) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        id<MTLBuffer> src_u = plan.is_u64 ? s->bound : s->partial;
        if (!src_u || src_u.length < blit_bytes || blit_bytes > (size_t)s->device.maxBufferLength) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        const uint64_t rec_ws = (uint64_t)s->device.recommendedMaxWorkingSetSize;
        uint64_t budget_limit = (rec_ws > 0ULL) ? ((rec_ws / 4ULL) * 3ULL) : UINT64_MAX;
        if (plan.max_workspace_bytes > 0u && (uint64_t)plan.max_workspace_bytes < budget_limit) {
            budget_limit = (uint64_t)plan.max_workspace_bytes;
        }
        const size_t est_replay_extra = ozaki_accu_checked_add_size(blit_bytes, cpu_replay_bytes);
        const size_t est_replay_peak = (est_replay_extra == SIZE_MAX)
            ? SIZE_MAX : ozaki_accu_checked_add_size(peak_bytes, est_replay_extra);
        if (est_replay_peak == SIZE_MAX ||
            (budget_limit != UINT64_MAX && (uint64_t)est_replay_peak > budget_limit)) {
            return OZAKI_METAL_SCALING_ERROR;
        }
        int replay_rc = OZAKI_METAL_SCALING_OK;
        @autoreleasepool {
            id<MTLBuffer> staging = [s->device newBufferWithLength:blit_bytes
                                                           options:MTLResourceStorageModeShared];
            if (!staging || !staging.contents) {
                replay_rc = OZAKI_METAL_SCALING_ERROR;
            } else {
                const size_t staging_bytes = (size_t)staging.length;
                const size_t replay_extra = ozaki_accu_checked_add_size(staging_bytes, cpu_replay_bytes);
                const size_t replay_peak = (replay_extra == SIZE_MAX)
                    ? SIZE_MAX : ozaki_accu_checked_add_size(peak_bytes, replay_extra);
                if (replay_peak == SIZE_MAX ||
                    (budget_limit != UINT64_MAX && (uint64_t)replay_peak > budget_limit)) {
                    replay_rc = OZAKI_METAL_SCALING_ERROR;
                } else {
                    peak_bytes = peak_bytes + staging_bytes;
                    if (stats) *stats = {peak_bytes, 0};
                    id<MTLCommandBuffer> blit_cb = [queue commandBuffer];
                    id<MTLBlitCommandEncoder> blit = blit_cb ? [blit_cb blitCommandEncoder] : nil;
                    if (!blit) {
                        replay_rc = OZAKI_METAL_SCALING_ERROR;
                    } else {
                        [blit copyFromBuffer:src_u sourceOffset:0 toBuffer:staging destinationOffset:0 size:blit_bytes];
                        [blit endEncoding];
                        if (!submit_scale_commands(blit_cb)) {
                            replay_rc = OZAKI_METAL_SCALING_ERROR;
                        } else {
                            peak_bytes = replay_peak;
                            if (stats) *stats = {peak_bytes, 0};
                            if (plan.is_u64) {
                                ozaki_accu_shifts_from_bound((int)plan.M, (int)plan.N,
                                                             static_cast<const uint64_t *>(staging.contents),
                                                             a_alpha, b_beta, plan.log2_budget, mu, nu);
                            } else {
                                ozaki_accu_shifts_from_bound_i32((int)plan.M, (int)plan.N,
                                                                 static_cast<const int32_t *>(staging.contents),
                                                                 a_alpha, b_beta, plan.log2_budget, mu, nu);
                            }
                        }
                    }
                }
            }
        }
        if (replay_rc != OZAKI_METAL_SCALING_OK) {
            return replay_rc;
        }
    }

    if (stats) *stats = {peak_bytes, 0};
    return OZAKI_METAL_SCALING_AMBIGUOUS;
}

static int gpu_accu_shifts(ozaki_metal_scaling *s, id<MTLCommandQueue> queue,
                           id<MTLComputePipelineState> pso_gemm_raw_block,
                           int sm, int sn, int nsg, int max_safe_k_block,
                           const ozaki_metal_strided_view &a_view,
                           const ozaki_metal_strided_view &b_view,
                           const ozaki_metal_strided_view *opt_c_finite_view,
                           scale_input pa, scale_input pb, double log2_budget,
                           int32_t *mu, int32_t *nu, ozaki_metal_scaling_stats *stats) {
    const size_t mu_bytes = (size_t)pa.vectors * sizeof(int32_t);
    const size_t nu_bytes = (size_t)pb.vectors * sizeof(int32_t);
    if (!ensure_scale_buffer(s->device, s->accu_mu_out, mu_bytes, MTLStorageModeShared)
            || !ensure_scale_buffer(s->device, s->accu_nu_out, nu_bytes, MTLStorageModeShared)) {
        ozaki_metal_scaling_trim(s);
        return OZAKI_METAL_SCALING_FALLBACK;
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (!cb) return OZAKI_METAL_SCALING_ERROR;

    ozaki_metal_accu_scale_plan plan = {};
    const int enc_rc = encode_accu_shifts_core(
        s, cb, pso_gemm_raw_block, sm, sn, nsg, max_safe_k_block,
        a_view, b_view, opt_c_finite_view, pa, pb, log2_budget,
        s->accu_mu_out, s->accu_nu_out, mu_bytes + nu_bytes, &plan);
    if (enc_rc != OZAKI_METAL_SCALING_OK) {
        return enc_rc;
    }
    if (!submit_scale_commands(cb)) {
        return OZAKI_METAL_SCALING_ERROR;
    }

    auto *gpu_mu = static_cast<int32_t *>(s->accu_mu_out.contents);
    auto *gpu_nu = static_cast<int32_t *>(s->accu_nu_out.contents);
    const int res_rc = ozaki_metal_resolve_accu_shifts_cb(s, queue, plan, gpu_mu, gpu_nu, stats);
    if (res_rc == OZAKI_METAL_SCALING_NONFINITE || res_rc == OZAKI_METAL_SCALING_ERROR) {
        return res_rc;
    }
    std::memcpy(mu, gpu_mu, mu_bytes);
    std::memcpy(nu, gpu_nu, nu_bytes);
    return OZAKI_METAL_SCALING_OK;
}

int ozaki_metal_gpu_shifts_strided(
    ozaki_metal_scaling *scaling, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_gemm_raw_block,
    int sm, int sn, int nsg, int max_safe_k_block,
    int M, int N, int K,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view,
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t mode,
    int32_t *mu, int32_t *nu, ozaki_metal_scaling_stats *stats, bool reuse_fast_a) {
    if (stats) *stats = {};
    if (!scaling || !queue || !table || !mu || !nu || M <= 0 || N <= 0 || K <= 0
            || !a_view.buf || !b_view.buf) {
        return OZAKI_METAL_SCALING_FALLBACK;
    }
    if ((reuse_fast_a && mode != OZAKI_SCALE_FAST) || queue.device != scaling->device
            || !valid_strided_view(scaling->device, a_view, (uint32_t)M, (uint32_t)K)
            || !valid_strided_view(scaling->device, b_view, (uint32_t)N, (uint32_t)K)
            || (opt_c_finite_view
                && !valid_strided_view(scaling->device, *opt_c_finite_view, (uint32_t)M, (uint32_t)N))) {
        return OZAKI_METAL_SCALING_ERROR;
    }
    double log2_budget = ozaki_scaling_log2_budget(table);
    if (!std::isfinite(log2_budget)) return OZAKI_METAL_SCALING_FALLBACK;

    scale_input pa = {(uint32_t)M, (uint32_t)K, a_view.elem_stride, a_view.vec_stride, 0, 0};
    scale_input pb = {(uint32_t)N, (uint32_t)K, b_view.elem_stride, b_view.vec_stride, 0, 0};
    if (mode == OZAKI_SCALE_ACCU) {
        return gpu_accu_shifts(scaling, queue, pso_gemm_raw_block, sm, sn, nsg, max_safe_k_block,
                               a_view, b_view, opt_c_finite_view, pa, pb, log2_budget, mu, nu, stats);
    }
    return gpu_fast_shifts(scaling, queue, a_view, b_view, opt_c_finite_view,
                           pa, pb, log2_budget, mu, nu, stats, reuse_fast_a);
}

int ozaki_metal_gpu_shifts(ozaki_metal_scaling *scaling, id<MTLCommandQueue> queue,
                           id<MTLComputePipelineState> pso_gemm_raw_block,
                           int sm, int sn, int nsg, int max_safe_k_block,
                           int M, int N, int K, id<MTLBuffer> a_f64, id<MTLBuffer> b_f64,
                           const ozaki_moduli_table_t *table, ozaki_scale_mode_t mode,
                           int32_t *mu, int32_t *nu, ozaki_metal_scaling_stats *stats) {
    if (M <= 0 || N <= 0 || K <= 0 || !a_f64 || !b_f64) {
        if (stats) *stats = {};
        return OZAKI_METAL_SCALING_FALLBACK;
    }
    const ozaki_metal_strided_view a_view = {a_f64, 0, (uint32_t)K, 1u};
    const ozaki_metal_strided_view b_view = {b_f64, 0, 1u, (uint32_t)N};
    return ozaki_metal_gpu_shifts_strided(
        scaling, queue, pso_gemm_raw_block, sm, sn, nsg, max_safe_k_block,
        M, N, K, a_view, b_view, nullptr, table, mode, mu, nu, stats);
}
