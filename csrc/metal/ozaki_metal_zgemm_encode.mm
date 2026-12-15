#include "ozaki_metal_gemm_encode.h"
#include "ozaki_metal_zgemm_encode.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_shared.h"
#include "../ozaki_cpu_threads.h"
#include "../ozaki_scaling.h"
#include <cmath>
#include <cstring>
#include <vector>

namespace ozaki_zgemm_host {

static constexpr int32_t kZ2mZeroExp  = -32768;

/* ============================================================================
 * Host Packing, Finiteness, Imbalance & Scaling Helpers
 * ============================================================================ */

static inline int z_f64_unbiased_exp(double x) {
    if (x == 0.0) return kZ2mZeroExp;
    int e = 0;
    (void)std::frexp(std::fabs(x), &e);
    return e - 1;
}

/* Returns max |peak_re - peak_im| across vectors where both Re and Im are nonzero,
 * or -1 if no vector has both nonzero Re and Im. Returns -2 if any non-finite element is seen. */
int z_scan_vectors_finite_and_imbalance(
    int num_vecs, int len,
    const ozaki_complex64_t *base, size_t vec_stride, size_t elem_stride) {
    int max_delta = -1;
    for (int v = 0; v < num_vecs; ++v) {
        const ozaki_complex64_t *ptr = base + (size_t)v * vec_stride;
        int peak_re = kZ2mZeroExp;
        int peak_im = kZ2mZeroExp;
        for (int k = 0; k < len; ++k) {
            const ozaki_complex64_t z = ptr[(size_t)k * elem_stride];
            if (!std::isfinite(z.re) || !std::isfinite(z.im)) {
                return -2;
            }
            if (z.re != 0.0) {
                const int er = z_f64_unbiased_exp(z.re);
                if (er > peak_re) peak_re = er;
            }
            if (z.im != 0.0) {
                const int ei = z_f64_unbiased_exp(z.im);
                if (ei > peak_im) peak_im = ei;
            }
        }
        if (peak_re != kZ2mZeroExp && peak_im != kZ2mZeroExp) {
            int diff = peak_re - peak_im;
            if (diff < 0) diff = -diff;
            if (diff > max_delta) max_delta = diff;
        }
    }
    return max_delta;
}

int32_t z_fast_shift_vector_host(
    int K, const ozaki_complex64_t *x, size_t stride, double log2_budget) {
    double amax = 0.0;
    for (int k = 0; k < K; ++k) {
        const ozaki_complex64_t v = x[(size_t)k * stride];
        const double ar = std::fabs(v.re);
        const double ai = std::fabs(v.im);
        if (ar > amax) amax = ar;
        if (ai > amax) amax = ai;
    }
    if (amax == 0.0) return 0;

    double sum_sq = 0.0;
    for (int k = 0; k < K; ++k) {
        const ozaki_complex64_t v = x[(size_t)k * stride];
        const double rr = v.re / amax;
        const double ri = v.im / amax;
        sum_sq += rr * rr + ri * ri;
    }
    const double log2_norm = std::log2(amax) + 0.5 * std::log2(sum_sq);
    return (int32_t)std::floor(0.5 * log2_budget - log2_norm);
}

uint32_t z_finish_fast_shifts_host_terms(
    uint32_t vectors, uint32_t length, uint32_t vec_stride, uint32_t elem_stride,
    uint32_t terms_bound, const ozaki_mtl_z2m_scale_stats_t *gpu,
    const ozaki_complex64_t *values, double log2_budget, int32_t *shifts) {
    uint32_t host_vectors = 0;
    const double gpu_rel_margin = 0x1p-21 * ((double)terms_bound + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)length) + 0x1p-32;
    const double max_ns = 8.0 * (double)length;

    for (uint32_t i = 0; i < vectors; ++i) {
        const auto &stat = gpu[i];
        if (stat.exponent == kZ2mZeroExp && stat.norm_square == 0.0f) {
            shifts[i] = 0;
            continue;
        }
        const double norm_sq = stat.norm_square;
        if (gpu_rel_margin < 0.25 && stat.exponent >= -1074 && stat.exponent <= 1023 &&
            norm_sq >= 1.0 && norm_sq <= max_ns) {
            const double bias = 0.5 * log2_budget - stat.exponent;
            const double lo = std::floor(
                bias - 0.5 * std::log2(norm_sq / (1.0 - gpu_rel_margin)) - host_margin);
            const double hi = std::floor(
                bias - 0.5 * std::log2(norm_sq / (1.0 + gpu_rel_margin)) + host_margin);
            if (lo == hi) {
                shifts[i] = (int32_t)lo;
                continue;
            }
        }
        ++host_vectors;
        shifts[i] = z_fast_shift_vector_host(
            (int)length, values + (size_t)i * (size_t)vec_stride, elem_stride, log2_budget);
    }
    return host_vectors;
}

static uint8_t z_accu_ceil_hypot_host(ozaki_complex64_t v, int shift) {
    const double ar = std::fabs(v.re);
    const double ai = std::fabs(v.im);
    const double m = (ar > ai) ? ar : ai;
    if (m == 0.0) return 0u;
    int e = 0;
    (void)std::frexp(m, &e);
    if (e + shift <= -2) return 1u;
    const double sr = std::ldexp(ar, shift);
    const double si = std::ldexp(ai, shift);
    const double h = std::sqrt(sr * sr + si * si);
    const double h_up = std::nextafter(h, INFINITY);
    double c = std::ceil(h_up);
    if (c < 1.0) c = 1.0;
    if (c > 128.0) c = 128.0;
    return (uint8_t)c;
}

int z_compute_shifts_accu_host(
    int M, int N, int K,
    const ozaki_complex64_t *A, size_t a_vec, size_t a_elem,
    const ozaki_complex64_t *B, size_t b_vec, size_t b_elem,
    double log2_budget, int32_t *mu, int32_t *nu) {
    if (ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU) == SIZE_MAX) {
        return -2;
    }
    std::vector<int32_t> alpha_sh, beta_sh;
    std::vector<uint8_t> Au8, Bu8;
    std::vector<uint64_t> U;
    try {
        alpha_sh.assign((size_t)M, 0);
        beta_sh.assign((size_t)N, 0);
        Au8.assign((size_t)M * (size_t)K, 0u);
        Bu8.assign((size_t)N * (size_t)K, 0u);
        U.assign((size_t)M * (size_t)N, 0ULL);
    } catch (...) {
        return -2;
    }

    for (int i = 0; i < M; ++i) {
        const ozaki_complex64_t *row = A + (size_t)i * a_vec;
        double rmax = 0.0;
        for (int k = 0; k < K; ++k) {
            const ozaki_complex64_t v = row[(size_t)k * a_elem];
            const double ar = std::fabs(v.re), ai = std::fabs(v.im);
            if (ar > rmax) rmax = ar;
            if (ai > rmax) rmax = ai;
        }
        if (rmax > 0.0) {
            int ea = 0;
            (void)std::frexp(rmax, &ea);
            alpha_sh[(size_t)i] = 6 - ea;
            for (int k = 0; k < K; ++k) {
                Au8[(size_t)i * (size_t)K + (size_t)k] =
                    z_accu_ceil_hypot_host(row[(size_t)k * a_elem], alpha_sh[(size_t)i]);
            }
        }
    }

    for (int j = 0; j < N; ++j) {
        const ozaki_complex64_t *col = B + (size_t)j * b_vec;
        double cmax = 0.0;
        for (int k = 0; k < K; ++k) {
            const ozaki_complex64_t v = col[(size_t)k * b_elem];
            const double ar = std::fabs(v.re), ai = std::fabs(v.im);
            if (ar > cmax) cmax = ar;
            if (ai > cmax) cmax = ai;
        }
        if (cmax > 0.0) {
            int eb = 0;
            (void)std::frexp(cmax, &eb);
            beta_sh[(size_t)j] = 6 - eb;
            for (int k = 0; k < K; ++k) {
                Bu8[(size_t)j * (size_t)K + (size_t)k] =
                    z_accu_ceil_hypot_host(col[(size_t)k * b_elem], beta_sh[(size_t)j]);
            }
        }
    }

    for (int i = 0; i < M; ++i) {
        const uint8_t *arow = &Au8[(size_t)i * (size_t)K];
        for (int j = 0; j < N; ++j) {
            const uint8_t *bcol = &Bu8[(size_t)j * (size_t)K];
            uint64_t acc = 0ULL;
            for (int k = 0; k < K; ++k) {
                acc += (uint64_t)arow[k] * (uint64_t)bcol[k];
            }
            U[(size_t)i * (size_t)N + (size_t)j] = acc;
        }
    }

    ozaki_accu_shifts_from_bound(M, N, U.data(), alpha_sh.data(), beta_sh.data(),
                                 log2_budget, mu, nu);
    return 0;
}

/* ============================================================================
 * 2M Parameter Struct Builders & Metal Dispatch Helpers
 * ============================================================================ */

void z_fill_moduli_buf(const ozaki_z2m_moduli_table_t &ztbl, ozaki_mtl_z2m_moduli_buf_t &out) {
    memset(&out, 0, sizeof(out));
    for (int t = 0; t < ztbl.s; ++t) {
        out.m[t] = (uint32_t)ztbl.m[t];
        out.r[t] = (uint32_t)ztbl.r[t];
    }
}

void z_fill_duplicated_moduli(id<MTLBuffer> buf, const ozaki_z2m_moduli_table_t &ztbl) {
    auto *dst = static_cast<uint32_t *>(buf.contents);
    memset(dst, 0, 2 * OZAKI_MTL_Z2M_MAX_MODULI * sizeof(uint32_t));
    for (int t = 0; t < ztbl.s; ++t) {
        const uint32_t mt = (uint32_t)ztbl.m[t];
        dst[2 * t]     = mt;
        dst[2 * t + 1] = mt;
    }
}

void z_fill_fused_se_params(
    int rows, int cols, int rows_pad, int cols_pad, int s,
    bool conj, uint32_t vec_stride, uint32_t elem_stride,
    int imbalance_delta_bits, uint32_t tg_threads, double log2_budget,
    ozaki_mtl_z2m_fused_se_params_t &out) {
    memset(&out, 0, sizeof(out));
    out.rows = rows;
    out.cols = cols;
    out.rows_pad = rows_pad;
    out.cols_pad = cols_pad;
    out.s = s;
    out.conj_flag = conj ? 1u : 0u;
    out.vec_stride = vec_stride;
    out.elem_stride = elem_stride;
    out.imbalance_delta_bits = imbalance_delta_bits;
    out.row_offset = 0u;
    out.total_rows = (uint32_t)rows;

    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const uint32_t lane_terms = 2u * (((uint32_t)cols + tg_threads - 1u) / tg_threads);
    const double gpu_rel_margin = 0x1p-21 * ((double)lane_terms + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)cols) + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);

    float inv_minus = 1.0f;
    float inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 8.0 * (double)cols;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) {
        max_ns_f = std::nextafterf(max_ns_f, 0.0f);
    }
    const float fp32_margin = (float)(host_margin + 0x1p-20);

    out.allow_gpu_accept = allow_gpu ? 1u : 0u;
    out.half_budget_int = half_int;
    out.half_budget_frac = half_frac;
    out.inv_one_minus_margin = inv_minus;
    out.inv_one_plus_margin = inv_plus;
    out.fp32_margin = fp32_margin;
    out.max_norm_square = max_ns_f;
}

void z_choose_col_chunks(
    uint32_t length, uint32_t &chunk_k, uint32_t &chunks, uint32_t &terms_bound) {
    chunk_k = 256u;
    if (length > 16384u) {
        chunk_k = ((length + 63u) / 64u + 31u) & ~31u;
    }
    chunks = (length + chunk_k - 1u) / chunk_k;
    if (chunks == 0u) chunks = 1u;
    terms_bound = 2u * ((chunk_k + 7u) / 8u) + 8u + chunks;
}

void z_fill_col_reduce_params(
    uint32_t vectors, uint32_t length, uint32_t chunks, uint32_t terms_bound,
    int imbalance_delta_bits, double log2_budget,
    ozaki_mtl_z2m_col_reduce_params_t &out) {
    memset(&out, 0, sizeof(out));
    out.vectors = vectors;
    out.chunks = chunks;
    out.imbalance_delta_bits = imbalance_delta_bits;

    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const double gpu_rel_margin = 0x1p-21 * ((double)terms_bound + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)length) + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);

    float inv_minus = 1.0f;
    float inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 8.0 * (double)length;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) {
        max_ns_f = std::nextafterf(max_ns_f, 0.0f);
    }
    const float fp32_margin = (float)(host_margin + 0x1p-20);

    out.allow_gpu_accept = allow_gpu ? 1u : 0u;
    out.half_budget_int = half_int;
    out.half_budget_frac = half_frac;
    out.inv_one_minus_margin = inv_minus;
    out.inv_one_plus_margin = inv_plus;
    out.fp32_margin = fp32_margin;
    out.max_norm_square = max_ns_f;
}

bool z_encode_col_chunked_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> partials,
    const ozaki_mtl_z2m_col_chunk_params_t &cp,
    size_t vals_offset) {
    if (!st->pso_col_chunked || st->pso_col_chunked.maxTotalThreadsPerThreadgroup < 256 ||
        cp.vectors == 0u || cp.chunks == 0u) {
        return false;
    }
    [enc setComputePipelineState:st->pso_col_chunked];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:partials offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cp.vectors + 31u) / 32u, (NSUInteger)cp.chunks, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

bool z_encode_col_reduce_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> partials, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_col_reduce_params_t &rp) {
    if (!st->pso_col_reduce || st->pso_col_reduce.maxTotalThreadsPerThreadgroup < 64 ||
        rp.vectors == 0u) {
        return false;
    }
    const NSUInteger tg = std::min<NSUInteger>(256, st->pso_col_reduce.maxTotalThreadsPerThreadgroup);
    [enc setComputePipelineState:st->pso_col_reduce];
    [enc setBuffer:partials offset:0 atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:status_flag offset:0 atIndex:3];
    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)rp.vectors, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    return true;
}

void z_fill_crt_params(
    const ozaki_z2m_moduli_table_t &ztbl, int M, int N, ozaki_mtl_z2m_crt_params_t &out) {
    memset(&out, 0, sizeof(out));
    const ozaki_moduli_table_t &tbl = ztbl.crt_table;
    const int m_nlimbs = std::clamp(tbl.M_nlimbs, 0, OZAKI_MTL_Z2M_MAX_LIMBS);
    const int m_half_nlimbs = std::clamp(tbl.M_half_nlimbs, 0, m_nlimbs);

    out.s = ztbl.s;
    out.M = M;
    out.N = N;
    out.M_nlimbs = m_nlimbs;
    out.M_half_nlimbs = m_half_nlimbs;
    for (int t = 0; t < ztbl.s; ++t) {
        out.m[t] = (uint32_t)ztbl.m[t];
        out.inv2[t] = (uint32_t)ztbl.inv2[t];
        out.inv2r[t] = (uint32_t)ztbl.inv2r[t];
        out.q_weight_f32[t] = tbl.q_weight_f32[t];
        const int nlim = std::clamp(tbl.Mi_yi_nlimbs[t], 0, m_nlimbs);
        out.Mi_yi_nlimbs[t] = nlim;
        std::copy_n(tbl.Mi_yi_limbs[t], nlim, out.Mi_yi_limbs[t]);
    }
    std::copy_n(tbl.M_limbs, m_nlimbs, out.M_limbs);
    std::copy_n(tbl.M_half_limbs, m_half_nlimbs, out.M_half_limbs);
}

bool z_fill_epilogue(
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    uint32_t c_row_stride, uint32_t c_col_stride,
    ozaki_mtl_z2m_epilogue_t &ep) {
    memset(&ep, 0, sizeof(ep));
    ozaki_alpha_decomp_t ar_dec = {};
    ozaki_alpha_decomp_t ai_dec = {};
    if (ozaki_decompose_alpha(alpha.re, &ar_dec) != 0 ||
        ozaki_decompose_alpha(alpha.im, &ai_dec) != 0) {
        return false;
    }

    ep.alpha_re_kind = ar_dec.kind;
    ep.alpha_re_sign = ar_dec.sign;
    ep.alpha_re_exp2 = ar_dec.exp2_shift;
    ep.alpha_re_nlimbs = ar_dec.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_re_limbs[i] = ar_dec.mant_limbs[i];

    ep.alpha_im_kind = ai_dec.kind;
    ep.alpha_im_sign = ai_dec.sign;
    ep.alpha_im_exp2 = ai_dec.exp2_shift;
    ep.alpha_im_nlimbs = ai_dec.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_im_limbs[i] = ai_dec.mant_limbs[i];

    if (beta.re == 0.0 && beta.im == 0.0) {
        ep.beta_kind = 0;
    } else if (beta.im == 0.0) {
        if (beta.re == 1.0) ep.beta_kind = 1;
        else if (beta.re == -1.0) ep.beta_kind = 2;
        else ep.beta_kind = 3;
    } else {
        ep.beta_kind = 4;
    }
    const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
    const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
    ep.beta_re_lo = br.lo;
    ep.beta_re_hi = br.hi;
    ep.beta_im_lo = bi.lo;
    ep.beta_im_hi = bi.hi;
    ep.c_row_stride = c_row_stride;
    ep.c_col_stride = c_col_stride;
    return true;
}

bool z_encode_fused_se_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, const ozaki_mtl_z2m_moduli_buf_t &mbuf,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_fused_se_params_t &fp,
    uint32_t tg_threads, size_t vals_offset) {
    id<MTLComputePipelineState> pso = (tg_threads == 256u) ? st->pso_fused_256 : st->pso_fused_128;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < tg_threads || fp.rows_pad <= 0) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:out_planes offset:0 atIndex:3];
    [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:4];
    [enc setBuffer:status_flag offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof(fp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)fp.rows_pad, 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_threads, 1, 1)];
    return true;
}

bool z_encode_scale_only_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_fused_se_params_t &fp,
    uint32_t tg_threads, size_t vals_offset) {
    id<MTLComputePipelineState> pso =
        (tg_threads == 256u) ? st->pso_scale_only_256 : st->pso_scale_only_128;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < tg_threads || fp.rows <= 0) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:status_flag offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)fp.rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_threads, 1, 1)];
    return true;
}

bool z_encode_finite_check_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_buf, id<MTLBuffer> status_flag,
    uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t col_stride,
    size_t c_offset) {
    if (!st->pso_check_finite || st->pso_check_finite.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const ozaki_mtl_z2m_finite_params_t fp = {rows, cols, row_stride, col_stride};
    const bool rows_across = (col_stride > row_stride);
    const uint32_t fast_dim = rows_across ? rows : cols;
    const uint32_t slow_dim = rows_across ? cols : rows;
    const MTLSize grid = MTLSizeMake(((NSUInteger)fast_dim + 3u) >> 2, (NSUInteger)slow_dim, 1);
    [enc setComputePipelineState:st->pso_check_finite];
    [enc setBuffer:c_buf offset:c_offset atIndex:0];
    [enc setBuffer:status_flag offset:0 atIndex:1];
    [enc setBytes:&fp length:sizeof(fp) atIndex:2];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

bool z_encode_finite_check_upper_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_buf, id<MTLBuffer> status_flag,
    uint32_t N, uint32_t row_stride, uint32_t col_stride,
    size_t c_offset) {
    if (!st->pso_check_finite_upper || st->pso_check_finite_upper.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const ozaki_mtl_z2m_finite_params_t fp = {N, N, row_stride, col_stride};
    const MTLSize grid = MTLSizeMake(((NSUInteger)N + 3u) >> 2, (NSUInteger)N, 1);
    [enc setComputePipelineState:st->pso_check_finite_upper];
    [enc setBuffer:c_buf offset:c_offset atIndex:0];
    [enc setBuffer:status_flag offset:0 atIndex:1];
    [enc setBytes:&fp length:sizeof(fp) atIndex:2];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

bool z_encode_operand_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts, id<MTLBuffer> out_planes,
    const ozaki_mtl_z2m_moduli_buf_t &mbuf,
    const ozaki_mtl_z2m_encode_params_t &ep,
    size_t vals_offset,
    size_t shifts_offset) {
    const bool use_trans = (ep.vec_stride == 1u && ep.elem_stride > 1u);
    const NSUInteger cols_c4 = (NSUInteger)(ep.cols_pad >> 2);
    const NSUInteger rows_pad = (NSUInteger)ep.rows_pad;
    if (cols_c4 == 0 || rows_pad == 0) return false;

    // The concurrent scan can still change status. Encoding writes scratch
    // only, using shifts finalized by the preceding reduce. The GEMM and CRT
    // consume the final flag after this encoder ends, before any write to C.
    const auto pso = use_trans ? st->pso_enc_trans : st->pso_enc_direct;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts offset:shifts_offset atIndex:1];
    [enc setBuffer:out_planes offset:0 atIndex:2];
    [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    if (use_trans) {
        [enc dispatchThreadgroups:MTLSizeMake((cols_c4 + 15) / 16, (rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    } else {
        [enc dispatchThreads:MTLSizeMake(cols_c4, rows_pad, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    return true;
}

bool z_encode_gemm_k_blocks(
    const ozaki_metal_zgemm_runtime_t &rt, id<MTLCommandBuffer> cb,
    int batch, int k_block,
    id<MTLBuffer> a_mod, id<MTLBuffer> b_mod, id<MTLBuffer> c_rem,
    id<MTLBuffer> moduli_2s, ozaki_mtl_gemm_params_t gp,
    id<MTLBuffer> status_flag,
    bool initial_accumulate) {
    if (!rt.tile || !moduli_2s) return false;
    using ozaki::gemm::ProductMode;
    const auto mode = initial_accumulate ? ProductMode::Accumulate : ProductMode::Write;
    return ozaki::gemm::encode_safe_k_blocks(nullptr, *rt.tile, cb, batch, k_block,
        a_mod, b_mod, c_rem, moduli_2s, gp, status_flag, mode, false);
}

bool z_encode_zherk_gemm_k_blocks(
    const ZgemmMetalState *st, const ozaki_metal_zgemm_runtime_t &rt, id<MTLCommandBuffer> cb,
    int s, int k_block,
    id<MTLBuffer> l_mod, id<MTLBuffer> c_rem,
    id<MTLBuffer> moduli_2s, ozaki_mtl_gemm_params_t gp,
    id<MTLBuffer> status_flag) {
    const bool aligned_single_k =
        (gp.M == gp.M_pad) && (gp.N == gp.N_pad) && (gp.K_pad <= k_block);
    id<MTLComputePipelineState> pso = nil;
    if (status_flag) {
        pso = (aligned_single_k && st->pso_zherk_mpp_mod_u8_aligned_guarded)
            ? st->pso_zherk_mpp_mod_u8_aligned_guarded : st->pso_zherk_mpp_mod_u8_guarded;
    } else {
        pso = (aligned_single_k && st->pso_zherk_mpp_mod_u8_aligned)
            ? st->pso_zherk_mpp_mod_u8_aligned : st->pso_zherk_mpp_mod_u8;
    }
    if (!pso) return false;
    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize tg_grid = MTLSizeMake((NSUInteger)(gp.N_pad / rt.tile_n),
                                        (NSUInteger)(gp.M_pad / rt.tile_m),
                                        (NSUInteger)s);
    const MTLSize tg_size = MTLSizeMake(sgw * (NSUInteger)rt.tile_sg, 1, 1);

    for (int k0 = 0; k0 < gp.K_pad; k0 += gp.k_len) {
        gp.k_offset = k0;
        gp.k_len = std::min(k_block, gp.K_pad - k0);
        gp.accumulate_rem = (k0 != 0) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:l_mod offset:0 atIndex:0];
        [enc setBuffer:c_rem offset:0 atIndex:1];
        [enc setBuffer:moduli_2s offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:4];
        [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
        [enc endEncoding];
    }
    return true;
}

bool z_encode_crt_cb(
    ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_rem, id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> c_out, const ozaki_mtl_z2m_crt_params_t &cp,
    const ozaki_mtl_z2m_epilogue_t &ep, id<MTLBuffer> status_flag,
    size_t mu_offset, size_t c_offset,
    id<MTLBuffer> crt_out_nf, bool *out_nf_tracked,
    size_t nu_offset) {
    if (out_nf_tracked) *out_nf_tracked = false;
    const bool guarded = (status_flag != nil);
    const Z2mLowSCrtPsos *low_s =
        (cp.s >= 8 && cp.s <= 14) ? z_ensure_low_s_crt_psos(st, cp.s) : nullptr;
    const bool has_spec = (cp.s == 15 || cp.s == 16 || cp.s == 18 || low_s != nullptr);
    const bool is_fast_a1_b0 =
        (ep.alpha_re_kind == 1 && ep.alpha_im_kind == 0 && ep.beta_kind == 0 &&
         ep.c_col_stride == 1u && (cp.N & 1) == 0 && ((nu_offset & 7u) == 0u));
    const bool is_pow2_tracked =
        (crt_out_nf != nil) &&
        (ep.alpha_im_kind == 0) &&
        (ep.alpha_re_kind == 1 || ep.alpha_re_kind == 2) &&
        (ep.beta_kind >= 0 && ep.beta_kind <= 2) &&
        (ep.c_col_stride == 1u) &&
        has_spec;

    id<MTLComputePipelineState> pso = nil;
    MTLSize grid = MTLSizeMake((NSUInteger)cp.N, (NSUInteger)cp.M, 1);
    MTLSize tg   = (ep.c_col_stride == 1u) ? MTLSizeMake(128, 2, 1) : MTLSizeMake(32, 8, 1);
    bool bind_nf = false;

    const bool alpha_exp_close =
        (ep.alpha_re_kind == 0 || ep.alpha_im_kind == 0 ||
         std::abs((int64_t)ep.alpha_re_exp2 - (int64_t)ep.alpha_im_exp2) <= 32LL);

    if (is_pow2_tracked) {
        if (low_s) {
            pso = guarded ? low_s->ep_pow2_guarded : low_s->ep_pow2;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_ep_pow2_s15_guarded : st->pso_crt_ep_pow2_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_ep_pow2_s16_guarded : st->pso_crt_ep_pow2_s16;
        } else {
            pso = guarded ? st->pso_crt_ep_pow2_s18_guarded : st->pso_crt_ep_pow2_s18;
        }
        bind_nf = true;
    } else if (is_fast_a1_b0 && has_spec) {
        if (low_s) {
            pso = guarded ? low_s->fast_vec2_guarded : low_s->fast_vec2;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_fast_vec2_s15_guarded : st->pso_crt_fast_vec2_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_fast_vec2_s16_guarded : st->pso_crt_fast_vec2_s16;
        } else {
            pso = guarded ? st->pso_crt_fast_vec2_s18_guarded : st->pso_crt_fast_vec2_s18;
        }
        grid = MTLSizeMake((NSUInteger)(cp.N >> 1), (NSUInteger)cp.M, 1);
        tg   = MTLSizeMake(64, 4, 1);
    } else if (alpha_exp_close && has_spec) {
        if (low_s) {
            pso = guarded ? low_s->ep_guarded : low_s->ep;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_ep_s15_guarded : st->pso_crt_ep_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_ep_s16_guarded : st->pso_crt_ep_s16;
        } else {
            pso = guarded ? st->pso_crt_ep_s18_guarded : st->pso_crt_ep_s18;
        }
    } else {
        pso = guarded ? st->pso_crt_guarded : st->pso_crt_unguarded;
        tg  = MTLSizeMake(32, 8, 1);
    }

    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_buf offset:mu_offset atIndex:1];
    [enc setBuffer:nu_buf offset:nu_offset atIndex:2];
    [enc setBuffer:c_out offset:c_offset atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
    if (bind_nf) [enc setBuffer:crt_out_nf offset:0 atIndex:(status_flag ? 7 : 6)];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    if (out_nf_tracked) *out_nf_tracked = bind_nf;
    return true;
}

bool z_encode_zherk_crt_cb(
    ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_rem, id<MTLBuffer> mu_L, id<MTLBuffer> c_out,
    const ozaki_mtl_z2m_crt_params_t &cp, const ozaki_mtl_z2m_epilogue_t &ep,
    id<MTLBuffer> crt_out_nf, id<MTLBuffer> status_flag, size_t c_offset) {
    const bool guarded = (status_flag != nil);
    const Z2mLowSCrtPsos *low_s =
        (cp.s >= 8 && cp.s <= 14) ? z_ensure_low_s_crt_psos(st, cp.s) : nullptr;
    const bool is_pow2_fast =
        (ep.alpha_im_kind == 0) &&
        (ep.alpha_re_kind == 1 || ep.alpha_re_kind == 2) &&
        (ep.beta_kind >= 0 && ep.beta_kind <= 2) &&
        (ep.c_col_stride == 1u) &&
        (cp.s == 15 || cp.s == 16 || cp.s == 18 || low_s != nullptr);

    id<MTLComputePipelineState> pso = nil;
    if (is_pow2_fast) {
        if (low_s) {
            pso = guarded ? low_s->zherk_upper_guarded : low_s->zherk_upper;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_zherk_upper_s15_guarded : st->pso_crt_zherk_upper_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_zherk_upper_s16_guarded : st->pso_crt_zherk_upper_s16;
        } else {
            pso = guarded ? st->pso_crt_zherk_upper_s18_guarded : st->pso_crt_zherk_upper_s18;
        }
    } else {
        pso = guarded ? st->pso_crt_zherk_upper_gen_guarded : st->pso_crt_zherk_upper_gen;
    }
    if (!pso || !crt_out_nf || pso.maxTotalThreadsPerThreadgroup < 256 || cp.N <= 0) return false;

    const uint64_t tiles = ((uint64_t)cp.N + 15ULL) >> 4;
    const uint64_t tri_blocks = (tiles * (tiles + 1ULL)) >> 1;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_L offset:0 atIndex:1];
    [enc setBuffer:c_out offset:c_offset atIndex:2];
    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    if (status_flag) {
        [enc setBuffer:status_flag offset:0 atIndex:5];
        [enc setBuffer:crt_out_nf offset:0 atIndex:6];
    } else {
        [enc setBuffer:crt_out_nf offset:0 atIndex:5];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tri_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    return true;
}

} // namespace ozaki_zgemm_host
