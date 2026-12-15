#include "ozaki_metal_fastmm_execute.h"
#include "ozaki_metal_zgemm_encode.h"
#include "../ozaki_cpu_threads.h"
#include "../ozaki_scaling.h"
#include <algorithm>
#include <cstring>

namespace ozaki_fastmm_host {
namespace {

using namespace ozaki_zgemm_host;
using Z = ozaki_complex64_t;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;

template <class T>
void copy_rows(T *dst, int to, const T *src, int from, int rows, int cols) {
    if (to == cols && from == cols) {
        memcpy(dst, src, size_t(rows) * cols * sizeof(T));
        return;
    }
    for (int i = 0; i < rows; ++i) {
        memcpy(dst + size_t(i) * to, src + size_t(i) * from, cols * sizeof(T));
    }
}

template <class T>
View bind(const T *src, size_t offset, int stride, int rows, int cols,
          id<MTLBuffer> direct, id<MTLBuffer> stage, bool read = true) {
    if (direct) return {direct, offset * sizeof(T), stride};
    if (read) copy_rows(static_cast<T *>(stage.contents), cols, src + offset, stride, rows, cols);
    return {stage, 0, cols};
}

template <class T>
Tile bind_tile(const ExecutionContext &op, const Problem<T> &x, Shape d,
               size_t i, size_t j, size_t k) {
    const auto &buffers = op.st.buf;
    const auto &direct = op.direct;
    return {d,
            bind(x.a, i * x.lda + k, x.lda, d.m, d.k, direct.a, buffers[StageA]),
            bind(x.b, k * x.ldb + j, x.ldb, d.k, d.n, direct.b, buffers[StageB]),
            bind(x.c, i * x.ldc + j, x.ldc, d.m, d.n, direct.c, buffers[StageC],
                 k == 0 && !zero(x.beta)),
            i * sizeof(int32_t), j * sizeof(int32_t), k > 0};
}

void repeat_moduli(const ExecutionContext &op, int first) {
    const auto &p = op.plan;
    if (p.planes <= first) return;
    const auto *src = static_cast<const uint32_t *>(op.st.buf[Moduli].contents);
    auto *dst = static_cast<uint32_t *>(op.st.buf[Repeated].contents);
    for (int i = first; i < p.planes; ++i) {
        dst = std::fill_n(dst, p.group, src[i]);
    }
}

// Match the row and chunked column buffers of ozaki_metal_gpu_shifts_strided.
uint64_t real_scan_bytes(Shape d, bool check_c) {
    const int chunks = d.n < 64 ? 0 : d.k >= 1024 ? 8 : d.k >= 512 ? 4 : d.k >= 256 ? 2 : 0;
    return 8ULL * (uint64_t(d.m) + uint64_t(d.n) * (1 + chunks)) + (check_c ? 4 : 0);
}

int scale(const ExecutionContext &op, const Problem<double> &x, const Tile &v,
          ozaki_moduli_table_t &table, bool &) {
    const auto &rt = op.rt;
    auto &st = op.st;
    if (ozaki_init_moduli_table(x.s, &table)) return -1;
    std::copy_n(table.m, x.s, static_cast<uint32_t *>(st.buf[Moduli].contents));
    repeat_moduli(op, !op.plan.winograd());

    const auto [m, n, k] = x.d;
    auto *mu = static_cast<int32_t *>(st.buf[Mu].contents);
    auto *nu = static_cast<int32_t *>(st.buf[Nu].contents);
    const bool check_c = !zero(x.beta) && v.c.buffer;
    if (st.scaling && v.a.buffer && v.b.buffer &&
        op.workspace.allow_scaling(real_scan_bytes(x.d, check_c))) {
        const ozaki_metal_strided_view a{v.a.buffer, 0, uint32_t(v.a.stride), 1};
        const ozaki_metal_strided_view b{v.b.buffer, 0, 1, uint32_t(v.b.stride)};
        const ozaki_metal_strided_view c{v.c.buffer, 0, uint32_t(v.c.stride), 1};
        ozaki_metal_scaling_stats stats{};
        const int rc = ozaki_metal_gpu_shifts_strided(
            st.scaling, rt.queue, rt.tile->pso_raw_block, rt.tile_m, rt.tile_n,
            rt.tile_sg, op.limits.safe_k, m, n, k, a, b, check_c ? &c : nullptr,
            &table, OZAKI_SCALE_FAST, mu, nu, &stats);
        op.workspace.record_live_peak();
        if (op.limits.cap || op.limits.profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE)
            ozaki_metal_scaling_trim(st.scaling);
        if (rc == OZAKI_METAL_SCALING_NONFINITE) return -1;
        if (rc == OZAKI_METAL_SCALING_ERROR) return -3;
        if (rc == OZAKI_METAL_SCALING_OK) return 0;
    }
    if (!all_finite(x.a, m, k, x.lda) || !all_finite(x.b, k, n, x.ldb) ||
        (check_c && !all_finite(x.c, m, n, x.ldc))) return -1;
    return ozaki_compute_shifts_strided_finite(m, n, k, x.a, x.lda, 1, x.b, x.ldb, 1,
                                                &table, OZAKI_SCALE_FAST, mu, nu) ? -1 : 0;
}

int complex_shifts_host(const Problem<Z> &x, double budget, int32_t *mu, int32_t *nu) {
    if (!zero(x.beta) && !all_finite(x.c, x.d.m, x.d.n, x.ldc)) return -1;
    __block int bad = 0;
    ozaki_cpu_dispatch_apply((size_t(x.d.m) + 31) / 32, ^(size_t group) {
        const auto end = std::min<size_t>(x.d.m, (group + 1) * 32);
        for (size_t i = group * 32; i < end; ++i) {
            const Z *row = x.a + i * x.lda;
            if (!all_finite(row, 1, x.d.k, x.lda)) {
                __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                return;
            }
            mu[i] = z_fast_shift_vector_host(x.d.k, row, 1, budget);
        }
    });
    if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) return -1;

    // Read adjacent columns together, preserving the scalar sum order in K.
    ozaki_cpu_dispatch_apply((size_t(x.d.n) + 63) / 64, ^(size_t group) {
        const size_t j = 64 * group;
        const size_t width = std::min<size_t>(64, x.d.n - j);
        double peak[64]{}, norm[64]{};
        for (int k = 0; k < x.d.k; ++k) {
            const Z *row = x.b + size_t(k) * x.ldb + j;
            for (size_t t = 0; t < width; ++t) {
                if (!finite_value(row[t])) {
                    __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                    return;
                }
                peak[t] = std::max({peak[t], std::fabs(row[t].re), std::fabs(row[t].im)});
            }
        }
        for (int k = 0; k < x.d.k; ++k) {
            const Z *row = x.b + size_t(k) * x.ldb + j;
            for (size_t t = 0; t < width; ++t) {
                if (!peak[t]) continue;
                const double re = row[t].re / peak[t], im = row[t].im / peak[t];
                norm[t] += re * re + im * im;
            }
        }
        for (size_t t = 0; t < width; ++t) {
            nu[j + t] = peak[t] ? int32_t(std::floor(
                0.5 * budget - (std::log2(peak[t]) + 0.5 * std::log2(norm[t])))) : 0;
        }
    });
    return __atomic_load_n(&bad, __ATOMIC_RELAXED) ? -1 : 0;
}

bool encode_complex_operand(const ExecutionContext &op, const Tile &v, Encoder enc,
                            bool a) {
    const auto &p = op.plan;
    const auto &view = a ? v.a : v.b;
    const auto &st = op.st;
    const auto *mbuf = static_cast<const ozaki_mtl_z2m_moduli_buf_t *>(st.buf[ZModuli].contents);
    const int rows = a ? v.d.m : v.d.n;
    const ozaki_mtl_z2m_encode_params_t params = {
        rows, v.d.k, a ? p.padded.m : p.padded.n, p.padded.k, p.planes / 2, 0,
        a ? uint32_t(view.stride) : 1u, a ? 1u : uint32_t(view.stride), 0, 0, uint32_t(rows), 0
    };
    return z_encode_operand_enc(&st.z, enc, view.buffer, st.buf[a ? Mu : Nu],
                                st.buf[a ? AMod : BMod], *mbuf, params);
}

// Finish all global shifts and the finite check before the first C tile.
// An ambiguous norm requires the host path, including a fresh encoding.
int complex_scan(const ExecutionContext &op, const Problem<Z> &x, const Tile &v,
                 const ozaki_mtl_z2m_moduli_buf_t &mbuf, double budget) {
    const auto &st = op.st;
    const auto &z = st.z;
    const auto &p = op.plan;
    const auto &buf = st.buf;
    const auto pso = p.stream ? z.pso_scale_only_256 : z.pso_fused_256;
    const uint32_t threads = pso.maxTotalThreadsPerThreadgroup >= 256 ? 256 : 128;
    ozaki_mtl_z2m_fused_se_params_t fa{};
    z_fill_fused_se_params(x.d.m, x.d.k, p.padded.m, p.padded.k, x.s, false,
                           v.a.stride, 1, 0, threads, budget, fa);
    // Preserve the additional 16-term safety margin of the FastMM row scan.
    const uint32_t row_terms = 2 * ((uint32_t(x.d.k) + threads - 1) / threads) + 16;
    ozaki_mtl_z2m_col_reduce_params_t row{};
    z_fill_col_reduce_params(x.d.m, x.d.k, 1, row_terms, 0, budget, row);
    fa.allow_gpu_accept = row.allow_gpu_accept;
    fa.inv_one_minus_margin = row.inv_one_minus_margin;
    fa.inv_one_plus_margin = row.inv_one_plus_margin;

    uint32_t chunk, chunks, terms;
    z_choose_col_chunks(x.d.k, chunk, chunks, terms);
    const ozaki_mtl_z2m_col_chunk_params_t cp = {
        uint32_t(x.d.n), uint32_t(x.d.k), 1, uint32_t(v.b.stride), chunk, chunks, 0, 0
    };
    ozaki_mtl_z2m_col_reduce_params_t rp{};
    z_fill_col_reduce_params(x.d.n, x.d.k, chunks, terms, 0, budget, rp);
    auto *status = static_cast<uint32_t *>(buf[Status].contents);
    std::fill_n(status, 4, 0u);
    const auto cb = [op.rt.queue commandBuffer];
    if (!cb) return -3;
    auto pass = [&](MTLDispatchType type, auto encode) {
        auto enc = [cb computeCommandEncoderWithDispatchType:type];
        if (!enc) return false;
        const bool ok = encode(enc);
        [enc endEncoding];
        return ok;
    };
    auto scan_b = [&](Encoder enc) {
        return z_encode_col_chunked_enc(&z, enc, v.b.buffer, buf[Partials], cp);
    };
    auto reduce = [&](Encoder enc) {
        return z_encode_col_reduce_enc(&z, enc, buf[Partials], buf[Nu], buf[ScanB], buf[Status], rp);
    };
    auto check_c = [&](Encoder enc) {
        return zero(x.beta) || !v.c.buffer || z_encode_finite_check_enc(
            &z, enc, v.c.buffer, buf[Status], x.d.m, x.d.n, v.c.stride, 1);
    };
    auto scan_and_encode = [&](Encoder enc) {
        return z_encode_fused_se_enc(&z, enc, v.a.buffer, buf[Mu], buf[ScanA], buf[AMod],
                                     mbuf, buf[Status], fa, threads) &&
               encode_complex_operand(op, v, enc, false) && check_c(enc);
    };
    auto scan_only = [&](Encoder enc) {
        return z_encode_scale_only_enc(&z, enc, v.a.buffer, buf[Mu], buf[ScanA],
                                       buf[Status], fa, threads) && scan_b(enc) && check_c(enc);
    };
    const bool ready = p.stream
        ? pass(MTLDispatchTypeConcurrent, scan_only) && pass(MTLDispatchTypeSerial, reduce)
        : pass(MTLDispatchTypeSerial, scan_b) && pass(MTLDispatchTypeSerial, reduce) &&
          pass(MTLDispatchTypeConcurrent, scan_and_encode);
    if (!ready) return OZAKI_METAL_SCALING_FALLBACK;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -3;
    if (*status & OZ_ZFLAG_NONFINITE) return -1;
    return *status & OZ_ZFLAG_AMBIGUOUS ? OZAKI_METAL_SCALING_FALLBACK : 0;
}

int scale(const ExecutionContext &op, const Problem<Z> &x, const Tile &v,
          ozaki_z2m_moduli_table_t &table, bool &encoded) {
    if (ozaki_z2m_moduli_init(x.s, &table)) return -1;
    const double budget = ozaki_scaling_log2_budget(&table.crt_table);
    if (!std::isfinite(budget)) return -1;
    const auto &buf = op.st.buf;
    auto *mbuf = static_cast<ozaki_mtl_z2m_moduli_buf_t *>(buf[ZModuli].contents);
    z_fill_moduli_buf(table, *mbuf);
    z_fill_duplicated_moduli(buf[Moduli], table);
    repeat_moduli(op, 0);
    if (op.plan.bytes[Status]) {
        const int rc = complex_scan(op, x, v, *mbuf, budget);
        if (rc <= 0) {
            encoded = rc == 0 && !op.plan.stream;
            return rc;
        }
    }
    return complex_shifts_host(x, budget, static_cast<int32_t *>(buf[Mu].contents),
                               static_cast<int32_t *>(buf[Nu].contents));
}

struct CrtKernel {
    Pipeline pipeline;
    int width;     // 0 for a general kernel, otherwise vector width
    bool epilogue;
};

CrtKernel select_crt(const SmirnovMetalState &st, const Tile &v, int s, bool fused,
                     const ozaki_mtl_crt_epilogue_t &ep) {
    const bool fast = ep.alpha_kind == OZAKI_ALPHA_ONE && ep.beta_kind == 0;
    if (fused) {
        if (s == 14) return {fast ? st.pso_wino_fused_q7_crt_s14 :
                                   st.pso_wino_fused_q7_crt_ep_s14, 1, true};
        if (s == 16) return {fast ? st.pso_wino_fused_q7_crt_s16 :
                                   st.pso_wino_fused_q7_crt_ep_s16, 1, true};
        return {st.pso_wino_fused_q7_crt_general, 0, true};
    }
    if (v.d.n % 4 == 0 && v.nu_offset % 16 == 0 && (s == 14 || s == 16)) {
        if (fast && v.c.stride == v.d.n)
            return {s == 14 ? st.pso_crt_const_vec4_s14 : st.pso_crt_const_vec4_s16, 4, false};
        return {s == 14 ? st.pso_crt_const_vec4_ep_s14 : st.pso_crt_const_vec4_ep_s16, 4, true};
    }
    return {st.pso_crt_epilogue, 0, true};
}

CrtKernel select_crt(const SmirnovMetalState &st, const Tile &v, int s, bool fused,
                     const ozaki_mtl_z2m_epilogue_t &ep) {
    const bool fast = ep.alpha_re_kind == OZAKI_ALPHA_ONE &&
                      ep.alpha_im_kind == OZAKI_ALPHA_ZERO && ep.beta_kind == 0;
    if (fast && (fused || (v.d.n % 2 == 0 && v.nu_offset % 8 == 0))) {
        if (s == 15) return {fused ? st.pso_wino_fused_z2m_q7_crt_s15 :
                                    st.z.pso_crt_fast_vec2_s15, 2, true};
        if (s == 16) return {fused ? st.pso_wino_fused_z2m_q7_crt_s16 :
                                    st.z.pso_crt_fast_vec2_s16, 2, true};
        if (s == 18) return {fused ? st.pso_wino_fused_z2m_q7_crt_s18 :
                                    st.z.pso_crt_fast_vec2_s18, 2, true};
    }
    return {fused ? st.pso_wino_fused_z2m_q7_crt_epilogue : st.z.pso_crt_unguarded, 0, true};
}

template <class T, class Table>
bool crt(const ExecutionContext &op, const Problem<T> &x, const Table &table,
         FastMMCommands &commands, const Tile &v) {
    constexpr bool z = Problem<T>::complex;
    const auto &p = op.plan;
    const auto &st = op.st;
    const bool fused = p.fused_crt;
    const int m = v.d.m, n = v.d.n;
    std::conditional_t<z, ozaki_mtl_z2m_epilogue_t, ozaki_mtl_crt_epilogue_t> ep{};
    if constexpr (z) {
        if (!z_fill_epilogue(x.alpha, x.beta, v.c.stride, 1, ep)) return false;
    } else {
        ozaki_alpha_decomp_t alpha{};
        if (ozaki_decompose_alpha(x.alpha, &alpha)) return false;
        ozaki_mtl_fill_crt_epilogue(alpha, x.beta, v.c.stride, 1, ep);
    }
    const auto kernel = select_crt(st, v, x.s, fused, ep);
    const ozaki_mtl_wino_fused_crt_params_t wp{p.p_stride(), m, n, p.sub.m, p.sub.n, x.s, 0};
    return commands.serial(kStageCrt, [&](Encoder enc) {
        [enc setComputePipelineState:kernel.pipeline];
        [enc setBuffer:st.buf[fused ? P0 : Rem] offset:0 atIndex:0];
        [enc setBuffer:st.buf[Mu] offset:v.mu_offset atIndex:1];
        [enc setBuffer:st.buf[Nu] offset:v.nu_offset atIndex:2];
        [enc setBuffer:v.c.buffer offset:v.c.offset atIndex:3];
        if (fused && kernel.width) {
            [enc setBytes:&wp length:sizeof(wp) atIndex:4];
        } else {
            std::conditional_t<z, ozaki_mtl_z2m_crt_params_t, ozaki_mtl_crt_params_t> cp{};
            if constexpr (z) z_fill_crt_params(table, m, n, cp);
            else ozaki_mtl_fill_crt_params(&table, m, n, &cp);
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            if (fused) [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        }
        if (kernel.epilogue) [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        if (!kernel.width) {
            const int cols = fused ? p.sub.n : n;
            const int rows = fused ? p.sub.m : m;
            [enc dispatchThreadgroups:MTLSizeMake((cols + 15) / 16, (rows + 15) / 16, fused ? 4 : 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else if (fused) {
            const auto tg = std::min<NSUInteger>(128, kernel.pipeline.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreadgroups:MTLSizeMake((p.sub.n + tg - 1) / tg, p.sub.m, z ? 2 : 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((n / kernel.width + 31) / 32, (m + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
    });
}

} // namespace

template <class T>
int ExecutionContext::execute(const Problem<T> &x) const {
    constexpr bool complex = Problem<T>::complex;
    const bool blocked = plan.kind == Execution::Blocked;
    Tile full{x.d, {direct.a, 0, x.lda}, {direct.b, 0, x.ldb}, {direct.c, 0, x.ldc}, 0, 0, false};
    if (!blocked) full = bind_tile(*this, x, x.d, 0, 0, 0);
    const double start = now_ms();
    if (!full.c.buffer && !zero(x.beta) && !all_finite(x.c, x.d.m, x.d.n, x.ldc)) return -1;
    std::conditional_t<complex, ozaki_z2m_moduli_table_t, ozaki_moduli_table_t> table{};
    bool encoded = false;
    const int rc = scale(*this, x, full, table, encoded);
    if (rc) return rc;
    if (info) info->encode_ms += now_ms() - start;

    FastMMCommands commands(rt, &st, plan.sliced, info);
    if (complex && !encoded && !plan.stream) {
        auto enc = commands.begin(MTLDispatchTypeConcurrent, kStageEncode);
        if (!enc) return -3;
        const bool ok = encode_complex_operand(*this, full, enc, true) &&
                        encode_complex_operand(*this, full, enc, false);
        [enc endEncoding];
        if (!ok) return -3;
    }

    // One global scale, then one CRT per output tile after all K blocks.
    // Drain every staged input before reusing it, and C before copying back.
    const auto step = plan.tile;
    for (int i = 0; i < x.d.m;) {
        const int m = std::min(step.m, x.d.m - i);
        for (int j = 0; j < x.d.n;) {
            const int n = std::min(step.n, x.d.n - j);
            Tile v = full;
            for (int k = 0; k < x.d.k;) {
                const int length = std::min(step.k, x.d.k - k);
                auto tile_plan = plan;
                if (blocked) {
                    v = bind_tile(*this, x, {m, n, length}, i, j, k);
                    tile_plan.shrink_to(v.d, limits);
                }
                if (!encode_products(rt, st, commands, tile_plan, limits, v, complex)) return -3;
                k += length;
                if ((k < x.d.k && (!direct.a || !direct.b)) || commands.near_counter_limit()) {
                    if (!commands.flush()) return -3;
                }
            }
            if (!crt(*this, x, table, commands, v) || !commands.flush()) return -3;
            if (!direct.c) {
                copy_rows(x.c + size_t(i) * x.ldc + j, x.ldc,
                          static_cast<const T *>(v.c.buffer.contents), n, m, n);
            }
            j += n;
        }
        i += m;
    }

    if (info) {
        info->peak_scratch_bytes = plan.scratch;
        info->total_workspace_bytes = workspace.peak_live_bytes();
        info->algo_used = plan.algo;
        info->tensor_rank = plan.winograd() ? 7 : 40;
        info->winograd_slices_used = plan.winograd() ? plan.planes : int(plan.has_even_winograd());
        info->odd_slices_used = plan.winograd() ? 0 : plan.planes - int(!complex);
        info->standard_slices_used = plan.planes - info->odd_slices_used - info->winograd_slices_used;
        info->group_batch_slices = plan.wave;
    }
    return 0;
}

template int ExecutionContext::execute(const Problem<double> &) const;
template int ExecutionContext::execute(const Problem<Z> &) const;

} // namespace ozaki_fastmm_host
