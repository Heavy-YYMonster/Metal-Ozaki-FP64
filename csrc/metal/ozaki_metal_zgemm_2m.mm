#include "ozaki_metal_zgemm_2m.h"
#include "ozaki_metal_zgemm_encode.h"
#include "ozaki_metal_zgemm_prepared.h"
#include "../ozaki_scaling.h"
#include <cmath>
#include <cstring>
#include <vector>

namespace ozaki_zgemm_host {

namespace {
using Z = ozaki_complex64_t;
using Encoder = id<MTLComputeCommandEncoder>;
using Command = id<MTLCommandBuffer>;
using Buffer = id<MTLBuffer>;

// A and B are collections of vectors along K. A panel changes the starting
// vector but never the element stride. Values can be host-backed or a subview.
struct Operand {
    ozaki_metal_buf_view view;
    uint32_t stride, step;
    bool conjugate;
    int count, padded;
    Buffer shifts, scan, planes;

    const Z *data() const {
        return reinterpret_cast<const Z *>(static_cast<const char *>(view.buf.contents) + view.byte_offset);
    }
};

struct FastScan {
    Buffer partials = nil;
    ozaki_mtl_z2m_fused_se_params_t fused = {};
    ozaki_mtl_z2m_col_chunk_params_t chunk = {};
    ozaki_mtl_z2m_col_reduce_params_t reduce = {};
    uint32_t terms = 0;
    bool column() const { return partials != nil; }
};

struct Product {
    const ozaki_metal_zgemm_runtime_t &rt;
    ZgemmMetalState *st;
    const ResolvedZgemmOptions &options;
    int M, N, K, s, batch, n_pad, k_pad, panel_rows, panel_pad, panels, k_block, imbalance;
    double log2_budget;
    uint64_t workspace = 0;
    uint32_t repairs = 0;
    ozaki_mtl_z2m_moduli_buf_t moduli = {};
    ozaki_mtl_z2m_crt_params_t crt = {};

    Product(const ozaki_metal_zgemm_runtime_t &rt, ZgemmMetalState *st, const ResolvedZgemmOptions &ro,
            int m, int n, int k, int s, double budget, int rows = 0)
        : rt(rt), st(st), options(ro), M(m), N(n), K(k), s(s), batch(2 * s),
          n_pad(ozaki_mtl_round_up_i(n, rt.tile_n)), k_pad(ozaki_mtl_round_up_i(k, 32)),
          panel_rows(rows ? rows : z_resolve_2m_panel_rows(rt, m, n, k, batch)),
          panel_pad(ozaki_mtl_round_up_i(panel_rows, rt.tile_m)),
          panels(panel_rows > 0 ? 1 + (m - 1) / panel_rows : 0),
          k_block(z_resolve_safe_k_block(rt.max_safe_k_block)),
          imbalance(ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO ? ro.imbalance_delta_bits : 0),
          log2_budget(budget) {}

    bool valid() const {
        return panels > 0 && panel_pad > 0 && n_pad > 0 && k_pad > 0 &&
               int64_t(panel_pad) * k_pad <= INT32_MAX && int64_t(n_pad) * k_pad <= INT32_MAX;
    }

    bool reserve(const ozaki_z2m_moduli_table_t &table, int status_words, bool reuse_b, bool track_output) {
        z_fill_moduli_buf(table, moduli);
        z_fill_crt_params(table, panel_rows, N, crt);
        using Stats = ozaki_mtl_z2m_scale_stats_t;
        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(Stats), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t),
                                    {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {status_words}, workspace) ||
            (track_output && !z_reset_crt_out_nf(st, rt.dev, workspace)) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod, 1, {batch, panel_pad, k_pad}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem, 1, {batch, panel_rows, N}, workspace)) return false;

        if (!reuse_b &&
            (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
             !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(Stats), {N}, workspace) ||
             !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, n_pad, k_pad}, workspace))) return false;
        z_fill_duplicated_moduli(st->buf_moduli_2s, table);
        return true;
    }

    bool prepare_scan(const Operand &x, uint32_t threads, Buffer __strong &scratch, FastScan &scan) {
        if (x.stride == 1 && x.step > 1 && K >= 32) {
            uint32_t chunk_k, chunks;
            z_choose_col_chunks(K, chunk_k, chunks, scan.terms);
            if (!ozaki_mtl_alloc_shared(rt.dev, scratch, sizeof(ozaki_mtl_z2m_col_partial_t),
                                        {int(chunks), x.count}, workspace)) return false;
            scan.partials = scratch;
            scan.chunk = {uint32_t(x.count), uint32_t(K), x.stride, x.step, chunk_k, chunks, 0u, 0u};
            z_fill_col_reduce_params(x.count, K, chunks, scan.terms, imbalance, log2_budget, scan.reduce);
        } else {
            scan.terms = 2u * ((uint32_t(K) + threads - 1u) / threads);
            z_fill_fused_se_params(x.count, K, x.padded, k_pad, s, x.conjugate, x.stride, x.step,
                                   imbalance, threads, log2_budget, scan.fused);
        }
        return true;
    }

    void report(ozaki_metal_zgemm_info_t *info, uint64_t start, Z2mTimeline &timeline,
                uint64_t reported_workspace) const {
        if (!info) return;
        auto &p = info->profile;
        p.native_total_ms = double(ozaki_mtl_now_ns() - start) * 1e-6;
        timeline.finish();
        p.effective_k_block = k_block;
        p.k_block_count = 1 + (k_pad - 1) / k_block;
        p.actual_scale_backend = options.scale_mode == OZAKI_SCALE_FAST ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        p.actual_encode_backend = p.actual_crt_backend = OZAKI_METAL_GPU;
        p.actual_crt_mode = OZAKI_CRT_LIMB16;
        p.panel_rows = panel_rows;
        p.panel_count = panels;
        p.slot_count = 1;
        p.tile_m = rt.tile_m;
        p.tile_n = rt.tile_n;
        p.tile_simdgroups = rt.tile_sg;
        p.workspace_bytes = reported_workspace;
        p.workspace_reserved_bytes = z_reserved_bytes(st);
        p.fast_host_vectors = repairs;
        info->actual_backend = OZAKI_BACKEND_METAL;
        info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        info->actual_s = s;
        info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        info->fell_back_nonfinite = info->fell_back_imbalance = 0;
    }
};

// Only this scope borrows the live input/output views. The pool and any
// NoCopy wrappers outlive every command, including the ambiguity replay.
struct Execution {
    Product &p;
    const ozaki_metal_zgemm_runtime_t &rt;
    ZgemmMetalState *st;
    Z2mTimeline &timeline;
    Operand a, b;
    ozaki_metal_buf_view c;
    const ozaki_mtl_z2m_epilogue_t &ep;
    bool reuse_b, check_c, split;
    Buffer output_flag;
    bool tracked;
    uint32_t threads = 0;
    FastScan sa, sb;

    Execution(Product &product, Z2mTimeline &timeline, const ZBlasLayout &layout,
              ozaki_metal_buf_view A, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
              const ozaki_mtl_z2m_epilogue_t &ep, const ozaki_metal_prepared_b_zgemm_t *pb,
              bool reuse_b, bool check_c, bool split, bool track_output)
        : p(product), rt(p.rt), st(p.st), timeline(timeline),
          a{A, layout.a_vec_stride, layout.a_elem_stride, layout.conj_a, p.M,
            p.panels == 1 ? p.panel_pad : p.M, st->buf_mu, st->buf_scan_a, st->buf_A_mod},
          b{B, layout.b_vec_stride, layout.b_elem_stride, layout.conj_b, p.N, p.n_pad,
            pb ? pb->buf_nu_2m : st->buf_nu, st->buf_scan_b, pb ? pb->buf_B_mod_2m : st->buf_B_mod},
          c(C), ep(ep), reuse_b(reuse_b), check_c(check_c), split(split),
          output_flag(track_output ? st->buf_crt_out_nf : nil), tracked(track_output) {}

    bool encode(Encoder enc, const Operand &x, int first, int count, int padded) const {
        const ozaki_mtl_z2m_encode_params_t params = {
            count, p.K, padded, p.k_pad, p.s, uint32_t(x.conjugate),
            x.stride, x.step, 0, 0u, uint32_t(count), 0u};
        return z_encode_operand_enc(st, enc, x.view.buf, x.shifts, x.planes, p.moduli, params,
                                    x.view.byte_offset + size_t(first) * x.stride * sizeof(Z),
                                    size_t(first) * sizeof(int32_t));
    }

    bool encode_all(Encoder enc, const Operand &x) const {
        return encode(enc, x, 0, x.count, x.padded);
    }

    // With stage profiling the two command buffers are separate. Prepare
    // both before submitting either, so encoder failure cannot write C.
    bool multiply(Command gemm, Command crt, Buffer status, int first, int rows, int padded) {
        ozaki_mtl_gemm_params_t gp = {};
        gp.M = rows;
        gp.N = p.N;
        gp.M_pad = padded;
        gp.N_pad = p.n_pad;
        gp.K_pad = p.k_pad;
        gp.swizzle_log2 = z_resolve_effective_swizzle(
            rt.supports_apple10, p.options.tile_swizzle_log2, p.options.has_explicit_swizzle,
            rows, p.N, rt.tile_m, rt.tile_n);
        if (!z_encode_gemm_k_blocks(rt, gemm, p.batch, p.k_block, a.planes, b.planes,
                                    st->buf_C_rem, st->buf_moduli_2s, gp, status)) return false;
        p.crt.M = rows;
        bool panel_tracked = false;
        if (!z_encode_crt_cb(st, crt, st->buf_C_rem, a.shifts, b.shifts, c.buf, p.crt, ep, status,
                             size_t(first) * sizeof(int32_t),
                             c.byte_offset + size_t(first) * ep.c_row_stride * sizeof(Z),
                             output_flag, &panel_tracked)) return false;
        tracked &= panel_tracked;
        return true;
    }

    bool single(Command prep, Buffer status) {
        Command gemm = split ? [rt.queue commandBuffer] : prep;
        Command crt = split ? [rt.queue commandBuffer] : prep;
        if (!gemm || !crt || !multiply(gemm, crt, status, 0, p.M, p.panel_pad)) return false;
        if (!split) return timeline.submit(prep, OZAKI_METAL_STAGE_GPU_PANEL, 0, 0, 0, p.M, p.panel_pad);
        return timeline.submit(gemm, OZAKI_METAL_STAGE_GEMM_MOD_U8, 0, 0, 0, p.M, p.panel_pad) &&
               timeline.submit(crt, OZAKI_METAL_STAGE_CRT, 0, 0, 0, p.M, p.panel_pad);
    }

    bool panels(Command prep, Buffer status) {
        if (prep) {
            [prep commit];
            [prep waitUntilCompleted];
            if (prep.status != MTLCommandBufferStatusCompleted) return false;
        }
        // Do not write any panel until the entire preflight has succeeded.
        if (status && *static_cast<const uint32_t *>(status.contents)) return true;
        for (int i = 0; i < p.panels; ++i) {
            const int begin = i * p.panel_rows;
            const int rows = std::min(p.panel_rows, p.M - begin);
            const int padded = ozaki_mtl_round_up_i(rows, rt.tile_m);
            Command enc = [rt.queue commandBuffer];
            Command gemm = split ? [rt.queue commandBuffer] : enc;
            Command crt = split ? [rt.queue commandBuffer] : enc;
            if (!gemm || !crt ||
                !with_prep_encoder(enc, [&](Encoder e) { return encode(e, a, begin, rows, padded); }) ||
                !multiply(gemm, crt, status, begin, rows, padded)) return false;
            if (split) {
                if (!timeline.submit(enc, OZAKI_METAL_STAGE_ENCODE_A, i, 0, begin, rows, padded) ||
                    !timeline.submit(gemm, OZAKI_METAL_STAGE_GEMM_MOD_U8, i, 0, begin, rows, padded) ||
                    !timeline.submit(crt, OZAKI_METAL_STAGE_CRT, i, 0, begin, rows, padded)) return false;
            } else if (!timeline.submit(enc, OZAKI_METAL_STAGE_GPU_PANEL, i, 0, begin, rows, padded)) {
                return false;
            }
        }
        return true;
    }

    // Already verified shifts: ACCU, or an ambiguity replay after FAST.
    bool known_shifts(bool encode_b) {
        if (output_flag) {
            *static_cast<uint32_t *>(output_flag.contents) = 0;
            tracked = true;
        }
        Command prep = nil;
        if (p.panels == 1) {
            prep = [rt.queue commandBuffer];
            if (!with_prep_encoder(prep, [&](Encoder enc) {
                    return encode_all(enc, a) && (split || !encode_b || encode_all(enc, b));
                })) return false;
            if (!split) return single(prep, nil);
            if (!timeline.submit(prep, OZAKI_METAL_STAGE_ENCODE_A, 0, 0, 0, p.M, p.panel_pad)) return false;
        }
        if (encode_b) {
            Command cb = [rt.queue commandBuffer];
            if (!with_prep_encoder(cb, [&](Encoder enc) { return encode_all(enc, b); })) return false;
            if (split) {
                if (!timeline.submit(cb, OZAKI_METAL_STAGE_ENCODE_B, 0, 0, 0, p.N, p.n_pad)) return false;
            } else {
                prep = cb;
            }
        }
        return p.panels == 1 ? single(prep, nil) : panels(prep, nil);
    }

    bool chunk(Encoder enc, const Operand &x, const FastScan &scan) const {
        return z_encode_col_chunked_enc(st, enc, x.view.buf, scan.partials, scan.chunk, x.view.byte_offset);
    }

    bool reduce(Encoder enc, const Operand &x, const FastScan &scan) const {
        return z_encode_col_reduce_enc(st, enc, scan.partials, x.shifts, x.scan, st->buf_status, scan.reduce);
    }

    bool scale_a(Encoder enc) const {
        return z_encode_scale_only_enc(st, enc, a.view.buf, a.shifts, a.scan, st->buf_status,
                                       sa.fused, threads, a.view.byte_offset);
    }

    bool fast_encode(Encoder enc, const Operand &x, const FastScan &scan) const {
        if (scan.column()) return encode_all(enc, x);
        return z_encode_fused_se_enc(st, enc, x.view.buf, x.shifts, x.scan, x.planes,
                                     p.moduli, st->buf_status, scan.fused, threads, x.view.byte_offset);
    }

    bool validate(Encoder enc) const {
        return z_encode_finite_check_enc(st, enc, c.buf, st->buf_status, p.M, p.N,
                                         ep.c_row_stride, ep.c_col_stride, c.byte_offset);
    }

    // Three encoder boundaries in the column case. Concurrent work within
    // each boundary is independent. A streamed A is only scaled here.
    bool combined_prep(Command cb) const {
        const bool columns = sa.column() || sb.column();
        const bool stream = p.panels > 1;
        if (columns) {
            if (!with_prep_encoder(cb, [&](Encoder enc) {
                    // Overlap the cheap row scan of A with the column scan of B.
                    const bool ok = sa.column() ? chunk(enc, a, sa) : (!stream || scale_a(enc));
                    return ok && (!sb.column() || chunk(enc, b, sb));
                }) ||
                !with_prep_encoder(cb, [&](Encoder enc) {
                    return (!sa.column() || reduce(enc, a, sa)) &&
                           (!sb.column() || reduce(enc, b, sb));
                })) return false;
        }
        if (stream && columns && reuse_b && !check_c) return true;
        return with_prep_encoder(cb, [&](Encoder enc) {
            const bool ok = stream ? (columns || scale_a(enc)) : fast_encode(enc, a, sa);
            return ok && (reuse_b || fast_encode(enc, b, sb)) && (!check_c || validate(enc));
        });
    }

    bool scan_columns(Command cb, const Operand &x, const FastScan &scan) const {
        return !scan.column() ||
               (with_prep_encoder(cb, [&](Encoder enc) { return chunk(enc, x, scan); }) &&
                with_prep_encoder(cb, [&](Encoder enc) { return reduce(enc, x, scan); }));
    }

    // The diagnostic timeline submits one command per measured stage.
    bool staged_prep() const {
        Command ca = [rt.queue commandBuffer];
        if (!scan_columns(ca, a, sa)) return false;
        if (p.panels == 1) {
            if (!with_prep_encoder(ca, [&](Encoder enc) { return fast_encode(enc, a, sa); }) ||
                !timeline.submit(ca, OZAKI_METAL_STAGE_ENCODE_A, 0, 0, 0, p.M, p.panel_pad)) return false;
        } else {
            if (!sa.column() && !with_prep_encoder(ca, [&](Encoder enc) { return scale_a(enc); })) return false;
            const int padded = ozaki_mtl_round_up_i(p.M, rt.tile_m);
            if (!timeline.submit(ca, OZAKI_METAL_STAGE_SCALE, -1, -1, 0, p.M, padded)) return false;
        }
        if (!reuse_b) {
            Command cb = [rt.queue commandBuffer];
            if (!scan_columns(cb, b, sb) ||
                !with_prep_encoder(cb, [&](Encoder enc) { return fast_encode(enc, b, sb); }) ||
                !timeline.submit(cb, OZAKI_METAL_STAGE_ENCODE_B, 0, 0, 0, p.N, p.n_pad)) return false;
        }
        if (!check_c) return true;
        Command cc = [rt.queue commandBuffer];
        return with_prep_encoder(cc, [&](Encoder enc) { return validate(enc); }) &&
               timeline.submit(cc, OZAKI_METAL_STAGE_VALIDATE);
    }

    void repair(const Operand &x, const FastScan &scan) {
        p.repairs += z_finish_fast_shifts_host_terms(
            x.count, p.K, x.stride, x.step, scan.terms,
            static_cast<const ozaki_mtl_z2m_scale_stats_t *>(x.scan.contents),
            x.data(), p.log2_budget, static_cast<int32_t *>(x.shifts.contents));
    }

    int fast() {
        threads = (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256 &&
                   st->pso_scale_only_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
        if (!p.prepare_scan(a, threads, st->buf_col_partials_a, sa) ||
            (!reuse_b && !p.prepare_scan(b, threads, st->buf_col_partials_b, sb))) return -2;
        auto *status = static_cast<uint32_t *>(st->buf_status.contents);
        status[0] = status[1] = 0;
        if (split) {
            if (!staged_prep()) return -3;
        } else {
            Command cb = [rt.queue commandBuffer];
            if (!cb || !combined_prep(cb)) return -3;
            if (p.panels == 1 ? !single(cb, st->buf_status) : !panels(cb, st->buf_status)) return -3;
        }

        const uint32_t flag = status[0];
        if (flag & OZ_ZFLAG_NONFINITE) return kZgemmNonFinite;
        if (flag & OZ_ZFLAG_IMBALANCED) return kZgemmImbalanced;
        if (flag & OZ_ZFLAG_AMBIGUOUS) {
            const uint64_t begin = split ? ozaki_mtl_now_ns() : 0;
            repair(a, sa);
            if (!reuse_b) repair(b, sb);
            if (split) timeline.host_scale(begin);
            return known_shifts(!reuse_b) ? 0 : -3;
        }
        if (!split) return 0;
        return (p.panels == 1 ? single(nil, st->buf_status) : panels(nil, nil)) ? 0 : -3;
    }

    int accurate() {
        // Public prepared-B is FAST-only. A solver lease still supplies the
        // original view, so ACCU can recompute both sets of shifts and planes.
        const uint64_t begin = split ? ozaki_mtl_now_ns() : 0;
        const int da = z_scan_vectors_finite_and_imbalance(p.M, p.K, a.data(), a.stride, a.step);
        if (da == -2) return kZgemmNonFinite;
        const int db = reuse_b ? -1 : z_scan_vectors_finite_and_imbalance(p.N, p.K, b.data(), b.stride, b.step);
        if (db == -2) return kZgemmNonFinite;
        if (check_c) {
            const auto *values = reinterpret_cast<const Z *>(
                static_cast<const char *>(c.buf.contents) + c.byte_offset);
            if (!ozaki::all_finite_strided(p.M, p.N, values, ep.c_row_stride, ep.c_col_stride))
                return kZgemmNonFinite;
        }
        if (p.imbalance > 0 && (da > p.imbalance || db > p.imbalance)) return kZgemmImbalanced;
        const size_t bytes = ozaki_compute_shifts_workspace_bytes(p.M, p.N, p.K, OZAKI_SCALE_ACCU);
        if (bytes == SIZE_MAX || bytes > UINT64_MAX - p.workspace) return -2;
        p.workspace += bytes;
        const int rc = z_compute_shifts_accu_host(
            p.M, p.N, p.K, a.data(), a.stride, a.step, b.data(), b.stride, b.step, p.log2_budget,
            static_cast<int32_t *>(a.shifts.contents), static_cast<int32_t *>(b.shifts.contents));
        if (rc) return rc;
        if (split) timeline.host_scale(begin);
        return known_shifts(true) ? 0 : -3;
    }

    int run() { return p.options.scale_mode == OZAKI_SCALE_FAST ? fast() : accurate(); }
};

} // namespace

/* Pre-bound shared MTLBuffer 2M ZGEMM core. Must be called with st->mutex held. */
int run_zgemm_2m_buffers_locked(
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    const OzakiMetalZL21Encoding *reuse_b_enc,
    bool c_known_finite,
    bool *out_c_nonfinite,
    OzakiMetalZL21Encoding *out_b_enc,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (out_b_enc) *out_b_enc = {};
    if (st->async_in_flight) return -1;
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }

    const int s = ro.s_2m;
    if (s < 1 || s > OZAKI_Z2M_MAX_MODULI) return -1;

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(s, &ztbl) != 0) return -1;
    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    Product p(rt, st, ro, M, N, K, s, log2_budget);
    if (!p.panel_rows) return -2;
    if (!p.valid()) return -1;
    const bool reuse = reuse_b_enc &&
        z_l21_encoding_matches(*reuse_b_enc, B, layout.b_vec_stride, layout.b_elem_stride,
                               N, K, p.n_pad, p.k_pad, s, rt, p.k_block, layout.conj_b);
    ozaki_mtl_z2m_epilogue_t ep = {};
    if (!z_fill_epilogue(alpha, beta, layout.c_row_stride, layout.c_col_stride, ep))
        return kZgemmNonFinite;
    const bool check_c = !c_known_finite && (beta.re != 0 || beta.im != 0);
    Z2mTimeline timeline(nullptr, start_ns, M, p.panel_pad, N, p.n_pad);
    @autoreleasepool {
        if (!p.reserve(ztbl, 4, reuse, out_c_nonfinite != nullptr)) return -2;
        Execution execution(p, timeline, layout, A, B, C, ep, nullptr, reuse, check_c, false,
                      out_c_nonfinite != nullptr);
        const int rc = execution.run();
        if (rc) return rc;
        if (out_c_nonfinite) *out_c_nonfinite = !execution.tracked || z_read_crt_out_nf(st);
    }
    if (out_b_enc) {
        *out_b_enc = {B.buf, B.byte_offset, layout.b_vec_stride, layout.b_elem_stride,
                      N, K, p.n_pad, p.k_pad, s, rt.tile_m, rt.tile_n, rt.tile_sg, p.k_block,
                      layout.conj_b, true};
    }
    p.report(out_info, start_ns, timeline, p.workspace);
    return 0;
}

int run_zgemm_2m_gpu(
    ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A_host, int lda, size_t a_span_bytes,
    const ozaki_complex64_t *B_host, int ldb, size_t b_span_bytes,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    ozaki_complex64_t beta, ozaki_complex64_t *C_host, int ldc, size_t c_span_bytes,
    const ResolvedZgemmOptions &ro,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info,
    uint64_t ws_budget_bytes) {
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }

    const int s = pb ? pb->s_2m : ro.s_2m;
    if (s < 1 || s > OZAKI_Z2M_MAX_MODULI) return -1;

    ozaki_z2m_moduli_table_t ztbl_local = {};
    const ozaki_z2m_moduli_table_t *ztbl_ptr = nullptr;
    if (pb) {
        ztbl_ptr = &pb->ztbl;
    } else {
        if (ozaki_z2m_moduli_init(s, &ztbl_local) != 0) return -1;
        ztbl_ptr = &ztbl_local;
    }
    const ozaki_z2m_moduli_table_t &ztbl = *ztbl_ptr;

    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    ozaki::BlockShape std_3d = {};
    const bool std_wants_3d = z_choose_2m_3d_block_config(ctx, rt, M, N, K, s, pb, ro, std_3d);
    if (ws_budget_bytes == UINT64_MAX && std_wants_3d) {
        return z_run_2m_3d_blocked_locked(
            ctx, rt, st, layout, M, N, K,
            alpha, A_host, a_span_bytes,
            B_host, b_span_bytes,
            beta, C_host, c_span_bytes,
            ro, ztbl, log2_budget, std_3d, start_ns, out_info);
    }

    // Count packed copies before choosing a panel. Reuse the same NoCopy
    // wrappers for execution so a second attempt cannot change the estimate.
    ozaki::BudgetedPrewrappedNoCopy prewrapped = {};
    int panel_rows = 0;
    if (ws_budget_bytes < UINT64_MAX || rt.profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE) {
        @autoreleasepool {
            prewrapped.active = true;
            prewrapped.buf_a = z_wrap_nocopy_for_budget(rt.dev, A_host, a_span_bytes);
            if (!pb) prewrapped.buf_b = z_wrap_nocopy_for_budget(rt.dev, B_host, b_span_bytes);
            prewrapped.buf_c = z_wrap_nocopy_for_budget(rt.dev, C_host, c_span_bytes);
        }
        const bool nc_a = (prewrapped.buf_a != nil);
        const bool nc_b = (prewrapped.buf_b != nil);
        const bool nc_c = (prewrapped.buf_c != nil);
        uint64_t full_ws = 0;
        const bool full_fits = !std_wants_3d &&
            z_estimate_2m_full_workspace_bytes(rt, layout, M, N, K, s, pb, ro, nc_a, nc_b, nc_c, panel_rows, full_ws) &&
            full_ws <= ws_budget_bytes;
        if (!full_fits) {
            ozaki::BlockShape bud_cfg = {};
            if (pb || ws_budget_bytes == UINT64_MAX || !z_choose_budgeted_2m_3d_block_config(
                    rt, M, N, K, s, ro, nc_a, nc_b, nc_c, ws_budget_bytes, bud_cfg)) {
                return -2;
            }
            return z_run_2m_3d_blocked_locked(
                ctx, rt, st, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, ztbl, log2_budget, bud_cfg, start_ns, out_info,
                ws_budget_bytes, &prewrapped);
        }
    }

    Product p(rt, st, ro, M, N, K, s, log2_budget, panel_rows);
    if (!p.panel_rows) return -2;
    if (!p.valid() || (pb && (p.n_pad != pb->n_pad || p.k_pad != pb->k_pad))) return -1;
    const bool check_c = (beta.re != 0 || beta.im != 0);
    std::lock_guard<std::mutex> lock(st->mutex);
    if (st->async_in_flight) return -1;
    ZgemmIdleBufferGuard idle_buffers{st, ozaki_metal_resource_profile(ctx), ws_budget_bytes < UINT64_MAX};
#ifdef OZAKI_ENABLE_TEST_HOOKS
    idle_buffers.ctx = ctx;
#endif
    if (ws_budget_bytes < UINT64_MAX) {
        trim_zgemm_idle_buffers_locked(st, 0);
    }

    const bool profile = out_info && ro.collect_timeline != OZAKI_METAL_TIMELINE_OFF;
    const bool split = profile && ro.collect_timeline == OZAKI_METAL_TIMELINE_STAGES;
    const int m_pad = p.panels == 1 ? p.panel_pad : ozaki_mtl_round_up_i(M, rt.tile_m);
    Z2mTimeline timeline(profile ? &out_info->profile : nullptr, start_ns, M, m_pad, N, p.n_pad);

    int packed_a = 0, packed_b = 0, packed_c = 0;
    @autoreleasepool {
        if (!p.reserve(ztbl, 2, pb != nullptr, false)) return -2;
        ZBlasLayout gpu = layout;
        auto bind = [&](ozaki_metal_buf_view &view, const Z *src, size_t bytes, int ld,
                        Buffer wrapped, Buffer __strong &slot, int outer, int inner,
                        bool contiguous, uint32_t &stride, uint32_t &step, int &packed, bool read) {
            view = {prewrapped.active ? wrapped : ozaki_mtl_wrap_nocopy_buffer(rt.dev, src, bytes), 0, ld};
            if (view.buf) return true;
            if (!ozaki_mtl_alloc_shared(rt.dev, slot, sizeof(Z), {outer, inner}, p.workspace)) return false;
            view = {slot, 0, inner};
            if (read) ozaki::pack_strided_to_tight(src, outer, inner, ld, static_cast<Z *>(slot.contents));
            stride = contiguous ? uint32_t(inner) : 1u;
            step = contiguous ? 1u : uint32_t(inner);
            packed = 1;
            return true;
        };

        ozaki_metal_buf_view a{}, b{}, c{};
        if (!bind(a, A_host, a_span_bytes, lda, prewrapped.buf_a, st->buf_A_z,
                  layout.a_phys_outer, layout.a_phys_inner, layout.a_k_contig,
                  gpu.a_vec_stride, gpu.a_elem_stride, packed_a, true)) return -2;
        if (!pb && !bind(b, B_host, b_span_bytes, ldb, prewrapped.buf_b, st->buf_B_z,
                         layout.b_phys_outer, layout.b_phys_inner, layout.b_k_contig,
                         gpu.b_vec_stride, gpu.b_elem_stride, packed_b, true)) return -2;
        if (!bind(c, C_host, c_span_bytes, ldc, prewrapped.buf_c, st->buf_C_z,
                  layout.c_phys_outer, layout.c_phys_inner, layout.c_row_major,
                  gpu.c_row_stride, gpu.c_col_stride, packed_c, check_c)) return -2;

        ozaki_mtl_z2m_epilogue_t ep = {};
        if (!z_fill_epilogue(alpha, beta, gpu.c_row_stride, gpu.c_col_stride, ep)) return kZgemmNonFinite;
        Execution execution(p, timeline, gpu, a, b, c, ep, pb, pb != nullptr, check_c, split, false);
        const int rc = execution.run();
        if (rc) return rc;
        if (packed_c) {
            ozaki::unpack_tight_to_strided(static_cast<const Z *>(c.buf.contents),
                                           layout.c_phys_outer, layout.c_phys_inner, C_host, ldc);
        }
    }

    const uint64_t workspace = p.workspace;
    uint64_t reported_ws = workspace;
    if (ws_budget_bytes < UINT64_MAX) {
        reported_ws = std::max(workspace, z_reserved_bytes(st));
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
        @autoreleasepool {
            trim_zgemm_idle_buffers_locked(st, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
    }

    p.report(out_info, start_ns, timeline, reported_ws);
    if (out_info) {
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

} // namespace ozaki_zgemm_host
