#include "ozaki_metal_fastmm_encode.h"
#include <algorithm>
#include <cstdlib>

namespace ozaki_fastmm_host {
namespace {

using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;

int swizzle(Shape d, const Limits &l) {
    if (!l.apple10) return 0;
    if (const char *env = getenv("OZAKI_TILE_SWIZZLE_LOG2"); env && *env) {
        char *end = nullptr;
        const long value = strtol(env, &end, 10);
        if (!*end && value >= 0 && value <= 4) return int(value);
    }
    return d.m >= l.tm * 4 && d.n >= l.tn * 4 && std::max(d.m, d.n) >= 1024 ? 2 : 0;
}

void dispatch_rows(Encoder enc, Pipeline pso, NSUInteger columns, int rows, int count) {
    const NSUInteger requested = columns <= 64 ? 64 : (columns <= 128 ? 128 : 256);
    const auto width = std::min(requested, pso.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreadgroups:MTLSizeMake((columns + width - 1) / width, rows, count)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

struct Wave {
    int first, count, bank;
};

struct Products {
    const Runtime &rt;
    const SmirnovMetalState &st;
    FastMMCommands &commands;
    const FastMMPlan &p;
    const Limits &limits;
    const Tile &t;
    bool complex;
    int start, groups, panel;

    Wave wave(int w) const {
        const int first = start + w * p.wave;
        const int bank = p.dual && !p.fused_crt ? w % 2 : 0;
        return {first, std::min(p.wave, p.planes - first), bank};
    }

    MTLSize threads() const { return MTLSizeMake(32 * std::max(1, rt.tile_sg), 1, 1); }

    void real_operand(Encoder enc, const Wave &w, bool a) const {
        const auto &x = a ? t.a : t.b;
        const int rows = a ? p.padded.m : p.padded.n;
        const int cols = p.padded.k;
        const int tag = w.first == 0 && (w.count == 14 || w.count == 16) ? w.count : 0;
        const ozaki_mtl_encode_strided_params_t ep = {
            a ? t.d.m : t.d.n, t.d.k, rows, cols, w.count, tag,
            a ? uint32_t(x.stride) : 1u, a ? 1u : uint32_t(x.stride)
        };
        Pipeline kernel = a ? st.pso_enc_direct : st.pso_enc_trans;
        int width = 16, height = 16;
        MTLSize tg = MTLSizeMake(16, 16, 1);
        if (a && st.pso_enc_direct_vec4.maxTotalThreadsPerThreadgroup >= 128) {
            kernel = st.pso_enc_direct_vec4;
            width = 128;
            height = 4;
            tg = MTLSizeMake(32, 4, 1);
        } else if (!a && st.pso_enc_trans_vec4_128.maxTotalThreadsPerThreadgroup >= 256) {
            kernel = st.pso_enc_trans_vec4_128;
            width = 128;
            tg = MTLSizeMake(32, 8, 1);
        } else if (!a && st.pso_enc_trans_vec4.maxTotalThreadsPerThreadgroup >= 256) {
            kernel = st.pso_enc_trans_vec4;
            width = 64;
        }
        [enc setComputePipelineState:kernel];
        [enc setBuffer:x.buffer offset:x.offset atIndex:0];
        [enc setBuffer:st.buf[a ? Mu : Nu] offset:(a ? t.mu_offset : t.nu_offset) atIndex:1];
        [enc setBuffer:st.buf[a ? AMod : BMod] offset:0 atIndex:2];
        [enc setBuffer:st.buf[Moduli] offset:w.first * sizeof(uint32_t) atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((cols + width - 1) / width,
                                              (rows + height - 1) / height, 1)
            threadsPerThreadgroup:tg];
    }

    bool real_inputs(const Wave &w) const {
        Encoder enc = commands.begin(MTLDispatchTypeConcurrent, kStageEncode);
        if (!enc) return false;
        real_operand(enc, w, true);
        real_operand(enc, w, false);
        [enc endEncoding];
        return true;
    }

    // The 16K balanced Z2M plan cannot materialize both complete residue
    // arrays. Encode conjugate pairs directly into this wave's seven products.
    void complex_wave(Encoder enc, const Wave &w, int bank, bool a) const {
        const auto &x = a ? t.a : t.b;
        ozaki_mtl_wino_wave_params_t params{};
        params.dst_plane_stride_vec = (a ? p.u_stride() : p.v_stride()) / 4;
        params.rows = a ? t.d.m : t.d.n;
        params.cols = t.d.k;
        params.half_rows = a ? p.sub.m : p.sub.n;
        params.half_cols = p.sub.k;
        params.vec_stride = a ? x.stride : 1;
        params.elem_stride = a ? 1 : x.stride;
        params.slice_begin = w.first / 2;
        params.num_slices = w.count / 2;
        params.std_mod_tag = (params.slice_begin + params.num_slices <= 18);
        [enc setComputePipelineState:(a ? st.pso_wino_wave_a7_z2m : st.pso_wino_wave_b7_z2m)];
        [enc setBuffer:x.buffer offset:x.offset atIndex:0];
        [enc setBuffer:st.buf[a ? Mu : Nu] offset:(a ? t.mu_offset : t.nu_offset) atIndex:1];
        [enc setBuffer:st.buf[(a ? U0 : V0) + bank] offset:0 atIndex:2];
        [enc setBuffer:st.buf[ZModuli] offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        const int h = a ? 4 : 8;
        [enc dispatchThreadgroups:MTLSizeMake((p.sub.k / 4 + 31) / 32,
                                              (params.half_rows + h - 1) / h, 1)
            threadsPerThreadgroup:MTLSizeMake(64, h, 1)];
    }

    ozaki_mtl_smirnov_params_t smirnov_params(const Wave &w, bool a) const {
        ozaki_mtl_smirnov_params_t params{};
        params.src_plane_stride4 = uint64_t(a ? p.padded.m : p.padded.n) * p.padded.k / 4;
        params.src_base4 = w.first * params.src_plane_stride4;
        params.dst_plane_stride4 = (a ? p.u_stride() : p.v_stride()) / 4;
        params.p_plane_stride4 = p.p_stride() / 4;
        params.M = t.d.m;
        params.N = t.d.n;
        params.mb = p.sub.m;
        params.nb = p.sub.n;
        params.kb = p.sub.k;
        params.src_row_stride4 = p.padded.k / 4;
        params.slice_begin = w.first;
        params.num_slices = w.count;
        return params;
    }

    void operand(Encoder enc, const Wave &w, int bank, int group, bool a) const {
        if (p.stream && complex) return complex_wave(enc, w, bank, a);
        const int rows = a ? p.sub.m : p.sub.n;
        Pipeline kernel;
        if (p.winograd()) kernel = a ? st.pso_wino_build_a7 : st.pso_wino_build_b7;
        else if (p.group == 8) kernel = a ? st.pso_build_u[group] : st.pso_build_v[group];
        else kernel = a ? st.pso_build_u_q[group] : st.pso_build_v_q[group];
        [enc setComputePipelineState:kernel];
        [enc setBuffer:st.buf[a ? AMod : BMod] offset:0 atIndex:0];
        [enc setBuffer:st.buf[(a ? U0 : V0) + bank] offset:0 atIndex:1];
        [enc setBuffer:st.buf[Moduli] offset:0 atIndex:2];
        if (p.winograd()) {
            const auto stride = uint64_t(rows) * 2 * p.padded.k / 8;
            const ozaki_mtl_wino_build_params_t bp = {
                p.stream ? 0 : w.first * stride, stride, (a ? p.u_stride() : p.v_stride()) / 8,
                rows, p.sub.k / 8, p.padded.k / 8, w.first, w.count, 0
            };
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        } else {
            const auto params = smirnov_params(w, a);
            [enc setBytes:&params length:sizeof(params) atIndex:3];
        }
        dispatch_rows(enc, kernel, p.sub.k / 8, rows, w.count);
    }

    bool build(int step) const {
        const Wave w = wave(step / groups);
        const int bank = p.dual ? step % 2 : 0;
        if (p.stream && !complex && !real_inputs(w)) return false;
        return commands.serial(kStageUV, [&](Encoder enc) {
            operand(enc, w, bank, step % groups, true);
            operand(enc, w, bank, step % groups, false);
        });
    }

    // Product batches and the standard even-residue fallback use the same
    // probed K limit. Serial encoders order consecutive modular reductions.
    template <class Params>
    void gemm(Encoder enc, Pipeline kernel, Params params, Shape d, int batch,
              int a, int b, int c, size_t c_offset, int moduli, size_t mod_offset) const {
        [enc setComputePipelineState:kernel];
        [enc setBuffer:st.buf[a] offset:0 atIndex:0];
        [enc setBuffer:st.buf[b] offset:0 atIndex:1];
        [enc setBuffer:st.buf[c] offset:c_offset atIndex:2];
        [enc setBuffer:st.buf[moduli] offset:mod_offset atIndex:3];
        for (int k = 0; k < d.k; k += params.k_len) {
            params.k_offset = k;
            params.k_len = std::min(limits.safe_k, d.k - k);
            params.accumulate_rem = k != 0;
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(d.n / limits.tn, d.m / limits.tm, batch)
                threadsPerThreadgroup:threads()];
        }
    }

    bool multiply(int step) const {
        const Wave w = wave(step / groups);
        const int batch = w.count * p.group;
        const int bank = p.dual ? step % 2 : 0;
        const auto mod_offset = (w.first - start) * p.group * sizeof(uint32_t);
        const int product = p.fused_crt ? w.first * 7 : (step % groups) * batch;
        const auto kernel = p.sub.k <= limits.safe_k ? st.pso_fastmm_gemm_aligned
                                                    : st.pso_fastmm_gemm_general;
        ozaki_mtl_fastmm_gemm_params_t params{};
        params.a_plane_stride = p.u_stride();
        params.b_plane_stride = p.v_stride();
        params.c_plane_stride = p.p_stride();
        params.M = p.sub.m;
        params.N = p.sub.n;
        params.K_pad = p.sub.k;
        params.swizzle_log2 = panel;
        return commands.serial(kStageGemm, [&](Encoder enc) {
            gemm(enc, kernel, params, p.sub, batch, U0 + bank, V0 + bank, P0 + w.bank,
                 product * p.p_stride(), Repeated, mod_offset);
        });
    }

    bool reconstruct(int index) const {
        const Wave w = wave(index);
        const bool vec4 = t.d.n % 4 == 0;
        const bool vec8 = t.d.n % 8 == 0;
        Pipeline kernel;
        if (p.winograd()) {
            if (t.accumulate) kernel = vec8 ? st.pso_wino_recombine_q7_vec8_acc :
                (vec4 ? st.pso_wino_recombine_q7_vec4_acc : st.pso_wino_recombine_q7_acc);
            else kernel = vec8 ? st.pso_wino_recombine_q7_vec8 :
                (vec4 ? st.pso_wino_recombine_q7_vec4 : st.pso_wino_recombine_q7);
        } else if (p.group == 8) {
            kernel = vec4 ? st.pso_reconstruct_w_all40_b8_vec4 : st.pso_reconstruct_w_all40_b8;
        } else {
            kernel = vec4 ? st.pso_reconstruct_w_all40_b4_vec4 : st.pso_reconstruct_w_all40_b4;
        }
        return commands.serial(kStageAccum, [&](Encoder enc) {
            [enc setComputePipelineState:kernel];
            [enc setBuffer:st.buf[P0 + w.bank] offset:0 atIndex:0];
            [enc setBuffer:st.buf[Rem] offset:0 atIndex:1];
            [enc setBuffer:st.buf[Moduli] offset:0 atIndex:2];
            if (p.winograd()) {
                const ozaki_mtl_wino_recomb_params_t rp = {
                    p.p_stride() / 4, t.d.m, t.d.n, p.sub.m, p.sub.n, w.first, w.count
                };
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                dispatch_rows(enc, kernel, p.sub.n / (vec8 ? 8 : 4), p.sub.m, w.count);
            } else {
                const auto params = smirnov_params(w, true);
                [enc setBytes:&params length:sizeof(params) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((p.sub.n / 4 + 31) / 32,
                                                      (p.sub.m + 3) / 4, w.count)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        });
    }

    bool even_residue() const;
};

bool Products::even_residue() const {
    if (!p.has_even_winograd()) {
        ozaki_mtl_gemm_params_t gp{};
        gp.M = t.d.m;
        gp.N = t.d.n;
        gp.M_pad = p.padded.m;
        gp.N_pad = p.padded.n;
        gp.K_pad = p.padded.k;
        gp.swizzle_log2 = swizzle(p.padded, limits);
        const bool aligned = gp.M_pad == gp.M && gp.N_pad == gp.N &&
                             gp.K_pad <= limits.safe_k && rt.tile->pso_mod_u8_aligned;
        return commands.serial(kStageGemm, [&](Encoder enc) {
            gemm(enc, aligned ? rt.tile->pso_mod_u8_aligned : rt.tile->pso_mod_u8,
                 gp, p.padded, 1, AMod, BMod, Rem, 0, Moduli, 0);
        });
    }

    // One Winograd sequence for m0=256. Borrow the odd waves' workspace.
    // S1 may share U0 at a disjoint offset. T1 can reuse T0 after Q6.
    const auto d = p.even;
    const int stride = p.padded.k;
    const View a11{st.buf[AMod], 0, stride}, b11{st.buf[BMod], 0, stride};
    const View a12{a11.buffer, size_t(d.k), stride}, b21{b11.buffer, size_t(d.k), stride};
    const View a22{a11.buffer, size_t(d.m) * stride + d.k, stride};
    const View b22{b11.buffer, size_t(d.n) * stride + d.k, stride};
    const View s0{st.buf[U0], 0, d.k}, t0{st.buf[V0], 0, d.k};
    const View s1{st.buf[p.dual ? U1 : U0], p.even_s1_offset, d.k};
    const View t1{st.buf[p.single_t ? V0 : V1], 0, d.k};
    auto build = [&](Encoder enc, bool a, int index, const View &out) {
        const int rows = a ? d.m : d.n;
        auto kernel = a ? st.pso_wino_build_s[index] : st.pso_wino_build_t[index];
        const ozaki_mtl_wino_build_params_t bp = {
            0, 0, 0, rows, d.k / 8, stride / 8, 0, 0, 256
        };
        [enc setComputePipelineState:kernel];
        [enc setBuffer:st.buf[a ? AMod : BMod] offset:0 atIndex:0];
        [enc setBuffer:out.buffer offset:out.offset atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_rows(enc, kernel, d.k / 8, rows, 1);
    };
    const bool aligned = t.d.m == 2 * d.m && t.d.n == 2 * d.n;
    const int even_panel = swizzle(d, limits);
    auto product = [&](Encoder enc, Pipeline kernel, int mode, const View &a, const View &b,
                       int row = 0, int col = 0) {
        ozaki_mtl_wino_gemm_params_t gp{};
        gp.a_off = a.offset;
        gp.b_off = b.offset;
        gp.M = t.d.m;
        gp.N = t.d.n;
        gp.m2 = d.m;
        gp.n2 = d.n;
        gp.k2 = d.k;
        gp.a_row_stride = a.stride;
        gp.b_row_stride = b.stride;
        gp.c_row_off = row;
        gp.c_col_off = col;
        gp.swizzle_log2 = even_panel;
        gp.ep_mode = mode;
        for (int k = 0; k < d.k; k += gp.k_len) {
            gp.k_offset = k;
            gp.k_len = std::min(limits.safe_k, d.k - k);
            gp.accum_q_in = k != 0;
            const bool last = k + gp.k_len == d.k;
            const auto pipeline = !last ? st.pso_wino_kblock_accum :
                                  (k ? st.pso_wino_kblock_epilogue : kernel);
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:a.buffer offset:0 atIndex:0];
            [enc setBuffer:b.buffer offset:0 atIndex:1];
            NSUInteger index = 2;
            if (last) {
                [enc setBuffer:st.buf[P0] offset:0 atIndex:index++];
                [enc setBuffer:st.buf[Rem] offset:0 atIndex:index++];
            }
            if (!last || k) [enc setBuffer:st.buf[EvenAccum] offset:0 atIndex:index++];
            [enc setBuffer:st.buf[Moduli] offset:0 atIndex:index++];
            [enc setBytes:&gp length:sizeof(gp) atIndex:index];
            [enc dispatchThreadgroups:MTLSizeMake(d.n / limits.tn, d.m / limits.tm, 1)
                threadsPerThreadgroup:threads()];
        }
    };
    if (!commands.serial(kStageGemm, [&](Encoder e) {
        product(e, st.pso_wino_q0_store_tmp, 0, a11, b11);
        product(e, aligned ? st.pso_wino_q1_add_c_aligned : st.pso_wino_q1_add_c_general,
                1, a12, b21);
    })) return false;
    if (!commands.serial(kStageUV, [&](Encoder e) {
        build(e, true, 1, s0);
        build(e, false, 1, t0);
        build(e, true, 3, s1);
    })) return false;
    if (!commands.serial(kStageGemm, [&](Encoder e) {
        product(e, st.pso_wino_q56_acc_tmp, 2, s0, t0);
        product(e, aligned ? st.pso_wino_q2_add_c_aligned : st.pso_wino_q2_add_c_general,
                1, s1, b22, 0, d.n);
    })) return false;
    if (!commands.serial(kStageUV, [&](Encoder e) {
        build(e, true, 2, s0);
        build(e, false, 2, t0);
        build(e, true, 0, s1);
    })) return false;
    if (!commands.serial(kStageGemm, [&](Encoder e) {
        product(e, st.pso_wino_q56_acc_tmp, 2, s0, t0);
    })) return false;
    if (!commands.serial(kStageUV, [&](Encoder e) { build(e, false, 3, t1); })) return false;
    if (!commands.serial(kStageGemm, [&](Encoder e) {
        product(e, aligned ? st.pso_wino_q3_sub_c_aligned : st.pso_wino_q3_sub_c_general,
                3, a22, t1, d.m, 0);
    })) return false;
    if (!commands.serial(kStageUV, [&](Encoder e) { build(e, false, 0, t0); })) return false;
    return commands.serial(kStageGemm, [&](Encoder e) {
        product(e, aligned ? st.pso_wino_q4_dual_c_aligned : st.pso_wino_q4_dual_c_general,
                4, s1, t0, 0, d.n);
    });
}

} // namespace

bool encode_products(const Runtime &rt, const SmirnovMetalState &st, FastMMCommands &commands,
                     const FastMMPlan &p, const Limits &limits, const Tile &t, bool complex) {
    const int start = !complex && !p.winograd();
    if (!complex && !p.stream) {
        const Products full{rt, st, commands, p, limits, t, false, start, 1, 0};
        if (!full.real_inputs({0, p.planes, 0})) return false;
        if (start && !full.even_residue()) return false;
    }
    if (start == p.planes) return true;
    const int groups = p.winograd() ? 1 : 40 / p.group;
    const int waves = (p.planes - start + p.wave - 1) / p.wave;
    const Products work{rt, st, commands, p, limits, t, complex, start, groups, swizzle(p.sub, limits)};
    if (!work.build(0)) return false;
    // Two banks permit building the next group and consuming the previous
    // wave behind this GEMM. A single bank must finish reconstruction first.
    for (int step = 0; step < waves * groups; ++step) {
        const int w = step / groups;
        const bool next = step + 1 < waves * groups;
        if (!work.multiply(step)) return false;
        if (p.dual && next && !work.build(step + 1)) return false;
        if (!p.fused_crt) {
            if (p.dual && w && step % groups == 0 && !work.reconstruct(w - 1)) return false;
            if (!p.dual && (step + 1) % groups == 0 && !work.reconstruct(w)) return false;
        }
        if (!p.dual && next && !work.build(step + 1)) return false;
    }
    return p.fused_crt || !p.dual || work.reconstruct(waves - 1);
}

} // namespace ozaki_fastmm_host
