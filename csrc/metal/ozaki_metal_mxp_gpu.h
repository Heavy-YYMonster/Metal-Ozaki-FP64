#ifndef OZAKI_METAL_MXP_GPU_H
#define OZAKI_METAL_MXP_GPU_H

#include "ozaki_metal_mxp_pack.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

using ozaki_mtl::MxpMode;
using ozaki_mtl::MxpProgram;
using ozaki_mtl::ProbeStatus;

// Parameter layouts shared with the real and planar Metal kernels.
struct Pack {
    int32_t rows;
    int32_t cols;
    int32_t rows_pad;
    int32_t cols_pad;
    int32_t src_ld;
    int32_t src_row0;
    int32_t src_col0;
    float   scale;
};

struct Gemm {
    int32_t M;
    int32_t N;
    int32_t M_pad;
    int32_t N_pad;
    int32_t K_pad;
    int32_t c_ld;
    int32_t c_row0;
    int32_t c_col0;
    int32_t a_row_off;
    int32_t b_row_off;
    int32_t swizzle_log2;
    int32_t beta_mode;
    float   alpha_eff;
    float   beta;
    int32_t use_dyn_scale;
    int32_t pad1;
};

struct GpuScale {
    uint32_t max_bits;
    uint32_t bad_flag;
    float    scale_down;
    int32_t  shift_exp;
};

struct Swaps {
    uint32_t ld;
    uint32_t first_col;
    uint32_t first_col_count;
    uint32_t second_col;
    uint32_t column_count;
    uint32_t cycle_count;
};

static_assert(sizeof(Pack) == 32, "Pack size mismatch");
static_assert(offsetof(Pack, rows) == 0, "pack.rows");
static_assert(offsetof(Pack, scale) == 28, "pack.scale");
static_assert(sizeof(Gemm) == 64, "Gemm size mismatch");
static_assert(offsetof(Gemm, M) == 0, "gemm.M");
static_assert(offsetof(Gemm, a_row_off) == 32, "gemm.a_row_off");
static_assert(offsetof(Gemm, alpha_eff) == 48, "gemm.alpha_eff");
static_assert(offsetof(Gemm, use_dyn_scale) == 56, "gemm.use_dyn_scale");
static_assert(sizeof(GpuScale) == 16, "GpuScale size mismatch");
static_assert(offsetof(GpuScale, bad_flag) == 4, "scale.bad_flag");
static_assert(offsetof(GpuScale, shift_exp) == 12, "scale.shift_exp");
static_assert(sizeof(Swaps) == 24, "Swaps size mismatch");
static_assert(offsetof(Swaps, cycle_count) == 20, "laswp.cycle_count");

struct ZPack {
    int32_t rows;
    int32_t cols;
    int32_t rows_pad;
    int32_t cols_pad;
    int32_t src_ld;
    int32_t src_row0;
    int32_t src_col0;
    int32_t mode;
    float   scale_r;
    float   scale_i;
};

struct ZGemm {
    int32_t M;
    int32_t N;
    int32_t M_pad;
    int32_t N_pad;
    int32_t K_pad;
    int32_t c_ld;
    int32_t c_row0;
    int32_t c_col0;
    int32_t a_row_off;
    int32_t b_row_off;
    int32_t swizzle_log2;
    int32_t beta_mode;
    int32_t conj_b;
    int32_t use_dyn_scale;
    int32_t b_aux_plane;
    int32_t a_plane_rows;
    int32_t b_plane_rows;
    int32_t dyn_is_self;
    float   alpha_rr;
    float   alpha_ii;
    float   alpha_ri;
    float   alpha_ir;
    float   beta;
    int32_t pad0;
};

struct ZGpuScale {
    uint32_t max_r_bits;
    uint32_t max_i_bits;
    uint32_t bad_flag;
    uint32_t use_3m;
    float    scale_r_down;
    float    scale_i_down;
    int32_t  shift_r_exp;
    int32_t  shift_i_exp;
};

struct Finalize {
    int32_t imbal_bits;
    int32_t is_fp32;
    int32_t allow_3m;
    int32_t pad0;
};

static_assert(sizeof(ZPack) == 40, "ZPack size mismatch");
static_assert(offsetof(ZPack, mode) == 28, "pack.mode");
static_assert(offsetof(ZPack, scale_i) == 36, "pack.scale_i");
static_assert(sizeof(ZGemm) == 96, "ZGemm size mismatch");
static_assert(offsetof(ZGemm, conj_b) == 48, "gemm.conj_b");
static_assert(offsetof(ZGemm, alpha_rr) == 72, "gemm.alpha_rr");
static_assert(offsetof(ZGemm, beta) == 88, "gemm.beta");
static_assert(sizeof(ZGpuScale) == 32, "ZGpuScale size mismatch");
static_assert(offsetof(ZGpuScale, use_3m) == 12, "scale.use_3m");
static_assert(offsetof(ZGpuScale, shift_i_exp) == 28, "scale.shift_i_exp");
static_assert(sizeof(Finalize) == 16, "Finalize size mismatch");

struct Kernels {
    PSO reduce = nil;
    PSO finish = nil;
    PSO finish_fp8 = nil;
    PSO swap32 = nil;
    PSO swap16 = nil;
    PSO float_trans = nil;
    PSO float_trans_dyn = nil;
    PSO float_copy = nil;
    PSO float_copy_dyn = nil;
    PSO trans = nil;
    PSO trans_dyn = nil;
    PSO copy = nil;
    PSO copy_dyn = nil;
    PSO trans_r16 = nil;
    PSO copy_r16 = nil;
    PSO float_gemm = nil;
    PSO float_gemm_dyn = nil;
    PSO float_gemm_dyn2 = nil;
    PSO gemm = nil;
    PSO gemm_dyn = nil;
    PSO gemm_dyn2 = nil;
    PSO gemm_r16 = nil;
    PSO float_syrk = nil;
    PSO float_syrk_dyn = nil;
    PSO syrk = nil;
    PSO syrk_dyn = nil;
    PSO syrk_r16 = nil;
    PSO gemm_dual_r16 = nil;
    PSO reduce_max_r16 = nil;
    PSO float_gemm_4m = nil;
    PSO float_syrk_4m = nil;
    PSO gemm_4m = nil;
    PSO syrk_4m = nil;
    PSO trans_dyn_r16 = nil;
    PSO copy_dyn_r16 = nil;
    PSO gemm_4m_r16 = nil;
    PSO gemm_cond2_r16 = nil;
    PSO gemm_4m_cond2_r16 = nil;
    PSO syrk_4m_r16 = nil;
    PSO syrk_cond_r16 = nil;
    PSO syrk_4m_cond_r16 = nil;
};

struct Tile {
    int width = 64;
    int gemm_groups = 2;
    int rank_groups = 2;
};

struct Pipelines {
    Kernels base, bfloat, e4m3;
    ozaki_mtl::MxpCapability bf, f8;
    Tile tile;
    std::string source;

    const Kernels &select(int prec) const {
        return prec == bf16 ? bfloat : (prec == fp8 ? e4m3 : base);
    }

    template<class T>
    MxpProgram program(Device dev, MxpMode mode) const {
        const auto size = @(tile.width);
        const auto groups = @(tile.gemm_groups);
        const auto has_bf = @(mode == MxpMode::BF16 ? 1 : 0);
        const auto has_fp8 = @(mode == MxpMode::FP8 ? 1 : 0);
        if constexpr (planar<T>) {
            return {dev, source, @{
                @"ZMXP_GEMM_SM": size, @"ZMXP_GEMM_SN": size, @"ZMXP_GEMM_NSG": groups,
                @"ZMXP_HERK_SM": size, @"ZMXP_HERK_SN": size, @"ZMXP_HERK_NSG": @(tile.rank_groups),
                @"ZMXP_ENABLE_BF16": has_bf, @"ZMXP_ENABLE_FP8": has_fp8
            }, mode, "OZAKI_ZMXP_DEBUG"};
        }
        return {dev, source, @{
            @"MXP_TILE_SM": size, @"MXP_TILE_SN": size, @"MXP_TILE_NSG": groups,
            @"MXP_ENABLE_BF16": has_bf, @"MXP_ENABLE_FP8": has_fp8
        }, mode, "OZAKI_MXP_DEBUG"};
    }

    template<class T>
    bool ensure(const Runtime &rt, int prec);
};

} // namespace mxp
} // namespace ozaki

struct OzakiMxpVariants : ozaki::mxp::Pipelines {};
struct OzakiZmxpVariants : ozaki::mxp::Pipelines {};

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

constexpr ozaki_mtl::PipelineEntry<Kernels> base_entries[] = {
    {&Kernels::reduce, "mxp_panel_reduce_max_f32"},
    {&Kernels::finish, "mxp_panel_finalize_scale_f32"},
    {&Kernels::finish_fp8, "mxp_panel_finalize_scale_fp8_f32"},
    {&Kernels::swap32, "mxp_laswp_col_f32"},
    {&Kernels::swap16, "mxp_laswp_col_f16"},
    {&Kernels::float_trans, "mxp_pack_col_trans_f32"},
    {&Kernels::float_trans_dyn, "mxp_pack_col_trans_dyn_f32"},
    {&Kernels::float_copy, "mxp_pack_col_copy_f32"},
    {&Kernels::float_copy_dyn, "mxp_pack_col_copy_dyn_f32"},
    {&Kernels::trans, "mxp_pack_col_trans_f16"},
    {&Kernels::trans_dyn, "mxp_pack_col_trans_dyn_f16"},
    {&Kernels::copy, "mxp_pack_col_copy_f16"},
    {&Kernels::copy_dyn, "mxp_pack_col_copy_dyn_f16"},
    {&Kernels::trans_r16, "mxp_pack_col_trans_f16_to_f16"},
    {&Kernels::copy_r16, "mxp_pack_col_copy_f16_to_f16"},
    {&Kernels::float_gemm, "mxp_gemm_f32"},
    {&Kernels::float_gemm_dyn, "mxp_gemm_dyn_f32"},
    {&Kernels::float_gemm_dyn2, "mxp_gemm_dyn2_f32"},
    {&Kernels::gemm, "mxp_gemm_f16"},
    {&Kernels::gemm_dyn, "mxp_gemm_dyn_f16"},
    {&Kernels::gemm_dyn2, "mxp_gemm_dyn2_f16"},
    {&Kernels::gemm_r16, "mxp_gemm_f16_c16"},
    {&Kernels::float_syrk, "mxp_syrk_lower_f32"},
    {&Kernels::float_syrk_dyn, "mxp_syrk_lower_dyn_f32"},
    {&Kernels::syrk, "mxp_syrk_lower_f16"},
    {&Kernels::syrk_dyn, "mxp_syrk_lower_dyn_f16"},
    {&Kernels::syrk_r16, "mxp_syrk_lower_f16_c16"},
    {&Kernels::gemm_dual_r16, "mxp_gemm_dual_f16_c16"},
};

constexpr ozaki_mtl::PipelineEntry<Kernels> bf16_entries[] = {
    {&Kernels::swap16, "mxp_laswp_col_bf16"},
    {&Kernels::trans, "mxp_pack_col_trans_bf16"},
    {&Kernels::trans_dyn, "mxp_pack_col_trans_dyn_bf16"},
    {&Kernels::copy, "mxp_pack_col_copy_bf16"},
    {&Kernels::copy_dyn, "mxp_pack_col_copy_dyn_bf16"},
    {&Kernels::trans_r16, "mxp_pack_col_trans_bf16_to_bf16"},
    {&Kernels::copy_r16, "mxp_pack_col_copy_bf16_to_bf16"},
    {&Kernels::gemm, "mxp_gemm_bf16"},
    {&Kernels::gemm_dyn, "mxp_gemm_dyn_bf16"},
    {&Kernels::gemm_dyn2, "mxp_gemm_dyn2_bf16"},
    {&Kernels::gemm_r16, "mxp_gemm_bf16_cbf16"},
    {&Kernels::syrk, "mxp_syrk_lower_bf16"},
    {&Kernels::syrk_dyn, "mxp_syrk_lower_dyn_bf16"},
    {&Kernels::syrk_r16, "mxp_syrk_lower_bf16_cbf16"},
    {&Kernels::gemm_dual_r16, "mxp_gemm_dual_bf16_cbf16"},
};

constexpr ozaki_mtl::PipelineEntry<Kernels> fp8_entries[] = {
    {&Kernels::trans, "mxp_pack_col_trans_fp8"},
    {&Kernels::trans_dyn, "mxp_pack_col_trans_dyn_fp8"},
    {&Kernels::copy, "mxp_pack_col_copy_fp8"},
    {&Kernels::copy_dyn, "mxp_pack_col_copy_dyn_fp8"},
    {&Kernels::gemm, "mxp_gemm_fp8"},
    {&Kernels::gemm_dyn, "mxp_gemm_dyn_fp8"},
    {&Kernels::gemm_dyn2, "mxp_gemm_dyn2_fp8"},
    {&Kernels::syrk, "mxp_syrk_lower_fp8"},
    {&Kernels::syrk_dyn, "mxp_syrk_lower_dyn_fp8"},
};

constexpr ozaki_mtl::PipelineEntry<Kernels> z_base_entries[] = {
    {&Kernels::reduce, "zmxp_panel_reduce_max_planar_f32"},
    {&Kernels::finish, "zmxp_panel_finalize_scale_planar_f32"},
    {&Kernels::reduce_max_r16, "zmxp_panel_reduce_max_planar_r16_f16"},
    {&Kernels::swap16, "zmxp_laswp_col_r16_f16"},
    {&Kernels::float_trans, "zmxp_pack_col_trans_f32"},
    {&Kernels::float_trans_dyn, "zmxp_pack_col_trans_dyn_f32"},
    {&Kernels::float_copy, "zmxp_pack_col_copy_f32"},
    {&Kernels::float_copy_dyn, "zmxp_pack_col_copy_dyn_f32"},
    {&Kernels::float_gemm, "zmxp_gemm_3m_f32"},
    {&Kernels::float_gemm_4m, "zmxp_gemm_4m_f32"},
    {&Kernels::float_gemm_dyn, "zmxp_gemm_dyn_f32"},
    {&Kernels::float_syrk, "zmxp_cherk_3m_f32"},
    {&Kernels::float_syrk_4m, "zmxp_cherk_4m_f32"},
    {&Kernels::float_syrk_dyn, "zmxp_cherk_dyn_f32"},
    {&Kernels::trans, "zmxp_pack_col_trans_f16"},
    {&Kernels::trans_dyn, "zmxp_pack_col_trans_dyn_f16"},
    {&Kernels::copy, "zmxp_pack_col_copy_f16"},
    {&Kernels::copy_dyn, "zmxp_pack_col_copy_dyn_f16"},
    {&Kernels::gemm, "zmxp_gemm_3m_f16"},
    {&Kernels::gemm_4m, "zmxp_gemm_4m_f16"},
    {&Kernels::gemm_dyn, "zmxp_gemm_dyn_f16"},
    {&Kernels::syrk, "zmxp_cherk_3m_f16"},
    {&Kernels::syrk_4m, "zmxp_cherk_4m_f16"},
    {&Kernels::syrk_dyn, "zmxp_cherk_dyn_f16"},
    {&Kernels::trans_r16, "zmxp_pack_col_trans_r16_f16"},
    {&Kernels::trans_dyn_r16, "zmxp_pack_col_trans_dyn_r16_f16"},
    {&Kernels::copy_r16, "zmxp_pack_col_copy_r16_f16"},
    {&Kernels::copy_dyn_r16, "zmxp_pack_col_copy_dyn_r16_f16"},
    {&Kernels::gemm_r16, "zmxp_gemm_3m_r16_f16"},
    {&Kernels::gemm_4m_r16, "zmxp_gemm_4m_r16_f16"},
    {&Kernels::gemm_cond2_r16, "zmxp_gemm_3m_cond2_r16_f16"},
    {&Kernels::gemm_4m_cond2_r16, "zmxp_gemm_4m_cond2_r16_f16"},
    {&Kernels::syrk_r16, "zmxp_cherk_3m_r16_f16"},
    {&Kernels::syrk_4m_r16, "zmxp_cherk_4m_r16_f16"},
    {&Kernels::syrk_cond_r16, "zmxp_cherk_3m_cond_r16_f16"},
    {&Kernels::syrk_4m_cond_r16, "zmxp_cherk_4m_cond_r16_f16"},
};

constexpr ozaki_mtl::PipelineEntry<Kernels> z_bf16_entries[] = {
    {&Kernels::reduce_max_r16, "zmxp_panel_reduce_max_planar_r16_bf16"},
    {&Kernels::swap16, "zmxp_laswp_col_r16_bf16"},
    {&Kernels::trans, "zmxp_pack_col_trans_bf16"},
    {&Kernels::trans_dyn, "zmxp_pack_col_trans_dyn_bf16"},
    {&Kernels::copy, "zmxp_pack_col_copy_bf16"},
    {&Kernels::copy_dyn, "zmxp_pack_col_copy_dyn_bf16"},
    {&Kernels::gemm, "zmxp_gemm_3m_bf16"},
    {&Kernels::gemm_4m, "zmxp_gemm_4m_bf16"},
    {&Kernels::gemm_dyn, "zmxp_gemm_dyn_bf16"},
    {&Kernels::syrk, "zmxp_cherk_3m_bf16"},
    {&Kernels::syrk_4m, "zmxp_cherk_4m_bf16"},
    {&Kernels::syrk_dyn, "zmxp_cherk_dyn_bf16"},
    {&Kernels::trans_r16, "zmxp_pack_col_trans_r16_bf16"},
    {&Kernels::trans_dyn_r16, "zmxp_pack_col_trans_dyn_r16_bf16"},
    {&Kernels::copy_r16, "zmxp_pack_col_copy_r16_bf16"},
    {&Kernels::copy_dyn_r16, "zmxp_pack_col_copy_dyn_r16_bf16"},
    {&Kernels::gemm_r16, "zmxp_gemm_3m_r16_bf16"},
    {&Kernels::gemm_4m_r16, "zmxp_gemm_4m_r16_bf16"},
    {&Kernels::gemm_cond2_r16, "zmxp_gemm_3m_cond2_r16_bf16"},
    {&Kernels::gemm_4m_cond2_r16, "zmxp_gemm_4m_cond2_r16_bf16"},
    {&Kernels::syrk_r16, "zmxp_cherk_3m_r16_bf16"},
    {&Kernels::syrk_4m_r16, "zmxp_cherk_4m_r16_bf16"},
    {&Kernels::syrk_cond_r16, "zmxp_cherk_3m_cond_r16_bf16"},
    {&Kernels::syrk_4m_cond_r16, "zmxp_cherk_4m_cond_r16_bf16"},
};

constexpr ozaki_mtl::PipelineEntry<Kernels> z_fp8_entries[] = {
    {&Kernels::trans, "zmxp_pack_col_trans_fp8"},
    {&Kernels::trans_dyn, "zmxp_pack_col_trans_dyn_fp8"},
    {&Kernels::copy, "zmxp_pack_col_copy_fp8"},
    {&Kernels::copy_dyn, "zmxp_pack_col_copy_dyn_fp8"},
    {&Kernels::gemm, "zmxp_gemm_3m_fp8"},
    {&Kernels::gemm_4m, "zmxp_gemm_4m_fp8"},
    {&Kernels::gemm_dyn, "zmxp_gemm_dyn_fp8"},
    {&Kernels::syrk, "zmxp_cherk_3m_fp8"},
    {&Kernels::syrk_4m, "zmxp_cherk_4m_fp8"},
    {&Kernels::syrk_dyn, "zmxp_cherk_dyn_fp8"},
};

template<class T>
std::shared_ptr<Pipelines> pipelines(ozaki_metal_ctx_t *ctx, const Runtime &rt) {
    auto *variants = ozaki_metal_get_variants(ctx);
    if (!variants || !rt.dev) return nullptr;
    auto &slot = [&]() -> auto & {
        if constexpr (planar<T>) return variants->zmxp;
        else return variants->mxp;
    }();
    std::lock_guard<std::mutex> lock(slot.mutex);
    if (slot.state) return slot.state;
    using State = std::conditional_t<planar<T>, OzakiZmxpVariants, OzakiMxpVariants>;
    auto next = std::make_shared<State>();
    const char *file = planar<T> ? "ozaki_zmxp_gemm.metal" : "ozaki_mxp_gemm.metal";
    if (!ozaki_mtl::find_source(file, rt.lib_dir, next->source)) return nullptr;
    // On Apple10 the complex rank-k kernel prefers four SIMD groups while
    // both GEMM kernels use two. Keep the smaller fallback tiles for older GPUs.
    const Tile tiles[] = {{64, 2, 4}, {64, 2, 2}, {64, 4, 4}, {32, 1, 1}};
    @autoreleasepool {
        for (size_t i = planar<T> && rt.supports_apple10 ? 0 : 1; i < std::size(tiles); ++i) {
            next->tile = tiles[i];
            auto config = [&] { return next->template program<T>(rt.dev, MxpMode::Base); };
            auto ready = [](const auto &) { return ProbeStatus::Ready; };
            const auto status = [&] {
                if constexpr (planar<T>)
                    return MxpProgram::prepare(next->base, z_base_entries, config, ready);
                else
                    return MxpProgram::prepare(next->base, base_entries, config, ready);
            }();
            if (status == ProbeStatus::Ready) return slot.state = next;
        }
    }
    return nullptr;
}

// A packed operand may point at a row range within a larger multi-plane panel.
struct Packed {
    Buffer buf;
    int rows;
    int start = 0;
};

struct Product {
    Coefficients alpha;
    float beta;
    bool three = false;
    bool conjugate = false;
    int auxiliary = 2;
    int slot = -1;
    int second = -1;
    int mask = 0;
    bool self = false;
    int bad = 5;
    Buffer dual = nil;
};

// Commit ownership transfers to the pending guard only after encoding succeeds.
// This also covers failure to acquire the second encoder of a two-buffer step.
template<class F>
bool submit(const Runtime &rt, PendingCommand &job, F encode) {
    @autoreleasepool {
        auto cb = [rt.queue commandBuffer];
        auto enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return false;
        const bool ok = encode(enc);
        [enc endEncoding];
        if (!ok) return false;
        [cb commit];
        job.cb = cb;
        return true;
    }
}

template<class T>
struct Gpu {
    static constexpr bool z = planar<T>;
    static constexpr int parts = Policy<T>::planes;
    using Packing = std::conditional_t<z, ZPack, Pack>;
    using Multiply = std::conditional_t<z, ZGemm, Gemm>;
    using Status = std::conditional_t<z, ZGpuScale, GpuScale>;
    static constexpr size_t stride = z ? 256 : sizeof(Status);

    const Pipelines &pipes;
    const Kernels &ps;
    int prec, swizzle;
    bool compact;
    GpuMatrix matrix;
    Buffer scales;

    Status &status(int index) const {
        return *reinterpret_cast<Status *>(static_cast<char *>(scales.contents) + stride * index);
    }

    void bind(Encoder enc, const GpuMatrix &a, unsigned index = 0) const {
        [enc setBuffer:a.r offset:0 atIndex:index];
        if constexpr (z) [enc setBuffer:a.i offset:0 atIndex:index + 1];
    }

    bool swap(Encoder enc, Buffer offsets, Buffer rows, uint32_t count,
              int col1, int n1, int col2, int n2) const {
        if (!count || n1 + n2 == 0) return true;
        PSO p = compact ? ps.swap16 : pipes.base.swap32;
        if (!p || !offsets || !rows || (compact && (!matrix.dr || (z && !matrix.di)))) return false;
        Swaps s{unsigned(matrix.ld), unsigned(col1), unsigned(n1), unsigned(col2),
                unsigned(n1 + n2), count};
        [enc setComputePipelineState:p];
        bind(enc, matrix);
        [enc setBuffer:offsets offset:0 atIndex:parts];
        [enc setBuffer:rows offset:0 atIndex:parts + 1];
        [enc setBytes:&s length:sizeof(s) atIndex:parts + 2];
        if (compact) {
            [enc setBuffer:matrix.dr offset:0 atIndex:parts + 3];
            if constexpr (z) [enc setBuffer:matrix.di offset:0 atIndex:parts + 4];
        }
        [enc dispatchThreadgroups:MTLSizeMake((s.column_count + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(4 * p.threadExecutionWidth, 1, 1)];
        return true;
    }

    bool reduce(Encoder enc, int row, int col, int m, int n, bool allow, int slot) const {
        const auto &base = pipes.base;
        PSO first = compact ? ps.reduce_max_r16 : base.reduce;
        PSO last = !z && prec == fp8 ? base.finish_fp8 : base.finish;
        if (!first || !last || !scales) return false;
        Packing p = {};
        p.src_ld = matrix.ld;
        p.src_row0 = row;
        p.src_col0 = col;
        // The real reducer walks columns first, while the planar one walks rows.
        p.rows = p.rows_pad = z ? m : n;
        p.cols = p.cols_pad = z ? n : m;
        const size_t groups = std::clamp<size_t>((size_t(m) * n + 255) / 256, 1, 128);
        [enc setComputePipelineState:first];
        bind(enc, matrix);
        [enc setBuffer:scales offset:slot * stride atIndex:parts];
        [enc setBytes:&p length:sizeof(p) atIndex:parts + 1];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:last];
        [enc setBuffer:scales offset:slot * stride atIndex:0];
        if constexpr (z) {
            Finalize fp{imbalance_bits(prec), prec == fp32, allow, 0};
            [enc setBytes:&fp length:sizeof(fp) atIndex:1];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        return true;
    }

    PSO pack_kernel(bool trans, bool resident, bool dyn) const {
        if (resident) {
            if (trans) return dyn ? ps.trans_dyn_r16 : ps.trans_r16;
            return dyn ? ps.copy_dyn_r16 : ps.copy_r16;
        }
        if (prec == fp32) {
            if (trans) return dyn ? ps.float_trans_dyn : ps.float_trans;
            return dyn ? ps.float_copy_dyn : ps.float_copy;
        }
        if (trans) return dyn ? ps.trans_dyn : ps.trans;
        return dyn ? ps.copy_dyn : ps.copy;
    }

    bool pack(Encoder enc, bool trans, const GpuMatrix &src, int row, int col, int n, int k,
              Packed dst, int kp, int mode, Scale scale = {}, int slot = -1, bool inverse = false) const {
        const PSO kernel = pack_kernel(trans, compact && !inverse, slot >= 0);
        if (!kernel || !src.r || !dst.buf || (z && !src.i) || (slot >= 0 && !scales)) return false;
        Packing p = {};
        p.rows = n;
        p.cols = k;
        p.rows_pad = dst.rows;
        p.cols_pad = kp;
        p.src_ld = src.ld;
        p.src_row0 = row;
        p.src_col0 = col;
        if constexpr (z) {
            p.mode = mode;
            p.scale_r = scale.r;
            p.scale_i = scale.i;
        } else {
            p.scale = scale.r;
        }
        const size_t start = size_t(dst.start) * kp * packed_bytes(prec);
        [enc setComputePipelineState:kernel];
        bind(enc, src);
        [enc setBuffer:dst.buf offset:start atIndex:parts];
        [enc setBytes:&p length:sizeof(p) atIndex:parts + 1];
        if (slot >= 0) [enc setBuffer:scales offset:stride * slot atIndex:parts + 2];
        const int threads_k = !z && prec == fp8 ? kp / 4 : kp;
        const MTLSize grid = trans ? MTLSizeMake((dst.rows + 31) / 32, (kp + 31) / 32, 1)
                                   : MTLSizeMake((threads_k + 31) / 32, (dst.rows + 7) / 8, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return true;
    }

    bool pack_panel(Encoder enc, bool trans, int row, int col, int n, int k, Packed dst,
                    int kp, int mode, int slot, bool allow) const {
        if (!z && compact) return pack(enc, trans, matrix, row, col, n, k, dst, kp, 0);
        return reduce(enc, row, col, trans ? n : k, trans ? k : n, allow, slot) &&
               pack(enc, trans, matrix, row, col, n, k, dst, kp, mode, {}, slot);
    }

    PSO kernel(bool rank, const Product &op) const {
        const bool four = z && !op.three;
        if (compact) {
            if (z && op.slot >= 0) return rank ? ps.syrk_cond_r16 : ps.gemm_cond2_r16;
            if (rank) return four ? ps.syrk_4m_r16 : ps.syrk_r16;
            if (op.dual) return ps.gemm_dual_r16;
            return four ? ps.gemm_4m_r16 : ps.gemm_r16;
        }
        if (prec == fp32) {
            if (op.second >= 0) return ps.float_gemm_dyn2;
            if (op.slot >= 0) return rank ? ps.float_syrk_dyn : ps.float_gemm_dyn;
            if (rank) return four ? ps.float_syrk_4m : ps.float_syrk;
            return four ? ps.float_gemm_4m : ps.float_gemm;
        }
        if (op.second >= 0) return ps.gemm_dyn2;
        if (op.slot >= 0) return rank ? ps.syrk_dyn : ps.gemm_dyn;
        if (rank) return four ? ps.syrk_4m : ps.syrk;
        return four ? ps.gemm_4m : ps.gemm;
    }

    bool multiply(Encoder enc, Packed a, Packed b, int row, int col, int m, int n, int kp,
                  const Product &op, bool rank = false) const {
        const auto &t = pipes.tile;
        const PSO p = kernel(rank, op);
        if (!p || !a.buf || (!rank && !b.buf) || !op.alpha.finite()) return false;
        Multiply g = {};
        g.M = m;
        g.N = n;
        g.M_pad = padded(m, t.width);
        g.N_pad = padded(n, t.width);
        g.K_pad = kp;
        g.c_ld = matrix.ld;
        g.c_row0 = row;
        g.c_col0 = col;
        g.a_row_off = a.start;
        g.b_row_off = b.start;
        g.swizzle_log2 = swizzle;
        g.beta_mode = op.beta == 0 ? 0 : (op.beta == 1 ? 1 : 2);
        g.beta = op.beta;
        g.use_dyn_scale = op.mask;
        if constexpr (z) {
            g.conj_b = op.conjugate;
            g.b_aux_plane = op.auxiliary;
            g.a_plane_rows = a.rows;
            g.b_plane_rows = b.rows;
            g.dyn_is_self = op.self;
            g.alpha_rr = op.alpha.rr;
            g.alpha_ii = op.alpha.ii;
            g.alpha_ri = op.alpha.ri;
            g.alpha_ir = op.alpha.ir;
        } else {
            g.alpha_eff = op.alpha.rr;
            if (op.dual) g.pad1 = kp;
        }

        const NSUInteger gx = g.M_pad / t.width;
        const NSUInteger gy = g.N_pad / t.width;
        const auto grid = rank ? MTLSizeMake(gx * (gx + 1) / 2, 1, 1) : MTLSizeMake(gx, gy, 1);
        const int groups = rank ? t.rank_groups : t.gemm_groups;
        unsigned index = 0;
        [enc setComputePipelineState:p];
        [enc setBuffer:a.buf offset:0 atIndex:index++];
        if (!rank) [enc setBuffer:b.buf offset:0 atIndex:index++];
        bind(enc, matrix, index);
        index += parts;
        if (op.dual) [enc setBuffer:op.dual offset:0 atIndex:index++];
        [enc setBytes:&g length:sizeof(g) atIndex:index++];
        if (!z && compact) {
            [enc setBuffer:scales offset:stride * op.bad atIndex:index++];
        } else if (op.slot >= 0) {
            [enc setBuffer:scales offset:stride * op.slot atIndex:index++];
            if (op.second >= 0) [enc setBuffer:scales offset:stride * op.second atIndex:index++];
        }
        if (compact && (rank || (!z && !op.dual))) [enc setBuffer:matrix.dr offset:0 atIndex:index];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth * groups, 1, 1)];
        if (z && compact && op.slot >= 0) {
            // Dispatch both conditional kernels against the same bindings. Only
            // the eligible 3M or 4M kernel writes, selected by the GPU reducer.
            const PSO other = rank ? ps.syrk_4m_cond_r16 : ps.gemm_4m_cond2_r16;
            if (!other) return false;
            [enc setComputePipelineState:other];
            [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(other.threadExecutionWidth * groups, 1, 1)];
        }
        return true;
    }

    bool rank_k(Encoder enc, Packed a, int k, int n, int kp, const Product &op) const {
        return multiply(enc, a, a, k, k, n, n, kp, op, true);
    }
};

template<class T>
ProbeStatus probe(const Runtime &rt, const Pipelines &pipes, const Kernels &pending, int prec) {
    constexpr bool z = planar<T>;
    const int n = pipes.tile.width;
    constexpr int k = 32;
    const size_t packed = (z ? 3 : 1) * n * k * packed_bytes(prec);
    auto source = shared_buffer(rt.dev, n * k * sizeof(float));
    auto a = shared_buffer(rt.dev, packed);
    auto b = z ? shared_buffer(rt.dev, packed) : a;
    auto cr = shared_buffer(rt.dev, n * n * sizeof(float));
    auto ci = z ? shared_buffer(rt.dev, n * n * sizeof(float)) : nil;
    if (!source || !a || !b || !cr || (z && !ci)) return ProbeStatus::Unchecked;
    std::fill_n(static_cast<float *>(source.contents), n * k, 1.0f);
    auto *real = static_cast<float *>(cr.contents);
    auto *imag = ci ? static_cast<float *>(ci.contents) : nullptr;
    std::fill_n(real, n * n, 0.0f);
    if constexpr (z) std::fill_n(imag, n * n, 0.0f);
    Gpu<T> gpu{pipes, pending, prec, 0, false, {cr, ci, n}, nil};
    PendingCommand cmd;
    const bool ok = submit(rt, cmd, [&](Encoder enc) {
        if (!gpu.pack(enc, true, {source, source, n}, 0, 0, n, k, {a, n}, k, 1)) return false;
        if constexpr (z) {
            if (!gpu.pack(enc, false, {source, source, k}, 0, 0, n, k, {b, n}, k, 1)) return false;
        }
        return gpu.multiply(enc, {a, n}, {b, n}, 0, 0, n, n, k, {{1}, 0, z});
    });
    if (!ok || !cmd.wait_ok()) return ProbeStatus::Unchecked;
    for (int j : {0, n * n - 1}) {
        if (!(std::abs(real[j] - (z ? 0.0f : 32.0f)) < 1e-2f)) return ProbeStatus::Unsupported;
        if constexpr (z) if (!(std::abs(imag[j] - 64.0f) < 1e-1f)) return ProbeStatus::Unsupported;
    }
    return ProbeStatus::Ready;
}

template<class T>
bool Pipelines::ensure(const Runtime &rt, int prec) {
    if (prec != bf16 && prec != fp8) return true;
    auto config = [&] { return program<T>(rt.dev, prec == bf16 ? MxpMode::BF16 : MxpMode::FP8); };
    auto check = [&](const Kernels &k) { return probe<T>(rt, *this, k, prec); };
    if constexpr (planar<T>) {
        if (prec == bf16) return bf.ensure(bfloat, z_bf16_entries, config, check);
        return f8.ensure(e4m3, z_fp8_entries, config, check);
    }
    if (prec == bf16) return bf.ensure(bfloat, bf16_entries, config, check);
    return f8.ensure(e4m3, fp8_entries, config, check);
}

} // namespace mxp
} // namespace ozaki
#endif
