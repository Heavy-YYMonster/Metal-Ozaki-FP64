#include "ozaki_metal_fastmm_cache.h"
#ifdef OZAKI_ENABLE_TEST_HOOKS
#include "ozaki_metal_fastmm_test.h"
#endif
#include "ozaki_metal_compile.h"
#include "ozaki_metal_common.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cstring>
#include <new>
#include <string_view>

struct __attribute__((visibility("hidden"))) OzakiFastmmVariants {
    std::map<std::pair<ozaki_fastmm_host::SmirnovTileKey, bool>,
             std::shared_ptr<ozaki_fastmm_host::SmirnovMetalState>> states;
};

namespace ozaki_fastmm_host {

static id<MTLLibrary> compile_metal_src(id<MTLDevice> dev, const std::string &src,
                                        NSDictionary<NSString *, NSObject *> *macros = nil) {
    std::string error;
    id<MTLLibrary> lib = ozaki_mtl::compile(dev, src, macros, &error);
    if (!lib) fprintf(stderr, "[ozaki_smirnov] Metal compile error: %s\n", error.c_str());
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    std::string error;
    id<MTLComputePipelineState> pso = ozaki_mtl::pipeline(dev, lib, name, &error);
    if (!pso && error.rfind("Missing function: ", 0) != 0) {
        fprintf(stderr, "[ozaki_smirnov] PSO error (%s): %s\n", name, error.c_str());
    }
    return pso;
}

void SmirnovMetalState::trim() {
    for (auto &buffer : buf) buffer = nil;
    counter_buf = nil;
    counter_cap = 0;
    profile_counters_checked = false;
    ozaki_metal_scaling_trim(scaling);
}

uint64_t SmirnovMetalState::workspace_bytes() const {
    uint64_t bytes = ozaki_metal_scaling_bytes(scaling) +
                     counter_cap * sizeof(MTLCounterResultTimestamp);
    for (auto &buffer : buf) bytes += buffer.length;
    return bytes;
}

FastMMWorkspace::~FastMMWorkspace() {
    const auto idle = ozaki_mtl_profile_idle_plane_limit(limits_.profile);
    for (auto &buffer : state_.buf) {
        if (buffer.length >= idle) buffer = nil;
    }
    if (state_.workspace_bytes() > limits_.budget()) state_.trim();
}

void FastMMWorkspace::record_live_peak() {
    peak_ = std::max(peak_, state_.workspace_bytes());
}

bool FastMMWorkspace::prepare(const FastMMPlan &p) {
    const auto budget = limits_.budget();
    if (p.total > budget || limits_.counters > budget - p.total) return false;
    auto spare = budget - p.total - limits_.counters;
    // Charge only retained bytes in excess of the requested sizes. Release
    // every undersized buffer before allocating replacements, even on failure.
    for (size_t i = 0; i < SlotCount; ++i) {
        auto &buffer = state_.buf[i];
        const auto length = buffer.length;
        if (length < p.bytes[i] || length - p.bytes[i] > spare) buffer = nil;
        else spare -= length - p.bytes[i];
    }
    const auto scaling = ozaki_metal_scaling_bytes(state_.scaling);
    if (scaling > spare) ozaki_metal_scaling_trim(state_.scaling);
    else spare -= scaling;
    if (state_.counter_buf && !limits_.counters && counter_bytes > spare) {
        state_.counter_buf = nil;
        state_.counter_cap = 0;
        state_.profile_counters_checked = false;
    }
    for (size_t i = 0; i < SlotCount; ++i) {
        if (p.bytes[i] && !ozaki_mtl_ensure_shared_buf(state_.dev, state_.buf[i], p.bytes[i]))
            return false;
    }
    if (limits_.counters) ensure_profile_counters(&state_, budget);
    record_live_peak();
    return peak_ <= budget;
}

bool FastMMWorkspace::allow_scaling(uint64_t required) {
    const auto budget = limits_.budget();
    if (required <= budget - state_.workspace_bytes()) return true;
    ozaki_metal_scaling_trim(state_.scaling);
    return required <= budget - state_.workspace_bytes();
}

std::mutex g_states_mutex;
std::map<SmirnovStateKey, std::shared_ptr<SmirnovMetalState>> g_states;

struct SmirnovSources {
    std::string dir, smirnov, winograd, encode, crt, scaling, zgemm;
    bool has_zgemm = false;

    bool load(const char *runtime_dir) {
        dir = ozaki_mtl_find_shader_dir("ozaki_smirnov.metal", runtime_dir);
        if (dir.empty()) {
            fprintf(stderr, "[ozaki_smirnov] Cannot locate ozaki_smirnov.metal\n");
            return false;
        }
        dir = ozaki_mtl_canonicalize_dir_path(dir.c_str());
        std::string error;
        if (!ozaki_mtl::load_source(dir, "ozaki_smirnov.metal", smirnov, &error) ||
            !ozaki_mtl::load_source(dir, "ozaki_winograd.metal", winograd, &error) ||
            !ozaki_mtl::load_source(dir, "ozaki_encode.metal", encode, &error) ||
            !ozaki_mtl::load_source(dir, "ozaki_crt.metal", crt, &error) ||
            !ozaki_mtl::load_source(dir, "ozaki_scaling.metal", scaling, &error)) {
            fprintf(stderr, "[ozaki_smirnov] %s\n", error.c_str());
            return false;
        }
        crt.append("\n#define OZAKI_WINO_FUSED_CRT_REAL 1\n").append(winograd);
        // Include the optional dependency in workspace identity. Its library is built on demand.
        has_zgemm = ozaki_mtl::load_source(dir, "ozaki_zgemm.metal", zgemm);
        return true;
    }

    SourceDigest digest() const {
        CC_SHA256_CTX hash;
        CC_SHA256_Init(&hash);
        for (auto source : {std::string_view(smirnov), std::string_view(winograd),
                            std::string_view(encode), std::string_view(crt),
                            std::string_view(scaling)}) {
            digest_source(hash, source);
        }
        if (has_zgemm) digest_source(hash, zgemm);
        SourceDigest bytes;
        CC_SHA256_Final(bytes.data(), &hash);
        return bytes;
    }

private:
    static void digest_source(CC_SHA256_CTX &hash, std::string_view source) {
        const uint64_t size = source.size();
        CC_SHA256_Update(&hash, &size, sizeof(size));
        while (!source.empty()) {
            const auto count = static_cast<CC_LONG>(std::min<size_t>(source.size(), UINT32_MAX));
            CC_SHA256_Update(&hash, source.data(), count);
            source.remove_prefix(count);
        }
    }
};

static std::shared_ptr<SmirnovMetalState> create_state(const ozaki_metal_zgemm_runtime_t &rt,
                                                       int wtm, int wtn, int wsg,
                                                       const SmirnovSources &src) {
    auto state = std::make_shared<SmirnovMetalState>();
    auto *st = state.get();
    st->dev = rt.dev;
    @autoreleasepool {
        NSDictionary<NSString *, NSObject *> *wino_macros = @{
            @"OZAKI_TILE_SM": @(wtm),
            @"OZAKI_TILE_SN": @(wtn),
            @"OZAKI_TILE_NSG": @(wsg),
        };

        id<MTLLibrary> lib_sm  = compile_metal_src(rt.dev, src.smirnov);
        id<MTLLibrary> lib_wn  = compile_metal_src(rt.dev, src.winograd, wino_macros);
        id<MTLLibrary> lib_enc = compile_metal_src(rt.dev, src.encode);
        id<MTLLibrary> lib_crt = compile_metal_src(rt.dev, src.crt);
        id<MTLLibrary> lib_scl = compile_metal_src(rt.dev, src.scaling);
        if (!lib_sm || !lib_wn || !lib_enc || !lib_crt || !lib_scl) {
            return nullptr;
        }

        bool ready = true;
        auto load = [&](SmirnovMetalState::Pipeline __strong &slot, id<MTLLibrary> lib,
                        const char *name) {
            slot = make_pso(rt.dev, lib, name);
            if (!slot) ready = false;
        };
        load(st->pso_fastmm_gemm_aligned, lib_wn, "fastmm_gemm_mod_u8_aligned");
        load(st->pso_fastmm_gemm_general, lib_wn, "fastmm_gemm_mod_u8_general");
        load(st->pso_wino_build_a7, lib_wn, "wino_build_a7_batched");
        load(st->pso_wino_build_b7, lib_wn, "wino_build_b7_batched");
        load(st->pso_wino_recombine_q7, lib_wn, "wino_recombine_q7");
        load(st->pso_wino_recombine_q7_vec4, lib_wn, "wino_recombine_q7_vec4");
        load(st->pso_wino_recombine_q7_vec8, lib_wn, "wino_recombine_q7_vec8");
        load(st->pso_wino_recombine_q7_acc, lib_wn, "wino_recombine_q7_acc");
        load(st->pso_wino_recombine_q7_vec4_acc, lib_wn, "wino_recombine_q7_vec4_acc");
        load(st->pso_wino_recombine_q7_vec8_acc, lib_wn, "wino_recombine_q7_vec8_acc");
        load(st->pso_wino_q0_store_tmp, lib_wn, "wino_gemm_q0_store_tmp");
        load(st->pso_wino_q1_add_c_aligned, lib_wn, "wino_gemm_q1_add_c_aligned");
        load(st->pso_wino_q1_add_c_general, lib_wn, "wino_gemm_q1_add_c_general");
        load(st->pso_wino_q56_acc_tmp, lib_wn, "wino_gemm_q56_acc_tmp");
        load(st->pso_wino_q2_add_c_aligned, lib_wn, "wino_gemm_q2_add_c_aligned");
        load(st->pso_wino_q2_add_c_general, lib_wn, "wino_gemm_q2_add_c_general");
        load(st->pso_wino_q3_sub_c_aligned, lib_wn, "wino_gemm_q3_sub_c_aligned");
        load(st->pso_wino_q3_sub_c_general, lib_wn, "wino_gemm_q3_sub_c_general");
        load(st->pso_wino_q4_dual_c_aligned, lib_wn, "wino_gemm_q4_dual_c_aligned");
        load(st->pso_wino_q4_dual_c_general, lib_wn, "wino_gemm_q4_dual_c_general");
        load(st->pso_wino_kblock_accum, lib_wn, "wino_gemm_kblock_accum");
        load(st->pso_wino_kblock_epilogue, lib_wn, "wino_gemm_kblock_epilogue");

        auto groups = [&](auto &u, auto &v, char prefix) {
            for (size_t i = 0; i < std::size(u); ++i) {
                char name[64];
                snprintf(name, sizeof(name), "smirnov_build_u_%c%zu", prefix, i);
                load(u[i], lib_sm, name);
                snprintf(name, sizeof(name), "smirnov_build_v_%c%zu", prefix, i);
                load(v[i], lib_sm, name);
            }
        };
        for (int i = 0; i < 4; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "wino_build_s%d", i + 1);
            load(st->pso_wino_build_s[i], lib_wn, name);
            snprintf(name, sizeof(name), "wino_build_t%d", i + 1);
            load(st->pso_wino_build_t[i], lib_wn, name);
        }
        groups(st->pso_build_u, st->pso_build_v, 'g');
        groups(st->pso_build_u_q, st->pso_build_v_q, 'q');
        load(st->pso_reconstruct_w_all40_b8, lib_sm, "smirnov_reconstruct_w_all40_b8");
        load(st->pso_reconstruct_w_all40_b8_vec4, lib_sm, "smirnov_reconstruct_w_all40_b8_vec4");
        load(st->pso_reconstruct_w_all40_b4, lib_sm, "smirnov_reconstruct_w_all40_b4");
        load(st->pso_reconstruct_w_all40_b4_vec4, lib_sm, "smirnov_reconstruct_w_all40_b4_vec4");

        load(st->pso_enc_direct_vec4, lib_enc, "encode_direct_strided_vec4_u2");
        load(st->pso_enc_direct, lib_enc, "encode_direct_strided_u2");
        load(st->pso_enc_trans_vec4_128, lib_enc, "encode_trans_strided_vec4_128_u2");
        load(st->pso_enc_trans_vec4, lib_enc, "encode_trans_strided_vec4_u2");
        load(st->pso_enc_trans, lib_enc, "encode_trans_strided_u2");
        load(st->pso_crt_epilogue, lib_crt, "crt_limb16_epilogue_u2");
        load(st->pso_crt_const_vec4_s14, lib_crt, "crt_limb16_const_vec4_s14_u2");
        load(st->pso_crt_const_vec4_s16, lib_crt, "crt_limb16_const_vec4_s16_u2");
        load(st->pso_crt_const_vec4_ep_s14, lib_crt, "crt_limb16_const_vec4_epilogue_s14_u2");
        load(st->pso_crt_const_vec4_ep_s16, lib_crt, "crt_limb16_const_vec4_epilogue_s16_u2");
        load(st->pso_wino_fused_q7_crt_s14, lib_crt, "wino_fused_q7_crt_const_s14_u2");
        load(st->pso_wino_fused_q7_crt_ep_s14, lib_crt, "wino_fused_q7_crt_const_ep_s14_u2");
        load(st->pso_wino_fused_q7_crt_s16, lib_crt, "wino_fused_q7_crt_const_s16_u2");
        load(st->pso_wino_fused_q7_crt_ep_s16, lib_crt, "wino_fused_q7_crt_const_ep_s16_u2");
        load(st->pso_wino_fused_q7_crt_general, lib_crt, "wino_fused_q7_crt_general_u2");

        if (!ready) return nullptr;
        st->scaling = ozaki_metal_scaling_create(rt.dev, lib_scl);
    }
    return state;
}

void ensure_profile_counters(SmirnovMetalState *st, uint64_t ws_limit) {
    if (st->counter_buf) return;
    if (ws_limit != UINT64_MAX) {
        const uint64_t live = st->workspace_bytes();
        if (live > ws_limit || counter_bytes > ws_limit - live) {
            return;
        }
    }
    if (st->profile_counters_checked) return;
    st->profile_counters_checked = true;
    if (![st->dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
    for (id<MTLCounterSet> counter_set in st->dev.counterSets) {
        if (![counter_set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
        MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
        desc.counterSet = counter_set;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = 4096;
        st->counter_buf = [st->dev newCounterSampleBufferWithDescriptor:desc error:nullptr];
        if (st->counter_buf) st->counter_cap = desc.sampleCount;
        return;
    }
}

static bool ensure_z2m_pipelines(SmirnovMetalState *st, const SmirnovSources &src) {
    if (st->z2m_loaded) return true;
    @autoreleasepool {
        const std::string z_fused_src = src.zgemm + "\n#define OZAKI_WINO_FUSED_CRT_Z2M 1\n" + src.winograd;
        id<MTLLibrary> lib_z = compile_metal_src(st->dev, z_fused_src);
        if (!lib_z) return false;
        bool ready = true;
        auto load = [&](SmirnovMetalState::Pipeline __strong &slot, const char *name) {
            slot = make_pso(st->dev, lib_z, name);
            if (!slot) ready = false;
        };
        load(st->pso_wino_wave_a7_z2m, "wino_wave_encode_a7_z2m");
        load(st->pso_wino_wave_b7_z2m, "wino_wave_encode_b7_z2m");
        load(st->z.pso_fused_256, "fused_scale_encode_z2m_u2");
        load(st->z.pso_fused_128, "fused_scale_encode_z2m_128_u2");
        load(st->z.pso_scale_only_256, "z2m_fast_scale_only_256_u2");
        load(st->z.pso_scale_only_128, "z2m_fast_scale_only_128_u2");
        load(st->z.pso_col_chunked, "z2m_fast_scale_col_chunked_u2");
        load(st->z.pso_col_reduce, "z2m_fast_scale_col_reduce_finalize_u2");
        load(st->z.pso_check_finite, "z2m_check_finite_strided_u2");
        load(st->z.pso_enc_direct, "encode_z2m_strided_u2");
        load(st->z.pso_enc_trans, "encode_z2m_trans_strided_u2");
        load(st->z.pso_crt_unguarded, "crt_limb16_z2m_epilogue_unguarded_u2");
        load(st->z.pso_crt_fast_vec2_s15, "crt_limb16_z2m_fast_vec2_s15_u2");
        load(st->z.pso_crt_fast_vec2_s16, "crt_limb16_z2m_fast_vec2_s16_u2");
        load(st->z.pso_crt_fast_vec2_s18, "crt_limb16_z2m_fast_vec2_s18_u2");
        load(st->pso_wino_fused_z2m_q7_crt_s15, "wino_fused_z2m_q7_crt_fast_s15_u2");
        load(st->pso_wino_fused_z2m_q7_crt_s16, "wino_fused_z2m_q7_crt_fast_s16_u2");
        load(st->pso_wino_fused_z2m_q7_crt_s18, "wino_fused_z2m_q7_crt_fast_s18_u2");
        load(st->pso_wino_fused_z2m_q7_crt_epilogue, "wino_fused_z2m_q7_crt_epilogue_u2");
        st->z2m_loaded = ready;
        return ready;
    }
}

std::shared_ptr<SmirnovMetalState> get_or_create_state(
    const ozaki_metal_ctx_t *ctx, ozaki_metal_zgemm_runtime_t &rt, bool complex) {
    auto *variants = ozaki_metal_get_variants(ctx);
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue || !variants) {
        return nullptr;
    }
    const SmirnovTileKey tiles = {std::max(32, rt.tile_m), std::max(32, rt.tile_n),
                                  std::max(1, rt.tile_sg)};
    const auto variant = std::make_pair(tiles, complex);
    auto &slot = variants->fastmm;
    std::lock_guard<std::mutex> slot_lock(slot.mutex);
    try {
        if (!slot.state) slot.state = std::make_shared<OzakiFastmmVariants>();
        auto &warm = slot.state->states;
        if (const auto it = warm.find(variant); it != warm.end()) return it->second;

        SmirnovSources src;
        if (!src.load(rt.lib_dir) || (complex && !src.has_zgemm)) return nullptr;
        const auto device = reinterpret_cast<uintptr_t>((__bridge void *)rt.dev);
        const SmirnovStateKey key = {device, tiles, src.dir, src.digest()};
        std::shared_ptr<SmirnovMetalState> state;
        std::unique_lock<std::mutex> cache_lock(g_states_mutex);
        if (const auto it = g_states.find(key); it != g_states.end()) {
            state = it->second;
            cache_lock.unlock();
            if (complex) {
                std::lock_guard<std::mutex> state_lock(state->mutex);
                if (!ensure_z2m_pipelines(state.get(), src)) return nullptr;
            }
        } else {
            state = create_state(rt, tiles[0], tiles[1], tiles[2], src);
            if (!state || (complex && !ensure_z2m_pipelines(state.get(), src))) return nullptr;
            g_states.emplace(key, state);
            cache_lock.unlock();
        }
        warm.emplace(variant, state);
        return state;
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

static id<MTLComputeCommandEncoder> begin_timed_encoder(
    id<MTLCommandBuffer> cb,
    MTLDispatchType dispatch_type,
    SmirnovMetalState *st,
    SmirnovStageKind kind,
    bool collect_ts,
    NSUInteger &sample_idx,
    std::vector<StageSampleSpan> &spans)
{
    MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
    cpd.dispatchType = dispatch_type;
    if (collect_ts && st->counter_buf && sample_idx + 2 <= st->counter_cap) {
        cpd.sampleBufferAttachments[0].sampleBuffer = st->counter_buf;
        cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample_idx;
        cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample_idx + 1;
        spans.push_back({kind, sample_idx, sample_idx + 1});
        sample_idx += 2;
    }
    return [cb computeCommandEncoderWithDescriptor:cpd];
}

static void resolve_stage_timings(
    SmirnovMetalState *st,
    id<MTLCommandBuffer> cb,
    MTLTimestamp cpu0, MTLTimestamp gpu0,
    MTLTimestamp cpu1, MTLTimestamp gpu1,
    NSUInteger sample_idx,
    const std::vector<StageSampleSpan> &spans,
    ozaki_smirnov_info_t *info)
{
    if (!info || !st->counter_buf || sample_idx < 2 || spans.empty()) return;
    NSData *data = [st->counter_buf resolveCounterRange:NSMakeRange(0, sample_idx)];
    if (!data || data.length < sample_idx * sizeof(MTLCounterResultTimestamp)) return;

    const auto *ts = static_cast<const MTLCounterResultTimestamp *>(data.bytes);

    uint64_t stage_ticks[5] = {0, 0, 0, 0, 0};
    uint64_t total_valid_ticks = 0;
    for (const auto &sp : spans) {
        const uint64_t t0 = ts[sp.start_idx].timestamp;
        const uint64_t t1 = ts[sp.end_idx].timestamp;
        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 <= t0) continue;
        const uint64_t dt = t1 - t0;
        stage_ticks[(int)sp.kind] += dt;
        total_valid_ticks += dt;
    }
    if (total_valid_ticks == 0) return;

    const double cb_gpu_ms =
        (cb.GPUStartTime > 0.0 && cb.GPUEndTime > cb.GPUStartTime)
            ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
            : 0.0;

    double tick_to_ms = 0.0;
    if (gpu1 > gpu0 && cpu1 > cpu0) {
        tick_to_ms = ((double)(cpu1 - cpu0) * 1e-6) / (double)(gpu1 - gpu0);
        if (cb_gpu_ms > 0.0) {
            const double sum_ms = (double)total_valid_ticks * tick_to_ms;
            if (sum_ms <= 0.0 || sum_ms > cb_gpu_ms * 1.5 || sum_ms < cb_gpu_ms * 0.25) {
                tick_to_ms = cb_gpu_ms / (double)total_valid_ticks;
            }
        }
    } else if (cb_gpu_ms > 0.0) {
        tick_to_ms = cb_gpu_ms / (double)total_valid_ticks;
    }

    info->encode_ms += (double)stage_ticks[kStageEncode] * tick_to_ms;
    info->uv_ms     += (double)stage_ticks[kStageUV]     * tick_to_ms;
    info->gemm_ms   += (double)stage_ticks[kStageGemm]   * tick_to_ms;
    info->accum_ms  += (double)stage_ticks[kStageAccum]  * tick_to_ms;
    info->crt_ms    += (double)stage_ticks[kStageCrt]    * tick_to_ms;
}

FastMMCommands::FastMMCommands(const Runtime &runtime, SmirnovMetalState *state,
                               bool sliced, ozaki_smirnov_info_t *info)
    : runtime_(runtime), state_(state), sliced_(sliced), info_(info),
      collect_ts_(info && state->counter_buf) {
    // Never grow the vector after a previous output tile has been written.
    if (collect_ts_) spans_.reserve(state_->counter_cap / 2);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    fastmm_completed_command_buffers = 0;
    fastmm_longest_command_buffer_ms = 0.0;
#endif
}

id<MTLComputeCommandEncoder> FastMMCommands::begin(MTLDispatchType dispatch_type, SmirnovStageKind kind) {
    if (sliced_ && has_gemm_ && (kind == kStageGemm || kind == kStageCrt)) {
        if (!flush()) return nil;
    }
    if (!cb_) {
        cb_ = [runtime_.queue commandBuffer];
        if (!cb_) return nil;
    }
    if (kind == kStageGemm) has_gemm_ = true;
    return begin_timed_encoder(cb_, dispatch_type, state_, kind, collect_ts_, sample_idx_, spans_);
}

bool FastMMCommands::flush() {
    if (!cb_) return true;
    MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
    if (collect_ts_) [runtime_.dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
    [cb_ commit];
    [cb_ waitUntilCompleted];
    if (collect_ts_) [runtime_.dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    if (cb_.status != MTLCommandBufferStatusCompleted) return false;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    ++fastmm_completed_command_buffers;
    const double gpu_start = cb_.GPUStartTime;
    const double gpu_end = cb_.GPUEndTime;
    if (gpu_start > 0.0 && gpu_end > gpu_start) {
        fastmm_longest_command_buffer_ms = std::max(fastmm_longest_command_buffer_ms,
                                                   (gpu_end - gpu_start) * 1000.0);
    }
#endif
    resolve_stage_timings(state_, cb_, cpu0, gpu0, cpu1, gpu1, sample_idx_, spans_, info_);
    cb_ = nil;
    sample_idx_ = 0;
    spans_.clear();
    has_gemm_ = false;
    return true;
}

uint64_t compute_fastmm_ts_reserve(const SmirnovMetalState *st, bool want_info) {
    if (!want_info || (st && st->profile_counters_checked && !st->counter_buf)) return 0;
    return counter_bytes;
}

} // namespace ozaki_fastmm_host

using namespace ozaki_fastmm_host;

extern "C" {

void ozaki_smirnov_trim_workspace(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev) return;
    const auto device = reinterpret_cast<uintptr_t>((__bridge void *)rt.dev);
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(g_states_mutex);
        for (auto &[key, state] : g_states) {
            if (std::get<0>(key) != device) continue;
            std::lock_guard<std::mutex> state_lock(state->mutex);
            state->trim();
        }
    }
}

bool ozaki_smirnov_trim_all_idle_workspaces(void) {
    std::unique_lock<std::mutex> lock(g_states_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    bool trimmed_all = true;
    for (auto &[key, state] : g_states) {
        std::unique_lock<std::mutex> state_lock(state->mutex, std::try_to_lock);
        if (state_lock.owns_lock()) state->trim();
        else trimmed_all = false;
    }
    return trimmed_all;
}

void ozaki_smirnov_destroy_cached_states(void) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    g_states.clear();
}

} /* extern "C" */
