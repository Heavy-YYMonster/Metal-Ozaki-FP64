#include "ozaki_metal_zgemm_state.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_compile.h"
#include <new>

namespace ozaki_zgemm_host {

static std::mutex g_zgemm_state_init_mutex;

template<class State, class Fn>
static void visit_buffers(State *st, Fn fn) {
    for (auto *slot : {
        &st->buf_A_z, &st->buf_B_z, &st->buf_C_z,
        &st->buf_mu, &st->buf_nu, &st->buf_scan_a, &st->buf_scan_b,
        &st->buf_col_partials_a, &st->buf_col_partials_b,
        &st->buf_A_mod, &st->buf_B_mod,
        &st->buf_C_rem,
        &st->buf_moduli_2s, &st->buf_status, &st->buf_crt_out_nf,
    }) fn(*slot);
    Z4mBuffers::each([&](auto member) { fn(st->scratch.*member); });
}

void trim_zgemm_idle_buffers_locked(ZgemmMetalState *st, uint64_t limit) {
    visit_buffers(st, [&](id<MTLBuffer> __strong &buffer) {
        if (limit == 0 || buffer.length >= limit) buffer = nil;
    });
}

static bool zgemm_state_trim(void *raw, bool opportunistic) {
    if (!raw) return true;
    auto *st = static_cast<ZgemmMetalState *>(raw);
    std::unique_lock<std::mutex> lock(st->mutex, std::defer_lock);
    if (opportunistic) {
        if (!lock.try_lock()) return false;
    } else {
        lock.lock();
    }
    if (st->async_in_flight) return false;
    @autoreleasepool {
        trim_zgemm_idle_buffers_locked(st, 0);
    }
    return true;
}

ZgemmIdleBufferGuard::~ZgemmIdleBufferGuard() {
    if (force_trim_all) {
        @autoreleasepool {
            trim_zgemm_idle_buffers_locked(st, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (ctx) ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
        return;
    }
    if (profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) return;
    trim_zgemm_idle_buffers_locked(st, ozaki_mtl_profile_idle_plane_limit(profile));
}

static void zgemm_state_destroy(void *raw) {
    @autoreleasepool {
        // ARC releases all strong fields, including the lazily created PSOs.
        delete static_cast<ZgemmMetalState *>(raw);
    }
}

uint64_t z_reserved_bytes(const ZgemmMetalState *st) {
    uint64_t total = 0;
    if (st) visit_buffers(st, [&](id<MTLBuffer> buffer) { total += buffer.length; });
    return total;
}

static bool z_find_zgemm_shader_src(const char *rt_lib_dir, std::string &out_src) {
    return ozaki_mtl::find_source("ozaki_zgemm.metal", rt_lib_dir, out_src);
}

ZgemmMetalState *z_ensure_state(ozaki_metal_ctx_t *ctx, ozaki_metal_zgemm_runtime_t &rt) {
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) {
        return nullptr;
    }
    if (void *existing = ozaki_metal_get_zgemm_state(ctx)) {
        return static_cast<ZgemmMetalState *>(existing);
    }

    std::lock_guard<std::mutex> init_lock(g_zgemm_state_init_mutex);
    if (void *existing = ozaki_metal_get_zgemm_state(ctx)) {
        return static_cast<ZgemmMetalState *>(existing);
    }

    @autoreleasepool {
        std::string src;
        if (!z_find_zgemm_shader_src(rt.lib_dir, src)) {
            return nullptr;
        }

        id<MTLLibrary> lib = ozaki_mtl::compile(rt.dev, src);
        if (!lib) {
            return nullptr;
        }

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            return ozaki_mtl::pipeline(rt.dev, lib, name);
        };

        auto *st = new (std::nothrow) ZgemmMetalState();
        if (!st) return nullptr;
        st->dev = rt.dev;
        st->shader_dir_cached = rt.lib_dir ? rt.lib_dir : "";
        st->pso_fused_256                 = make_pso("fused_scale_encode_z2m_u2");
        st->pso_fused_128                 = make_pso("fused_scale_encode_z2m_128_u2");
        st->pso_scale_only_256            = make_pso("z2m_fast_scale_only_256_u2");
        st->pso_scale_only_128            = make_pso("z2m_fast_scale_only_128_u2");
        st->pso_col_chunked               = make_pso("z2m_fast_scale_col_chunked_u2");
        st->pso_col_reduce                = make_pso("z2m_fast_scale_col_reduce_finalize_u2");
        st->pso_enc_direct                = make_pso("encode_z2m_strided_u2");
        st->pso_enc_trans                 = make_pso("encode_z2m_trans_strided_u2");
        st->pso_check_finite              = make_pso("z2m_check_finite_strided_u2");
        st->pso_check_finite_upper        = make_pso("z2m_check_finite_upper_u2");
        st->pso_crt_guarded               = make_pso("crt_limb16_z2m_epilogue_u2");
        st->pso_crt_unguarded             = make_pso("crt_limb16_z2m_epilogue_unguarded_u2");
        st->pso_crt_fast_vec2_s15         = make_pso("crt_limb16_z2m_fast_vec2_s15_u2");
        st->pso_crt_fast_vec2_s15_guarded = make_pso("crt_limb16_z2m_fast_vec2_s15_guarded_u2");
        st->pso_crt_fast_vec2_s16         = make_pso("crt_limb16_z2m_fast_vec2_s16_u2");
        st->pso_crt_fast_vec2_s16_guarded = make_pso("crt_limb16_z2m_fast_vec2_s16_guarded_u2");
        st->pso_crt_fast_vec2_s18         = make_pso("crt_limb16_z2m_fast_vec2_s18_u2");
        st->pso_crt_fast_vec2_s18_guarded = make_pso("crt_limb16_z2m_fast_vec2_s18_guarded_u2");
        st->pso_crt_ep_s15                = make_pso("crt_limb16_z2m_epilogue_s15_u2");
        st->pso_crt_ep_s15_guarded        = make_pso("crt_limb16_z2m_epilogue_s15_guarded_u2");
        st->pso_crt_ep_s16                = make_pso("crt_limb16_z2m_epilogue_s16_u2");
        st->pso_crt_ep_s16_guarded        = make_pso("crt_limb16_z2m_epilogue_s16_guarded_u2");
        st->pso_crt_ep_s18                = make_pso("crt_limb16_z2m_epilogue_s18_u2");
        st->pso_crt_ep_s18_guarded        = make_pso("crt_limb16_z2m_epilogue_s18_guarded_u2");
        st->pso_crt_ep_pow2_s15           = make_pso("crt_limb16_z2m_ep_pow2_s15_u2");
        st->pso_crt_ep_pow2_s15_guarded   = make_pso("crt_limb16_z2m_ep_pow2_s15_guarded_u2");
        st->pso_crt_ep_pow2_s16           = make_pso("crt_limb16_z2m_ep_pow2_s16_u2");
        st->pso_crt_ep_pow2_s16_guarded   = make_pso("crt_limb16_z2m_ep_pow2_s16_guarded_u2");
        st->pso_crt_ep_pow2_s18           = make_pso("crt_limb16_z2m_ep_pow2_s18_u2");
        st->pso_crt_ep_pow2_s18_guarded   = make_pso("crt_limb16_z2m_ep_pow2_s18_guarded_u2");
        st->pso_crt_zherk_upper_s15       = make_pso("crt_limb16_z2m_zherk_upper_s15_u2");
        st->pso_crt_zherk_upper_s15_guarded = make_pso("crt_limb16_z2m_zherk_upper_s15_guarded_u2");
        st->pso_crt_zherk_upper_s16       = make_pso("crt_limb16_z2m_zherk_upper_s16_u2");
        st->pso_crt_zherk_upper_s16_guarded = make_pso("crt_limb16_z2m_zherk_upper_s16_guarded_u2");
        st->pso_crt_zherk_upper_s18       = make_pso("crt_limb16_z2m_zherk_upper_s18_u2");
        st->pso_crt_zherk_upper_s18_guarded = make_pso("crt_limb16_z2m_zherk_upper_s18_guarded_u2");
        st->pso_crt_zherk_upper_gen       = make_pso("crt_limb16_z2m_zherk_upper_gen_u2");
        st->pso_crt_zherk_upper_gen_guarded = make_pso("crt_limb16_z2m_zherk_upper_gen_guarded_u2");
        st->pso_z4m_deint_direct          = make_pso("z4m_deinterleave_direct_u2");
        st->pso_z4m_deint_trans           = make_pso("z4m_deinterleave_trans_u2");
        st->pso_z4m_add_inplace           = make_pso("z4m_add_inplace_u2");
        st->pso_z4m_negate_inplace        = make_pso("z4m_negate_inplace_u2");
        st->pso_z4m_epilogue              = make_pso("z4m_complex_epilogue_u2");
        st->pso_z4m_zherk_epilogue        = make_pso("z4m_zherk_upper_epilogue_u2");

        if (!st->pso_fused_256 || !st->pso_fused_128 ||
            !st->pso_scale_only_256 || !st->pso_scale_only_128 ||
            !st->pso_col_chunked || !st->pso_col_reduce ||
            !st->pso_enc_direct ||
            !st->pso_enc_trans ||
            !st->pso_check_finite || !st->pso_check_finite_upper ||
            !st->pso_crt_guarded || !st->pso_crt_unguarded ||
            !st->pso_crt_fast_vec2_s15 || !st->pso_crt_fast_vec2_s15_guarded ||
            !st->pso_crt_fast_vec2_s16 || !st->pso_crt_fast_vec2_s16_guarded ||
            !st->pso_crt_fast_vec2_s18 || !st->pso_crt_fast_vec2_s18_guarded ||
            !st->pso_crt_ep_s15 || !st->pso_crt_ep_s15_guarded ||
            !st->pso_crt_ep_s16 || !st->pso_crt_ep_s16_guarded ||
            !st->pso_crt_ep_s18 || !st->pso_crt_ep_s18_guarded ||
            !st->pso_crt_ep_pow2_s15 || !st->pso_crt_ep_pow2_s15_guarded ||
            !st->pso_crt_ep_pow2_s16 || !st->pso_crt_ep_pow2_s16_guarded ||
            !st->pso_crt_ep_pow2_s18 || !st->pso_crt_ep_pow2_s18_guarded ||
            !st->pso_crt_zherk_upper_s15 || !st->pso_crt_zherk_upper_s15_guarded ||
            !st->pso_crt_zherk_upper_s16 || !st->pso_crt_zherk_upper_s16_guarded ||
            !st->pso_crt_zherk_upper_s18 || !st->pso_crt_zherk_upper_s18_guarded ||
            !st->pso_crt_zherk_upper_gen || !st->pso_crt_zherk_upper_gen_guarded ||
            !st->pso_z4m_deint_direct || !st->pso_z4m_deint_trans ||
            !st->pso_z4m_add_inplace || !st->pso_z4m_negate_inplace ||
            !st->pso_z4m_epilogue || !st->pso_z4m_zherk_epilogue) {
            zgemm_state_destroy(st);
            return nullptr;
        }

        ozaki_metal_set_zgemm_state(ctx, st, zgemm_state_destroy, zgemm_state_trim);
        return st;
    }
}

// The selected GEMM library also contains the Hermitian plane mapping.
// Build only its pipelines on the first ZHERK call, under st->mutex.
bool z_ensure_zherk_mpp_psos(ZgemmMetalState *st, const ozaki_metal_zgemm_runtime_t &rt) {
    if (!st) return false;
    if (st->pso_zherk_mpp_mod_u8) return true;
    @autoreleasepool {
        id<MTLLibrary> lib = rt.tile->library;
        if (!lib) return false;
        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            return ozaki_mtl::pipeline(rt.dev, lib, name);
        };

        id<MTLComputePipelineState> unguarded = make_pso("z2m_mpp_zherk_mod_u8");
        id<MTLComputePipelineState> guarded = make_pso("z2m_mpp_zherk_mod_u8_guarded");
        if (!unguarded || !guarded) return false;
        st->pso_zherk_mpp_mod_u8                 = unguarded;
        st->pso_zherk_mpp_mod_u8_guarded         = guarded;
        st->pso_zherk_mpp_mod_u8_aligned         = make_pso("z2m_mpp_zherk_mod_u8_aligned");
        st->pso_zherk_mpp_mod_u8_aligned_guarded = make_pso("z2m_mpp_zherk_mod_u8_aligned_guarded");
        return true;
    }
}

/* Lazily compiles specialized absorbed-weight 2M CRT & ZHERK kernels for a single low s in [8, 14]
 * on first call with that s (zero compile-time overhead at ctx_create or for s=15/16/18).
 * Must be called with st->mutex held. */
const Z2mLowSCrtPsos *z_ensure_low_s_crt_psos(ZgemmMetalState *st, int s) {
    if (!st || s < 8 || s > 14) return nullptr;
    Z2mLowSCrtPsos &slot = st->low_s_crt[s - 8];
    if (slot.ep) return &slot;
    @autoreleasepool {
        std::string src;
        const char *dir = st->shader_dir_cached.empty() ? nullptr : st->shader_dir_cached.c_str();
        if (!z_find_zgemm_shader_src(dir, src)) {
            return nullptr;
        }
        id<MTLLibrary> lib = ozaki_mtl::compile(st->dev, src, @{@"OZAKI_Z2M_CRT_LOW_S": @(s)});
        if (!lib) return nullptr;

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            return ozaki_mtl::pipeline(st->dev, lib, name);
        };

        Z2mLowSCrtPsos psos;
        psos.fast_vec2           = make_pso("crt_limb16_z2m_fast_vec2_lows_u2");
        psos.fast_vec2_guarded   = make_pso("crt_limb16_z2m_fast_vec2_lows_guarded_u2");
        psos.ep                  = make_pso("crt_limb16_z2m_epilogue_lows_u2");
        psos.ep_guarded          = make_pso("crt_limb16_z2m_epilogue_lows_guarded_u2");
        psos.ep_pow2             = make_pso("crt_limb16_z2m_ep_pow2_lows_u2");
        psos.ep_pow2_guarded     = make_pso("crt_limb16_z2m_ep_pow2_lows_guarded_u2");
        psos.zherk_upper         = make_pso("crt_limb16_z2m_zherk_upper_lows_u2");
        psos.zherk_upper_guarded = make_pso("crt_limb16_z2m_zherk_upper_lows_guarded_u2");

        if (!psos.fast_vec2 || !psos.fast_vec2_guarded ||
            !psos.ep || !psos.ep_guarded ||
            !psos.ep_pow2 || !psos.ep_pow2_guarded ||
            !psos.zherk_upper || !psos.zherk_upper_guarded) {
            return nullptr;
        }
        slot = psos;
        return &slot;
    }
}

} // namespace ozaki_zgemm_host

using namespace ozaki_zgemm_host;

void ozaki_metal_zgemm_trim_workspace_internal(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return;
    void *raw = ozaki_metal_get_zgemm_state(ctx);
    if (!raw) return;
    const bool trimmed = zgemm_state_trim(raw, false);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (trimmed) ozaki_metal_record_live_z_workspace_for_test(ctx, 0);
#else
    (void)trimmed;
#endif
}
