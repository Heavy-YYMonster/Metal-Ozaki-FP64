#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki_metal.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_shared.h"
#include "ozaki_metal_scaling.h"
#include "ozaki_mxp.h"
#include "ozaki_smirnov.h"
#include "ozaki_zmxp.h"
#include "../ozaki_cpu_threads.h"
#include "../ozaki_scaling.h"

#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <initializer_list>
#include <mutex>
#include <new>
#include <numeric>
#include <string>
#include <strings.h>
#include <unordered_map>
#include <unistd.h>
#include <vector>

static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "Unexpected CRT params struct layout");

struct PanelBuffers {
    id<MTLBuffer> a_f64;
    id<MTLBuffer> a_mod;
    id<MTLBuffer> c_f64;
    id<MTLBuffer> c_raw;
    id<MTLBuffer> c_rem;
};

struct ozaki_metal_ctx {
    ozaki_resource_profile_t resource_profile;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    mutable std::mutex mutex;
    mutable std::mutex budgeted_delegation_mutex;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    mutable std::mutex test_live_ws_mutex;
    uint64_t test_live_real_ws_bytes = 0;
    uint64_t test_live_z_ws_bytes = 0;
    uint64_t test_peak_combined_ws_bytes = 0;
#endif
    int sm;
    int sn;
    int nsg;
    int supports_apple10;
    int int8_lowbit_exact_gt24;
    int max_safe_k_block;
    bool stage_counters_available;
    bool async_in_flight;

    id<MTLComputePipelineState> pso_gemm_raw;
    id<MTLComputePipelineState> pso_gemm_raw_block;
    id<MTLComputePipelineState> pso_gemm_raw_block_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8;
    id<MTLComputePipelineState> pso_gemm_mod_u8_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned_accum;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned_accum_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_lower;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_lower_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_lower_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_lower_aligned_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_upper;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_upper_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_upper_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_syrk_upper_aligned_guarded;
    id<MTLComputePipelineState> pso_gemm_raw_block_64x64;
    id<MTLComputePipelineState> pso_gemm_raw_block_64x64_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_aligned_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_aligned_accum;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_aligned_accum_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_lower;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_lower_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_lower_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_lower_aligned_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_upper;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_upper_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_upper_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_64x64_syrk_upper_aligned_guarded;
    id<MTLComputePipelineState> pso_reduce_i32;
    id<MTLComputePipelineState> pso_encode_a;
    id<MTLComputePipelineState> pso_encode_b;
    id<MTLComputePipelineState> pso_encode_direct_strided;
    id<MTLComputePipelineState> pso_encode_trans_strided;
    id<MTLComputePipelineState> pso_encode_direct_vec4;
    id<MTLComputePipelineState> pso_encode_direct_vec4_guarded;
    id<MTLComputePipelineState> pso_encode_trans_vec4;
    id<MTLComputePipelineState> pso_encode_trans_vec4_128;
    id<MTLComputePipelineState> pso_encode_trans_vec4_128_guarded;
    id<MTLComputePipelineState> pso_encode_trans_vec4_128_kchunk;
    id<MTLComputePipelineState> pso_fused_scale_encode_direct;
    id<MTLComputePipelineState> pso_fused_scale_encode_direct_128;
    id<MTLLibrary> lib_crt;
    mutable id<MTLLibrary> lib_crt_high_s;
    mutable bool lib_crt_high_s_checked;
    id<MTLComputePipelineState> pso_crt_limb16;
    id<MTLComputePipelineState> pso_crt_limb16_fast;
    id<MTLComputePipelineState> pso_crt_limb16_fast_guarded;
    id<MTLComputePipelineState> pso_crt_limb16_fast_vec2;
    id<MTLComputePipelineState> pso_crt_limb16_fast_vec2_guarded;
    id<MTLComputePipelineState> pso_crt_limb16_const_vec4;
    id<MTLComputePipelineState> pso_crt_limb16_const_vec4_guarded;
    static constexpr int kLowSConstCrtSlots = 10; /* s in {8,9,10,11,12, 14..18} in lib_crt */
    static constexpr int kConstCrtSlots = 16;     /* lazy s in {8,9,10,11,12, 14..24}; 10..15 in lib_crt_high_s */
    static constexpr int kHighSVec2Slots = 6;     /* lazy vec2 s in {19..24} in lib_crt_high_s */
    mutable id<MTLComputePipelineState> pso_crt_const_vec4[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_guarded[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec2_high_s[kHighSVec2Slots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec2_high_s_guarded[kHighSVec2Slots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_pow2[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_pow2_guarded[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_pow2_upper[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_pow2_upper_guarded[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_guarded[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_upper[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_vec4_ep_upper_guarded[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_colmajor_ep_pow2[kConstCrtSlots];
    mutable id<MTLComputePipelineState> pso_crt_const_colmajor_ep_pow2_guarded[kConstCrtSlots];
    mutable bool crt_const_vec4_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_grd_checked[kConstCrtSlots];
    mutable bool crt_const_vec2_high_s_checked[kHighSVec2Slots];
    mutable bool crt_const_vec2_high_s_grd_checked[kHighSVec2Slots];
    mutable bool crt_const_vec4_ep_pow2_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_pow2_grd_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_pow2_upper_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_pow2_upper_grd_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_grd_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_upper_checked[kConstCrtSlots];
    mutable bool crt_const_vec4_ep_upper_grd_checked[kConstCrtSlots];
    mutable bool crt_const_colmajor_ep_pow2_checked[kConstCrtSlots];
    mutable bool crt_const_colmajor_ep_pow2_grd_checked[kConstCrtSlots];
    id<MTLComputePipelineState> pso_crt_mod96;
    id<MTLComputePipelineState> pso_crt_mod128;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_guarded;
    id<MTLComputePipelineState> pso_crt_mod96_epilogue;
    id<MTLComputePipelineState> pso_crt_mod128_epilogue;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_lower;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_lower_guarded;
    id<MTLComputePipelineState> pso_crt_mod96_epilogue_lower;
    id<MTLComputePipelineState> pso_crt_mod128_epilogue_lower;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_upper;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_upper_guarded;
    id<MTLComputePipelineState> pso_crt_mod96_epilogue_upper;
    id<MTLComputePipelineState> pso_crt_mod128_epilogue_upper;
    id<MTLComputePipelineState> pso_check_finite_lower;
    id<MTLComputePipelineState> pso_check_finite_vec4;
    id<MTLComputePipelineState> pso_check_finite_upper_vec4;
    id<MTLComputePipelineState> pso_laswp;
    bool laswp_pipeline_checked;
    std::vector<uint16_t> laswp_permutation;
    id<MTLBuffer> buf_laswp_offsets;
    id<MTLBuffer> buf_laswp_rows;

    /* A, C, and remainders are private to a slot. The remaining buffers are
     * shared and read-only once the panel command buffers are submitted. */
    PanelBuffers panels[2];
    ozaki_metal_scaling *scaling;
    id<MTLBuffer> buf_scale_A;
    id<MTLBuffer> buf_B_f64;
    id<MTLBuffer> buf_C_f64;
    id<MTLBuffer> buf_mu;
    id<MTLBuffer> buf_nu;
    id<MTLBuffer> buf_B_mod;
    id<MTLBuffer> buf_moduli;
    id<MTLBuffer> buf_dummy_zero_f64;
    id<MTLBuffer> buf_dummy_nu;
    // Required binding for tracked CRT epilogues, allocated for the context lifetime.
    id<MTLBuffer> buf_crt_out_nonfinite;
    std::vector<double> cpu_scale_sum_scratch;
    std::vector<double> cpu_scale_max_scratch;
    mutable std::string last_gemm_pso_name;
    std::string shader_dir;
    struct BatchedProdState {
        bool lib_checked = false;
        id<MTLLibrary> lib = nil;
        int tile_sm = 32;
        int tile_sn = 32;
        int tile_nsg = 1;
        id<MTLComputePipelineState> pso_scale_direct = nil;
        id<MTLComputePipelineState> pso_scale_direct_simd = nil;
        id<MTLComputePipelineState> pso_scale_trans = nil;
        id<MTLComputePipelineState> pso_scale_trans_128 = nil;
        id<MTLComputePipelineState> pso_check_finite = nil;
        id<MTLComputePipelineState> pso_fused_se_direct_simd = nil;
        id<MTLComputePipelineState> pso_fused_se_trans_128 = nil;
        id<MTLComputePipelineState> pso_fused_se_trans_multi = nil;
        id<MTLComputePipelineState> pso_encode_direct = nil;
        id<MTLComputePipelineState> pso_encode_trans = nil;
        id<MTLComputePipelineState> pso_encode_trans_64 = nil;
        id<MTLComputePipelineState> pso_gemm_aligned = nil;
        id<MTLComputePipelineState> pso_gemm_general = nil;
        id<MTLComputePipelineState> pso_gemm_aligned_32 = nil;
        id<MTLComputePipelineState> pso_gemm_general_32 = nil;
        static constexpr int kBatchedCrtSlots = 10; /* batched_prod supports s in {8..12, 14..18} */
        id<MTLComputePipelineState> pso_crt_vec4[kBatchedCrtSlots] = {};
        id<MTLComputePipelineState> pso_crt_ep[kBatchedCrtSlots] = {};
        bool crt_vec4_checked[kBatchedCrtSlots] = {};
        bool crt_ep_checked[kBatchedCrtSlots] = {};
        id<MTLBuffer> ws_mu = nil;
        id<MTLBuffer> ws_nu = nil;
        id<MTLBuffer> ws_a_planes = nil;
        id<MTLBuffer> ws_b_planes = nil;
        id<MTLBuffer> ws_c_rem = nil;
        id<MTLBuffer> ws_stage_a = nil;
        id<MTLBuffer> ws_stage_b = nil;
        id<MTLBuffer> ws_stage_c = nil;
        id<MTLBuffer> ws_status = nil;
    };
    BatchedProdState batched;
    void *zgemm_state = nullptr;
    void (*zgemm_state_destroy)(void *) = nullptr;
    bool (*zgemm_state_trim)(void *, bool) = nullptr;
    OzakiAsyncWorker *solver_worker = nullptr;

    // Intrusive membership needs no allocation when the pressure callback visits contexts.
    ozaki_metal_ctx_t *pressure_next = nullptr;
    uint64_t pressure_visit = 0;
    bool pressure_pending = false;
    bool pressure_pinned = false;
};

/* Serialize registration with the final sweep. A new context is not available
 * to its caller until any previous generation's caches have been released. */
static std::mutex g_metal_ctx_lifetime_mutex;
static std::atomic<size_t> g_live_metal_ctxs{0};

static bool trim_context_workspace(ozaki_metal_ctx_t *ctx, bool opportunistic);

// Context owners may run their process-exit destructors after the monitor.
static std::atomic<bool> g_pressure_monitor_shutdown{false};

class MetalPressureMonitor {
public:
    MetalPressureMonitor() {
        auto qos = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        queue_ = dispatch_queue_create("org.ozaki.metal.memory-pressure", qos);
        stopped_ = dispatch_semaphore_create(0);
        if (!queue_ || !stopped_) return;
        pressure_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, queue_);
        retry_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
        if (pressure_) configure(pressure_, [](void *opaque) {
            auto &monitor = *static_cast<MetalPressureMonitor *>(opaque);
            monitor.deliver(dispatch_source_get_data(monitor.pressure_));
        });
        if (retry_) {
            configure(retry_, [](void *opaque) {
                static_cast<MetalPressureMonitor *>(opaque)->trim_pending();
            });
            dispatch_source_set_timer(retry_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
            dispatch_activate(retry_);
        }
        if (pressure_) dispatch_activate(pressure_);
    }

    ~MetalPressureMonitor() {
        shutting_down_.store(true, std::memory_order_release);
        if (pressure_) dispatch_source_cancel(pressure_);
        if (retry_) dispatch_source_cancel(retry_);
        // A cancellation handler runs only after the corresponding event handler returns.
        if (pressure_) dispatch_semaphore_wait(stopped_, DISPATCH_TIME_FOREVER);
        if (retry_) dispatch_semaphore_wait(stopped_, DISPATCH_TIME_FOREVER);
        g_pressure_monitor_shutdown.store(true, std::memory_order_release);
    }

    void attach(ozaki_metal_ctx_t *ctx) {
        std::lock_guard<std::mutex> lock(mutex_);
        ctx->pressure_next = head_;
        head_ = ctx;
    }

    void detach(ozaki_metal_ctx_t *ctx) {
        std::unique_lock<std::mutex> lock(mutex_);
        auto **link = &head_;
        while (*link && *link != ctx) link = &(*link)->pressure_next;
        if (*link) *link = ctx->pressure_next;
        unpinned_.wait(lock, [&] { return !ctx->pressure_pinned; });
    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
    int simulate(bool critical) {
        if (!queue_) return -1;
        __block int eligible = 0;
        dispatch_sync(queue_, ^{
            eligible = deliver(critical ? DISPATCH_MEMORYPRESSURE_CRITICAL : DISPATCH_MEMORYPRESSURE_WARN);
        });
        return eligible;
    }
#endif

private:
    void configure(dispatch_source_t source, dispatch_function_t handler) {
        dispatch_set_context(source, this);
        dispatch_source_set_event_handler_f(source, handler);
        const auto stopped = stopped_;
        dispatch_source_set_cancel_handler(source, ^{ dispatch_semaphore_signal(stopped); });
    }

    int deliver(unsigned long flags) {
        if (shutting_down_.load(std::memory_order_acquire)) return 0;
        const bool critical = flags & DISPATCH_MEMORYPRESSURE_CRITICAL;
        if (!critical && !(flags & DISPATCH_MEMORYPRESSURE_WARN)) return 0;
        int eligible = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto *ctx = head_; ctx; ctx = ctx->pressure_next) {
                if (critical || ozaki_metal_resource_profile(ctx) != OZAKI_RESOURCE_PROFILE_PERFORMANCE) {
                    ctx->pressure_pending = true;
                    ++eligible;
                }
            }
        }
        if (!eligible) return 0;

        @autoreleasepool {
            // These process-shared idle pools have no context lifetime dependency.
            ozaki_mxp_trim_workspace(nullptr);
            ozaki_zmxp_trim_workspace(nullptr);
            ozaki_zsolver_trim_workspace();
            fastmm_pending_ = true;
            trim_pending();
        }
        return eligible;
    }

    void trim_pending() {
        if (shutting_down_.load(std::memory_order_acquire)) return;
        if (fastmm_pending_) {
            @autoreleasepool {
                fastmm_pending_ = !ozaki_smirnov_trim_all_idle_workspaces();
            }
        }
        const uint64_t visit = ++visit_;
        bool retry = fastmm_pending_;
        for (;;) {
            ozaki_metal_ctx_t *ctx = nullptr;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto *candidate = head_; candidate; candidate = candidate->pressure_next) {
                    if (candidate->pressure_pending && candidate->pressure_visit != visit) {
                        ctx = candidate;
                        ctx->pressure_pinned = true;
                        ctx->pressure_visit = visit;
                        break;
                    }
                }
            }
            if (!ctx) break;

            // Never hold the registry lock while entering the context or a backend's trim callback.
            const bool trimmed = trim_context_workspace(ctx, true);
            retry |= !trimmed;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ctx->pressure_pending = !trimmed;
                ctx->pressure_pinned = false;
                unpinned_.notify_all();
            }
        }
        if (retry_ && !shutting_down_.load(std::memory_order_acquire)) {
            auto start = retry ? dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC) : DISPATCH_TIME_FOREVER;
            dispatch_source_set_timer(retry_, start, DISPATCH_TIME_FOREVER, 10 * NSEC_PER_MSEC);
        }
    }

    std::atomic<bool> shutting_down_{false};
    dispatch_queue_t queue_ = nullptr;
    dispatch_semaphore_t stopped_ = nullptr;
    dispatch_source_t pressure_ = nullptr;
    dispatch_source_t retry_ = nullptr;
    std::mutex mutex_;
    std::condition_variable unpinned_;
    ozaki_metal_ctx_t *head_ = nullptr;
    uint64_t visit_ = 0; // Only accessed from queue_.
    bool fastmm_pending_ = false;
};

static MetalPressureMonitor &metal_pressure_monitor() {
    static MetalPressureMonitor monitor;
    return monitor;
}

static bool all_finite(const double *ptr, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

static bool load_and_preprocess_metal(
    const std::string &shader_dir,
    const char *filename,
    const std::string &shared_hdr_src,
    std::string &out_src,
    std::string &err) {
    std::string path = shader_dir + "/" + filename;
    if (!ozaki_mtl_read_file_str(path, out_src)) {
        err = "Cannot read Metal shader file: " + path;
        return false;
    }
    const std::string inc = "#include \"ozaki_metal_shared.h\"";
    size_t pos = out_src.find(inc);
    if (pos != std::string::npos) {
        out_src.replace(pos, inc.size(), shared_hdr_src);
    }
    return true;
}

static id<MTLLibrary> compile_lib_from_src(
    id<MTLDevice> dev,
    const std::string &src,
    NSDictionary<NSString *, NSObject *> *macros,
    std::string &err) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    opts.mathMode = MTLMathModeSafe;
    if (macros) {
        opts.preprocessorMacros = macros;
    }
    NSError *ns_err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&ns_err];
    if (!lib) {
        err = ns_err ? ns_err.localizedDescription.UTF8String : "Metal library compile failed";
        return nil;
    }
    return lib;
}

#ifdef OZAKI_PHASE56_ABLATIONS
static std::atomic<uint64_t> laswp_calls{0};
static std::atomic<uint64_t> laswp_ns{0};

#ifdef OZAKI_ENABLE_TEST_HOOKS
uint64_t ozaki_metal_laswp_count_for_test(void) {
    return laswp_calls.load(std::memory_order_relaxed);
}
uint64_t ozaki_metal_laswp_ns_for_test(void) {
    return laswp_ns.load(std::memory_order_relaxed);
}
#endif
#endif

int ozaki_metal_laswp_buffer(
    ozaki_metal_ctx_t *ctx, id<MTLBuffer> buf, int rows, int ld,
    int col_begin, int gap_begin, int gap_end, int col_end,
    int k1, int k2, const int *ipiv) {
    constexpr int max_pivots = 4096; /* Supports nb up to 4096 via shared buffer fallback when >4KB. */
    if (!ctx || !ctx->supports_apple10 || !buf || buf.device != ctx->dev ||
        buf.storageMode != MTLStorageModeShared || !ipiv || rows < 0 ||
        rows > UINT16_MAX + 1 || ld < rows || k1 < 0 || k2 < k1 || k2 > rows ||
        k2 - k1 > max_pivots || col_begin < 0 || gap_begin < col_begin ||
        gap_end < gap_begin || col_end < gap_end) {
        return OZAKI_METAL_LASWP_UNTOUCHED;
    }
    const int columns = (gap_begin - col_begin) + (col_end - gap_end);
    if (columns == 0 || k1 == k2) return 0;
    const uint64_t end = static_cast<uint64_t>(col_end - 1) * ld + rows;
    if (end > buf.length / sizeof(double)) return OZAKI_METAL_LASWP_UNTOUCHED;
    for (int i = k1; i < k2; ++i) {
        if (ipiv[i] < 0 || ipiv[i] >= rows) return OZAKI_METAL_LASWP_UNTOUCHED;
    }

    std::unique_lock<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return OZAKI_METAL_LASWP_UNTOUCHED;
#ifdef OZAKI_PHASE56_ABLATIONS
    const uint64_t start_ns = ozaki_mtl_now_ns();
#endif
    @autoreleasepool {
        if (!ctx->laswp_pipeline_checked) {
            ctx->laswp_pipeline_checked = true;
            std::string source, err;
            if (load_and_preprocess_metal(ctx->shader_dir, "ozaki_laswp.metal", {}, source, err)) {
                id<MTLLibrary> lib = compile_lib_from_src(ctx->dev, source, nil, err);
                id<MTLFunction> fn = [lib newFunctionWithName:@"ozaki_laswp"];
                if (fn) ctx->pso_laswp = [ctx->dev newComputePipelineStateWithFunction:fn error:nullptr];
            }
        }
        id<MTLComputePipelineState> pso = ctx->pso_laswp;
        if (!pso || pso.maxTotalThreadsPerThreadgroup < 128) return OZAKI_METAL_LASWP_UNTOUCHED;

        auto &perm = ctx->laswp_permutation;
        try {
            perm.resize(rows);
        } catch (const std::bad_alloc &) {
            return OZAKI_METAL_LASWP_UNTOUCHED;
        }
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = k1; i < k2; ++i) std::swap(perm[i], perm[ipiv[i]]);

        std::vector<uint16_t> cycle_rows;
        std::vector<uint16_t> offsets;
        try {
            cycle_rows.resize(static_cast<size_t>(k2 - k1) * 2u);
            offsets.resize(static_cast<size_t>(k2 - k1) + 1u);
        } catch (const std::bad_alloc &) {
            return OZAKI_METAL_LASWP_UNTOUCHED;
        }
        unsigned ncycles = 0, nmoved = 0;
        offsets[0] = 0;
        for (int i = 0; i < rows; ++i) {
            if (perm[i] == i) continue;
            int row = i;
            do {
                cycle_rows[nmoved++] = static_cast<uint16_t>(row);
                const int next = perm[row];
                perm[row] = static_cast<uint16_t>(row);
                row = next;
            } while (row != i);
            offsets[++ncycles] = static_cast<uint16_t>(nmoved);
        }
        if (ncycles == 0) return 0;

        const size_t offsets_bytes = static_cast<size_t>(ncycles + 1u) * sizeof(uint16_t);
        const size_t rows_bytes = static_cast<size_t>(nmoved) * sizeof(uint16_t);
        const bool use_buf_offsets = (offsets_bytes > 4096u);
        const bool use_buf_rows = (rows_bytes > 4096u);
        if (use_buf_offsets) {
            if (!ozaki_mtl_ensure_shared_buf(ctx->dev, ctx->buf_laswp_offsets, offsets_bytes)) {
                return OZAKI_METAL_LASWP_UNTOUCHED;
            }
            memcpy(ctx->buf_laswp_offsets.contents, offsets.data(), offsets_bytes);
        }
        if (use_buf_rows) {
            if (!ozaki_mtl_ensure_shared_buf(ctx->dev, ctx->buf_laswp_rows, rows_bytes)) {
                return OZAKI_METAL_LASWP_UNTOUCHED;
            }
            memcpy(ctx->buf_laswp_rows.contents, cycle_rows.data(), rows_bytes);
        }

        struct {
            uint32_t ld, first_col, first_col_count, second_col, column_count, cycle_count;
        } params = {static_cast<uint32_t>(ld), static_cast<uint32_t>(col_begin),
                    static_cast<uint32_t>(gap_begin - col_begin), static_cast<uint32_t>(gap_end),
                    static_cast<uint32_t>(columns), ncycles};
        static_assert(sizeof(params) == 24, "Unexpected LASWP parameter layout");
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return OZAKI_METAL_LASWP_UNTOUCHED;
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        if (use_buf_offsets) {
            [enc setBuffer:ctx->buf_laswp_offsets offset:0 atIndex:1];
        } else {
            [enc setBytes:offsets.data() length:offsets_bytes atIndex:1];
        }
        if (use_buf_rows) {
            [enc setBuffer:ctx->buf_laswp_rows offset:0 atIndex:2];
        } else {
            [enc setBytes:cycle_rows.data() length:rows_bytes atIndex:2];
        }
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(ncycles, columns, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;
#ifdef OZAKI_PHASE56_ABLATIONS
        laswp_calls.fetch_add(1, std::memory_order_relaxed);
        laswp_ns.fetch_add(ozaki_mtl_now_ns() - start_ns, std::memory_order_relaxed);
#endif
        return 0;
    }
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_laswp_for_test(
    ozaki_metal_ctx_t *ctx, void *buf, int rows, int ld,
    int col_begin, int gap_begin, int gap_end, int col_end,
    int k1, int k2, const int *ipiv) {
    return ozaki_metal_laswp_buffer(ctx, (__bridge id<MTLBuffer>)buf, rows, ld,
                                  col_begin, gap_begin, gap_end, col_end, k1, k2, ipiv);
}
#endif

struct ActiveTile {
    int sm;
    int sn;
    int nsg;
    id<MTLComputePipelineState> pso_raw_block;
    id<MTLComputePipelineState> pso_raw_block_aligned;
    id<MTLComputePipelineState> pso_mod_u8;
    id<MTLComputePipelineState> pso_mod_u8_guarded;
    id<MTLComputePipelineState> pso_mod_u8_aligned;
    id<MTLComputePipelineState> pso_mod_u8_aligned_guarded;
    id<MTLComputePipelineState> pso_mod_u8_aligned_accum;
    id<MTLComputePipelineState> pso_mod_u8_aligned_accum_guarded;
    id<MTLComputePipelineState> pso_mod_u8_syrk_lower;
    id<MTLComputePipelineState> pso_mod_u8_syrk_lower_guarded;
    id<MTLComputePipelineState> pso_mod_u8_syrk_lower_aligned;
    id<MTLComputePipelineState> pso_mod_u8_syrk_lower_aligned_guarded;
    id<MTLComputePipelineState> pso_mod_u8_syrk_upper;
    id<MTLComputePipelineState> pso_mod_u8_syrk_upper_guarded;
    id<MTLComputePipelineState> pso_mod_u8_syrk_upper_aligned;
    id<MTLComputePipelineState> pso_mod_u8_syrk_upper_aligned_guarded;
};

static ActiveTile default_tile(const ozaki_metal_ctx_t *ctx) {
    return {
        ctx->sm, ctx->sn, ctx->nsg,
        ctx->pso_gemm_raw_block,
        ctx->pso_gemm_raw_block_aligned,
        ctx->pso_gemm_mod_u8,
        ctx->pso_gemm_mod_u8_guarded,
        ctx->pso_gemm_mod_u8_aligned,
        ctx->pso_gemm_mod_u8_aligned_guarded,
        ctx->pso_gemm_mod_u8_aligned_accum,
        ctx->pso_gemm_mod_u8_aligned_accum_guarded,
        ctx->pso_gemm_mod_u8_syrk_lower,
        ctx->pso_gemm_mod_u8_syrk_lower_guarded,
        ctx->pso_gemm_mod_u8_syrk_lower_aligned,
        ctx->pso_gemm_mod_u8_syrk_lower_aligned_guarded,
        ctx->pso_gemm_mod_u8_syrk_upper,
        ctx->pso_gemm_mod_u8_syrk_upper_guarded,
        ctx->pso_gemm_mod_u8_syrk_upper_aligned,
        ctx->pso_gemm_mod_u8_syrk_upper_aligned_guarded
    };
}

static ActiveTile select_gemm_tile(const ozaki_metal_ctx_t *ctx, int panel_rows, int N) {
    (void)panel_rows;
    (void)N;
    if (ctx && ctx->pso_gemm_mod_u8_64x64 && ctx->pso_gemm_raw_block_64x64) {
        return {
            64, 64, 2,
            ctx->pso_gemm_raw_block_64x64,
            ctx->pso_gemm_raw_block_64x64_aligned,
            ctx->pso_gemm_mod_u8_64x64,
            ctx->pso_gemm_mod_u8_64x64_guarded,
            ctx->pso_gemm_mod_u8_64x64_aligned,
            ctx->pso_gemm_mod_u8_64x64_aligned_guarded,
            ctx->pso_gemm_mod_u8_64x64_aligned_accum,
            ctx->pso_gemm_mod_u8_64x64_aligned_accum_guarded,
            ctx->pso_gemm_mod_u8_64x64_syrk_lower,
            ctx->pso_gemm_mod_u8_64x64_syrk_lower_guarded,
            ctx->pso_gemm_mod_u8_64x64_syrk_lower_aligned,
            ctx->pso_gemm_mod_u8_64x64_syrk_lower_aligned_guarded,
            ctx->pso_gemm_mod_u8_64x64_syrk_upper,
            ctx->pso_gemm_mod_u8_64x64_syrk_upper_guarded,
            ctx->pso_gemm_mod_u8_64x64_syrk_upper_aligned,
            ctx->pso_gemm_mod_u8_64x64_syrk_upper_aligned_guarded
        };
    }
    return default_tile(ctx);
}

static bool encode_gemm_dispatch(
    id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso, int sm, int sn, int nsg, int batch,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, id<MTLBuffer> moduli,
    const ozaki_mtl_gemm_params_t &p, id<MTLBuffer> status_flag = nil,
    bool compact_tri = false) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    NSUInteger sgw = pso.threadExecutionWidth;
    [enc setComputePipelineState:pso];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:c offset:0 atIndex:2];
    if (moduli) [enc setBuffer:moduli offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:moduli ? 4 : 3];
    if (status_flag && moduli) [enc setBuffer:status_flag offset:0 atIndex:5];
    if (compact_tri) {
        const NSUInteger T = (NSUInteger)(p.N_pad / sn);
        const NSUInteger num_tri = (T * (T + 1u)) >> 1;
        [enc dispatchThreadgroups:MTLSizeMake(num_tri, 1, (NSUInteger)batch)
            threadsPerThreadgroup:MTLSizeMake(sgw * (NSUInteger)nsg, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(p.N_pad / sn, p.M_pad / sm, batch)
            threadsPerThreadgroup:MTLSizeMake(sgw * (NSUInteger)nsg, 1, 1)];
    }
    [enc endEncoding];
    return true;
}

bool ozaki_metal_encode_raw_k_block(
    id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso, int sm, int sn, int nsg, int batch,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, const ozaki_mtl_gemm_params_t &p) {
    return encode_gemm_dispatch(cb, pso, sm, sn, nsg, batch, a, b, c, nil, p);
}

static bool encode_safe_k_blocks(
    const ozaki_metal_ctx_t *ctx, const ActiveTile &tile, id<MTLCommandBuffer> cb, int batch, int kb,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, id<MTLBuffer> moduli,
    ozaki_mtl_gemm_params_t p, id<MTLBuffer> raw_scratch = nil, id<MTLBuffer> status_flag = nil,
    bool record_pso = true, bool initial_accumulate = false) {
    const bool fused_mod = moduli && !raw_scratch;
    if (status_flag && (!fused_mod || !tile.pso_mod_u8_guarded)) return false;
    const bool aligned_single_k =
        (p.M == p.M_pad) && (p.N == p.N_pad) && (p.K_pad <= kb);
    id<MTLComputePipelineState> pso = nil;
    const char *pso_name = "";
    if (fused_mod) {
        if (aligned_single_k && !initial_accumulate &&
            (status_flag ? tile.pso_mod_u8_aligned_guarded : tile.pso_mod_u8_aligned)) {
            pso = status_flag ? tile.pso_mod_u8_aligned_guarded : tile.pso_mod_u8_aligned;
            pso_name = status_flag ? "mpp_int8_gemm_mod_u8_aligned_guarded"
                                   : "mpp_int8_gemm_mod_u8_aligned";
        } else if (aligned_single_k && initial_accumulate &&
                   (status_flag ? tile.pso_mod_u8_aligned_accum_guarded
                                : tile.pso_mod_u8_aligned_accum)) {
            pso = status_flag ? tile.pso_mod_u8_aligned_accum_guarded
                              : tile.pso_mod_u8_aligned_accum;
            pso_name = status_flag ? "mpp_int8_gemm_mod_u8_aligned_accum_guarded"
                                   : "mpp_int8_gemm_mod_u8_aligned_accum";
        } else {
            pso = status_flag ? tile.pso_mod_u8_guarded : tile.pso_mod_u8;
            pso_name = status_flag ? "mpp_int8_gemm_mod_u8_guarded"
                                   : "mpp_int8_gemm_mod_u8";
        }
    } else {
        if (aligned_single_k && !initial_accumulate && tile.pso_raw_block_aligned) {
            pso = tile.pso_raw_block_aligned;
            pso_name = "mpp_int8_gemm_raw_block_aligned";
        } else {
            pso = tile.pso_raw_block;
            pso_name = "mpp_int8_gemm_raw_block";
        }
    }
    id<MTLBuffer> gemm_output = raw_scratch ?: c;
    for (int k0 = 0; k0 < p.K_pad; k0 += p.k_len) {
        p.k_offset = k0;
        p.k_len = std::min(kb, p.K_pad - k0);
        p.accumulate_rem = (initial_accumulate || (k0 != 0)) ? 1 : 0;
        if (!encode_gemm_dispatch(cb, pso, tile.sm, tile.sn, tile.nsg, batch, a, b,
                                  gemm_output, fused_mod ? moduli : nil, p,
                                  fused_mod ? status_flag : nil)) {
            return false;
        }
        if (raw_scratch) {
            if (!ctx->pso_reduce_i32 || ctx->pso_reduce_i32.maxTotalThreadsPerThreadgroup < 256) {
                return false;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return false;
            [enc setComputePipelineState:ctx->pso_reduce_i32];
            [enc setBuffer:raw_scratch offset:0 atIndex:0];
            [enc setBuffer:c offset:0 atIndex:1];
            [enc setBuffer:moduli offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(p.N, p.M, batch)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
    }
    if (record_pso && ctx) {
        ctx->last_gemm_pso_name = pso_name;
    }
    return true;
}

static bool ensure_dummy_scale_bufs(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev) return false;
    if (!ctx->buf_dummy_zero_f64) {
        ctx->buf_dummy_zero_f64 = [ctx->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!ctx->buf_dummy_zero_f64) return false;
        memset(ctx->buf_dummy_zero_f64.contents, 0, 256);
    }
    if (!ctx->buf_dummy_nu) {
        ctx->buf_dummy_nu = [ctx->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!ctx->buf_dummy_nu) return false;
        memset(ctx->buf_dummy_nu.contents, 0, 256);
    }
    return true;
}

static bool encode_safe_k_blocks_syrk_tri(
    const ozaki_metal_ctx_t *ctx, const ActiveTile &tile, id<MTLCommandBuffer> cb, int batch, int kb,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, id<MTLBuffer> moduli,
    ozaki_mtl_gemm_params_t p, bool upper, id<MTLBuffer> status_flag = nil, bool record_pso = true) {
    if (!moduli) return false;
    id<MTLComputePipelineState> pso_base = upper ? tile.pso_mod_u8_syrk_upper : tile.pso_mod_u8_syrk_lower;
    id<MTLComputePipelineState> pso_grd = upper ? tile.pso_mod_u8_syrk_upper_guarded : tile.pso_mod_u8_syrk_lower_guarded;
    id<MTLComputePipelineState> pso_aln = upper ? tile.pso_mod_u8_syrk_upper_aligned : tile.pso_mod_u8_syrk_lower_aligned;
    id<MTLComputePipelineState> pso_agrd = upper ? tile.pso_mod_u8_syrk_upper_aligned_guarded : tile.pso_mod_u8_syrk_lower_aligned_guarded;
    if (status_flag && !pso_grd) return false;
    const bool aligned_single_k =
        (p.M == p.M_pad) && (p.N == p.N_pad) && (p.K_pad <= kb);
    id<MTLComputePipelineState> pso = nil;
    const char *pso_name = "";
    if (aligned_single_k && (status_flag ? pso_agrd : pso_aln)) {
        pso = status_flag ? pso_agrd : pso_aln;
        pso_name = upper
            ? (status_flag ? "mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded"
                           : "mpp_int8_gemm_mod_u8_syrk_upper_aligned")
            : (status_flag ? "mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded"
                           : "mpp_int8_gemm_mod_u8_syrk_lower_aligned");
    } else {
        pso = status_flag ? pso_grd : pso_base;
        pso_name = upper
            ? (status_flag ? "mpp_int8_gemm_mod_u8_syrk_upper_guarded"
                           : "mpp_int8_gemm_mod_u8_syrk_upper")
            : (status_flag ? "mpp_int8_gemm_mod_u8_syrk_lower_guarded"
                           : "mpp_int8_gemm_mod_u8_syrk_lower");
    }
    if (!pso) return false;
    /* Keep 2D grid + vertical column-band swizzle_tile_xy (exact hardware scheduling
     * that hits 2.67+ TF at N=15360 K=1280; empty half TGs exit in ~1ns). */
    const bool compact_tri = false;
    p.pad_swizzle = 0;
    for (int k0 = 0; k0 < p.K_pad; k0 += p.k_len) {
        p.k_offset = k0;
        p.k_len = std::min(kb, p.K_pad - k0);
        p.accumulate_rem = k0 != 0;
        if (!encode_gemm_dispatch(cb, pso, tile.sm, tile.sn, tile.nsg, batch, a, b,
                                  c, moduli, p, status_flag, compact_tri)) {
            return false;
        }
    }
    if (record_pso && ctx) {
        ctx->last_gemm_pso_name = pso_name;
    }
    return true;
}

static int probe_int8_lowbit_exact_gt24(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev || !ctx->queue || !ctx->pso_gemm_raw) {
        return 0;
    }
    const int M = ctx->sm;
    const int N = ctx->sn;
    const int K = 2048;

    id<MTLBuffer> bufA = [ctx->dev newBufferWithLength:(size_t)M * (size_t)K options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [ctx->dev newBufferWithLength:(size_t)N * (size_t)K options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [ctx->dev newBufferWithLength:(size_t)M * (size_t)N * sizeof(int32_t) options:MTLResourceStorageModeShared];
    if (!bufA || !bufB || !bufC) {
        return 0;
    }

    int8_t *pA = (int8_t *)bufA.contents;
    int8_t *pB = (int8_t *)bufB.contents;
    int32_t *pC = (int32_t *)bufC.contents;
    memset(pC, 0, (size_t)M * (size_t)N * sizeof(int32_t));

    for (int i = 0; i < M; i++) {
        int8_t *arow = &pA[(size_t)i * (size_t)K];
        if ((i & 1) == 0) {
            for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
            arow[1024] = (int8_t)(((i >> 1) & 7) + 1);
            for (int k = 1025; k < K; k++) arow[k] = (int8_t)-128;
        } else {
            for (int k = 0; k < K; k++) arow[k] = (int8_t)-127;
        }
    }

    for (int j = 0; j < N; j++) {
        int8_t *bcol = &pB[(size_t)j * (size_t)K];
        int pat = j & 3;
        if (pat == 0) {
            /* k=0..1023: -128*-128 (=2^24), k=1024: +1 (or row+1), rest: 0 */
            for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
            bcol[1024] = (int8_t)1;
            for (int k = 1025; k < K; k++) bcol[k] = (int8_t)0;
        } else if (pat == 1) {
            /* Exceeds 2^24 at k=1024, then cancels below 2^24 via -128*127 */
            for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
            bcol[1024] = (int8_t)1;
            for (int k = 1025; k < K; k++) bcol[k] = (int8_t)127;
        } else if (pat == 2) {
            /* Non-power-of-two accumulation (-127*127 * 2048 for odd rows) */
            for (int k = 0; k < K; k++) bcol[k] = (int8_t)127;
        } else {
            /* All -127 except k=1024 low bit perturbation */
            for (int k = 0; k < K; k++) bcol[k] = (int8_t)-127;
            bcol[1024] = (int8_t)1;
        }
    }

    ozaki_mtl_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M; gp.N_pad = N; gp.K_pad = K;
    gp.k_offset = 0; gp.k_len = K; gp.accumulate_rem = 0;

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (!cb || !encode_gemm_dispatch(cb, ctx->pso_gemm_raw, ctx->sm, ctx->sn, ctx->nsg,
                                    1, bufA, bufB, bufC, nil, gp)) return 0;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return 0;
    }

    for (int i = 0; i < M; i++) {
        const int8_t *arow = &pA[(size_t)i * (size_t)K];
        for (int j = 0; j < N; j++) {
            const int8_t *bcol = &pB[(size_t)j * (size_t)K];
            int64_t exact = 0;
            for (int k = 0; k < K; k++) {
                exact += (int64_t)arow[k] * (int64_t)bcol[k];
            }
            if ((int64_t)pC[(size_t)i * (size_t)N + (size_t)j] != exact) {
                return 0;
            }
        }
    }
    return 1;
}

static int8_t probe_kb_operand_value(bool is_a, int plane, int row, int lane) {
    if (is_a && row == 0) return (int8_t)-128;
    if (!is_a && row == 0) return (int8_t)-128;
    if (!is_a && row == 1) return (int8_t)127;
    uint32_t bits = (uint32_t)((is_a ? 7 : 43) + plane * 11 + row * 89 + lane * 23);
    bits = ((bits * 0x9e3779b9u) ^ (bits >> 2)) >> 17;
    return (int8_t)((int)(bits % 256u) - 128);
}

static void probe_kb_init_operand(
    int8_t *buf, int batch, int rows, int rows_pad, int k, int k_pad, bool is_a) {
    static constexpr int kPeriod = 8;
    memset(buf, 0, (size_t)batch * (size_t)rows_pad * (size_t)k_pad);
    for (int plane = 0; plane < batch; ++plane) {
        for (int row = 0; row < rows; ++row) {
            int8_t *dst = buf + ((size_t)plane * (size_t)rows_pad + (size_t)row) * (size_t)k_pad;
            int8_t pat[kPeriod];
            for (int lane = 0; lane < kPeriod; ++lane) {
                pat[lane] = probe_kb_operand_value(is_a, plane, row, lane);
            }
            uint64_t pat64 = 0;
            memcpy(&pat64, pat, sizeof(pat64));
            const int full_words = k / kPeriod;
            for (int w = 0; w < full_words; ++w) {
                memcpy(dst + (size_t)w * kPeriod, &pat64, sizeof(pat64));
            }
            for (int pos = full_words * kPeriod; pos < k; ++pos) {
                dst[pos] = pat[pos % kPeriod];
            }
            if (65535 < k) {
                dst[65535] = (int8_t)(2 * ((row * (is_a ? 7 : 11) + plane * (is_a ? 3 : 5)) % 59) + 1);
            }
            if (65536 < k) {
                dst[65536] = (int8_t)(2 * ((row * (is_a ? 7 : 11) + plane * (is_a ? 3 : 5) +
                                            (is_a ? 13 : 17)) % 59) + 1);
            }
        }
    }
}

static int64_t probe_kb_dot_block(const int8_t *a, const int8_t *b, int k, int start, int len) {
    static constexpr int kPeriod = 8;
    const int valid = std::max(0, std::min(k - start, len));
    int64_t sum = 0;
    for (int lane = 0; lane < kPeriod && lane < valid; ++lane) {
        const int count = 1 + (valid - 1 - lane) / kPeriod;
        sum += (int64_t)count * (int64_t)a[lane] * (int64_t)b[lane];
    }
    const int edits[2] = {65535, 65536};
    for (int edit : edits) {
        if (edit >= start && edit < start + valid) {
            const int lane = edit % kPeriod;
            sum += (int64_t)a[edit] * (int64_t)b[edit] - (int64_t)a[lane] * (int64_t)b[lane];
        }
    }
    return sum;
}

static int probe_kblock65536_exact_tile(ozaki_metal_ctx_t *ctx, const ActiveTile &tile) {
    if (!ctx || !ctx->dev || !ctx->queue || !ctx->pso_reduce_i32 ||
        ctx->pso_reduce_i32.maxTotalThreadsPerThreadgroup < 256 ||
        !tile.pso_raw_block || !tile.pso_mod_u8 || !tile.pso_mod_u8_guarded) {
        return 0;
    }

    static constexpr int kBatch = 4;
    static constexpr int kCeiling = 65536;
    static constexpr size_t kCanaryCount = 128;
    static constexpr int32_t kRawPoison = INT32_MIN;
    static constexpr uint8_t kRemCanary = 0xd7u;
    const uint32_t mods[kBatch] = {256u, 255u, 253u, 191u};

    struct ProbeCase {
        int m;
        int n;
        int k;
        int swizzle;
    };
    const ProbeCase cases[4] = {
        {tile.sm, tile.sn, 65536, 0},
        {2 * tile.sm, 5 * tile.sn, 64, 2},
        {tile.sm + 3, 4 * tile.sn + 5, 65, 2},
        {tile.sm + 3, tile.sn + 5, 65537, 2},
    };

    size_t max_a_bytes = 0, max_b_bytes = 0, max_outputs = 0;
    for (const auto &c : cases) {
        const size_t mp = (size_t)ozaki_mtl_round_up_i(c.m, tile.sm);
        const size_t np = (size_t)ozaki_mtl_round_up_i(c.n, tile.sn);
        const size_t kp = (size_t)ozaki_mtl_round_up_i(c.k, 32);
        max_a_bytes = std::max(max_a_bytes, (size_t)kBatch * mp * kp);
        max_b_bytes = std::max(max_b_bytes, (size_t)kBatch * np * kp);
        max_outputs = std::max(max_outputs, (size_t)kBatch * (size_t)c.m * (size_t)c.n);
    }

    @autoreleasepool {
        id<MTLBuffer> bufA = [ctx->dev newBufferWithLength:max_a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [ctx->dev newBufferWithLength:max_b_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [ctx->dev newBufferWithLength:(max_outputs + kCanaryCount)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRaw = [ctx->dev newBufferWithLength:(max_outputs + kCanaryCount) * sizeof(int32_t)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufM = [ctx->dev newBufferWithLength:OZAKI_MTL_MAX_MODULI * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufStatus = [ctx->dev newBufferWithLength:sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];
        if (!bufA || !bufB || !bufC || !bufRaw || !bufM || !bufStatus) {
            return 0;
        }
        memset(bufM.contents, 0, OZAKI_MTL_MAX_MODULI * sizeof(uint32_t));
        uint32_t *m_ptr = static_cast<uint32_t *>(bufM.contents);
        for (int b = 0; b < kBatch; ++b) {
            m_ptr[b] = mods[b];
        }

        auto *pA = static_cast<int8_t *>(bufA.contents);
        auto *pB = static_cast<int8_t *>(bufB.contents);
        auto *pC = static_cast<uint8_t *>(bufC.contents);
        auto *pRaw = static_cast<int32_t *>(bufRaw.contents);
        auto *pStatus = static_cast<uint32_t *>(bufStatus.contents);

        try {
            for (const auto &c : cases) {
                const int M = c.m;
                const int N = c.n;
                const int K = c.k;
                const int swizzle = c.swizzle;
                const int M_pad = ozaki_mtl_round_up_i(M, tile.sm);
                const int N_pad = ozaki_mtl_round_up_i(N, tile.sn);
                const int K_pad = ozaki_mtl_round_up_i(K, 32);
                const size_t outputs = (size_t)kBatch * (size_t)M * (size_t)N;
                const size_t capacity = outputs + kCanaryCount;
                const int blocks = 1 + (K_pad - 1) / kCeiling;

                probe_kb_init_operand(pA, kBatch, M, M_pad, K, K_pad, true);
                probe_kb_init_operand(pB, kBatch, N, N_pad, K, K_pad, false);

                std::vector<std::vector<int32_t>> want_raw((size_t)blocks, std::vector<int32_t>(capacity, kRawPoison));
                std::vector<std::vector<uint8_t>> want_rem((size_t)blocks, std::vector<uint8_t>(capacity, kRemCanary));
                for (int block = 0; block < blocks; ++block) {
                    const int start = block * kCeiling;
                    const int len = std::min(kCeiling, K_pad - start);
                    for (int plane = 0; plane < kBatch; ++plane) {
                        const int64_t mod = (int64_t)mods[plane];
                        for (int i = 0; i < M; ++i) {
                            const int8_t *arow = pA + ((size_t)plane * (size_t)M_pad + (size_t)i) * (size_t)K_pad;
                            for (int j = 0; j < N; ++j) {
                                const int8_t *brow = pB + ((size_t)plane * (size_t)N_pad + (size_t)j) * (size_t)K_pad;
                                const size_t idx = ((size_t)plane * (size_t)M + (size_t)i) * (size_t)N + (size_t)j;
                                const int64_t dot = probe_kb_dot_block(arow, brow, K, start, len);
                                if (dot < -((int64_t)1 << 30) || dot > ((int64_t)1 << 30)) {
                                    return 0;
                                }
                                want_raw[(size_t)block][idx] = (int32_t)dot;
                                const int64_t prev = (block > 0) ? (int64_t)want_rem[(size_t)(block - 1)][idx] : 0;
                                int64_t rem = (dot + prev) % mod;
                                if (rem < 0) rem += mod;
                                want_rem[(size_t)block][idx] = (uint8_t)rem;
                            }
                        }
                    }
                }
                if (K >= kCeiling &&
                    (want_raw[0][0] <= (1 << 24) || want_raw[0][1] >= -(1 << 24) ||
                     (want_raw[0][0] & 1) == 0 || (want_raw[0][1] & 1) == 0)) {
                    return 0;
                }

                auto fill_c_sentinel = [&](const std::vector<uint8_t> &ref, uint8_t mask,
                                           std::vector<uint8_t> *out_sentinel) {
                    if (out_sentinel) out_sentinel->assign(capacity, kRemCanary);
                    for (size_t i = 0; i < outputs; ++i) {
                        const uint8_t v = (uint8_t)(ref[i] ^ mask);
                        pC[i] = v;
                        if (out_sentinel) (*out_sentinel)[i] = v;
                    }
                    memset(pC + outputs, kRemCanary, kCanaryCount);
                };

                /* 1. Per-block raw INT32 + reduce_i32 verification (checks block 0 BEFORE
                 *    block 1 overwrites bufRaw, plus tail block raw INT32 & modular sum). */
                const bool aligned_single_k = (M == M_pad) && (N == N_pad) && (K_pad <= kCeiling);
                id<MTLComputePipelineState> pso_raw =
                    (aligned_single_k && tile.pso_raw_block_aligned)
                        ? tile.pso_raw_block_aligned : tile.pso_raw_block;
                fill_c_sentinel(want_rem[0], 0xffu, nullptr);
                for (int block = 0; block < blocks; ++block) {
                    const int start = block * kCeiling;
                    const int len = std::min(kCeiling, K_pad - start);
                    const ozaki_mtl_gemm_params_t gp_blk = {
                        M, N, M_pad, N_pad, K_pad, start, len, (block != 0) ? 1 : 0, swizzle, 0
                    };
                    std::fill_n(pRaw, capacity, kRawPoison);
                    id<MTLCommandBuffer> cb_raw = [ctx->queue commandBuffer];
                    if (!cb_raw || !encode_gemm_dispatch(cb_raw, pso_raw, tile.sm, tile.sn, tile.nsg,
                                                         kBatch, bufA, bufB, bufRaw, nil, gp_blk)) {
                        return 0;
                    }
                    [cb_raw commit];
                    [cb_raw waitUntilCompleted];
                    if (cb_raw.status != MTLCommandBufferStatusCompleted ||
                        memcmp(pRaw, want_raw[(size_t)block].data(), capacity * sizeof(int32_t)) != 0) {
                        return 0;
                    }

                    id<MTLCommandBuffer> cb_red = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = cb_red ? [cb_red computeCommandEncoder] : nil;
                    if (!enc) return 0;
                    [enc setComputePipelineState:ctx->pso_reduce_i32];
                    [enc setBuffer:bufRaw offset:0 atIndex:0];
                    [enc setBuffer:bufC offset:0 atIndex:1];
                    [enc setBuffer:bufM offset:0 atIndex:2];
                    [enc setBytes:&gp_blk length:sizeof(gp_blk) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, (NSUInteger)kBatch)
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                    [cb_red commit];
                    [cb_red waitUntilCompleted];
                    if (cb_red.status != MTLCommandBufferStatusCompleted ||
                        memcmp(pC, want_rem[(size_t)block].data(), capacity) != 0) {
                        return 0;
                    }
                }

                const ozaki_mtl_gemm_params_t gp_base = {
                    M, N, M_pad, N_pad, K_pad, 0, 0, 0, swizzle, 0
                };
                const auto &final_raw = want_raw[(size_t)(blocks - 1)];
                const auto &final_rem = want_rem[(size_t)(blocks - 1)];

                /* 2. Full encode_safe_k_blocks materialized=true with fresh sentinels */
                std::fill_n(pRaw, capacity, kRawPoison);
                fill_c_sentinel(final_rem, 0x5au, nullptr);
                {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    if (!cb || !encode_safe_k_blocks(ctx, tile, cb, kBatch, kCeiling,
                                                     bufA, bufB, bufC, bufM, gp_base, bufRaw, nil, false)) {
                        return 0;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted ||
                        memcmp(pRaw, final_raw.data(), capacity * sizeof(int32_t)) != 0 ||
                        memcmp(pC, final_rem.data(), capacity) != 0) {
                        return 0;
                    }
                }

                /* 3. Full encode_safe_k_blocks materialized=false (fused unguarded) */
                fill_c_sentinel(final_rem, 0xa5u, nullptr);
                {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    if (!cb || !encode_safe_k_blocks(ctx, tile, cb, kBatch, kCeiling,
                                                     bufA, bufB, bufC, bufM, gp_base, nil, nil, false)) {
                        return 0;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted ||
                        memcmp(pC, final_rem.data(), capacity) != 0) {
                        return 0;
                    }
                }

                /* 4. Guarded PSO with status_flag == 0 writes exact residues */
                *pStatus = 0u;
                fill_c_sentinel(final_rem, 0xc3u, nullptr);
                {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    if (!cb || !encode_safe_k_blocks(ctx, tile, cb, kBatch, kCeiling,
                                                     bufA, bufB, bufC, bufM, gp_base, nil, bufStatus, false)) {
                        return 0;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted ||
                        memcmp(pC, final_rem.data(), capacity) != 0) {
                        return 0;
                    }
                }

                /* 5. Guarded PSO with status_flag != 0 leaves sentinel 100% untouched */
                std::vector<uint8_t> sentinel;
                for (uint32_t flag : {1u, 2u, 3u}) {
                    *pStatus = flag;
                    fill_c_sentinel(final_rem, (uint8_t)(0x30u + flag), &sentinel);
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    if (!cb || !encode_safe_k_blocks(ctx, tile, cb, kBatch, kCeiling,
                                                     bufA, bufB, bufC, bufM, gp_base, nil, bufStatus, false)) {
                        return 0;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted ||
                        memcmp(pC, sentinel.data(), capacity) != 0) {
                        return 0;
                    }
                }
            }
        } catch (...) {
            return 0;
        }
    }
    return 1;
}

static int resolve_safe_k_block(const ozaki_metal_ctx_t *ctx, int requested_k_block) {
    int cap = (ctx && ctx->max_safe_k_block >= 32) ? ctx->max_safe_k_block : 1024;
    int kb = (requested_k_block > 0) ? requested_k_block : cap;
    if (kb > cap) kb = cap;
    kb = ozaki_mtl_round_up_i(kb, 32);
    if (kb > cap) kb = (cap / 32) * 32;
    if (kb < 32) kb = 32;
    return kb;
}

static bool parse_swizzle_env(const char *val, int &out);

static int resolve_effective_swizzle(
    const ozaki_metal_ctx_t *ctx, int requested_swizzle, bool has_explicit_swizzle,
    int M, int N, int tile_m, int tile_n) {
    if (has_explicit_swizzle || requested_swizzle > 0) {
        return requested_swizzle;
    }
    /* Chip-aware default: Apple10/M5+ achieves major L2/SLC B-tile reuse with
     * swizzle_log2 = 2 (group_n = 4 tiles) once the grid has at least
     * 4 tiles on both axes and spans >= 1024 on either axis. Pre-Apple10 (M2)
     * remains 0 (identity) for 0% regression. */
    if (ctx && ctx->supports_apple10) {
        /* Honor valid OZAKI_TILE_SWIZZLE_LOG2 on Phase 3 / raw_int8 baseline paths
         * as well so matched raw_int8 vs dgemm_blas comparisons remain geometry-locked. */
        const char *env_sw = getenv("OZAKI_TILE_SWIZZLE_LOG2");
        if (env_sw && env_sw[0] != '\0') {
            int parsed = 0;
            if (parse_swizzle_env(env_sw, parsed)) {
                return parsed;
            }
        }
        if (M >= tile_m * 4 && N >= tile_n * 4 && (M >= 1024 || N >= 1024)) {
            return 2;
        }
    }
    return 0;
}

static bool has_stage_timestamps(id<MTLDevice> dev) {
    if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return false;
    for (id<MTLCounterSet> counters in dev.counterSets) {
        if ([counters.name isEqualToString:MTLCommonCounterSetTimestamp]) return true;
    }
    return false;
}

int ozaki_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev ? 1 : 0;
    }
}

static ozaki_metal_ctx_t *create_metal_context(
    ozaki_metal_tile_t tile_preset,
    ozaki_resource_profile_t resource_profile,
    char *err_buf,
    size_t err_cap) {
    @autoreleasepool {
        auto set_err = [&](const std::string &msg) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "%s", msg.c_str());
            }
        };

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err("No Metal device available");
            return nullptr;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            set_err("Failed to create MTLCommandQueue");
            return nullptr;
        }

        int supports_apple10 = 0;
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
        if (@available(macOS 26.0, *)) {
            supports_apple10 = [dev supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
        }
#endif

        int sm = 32, sn = 32, nsg = 1;
        if (tile_preset == OZAKI_METAL_TILE_128x64_4SG) {
            sm = 128; sn = 64; nsg = 4;
        } else if (tile_preset == OZAKI_METAL_TILE_AUTO && supports_apple10) {
            sm = 128; sn = 64; nsg = 4;
        }

        const std::string found_shader_dir = ozaki_mtl_find_shader_dir("ozaki_gemm_mpp.metal");
        const std::string shader_dir = ozaki_mtl_canonicalize_dir_path(
            found_shader_dir.empty() ? OZAKI_DEFAULT_SHADER_DIR : found_shader_dir.c_str());
        std::string shared_hdr;
        std::string shared_path = shader_dir + "/../ozaki_metal_shared.h";
        if (!ozaki_mtl_read_file_str(shared_path, shared_hdr)) {
            set_err("Cannot read shared header: " + shared_path);
            return nullptr;
        }

        std::string gemm_src, enc_src, crt_src, err;
        if (!load_and_preprocess_metal(shader_dir, "ozaki_gemm_mpp.metal", shared_hdr, gemm_src, err) ||
            !load_and_preprocess_metal(shader_dir, "ozaki_encode.metal", shared_hdr, enc_src, err) ||
            !load_and_preprocess_metal(shader_dir, "ozaki_crt.metal", shared_hdr, crt_src, err)) {
            set_err(err);
            return nullptr;
        }

        NSDictionary *gemm_macros = @{
            @"OZAKI_TILE_SM": @(sm),
            @"OZAKI_TILE_SN": @(sn),
            @"OZAKI_TILE_NSG": @(nsg),
        };
        id<MTLLibrary> lib_gemm = compile_lib_from_src(dev, gemm_src, gemm_macros, err);
        if (!lib_gemm) { set_err("gemm_mpp compile: " + err); return nullptr; }
        id<MTLLibrary> lib_enc = compile_lib_from_src(dev, enc_src, nil, err);
        if (!lib_enc) { set_err("encode compile: " + err); return nullptr; }
        id<MTLLibrary> lib_crt = compile_lib_from_src(dev, crt_src, nil, err);
        if (!lib_crt) { set_err("crt compile: " + err); return nullptr; }

        auto make_pso = [&](id<MTLLibrary> lib, const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) { err = std::string("Missing function: ") + name; return nil; }
            NSError *ns_err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&ns_err];
            if (!pso) { err = ns_err ? ns_err.localizedDescription.UTF8String : "PSO failed"; return nil; }
            return pso;
        };
        auto make_optional_pso = [&](id<MTLLibrary> lib, const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) return nil;
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };

        ozaki_metal_ctx_t *ctx = new (std::nothrow) ozaki_metal_ctx_t();
        if (!ctx) { set_err("Cannot allocate the Metal context"); return nullptr; }
        ctx->resource_profile = resource_profile;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->sm = sm;
        ctx->sn = sn;
        ctx->nsg = nsg;
        ctx->stage_counters_available = has_stage_timestamps(dev);
        ctx->shader_dir = shader_dir;

        ctx->pso_gemm_raw                        = make_pso(lib_gemm, "mpp_int8_gemm_raw");
        ctx->pso_gemm_raw_block                  = make_pso(lib_gemm, "mpp_int8_gemm_raw_block");
        ctx->pso_gemm_raw_block_aligned          = make_pso(lib_gemm, "mpp_int8_gemm_raw_block_aligned");
        ctx->pso_gemm_mod_u8                     = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8");
        ctx->pso_gemm_mod_u8_guarded             = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_guarded");
        ctx->pso_gemm_mod_u8_aligned             = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_aligned");
        ctx->pso_gemm_mod_u8_aligned_guarded     = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_aligned_guarded");
        ctx->pso_gemm_mod_u8_aligned_accum       = make_optional_pso(lib_gemm, "mpp_int8_gemm_mod_u8_aligned_accum");
        ctx->pso_gemm_mod_u8_aligned_accum_guarded = make_optional_pso(lib_gemm, "mpp_int8_gemm_mod_u8_aligned_accum_guarded");
        ctx->pso_gemm_mod_u8_syrk_lower                 = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_lower");
        ctx->pso_gemm_mod_u8_syrk_lower_guarded         = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_lower_guarded");
        ctx->pso_gemm_mod_u8_syrk_lower_aligned         = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_lower_aligned");
        ctx->pso_gemm_mod_u8_syrk_lower_aligned_guarded = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded");
        ctx->pso_gemm_mod_u8_syrk_upper                 = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_upper");
        ctx->pso_gemm_mod_u8_syrk_upper_guarded         = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_upper_guarded");
        ctx->pso_gemm_mod_u8_syrk_upper_aligned         = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_upper_aligned");
        ctx->pso_gemm_mod_u8_syrk_upper_aligned_guarded = make_pso(lib_gemm, "mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded");
        ctx->pso_reduce_i32                      = make_pso(lib_gemm, "reduce_i32_to_mod_u8");
        ctx->pso_encode_a                        = make_pso(lib_enc, "encode_a_u2");
        ctx->pso_encode_b                        = make_pso(lib_enc, "encode_b_nt_u2");
        ctx->pso_encode_direct_strided           = make_pso(lib_enc, "encode_direct_strided_u2");
        ctx->pso_encode_trans_strided            = make_pso(lib_enc, "encode_trans_strided_u2");
        ctx->pso_encode_direct_vec4              = make_pso(lib_enc, "encode_direct_strided_vec4_u2");
        ctx->pso_encode_direct_vec4_guarded      = make_pso(lib_enc, "encode_direct_strided_vec4_guarded_u2");
        ctx->pso_encode_trans_vec4               = make_pso(lib_enc, "encode_trans_strided_vec4_u2");
        ctx->pso_encode_trans_vec4_128           = make_pso(lib_enc, "encode_trans_strided_vec4_128_u2");
        ctx->pso_encode_trans_vec4_128_guarded   = make_pso(lib_enc, "encode_trans_strided_vec4_128_guarded_u2");
        ctx->pso_encode_trans_vec4_128_kchunk    = make_pso(lib_enc, "encode_trans_strided_vec4_128_kchunk_u2");
        ctx->pso_fused_scale_encode_direct       = make_pso(lib_enc, "fused_scale_encode_direct_u2");
        ctx->pso_fused_scale_encode_direct_128   = make_pso(lib_enc, "fused_scale_encode_direct_128_u2");
        ctx->lib_crt                             = lib_crt;
        ctx->pso_crt_limb16                      = make_pso(lib_crt, "crt_limb16_to_u2");
        ctx->pso_crt_limb16_fast                 = make_pso(lib_crt, "crt_limb16_fast_u2");
        ctx->pso_crt_limb16_fast_guarded         = make_pso(lib_crt, "crt_limb16_fast_guarded_u2");
        ctx->pso_crt_limb16_fast_vec2            = make_pso(lib_crt, "crt_limb16_fast_vec2_u2");
        ctx->pso_crt_limb16_fast_vec2_guarded    = make_pso(lib_crt, "crt_limb16_fast_vec2_guarded_u2");
        ctx->pso_crt_limb16_const_vec4           = make_pso(lib_crt, "crt_limb16_const_vec4_u2");
        ctx->pso_crt_limb16_const_vec4_guarded   = make_pso(lib_crt, "crt_limb16_const_vec4_guarded_u2");
        ctx->pso_crt_mod96                       = make_pso(lib_crt, "crt_fixed_mod1_96_to_u2");
        ctx->pso_crt_mod128                      = make_pso(lib_crt, "crt_fixed_mod1_128_to_u2");
        ctx->pso_crt_limb16_epilogue             = make_pso(lib_crt, "crt_limb16_epilogue_u2");
        ctx->pso_crt_limb16_epilogue_guarded     = make_pso(lib_crt, "crt_limb16_epilogue_guarded_u2");
        ctx->pso_crt_mod96_epilogue              = make_pso(lib_crt, "crt_fixed_mod1_96_epilogue_u2");
        ctx->pso_crt_mod128_epilogue             = make_pso(lib_crt, "crt_fixed_mod1_128_epilogue_u2");
        ctx->pso_crt_limb16_epilogue_lower         = make_pso(lib_crt, "crt_limb16_epilogue_lower_u2");
        ctx->pso_crt_limb16_epilogue_lower_guarded = make_pso(lib_crt, "crt_limb16_epilogue_lower_guarded_u2");
        ctx->pso_crt_mod96_epilogue_lower          = make_pso(lib_crt, "crt_fixed_mod1_96_epilogue_lower_u2");
        ctx->pso_crt_mod128_epilogue_lower         = make_pso(lib_crt, "crt_fixed_mod1_128_epilogue_lower_u2");
        ctx->pso_crt_limb16_epilogue_upper         = make_pso(lib_crt, "crt_limb16_epilogue_upper_u2");
        ctx->pso_crt_limb16_epilogue_upper_guarded = make_pso(lib_crt, "crt_limb16_epilogue_upper_guarded_u2");
        ctx->pso_crt_mod96_epilogue_upper          = make_pso(lib_crt, "crt_fixed_mod1_96_epilogue_upper_u2");
        ctx->pso_crt_mod128_epilogue_upper         = make_pso(lib_crt, "crt_fixed_mod1_128_epilogue_upper_u2");
        ctx->pso_check_finite_lower                = make_pso(lib_crt, "check_finite_lower_u2");
        ctx->pso_check_finite_vec4                 = make_pso(lib_crt, "check_finite_vec4_u2");
        ctx->pso_check_finite_upper_vec4           = make_pso(lib_crt, "check_finite_upper_vec4_u2");

        if (!ctx->pso_gemm_raw || !ctx->pso_gemm_raw_block || !ctx->pso_gemm_raw_block_aligned ||
            !ctx->pso_gemm_mod_u8 || !ctx->pso_gemm_mod_u8_guarded ||
            !ctx->pso_gemm_mod_u8_aligned || !ctx->pso_gemm_mod_u8_aligned_guarded ||
            !ctx->pso_gemm_mod_u8_syrk_lower || !ctx->pso_gemm_mod_u8_syrk_lower_guarded ||
            !ctx->pso_gemm_mod_u8_syrk_lower_aligned || !ctx->pso_gemm_mod_u8_syrk_lower_aligned_guarded ||
            !ctx->pso_gemm_mod_u8_syrk_upper || !ctx->pso_gemm_mod_u8_syrk_upper_guarded ||
            !ctx->pso_gemm_mod_u8_syrk_upper_aligned || !ctx->pso_gemm_mod_u8_syrk_upper_aligned_guarded ||
            !ctx->pso_reduce_i32 || !ctx->pso_encode_a || !ctx->pso_encode_b ||
            !ctx->pso_encode_direct_strided || !ctx->pso_encode_trans_strided ||
            !ctx->pso_encode_direct_vec4 || !ctx->pso_encode_direct_vec4_guarded ||
            !ctx->pso_encode_trans_vec4 || !ctx->pso_encode_trans_vec4_128 ||
            !ctx->pso_encode_trans_vec4_128_guarded ||
            !ctx->pso_encode_trans_vec4_128_kchunk ||
            !ctx->pso_fused_scale_encode_direct || !ctx->pso_fused_scale_encode_direct_128 ||
            !ctx->pso_crt_limb16 || !ctx->pso_crt_limb16_fast || !ctx->pso_crt_limb16_fast_guarded ||
            !ctx->pso_crt_limb16_fast_vec2 || !ctx->pso_crt_limb16_fast_vec2_guarded ||
            !ctx->pso_crt_limb16_const_vec4 || !ctx->pso_crt_limb16_const_vec4_guarded ||
            !ctx->pso_crt_mod96 || !ctx->pso_crt_mod128 ||
            !ctx->pso_crt_limb16_epilogue || !ctx->pso_crt_limb16_epilogue_guarded ||
            !ctx->pso_crt_mod96_epilogue || !ctx->pso_crt_mod128_epilogue ||
            !ctx->pso_crt_limb16_epilogue_lower || !ctx->pso_crt_limb16_epilogue_lower_guarded ||
            !ctx->pso_crt_mod96_epilogue_lower || !ctx->pso_crt_mod128_epilogue_lower ||
            !ctx->pso_crt_limb16_epilogue_upper || !ctx->pso_crt_limb16_epilogue_upper_guarded ||
            !ctx->pso_crt_mod96_epilogue_upper || !ctx->pso_crt_mod128_epilogue_upper ||
            !ctx->pso_check_finite_lower || !ctx->pso_check_finite_vec4 ||
            !ctx->pso_check_finite_upper_vec4) {
            set_err(err);
            delete ctx;
            return nullptr;
        }
        ctx->supports_apple10 = supports_apple10;
        ctx->int8_lowbit_exact_gt24 = probe_int8_lowbit_exact_gt24(ctx);
        int prod_kb65536_ok = (ctx->supports_apple10 && ctx->int8_lowbit_exact_gt24)
            ? probe_kblock65536_exact_tile(ctx, default_tile(ctx)) : 0;

        /* Apple10 adaptive tile: 64x64_2sg beats 128x64_4sg across 256..8192 (+43% at 1024^3,
         * +34% on 3840x3840x256 LU trailing, 62.5-63.2 TOPS across 2048/4096/8192 with sw=2
         * and zero L2 cliff). Verify exact 65536 K-block on 64x64_2sg before enabling. */
        if (tile_preset == OZAKI_METAL_TILE_AUTO && supports_apple10) {
            NSDictionary *gemm_64x64_macros = @{
                @"OZAKI_TILE_SM": @(64),
                @"OZAKI_TILE_SN": @(64),
                @"OZAKI_TILE_NSG": @(2),
            };
            std::string err_64x64;
            id<MTLLibrary> lib_64x64 = compile_lib_from_src(dev, gemm_src, gemm_64x64_macros, err_64x64);
            if (lib_64x64) {
                id<MTLComputePipelineState> p_raw = make_pso(lib_64x64, "mpp_int8_gemm_raw_block");
                id<MTLComputePipelineState> p_raw_a = make_pso(lib_64x64, "mpp_int8_gemm_raw_block_aligned");
                id<MTLComputePipelineState> p_mod = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8");
                id<MTLComputePipelineState> p_grd = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_guarded");
                id<MTLComputePipelineState> p_mod_a = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_aligned");
                id<MTLComputePipelineState> p_grd_a = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_aligned_guarded");
                id<MTLComputePipelineState> p_mod_aa = make_optional_pso(lib_64x64, "mpp_int8_gemm_mod_u8_aligned_accum");
                id<MTLComputePipelineState> p_grd_aa = make_optional_pso(lib_64x64, "mpp_int8_gemm_mod_u8_aligned_accum_guarded");
                id<MTLComputePipelineState> p_syrk = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_lower");
                id<MTLComputePipelineState> p_syrk_g = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_lower_guarded");
                id<MTLComputePipelineState> p_syrk_a = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_lower_aligned");
                id<MTLComputePipelineState> p_syrk_ag = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded");
                id<MTLComputePipelineState> p_syrk_u = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_upper");
                id<MTLComputePipelineState> p_syrk_ug = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_upper_guarded");
                id<MTLComputePipelineState> p_syrk_ua = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_upper_aligned");
                id<MTLComputePipelineState> p_syrk_uag = make_pso(lib_64x64, "mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded");
                /* Aligned-accum PSOs are optional optimizations: if a driver fails to compile
                 * them, keep 64x64 tiles enabled and let accumulation fall back to generic mod_u8. */
                if (p_raw && p_raw_a && p_mod && p_grd && p_mod_a && p_grd_a &&
                    p_syrk && p_syrk_g && p_syrk_a && p_syrk_ag &&
                    p_syrk_u && p_syrk_ug && p_syrk_ua && p_syrk_uag) {
                    ActiveTile tile64x64 = {
                        64, 64, 2, p_raw, p_raw_a, p_mod, p_grd, p_mod_a, p_grd_a, p_mod_aa, p_grd_aa,
                        p_syrk, p_syrk_g, p_syrk_a, p_syrk_ag,
                        p_syrk_u, p_syrk_ug, p_syrk_ua, p_syrk_uag
                    };
                    if (prod_kb65536_ok && probe_kblock65536_exact_tile(ctx, tile64x64)) {
                        ctx->pso_gemm_raw_block_64x64 = p_raw;
                        ctx->pso_gemm_raw_block_64x64_aligned = p_raw_a;
                        ctx->pso_gemm_mod_u8_64x64 = p_mod;
                        ctx->pso_gemm_mod_u8_64x64_guarded = p_grd;
                        ctx->pso_gemm_mod_u8_64x64_aligned = p_mod_a;
                        ctx->pso_gemm_mod_u8_64x64_aligned_guarded = p_grd_a;
                        ctx->pso_gemm_mod_u8_64x64_aligned_accum = p_mod_aa;
                        ctx->pso_gemm_mod_u8_64x64_aligned_accum_guarded = p_grd_aa;
                        ctx->pso_gemm_mod_u8_64x64_syrk_lower = p_syrk;
                        ctx->pso_gemm_mod_u8_64x64_syrk_lower_guarded = p_syrk_g;
                        ctx->pso_gemm_mod_u8_64x64_syrk_lower_aligned = p_syrk_a;
                        ctx->pso_gemm_mod_u8_64x64_syrk_lower_aligned_guarded = p_syrk_ag;
                        ctx->pso_gemm_mod_u8_64x64_syrk_upper = p_syrk_u;
                        ctx->pso_gemm_mod_u8_64x64_syrk_upper_guarded = p_syrk_ug;
                        ctx->pso_gemm_mod_u8_64x64_syrk_upper_aligned = p_syrk_ua;
                        ctx->pso_gemm_mod_u8_64x64_syrk_upper_aligned_guarded = p_syrk_uag;
                    }
                }
            }
        }
        ctx->max_safe_k_block = prod_kb65536_ok ? 65536 : 1024;
        std::string scale_src;
        if (load_and_preprocess_metal(shader_dir, "ozaki_scaling.metal", shared_hdr, scale_src, err)) {
            id<MTLLibrary> lib_scale = compile_lib_from_src(dev, scale_src, nil, err);
            if (lib_scale) ctx->scaling = ozaki_metal_scaling_create(dev, lib_scale);
        }
        ctx->buf_crt_out_nonfinite =
            [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!ctx->buf_crt_out_nonfinite) {
            ozaki_metal_scaling_destroy(ctx->scaling);
            delete ctx;
            return nullptr;
        }
        *static_cast<uint32_t *>(ctx->buf_crt_out_nonfinite.contents) = 0u;
        {
            std::lock_guard<std::mutex> lock(g_metal_ctx_lifetime_mutex);
            g_live_metal_ctxs.fetch_add(1, std::memory_order_relaxed);
        }
        metal_pressure_monitor().attach(ctx);
        return ctx;
    }
}

ozaki_metal_ctx_t *ozaki_metal_create(
    ozaki_metal_tile_t tile_preset, char *err_buf, size_t err_cap) {
    return create_metal_context(tile_preset, ozaki_resource_profile_from_env(), err_buf, err_cap);
}

ozaki_metal_ctx_t *ozaki_metal_create_with_resource_profile(
    ozaki_metal_tile_t tile_preset, const char *profile, char *err_buf, size_t err_cap) {
    if (!profile) return ozaki_metal_create(tile_preset, err_buf, err_cap);
    const auto selected = ozaki_resource_profile_parse(profile);
    if (strcmp(profile, ozaki_resource_profile_name(selected)) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Invalid Metal resource profile");
        return nullptr;
    }
    return create_metal_context(tile_preset, selected, err_buf, err_cap);
}

ozaki_resource_profile_t ozaki_metal_resource_profile(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->resource_profile : ozaki_resource_profile_from_env();
}

static std::atomic<bool> g_solver_workers_shutdown{false};

struct OzakiSolverWorkers {
    std::mutex mutex;
    std::unordered_map<ozaki_metal_ctx_t *, std::unique_ptr<OzakiAsyncWorker>> workers;

    ~OzakiSolverWorkers() { g_solver_workers_shutdown.store(true, std::memory_order_relaxed); }
};

static OzakiSolverWorkers &solver_workers() {
    // Initialized only by solver lookahead. Its destructor joins remaining workers on unload.
    static OzakiSolverWorkers registry;
    return registry;
}

static void destroy_solver_worker(ozaki_metal_ctx_t *ctx) {
    if (!ctx->solver_worker || g_solver_workers_shutdown.load(std::memory_order_relaxed)) return;
    auto &registry = solver_workers();
    std::unique_ptr<OzakiAsyncWorker> worker;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto it = registry.workers.find(ctx);
        if (it != registry.workers.end()) {
            worker = std::move(it->second);
            registry.workers.erase(it);
        }
        ctx->solver_worker = nullptr;
    }
    // Join before context buffers are destroyed, with no registry lock held.
}

void ozaki_metal_destroy(ozaki_metal_ctx_t *ctx) {
    if (ctx) {
        if (!g_pressure_monitor_shutdown.load(std::memory_order_acquire)) {
            metal_pressure_monitor().detach(ctx);
        }
        destroy_solver_worker(ctx);
        if (ctx->zgemm_state && ctx->zgemm_state_destroy) {
            ctx->zgemm_state_destroy(ctx->zgemm_state);
            ctx->zgemm_state = nullptr;
        }
        ozaki_metal_scaling_destroy(ctx->scaling);
        delete ctx;
        std::lock_guard<std::mutex> lock(g_metal_ctx_lifetime_mutex);
        if (g_live_metal_ctxs.fetch_sub(1, std::memory_order_relaxed) == 1) {
            @autoreleasepool {
                ozaki_smirnov_destroy_cached_states();
                ozaki_mxp_trim_workspace(nullptr);
                ozaki_zmxp_trim_workspace(nullptr);
                ozaki_zsolver_trim_workspace();
            }
        }
    }
}

OzakiAsyncWorker *ozaki_metal_solver_worker(ozaki_metal_ctx_t *ctx) {
    if (!ctx || ozaki_cpu_thread_budget() == 1 || g_solver_workers_shutdown.load(std::memory_order_relaxed)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (!ctx->solver_worker) {
        auto &registry = solver_workers();
        std::lock_guard<std::mutex> registry_lock(registry.mutex);
        try {
            auto worker = std::make_unique<OzakiAsyncWorker>();
            ctx->solver_worker = registry.workers.emplace(ctx, std::move(worker)).first->second.get();
        } catch (const std::bad_alloc &) {
            return nullptr;
        }
    }
    return ctx->solver_worker;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
struct OzakiAsyncWorkerTestAccess {
    static void await_completion_without_reaping(OzakiAsyncWorker &worker) {
        std::unique_lock<std::mutex> lock(worker.mutex_);
        worker.changed_.wait(lock, [&] { return worker.task_ == nullptr; });
    }
};

int ozaki_metal_solver_worker_join_slot_for_test(ozaki_metal_ctx_t *ctx) {
    auto *worker = ozaki_metal_solver_worker(ctx);
    if (!worker) return ozaki_cpu_thread_budget() == 1 ? 0 : -1;

    uint64_t first_id = 0, next_id = 0;
    OzakiAsyncJoin first(worker), next(worker);
    if (!first.launch([&] { (void)pthread_threadid_np(nullptr, &first_id); })) return -1;
    OzakiAsyncWorkerTestAccess::await_completion_without_reaping(*worker);
    if (next.launch([] {})) return -1;
    first.wait();
    if (!next.launch([&] { (void)pthread_threadid_np(nullptr, &next_id); })) return -1;
    next.wait();
    return first_id && first_id == next_id ? 0 : -1;
}

uint64_t ozaki_metal_solver_worker_thread_for_test(ozaki_metal_ctx_t *ctx) {
    uint64_t thread_id = 0;
    OzakiAsyncJoin job(ozaki_metal_solver_worker(ctx));
    if (!job.launch([&] { (void)pthread_threadid_np(nullptr, &thread_id); })) return 0;
    job.wait();
    return thread_id;
}
#endif

/* Visits only context-owned reusable buffers, never caller or prepared views. */
template <typename Visit>
static void visit_standard_workspace(ozaki_metal_ctx_t *ctx, Visit visit) {
    for (auto &slot : ctx->panels) {
        visit(slot.a_f64);
        visit(slot.a_mod);
        visit(slot.c_f64);
        visit(slot.c_raw);
        visit(slot.c_rem);
    }
    id<MTLBuffer> __strong *buffers[] = {
        &ctx->buf_scale_A, &ctx->buf_B_f64, &ctx->buf_C_f64,
        &ctx->buf_mu, &ctx->buf_nu, &ctx->buf_B_mod,
        &ctx->buf_moduli, &ctx->buf_dummy_zero_f64, &ctx->buf_dummy_nu,
        &ctx->buf_laswp_offsets, &ctx->buf_laswp_rows, &ctx->batched.ws_mu,
        &ctx->batched.ws_nu, &ctx->batched.ws_a_planes, &ctx->batched.ws_b_planes,
        &ctx->batched.ws_c_rem, &ctx->batched.ws_stage_a, &ctx->batched.ws_stage_b,
        &ctx->batched.ws_stage_c, &ctx->batched.ws_status,
    };
    for (auto *buffer : buffers) visit(*buffer);
}

static void trim_large_standard_workspace_locked(ozaki_metal_ctx_t *ctx, size_t limit) {
    if (ctx->async_in_flight) return;
    visit_standard_workspace(ctx, [limit](id<MTLBuffer> __strong &buffer) {
        if (buffer.length >= limit) buffer = nil;
    });
    ozaki_metal_scaling_trim_oversize(ctx->scaling, limit);
    for (auto *scratch : {&ctx->cpu_scale_sum_scratch, &ctx->cpu_scale_max_scratch}) {
        if (scratch->capacity() >= limit / sizeof(double)) std::vector<double>().swap(*scratch);
    }
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
static uint64_t reserved_workspace(const ozaki_metal_ctx_t *ctx);

static void test_record_live_real_workspace(ozaki_metal_ctx_t *ctx, uint64_t bytes) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    ctx->test_live_real_ws_bytes = bytes;
    const uint64_t sum = ctx->test_live_real_ws_bytes + ctx->test_live_z_ws_bytes;
    if (sum > ctx->test_peak_combined_ws_bytes) ctx->test_peak_combined_ws_bytes = sum;
}
#endif

/* Declare after the context lock. GPU helpers drain their submissions before
 * returning, so this guard releases the now-idle slots even on early returns. */
class StandardWorkspaceIdleGuard {
public:
    explicit StandardWorkspaceIdleGuard(ozaki_metal_ctx_t *ctx, bool force_trim_all = false)
        : ctx_(ctx), force_trim_all_(force_trim_all) {}

    ~StandardWorkspaceIdleGuard() {
        if (force_trim_all_) {
            @autoreleasepool {
                trim_large_standard_workspace_locked(ctx_, 0);
            }
#ifdef OZAKI_ENABLE_TEST_HOOKS
            test_record_live_real_workspace(ctx_, reserved_workspace(ctx_));
#endif
            return;
        }
        if (ctx_->resource_profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) return;
        trim_large_standard_workspace_locked(ctx_,
            (size_t)ozaki_mtl_profile_idle_plane_limit(ctx_->resource_profile));
    }

private:
    ozaki_metal_ctx_t *ctx_;
    bool force_trim_all_;
};

static bool trim_context_workspace(ozaki_metal_ctx_t *ctx, bool opportunistic) {
    @autoreleasepool {
        void *zgemm_state = nullptr;
        bool (*trim_zgemm)(void *, bool) = nullptr;
        {
            std::unique_lock<std::mutex> lock(ctx->mutex, std::defer_lock);
            if (opportunistic) {
                if (!lock.try_lock()) return false;
            } else {
                lock.lock();
            }
            if (ctx->async_in_flight) return false;
            visit_standard_workspace(ctx, [](id<MTLBuffer> __strong &buffer) { buffer = nil; });
            std::vector<double>().swap(ctx->cpu_scale_sum_scratch);
            std::vector<double>().swap(ctx->cpu_scale_max_scratch);
            zgemm_state = ctx->zgemm_state;
            trim_zgemm = ctx->zgemm_state_trim;
            ozaki_metal_scaling_trim(ctx->scaling);
        }

        /* ZGEMM lookahead can acquire the context lock while holding its state
         * lock. The state is published once and remains valid until ctx is destroyed. */
        if (zgemm_state && trim_zgemm) {
            const bool trimmed = trim_zgemm(zgemm_state, opportunistic);
            if (opportunistic && !trimmed) return false;
        }
    }
    return true;
}

void ozaki_metal_budgeted_delegation_lock(ozaki_metal_ctx_t *ctx) {
    if (ctx) ctx->budgeted_delegation_mutex.lock();
}

void ozaki_metal_budgeted_delegation_unlock(ozaki_metal_ctx_t *ctx) {
    if (ctx) ctx->budgeted_delegation_mutex.unlock();
}

void ozaki_metal_trim_gemm_workspace_internal(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if (ctx->async_in_flight) return;
        visit_standard_workspace(ctx, [](id<MTLBuffer> __strong &buffer) { buffer = nil; });
        std::vector<double>().swap(ctx->cpu_scale_sum_scratch);
        std::vector<double>().swap(ctx->cpu_scale_max_scratch);
        ozaki_metal_scaling_trim(ctx->scaling);
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif
    }
}

void ozaki_metal_trim_workspace(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !trim_context_workspace(ctx, false)) return;
    @autoreleasepool {
        /* FastMM can fall back into a context operation while holding its
         * workspace lock, so release the context lock before taking it. */
        ozaki_smirnov_trim_workspace(ctx);
        ozaki_mxp_trim_workspace(ctx);
        ozaki_zmxp_trim_workspace(ctx);
        ozaki_zsolver_trim_workspace();
    }
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_simulate_pressure_for_test(int critical) {
    return metal_pressure_monitor().simulate(critical != 0);
}

int ozaki_metal_standard_workspace_trim_for_test(ozaki_metal_ctx_t *ctx) {
    const size_t limit = 8192;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto &panel = ctx->panels[0];
    if (!ozaki_mtl_ensure_shared_buf(ctx->dev, panel.a_mod, limit) ||
        !ozaki_mtl_ensure_shared_buf(ctx->dev, panel.c_rem, limit / 2) ||
        !ozaki_mtl_ensure_shared_buf(ctx->dev, ctx->batched.ws_a_planes, limit)) return 0;

    ctx->async_in_flight = true;
    trim_large_standard_workspace_locked(ctx, limit);
    ctx->async_in_flight = false;
    if (!panel.a_mod || !panel.c_rem || !ctx->batched.ws_a_planes) return 0;

    trim_large_standard_workspace_locked(ctx, limit);
    return !panel.a_mod && panel.c_rem && !ctx->batched.ws_a_planes;
}

int ozaki_metal_pressure_retry_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return 0;
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if (ctx->async_in_flight) return 0;
        if (!ozaki_mtl_ensure_shared_buf(ctx->dev, ctx->buf_B_f64, 256)) return 0;
        if (ozaki_metal_simulate_pressure_for_test(1) <= 0 || !ctx->buf_B_f64) return 0;
    }

    // The pressure attempt made under the context lock must return promptly and retry.
    const uint64_t deadline = ozaki_mtl_now_ns() + 2000 * NSEC_PER_MSEC;
    do {
        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            if (!ctx->buf_B_f64) return 1;
        }
        usleep(1000);
    } while (ozaki_mtl_now_ns() < deadline);
    return 0;
}

int ozaki_metal_trim_lock_order_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    struct Probe { ozaki_metal_ctx_t *ctx; bool acquired; } probe{ctx, false};
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if (ctx->zgemm_state || ctx->async_in_flight) return -1;
        ctx->zgemm_state = &probe;
        ctx->zgemm_state_trim = [](void *opaque, bool opportunistic) {
            if (opportunistic) return true;
            pthread_t thread;
            const auto check = [](void *arg) -> void * {
                auto &p = *static_cast<Probe *>(arg);
                p.acquired = p.ctx->mutex.try_lock();
                if (p.acquired) p.ctx->mutex.unlock();
                return nullptr;
            };
            if (pthread_create(&thread, nullptr, check, opaque) == 0) (void)pthread_join(thread, nullptr);
            return true;
        };
    }
    ozaki_metal_trim_workspace(ctx);
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        ctx->zgemm_state = nullptr;
        ctx->zgemm_state_trim = nullptr;
    }
    return probe.acquired ? 0 : -1;
}
#endif

void ozaki_metal_device_name(const ozaki_metal_ctx_t *ctx, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (!ctx || !ctx->dev) {
        snprintf(buf, cap, "none");
        return;
    }
    snprintf(buf, cap, "%s", ctx->dev.name.UTF8String);
}

void ozaki_metal_last_gemm_pso_name(const ozaki_metal_ctx_t *ctx, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    buf[0] = '\0';
    if (!ctx) return;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    snprintf(buf, cap, "%s", ctx->last_gemm_pso_name.c_str());
}

void ozaki_metal_active_tile(const ozaki_metal_ctx_t *ctx, int *sm, int *sn, int *nsg) {
    if (!ctx) return;
    if (sm) *sm = ctx->sm;
    if (sn) *sn = ctx->sn;
    if (nsg) *nsg = ctx->nsg;
}

int ozaki_metal_max_safe_k_block(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->max_safe_k_block : 1024;
}

int ozaki_metal_int8_lowbit_exact_gt24(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->int8_lowbit_exact_gt24 : 0;
}

void ozaki_metal_device_memory_limits(
    const ozaki_metal_ctx_t *ctx, uint64_t *max_buffer_length, uint64_t *recommended_working_set_size) {
    if (max_buffer_length) *max_buffer_length = ctx ? ctx->dev.maxBufferLength : 0;
    if (recommended_working_set_size) {
        *recommended_working_set_size = ctx ? ctx->dev.recommendedMaxWorkingSetSize : 0;
    }
}

static void unpad_i32_planes_host(
    int batch, int M, int N, int M_pad, int N_pad,
    const int32_t *src, int32_t *dst) {
    size_t src_plane = (size_t)M_pad * (size_t)N_pad;
    size_t dst_plane = (size_t)M * (size_t)N;
    for (int b = 0; b < batch; b++) {
        const int32_t *sb = src + (size_t)b * src_plane;
        int32_t *db = dst + (size_t)b * dst_plane;
        for (int r = 0; r < M; r++) {
            memcpy(db + (size_t)r * (size_t)N, sb + (size_t)r * (size_t)N_pad, (size_t)N * sizeof(int32_t));
        }
    }
}

struct PanelSlice {
    int index;
    int slot;
    int row_begin;
    int rows;
    int rows_pad;
};

struct GemmShape {
    int m;
    int n;
    int k;
    int batch;
    int tile_m;
    int tile_n;
    int tile_nsg;
    int n_pad;
    int k_pad;
    int k_block;
    int panel_rows;
    int panel_rows_pad;
    int panel_count;
    int slot_count;
    ActiveTile tile;

    PanelSlice panel(int index) const {
        const int row = index * panel_rows;
        const int rows = std::min(panel_rows, m - row);
        return {index, index % slot_count, row, rows, ozaki_mtl_round_up_i(rows, tile_m)};
    }

    ozaki_mtl_gemm_params_t params(const PanelSlice &p) const {
        return {p.rows, n, p.rows_pad, n_pad, k_pad, 0, 0, 0};
    }
};

static const ozaki_metal_profile_options_t default_options = {
    OZAKI_METAL_FULL_MATRIX, 0, OZAKI_METAL_CPU, OZAKI_METAL_GPU, 0, OZAKI_METAL_TIMELINE_OFF
};

static bool init_shape(const ozaki_metal_ctx_t *ctx, int M, int N, int K, int batch,
                       const ozaki_metal_profile_options_t &opt, GemmShape &g,
                       bool allow_adaptive_tile = true, bool need_raw_c_tensor = false) {
    if (M <= 0 || N <= 0 || K <= 0 || batch <= 0 ||
        opt.schedule < OZAKI_METAL_FULL_MATRIX || opt.schedule > OZAKI_METAL_DOUBLE_BUFFER ||
        opt.collect_timeline < OZAKI_METAL_TIMELINE_OFF ||
        opt.collect_timeline > OZAKI_METAL_TIMELINE_FUSED) return false;
    if (opt.schedule != OZAKI_METAL_FULL_MATRIX && opt.panel_rows <= 0) return false;
    const int rows = opt.schedule == OZAKI_METAL_FULL_MATRIX ? M : std::min(M, opt.panel_rows);
    const int panels = 1 + (M - 1) / rows;
    const int slots = opt.schedule == OZAKI_METAL_DOUBLE_BUFFER ? std::min(panels, 2) : 1;
    const ActiveTile tile = allow_adaptive_tile ? select_gemm_tile(ctx, rows, N) : default_tile(ctx);
    g = {M, N, K, batch, tile.sm, tile.sn, tile.nsg, ozaki_mtl_round_up_i(N, tile.sn), ozaki_mtl_round_up_i(K, 32),
         resolve_safe_k_block(ctx, opt.k_block_size), rows, ozaki_mtl_round_up_i(rows, tile.sm),
         panels, slots, tile};
    if (g.n_pad <= 0 || g.k_pad <= 0 || g.panel_rows_pad <= 0) return false;
    /* Only legacy mpp_int8_gemm_raw constructs a 32-bit-extent C_raw tensor;
     * modular GEMM / CRT shaders use 64-bit size_t output plane indexing. */
    return (int64_t)g.panel_rows_pad * (int64_t)g.k_pad <= INT32_MAX &&
           (int64_t)g.n_pad * (int64_t)g.k_pad <= INT32_MAX &&
           (!need_raw_c_tensor || (int64_t)g.panel_rows_pad * (int64_t)g.n_pad <= INT32_MAX);
}

static uint64_t reserved_workspace(const ozaki_metal_ctx_t *ctx) {
    uint64_t bytes = ctx->buf_scale_A.length + ctx->buf_B_f64.length + ctx->buf_C_f64.length +
                     ctx->buf_mu.length + ctx->buf_nu.length + ctx->buf_B_mod.length +
                     ctx->buf_moduli.length + ctx->buf_dummy_zero_f64.length +
                     ctx->buf_dummy_nu.length + ctx->buf_laswp_offsets.length +
                     ctx->buf_laswp_rows.length +
                     ctx->batched.ws_mu.length + ctx->batched.ws_nu.length +
                     ctx->batched.ws_a_planes.length + ctx->batched.ws_b_planes.length +
                     ctx->batched.ws_c_rem.length + ctx->batched.ws_stage_a.length +
                     ctx->batched.ws_stage_b.length + ctx->batched.ws_stage_c.length +
                     ctx->batched.ws_status.length;
    for (const auto &slot : ctx->panels) {
        bytes += slot.a_f64.length + slot.a_mod.length + slot.c_f64.length +
                 slot.c_raw.length + slot.c_rem.length;
    }
    bytes += (ctx->cpu_scale_sum_scratch.capacity() + ctx->cpu_scale_max_scratch.capacity()) *
             sizeof(double);
    return bytes + ozaki_metal_scaling_bytes(ctx->scaling);
}

struct SubmittedCommand {
    id<MTLCommandBuffer> cb;
    ozaki_metal_stage_t stage;
    uint64_t begin;
    uint64_t submit;
};

class ProfileRecorder {
public:
    ProfileRecorder(ozaki_metal_profile_t *profile, uint64_t start, int timeline, bool legacy_gpu)
        : profile_(profile), start_(start), events_(profile && timeline != OZAKI_METAL_TIMELINE_OFF),
          legacy_gpu_(legacy_gpu) {
        if (profile_) {
            ozaki_metal_stage_event_t *buffer = profile_->events;
            const size_t capacity = profile_->event_capacity;
            *profile_ = {};
            profile_->events = buffer;
            profile_->event_capacity = capacity;
            profile_->actual_scale_backend = -1;
            profile_->actual_encode_backend = -1;
            profile_->actual_crt_backend = -1;
            profile_->actual_crt_mode = -1;
        }
    }

    uint64_t clock() const { return events_ ? ozaki_mtl_now_ns() : 0; }

    void host(ozaki_metal_stage_t stage, const PanelSlice &p, uint64_t begin) const {
        if (events_) event(stage, OZAKI_METAL_TIME_CPU_WALL, p, relative(begin), relative(ozaki_mtl_now_ns()));
    }

    bool tracks(ozaki_metal_stage_t stage) const {
        return events_ || (profile_ && is_gemm(stage)) || legacy_gpu_;
    }

    void gpu(const SubmittedCommand &cmd, const PanelSlice &p, uint64_t observed) {
        if (!tracks(cmd.stage)) return;
        const double gpu_start = cmd.cb.GPUStartTime;
        const double gpu_end = cmd.cb.GPUEndTime;
        const bool has_gpu = gpu_start > 0.0 && gpu_end > gpu_start;
        const double wall_ms = (double)(observed - cmd.begin) * 1e-6;
        const double gpu_ms = has_gpu ? (gpu_end - gpu_start) * 1000.0 : 0.0;
        if (is_gemm(cmd.stage)) {
            // Exactly one isolated GEMM CB per panel, retired in panel order.
            // Two slots allow only adjacent panels to overlap: panel i+2 is
            // submitted after i completes. Count shared GPU and wall time once.
            if (has_gpu) {
                const double overlap = std::max(0.0, std::min(gpu_end, previous_gemm_end_) -
                                                     std::max(gpu_start, previous_gemm_start_));
                gemm_gpu_ms_ += gpu_ms - overlap * 1000.0;
                previous_gemm_start_ = gpu_start;
                previous_gemm_end_ = gpu_end;
            }
            gemm_gpu_sum_ms_ += gpu_ms;
            const uint64_t wall_begin = cmd.begin;
            const uint64_t wall_end = (observed >= wall_begin) ? observed : wall_begin;
            if (!has_gemm_wall_) {
                gemm_wall_ms_ += (double)(wall_end - wall_begin) * 1e-6;
                gemm_wall_max_end_ = wall_end;
                has_gemm_wall_ = true;
            } else {
                const uint64_t clipped_begin = std::max(wall_begin, gemm_wall_max_end_);
                if (wall_end > clipped_begin) {
                    gemm_wall_ms_ += (double)(wall_end - clipped_begin) * 1e-6;
                }
                if (wall_end > gemm_wall_max_end_) {
                    gemm_wall_max_end_ = wall_end;
                }
            }
            gemm_all_gpu_ &= has_gpu;
        }
        if (legacy_gpu_) legacy_ms += has_gpu ? gpu_ms : wall_ms;
        const double start_ms = gpu_start * 1000.0 - (double)start_ * 1e-6;
        const double end_ms = gpu_end * 1000.0 - (double)start_ * 1e-6;
        const bool comparable = has_gpu && start_ms >= relative(cmd.submit) - 0.025 &&
                                end_ms <= relative(observed) + 0.025;
        ++gpu_commands_;
        all_gpu_ &= has_gpu;
        comparable_ &= comparable;
        if (events_) {
            const auto source = has_gpu ? OZAKI_METAL_TIME_GPU_COMMAND_BUFFER
                                        : OZAKI_METAL_TIME_COMMAND_BUFFER_WALL;
            event(cmd.stage, source, p, has_gpu ? start_ms : relative(cmd.submit),
                  has_gpu ? end_ms : relative(observed));
        }
    }

    void shape(const ozaki_metal_ctx_t *ctx, const GemmShape &g) {
        if (!profile_) return;
        profile_->stage_counters_available = ctx->stage_counters_available;
        profile_->effective_k_block = g.k_block;
        profile_->k_block_count = 1 + (g.k_pad - 1) / g.k_block;
        profile_->panel_rows = g.panel_rows;
        profile_->panel_count = g.panel_count;
        profile_->slot_count = g.slot_count;
        profile_->tile_m = g.tile_m;
        profile_->tile_n = g.tile_n;
        profile_->tile_simdgroups = g.tile_nsg;
        const uint64_t tiles = (uint64_t)(g.panel_count - 1) * (g.panel_rows_pad / g.tile_m) +
                               (uint64_t)(g.panel(g.panel_count - 1).rows_pad / g.tile_m);
        const uint64_t b_bytes = (uint64_t)g.batch * (uint64_t)g.n_pad * (uint64_t)g.k_pad;
        profile_->b_read_bytes_estimate = b_bytes > UINT64_MAX / tiles ? UINT64_MAX : b_bytes * tiles;
    }

    void finish(const ozaki_metal_ctx_t *ctx, uint64_t workspace) const {
        if (!profile_) return;
        profile_->workspace_bytes = workspace;
        profile_->workspace_reserved_bytes = reserved_workspace(ctx);
        profile_->gemm_gpu_ms = gemm_all_gpu_ ? gemm_gpu_ms_ : 0.0;
        profile_->gemm_gpu_sum_ms = gemm_all_gpu_ ? gemm_gpu_sum_ms_ : 0.0;
        profile_->gemm_wall_ms = gemm_wall_ms_;
        profile_->gpu_timestamps_available = gpu_commands_ != 0 && all_gpu_;
        profile_->gpu_timeline_comparable = gpu_commands_ != 0 && comparable_;
        profile_->native_total_ms = relative(ozaki_mtl_now_ns());
    }

    double legacy_ms = 0.0;

private:
    static bool is_gemm(ozaki_metal_stage_t stage) {
        return stage == OZAKI_METAL_STAGE_GEMM_RAW || stage == OZAKI_METAL_STAGE_GEMM_MOD_U8 ||
               stage == OZAKI_METAL_STAGE_GEMM_MOD_I32;
    }

    double relative(uint64_t t) const { return (double)(t - start_) * 1e-6; }

    void event(ozaki_metal_stage_t stage, ozaki_metal_time_source_t source, const PanelSlice &p,
               double start, double end) const {
        const size_t i = profile_->event_count++;
        if (profile_->events && i < profile_->event_capacity) {
            profile_->events[i] = {stage, source, p.index, p.slot, p.row_begin, p.rows, p.rows_pad,
                                   start, end};
        }
    }

    ozaki_metal_profile_t *profile_;
    uint64_t start_;
    bool events_;
    bool legacy_gpu_;
    size_t gpu_commands_ = 0;
    bool all_gpu_ = true;
    bool comparable_ = true;
    bool gemm_all_gpu_ = true;
    double gemm_gpu_ms_ = 0.0;
    double gemm_gpu_sum_ms_ = 0.0;
    double previous_gemm_start_ = 0.0, previous_gemm_end_ = 0.0;
    bool has_gemm_wall_ = false;
    uint64_t gemm_wall_max_end_ = 0;
    double gemm_wall_ms_ = 0.0;
};

/* The destructing path drains committed work, including any commands for a
 * partially submitted panel. Slot buffers remain owned by the context. */
class PanelQueue {
public:
    PanelQueue(const ozaki_metal_ctx_t *ctx, ProfileRecorder &rec)
        : queue_(ctx->queue), rec_(rec) {}

    ~PanelQueue() {
        for (auto &slot : pending_) {
            for (int i = 0; i < slot.count; ++i) [slot.cmds[i].cb waitUntilCompleted];
        }
    }

    template <typename Encode>
    bool submit(const PanelSlice &p, ozaki_metal_stage_t stage, Encode encode) {
        const bool timed = rec_.tracks(stage);
        const uint64_t begin = timed ? ozaki_mtl_now_ns() : 0;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        if (!cb || !encode(cb) || has_error()) return false;
        auto &slot = pending_[p.slot];
        slot.cmds[slot.count++] = {cb, stage, begin, timed ? ozaki_mtl_now_ns() : 0};
        [cb commit];
        rec_.host(OZAKI_METAL_STAGE_SUBMIT, p, begin);
        return true;
    }

    bool retire(const PanelSlice &p) {
        auto &slot = pending_[p.slot];
        bool ok = true;
        for (int i = 0; i < slot.count; ++i) {
            auto &cmd = slot.cmds[i];
            const uint64_t wait_start = rec_.clock();
            [cmd.cb waitUntilCompleted];
            if (cmd.cb.status == MTLCommandBufferStatusCompleted) {
                if (rec_.tracks(cmd.stage)) rec_.gpu(cmd, p, ozaki_mtl_now_ns());
            } else {
                ok = false;
            }
            rec_.host(OZAKI_METAL_STAGE_WAIT, p, wait_start);
            cmd.cb = nil;
        }
        slot.count = 0;
        return ok;
    }

private:
    bool has_error() const {
        for (const auto &slot : pending_) {
            for (int i = 0; i < slot.count; ++i) {
                if (slot.cmds[i].cb.status == MTLCommandBufferStatusError) return true;
            }
        }
        return false;
    }

    struct Pending {
        int count;
        SubmittedCommand cmds[4]; /* B encode, A encode, GEMM, CRT. */
    };
    Pending pending_[2] = {};
    id<MTLCommandQueue> queue_;
    ProfileRecorder &rec_;
};

static void pad_int8_panel(
    int batch, int src_rows, int row_begin, int rows, int cols, int rows_pad, int cols_pad,
    const int8_t *src, int8_t *dst) {
    const size_t src_plane = (size_t)src_rows * cols;
    const size_t dst_plane = (size_t)rows_pad * cols_pad;
    if (rows != rows_pad || cols != cols_pad) memset(dst, 0, (size_t)batch * dst_plane);
    for (int t = 0; t < batch; ++t) {
        const int8_t *from = src + (size_t)t * src_plane + (size_t)row_begin * cols;
        int8_t *to = dst + (size_t)t * dst_plane;
        if (cols == cols_pad) {
            memcpy(to, from, (size_t)rows * cols);
        } else {
            for (int i = 0; i < rows; ++i) {
                memcpy(to + (size_t)i * cols_pad, from + (size_t)i * cols, (size_t)cols);
            }
        }
    }
}

static void copy_panel_planes(void *dst, int dst_rows, int dst_row_begin, int dst_cols,
                              const void *src, int src_rows, int src_cols, int rows, int batch) {
    auto *out = static_cast<uint8_t *>(dst);
    const auto *in = static_cast<const uint8_t *>(src);
    const size_t dst_plane = (size_t)dst_rows * dst_cols;
    const size_t src_plane = (size_t)src_rows * src_cols;
    for (int t = 0; t < batch; ++t) {
        uint8_t *to = out + (size_t)t * dst_plane + (size_t)dst_row_begin * dst_cols;
        const uint8_t *from = in + (size_t)t * src_plane;
        if (src_cols == dst_cols) {
            memcpy(to, from, (size_t)rows * dst_cols);
        } else {
            for (int i = 0; i < rows; ++i) {
                memcpy(to + (size_t)i * dst_cols, from + (size_t)i * src_cols, (size_t)dst_cols);
            }
        }
    }
}

static void set_moduli(id<MTLBuffer> buf, int batch, const uint16_t *moduli) {
    auto *m = static_cast<uint32_t *>(buf.contents);
    for (int t = 0; t < batch; ++t) m[t] = moduli[t];
}

static bool valid_moduli(int batch, const uint16_t *moduli) {
    if (batch <= 0 || batch > OZAKI_MTL_MAX_MODULI || !moduli) return false;
    for (int t = 0; t < batch; ++t) {
        if (moduli[t] < 2U || moduli[t] > 256U) return false;
    }
    return true;
}

static bool valid_moduli_table(const ozaki_moduli_table_t *table) {
    if (!table || !valid_moduli(table->s, table->m)) return false;
    if (table->M_nlimbs < 1 || table->M_nlimbs >= OZAKI_MTL_MAX_LIMBS) return false;
    if (table->M_half_nlimbs < 0 || table->M_half_nlimbs > table->M_nlimbs) return false;
    for (int t = 0; t < table->s; ++t) {
        if (table->Mi_yi_nlimbs[t] < 0 || table->Mi_yi_nlimbs[t] > table->M_nlimbs) return false;
    }
    return true;
}

static bool raw_legacy_dispatch(const ozaki_metal_ctx_t *ctx, const GemmShape &g,
                                const PanelBuffers &w, int32_t *out, double *wall_ms) {
    const uint64_t start = ozaki_mtl_now_ns();
    auto p = g.params(g.panel(0));
    p.k_len = g.k_pad;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (!cb || !encode_gemm_dispatch(cb, ctx->pso_gemm_raw, ctx->sm, ctx->sn, ctx->nsg,
                                    g.batch, w.a_mod, ctx->buf_B_mod, w.c_raw, nil, p)) {
        return false;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    ctx->last_gemm_pso_name = "mpp_int8_gemm_raw";
    if (wall_ms) *wall_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
    unpad_i32_planes_host(g.batch, g.m, g.n, p.M_pad, p.N_pad,
                          static_cast<const int32_t *>(w.c_raw.contents), out);
    return true;
}

int ozaki_metal_int8_gemm_raw(
    ozaki_metal_ctx_t *ctx, int batch, int M, int N, int K, const int8_t *A_mod,
    const int8_t *B_mod_nk, int32_t *C_raw_i32, double *out_ms) {
    if (!ctx || !A_mod || !B_mod_nk || !C_raw_i32) return -1;
    GemmShape g;
    if (!init_shape(ctx, M, N, K, batch, default_options, g, false, true)) return -1;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();
    @autoreleasepool {
        auto &w = ctx->panels[0];
        uint64_t unused = 0;
        if (!ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {g.batch, g.panel_rows_pad, g.k_pad}, unused) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {g.batch, g.n_pad, g.k_pad}, unused) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_raw, sizeof(int32_t), {g.batch, g.panel_rows_pad, g.n_pad}, unused)) {
            return -2;
        }
        pad_int8_panel(g.batch, M, 0, M, K, g.panel_rows_pad, g.k_pad, A_mod,
                       static_cast<int8_t *>(w.a_mod.contents));
        pad_int8_panel(g.batch, N, 0, N, K, g.n_pad, g.k_pad, B_mod_nk,
                       static_cast<int8_t *>(ctx->buf_B_mod.contents));
        memset(w.c_raw.contents, 0, (size_t)g.batch * g.panel_rows_pad * g.n_pad * sizeof(int32_t));
        if (!raw_legacy_dispatch(ctx, g, w, C_raw_i32, out_ms)) return -3;
    }
    return 0;
}

int ozaki_metal_int8_gemm_profile(
    ozaki_metal_ctx_t *ctx, int batch, int M, int N, int K, const int8_t *A_mod,
    const int8_t *B_mod_nk, const uint16_t *moduli, ozaki_metal_baseline_t kind,
    const ozaki_metal_profile_options_t *options, uint8_t *opt_rem_out,
    ozaki_metal_profile_t *out_profile) {
    if (!ctx || !A_mod || !B_mod_nk || kind < OZAKI_METAL_BASELINE_RAW_I32 ||
        kind > OZAKI_METAL_BASELINE_MOD_I32) return -1;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();
    const uint64_t start = ozaki_mtl_now_ns();
    const auto &opt = options ? *options : default_options;
    const bool modular = kind != OZAKI_METAL_BASELINE_RAW_I32;
    const bool materialized = kind == OZAKI_METAL_BASELINE_MOD_I32;
    const bool split_stages = opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES;
    const auto stage = materialized ? OZAKI_METAL_STAGE_GEMM_MOD_I32 :
        (modular ? OZAKI_METAL_STAGE_GEMM_MOD_U8 : OZAKI_METAL_STAGE_GEMM_RAW);
    ProfileRecorder rec(out_profile, start, opt.collect_timeline, false);
    const PanelSlice all = {-1, -1, 0, M, 0};
    GemmShape g;
    if (!init_shape(ctx, M, N, K, batch, opt, g, true, !modular || materialized) ||
        (modular && !valid_moduli(batch, moduli))) {
        return -1;
    }
    size_t bytes;
    if (!ozaki_mtl_checked_size(SIZE_MAX, 1, {batch, M, K}, bytes) ||
        !ozaki_mtl_checked_size(SIZE_MAX, 1, {batch, N, K}, bytes) ||
        !ozaki_mtl_checked_size(SIZE_MAX, 1, {batch, M, N}, bytes)) return -1;
    rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start);

    uint64_t workspace = 0;
    @autoreleasepool {
        const uint64_t alloc_start = rec.clock();
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {batch, g.n_pad, g.k_pad}, workspace) ||
            (modular && !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t),
                                      {OZAKI_MTL_MAX_MODULI}, workspace))) return -2;
        for (int i = 0; i < g.slot_count; ++i) {
            auto &w = ctx->panels[i];
            if (!ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {batch, g.panel_rows_pad, g.k_pad}, workspace) ||
                (modular && !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {batch, g.panel_rows, N}, workspace)) ||
                ((!modular || materialized) && !ozaki_mtl_alloc_shared(ctx->dev, w.c_raw, sizeof(int32_t),
                                                            {batch, g.panel_rows, N}, workspace))) {
                return -2;
            }
        }
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, alloc_start);
        rec.shape(ctx, g);

        const uint64_t b_start = rec.clock();
        pad_int8_panel(batch, N, 0, N, K, g.n_pad, g.k_pad, B_mod_nk,
                       static_cast<int8_t *>(ctx->buf_B_mod.contents));
        const id<MTLBuffer> m_buf = modular ? ctx->buf_moduli : nil;
        if (modular) set_moduli(m_buf, batch, moduli);
        rec.host(OZAKI_METAL_STAGE_INPUT_COPY, all, b_start);

        PanelQueue queue(ctx, rec);
        auto retire = [&](const PanelSlice &p) {
            if (!queue.retire(p)) return false;
            if (modular && opt_rem_out) {
                const uint64_t t = rec.clock();
                copy_panel_planes(opt_rem_out, M, p.row_begin, N, ctx->panels[p.slot].c_rem.contents,
                                  p.rows, N, p.rows, batch);
                rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
            }
            return true;
        };

        for (int i = 0; i < g.panel_count; ++i) {
            if (!split_stages && i >= g.slot_count && !retire(g.panel(i - g.slot_count))) return -3;
            const PanelSlice p = g.panel(i);
            auto &w = ctx->panels[p.slot];
            const uint64_t t = rec.clock();
            pad_int8_panel(batch, M, p.row_begin, p.rows, K, p.rows_pad, g.k_pad, A_mod,
                           static_cast<int8_t *>(w.a_mod.contents));
            rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
            if (!queue.submit(p, stage, [&](id<MTLCommandBuffer> cb) {
                ozaki_mtl_gemm_params_t gp = g.params(p);
                gp.swizzle_log2 = resolve_effective_swizzle(
                    ctx, 0, false, p.rows, g.n, g.tile_m, g.tile_n);
                return encode_safe_k_blocks(ctx, g.tile, cb, batch, g.k_block, w.a_mod, ctx->buf_B_mod,
                                            modular ? w.c_rem : w.c_raw, m_buf, gp,
                                            materialized ? w.c_raw : nil);
            })) return -3;
            if (split_stages && !retire(p)) return -3;
        }
        if (!split_stages) {
            for (int i = g.panel_count - g.slot_count; i < g.panel_count; ++i) {
                if (!retire(g.panel(i))) return -3;
            }
        }
    }
    rec.finish(ctx, workspace);
    return 0;
}

int ozaki_metal_int8_gemm_mod_u8(
    ozaki_metal_ctx_t *ctx, int batch, int M, int N, int K,
    const int8_t *A_mod, const int8_t *B_mod_nk, const uint16_t *moduli,
    int k_block_size, uint8_t *C_rem_u8, double *out_ms) {
    if (!C_rem_u8) return -1;
    auto opt = default_options;
    opt.k_block_size = k_block_size;
    ozaki_metal_profile_t profile = {};
    const int rc = ozaki_metal_int8_gemm_profile(ctx, batch, M, N, K, A_mod, B_mod_nk, moduli,
                                                OZAKI_METAL_BASELINE_MOD_U8, &opt, C_rem_u8,
                                                out_ms ? &profile : nullptr);
    if (rc == 0 && out_ms) *out_ms = profile.gemm_wall_ms;
    return rc;
}

static void encode_cpu_padded(int rows, int cols, int rows_pad, int cols_pad, size_t row_stride,
                              size_t col_stride, const double *x, const int32_t *shifts,
                              const ozaki_moduli_table_t *table, int8_t *out) {
    const size_t plane = (size_t)rows_pad * cols_pad;
    const int s = table->s;
    if (rows != rows_pad || cols != cols_pad) memset(out, 0, (size_t)s * plane);
    const int chunk = 16;
    ozaki_cpu_dispatch_apply(((size_t)rows + chunk - 1) / chunk, ^(size_t task) {
        const int row0 = (int)(task * chunk);
        const int row_end = row0 + std::min(chunk, rows - row0);
        for (int row = row0; row < row_end; ++row) {
            const double *in = x + (size_t)row * row_stride;
            for (int col = 0; col < cols; ++col) {
                int8_t encoded[OZAKI_MAX_MODULI] = {};
                ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(in[(size_t)col * col_stride]),
                                           shifts[row], s, table->m, encoded, nullptr, nullptr, nullptr);
                for (int t = 0; t < s; ++t) {
                    out[(size_t)t * plane + (size_t)row * cols_pad + col] = encoded[t];
                }
            }
        }
    });
}

static bool encode_fp64_gpu(
    id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso, id<MTLBuffer> input,
    size_t input_offset, id<MTLBuffer> shifts, size_t shifts_offset, id<MTLBuffer> output,
    id<MTLBuffer> moduli, const ozaki_mtl_encode_params_t &p) {
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:input offset:input_offset atIndex:0];
    [enc setBuffer:shifts offset:shifts_offset atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBuffer:moduli offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p.cols_pad + 15) / 16,
                                          ((NSUInteger)p.rows_pad + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    return true;
}

static ozaki_crt_mode_t select_crt_mode(
    const ozaki_moduli_table_t *table, ozaki_crt_mode_t requested, bool gpu) {
    if (gpu && requested == OZAKI_CRT_EXACT_INT) return OZAKI_CRT_LIMB16;
    if ((requested == OZAKI_CRT_FIXED_MOD1_96 && !ozaki_fixed_mod1_is_exact_safe(table, 3)) ||
        (requested == OZAKI_CRT_FIXED_MOD1_128 && !ozaki_fixed_mod1_is_exact_safe(table, 4))) {
        return OZAKI_CRT_LIMB16;
    }
    return requested;
}

static bool encode_crt_gpu(const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                            const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
                            const PanelSlice &panel, ozaki_crt_mode_t mode,
                            const ozaki_mtl_crt_params_t &p,
                            id<MTLBuffer> nu_buf = nil,
                            size_t nu_offset = 0) {
    id<MTLComputePipelineState> pso = ctx->pso_crt_limb16;
    if (mode == OZAKI_CRT_FIXED_MOD1_96) pso = ctx->pso_crt_mod96;
    if (mode == OZAKI_CRT_FIXED_MOD1_128) pso = ctx->pso_crt_mod128;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
    [enc setBuffer:(nu_buf ? nu_buf : ctx->buf_nu) offset:nu_offset atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(p.N, p.M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    return true;
}

static constexpr uint32_t kStdModuli24[24] = {
    256u, 255u, 253u, 251u, 247u, 239u, 233u, 229u,
    227u, 223u, 217u, 211u, 199u, 197u, 193u, 191u,
    181u, 179u, 173u, 167u, 163u, 157u, 151u, 149u
};

static inline int const_crt_slot_index(int s) {
    if (s >= 8 && s <= 12) return s - 8;         /* 0..4:  s=8..12 (Ozaki-II IR) */
    if (s >= 14 && s <= 24) return (s - 14) + 5; /* 5..15: s=14..24 (HPL/FP64/high-s) */
    return -1;
}

static uint32_t standard_moduli_tag_u32(int s, const uint32_t *m) {
    if (!m || const_crt_slot_index(s) < 0) return 0u;
    for (int i = 0; i < s; ++i) {
        if (m[i] != kStdModuli24[i]) return 0u;
    }
    return (uint32_t)s;
}

static uint32_t standard_moduli_tag_u16(int s, const uint16_t *m) {
    if (!m || const_crt_slot_index(s) < 0) return 0u;
    for (int i = 0; i < s; ++i) {
        if ((uint32_t)m[i] != kStdModuli24[i]) return 0u;
    }
    return (uint32_t)s;
}

static inline bool is_std_const_crt_limbs(int s, int m_nlimbs) {
    return (s == 8  && m_nlimbs == 4)  ||
           (s == 9  && m_nlimbs == 5)  ||
           (s == 10 && m_nlimbs == 5)  ||
           (s == 11 && m_nlimbs == 6)  ||
           (s == 12 && m_nlimbs == 6)  ||
           (s == 14 && m_nlimbs == 7)  ||
           (s == 15 && m_nlimbs == 8)  ||
           (s == 16 && m_nlimbs == 8)  ||
           (s == 17 && m_nlimbs == 9)  ||
           (s == 18 && m_nlimbs == 9)  ||
           (s == 19 && m_nlimbs == 10) ||
           (s == 20 && m_nlimbs == 10) ||
           (s == 21 && m_nlimbs == 11) ||
           (s == 22 && m_nlimbs == 11) ||
           (s == 23 && m_nlimbs == 12) ||
           (s == 24 && m_nlimbs == 12);
}

static inline bool env_crt_high_s_vec2() {
    const char *v = getenv("OZAKI_CRT_HIGH_S_VEC2");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F');
}

/* Lazy high-s (s in {19..24}) CRT library compiler (called under ctx->mutex)
 * so ozaki_metal_create() compiles only lib_crt (s <= 18) and chdir("/") after
 * context creation remains safe via canonical ctx->shader_dir. */
static id<MTLLibrary> ensure_crt_high_s_lib(const ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev) return nil;
    if (ctx->lib_crt_high_s_checked) {
        return ctx->lib_crt_high_s;
    }
    ctx->lib_crt_high_s_checked = true;
    if (ctx->shader_dir.empty()) return nil;
    std::string shared_hdr;
    const std::string shared_path = ctx->shader_dir + "/../ozaki_metal_shared.h";
    if (!ozaki_mtl_read_file_str(shared_path, shared_hdr)) {
        return nil;
    }
    std::string src, err;
    if (!load_and_preprocess_metal(ctx->shader_dir, "ozaki_crt_high_s.metal", shared_hdr, src, err)) {
        return nil;
    }
    ctx->lib_crt_high_s = compile_lib_from_src(ctx->dev, src, nil, err);
    return ctx->lib_crt_high_s;
}

/* Lazy per-s CRT PSO compiler (called under ctx->mutex) so ozaki_metal_create
 * never pays upfront Apple10 compilation for unused s or general-alpha kernels. */
static id<MTLComputePipelineState> lazy_crt_pso(
    const ozaki_metal_ctx_t *ctx,
    bool high_s,
    id<MTLComputePipelineState> __strong &slot,
    bool &checked,
    const char *fn_name) {
    if (!checked) {
        checked = true;
        id<MTLLibrary> lib = high_s ? ensure_crt_high_s_lib(ctx) : (ctx ? ctx->lib_crt : nil);
        if (ctx && ctx->dev && lib && fn_name) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (fn) {
                slot = [ctx->dev newComputePipelineStateWithFunction:fn error:nullptr];
            }
        }
    }
    return slot;
}

static id<MTLComputePipelineState> get_crt_const_vec4_pso(
    const ozaki_metal_ctx_t *ctx, int s_idx, bool guarded) {
    if (!ctx || s_idx < 0 || s_idx >= ozaki_metal_ctx::kConstCrtSlots) return nil;
    static const char *kNames[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_s8_u2",
        "crt_limb16_const_vec4_s9_u2",  "crt_limb16_const_vec4_s10_u2",
        "crt_limb16_const_vec4_s11_u2", "crt_limb16_const_vec4_s12_u2",
        "crt_limb16_const_vec4_s14_u2", "crt_limb16_const_vec4_s15_u2",
        "crt_limb16_const_vec4_s16_u2", "crt_limb16_const_vec4_s17_u2",
        "crt_limb16_const_vec4_s18_u2", "crt_limb16_const_vec4_s19_u2",
        "crt_limb16_const_vec4_s20_u2", "crt_limb16_const_vec4_s21_u2",
        "crt_limb16_const_vec4_s22_u2", "crt_limb16_const_vec4_s23_u2",
        "crt_limb16_const_vec4_s24_u2"
    };
    static const char *kGrdNames[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_s8_guarded_u2",
        "crt_limb16_const_vec4_s9_guarded_u2",  "crt_limb16_const_vec4_s10_guarded_u2",
        "crt_limb16_const_vec4_s11_guarded_u2", "crt_limb16_const_vec4_s12_guarded_u2",
        "crt_limb16_const_vec4_s14_guarded_u2", "crt_limb16_const_vec4_s15_guarded_u2",
        "crt_limb16_const_vec4_s16_guarded_u2", "crt_limb16_const_vec4_s17_guarded_u2",
        "crt_limb16_const_vec4_s18_guarded_u2", "crt_limb16_const_vec4_s19_guarded_u2",
        "crt_limb16_const_vec4_s20_guarded_u2", "crt_limb16_const_vec4_s21_guarded_u2",
        "crt_limb16_const_vec4_s22_guarded_u2", "crt_limb16_const_vec4_s23_guarded_u2",
        "crt_limb16_const_vec4_s24_guarded_u2"
    };
    const bool high_s = (s_idx >= ozaki_metal_ctx::kLowSConstCrtSlots);
    return guarded
        ? lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_guarded[s_idx],
                       ctx->crt_const_vec4_grd_checked[s_idx], kGrdNames[s_idx])
        : lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4[s_idx],
                       ctx->crt_const_vec4_checked[s_idx], kNames[s_idx]);
}

static id<MTLComputePipelineState> get_crt_const_vec2_high_s_pso(
    const ozaki_metal_ctx_t *ctx, int s, bool guarded) {
    if (!ctx || s < 19 || s > 24) return nil;
    const int idx = s - 19;
    static const char *kNames[ozaki_metal_ctx::kHighSVec2Slots] = {
        "crt_limb16_const_vec2_s19_u2", "crt_limb16_const_vec2_s20_u2",
        "crt_limb16_const_vec2_s21_u2", "crt_limb16_const_vec2_s22_u2",
        "crt_limb16_const_vec2_s23_u2", "crt_limb16_const_vec2_s24_u2"
    };
    static const char *kGrdNames[ozaki_metal_ctx::kHighSVec2Slots] = {
        "crt_limb16_const_vec2_s19_guarded_u2", "crt_limb16_const_vec2_s20_guarded_u2",
        "crt_limb16_const_vec2_s21_guarded_u2", "crt_limb16_const_vec2_s22_guarded_u2",
        "crt_limb16_const_vec2_s23_guarded_u2", "crt_limb16_const_vec2_s24_guarded_u2"
    };
    return guarded
        ? lazy_crt_pso(ctx, true, ctx->pso_crt_const_vec2_high_s_guarded[idx],
                       ctx->crt_const_vec2_high_s_grd_checked[idx], kGrdNames[idx])
        : lazy_crt_pso(ctx, true, ctx->pso_crt_const_vec2_high_s[idx],
                       ctx->crt_const_vec2_high_s_checked[idx], kNames[idx]);
}

static id<MTLComputePipelineState> get_crt_const_vec4_ep_pso(
    const ozaki_metal_ctx_t *ctx, int s_idx, bool guarded, bool pow2, bool upper) {
    if (!ctx || s_idx < 0 || s_idx >= ozaki_metal_ctx::kConstCrtSlots) return nil;
    static const char *kPow2[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_ep_pow2_s8_u2",
        "crt_limb16_const_vec4_ep_pow2_s9_u2",  "crt_limb16_const_vec4_ep_pow2_s10_u2",
        "crt_limb16_const_vec4_ep_pow2_s11_u2", "crt_limb16_const_vec4_ep_pow2_s12_u2",
        "crt_limb16_const_vec4_ep_pow2_s14_u2", "crt_limb16_const_vec4_ep_pow2_s15_u2",
        "crt_limb16_const_vec4_ep_pow2_s16_u2", "crt_limb16_const_vec4_ep_pow2_s17_u2",
        "crt_limb16_const_vec4_ep_pow2_s18_u2", "crt_limb16_const_vec4_ep_pow2_s19_u2",
        "crt_limb16_const_vec4_ep_pow2_s20_u2", "crt_limb16_const_vec4_ep_pow2_s21_u2",
        "crt_limb16_const_vec4_ep_pow2_s22_u2", "crt_limb16_const_vec4_ep_pow2_s23_u2",
        "crt_limb16_const_vec4_ep_pow2_s24_u2"
    };
    static const char *kPow2G[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_ep_pow2_s8_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s9_guarded_u2",  "crt_limb16_const_vec4_ep_pow2_s10_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s11_guarded_u2", "crt_limb16_const_vec4_ep_pow2_s12_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s14_guarded_u2", "crt_limb16_const_vec4_ep_pow2_s15_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s16_guarded_u2", "crt_limb16_const_vec4_ep_pow2_s17_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s18_guarded_u2", "crt_limb16_const_vec4_ep_pow2_s19_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s20_guarded_u2", "crt_limb16_const_vec4_ep_pow2_s21_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s22_guarded_u2", "crt_limb16_const_vec4_ep_pow2_s23_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_s24_guarded_u2"
    };
    static const char *kPow2U[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_ep_pow2_upper_s8_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s9_u2",  "crt_limb16_const_vec4_ep_pow2_upper_s10_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s11_u2", "crt_limb16_const_vec4_ep_pow2_upper_s12_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s14_u2", "crt_limb16_const_vec4_ep_pow2_upper_s15_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s16_u2", "crt_limb16_const_vec4_ep_pow2_upper_s17_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s18_u2", "crt_limb16_const_vec4_ep_pow2_upper_s19_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s20_u2", "crt_limb16_const_vec4_ep_pow2_upper_s21_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s22_u2", "crt_limb16_const_vec4_ep_pow2_upper_s23_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s24_u2"
    };
    static const char *kPow2UG[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_ep_pow2_upper_s8_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s9_guarded_u2",  "crt_limb16_const_vec4_ep_pow2_upper_s10_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s11_guarded_u2", "crt_limb16_const_vec4_ep_pow2_upper_s12_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s14_guarded_u2", "crt_limb16_const_vec4_ep_pow2_upper_s15_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s16_guarded_u2", "crt_limb16_const_vec4_ep_pow2_upper_s17_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s18_guarded_u2", "crt_limb16_const_vec4_ep_pow2_upper_s19_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s20_guarded_u2", "crt_limb16_const_vec4_ep_pow2_upper_s21_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s22_guarded_u2", "crt_limb16_const_vec4_ep_pow2_upper_s23_guarded_u2",
        "crt_limb16_const_vec4_ep_pow2_upper_s24_guarded_u2"
    };
    static const char *kGen[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_epilogue_s8_u2",
        "crt_limb16_const_vec4_epilogue_s9_u2",  "crt_limb16_const_vec4_epilogue_s10_u2",
        "crt_limb16_const_vec4_epilogue_s11_u2", "crt_limb16_const_vec4_epilogue_s12_u2",
        "crt_limb16_const_vec4_epilogue_s14_u2", "crt_limb16_const_vec4_epilogue_s15_u2",
        "crt_limb16_const_vec4_epilogue_s16_u2", "crt_limb16_const_vec4_epilogue_s17_u2",
        "crt_limb16_const_vec4_epilogue_s18_u2", "crt_limb16_const_vec4_epilogue_s19_u2",
        "crt_limb16_const_vec4_epilogue_s20_u2", "crt_limb16_const_vec4_epilogue_s21_u2",
        "crt_limb16_const_vec4_epilogue_s22_u2", "crt_limb16_const_vec4_epilogue_s23_u2",
        "crt_limb16_const_vec4_epilogue_s24_u2"
    };
    static const char *kGenG[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_epilogue_s8_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s9_guarded_u2",  "crt_limb16_const_vec4_epilogue_s10_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s11_guarded_u2", "crt_limb16_const_vec4_epilogue_s12_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s14_guarded_u2", "crt_limb16_const_vec4_epilogue_s15_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s16_guarded_u2", "crt_limb16_const_vec4_epilogue_s17_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s18_guarded_u2", "crt_limb16_const_vec4_epilogue_s19_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s20_guarded_u2", "crt_limb16_const_vec4_epilogue_s21_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s22_guarded_u2", "crt_limb16_const_vec4_epilogue_s23_guarded_u2",
        "crt_limb16_const_vec4_epilogue_s24_guarded_u2"
    };
    static const char *kGenU[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_epilogue_upper_s8_u2",
        "crt_limb16_const_vec4_epilogue_upper_s9_u2",  "crt_limb16_const_vec4_epilogue_upper_s10_u2",
        "crt_limb16_const_vec4_epilogue_upper_s11_u2", "crt_limb16_const_vec4_epilogue_upper_s12_u2",
        "crt_limb16_const_vec4_epilogue_upper_s14_u2", "crt_limb16_const_vec4_epilogue_upper_s15_u2",
        "crt_limb16_const_vec4_epilogue_upper_s16_u2", "crt_limb16_const_vec4_epilogue_upper_s17_u2",
        "crt_limb16_const_vec4_epilogue_upper_s18_u2", "crt_limb16_const_vec4_epilogue_upper_s19_u2",
        "crt_limb16_const_vec4_epilogue_upper_s20_u2", "crt_limb16_const_vec4_epilogue_upper_s21_u2",
        "crt_limb16_const_vec4_epilogue_upper_s22_u2", "crt_limb16_const_vec4_epilogue_upper_s23_u2",
        "crt_limb16_const_vec4_epilogue_upper_s24_u2"
    };
    static const char *kGenUG[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_vec4_epilogue_upper_s8_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s9_guarded_u2",  "crt_limb16_const_vec4_epilogue_upper_s10_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s11_guarded_u2", "crt_limb16_const_vec4_epilogue_upper_s12_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s14_guarded_u2", "crt_limb16_const_vec4_epilogue_upper_s15_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s16_guarded_u2", "crt_limb16_const_vec4_epilogue_upper_s17_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s18_guarded_u2", "crt_limb16_const_vec4_epilogue_upper_s19_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s20_guarded_u2", "crt_limb16_const_vec4_epilogue_upper_s21_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s22_guarded_u2", "crt_limb16_const_vec4_epilogue_upper_s23_guarded_u2",
        "crt_limb16_const_vec4_epilogue_upper_s24_guarded_u2"
    };
    const bool high_s = (s_idx >= ozaki_metal_ctx::kLowSConstCrtSlots);
    if (pow2 && !upper) {
        return guarded
            ? lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_pow2_guarded[s_idx],
                           ctx->crt_const_vec4_ep_pow2_grd_checked[s_idx], kPow2G[s_idx])
            : lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_pow2[s_idx],
                           ctx->crt_const_vec4_ep_pow2_checked[s_idx], kPow2[s_idx]);
    }
    if (pow2 && upper) {
        return guarded
            ? lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_pow2_upper_guarded[s_idx],
                           ctx->crt_const_vec4_ep_pow2_upper_grd_checked[s_idx], kPow2UG[s_idx])
            : lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_pow2_upper[s_idx],
                           ctx->crt_const_vec4_ep_pow2_upper_checked[s_idx], kPow2U[s_idx]);
    }
    if (!upper) {
        return guarded
            ? lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_guarded[s_idx],
                           ctx->crt_const_vec4_ep_grd_checked[s_idx], kGenG[s_idx])
            : lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep[s_idx],
                           ctx->crt_const_vec4_ep_checked[s_idx], kGen[s_idx]);
    }
    return guarded
        ? lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_upper_guarded[s_idx],
                       ctx->crt_const_vec4_ep_upper_grd_checked[s_idx], kGenUG[s_idx])
        : lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_vec4_ep_upper[s_idx],
                       ctx->crt_const_vec4_ep_upper_checked[s_idx], kGenU[s_idx]);
}

static id<MTLComputePipelineState> get_crt_const_colmajor_ep_pow2_pso(
    const ozaki_metal_ctx_t *ctx, int s_idx, bool guarded) {
    if (!ctx || s_idx < 0 || s_idx >= ozaki_metal_ctx::kConstCrtSlots) return nil;
    static const char *kCol[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_colmajor_ep_pow2_s8_u2",
        "crt_limb16_const_colmajor_ep_pow2_s9_u2",  "crt_limb16_const_colmajor_ep_pow2_s10_u2",
        "crt_limb16_const_colmajor_ep_pow2_s11_u2", "crt_limb16_const_colmajor_ep_pow2_s12_u2",
        "crt_limb16_const_colmajor_ep_pow2_s14_u2", "crt_limb16_const_colmajor_ep_pow2_s15_u2",
        "crt_limb16_const_colmajor_ep_pow2_s16_u2", "crt_limb16_const_colmajor_ep_pow2_s17_u2",
        "crt_limb16_const_colmajor_ep_pow2_s18_u2", "crt_limb16_const_colmajor_ep_pow2_s19_u2",
        "crt_limb16_const_colmajor_ep_pow2_s20_u2", "crt_limb16_const_colmajor_ep_pow2_s21_u2",
        "crt_limb16_const_colmajor_ep_pow2_s22_u2", "crt_limb16_const_colmajor_ep_pow2_s23_u2",
        "crt_limb16_const_colmajor_ep_pow2_s24_u2"
    };
    static const char *kColG[ozaki_metal_ctx::kConstCrtSlots] = {
        "crt_limb16_const_colmajor_ep_pow2_s8_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s9_guarded_u2",  "crt_limb16_const_colmajor_ep_pow2_s10_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s11_guarded_u2", "crt_limb16_const_colmajor_ep_pow2_s12_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s14_guarded_u2", "crt_limb16_const_colmajor_ep_pow2_s15_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s16_guarded_u2", "crt_limb16_const_colmajor_ep_pow2_s17_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s18_guarded_u2", "crt_limb16_const_colmajor_ep_pow2_s19_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s20_guarded_u2", "crt_limb16_const_colmajor_ep_pow2_s21_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s22_guarded_u2", "crt_limb16_const_colmajor_ep_pow2_s23_guarded_u2",
        "crt_limb16_const_colmajor_ep_pow2_s24_guarded_u2"
    };
    const bool high_s = (s_idx >= ozaki_metal_ctx::kLowSConstCrtSlots);
    return guarded
        ? lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_colmajor_ep_pow2_guarded[s_idx],
                       ctx->crt_const_colmajor_ep_pow2_grd_checked[s_idx], kColG[s_idx])
        : lazy_crt_pso(ctx, high_s, ctx->pso_crt_const_colmajor_ep_pow2[s_idx],
                       ctx->crt_const_colmajor_ep_pow2_checked[s_idx], kCol[s_idx]);
}

/* Internal K-chunk descriptor matching ozaki_mtl_encode_kchunk_params_t in ozaki_encode.metal. */
struct ozaki_mtl_encode_kchunk_params_t {
    int32_t  rows;
    int32_t  cols;
    int32_t  rows_pad;
    int32_t  cols_pad;
    int32_t  s;
    uint32_t std_mod_tag;
    uint32_t vec_stride;
    uint32_t elem_stride;
    uint32_t k_offset;
    uint32_t k_chunk_len;
};
static_assert(sizeof(ozaki_mtl_encode_kchunk_params_t) == 40,
              "ozaki_mtl_encode_kchunk_params_t size mismatch");

static bool encode_crt_fast_gpu(const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                                const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
                                const PanelSlice &panel, ozaki_crt_mode_t mode,
                                const ozaki_mtl_crt_params_t &p,
                                id<MTLBuffer> status_flag = nil,
                                id<MTLBuffer> nu_buf = nil,
                                id<MTLBuffer> mu_buf = nil,
                                size_t nu_offset = 0) {
    id<MTLBuffer> active_mu = mu_buf ? mu_buf : ctx->buf_mu;
    id<MTLBuffer> active_nu = nu_buf ? nu_buf : ctx->buf_nu;
    const bool std_limbs = is_std_const_crt_limbs(p.s, p.M_nlimbs);
    const bool std_limbs_vec2 = (p.s == 14 && p.M_nlimbs == 7) ||
                                (p.s == 15 && p.M_nlimbs == 8) ||
                                (p.s == 16 && p.M_nlimbs == 8);
    const bool std_mod_match = std_limbs && (standard_moduli_tag_u32(p.s, p.m) == (uint32_t)p.s);
    const bool can_const_vec4 = (mode == OZAKI_CRT_LIMB16) && (p.M > 0) && (p.N >= 4) &&
                                ((p.N & 3) == 0) && ((c_offset & 15u) == 0u) &&
                                ((nu_offset & 15u) == 0u) && std_mod_match;
    const bool can_const_vec2_high_s = (mode == OZAKI_CRT_LIMB16) && (p.s >= 19 && p.s <= 24) &&
                                       (p.M > 0) && (p.N >= 2) && ((p.N & 1) == 0) &&
                                       ((c_offset & 15u) == 0u) && ((nu_offset & 7u) == 0u) &&
                                       std_mod_match;
    const bool prefer_high_s_vec2 = can_const_vec2_high_s && env_crt_high_s_vec2();
    const bool can_vec2 = (mode == OZAKI_CRT_LIMB16) && (p.M > 0) && (p.N >= 2) &&
                          ((p.N & 1) == 0) && ((c_offset & 15u) == 0u) &&
                          ((nu_offset & 7u) == 0u) && std_limbs_vec2;
    const int s_idx = const_crt_slot_index(p.s);
    if (status_flag) {
        if (mode != OZAKI_CRT_LIMB16 || !ctx->pso_crt_limb16_fast_guarded) return false;
        id<MTLComputePipelineState> pso_cv2 = prefer_high_s_vec2
            ? get_crt_const_vec2_high_s_pso(ctx, p.s, true) : nil;
        bool use_const_vec2 = prefer_high_s_vec2 && pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
        id<MTLComputePipelineState> pso_v4 = (!use_const_vec2 && can_const_vec4)
            ? get_crt_const_vec4_pso(ctx, s_idx, true) : nil;
        const bool use_vec4 = !use_const_vec2 && can_const_vec4 && pso_v4 &&
                              pso_v4.maxTotalThreadsPerThreadgroup >= 128;
        if (!use_const_vec2 && !use_vec4 && can_const_vec2_high_s && !prefer_high_s_vec2) {
            pso_cv2 = get_crt_const_vec2_high_s_pso(ctx, p.s, true);
            use_const_vec2 = pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
        }
        const bool use_vec2 = !use_const_vec2 && !use_vec4 && can_vec2 &&
                              ctx->pso_crt_limb16_fast_vec2_guarded &&
                              ctx->pso_crt_limb16_fast_vec2_guarded.maxTotalThreadsPerThreadgroup >= 256;
        id<MTLComputePipelineState> pso = use_const_vec2
            ? pso_cv2
            : (use_vec4 ? pso_v4
                        : (use_vec2 ? ctx->pso_crt_limb16_fast_vec2_guarded : ctx->pso_crt_limb16_fast_guarded));
        const NSUInteger min_tg = (use_const_vec2 || use_vec4) ? 128 : 256;
        if (pso.maxTotalThreadsPerThreadgroup < min_tg) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
        [enc setBuffer:active_nu offset:nu_offset atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBuffer:status_flag offset:0 atIndex:5];
        if (use_const_vec2 || use_vec4) {
            const NSUInteger gx = use_const_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)(p.N >> 2);
            const MTLSize tg = (gx >= 128) ? MTLSizeMake(128, 1, 1) : MTLSizeMake(32, 4, 1);
            [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1) threadsPerThreadgroup:tg];
        } else {
            const NSUInteger gx = use_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)p.N;
            [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        [enc endEncoding];
        return true;
    }
    if (mode != OZAKI_CRT_LIMB16 || !ctx->pso_crt_limb16_fast) {
        return encode_crt_gpu(ctx, cb, w, c_buf, c_offset, panel, mode, p, active_nu, nu_offset);
    }
    id<MTLComputePipelineState> pso_cv2 = prefer_high_s_vec2
        ? get_crt_const_vec2_high_s_pso(ctx, p.s, false) : nil;
    bool use_const_vec2 = prefer_high_s_vec2 && pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
    id<MTLComputePipelineState> pso_v4 = (!use_const_vec2 && can_const_vec4)
        ? get_crt_const_vec4_pso(ctx, s_idx, false) : nil;
    const bool use_vec4 = !use_const_vec2 && can_const_vec4 && pso_v4 &&
                          pso_v4.maxTotalThreadsPerThreadgroup >= 128;
    if (!use_const_vec2 && !use_vec4 && can_const_vec2_high_s && !prefer_high_s_vec2) {
        pso_cv2 = get_crt_const_vec2_high_s_pso(ctx, p.s, false);
        use_const_vec2 = pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
    }
    const bool use_vec2 = !use_const_vec2 && !use_vec4 && can_vec2 &&
                          ctx->pso_crt_limb16_fast_vec2 &&
                          ctx->pso_crt_limb16_fast_vec2.maxTotalThreadsPerThreadgroup >= 256;
    id<MTLComputePipelineState> pso = use_const_vec2
        ? pso_cv2
        : (use_vec4 ? pso_v4
                    : (use_vec2 ? ctx->pso_crt_limb16_fast_vec2 : ctx->pso_crt_limb16_fast));
    const NSUInteger min_tg = (use_const_vec2 || use_vec4) ? 128 : 256;
    if (pso.maxTotalThreadsPerThreadgroup < min_tg) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
    [enc setBuffer:active_nu offset:nu_offset atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    if (use_const_vec2 || use_vec4) {
        const NSUInteger gx = use_const_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)(p.N >> 2);
        const MTLSize tg = (gx >= 128) ? MTLSizeMake(128, 1, 1) : MTLSizeMake(32, 4, 1);
        [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1) threadsPerThreadgroup:tg];
    } else {
        const NSUInteger gx = use_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)p.N;
        [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1)
       threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    [enc endEncoding];
    return true;
}

static bool dispatch_operand_strided_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    int rows, int cols, int rows_pad, int cols_pad, int s,
    id<MTLBuffer> input, size_t input_offset,
    uint32_t vec_stride, uint32_t elem_stride,
    id<MTLBuffer> shifts, size_t shifts_offset, id<MTLBuffer> output,
    id<MTLBuffer> status_flag = nil) {
    uint32_t std_tag = 0u;
    if (const_crt_slot_index(s) >= 0 && ctx->buf_moduli && ctx->buf_moduli.contents &&
        ctx->buf_moduli.length >= (size_t)s * sizeof(uint32_t)) {
        std_tag = standard_moduli_tag_u32(
            s, static_cast<const uint32_t *>(ctx->buf_moduli.contents));
    }
    const ozaki_mtl_encode_strided_params_t ep = {
        rows, cols, rows_pad, cols_pad, s, (int32_t)std_tag, vec_stride, elem_stride
    };
    const bool can_vec4 = ((cols_pad & 3) == 0);
    if (elem_stride == 1u) {
        id<MTLComputePipelineState> pso = status_flag
            ? ctx->pso_encode_direct_vec4_guarded : ctx->pso_encode_direct_vec4;
        if (can_vec4 && pso && pso.maxTotalThreadsPerThreadgroup >= 128) {
            const NSUInteger cols_c4 = (NSUInteger)(cols_pad >> 2);
            [enc setComputePipelineState:pso];
            [enc setBuffer:input offset:input_offset atIndex:0];
            [enc setBuffer:shifts offset:shifts_offset atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((cols_c4 + 31) / 32,
                                                  ((NSUInteger)rows_pad + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return true;
        }
        if (status_flag) return false;
        if (!ctx->pso_encode_direct_strided ||
            ctx->pso_encode_direct_strided.maxTotalThreadsPerThreadgroup < 256) return false;
        [enc setComputePipelineState:ctx->pso_encode_direct_strided];
        [enc setBuffer:input offset:input_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 15) / 16,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    id<MTLComputePipelineState> pso_tr128 = status_flag
        ? ctx->pso_encode_trans_vec4_128_guarded : ctx->pso_encode_trans_vec4_128;
    if (can_vec4 && pso_tr128 && pso_tr128.maxTotalThreadsPerThreadgroup >= 256) {
        [enc setComputePipelineState:pso_tr128];
        [enc setBuffer:input offset:input_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 127) / 128,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return true;
    }
    if (status_flag) return false;
    if (can_vec4 && ctx->pso_encode_trans_vec4 &&
        ctx->pso_encode_trans_vec4.maxTotalThreadsPerThreadgroup >= 256) {
        [enc setComputePipelineState:ctx->pso_encode_trans_vec4];
        [enc setBuffer:input offset:input_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 63) / 64,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    if (!ctx->pso_encode_trans_strided ||
        ctx->pso_encode_trans_strided.maxTotalThreadsPerThreadgroup < 256) return false;
    [enc setComputePipelineState:ctx->pso_encode_trans_strided];
    [enc setBuffer:input offset:input_offset atIndex:0];
    [enc setBuffer:shifts offset:shifts_offset atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 15) / 16,
                                          ((NSUInteger)rows_pad + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    return true;
}

static bool encode_ab_concurrent_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    int b_rows, int b_cols, int b_rows_pad, int b_cols_pad, int s,
    id<MTLBuffer> b_in, size_t b_off, uint32_t b_vec, uint32_t b_elem,
    id<MTLBuffer> b_shifts, size_t b_shifts_off, id<MTLBuffer> b_out,
    int a_rows, int a_cols, int a_rows_pad, int a_cols_pad,
    id<MTLBuffer> a_in, size_t a_off, uint32_t a_vec, uint32_t a_elem,
    id<MTLBuffer> a_shifts, size_t a_shifts_off, id<MTLBuffer> a_out,
    id<MTLBuffer> status_flag = nil) {
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) return false;
    const bool ok_b = dispatch_operand_strided_enc(
        ctx, enc, b_rows, b_cols, b_rows_pad, b_cols_pad, s,
        b_in, b_off, b_vec, b_elem, b_shifts, b_shifts_off, b_out, status_flag);
    const bool ok_a = ok_b && dispatch_operand_strided_enc(
        ctx, enc, a_rows, a_cols, a_rows_pad, a_cols_pad, s,
        a_in, a_off, a_vec, a_elem, a_shifts, a_shifts_off, a_out, status_flag);
    [enc endEncoding];
    return ok_a;
}

static bool valid_trace(const ozaki_trace_t *trace, const GemmShape &g) {
    return !trace || (trace->M == g.m && trace->N == g.n && trace->K == g.k && trace->s == g.batch &&
                      trace->mu_A && trace->nu_B && trace->A_mod && trace->B_mod &&
                      trace->C_rem && trace->C_layer3);
}

static bool valid_samples(const ozaki_metal_point_samples_t *samples, const GemmShape &g) {
    if (!samples || samples->count == 0) return true;
    if (!samples->row_indices || !samples->col_indices || samples->count > SIZE_MAX / (size_t)g.batch) {
        return false;
    }
    for (size_t i = 0; i < samples->count; ++i) {
        const int row = samples->row_indices[i];
        const int col = samples->col_indices[i];
        if (row < 0 || row >= g.m || col < 0 || col >= g.n) return false;
    }
    return true;
}

static void collect_samples(const ozaki_metal_point_samples_t &samples, const GemmShape &g,
                            const PanelSlice &p, const int32_t *mu, const int32_t *nu,
                            const uint8_t *rem) {
    for (size_t i = 0; i < samples.count; ++i) {
        const int row = samples.row_indices[i];
        if (row < p.row_begin || row >= p.row_begin + p.rows) continue;
        const int col = samples.col_indices[i];
        if (samples.mu) samples.mu[i] = mu[row];
        if (samples.nu) samples.nu[i] = nu[col];
        if (samples.remainders) {
            for (int t = 0; t < g.batch; ++t) {
                samples.remainders[i * (size_t)g.batch + t] =
                    rem[((size_t)t * p.rows + row - p.row_begin) * g.n + col];
            }
        }
    }
}

static int run_metal_dgemm(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, const double *A, const double *B, double *C,
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t scale_mode, ozaki_crt_mode_t crt_mode,
    const ozaki_metal_profile_options_t &opt, bool prefer_gpu_crt, bool use_trace_shifts,
    ozaki_trace_t *trace, const ozaki_metal_point_samples_t *points, int32_t *raw_trace,
    ozaki_metal_profile_t *profile, double *legacy_ms) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();
    const uint64_t start = ozaki_mtl_now_ns();
    if (!A || !B || !C || !valid_moduli_table(table) ||
        scale_mode < OZAKI_SCALE_FAST || scale_mode > OZAKI_SCALE_ACCU ||
        crt_mode < OZAKI_CRT_EXACT_INT || crt_mode > OZAKI_CRT_DF32 ||
        opt.scale_backend < OZAKI_METAL_CPU || opt.scale_backend > OZAKI_METAL_GPU ||
        opt.encode_backend < OZAKI_METAL_CPU || opt.encode_backend > OZAKI_METAL_GPU) return -1;

    ProfileRecorder rec(profile, start, opt.collect_timeline, legacy_ms && prefer_gpu_crt);
    const PanelSlice all = {-1, -1, 0, M, 0};
    const int s = table->s;
    GemmShape g;
    if (!init_shape(ctx, M, N, K, s, opt, g, raw_trace == nullptr, raw_trace != nullptr) ||
        !valid_trace(trace, g) || !valid_samples(points, g)) {
        return -1;
    }
    size_t a_bytes, b_bytes, c_bytes;
    if (!ozaki_mtl_checked_size(SIZE_MAX, sizeof(double), {M, K}, a_bytes) ||
        !ozaki_mtl_checked_size(SIZE_MAX, sizeof(double), {K, N}, b_bytes) ||
        !ozaki_mtl_checked_size(SIZE_MAX, sizeof(double), {M, N}, c_bytes)) return -1;

    const bool gpu_encode = opt.encode_backend == OZAKI_METAL_GPU;
    const bool gpu_crt = prefer_gpu_crt && crt_mode != OZAKI_CRT_DF32;
    const bool trace_shifts = use_trace_shifts && trace;
    const bool want_gpu_scale = !trace_shifts && opt.scale_backend == OZAKI_METAL_GPU && ctx->scaling;
    const auto actual_crt = select_crt_mode(table, crt_mode, gpu_crt);
    const bool split_stages = opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES;

    bool finiteness_verified = false;
    if (!want_gpu_scale) {
        if (!all_finite(A, a_bytes / sizeof(double)) || !all_finite(B, b_bytes / sizeof(double))) {
            return -1;
        }
        finiteness_verified = true;
    }
    rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start);

    uint64_t workspace = 0;
    @autoreleasepool {
        /* Temporary NoCopy wrappers stay strictly local to this call and are
         * declared before PanelQueue so any early unwind drains GPU work first. */
        id<MTLBuffer> nocopy_A = nil;
        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> nocopy_C = nil;

        const bool c_overlaps_a = ozaki_mtl_ranges_overlap(C, c_bytes, A, a_bytes);
        const bool c_overlaps_b = ozaki_mtl_ranges_overlap(C, c_bytes, B, b_bytes);
        const bool c_overlaps_ab = c_overlaps_a || c_overlaps_b;

        const uint64_t alloc_start = rec.clock();
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, g.n_pad, g.k_pad}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace)) {
            return -2;
        }
        if (gpu_crt && !c_overlaps_ab) {
            nocopy_C = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C, c_bytes);
        }
        for (int i = 0; i < g.slot_count; ++i) {
            auto &w = ctx->panels[i];
            if (!ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, g.panel_rows_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, g.panel_rows, N}, workspace) ||
                (gpu_crt && !nocopy_C &&
                 !ozaki_mtl_alloc_shared(ctx->dev, w.c_f64, sizeof(double), {g.panel_rows, N}, workspace))) {
                return -2;
            }
        }
        auto &first = ctx->panels[0];
        if (raw_trace && !ozaki_mtl_alloc_shared(ctx->dev, first.c_raw, sizeof(int32_t),
                                       {s, g.panel_rows_pad, g.n_pad}, workspace)) return -2;

        id<MTLBuffer> buf_B = nil;
        uint64_t scaling_upload = 0;
        if (gpu_encode || want_gpu_scale) {
            if (!(c_overlaps_b && g.panel_count > 1)) {
                nocopy_B = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, B, b_bytes);
            }
            buf_B = nocopy_B;
            if (!buf_B) {
                if (gpu_encode) {
                    if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_f64, sizeof(double), {K, N}, workspace)) {
                        return -2;
                    }
                    buf_B = ctx->buf_B_f64;
                } else if (ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_f64, sizeof(double), {K, N}, scaling_upload)) {
                    buf_B = ctx->buf_B_f64;
                }
            }
        }

        id<MTLBuffer> buf_A = nil;
        const bool need_snapshot_a = c_overlaps_a && g.panel_count > 1;
        if ((want_gpu_scale || gpu_encode) && !need_snapshot_a) {
            nocopy_A = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, A, a_bytes);
            buf_A = nocopy_A;
        }
        if (!buf_A && need_snapshot_a) {
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_scale_A, sizeof(double), {M, K}, workspace)) {
                return -2;
            }
            buf_A = ctx->buf_scale_A;
        } else if (!buf_A && want_gpu_scale && buf_B) {
            if (ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_scale_A, sizeof(double), {M, K}, scaling_upload)) {
                buf_A = ctx->buf_scale_A;
            }
        }
        // A successfully reserved B buffer was part of the peak even if A
        // allocation failed and the call takes the CPU scaling fallback.
        workspace += scaling_upload;
        const bool has_full_a = buf_A != nil;
        const bool can_gpu_scale = want_gpu_scale && has_full_a && buf_B != nil;
        if (gpu_encode && !has_full_a) {
            for (int i = 0; i < g.slot_count; ++i) {
                if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->panels[i].a_f64, sizeof(double), {g.panel_rows, K},
                                  workspace)) return -2;
            }
        }
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, alloc_start);
        rec.shape(ctx, g);

        const uint64_t input_start = rec.clock();
        if (buf_A && buf_A != nocopy_A) memcpy(buf_A.contents, A, a_bytes);
        if (buf_B && buf_B != nocopy_B) memcpy(buf_B.contents, B, b_bytes);
        set_moduli(ctx->buf_moduli, s, table->m);
        rec.host(OZAKI_METAL_STAGE_INPUT_COPY, all, input_start);

        const uint64_t scale_start = rec.clock();
        auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
        auto *nu = static_cast<int32_t *>(ctx->buf_nu.contents);
        bool scaled_gpu = false;
        bool single_cb_done = false;
        ozaki_metal_scaling_stats scaling_stats = {};
        const bool apple10_fast = (ctx->supports_apple10 != 0);

        const bool try_single_cb =
            !split_stages && !trace_shifts && can_gpu_scale &&
            ((apple10_fast && scale_mode == OZAKI_SCALE_FAST) ||
             (scale_mode == OZAKI_SCALE_ACCU && g.tile.pso_raw_block && ctx->max_safe_k_block >= 32)) &&
            gpu_encode && gpu_crt &&
            actual_crt == OZAKI_CRT_LIMB16 && g.panel_count == 1 &&
            !trace && !points && !raw_trace &&
            ctx->pso_encode_direct_vec4_guarded && ctx->pso_encode_trans_vec4_128_guarded &&
            g.tile.pso_mod_u8_guarded && ctx->pso_crt_limb16_fast_guarded;

        if (try_single_cb) {
            const PanelSlice p = g.panel(0);
            auto &w = ctx->panels[0];
            const ozaki_metal_strided_view a_view = {buf_A, 0, (uint32_t)K, 1u};
            const ozaki_metal_strided_view b_view = {buf_B, 0, 1u, (uint32_t)N};
            ozaki_mtl_gemm_params_t gp = g.params(p);
            gp.swizzle_log2 = resolve_effective_swizzle(
                ctx, 0, false, p.rows, g.n, g.tile_m, g.tile_n);
            ozaki_mtl_crt_params_t crt_params = {};
            ozaki_mtl_fill_crt_params(table, p.rows, N, &crt_params);
            id<MTLBuffer> c_buf = nocopy_C ? nocopy_C : w.c_f64;

            PanelQueue queue(ctx, rec);
            ozaki_metal_fast_scale_plan fast_plan = {};
            ozaki_metal_accu_scale_plan accu_plan = {};
            int enc_scale_rc = OZAKI_METAL_SCALING_FALLBACK;
            const bool submitted = queue.submit(p, OZAKI_METAL_STAGE_GPU_PANEL, [&](id<MTLCommandBuffer> cb) {
                id<MTLBuffer> status_flag = nil;
                if (scale_mode == OZAKI_SCALE_ACCU) {
                    enc_scale_rc = ozaki_metal_encode_accu_scale_single_cb(
                        ctx->scaling, cb, g.tile.pso_raw_block,
                        g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                        M, N, K, a_view, b_view, nullptr, table,
                        ctx->buf_mu, ctx->buf_nu, &accu_plan);
                    if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                    status_flag = accu_plan.status_flag;
                } else {
                    enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                        ctx->scaling, cb, M, N, K, a_view, b_view, nullptr, table,
                        ctx->buf_mu, ctx->buf_nu, &fast_plan);
                    if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                    status_flag = fast_plan.status_flag;
                }
                return encode_ab_concurrent_gpu(
                           ctx, cb,
                           N, K, g.n_pad, g.k_pad, s,
                           buf_B, 0, 1u, (uint32_t)N, ctx->buf_nu, 0, ctx->buf_B_mod,
                           p.rows, K, p.rows_pad, g.k_pad,
                           buf_A, 0, (uint32_t)K, 1u, ctx->buf_mu, 0, w.a_mod,
                           status_flag) &&
                       encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, ctx->buf_B_mod,
                                            w.c_rem, ctx->buf_moduli, gp, nil, status_flag) &&
                       encode_crt_fast_gpu(ctx, cb, w, c_buf, 0, p, actual_crt, crt_params,
                                           status_flag);
            });
            if (submitted) {
                if (!queue.retire(p)) return -3;
                const int res_rc = (scale_mode == OZAKI_SCALE_ACCU)
                    ? ozaki_metal_resolve_accu_shifts_cb(
                          ctx->scaling, ctx->queue, accu_plan, mu, nu, &scaling_stats)
                    : ozaki_metal_resolve_fast_shifts_cb(
                          ctx->scaling, fast_plan, a_view, b_view, mu, nu, &scaling_stats);
                workspace += scaling_stats.active_bytes;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) return -1;
                if (res_rc == OZAKI_METAL_SCALING_ERROR) return res_rc;
                scaled_gpu = true;
                finiteness_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    if (!nocopy_C) {
                        const uint64_t t = rec.clock();
                        memcpy(C, w.c_f64.contents, c_bytes);
                        rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                    }
                    single_cb_done = true;
                }
            } else if (enc_scale_rc != OZAKI_METAL_SCALING_FALLBACK) {
                return -3;
            }
        }

        if (!scaled_gpu) {
            if (trace_shifts) {
                memcpy(mu, trace->mu_A, (size_t)M * sizeof(int32_t));
                memcpy(nu, trace->nu_B, (size_t)N * sizeof(int32_t));
            } else {
                if (can_gpu_scale) {
                    const int rc = ozaki_metal_gpu_shifts(
                        ctx->scaling, ctx->queue, g.tile.pso_raw_block,
                        g.tile_m, g.tile_n, g.tile_nsg,
                        ctx->max_safe_k_block, M, N, K, buf_A, buf_B,
                        table, scale_mode, mu, nu, &scaling_stats);
                    workspace += scaling_stats.active_bytes;
                    if (rc == OZAKI_METAL_SCALING_NONFINITE) return -1;
                    if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                    if (rc == OZAKI_METAL_SCALING_OK) {
                        scaled_gpu = true;
                        finiteness_verified = true;
                    }
                }
                if (!scaled_gpu) {
                    if (!finiteness_verified) {
                        if (!all_finite(A, a_bytes / sizeof(double)) ||
                            !all_finite(B, b_bytes / sizeof(double))) {
                            return -1;
                        }
                        finiteness_verified = true;
                    }
                    const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(M, N, K, scale_mode);
                    if (scale_bytes > UINT64_MAX - workspace) return -2;
                    workspace += scale_bytes;
                    const int rc = ozaki_compute_shifts_finite(M, N, K, A, B, table, scale_mode, mu, nu);
                    if (rc != 0) return rc;
                }
            }
        }
        rec.host(OZAKI_METAL_STAGE_SCALE, all, scale_start);

        if (profile) {
            profile->actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            profile->actual_encode_backend = opt.encode_backend;
            profile->actual_crt_backend = gpu_crt ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            profile->actual_crt_mode = actual_crt;
            profile->fast_host_vectors = scaling_stats.fast_host_vectors;
        }

        if (!single_cb_done) {
        if (!gpu_encode) {
            const uint64_t t = rec.clock();
            encode_cpu_padded(N, K, g.n_pad, g.k_pad, 1, N, B, nu, table,
                              static_cast<int8_t *>(ctx->buf_B_mod.contents));
            rec.host(OZAKI_METAL_STAGE_ENCODE_B, all, t);
        }

        ozaki_mtl_crt_params_t crt_params;
        if (gpu_crt) ozaki_mtl_fill_crt_params(table, g.panel_rows, N, &crt_params);
        {
            PanelQueue queue(ctx, rec);
            auto retire = [&](const PanelSlice &p) {
                if (!queue.retire(p)) return false;
                const auto &w = ctx->panels[p.slot];
                const auto *rem = static_cast<const uint8_t *>(w.c_rem.contents);
                double *out = C + (size_t)p.row_begin * N;
                if (!gpu_crt) {
                    const uint64_t crt_start = rec.clock();
                    if (ozaki_reconstruct_from_rem(p.rows, N, rem, mu + p.row_begin, nu, table,
                                                   actual_crt, out) != 0) return false;
                    rec.host(OZAKI_METAL_STAGE_CRT, p, crt_start);
                }

                const uint64_t t = rec.clock();
                if (gpu_crt && !nocopy_C) {
                    memcpy(out, w.c_f64.contents, (size_t)p.rows * N * sizeof(double));
                }
                if (trace) {
                    copy_panel_planes(trace->A_mod, M, p.row_begin, K, w.a_mod.contents,
                                      p.rows_pad, g.k_pad, p.rows, s);
                    copy_panel_planes(trace->C_rem, M, p.row_begin, N, rem, p.rows, N, p.rows, s);
                }
                if (points) collect_samples(*points, g, p, mu, nu, rem);
                if (gpu_crt || trace || points) rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                return true;
            };

            for (int i = 0; i < g.panel_count; ++i) {
                if (!split_stages && i >= g.slot_count && !retire(g.panel(i - g.slot_count))) return -3;
                const PanelSlice p = g.panel(i);
                auto &w = ctx->panels[p.slot];
                const double *a_base = has_full_a ? static_cast<const double *>(buf_A.contents) : A;
                const double *a_src = a_base + (size_t)p.row_begin * K;
                if (gpu_encode && !has_full_a) {
                    const uint64_t t = rec.clock();
                    memcpy(w.a_f64.contents, a_src, (size_t)p.rows * K * sizeof(double));
                    rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
                } else if (!gpu_encode) {
                    const uint64_t t = rec.clock();
                    encode_cpu_padded(p.rows, K, p.rows_pad, g.k_pad, K, 1, a_src, mu + p.row_begin,
                                      table, static_cast<int8_t *>(w.a_mod.contents));
                    rec.host(OZAKI_METAL_STAGE_ENCODE_A, p, t);
                }

                auto encode_b = [&](id<MTLCommandBuffer> cb) {
                    if (apple10_fast) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (!enc) return false;
                        const bool ok = dispatch_operand_strided_enc(
                            ctx, enc, N, K, g.n_pad, g.k_pad, s,
                            buf_B, 0, 1u, (uint32_t)N, ctx->buf_nu, 0, ctx->buf_B_mod);
                        [enc endEncoding];
                        return ok;
                    }
                    const ozaki_mtl_encode_params_t ep = {N, K, g.n_pad, g.k_pad, s, 0};
                    return encode_fp64_gpu(cb, ctx->pso_encode_b, buf_B, 0, ctx->buf_nu, 0,
                                           ctx->buf_B_mod, ctx->buf_moduli, ep);
                };
                auto encode_a = [&](id<MTLCommandBuffer> cb) {
                    const size_t a_offset = has_full_a ? (size_t)p.row_begin * K * sizeof(double) : 0;
                    if (apple10_fast) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (!enc) return false;
                        const bool ok = dispatch_operand_strided_enc(
                            ctx, enc, p.rows, K, p.rows_pad, g.k_pad, s,
                            has_full_a ? buf_A : w.a_f64, a_offset, (uint32_t)K, 1u,
                            ctx->buf_mu, (size_t)p.row_begin * sizeof(int32_t), w.a_mod);
                        [enc endEncoding];
                        return ok;
                    }
                    const ozaki_mtl_encode_params_t ep = {p.rows, K, p.rows_pad, g.k_pad, s, 0};
                    return encode_fp64_gpu(cb, ctx->pso_encode_a,
                                           has_full_a ? buf_A : w.a_f64, a_offset,
                                           ctx->buf_mu, (size_t)p.row_begin * sizeof(int32_t), w.a_mod,
                                           ctx->buf_moduli, ep);
                };
                auto gemm = [&](id<MTLCommandBuffer> cb) {
                    ozaki_mtl_gemm_params_t gp = g.params(p);
                    gp.swizzle_log2 = resolve_effective_swizzle(
                        ctx, 0, false, p.rows, g.n, g.tile_m, g.tile_n);
                    return encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, ctx->buf_B_mod, w.c_rem,
                                                ctx->buf_moduli, gp);
                };
                auto crt = [&](id<MTLCommandBuffer> cb) {
                    crt_params.M = p.rows;
                    id<MTLBuffer> c_buf = nocopy_C ? nocopy_C : w.c_f64;
                    const size_t c_offset = nocopy_C
                        ? (size_t)p.row_begin * (size_t)N * sizeof(double) : 0;
                    if (apple10_fast) {
                        return encode_crt_fast_gpu(ctx, cb, w, c_buf, c_offset, p, actual_crt, crt_params);
                    }
                    return encode_crt_gpu(ctx, cb, w, c_buf, c_offset, p, actual_crt, crt_params);
                };

                const bool need_b = gpu_encode && i == 0;
                if (split_stages) {
                    if ((need_b && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_B, encode_b) || !queue.retire(p))) ||
                        (gpu_encode && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_A, encode_a) || !queue.retire(p))) ||
                        !queue.submit(p, OZAKI_METAL_STAGE_GEMM_MOD_U8, gemm) || !queue.retire(p) ||
                        (gpu_crt && (!queue.submit(p, OZAKI_METAL_STAGE_CRT, crt) || !queue.retire(p)))) {
                        return -3;
                    }
                    if (!retire(p)) return -3;
                } else {
                    const auto stage = gpu_encode || gpu_crt ? OZAKI_METAL_STAGE_GPU_PANEL
                                                             : OZAKI_METAL_STAGE_GEMM_MOD_U8;
                    if (!queue.submit(p, stage, [&](id<MTLCommandBuffer> cb) {
                        bool enc_ok = true;
                        if (apple10_fast && need_b && gpu_encode) {
                            const size_t a_offset = has_full_a ? (size_t)p.row_begin * K * sizeof(double) : 0;
                            enc_ok = encode_ab_concurrent_gpu(
                                ctx, cb,
                                N, K, g.n_pad, g.k_pad, s,
                                buf_B, 0, 1u, (uint32_t)N, ctx->buf_nu, 0, ctx->buf_B_mod,
                                p.rows, K, p.rows_pad, g.k_pad,
                                has_full_a ? buf_A : w.a_f64, a_offset, (uint32_t)K, 1u,
                                ctx->buf_mu, (size_t)p.row_begin * sizeof(int32_t), w.a_mod);
                        } else {
                            enc_ok = (!need_b || encode_b(cb)) && (!gpu_encode || encode_a(cb));
                        }
                        return enc_ok && gemm(cb) && (!gpu_crt || crt(cb));
                    })) return -3;
                }
            }

            if (!split_stages) {
                for (int i = g.panel_count - g.slot_count; i < g.panel_count; ++i) {
                    if (!retire(g.panel(i))) return -3;
                }
            }
        }
        }

        /* Release caller-backed NoCopy wrappers immediately after GPU completion. */
        buf_A = nil;
        buf_B = nil;
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;

        if (raw_trace) {
            /* The custom Phase 2 entry point exposes the deliberately
             * unblocked INT8 reference, including its device limitations. */
            memset(first.c_raw.contents, 0, (size_t)s * g.panel_rows_pad * g.n_pad * sizeof(int32_t));
            if (!raw_legacy_dispatch(ctx, g, first, raw_trace, nullptr)) return -3;
        }
        if (trace) {
            const uint64_t t = rec.clock();
            if (!trace_shifts) {
                memcpy(trace->mu_A, mu, (size_t)M * sizeof(int32_t));
                memcpy(trace->nu_B, nu, (size_t)N * sizeof(int32_t));
            }
            copy_panel_planes(trace->B_mod, N, 0, K, ctx->buf_B_mod.contents,
                              g.n_pad, g.k_pad, N, s);
            memcpy(trace->C_layer3, C, c_bytes);
            rec.host(OZAKI_METAL_STAGE_OUTPUT, all, t);
        }
    }
    rec.finish(ctx, workspace);
    if (legacy_ms) *legacy_ms = prefer_gpu_crt ? rec.legacy_ms : profile->gemm_wall_ms;
    return 0;
}

int ozaki_metal_dgemm_profile(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, const double *A, const double *B, double *C,
    int s, ozaki_scale_mode_t scale_mode, ozaki_crt_mode_t crt_mode,
    const ozaki_metal_profile_options_t *options, ozaki_trace_t *opt_trace,
    const ozaki_metal_point_samples_t *opt_points, ozaki_metal_profile_t *out_profile) {
    ozaki_moduli_table_t table;
    if (ozaki_init_moduli_table(s, &table) != 0) return -1;
    return run_metal_dgemm(ctx, M, N, K, A, B, C, &table, scale_mode, crt_mode,
                           options ? *options : default_options, true, false, opt_trace, opt_points,
                           nullptr, out_profile, nullptr);
}

int ozaki_metal_dgemm(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, const double *A, const double *B, double *C, int s,
    ozaki_scale_mode_t scale_mode, ozaki_crt_mode_t crt_mode, ozaki_metal_pipe_t pipe_mode,
    int k_block_size, ozaki_trace_t *opt_trace, double *out_total_ms, double *out_gemm_ms) {
    if (pipe_mode != OZAKI_METAL_PIPE_HYBRID_REF && pipe_mode != OZAKI_METAL_PIPE_FULL_GPU) return -1;
    ozaki_moduli_table_t table;
    if (ozaki_init_moduli_table(s, &table) != 0) return -1;
    auto opt = default_options;
    opt.k_block_size = k_block_size;
    const bool gpu = pipe_mode != OZAKI_METAL_PIPE_HYBRID_REF;
    opt.scale_backend = gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
    opt.encode_backend = gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
    ozaki_metal_profile_t profile = {};
    const int rc = run_metal_dgemm(ctx, M, N, K, A, B, C, &table, scale_mode, crt_mode, opt, gpu,
                                   false, opt_trace, nullptr, nullptr, &profile, out_gemm_ms);
    if (rc == 0 && out_total_ms) *out_total_ms = profile.native_total_ms;
    return rc;
}

int ozaki_metal_dgemm_custom(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, const double *A, const double *B, double *C,
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t scale_mode, ozaki_crt_mode_t crt_mode,
    ozaki_metal_pipe_t pipe_mode, int k_block_size, int use_trace_shifts, ozaki_trace_t *opt_trace,
    int32_t *opt_raw_i32_out) {
    if (pipe_mode != OZAKI_METAL_PIPE_HYBRID_REF && pipe_mode != OZAKI_METAL_PIPE_FULL_GPU) return -1;
    auto opt = default_options;
    opt.k_block_size = k_block_size;
    const bool gpu = pipe_mode != OZAKI_METAL_PIPE_HYBRID_REF;
    opt.scale_backend = gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
    opt.encode_backend = gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
    return run_metal_dgemm(ctx, M, N, K, A, B, C, table, scale_mode, crt_mode, opt, gpu,
                           use_trace_shifts != 0, opt_trace, nullptr, opt_raw_i32_out,
                           nullptr, nullptr);
}


/* ============================================================================
 * Phase 4: General CBLAS-Compatible DGEMM, Batching, Chip-Aware AUTO Dispatch,
 *          and Internal Zero-Copy + Async Submit/Wait
 * ============================================================================ */

static constexpr int kMetalBlasNonFinite = 1;

struct BlasLayout {
    int a_phys_outer;
    int a_phys_inner;
    int b_phys_outer;
    int b_phys_inner;
    int c_phys_outer;
    int c_phys_inner;
    uint32_t a_vec_stride;   /* logical op(A)[i, k] = A[i * vec + k * elem] */
    uint32_t a_elem_stride;
    uint32_t b_vec_stride;   /* logical op(B)[k, j] = B[j * vec + k * elem] */
    uint32_t b_elem_stride;
    uint32_t c_row_stride;   /* logical C[i, j]     = C[i * row + j * col]  */
    uint32_t c_col_stride;
    bool a_k_contig;
    bool b_k_contig;
    bool c_row_major;
};

static bool compute_blas_layout(
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K, int lda, int ldb, int ldc, BlasLayout &out) {
    if ((order != OZAKI_ROW_MAJOR && order != OZAKI_COL_MAJOR) ||
        (trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS) ||
        (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return false;
    }

    out = {};
    if (order == OZAKI_ROW_MAJOR) {
        out.c_row_major = true;
        out.c_phys_outer = M;
        out.c_phys_inner = N;
        out.c_row_stride = (uint32_t)ldc;
        out.c_col_stride = 1u;
        if (trans_a == OZAKI_NO_TRANS) {
            out.a_k_contig = true;
            out.a_phys_outer = M;
            out.a_phys_inner = K;
            out.a_vec_stride = (uint32_t)lda;
            out.a_elem_stride = 1u;
        } else {
            out.a_k_contig = false;
            out.a_phys_outer = K;
            out.a_phys_inner = M;
            out.a_vec_stride = 1u;
            out.a_elem_stride = (uint32_t)lda;
        }
        if (trans_b == OZAKI_NO_TRANS) {
            out.b_k_contig = false;
            out.b_phys_outer = K;
            out.b_phys_inner = N;
            out.b_vec_stride = 1u;
            out.b_elem_stride = (uint32_t)ldb;
        } else {
            out.b_k_contig = true;
            out.b_phys_outer = N;
            out.b_phys_inner = K;
            out.b_vec_stride = (uint32_t)ldb;
            out.b_elem_stride = 1u;
        }
    } else {
        out.c_row_major = false;
        out.c_phys_outer = N;
        out.c_phys_inner = M;
        out.c_row_stride = 1u;
        out.c_col_stride = (uint32_t)ldc;
        if (trans_a == OZAKI_NO_TRANS) {
            out.a_k_contig = false;
            out.a_phys_outer = K;
            out.a_phys_inner = M;
            out.a_vec_stride = 1u;
            out.a_elem_stride = (uint32_t)lda;
        } else {
            out.a_k_contig = true;
            out.a_phys_outer = M;
            out.a_phys_inner = K;
            out.a_vec_stride = (uint32_t)lda;
            out.a_elem_stride = 1u;
        }
        if (trans_b == OZAKI_NO_TRANS) {
            out.b_k_contig = true;
            out.b_phys_outer = N;
            out.b_phys_inner = K;
            out.b_vec_stride = (uint32_t)ldb;
            out.b_elem_stride = 1u;
        } else {
            out.b_k_contig = false;
            out.b_phys_outer = K;
            out.b_phys_inner = N;
            out.b_vec_stride = 1u;
            out.b_elem_stride = (uint32_t)ldb;
        }
    }

    const int req_lda = (out.a_phys_inner > 0) ? out.a_phys_inner : 1;
    const int req_ldb = (out.b_phys_inner > 0) ? out.b_phys_inner : 1;
    const int req_ldc = (out.c_phys_inner > 0) ? out.c_phys_inner : 1;
    return lda >= req_lda && ldb >= req_ldb && ldc >= req_ldc;
}

static bool matrix_span_bytes(int outer, int inner, int ld, size_t *out_bytes) {
    if (outer <= 0 || inner <= 0 || ld < inner) {
        *out_bytes = 0;
        return true;
    }
    const size_t om1 = (size_t)(outer - 1);
    const size_t ld_sz = (size_t)ld;
    const size_t in_sz = (size_t)inner;
    const size_t max_elems = SIZE_MAX / sizeof(double);
    if (in_sz > max_elems || om1 > (max_elems - in_sz) / ld_sz) {
        return false;
    }
    *out_bytes = (om1 * ld_sz + in_sz) * sizeof(double);
    return true;
}

static bool matrices_overlap_strided(
    const void *p1, int outer1, int inner1, int ld1, size_t bytes1,
    const void *p2, int outer2, int inner2, int ld2, size_t bytes2) {
    if (!p1 || !p2 || outer1 <= 0 || inner1 <= 0 || outer2 <= 0 || inner2 <= 0 ||
        bytes1 == 0 || bytes2 == 0) {
        return false;
    }
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    if (bytes1 > UINTPTR_MAX - a0 || bytes2 > UINTPTR_MAX - b0) {
        return true; /* Address-space wrap: reject conservatively */
    }
    const uintptr_t a1 = a0 + bytes1;
    const uintptr_t b1 = b0 + bytes2;
    if (!(a0 < b1 && b0 < a1)) {
        return false;
    }

    size_t n1 = (size_t)outer1;
    size_t w1 = (size_t)inner1 * sizeof(double);
    size_t s1 = (size_t)ld1 * sizeof(double);
    if (inner1 == ld1) {
        n1 = 1u;
        w1 = bytes1;
        s1 = bytes1;
    }

    size_t n2 = (size_t)outer2;
    size_t w2 = (size_t)inner2 * sizeof(double);
    size_t s2 = (size_t)ld2 * sizeof(double);
    if (inner2 == ld2) {
        n2 = 1u;
        w2 = bytes2;
        s2 = bytes2;
    }

    /* Exact O(1) byte-level 2D active-slice intersection when strides match */
    if (s1 == s2 && n1 > 1u && n2 > 1u) {
        if (b0 < a0) {
            std::swap(a0, b0);
            std::swap(n1, n2);
            std::swap(w1, w2);
        }
        const size_t diff = (size_t)(b0 - a0);
        const size_t q = diff / s1;
        const size_t r = diff % s1;
        if (q < n1 && r < w1) {
            return true;
        }
        if (w2 > s1 - r && (q + 1u) < n1) {
            return true;
        }
        return false;
    }

    /* Exact O(min(n1, n2)) byte-level active-slice intersection (O(1) if either is contiguous) */
    uintptr_t x0 = a0, y0 = b0, y1 = b1;
    size_t nx = n1, wx = w1, sx = s1;
    size_t ny = n2, wy = w2, sy = s2;
    if (n2 < n1) {
        x0 = b0; nx = n2; wx = w2; sx = s2;
        y0 = a0; y1 = a1; ny = n1; wy = w1; sy = s1;
    }

    size_t i_start = 0u;
    if (y0 > x0 && (size_t)(y0 - x0) >= wx) {
        i_start = ((size_t)(y0 - x0) - wx) / sx + 1u;
    }
    const size_t max_i = (size_t)(y1 - 1u - x0) / sx + 1u;
    const size_t i_end = std::min(max_i, nx);

    for (size_t i = i_start; i < i_end; ++i) {
        const uintptr_t lo = x0 + (uintptr_t)(i * sx);
        const uintptr_t hi = lo + (uintptr_t)wx;
        if (lo >= y1 || hi <= y0) {
            continue;
        }
        if (lo <= y0) {
            return true;
        }
        const size_t diff = (size_t)(lo - y0);
        const size_t j = diff / sy;
        const size_t r = diff % sy;
        if (j < ny && r < wy) {
            return true;
        }
        if ((j + 1u) < ny && (sy - r) < wx) {
            return true;
        }
    }
    return false;
}

static bool all_finite_strided(
    int rows, int cols, const double *p, size_t row_stride, size_t col_stride) {
    for (int i = 0; i < rows; ++i) {
        const size_t row_off = (size_t)i * row_stride;
        for (int j = 0; j < cols; ++j) {
            if (!std::isfinite(p[row_off + (size_t)j * col_stride])) {
                return false;
            }
        }
    }
    return true;
}

static bool all_finite_lower_strided(
    int N, const double *p, size_t row_stride, size_t col_stride) {
    if (col_stride > row_stride) {
        for (int col = 0; col < N; ++col) {
            const size_t col_off = (size_t)col * col_stride;
            for (int row = col; row < N; ++row) {
                if (!std::isfinite(p[(size_t)row * row_stride + col_off])) {
                    return false;
                }
            }
        }
    } else {
        for (int row = 0; row < N; ++row) {
            const size_t row_off = (size_t)row * row_stride;
            for (int col = 0; col <= row; ++col) {
                if (!std::isfinite(p[row_off + (size_t)col * col_stride])) {
                    return false;
                }
            }
        }
    }
    return true;
}

static void pack_strided_to_tight(
    const double *src, int phys_outer, int phys_inner, int ld, double *dst) {
    if (ld == phys_inner) {
        memcpy(dst, src, (size_t)phys_outer * (size_t)phys_inner * sizeof(double));
        return;
    }
    const size_t row_bytes = (size_t)phys_inner * sizeof(double);
    for (int o = 0; o < phys_outer; ++o) {
        memcpy(dst + (size_t)o * (size_t)phys_inner, src + (size_t)o * (size_t)ld, row_bytes);
    }
}

static void unpack_tight_to_strided(
    const double *src, int phys_outer, int phys_inner, double *dst, int ld) {
    if (ld == phys_inner) {
        memcpy(dst, src, (size_t)phys_outer * (size_t)phys_inner * sizeof(double));
        return;
    }
    const size_t row_bytes = (size_t)phys_inner * sizeof(double);
    for (int o = 0; o < phys_outer; ++o) {
        memcpy(dst + (size_t)o * (size_t)ld, src + (size_t)o * (size_t)phys_inner, row_bytes);
    }
}

static void pack_panel_to_tight(
    const double *src_base, int row_begin, int rows, int cols,
    uint32_t vec_stride, uint32_t elem_stride, bool cols_contig, double *dst) {
    if (cols_contig) {
        if (vec_stride == (uint32_t)cols) {
            memcpy(dst, src_base + (size_t)row_begin * (size_t)vec_stride,
                   (size_t)rows * (size_t)cols * sizeof(double));
        } else {
            const size_t row_bytes = (size_t)cols * sizeof(double);
            for (int r = 0; r < rows; ++r) {
                memcpy(dst + (size_t)r * (size_t)cols,
                       src_base + (size_t)(row_begin + r) * (size_t)vec_stride, row_bytes);
            }
        }
    } else {
        const size_t col_bytes = (size_t)rows * sizeof(double);
        for (int c = 0; c < cols; ++c) {
            memcpy(dst + (size_t)c * (size_t)rows,
                   src_base + (size_t)c * (size_t)elem_stride + (size_t)row_begin, col_bytes);
        }
    }
}

static void unpack_tight_to_panel(
    const double *src, double *dst_base, int row_begin, int rows, int cols,
    uint32_t row_stride, uint32_t col_stride, bool row_major) {
    if (row_major) {
        if (row_stride == (uint32_t)cols) {
            memcpy(dst_base + (size_t)row_begin * (size_t)row_stride, src,
                   (size_t)rows * (size_t)cols * sizeof(double));
        } else {
            const size_t row_bytes = (size_t)cols * sizeof(double);
            for (int r = 0; r < rows; ++r) {
                memcpy(dst_base + (size_t)(row_begin + r) * (size_t)row_stride,
                       src + (size_t)r * (size_t)cols, row_bytes);
            }
        }
    } else {
        const size_t col_bytes = (size_t)rows * sizeof(double);
        for (int c = 0; c < cols; ++c) {
            memcpy(dst_base + (size_t)c * (size_t)col_stride + (size_t)row_begin,
                   src + (size_t)c * (size_t)rows, col_bytes);
        }
    }
}

static void pack_subtile_to_tight(
    const double *src_base, int row_begin, int col_begin, int rows, int cols,
    uint32_t vec_stride, uint32_t elem_stride, bool cols_contig, double *dst) {
    const double *sub_base = src_base + (size_t)row_begin * (size_t)vec_stride +
                             (size_t)col_begin * (size_t)elem_stride;
    if (cols_contig) {
        if (vec_stride == (uint32_t)cols) {
            memcpy(dst, sub_base, (size_t)rows * (size_t)cols * sizeof(double));
        } else {
            const size_t row_bytes = (size_t)cols * sizeof(double);
            for (int r = 0; r < rows; ++r) {
                memcpy(dst + (size_t)r * (size_t)cols,
                       sub_base + (size_t)r * (size_t)vec_stride, row_bytes);
            }
        }
    } else {
        const size_t col_bytes = (size_t)rows * sizeof(double);
        for (int c = 0; c < cols; ++c) {
            memcpy(dst + (size_t)c * (size_t)rows,
                   sub_base + (size_t)c * (size_t)elem_stride, col_bytes);
        }
    }
}

static void unpack_tight_to_subtile(
    const double *src, double *dst_base, int row_begin, int col_begin, int rows, int cols,
    uint32_t row_stride, uint32_t col_stride, bool row_major) {
    double *sub_base = dst_base + (size_t)row_begin * (size_t)row_stride +
                       (size_t)col_begin * (size_t)col_stride;
    if (row_major) {
        if (row_stride == (uint32_t)cols) {
            memcpy(sub_base, src, (size_t)rows * (size_t)cols * sizeof(double));
        } else {
            const size_t row_bytes = (size_t)cols * sizeof(double);
            for (int r = 0; r < rows; ++r) {
                memcpy(sub_base + (size_t)r * (size_t)row_stride,
                       src + (size_t)r * (size_t)cols, row_bytes);
            }
        }
    } else {
        const size_t col_bytes = (size_t)rows * sizeof(double);
        for (int c = 0; c < cols; ++c) {
            memcpy(sub_base + (size_t)c * (size_t)col_stride,
                   src + (size_t)c * (size_t)rows, col_bytes);
        }
    }
}

static inline void reset_crt_out_nf(const ozaki_metal_ctx_t *ctx) {
    if (ctx && ctx->buf_crt_out_nonfinite) {
        *static_cast<uint32_t *>(ctx->buf_crt_out_nonfinite.contents) = 0u;
    }
}

static inline bool read_crt_out_nf(const ozaki_metal_ctx_t *ctx) {
    return (!ctx || !ctx->buf_crt_out_nonfinite ||
            *static_cast<const uint32_t *>(ctx->buf_crt_out_nonfinite.contents) != 0u);
}

static bool encode_crt_epilogue_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const PanelSlice &panel, ozaki_crt_mode_t mode,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> status_flag = nil, id<MTLBuffer> nu_buf = nil,
    id<MTLBuffer> mu_buf = nil, bool *out_nf_tracked = nullptr,
    size_t nu_offset = 0) {
    if (out_nf_tracked) *out_nf_tracked = false;
    id<MTLBuffer> active_mu = mu_buf ? mu_buf : ctx->buf_mu;
    id<MTLBuffer> active_nu = nu_buf ? nu_buf : ctx->buf_nu;
    const int s_idx = const_crt_slot_index(p.s);
    const bool can_const_vec4 = (mode == OZAKI_CRT_LIMB16) && (ep.c_col_stride == 1u) &&
                                (p.M > 0) && (p.N >= 4) && ((p.N & 3) == 0) &&
                                ((nu_offset & 15u) == 0u) &&
                                (s_idx >= 0) && is_std_const_crt_limbs(p.s, p.M_nlimbs) &&
                                (standard_moduli_tag_u32(p.s, p.m) == (uint32_t)p.s);
    const bool pow2_ep = (ep.alpha_kind == OZAKI_ALPHA_ONE || ep.alpha_kind == OZAKI_ALPHA_POW2) &&
                         (ep.beta_kind <= 2);
    id<MTLComputePipelineState> pso_v4 = can_const_vec4
        ? get_crt_const_vec4_ep_pso(ctx, s_idx, status_flag != nil, pow2_ep, false)
        : nil;
    if (can_const_vec4 && pso_v4 && pso_v4.maxTotalThreadsPerThreadgroup >= 128) {
        ozaki_mtl_crt_epilogue_t ep_local = ep;
        ep_local.pad0 = ((ep.c_row_stride & 1u) == 0u && (c_offset & 15u) == 0u) ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso_v4];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
        [enc setBuffer:active_nu offset:nu_offset atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&ep_local length:sizeof(ep_local) atIndex:5];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
        if (pow2_ep) {
            [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
            if (out_nf_tracked) *out_nf_tracked = true;
        }
        const NSUInteger gx = (NSUInteger)(p.N >> 2);
        const MTLSize tg = (gx >= 128) ? MTLSizeMake(128, 1, 1) : MTLSizeMake(32, 4, 1);
        [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1) threadsPerThreadgroup:tg];
        [enc endEncoding];
        return true;
    }
    const bool can_const_colmajor =
        (mode == OZAKI_CRT_LIMB16) && pow2_ep &&
        (ep.c_row_stride == 1u) && (ep.c_col_stride >= (uint32_t)p.M) &&
        (p.M > 0) && (p.N >= 4) && ((p.N & 3) == 0) &&
        ((nu_offset & 15u) == 0u) &&
        (s_idx >= 0) && is_std_const_crt_limbs(p.s, p.M_nlimbs) &&
        (standard_moduli_tag_u32(p.s, p.m) == (uint32_t)p.s);
    id<MTLComputePipelineState> pso_col = can_const_colmajor
        ? get_crt_const_colmajor_ep_pow2_pso(ctx, s_idx, status_flag != nil)
        : nil;
    if (can_const_colmajor && pso_col && pso_col.maxTotalThreadsPerThreadgroup >= 128) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso_col];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
        [enc setBuffer:active_nu offset:nu_offset atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
        if (out_nf_tracked) *out_nf_tracked = true;
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p.N + 15u) / 16u,
                                              ((NSUInteger)p.M + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(4, 32, 1)];
        [enc endEncoding];
        return true;
    }
    id<MTLComputePipelineState> pso = status_flag
        ? ctx->pso_crt_limb16_epilogue_guarded : ctx->pso_crt_limb16_epilogue;
    if (status_flag && mode != OZAKI_CRT_LIMB16) return false;
    if (mode == OZAKI_CRT_FIXED_MOD1_96) pso = ctx->pso_crt_mod96_epilogue;
    if (mode == OZAKI_CRT_FIXED_MOD1_128) pso = ctx->pso_crt_mod128_epilogue;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
    [enc setBuffer:active_nu offset:nu_offset atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) {
        [enc setBuffer:status_flag offset:0 atIndex:6];
        if (pso == ctx->pso_crt_limb16_epilogue_guarded) {
            [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:7];
            if (out_nf_tracked) *out_nf_tracked = true;
        }
    }
    [enc dispatchThreads:MTLSizeMake(p.N, p.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

static bool encode_crt_epilogue_lower_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    ozaki_crt_mode_t mode,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> status_flag = nil, bool *out_nf_tracked = nullptr) {
    if (out_nf_tracked) *out_nf_tracked = false;
    id<MTLComputePipelineState> pso = status_flag
        ? ctx->pso_crt_limb16_epilogue_lower_guarded : ctx->pso_crt_limb16_epilogue_lower;
    if (status_flag && mode != OZAKI_CRT_LIMB16) return false;
    if (mode == OZAKI_CRT_FIXED_MOD1_96) pso = ctx->pso_crt_mod96_epilogue_lower;
    if (mode == OZAKI_CRT_FIXED_MOD1_128) pso = ctx->pso_crt_mod128_epilogue_lower;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256 || !mu_buf || !nu_buf) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_buf offset:0 atIndex:1];
    [enc setBuffer:nu_buf offset:0 atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
    if (pso == ctx->pso_crt_limb16_epilogue_lower || pso == ctx->pso_crt_limb16_epilogue_lower_guarded) {
        [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
        if (out_nf_tracked) *out_nf_tracked = true;
    }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.N, (NSUInteger)p.M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

static bool encode_crt_epilogue_upper_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    ozaki_crt_mode_t mode,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> status_flag = nil, bool *out_nf_tracked = nullptr) {
    if (out_nf_tracked) *out_nf_tracked = false;
    if (!mu_buf || !nu_buf) return false;
    const int s_idx = const_crt_slot_index(p.s);
    const bool can_const_vec4 = (mode == OZAKI_CRT_LIMB16) && (ep.c_col_stride == 1u) &&
                                (p.M > 0) && (p.M == p.N) && (p.N >= 4) && ((p.N & 3) == 0) &&
                                (s_idx >= 0) && is_std_const_crt_limbs(p.s, p.M_nlimbs) &&
                                (standard_moduli_tag_u32(p.s, p.m) == (uint32_t)p.s);
    const bool pow2_ep = (ep.alpha_kind == OZAKI_ALPHA_ONE || ep.alpha_kind == OZAKI_ALPHA_POW2) &&
                         (ep.beta_kind <= 2);
    id<MTLComputePipelineState> pso_v4 = can_const_vec4
        ? get_crt_const_vec4_ep_pso(ctx, s_idx, status_flag != nil, pow2_ep, true)
        : nil;
    if (can_const_vec4 && pso_v4 && pso_v4.maxTotalThreadsPerThreadgroup >= 128) {
        ozaki_mtl_crt_epilogue_t ep_local = ep;
        ep_local.pad0 = ((ep.c_row_stride & 1u) == 0u && (c_offset & 15u) == 0u) ? 1 : 0;
        const NSUInteger T = ((NSUInteger)p.N + 127u) / 128u;
        const NSUInteger num_tri = (T * (T + 1u)) >> 1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso_v4];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:mu_buf offset:0 atIndex:1];
        [enc setBuffer:nu_buf offset:0 atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&ep_local length:sizeof(ep_local) atIndex:5];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
        if (pow2_ep) {
            [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
            if (out_nf_tracked) *out_nf_tracked = true;
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_tri, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        return true;
    }
    id<MTLComputePipelineState> pso = status_flag
        ? ctx->pso_crt_limb16_epilogue_upper_guarded : ctx->pso_crt_limb16_epilogue_upper;
    if (status_flag && mode != OZAKI_CRT_LIMB16) return false;
    if (mode == OZAKI_CRT_FIXED_MOD1_96) pso = ctx->pso_crt_mod96_epilogue_upper;
    if (mode == OZAKI_CRT_FIXED_MOD1_128) pso = ctx->pso_crt_mod128_epilogue_upper;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_buf offset:0 atIndex:1];
    [enc setBuffer:nu_buf offset:0 atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
    if (pso == ctx->pso_crt_limb16_epilogue_upper || pso == ctx->pso_crt_limb16_epilogue_upper_guarded) {
        [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
        if (out_nf_tracked) *out_nf_tracked = true;
    }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.N, (NSUInteger)p.M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

static bool encode_check_finite_matrix_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_buf, size_t c_offset, int M, int N, uint32_t tri_mode,
    const ozaki_mtl_crt_epilogue_t &ep, id<MTLBuffer> status_flag) {
    if (!ctx || !cb || !c_buf || !status_flag || M <= 0 || N <= 0) {
        return false;
    }
    const uint32_t dims[4] = {(uint32_t)M, (uint32_t)N, tri_mode, 0u};
    if (tri_mode == 0u && ep.c_col_stride == 1u &&
        ctx->pso_check_finite_vec4 &&
        ctx->pso_check_finite_vec4.maxTotalThreadsPerThreadgroup >= 128) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:ctx->pso_check_finite_vec4];
        [enc setBuffer:c_buf offset:c_offset atIndex:0];
        [enc setBuffer:status_flag offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)N + 127u) / 128u,
                                              ((NSUInteger)M + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        return true;
    }
    if (tri_mode == 2u && ep.c_col_stride == 1u && M == N &&
        ctx->pso_check_finite_upper_vec4 &&
        ctx->pso_check_finite_upper_vec4.maxTotalThreadsPerThreadgroup >= 128) {
        const NSUInteger T = ((NSUInteger)N + 127u) / 128u;
        const NSUInteger num_tri = (T * (T + 1u)) >> 1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:ctx->pso_check_finite_upper_vec4];
        [enc setBuffer:c_buf offset:c_offset atIndex:0];
        [enc setBuffer:status_flag offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tri, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        return true;
    }
    if (!ctx->pso_check_finite_lower ||
        ctx->pso_check_finite_lower.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const bool rows_across = (ep.c_col_stride > ep.c_row_stride);
    const MTLSize grid = rows_across ? MTLSizeMake((NSUInteger)M, (NSUInteger)N, 1)
                                     : MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:ctx->pso_check_finite_lower];
    [enc setBuffer:c_buf offset:c_offset atIndex:0];
    [enc setBuffer:status_flag offset:0 atIndex:1];
    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

static void init_gemm_info(ozaki_metal_gemm_info_t *info) {
    if (!info) return;
    ozaki_metal_stage_event_t *events = info->profile.events;
    const size_t capacity = info->profile.event_capacity;
    *info = {};
    info->profile.events = events;
    info->profile.event_capacity = capacity;
    info->profile.actual_scale_backend = -1;
    info->profile.actual_encode_backend = -1;
    info->profile.actual_crt_backend = -1;
    info->profile.actual_crt_mode = -1;
}

static void copy_gemm_info_preserve_events(
    ozaki_metal_gemm_info_t *dst, const ozaki_metal_gemm_info_t &src) {
    if (!dst) return;
    ozaki_metal_stage_event_t *events = dst->profile.events;
    const size_t capacity = dst->profile.event_capacity;
    *dst = src;
    dst->profile.events = events;
    dst->profile.event_capacity = capacity;
}

void ozaki_metal_gemm_options_init(ozaki_metal_gemm_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->s                    = 16;
    opts->scale_mode           = OZAKI_SCALE_FAST;
    opts->crt_mode             = OZAKI_CRT_LIMB16;
    opts->backend              = OZAKI_BACKEND_AUTO;
    opts->cpu_fallback_backend = OZAKI_BACKEND_AUTO; /* 0 => OZAKI_AUTO_FALLBACK_CPU / Option A */
    opts->schedule             = OZAKI_METAL_FULL_MATRIX;
    opts->panel_rows           = 0;
    opts->scale_backend        = OZAKI_METAL_GPU;
    opts->encode_backend       = OZAKI_METAL_GPU;
    opts->k_block_size         = 0;
    opts->tile_swizzle_log2    = 0;
    opts->collect_timeline     = OZAKI_METAL_TIMELINE_OFF;
    opts->auto_min_flops       = 0;
}

struct ResolvedGemmOptions {
    int s;
    ozaki_scale_mode_t scale_mode;
    ozaki_crt_mode_t crt_mode;
    int requested_backend;
    int cpu_fallback_backend;
    ozaki_metal_profile_options_t prof_opt;
    int tile_swizzle_log2;
    bool has_explicit_swizzle;
    uint64_t auto_min_flops;
    bool has_explicit_min_flops;
};

/* A valid explicit setting overrides the context's automatic scheduling. */
int ozaki_metal_panel_tiled_override(void) {
    const char *value = getenv("OZAKI_METAL_PANEL_TILED");
    if (!value || !*value) return -1;
    if (std::strcmp(value, "1") == 0 || strcasecmp(value, "on") == 0 ||
        strcasecmp(value, "true") == 0) return 1;
    if (std::strcmp(value, "0") == 0 || strcasecmp(value, "off") == 0 ||
        strcasecmp(value, "false") == 0) return 0;
    return -1;
}

static void apply_resource_gemm_schedule(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, ResolvedGemmOptions &options) {
    auto &schedule = options.prof_opt;
    if (schedule.schedule != OZAKI_METAL_FULL_MATRIX || schedule.panel_rows != 0) return;

    const auto profile = ozaki_metal_resource_profile(ctx);
    const int requested = ozaki_metal_panel_tiled_override();
    const bool automatic = profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE && M >= 4096 && K >= 4096;
    if (requested == 0 || (requested < 0 && !automatic)) return;

    const int max_rows = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND ? 1024 : 2048;
    int rows = max_rows;
    if (N > 0 && K > 0) {
        /* Size panels by their modular GEMM work. Keep at least 512 rows to
         * amortize command-buffer overhead and retain enough tiles to fill
         * the GPU. Skinny outputs can still use up to max_rows. */
        constexpr uint64_t reference_edge = 8192;
        const uint64_t target = (uint64_t)max_rows * reference_edge * reference_edge;
        rows = (int)std::min<uint64_t>((uint64_t)max_rows, target / ((uint64_t)N * (uint64_t)K));
        rows = std::max(512, (rows / 128) * 128);
    }
    if (M > rows) {
        schedule.schedule = OZAKI_METAL_SERIAL_PANELS;
        schedule.panel_rows = rows;
    }
}

static bool parse_backend_env(const char *val, bool allow_auto_metal, int &out) {
    if (allow_auto_metal && strcasecmp(val, "auto") == 0) {
        out = OZAKI_BACKEND_AUTO;
        return true;
    }
    if (allow_auto_metal && strcasecmp(val, "metal") == 0) {
        out = OZAKI_BACKEND_METAL;
        return true;
    }
    if (strcasecmp(val, "cpu_neon") == 0) {
        out = OZAKI_BACKEND_CPU_NEON;
        return true;
    }
    if (strcasecmp(val, "accelerate") == 0) {
        out = OZAKI_BACKEND_ACCELERATE;
        return true;
    }
    if (strcasecmp(val, "openblas") == 0) {
        out = OZAKI_BACKEND_OPENBLAS;
        return true;
    }
    if (strcasecmp(val, "sme_neon") == 0) {
        out = OZAKI_BACKEND_CPU_SME_NEON;
        return true;
    }
    return false;
}

static bool parse_u64_env(const char *val, uint64_t &out) {
    if (!val || val[0] < '0' || val[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    unsigned long long parsed = strtoull(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0') return false;
    out = (uint64_t)parsed;
    return true;
}

static bool parse_swizzle_env(const char *val, int &out) {
    if (!val || val[0] < '0' || val[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    long parsed = strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 0 || parsed > 4) return false;
    out = (int)parsed;
    return true;
}

static bool resolve_gemm_options(
    const ozaki_metal_gemm_options_t *options, ResolvedGemmOptions &out) {
    ozaki_metal_gemm_options_t opt;
    bool fallback_was_zero = false;
    if (options) {
        opt = *options;
        fallback_was_zero = (options->cpu_fallback_backend == 0);
    } else {
        ozaki_metal_gemm_options_init(&opt);
        fallback_was_zero = true;
    }

    if (opt.s < 0 || opt.s > OZAKI_MAX_MODULI ||
        (opt.scale_mode != OZAKI_SCALE_FAST && opt.scale_mode != OZAKI_SCALE_ACCU) ||
        opt.crt_mode < OZAKI_CRT_EXACT_INT || opt.crt_mode > OZAKI_CRT_DF32 ||
        opt.backend < OZAKI_BACKEND_AUTO ||
        (opt.backend > OZAKI_BACKEND_OPENBLAS && opt.backend != OZAKI_BACKEND_CPU_SME_NEON) ||
        (opt.cpu_fallback_backend != 0 &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_CPU_NEON &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_ACCELERATE &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_OPENBLAS &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_CPU_SME_NEON) ||
        opt.schedule < OZAKI_METAL_FULL_MATRIX || opt.schedule > OZAKI_METAL_DOUBLE_BUFFER ||
        opt.panel_rows < 0 ||
        (opt.schedule != OZAKI_METAL_FULL_MATRIX && opt.panel_rows <= 0) ||
        (opt.scale_backend != OZAKI_METAL_CPU && opt.scale_backend != OZAKI_METAL_GPU) ||
        (opt.encode_backend != OZAKI_METAL_CPU && opt.encode_backend != OZAKI_METAL_GPU) ||
        opt.k_block_size < 0 ||
        opt.tile_swizzle_log2 < 0 || opt.tile_swizzle_log2 > 4 ||
        opt.collect_timeline < OZAKI_METAL_TIMELINE_OFF ||
        opt.collect_timeline > OZAKI_METAL_TIMELINE_FUSED) {
        return false;
    }
    if (opt.backend == OZAKI_BACKEND_CPU_SME_NEON && !ozaki_cpu_sme_neon_available()) {
        return false;
    }

    out = {};
    out.s = (opt.s == 0) ? 16 : opt.s;
    out.scale_mode = (ozaki_scale_mode_t)opt.scale_mode;
    out.crt_mode = (ozaki_crt_mode_t)opt.crt_mode;
    out.requested_backend = opt.backend;
    out.cpu_fallback_backend = (opt.cpu_fallback_backend == 0)
        ? OZAKI_BACKEND_CPU_NEON : opt.cpu_fallback_backend;
    out.prof_opt = {
        opt.schedule, opt.panel_rows, opt.scale_backend, opt.encode_backend,
        opt.k_block_size, opt.collect_timeline
    };
    out.tile_swizzle_log2 = opt.tile_swizzle_log2;
    out.has_explicit_swizzle = (opt.tile_swizzle_log2 > 0);
    out.auto_min_flops = opt.auto_min_flops;
    out.has_explicit_min_flops = (opt.auto_min_flops > 0);

    if (opt.backend == OZAKI_BACKEND_AUTO) {
        const char *env_backend = getenv("OZAKI_BACKEND");
        if (env_backend && env_backend[0] != '\0') {
            int parsed = OZAKI_BACKEND_AUTO;
            if (!parse_backend_env(env_backend, true, parsed)) return false;
            if (parsed == OZAKI_BACKEND_CPU_SME_NEON && !ozaki_cpu_sme_neon_available()) {
                return false;
            }
            out.requested_backend = parsed;
        }
        if (out.requested_backend == OZAKI_BACKEND_AUTO) {
            if (!fallback_was_zero &&
                opt.cpu_fallback_backend == OZAKI_BACKEND_CPU_SME_NEON &&
                !ozaki_cpu_sme_neon_available()) {
                return false;
            }
            if (fallback_was_zero) {
                const char *env_fb = getenv("OZAKI_AUTO_FALLBACK_CPU");
                int parsed = OZAKI_BACKEND_AUTO;
                if (env_fb && env_fb[0] != '\0' && !parse_backend_env(env_fb, false, parsed)) return false;
                if (parsed == OZAKI_BACKEND_CPU_SME_NEON && !ozaki_cpu_sme_neon_available()) {
                    parsed = OZAKI_BACKEND_AUTO;
                }
                if (parsed != OZAKI_BACKEND_AUTO) {
                    out.cpu_fallback_backend = parsed;
                } else {
                    out.cpu_fallback_backend = ozaki_cpu_resolve_auto_backend(0);
                }
            }
            if (opt.auto_min_flops == 0) {
                const char *env_min = getenv("OZAKI_AUTO_MIN_FLOPS");
                if (env_min && env_min[0] != '\0') {
                    uint64_t parsed = 0;
                    if (!parse_u64_env(env_min, parsed)) return false;
                    if (parsed > 0) {
                        out.auto_min_flops = parsed;
                        out.has_explicit_min_flops = true;
                    }
                }
            }
        }
    }
    if (opt.tile_swizzle_log2 == 0 &&
        (out.requested_backend == OZAKI_BACKEND_AUTO || out.requested_backend == OZAKI_BACKEND_METAL)) {
        const char *env_sw = getenv("OZAKI_TILE_SWIZZLE_LOG2");
        if (env_sw && env_sw[0] != '\0') {
            int parsed = 0;
            if (!parse_swizzle_env(env_sw, parsed)) return false;
            out.tile_swizzle_log2 = parsed;
            out.has_explicit_swizzle = true;
        }
    }
    return true;
}

static bool explicit_backend_available(int backend) {
    if (backend == OZAKI_BACKEND_ACCELERATE) return ozaki_cpu_accelerate_available() != 0;
    if (backend == OZAKI_BACKEND_OPENBLAS) return ozaki_cpu_openblas_available() != 0;
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) return ozaki_cpu_sme_neon_available() != 0;
    return true;
}

static uint64_t compute_gemm_flops_sat(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const __uint128_t f = (__uint128_t)2 * (uint64_t)M * (uint64_t)N * (uint64_t)K;
    return (f > (__uint128_t)UINT64_MAX) ? UINT64_MAX : (uint64_t)f;
}

static int decide_target_backend(
    const ozaki_metal_ctx_t *ctx, const ResolvedGemmOptions &ro,
    int M, int N, int K, double alpha, double beta, bool &fell_back_nonfinite) {
    fell_back_nonfinite = false;
    if (ro.requested_backend != OZAKI_BACKEND_AUTO) {
        return ro.requested_backend;
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        fell_back_nonfinite = true;
        return ro.cpu_fallback_backend;
    }
    const uint64_t flops = compute_gemm_flops_sat(M, N, K);
    if (ctx->supports_apple10) {
        const uint64_t threshold = ro.has_explicit_min_flops
            ? ro.auto_min_flops : (2ULL * 512ULL * 512ULL * 512ULL);
        return (flops >= threshold) ? OZAKI_BACKEND_METAL : ro.cpu_fallback_backend;
    }
    return (ro.has_explicit_min_flops && flops >= ro.auto_min_flops)
        ? OZAKI_BACKEND_METAL : ro.cpu_fallback_backend;
}

static int run_cpu_dgemm_backend(
    int cpu_backend, ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K, double alpha, const double *A, int lda,
    const double *B, int ldb, double beta, double *C, int ldc) {
    switch (cpu_backend) {
        case OZAKI_BACKEND_CPU_NEON:
            return ozaki_cpu_neon_dgemm((int)order, (int)trans_a, (int)trans_b,
                                        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_ACCELERATE:
            return ozaki_cpu_accelerate_dgemm((int)order, (int)trans_a, (int)trans_b,
                                              M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_OPENBLAS:
            return ozaki_cpu_openblas_dgemm((int)order, (int)trans_a, (int)trans_b,
                                            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_CPU_SME_NEON:
            return ozaki_cpu_sme_neon_dgemm((int)order, (int)trans_a, (int)trans_b,
                                            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        default:
            return -1;
    }
}

static bool apply_df32_epilogue_panel(
    int rows, int N, const uint8_t *rem, const int32_t *mu_panel, const int32_t *nu,
    const ozaki_moduli_table_t *table, const ozaki_alpha_decomp_t &alpha_dec,
    double alpha, double beta, double *C_base, int row_begin,
    uint32_t c_row_stride, uint32_t c_col_stride, bool lower_only = false) {
    std::vector<double> tmp_q;
    try {
        tmp_q.resize((size_t)rows * (size_t)N);
    } catch (...) {
        return false;
    }
    if (ozaki_reconstruct_from_rem(rows, N, rem, mu_panel, nu, table,
                                   OZAKI_CRT_DF32, tmp_q.data()) != 0) {
        return false;
    }
    const ozaki_u32pair_t alpha_u2 = ozaki_f64_to_u32pair(alpha);
    const ozaki_u32pair_t beta_u2 = ozaki_f64_to_u32pair(beta);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    const size_t plane_stride = (size_t)rows * (size_t)N;
    for (int r = 0; r < rows; ++r) {
        const size_t c_row_off = (size_t)(row_begin + r) * (size_t)c_row_stride;
        const int j_end = lower_only ? std::min(N, row_begin + r + 1) : N;
        for (int j = 0; j < j_end; ++j) {
            const size_t elem_off = (size_t)r * (size_t)N + (size_t)j;
            const double qv = tmp_q[elem_off];
            ozaki_u32pair_t p_u2 = ozaki_f64_to_u32pair(qv);
            if (alpha_dec.kind != OZAKI_ALPHA_ONE) {
                bool exact_zero = false;
                if (p_u2.lo == 0u && p_u2.hi == 0u) {
                    exact_zero = true;
                    for (int t = 0; t < table->s; ++t) {
                        if (rem[(size_t)t * plane_stride + elem_off] != 0u) {
                            exact_zero = false;
                            break;
                        }
                    }
                }
                if (exact_zero) {
                    p_u2 = ozaki_f64_pack_u32(0, 0, 0ULL);
                } else {
                    p_u2 = ozaki_soft_f64_mul(alpha_u2, p_u2);
                }
            }
            const size_t c_idx = c_row_off + (size_t)j * (size_t)c_col_stride;
            if (beta_kind == 0) {
                C_base[c_idx] = ozaki_u32pair_to_f64(p_u2);
            } else {
                const ozaki_u32pair_t c0_u2 = ozaki_f64_to_u32pair(C_base[c_idx]);
                ozaki_u32pair_t d_u2;
                if (beta_kind == 1) {
                    d_u2 = c0_u2;
                } else if (beta_kind == 2) {
                    d_u2 = {c0_u2.lo, c0_u2.hi ^ 0x80000000U};
                } else {
                    d_u2 = ozaki_soft_f64_mul(beta_u2, c0_u2);
                }
                C_base[c_idx] = ozaki_u32pair_to_f64(ozaki_soft_f64_add(p_u2, d_u2));
            }
        }
    }
    return true;
}

static bool encode_operand_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    bool is_a, int rows, int cols, int rows_pad, int cols_pad, int s,
    id<MTLBuffer> input, size_t input_offset,
    uint32_t vec_stride, uint32_t elem_stride,
    id<MTLBuffer> shifts, size_t shifts_offset, id<MTLBuffer> output,
    id<MTLBuffer> status_flag = nil) {
    (void)is_a;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    const bool ok = dispatch_operand_strided_enc(
        ctx, enc, rows, cols, rows_pad, cols_pad, s,
        input, input_offset, vec_stride, elem_stride, shifts, shifts_offset, output, status_flag);
    [enc endEncoding];
    return ok;
}

static bool encode_fused_scale_direct_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso, NSUInteger tg_threads,
    id<MTLBuffer> vals, size_t vals_offset,
    id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, id<MTLBuffer> status_flag,
    const ozaki_mtl_fused_se_params_t &fp, uint32_t tg_rows) {
    if (!ctx || !enc || !pso || pso.maxTotalThreadsPerThreadgroup < tg_threads ||
        !vals || !shifts_out || !scan_out || !out_planes || !status_flag || tg_rows == 0u) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:out_planes offset:0 atIndex:3];
    [enc setBuffer:ctx->buf_moduli offset:0 atIndex:4];
    [enc setBuffer:status_flag offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof(fp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tg_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return true;
}

static bool encode_fused_scale_direct_cb(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    id<MTLBuffer> vals, size_t vals_offset,
    id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, id<MTLBuffer> status_flag,
    const ozaki_mtl_fused_se_params_t &fp, uint32_t tg_rows,
    bool use_128 = false) {
    if (!ctx || !cb) return false;
    id<MTLComputePipelineState> pso = use_128
        ? ctx->pso_fused_scale_encode_direct_128 : ctx->pso_fused_scale_encode_direct;
    const NSUInteger tg_threads = use_128 ? 128 : 256;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < tg_threads) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    const bool ok = encode_fused_scale_direct_enc(
        ctx, enc, pso, tg_threads, vals, vals_offset, shifts_out, scan_out,
        out_planes, status_flag, fp, tg_rows);
    [enc endEncoding];
    return ok;
}

static bool encode_trans_vec4_128_kchunk_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts, id<MTLBuffer> out_planes,
    const ozaki_mtl_encode_kchunk_params_t &kp, NSUInteger grid_x) {
    if (!ctx || !enc || !vals || !shifts || !out_planes || grid_x == 0) {
        return false;
    }
    id<MTLComputePipelineState> pso = ctx->pso_encode_trans_vec4_128_kchunk;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:0 atIndex:0];
    [enc setBuffer:shifts offset:0 atIndex:1];
    [enc setBuffer:out_planes offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
    [enc setBytes:&kp length:sizeof(kp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, ((NSUInteger)kp.rows_pad + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

/* Contiguous row-strip parallel ARM64 NEON column-norm scaling for RowMajor NoTrans B
 * (or ColMajor Trans B) where rows of length N are contiguous with row stride `ldb`.
 * Runs on CPU while GPU wires and executes fused A, eliminating the GPU scale_B pass
 * with 100% linear cache-friendly streaming and exact ozaki_fast_shift_vector parity.
 * Returns 0 on finite success, 1 on non-finite element in B, -2 on scratch OOM. */
static int cpu_neon_scale_cols_rowstrip(
    int K, int N, const double *B, size_t ldb, double log2_budget,
    std::vector<double> &scratch_sum, std::vector<double> &scratch_max,
    int32_t *nu_out, uint32_t *out_fallback_vecs) {
    if (out_fallback_vecs) *out_fallback_vecs = 0u;
    if (K <= 0 || N <= 0 || !B || !nu_out) return -1;

    constexpr int kStripMaxCols = 4096;
    const int T = ozaki_cpu_limit_threads(std::min(32, K / 32));
    const int k_blk = 1 + (K - 1) / T;
    const int strip_cap = std::min(N, kStripMaxCols);
    const size_t need = (size_t)T * (size_t)strip_cap;
    if (scratch_sum.size() < need || scratch_max.size() < need) {
        try {
            scratch_sum.resize(need);
            scratch_max.resize(need);
        } catch (...) {
            return -2;
        }
    }

    const double half_budget = 0.5 * log2_budget;
    const double margin = 0x1p-44 * (double)K + 0x1p-30;
    double *const s_sum = scratch_sum.data();
    double *const s_max = scratch_max.data();

    for (int j0 = 0; j0 < N; j0 += kStripMaxCols) {
        const int jb = std::min(kStripMaxCols, N - j0);
        ozaki_cpu_dispatch_apply((size_t)T, ^(size_t tid) {
            const size_t k0 = tid * static_cast<size_t>(k_blk);
            const size_t k1 = std::min(static_cast<size_t>(K), k0 + static_cast<size_t>(k_blk));
            double *lsum = s_sum + tid * (size_t)jb;
            double *lmax = s_max + tid * (size_t)jb;
            memset(lsum, 0, (size_t)jb * sizeof(double));
            memset(lmax, 0, (size_t)jb * sizeof(double));
            if (k0 >= k1) return;
#if defined(__aarch64__)
            const int j_vec = jb & ~7;
#endif
            for (size_t k = k0; k < k1; ++k) {
                const double *row = B + k * ldb + (size_t)j0;
                int j = 0;
#if defined(__aarch64__)
                for (; j < j_vec; j += 8) {
                    float64x2_t v0 = vld1q_f64(row + j + 0);
                    float64x2_t v1 = vld1q_f64(row + j + 2);
                    float64x2_t v2 = vld1q_f64(row + j + 4);
                    float64x2_t v3 = vld1q_f64(row + j + 6);
                    vst1q_f64(lsum + j + 0, vfmaq_f64(vld1q_f64(lsum + j + 0), v0, v0));
                    vst1q_f64(lsum + j + 2, vfmaq_f64(vld1q_f64(lsum + j + 2), v1, v1));
                    vst1q_f64(lsum + j + 4, vfmaq_f64(vld1q_f64(lsum + j + 4), v2, v2));
                    vst1q_f64(lsum + j + 6, vfmaq_f64(vld1q_f64(lsum + j + 6), v3, v3));
                    vst1q_f64(lmax + j + 0, vmaxq_f64(vld1q_f64(lmax + j + 0), vabsq_f64(v0)));
                    vst1q_f64(lmax + j + 2, vmaxq_f64(vld1q_f64(lmax + j + 2), vabsq_f64(v1)));
                    vst1q_f64(lmax + j + 4, vmaxq_f64(vld1q_f64(lmax + j + 4), vabsq_f64(v2)));
                    vst1q_f64(lmax + j + 6, vmaxq_f64(vld1q_f64(lmax + j + 6), vabsq_f64(v3)));
                }
#endif
                for (; j < jb; ++j) {
                    const double v = row[j];
                    lsum[j] += v * v;
                    const double a = std::fabs(v);
                    if (std::isnan(a) || a > lmax[j]) lmax[j] = a;
                }
            }
        });

        for (int j = 0; j < jb; ++j) {
            double s2 = 0.0;
            double ma = 0.0;
            for (int t = 0; t < T; ++t) {
                s2 += s_sum[(size_t)t * (size_t)jb + (size_t)j];
                const double m = s_max[(size_t)t * (size_t)jb + (size_t)j];
                if (std::isnan(m) || m > ma) ma = m;
            }
            if (!std::isfinite(ma) || std::isnan(s2)) {
                return 1;
            }
            if (ma == 0.0) {
                nu_out[j0 + j] = 0;
                continue;
            }
            if (std::isfinite(s2) && s2 > 0x1p-900 && s2 < 0x1p+900 &&
                ma > 0x1p-450 && ma < 0x1p+450) {
                const double val = half_budget - 0.5 * std::log2(s2);
                const double lo = std::floor(val - margin);
                const double hi = std::floor(val + margin);
                if (lo == hi) {
                    nu_out[j0 + j] = (int32_t)lo;
                    continue;
                }
            }
            const double *col = B + (size_t)(j0 + j);
            for (int k = 0; k < K; ++k) {
                if (!std::isfinite(col[(size_t)k * ldb])) return 1;
            }
            nu_out[j0 + j] = ozaki_fast_shift_vector(K, col, ldb, log2_budget);
            if (out_fallback_vecs) ++(*out_fallback_vecs);
        }
    }
    return 0;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_scale_cols_rowstrip_for_test(
    int K, int N, const double *B, double log2_budget, int32_t *nu_out, int *workers) {
    std::vector<double> scratch_sum, scratch_max;
    const int rc = cpu_neon_scale_cols_rowstrip(
        K, N, B, N, log2_budget, scratch_sum, scratch_max, nu_out, nullptr);
    if (workers) *workers = N > 0 ? static_cast<int>(scratch_sum.size() / std::min(N, 4096)) : 0;
    return rc;
}
#endif

/* Pre-bound buffer pointers for zero-copy internal Metal buffer calls.
 * When non-nil, the GPU path uses the buffers directly with zero staging. */
struct PreboundMetalViews {
    id<MTLBuffer> buf_a;
    size_t offset_a;
    id<MTLBuffer> buf_b;
    size_t offset_b;
    id<MTLBuffer> buf_c;
    size_t offset_c;
};

static int parse_large_block_dim_env(void) {
    const char *raw = getenv("OZAKI_METAL_LARGE_BLOCK_DIM");
    if (!raw || raw[0] < '0' || raw[0] > '9') return 0;
    errno = 0;
    char *end = nullptr;
    const long val = strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val < 64 || val > 16384 || (val % 64) != 0) {
        return 0;
    }
    return (int)val;
}

static int large_3d_blocking_dim_threshold(ozaki_resource_profile_t profile) {
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) return 2048;
    if (profile == OZAKI_RESOURCE_PROFILE_BALANCED) return 4096;
    return 8192;
}

static bool will_trigger_large_3d_blocking_dims(const ozaki_metal_ctx_t *ctx, int M, int N, int K) {
    const int env_block = parse_large_block_dim_env();
    if (env_block > 0) {
        return M > env_block || N > env_block || K > env_block;
    }
    const int threshold = large_3d_blocking_dim_threshold(ozaki_metal_resource_profile(ctx));
    return M > threshold || N > threshold || K > threshold;
}

static int balanced_tile_size(int dim, int b_max, int align) {
    if (dim <= b_max) return dim;
    const int min_div = std::max(align, b_max / 2);
    for (int cand = (b_max / align) * align; cand >= min_div; cand -= align) {
        if ((dim % cand) == 0) return cand;
    }
    const int tiles = 1 + (dim - 1) / b_max;
    const int raw = 1 + (dim - 1) / tiles;
    const int aligned = ozaki_mtl_round_up_i(raw, align);
    return std::min(b_max, aligned);
}

struct Large3DBlockConfig {
    int bm;
    int bn;
    int bk;
    bool from_env;
};

static bool budget_add_buf(
    uint64_t &total, size_t max_buf_len, size_t elem, std::initializer_list<int> dims) {
    size_t sz = 0;
    if (!ozaki_mtl_checked_size(max_buf_len, elem, dims, sz)) return false;
    const uint64_t req = std::max<uint64_t>((uint64_t)sz, 256ULL);
    if (req > max_buf_len || total > UINT64_MAX - req) return false;
    total += req;
    return true;
}

static uint64_t budget_real_gpu_fast_scale_bytes(
    int M, int N, int K,
    uint32_t a_vec, uint32_t a_elem,
    uint32_t b_vec, uint32_t b_elem) {
    auto col_chunks = [](int vecs, int len) -> uint64_t {
        if (len >= 1024 && vecs >= 64) return 8ULL;
        if (len >= 512  && vecs >= 64) return 4ULL;
        if (len >= 256  && vecs >= 64) return 2ULL;
        return 1ULL;
    };
    const uint64_t a_size = (uint64_t)M * 8ULL;
    const uint64_t b_size = (uint64_t)N * 8ULL;
    const uint64_t a_ch = (a_elem > a_vec) ? col_chunks(M, K) : 1ULL;
    const uint64_t b_ch = (b_elem > b_vec) ? col_chunks(N, K) : 1ULL;
    const uint64_t a_part = (a_ch > 1ULL) ? (a_ch * a_size) : 0ULL;
    const uint64_t b_part = (b_ch > 1ULL) ? (b_ch * b_size) : 0ULL;
    return a_size + b_size + a_part + b_part + sizeof(uint32_t);
}

static bool estimate_standard_3d_workspace_bytes(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    int bm, int bn, int bk,
    const ResolvedGemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t &out_bytes) {
    out_bytes = 0;
    if (!ctx || !ctx->dev || M <= 0 || N <= 0 || K <= 0 || s <= 0 || bm <= 0 || bn <= 0 || bk <= 0) {
        return false;
    }
    const ActiveTile tile = select_gemm_tile(ctx, bm, bn);
    const int bm_pad = ozaki_mtl_round_up_i(bm, tile.sm);
    const int bn_pad = ozaki_mtl_round_up_i(bn, tile.sn);
    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
    if (bm_pad <= 0 || bn_pad <= 0 || bk_pad <= 0 ||
        (int64_t)bm_pad * (int64_t)bk_pad > INT32_MAX ||
        (int64_t)bn_pad * (int64_t)bk_pad > INT32_MAX) {
        return false;
    }

    const size_t max_buf = (size_t)ctx->dev.maxBufferLength;
    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);

    uint64_t ws = 0;
    if (!budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        !budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
        !budget_add_buf(ws, max_buf, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}) ||
        !budget_add_buf(ws, max_buf, 1, {s, bm_pad, bk_pad}) ||
        !budget_add_buf(ws, max_buf, 1, {s, bn_pad, bk_pad}) ||
        !budget_add_buf(ws, max_buf, 1, {s, bm, bn})) {
        return false;
    }
    if (gpu_encode && !has_nocopy_a && !budget_add_buf(ws, max_buf, sizeof(double), {bm, bk})) {
        return false;
    }
    if (gpu_encode && !has_nocopy_b && !budget_add_buf(ws, max_buf, sizeof(double), {bn, bk})) {
        return false;
    }
    if (gpu_crt && !has_nocopy_c && !budget_add_buf(ws, max_buf, sizeof(double), {bm, bn})) {
        return false;
    }
    if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    out_bytes = ws;
    return true;
}

static bool estimate_standard_full_workspace_bytes(
    const ozaki_metal_ctx_t *ctx, const BlasLayout &layout,
    int M, int N, int K, int s, double beta,
    const ResolvedGemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    bool allow_gpu_scale, uint64_t &out_bytes) {
    out_bytes = 0;
    if (!ctx || !ctx->dev) return false;
    GemmShape g = {};
    if (!init_shape(ctx, M, N, K, s, ro.prof_opt, g)) return false;

    const size_t max_buf = (size_t)ctx->dev.maxBufferLength;
    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);
    const bool beta_nonzero = (beta != 0.0);

    uint64_t ws = 0;
    if (!budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        !budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
        !budget_add_buf(ws, max_buf, 1, {s, g.n_pad, g.k_pad}) ||
        !budget_add_buf(ws, max_buf, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI})) {
        return false;
    }
    bool has_full_c = has_nocopy_c;
    if (gpu_crt && !has_nocopy_c && beta_nonzero) {
        if (!budget_add_buf(ws, max_buf, sizeof(double), {M, N})) return false;
        has_full_c = true;
    }
    const bool need_panel_c_f64 = gpu_crt && !has_full_c;
    for (int i = 0; i < g.slot_count; ++i) {
        if (!budget_add_buf(ws, max_buf, 1, {s, g.panel_rows_pad, g.k_pad}) ||
            !budget_add_buf(ws, max_buf, 1, {s, g.panel_rows, N}) ||
            (need_panel_c_f64 && !budget_add_buf(ws, max_buf, sizeof(double), {g.panel_rows, N}))) {
            return false;
        }
    }

    bool has_b_buf = has_nocopy_b;
    uint32_t b_vec = layout.b_vec_stride;
    uint32_t b_elem = layout.b_elem_stride;
    if (!has_nocopy_b && (gpu_encode || allow_gpu_scale)) {
        if (!budget_add_buf(ws, max_buf, sizeof(double), {N, K})) return false;
        has_b_buf = true;
        b_vec = layout.b_k_contig ? (uint32_t)K : 1u;
        b_elem = layout.b_k_contig ? 1u : (uint32_t)N;
    }

    bool has_full_a = has_nocopy_a;
    uint32_t a_vec = layout.a_vec_stride;
    uint32_t a_elem = layout.a_elem_stride;
    if (!has_nocopy_a && ((allow_gpu_scale && has_b_buf) || (gpu_encode && g.panel_count == 1))) {
        if (!budget_add_buf(ws, max_buf, sizeof(double), {M, K})) return false;
        has_full_a = true;
        a_vec = layout.a_k_contig ? (uint32_t)K : 1u;
        a_elem = layout.a_k_contig ? 1u : (uint32_t)M;
    }
    if (gpu_encode && !has_full_a) {
        for (int i = 0; i < g.slot_count; ++i) {
            if (!budget_add_buf(ws, max_buf, sizeof(double), {g.panel_rows, K})) return false;
        }
    }

    if (allow_gpu_scale && has_full_a && has_b_buf) {
        if (ro.scale_mode != OZAKI_SCALE_FAST) return false;
        const uint64_t sc = budget_real_gpu_fast_scale_bytes(M, N, K, a_vec, a_elem, b_vec, b_elem);
        if (sc > UINT64_MAX - ws) return false;
        ws += sc;
    } else if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    out_bytes = ws;
    return true;
}

static bool choose_budgeted_3d_block_config(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    const ResolvedGemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t ws_budget_bytes,
    Large3DBlockConfig &out_cfg) {
    static constexpr int kCands[] = {
        8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 32
    };
    int prev_bm = 0, prev_bn = 0, prev_bk = 0;
    for (int cand : kCands) {
        const int bm = std::min(M, cand);
        const int bn = std::min(N, cand);
        const int bk = std::min(K, cand);
        if (bm == prev_bm && bn == prev_bn && bk == prev_bk) continue;
        prev_bm = bm; prev_bn = bn; prev_bk = bk;
        uint64_t est = 0;
        if (estimate_standard_3d_workspace_bytes(
                ctx, M, N, K, s, bm, bn, bk, ro,
                has_nocopy_a, has_nocopy_b, has_nocopy_c, est) &&
            est <= ws_budget_bytes) {
            out_cfg = {bm, bn, bk, false};
            return true;
        }
    }
    return false;
}

static bool choose_large_3d_block_config(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    const OzakiMetalL21Encoding *l21_encoding,
    Large3DBlockConfig &out_cfg) {
    if (!ctx || M <= 0 || N <= 0 || K <= 0 || s <= 0 || prebound || l21_encoding) {
        return false;
    }
    if (ro.prof_opt.schedule != OZAKI_METAL_FULL_MATRIX ||
        ro.prof_opt.panel_rows != 0 ||
        ro.prof_opt.k_block_size != 0 ||
        ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES ||
        ozaki_metal_panel_tiled_override() == 1) {
        return false;
    }

    const int env_block = parse_large_block_dim_env();
    if (env_block > 0) {
        if (M <= env_block && N <= env_block && K <= env_block) {
            return false;
        }
        out_cfg = {std::min(M, env_block), std::min(N, env_block), std::min(K, env_block), true};
        return true;
    }

    const auto profile = ozaki_metal_resource_profile(ctx);
    const int threshold = large_3d_blocking_dim_threshold(profile);
    if (M <= threshold && N <= threshold && K <= threshold) {
        return false;
    }

    int b_max = 4096;
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) {
        b_max = 2048;
    } else if (profile == OZAKI_RESOURCE_PROFILE_BALANCED) {
        b_max = 4096;
    } else if (ctx->supports_apple10 &&
               ctx->dev.recommendedMaxWorkingSetSize >= (16ULL << 30)) {
        b_max = 8192;
    }

    /* Keep 3 tile planes (A_mod + B_mod + C_rem) safely within device limits even for s=24.
     * When OZAKI_SCALE_ACCU is selected, full-matrix ACCU scratch coexists with tile buffers
     * during global scaling, so deduct its footprint from the working-set tile budget. */
    const uint64_t rec_ws = ctx->dev.recommendedMaxWorkingSetSize;
    const uint64_t max_buf = ctx->dev.maxBufferLength;
    uint64_t ws_cap = rec_ws > 0 ? (rec_ws / 4ULL) : (4ULL << 30);
    if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_cpu = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        uint64_t accu_est = (accu_cpu == SIZE_MAX) ? UINT64_MAX : (uint64_t)accu_cpu;
        if (ro.prof_opt.scale_backend == OZAKI_METAL_GPU && ctx->scaling != nullptr &&
            accu_est < UINT64_MAX) {
            const uint64_t mn_partial =
                ((uint64_t)M <= UINT64_MAX / (uint64_t)N &&
                 (uint64_t)M * (uint64_t)N <= UINT64_MAX / sizeof(int32_t))
                    ? ((uint64_t)M * (uint64_t)N * sizeof(int32_t))
                    : UINT64_MAX;
            accu_est = (mn_partial > UINT64_MAX - accu_est) ? UINT64_MAX : (accu_est + mn_partial);
        }
        ws_cap = (accu_est >= ws_cap) ? 0ULL : (ws_cap - accu_est);
    }
    const uint64_t plane_budget = std::min(
        ws_cap,
        max_buf > 0 ? (max_buf / 2ULL) : (4ULL << 30));
    while (b_max > 1024) {
        const uint64_t planes_bytes =
            3ULL * (uint64_t)s * (uint64_t)b_max * (uint64_t)b_max;
        const uint64_t single_plane =
            (uint64_t)s * (uint64_t)b_max * (uint64_t)b_max;
        if (planes_bytes <= plane_budget && single_plane <= max_buf / 2ULL) {
            break;
        }
        b_max -= 128;
    }
    if (b_max < 1024) b_max = 1024;

    const int tile_align = (b_max >= 2048) ? 1024 : 128;
    out_cfg = {
        balanced_tile_size(M, b_max, tile_align),
        balanced_tile_size(N, b_max, tile_align),
        balanced_tile_size(K, b_max, tile_align),
        false
    };
    return true;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
static std::atomic<int> g_test_fail_blocked_cb_countdown{0};

extern "C" void ozaki_metal_set_fail_blocked_cb_after_for_test(int n) {
    g_test_fail_blocked_cb_countdown.store(n, std::memory_order_release);
}

static bool test_should_fail_blocked_cb(void) {
    int cur = g_test_fail_blocked_cb_countdown.load(std::memory_order_acquire);
    while (cur > 0) {
        if (g_test_fail_blocked_cb_countdown.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel)) {
            return cur == 1;
        }
    }
    return false;
}

/* 0 = disabled; 1 = fail this and all subsequent staging buffer allocations;
 * k > 1 = allow (k - 1) staging allocations, then fail from the k-th onward. */
static std::atomic<int> g_test_fail_stage_alloc_countdown{0};

extern "C" void ozaki_metal_set_fail_stage_alloc_after_for_test(int n) {
    g_test_fail_stage_alloc_countdown.store(n < 0 ? 0 : n, std::memory_order_release);
}

static bool test_should_fail_stage_alloc(void) {
    int cur = g_test_fail_stage_alloc_countdown.load(std::memory_order_acquire);
    while (cur > 1) {
        if (g_test_fail_stage_alloc_countdown.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel)) {
            return false;
        }
    }
    return cur == 1;
}

static std::atomic<int> g_test_fail_nocopy_wrap{0};

extern "C" void ozaki_metal_set_fail_nocopy_wrap_for_test(int fail) {
    g_test_fail_nocopy_wrap.store(fail ? 1 : 0, std::memory_order_release);
}

static bool test_should_fail_nocopy_wrap(void) {
    return g_test_fail_nocopy_wrap.load(std::memory_order_acquire) != 0;
}

extern "C" uint64_t ozaki_metal_standard_workspace_bytes_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return 0;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return reserved_workspace(ctx);
}

extern "C" void ozaki_metal_record_live_z_workspace_for_test(
    ozaki_metal_ctx_t *ctx, uint64_t bytes) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    ctx->test_live_z_ws_bytes = bytes;
    const uint64_t sum = ctx->test_live_real_ws_bytes + ctx->test_live_z_ws_bytes;
    if (sum > ctx->test_peak_combined_ws_bytes) ctx->test_peak_combined_ws_bytes = sum;
}

extern "C" void ozaki_metal_reset_live_workspace_peak_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    ctx->test_live_real_ws_bytes = 0;
    ctx->test_live_z_ws_bytes = 0;
    ctx->test_peak_combined_ws_bytes = 0;
}

extern "C" void ozaki_metal_live_workspace_snapshot_for_test(
    ozaki_metal_ctx_t *ctx,
    uint64_t *out_real_bytes,
    uint64_t *out_z_bytes,
    uint64_t *out_peak_combined_bytes) {
    if (!ctx) {
        if (out_real_bytes) *out_real_bytes = 0;
        if (out_z_bytes) *out_z_bytes = 0;
        if (out_peak_combined_bytes) *out_peak_combined_bytes = 0;
        return;
    }
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    if (out_real_bytes) *out_real_bytes = ctx->test_live_real_ws_bytes;
    if (out_z_bytes) *out_z_bytes = ctx->test_live_z_ws_bytes;
    if (out_peak_combined_bytes) *out_peak_combined_bytes = ctx->test_peak_combined_ws_bytes;
}
#endif

struct BudgetedPrewrappedNoCopy {
    bool active = false;
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b = nil;
    id<MTLBuffer> buf_c = nil;

    void reset() noexcept {
        @autoreleasepool {
            buf_a = nil;
            buf_b = nil;
            buf_c = nil;
        }
        active = false;
    }

    ~BudgetedPrewrappedNoCopy() { reset(); }
};

static inline id<MTLBuffer> wrap_nocopy_for_budget(
    id<MTLDevice> dev, const void *ptr, size_t bytes) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (test_should_fail_nocopy_wrap()) return nil;
#endif
    return ozaki_mtl_wrap_nocopy_buffer(dev, ptr, bytes);
}

static inline id<MTLBuffer> ensure_stage_shared_buf(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t bytes) {
    const size_t req = std::max(bytes, size_t{256});
    if (!dev || req > dev.maxBufferLength) return nil;
    if (!slot || slot.length < req) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (test_should_fail_stage_alloc()) {
            return nil;
        }
#endif
    }
    return ozaki_mtl_ensure_shared_buf(dev, slot, bytes);
}

static inline bool alloc_stage_shared_buf(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t elem_bytes,
    std::initializer_list<int> dims, uint64_t &requested) {
    size_t size;
    if (!dev || !ozaki_mtl_checked_size(dev.maxBufferLength, elem_bytes, dims, size) ||
        !ensure_stage_shared_buf(dev, slot, size)) return false;
    requested += std::max(size, size_t{256});
    return true;
}

/* Exact 3D modular outer-blocked BLAS DGEMM (BM x BN x BK) for large matrices.
 * Preserves bit-for-bit CRT remainder identity (exact addition mod m_t across K tiles),
 * bounds workspace to O(s * (BM*BK + BN*BK + BM*BN)), and strictly upholds the
 * Pre-Write Non-Finite Contract before modifying a single byte of C. */
static int run_metal_blas_3d_blocked_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, size_t a_span_bytes,
    const double *B_host, size_t b_span_bytes,
    double beta, double *C_host, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    const Large3DBlockConfig &cfg,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t ws_budget_bytes = UINT64_MAX,
    const BudgetedPrewrappedNoCopy *prewrapped = nullptr) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return kMetalBlasNonFinite;
    }

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    const int s = table.s;
    const ActiveTile tile = select_gemm_tile(ctx, cfg.bm, cfg.bn);
    const int kb = resolve_safe_k_block(ctx, ro.prof_opt.k_block_size);
    const int bm_pad_max = ozaki_mtl_round_up_i(cfg.bm, tile.sm);
    const int bn_pad_max = ozaki_mtl_round_up_i(cfg.bn, tile.sn);
    const int bk_pad_max = ozaki_mtl_round_up_i(cfg.bk, 32);
    if (bm_pad_max <= 0 || bn_pad_max <= 0 || bk_pad_max <= 0 ||
        (int64_t)bm_pad_max * (int64_t)bk_pad_max > INT32_MAX ||
        (int64_t)bn_pad_max * (int64_t)bk_pad_max > INT32_MAX) {
        return -1;
    }

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);
    const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
    const ozaki_crt_mode_t actual_crt = select_crt_mode(&table, ro.crt_mode, gpu_crt);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    const int tiles_m = 1 + (M - 1) / cfg.bm;
    const int tiles_n = 1 + (N - 1) / cfg.bn;
    const int tiles_k = 1 + (K - 1) / cfg.bk;

    ProfileRecorder rec(out_info ? &out_info->profile : nullptr, start_ns,
                        ro.prof_opt.collect_timeline, false);
    const PanelSlice all = {-1, -1, 0, M, 0};

    bool finiteness_ab_verified = false;
    bool finiteness_c_verified = (beta_kind == 0) || c_known_finite;
    if (!want_gpu_scale) {
        if (!all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride) ||
            !all_finite_strided(N, K, B_host, layout.b_vec_stride, layout.b_elem_stride)) {
            return kMetalBlasNonFinite;
        }
        if (!finiteness_c_verified &&
            !all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
            return kMetalBlasNonFinite;
        }
        finiteness_ab_verified = true;
        finiteness_c_verified = true;
    }
    rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start_ns);

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_b = 0;
    int packed_c = 0;

    @autoreleasepool {
        /* Declare temporary NoCopy wrappers BEFORE DrainGuard so any early unwind
         * waits for all committed CBs before releasing caller-backed memory. */
        id<MTLBuffer> nocopy_A = nil;
        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> nocopy_C = nil;

        const uint64_t alloc_start = rec.clock();
        auto &w = ctx->panels[0];
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, bm_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, bn_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, cfg.bm, cfg.bn}, workspace)) {
            return -2;
        }

        /* Try zero-copy wrapping of full A/B/C without ever allocating full-matrix staging copies. */
        if (prewrapped && prewrapped->active) {
            nocopy_A = prewrapped->buf_a;
            nocopy_B = prewrapped->buf_b;
            nocopy_C = prewrapped->buf_c;
        } else {
            if (gpu_encode || want_gpu_scale) {
                nocopy_A = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, A_host, a_span_bytes);
                nocopy_B = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, B_host, b_span_bytes);
            }
            if (gpu_crt || (beta_kind != 0 && want_gpu_scale)) {
                nocopy_C = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C_host, c_span_bytes);
            }
        }

        const bool has_full_a = (nocopy_A != nil);
        const bool has_full_b = (nocopy_B != nil);
        const bool has_full_c = (nocopy_C != nil);
        const bool need_tile_a_f64 = gpu_encode && !has_full_a;
        const bool need_tile_b_f64 = gpu_encode && !has_full_b;
        const bool need_tile_c_f64 = gpu_crt && !has_full_c;

        if (need_tile_a_f64) {
            if (!alloc_stage_shared_buf(ctx->dev, w.a_f64, sizeof(double), {cfg.bm, cfg.bk}, workspace)) {
                return -2;
            }
            packed_a = 1;
        }
        if (need_tile_b_f64) {
            if (!alloc_stage_shared_buf(ctx->dev, ctx->buf_B_f64, sizeof(double), {cfg.bn, cfg.bk}, workspace)) {
                return -2;
            }
            packed_b = 1;
        }
        if (need_tile_c_f64) {
            if (!alloc_stage_shared_buf(ctx->dev, w.c_f64, sizeof(double), {cfg.bm, cfg.bn}, workspace)) {
                return -2;
            }
            packed_c = 1;
        }

        set_moduli(ctx->buf_moduli, s, table.m);
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, alloc_start);

        if (out_info) {
            const int bm_tail = M - (tiles_m - 1) * cfg.bm;
            const int bn_tail = N - (tiles_n - 1) * cfg.bn;
            const int bk_tail = K - (tiles_k - 1) * cfg.bk;
            const int bm_pad_tail = ozaki_mtl_round_up_i(bm_tail, tile.sm);
            const int bn_pad_tail = ozaki_mtl_round_up_i(bn_tail, tile.sn);
            const int bk_pad_tail = ozaki_mtl_round_up_i(bk_tail, 32);
            auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
                return (b != 0 && a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
            };
            const uint64_t total_m_tgs =
                (uint64_t)(tiles_m - 1) * (uint64_t)(bm_pad_max / tile.sm) +
                (uint64_t)(bm_pad_tail / tile.sm);
            const uint64_t total_n_pad =
                (uint64_t)(tiles_n - 1) * (uint64_t)bn_pad_max + (uint64_t)bn_pad_tail;
            const uint64_t total_k_pad =
                (uint64_t)(tiles_k - 1) * (uint64_t)bk_pad_max + (uint64_t)bk_pad_tail;

            out_info->profile.tile_m = tile.sm;
            out_info->profile.tile_n = tile.sn;
            out_info->profile.tile_simdgroups = tile.nsg;
            out_info->profile.effective_k_block = kb;
            out_info->profile.k_block_count =
                (tiles_k - 1) * (1 + (bk_pad_max - 1) / kb) +
                (1 + (bk_pad_tail - 1) / kb);
            out_info->profile.panel_rows = cfg.bm;
            out_info->profile.panel_count = tiles_m * tiles_n;
            out_info->profile.slot_count = 1;
            out_info->profile.b_read_bytes_estimate =
                sat_mul(sat_mul(sat_mul((uint64_t)s, total_m_tgs), total_n_pad), total_k_pad);
        }

        /* Global shifts mu[0..M), nu[0..N) & strict Pre-Write Non-Finite Check. */
        const uint64_t scale_start = rec.clock();
        auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
        auto *nu = static_cast<int32_t *>(ctx->buf_nu.contents);
        bool scaled_gpu = false;
        ozaki_metal_scaling_stats scaling_stats = {};
        bool can_gpu_scale = want_gpu_scale && has_full_a && has_full_b;
        const bool gpu_check_c = (beta_kind != 0) && !c_known_finite && has_full_c;
        if (can_gpu_scale && ws_budget_bytes < UINT64_MAX) {
            if (ro.scale_mode == OZAKI_SCALE_FAST) {
                const uint64_t sc_est = budget_real_gpu_fast_scale_bytes(
                    M, N, K, layout.a_vec_stride, layout.a_elem_stride,
                    layout.b_vec_stride, layout.b_elem_stride);
                if (workspace > ws_budget_bytes || sc_est > ws_budget_bytes - workspace) {
                    can_gpu_scale = false;
                }
            } else {
                can_gpu_scale = false;
            }
        }

        if (can_gpu_scale) {
            const ozaki_metal_strided_view a_view = {
                nocopy_A, 0, layout.a_vec_stride, layout.a_elem_stride
            };
            const ozaki_metal_strided_view b_view = {
                nocopy_B, 0, layout.b_vec_stride, layout.b_elem_stride
            };
            const ozaki_metal_strided_view c_view = {
                nocopy_C, 0, layout.c_row_stride, layout.c_col_stride
            };
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, tile.pso_raw_block,
                tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                M, N, K, a_view, b_view, gpu_check_c ? &c_view : nullptr,
                &table, ro.scale_mode, mu, nu, &scaling_stats);
            if (ws_budget_bytes < UINT64_MAX) {
                ozaki_metal_scaling_trim(ctx->scaling);
            }
            if (scaling_stats.active_bytes > UINT64_MAX - workspace) return -2;
            workspace += scaling_stats.active_bytes;
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                return kMetalBlasNonFinite;
            }
            if (rc == OZAKI_METAL_SCALING_ERROR) {
                return rc;
            }
            if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
                finiteness_ab_verified = true;
                if (gpu_check_c) finiteness_c_verified = true;
            }
        }
        if (!scaled_gpu) {
            if (!finiteness_ab_verified) {
                if (!all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride) ||
                    !all_finite_strided(N, K, B_host, layout.b_vec_stride, layout.b_elem_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_ab_verified = true;
            }
            if (!finiteness_c_verified) {
                if (!all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_c_verified = true;
            }
            const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(M, N, K, ro.scale_mode);
            if (scale_bytes == SIZE_MAX || scale_bytes > UINT64_MAX - workspace) return -2;
            workspace += scale_bytes;
            const int rc = ozaki_compute_shifts_strided_finite(
                M, N, K,
                A_host, layout.a_vec_stride, layout.a_elem_stride,
                B_host, layout.b_elem_stride, layout.b_vec_stride,
                &table, ro.scale_mode, mu, nu);
            if (rc != 0) return rc;
        } else if (!finiteness_c_verified) {
            if (!all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kMetalBlasNonFinite;
            }
            finiteness_c_verified = true;
        }
        rec.host(OZAKI_METAL_STAGE_SCALE, all, scale_start);

        if (out_info) {
            out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
            out_info->profile.actual_crt_backend = gpu_crt ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_crt_mode = actual_crt;
            out_info->profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        }

        reset_crt_out_nf(ctx);
        bool all_tiles_nf_tracked = gpu_crt;

        struct BlockedPending {
            SubmittedCommand cmd = {};
            PanelSlice slice = {};
        };
        struct BlockedDrainGuard {
            BlockedPending slots[2];
            int head = 0;
            int count = 0;

            bool empty() const noexcept { return count == 0; }
            bool full() const noexcept { return count >= 2; }

            void push(BlockedPending pending) noexcept {
                const int idx = (head + count) & 1;
                slots[idx] = pending;
                ++count;
            }

            BlockedPending pop() noexcept {
                BlockedPending front = slots[head];
                slots[head] = {};
                head = (head + 1) & 1;
                --count;
                return front;
            }

            ~BlockedDrainGuard() {
                while (count > 0) {
                    id<MTLCommandBuffer> cb = slots[head].cmd.cb;
                    slots[head] = {};
                    head = (head + 1) & 1;
                    --count;
                    if (cb) [cb waitUntilCompleted];
                }
            }
        } drain_guard;

        const bool track_fused = out_info &&
            ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_FUSED;
        auto drain_one = [&]() -> bool {
            if (drain_guard.empty()) return true;
            BlockedPending front = drain_guard.pop();
            [front.cmd.cb waitUntilCompleted];
            if (front.cmd.cb.status != MTLCommandBufferStatusCompleted) return false;
            if (track_fused) rec.gpu(front.cmd, front.slice, ozaki_mtl_now_ns());
            return true;
        };
        auto drain_all = [&]() -> bool {
            while (!drain_guard.empty()) {
                if (!drain_one()) return false;
            }
            return true;
        };

        /* Track cached tile identities in w.a_mod and ctx->buf_B_mod to eliminate redundant encodes. */
        int cached_a_i0 = -1, cached_a_k0 = -1;
        int cached_b_j0 = -1, cached_b_k0 = -1;
        const bool outer_j_first = (tiles_k == 1) && (tiles_m >= tiles_n);
        const int outer_cnt = outer_j_first ? tiles_n : tiles_m;
        const int inner_cnt = outer_j_first ? tiles_m : tiles_n;
        int out_tile_idx = 0;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (ws_budget_bytes < UINT64_MAX) {
            test_record_live_real_workspace(ctx, reserved_workspace(ctx));
        }
#endif

        for (int oi = 0; oi < outer_cnt; ++oi) {
            for (int ii = 0; ii < inner_cnt; ++ii) {
                const int ti = outer_j_first ? ii : oi;
                const int tj = outer_j_first ? oi : ii;
                const int i0 = ti * cfg.bm;
                const int j0 = tj * cfg.bn;
                const int bm = std::min(cfg.bm, M - i0);
                const int bn = std::min(cfg.bn, N - j0);
                const int bm_pad = ozaki_mtl_round_up_i(bm, tile.sm);
                const int bn_pad = ozaki_mtl_round_up_i(bn, tile.sn);
                const PanelSlice tile_slice = {out_tile_idx++, 0, i0, bm, bm_pad};

                /* Snake K traversal when tiles_k > 1 reuses the boundary A[i0, k_last] tile. */
                const bool reverse_k = (!outer_j_first) && (tiles_k > 1) && ((tj & 1) != 0);

                for (int k_step = 0; k_step < tiles_k; ++k_step) {
                    const int tk = reverse_k ? (tiles_k - 1 - k_step) : k_step;
                    const int k0 = tk * cfg.bk;
                    const int bk = std::min(cfg.bk, K - k0);
                    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
                    const bool is_first_k = (k_step == 0);
                    const bool is_last_k = (k_step + 1 == tiles_k);

                    const bool need_a = (cached_a_i0 != i0 || cached_a_k0 != k0);
                    const bool need_b = (cached_b_j0 != j0 || cached_b_k0 != k0);
                    const bool host_writes_inputs =
                        (need_a && (need_tile_a_f64 || !gpu_encode)) ||
                        (need_b && (need_tile_b_f64 || !gpu_encode)) ||
                        (is_last_k && need_tile_c_f64 && beta_kind != 0);
                    if (host_writes_inputs && !drain_all()) {
                        return -3;
                    }

                    uint32_t a_vec = layout.a_vec_stride;
                    uint32_t a_elem = layout.a_elem_stride;
                    id<MTLBuffer> a_src_buf = nocopy_A;
                    size_t a_src_off = ((size_t)i0 * (size_t)layout.a_vec_stride +
                                        (size_t)k0 * (size_t)layout.a_elem_stride) * sizeof(double);
                    if (need_a) {
                        if (need_tile_a_f64) {
                            pack_subtile_to_tight(
                                A_host, i0, k0, bm, bk,
                                layout.a_vec_stride, layout.a_elem_stride, layout.a_k_contig,
                                static_cast<double *>(w.a_f64.contents));
                            a_src_buf = w.a_f64;
                            a_src_off = 0;
                            a_vec = layout.a_k_contig ? (uint32_t)bk : 1u;
                            a_elem = layout.a_k_contig ? 1u : (uint32_t)bm;
                        } else if (!gpu_encode) {
                            encode_cpu_padded(
                                bm, bk, bm_pad, bk_pad,
                                layout.a_vec_stride, layout.a_elem_stride,
                                A_host + (size_t)i0 * (size_t)layout.a_vec_stride +
                                         (size_t)k0 * (size_t)layout.a_elem_stride,
                                mu + i0, &table, static_cast<int8_t *>(w.a_mod.contents));
                        }
                    }

                    uint32_t b_vec = layout.b_vec_stride;
                    uint32_t b_elem = layout.b_elem_stride;
                    id<MTLBuffer> b_src_buf = nocopy_B;
                    size_t b_src_off = ((size_t)j0 * (size_t)layout.b_vec_stride +
                                        (size_t)k0 * (size_t)layout.b_elem_stride) * sizeof(double);
                    if (need_b) {
                        if (need_tile_b_f64) {
                            pack_subtile_to_tight(
                                B_host, j0, k0, bn, bk,
                                layout.b_vec_stride, layout.b_elem_stride, layout.b_k_contig,
                                static_cast<double *>(ctx->buf_B_f64.contents));
                            b_src_buf = ctx->buf_B_f64;
                            b_src_off = 0;
                            b_vec = layout.b_k_contig ? (uint32_t)bk : 1u;
                            b_elem = layout.b_k_contig ? 1u : (uint32_t)bn;
                        } else if (!gpu_encode) {
                            encode_cpu_padded(
                                bn, bk, bn_pad, bk_pad,
                                layout.b_vec_stride, layout.b_elem_stride,
                                B_host + (size_t)j0 * (size_t)layout.b_vec_stride +
                                         (size_t)k0 * (size_t)layout.b_elem_stride,
                                nu + j0, &table, static_cast<int8_t *>(ctx->buf_B_mod.contents));
                        }
                    }

                    if (is_last_k && need_tile_c_f64 && beta_kind != 0) {
                        pack_subtile_to_tight(
                            C_host, i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major,
                            static_cast<double *>(w.c_f64.contents));
                    }

                    /* Keep at most 2 CBs in flight so GPU stays saturated without huge queues. */
                    while (drain_guard.full()) {
                        if (!drain_one()) return -3;
                    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
                    id<MTLCommandBuffer> cb = test_should_fail_blocked_cb()
                        ? nil : [ctx->queue commandBuffer];
#else
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
#endif
                    if (!cb) return -3;

                    bool enc_ok = true;
                    if (gpu_encode) {
                        if (need_a && need_b) {
                            enc_ok = encode_ab_concurrent_gpu(
                                ctx, cb,
                                bn, bk, bn_pad, bk_pad, s,
                                b_src_buf, b_src_off, b_vec, b_elem,
                                ctx->buf_nu, (size_t)j0 * sizeof(int32_t), ctx->buf_B_mod,
                                bm, bk, bm_pad, bk_pad,
                                a_src_buf, a_src_off, a_vec, a_elem,
                                ctx->buf_mu, (size_t)i0 * sizeof(int32_t), w.a_mod);
                        } else if (need_b) {
                            enc_ok = encode_operand_gpu(
                                ctx, cb, false, bn, bk, bn_pad, bk_pad, s,
                                b_src_buf, b_src_off, b_vec, b_elem,
                                ctx->buf_nu, (size_t)j0 * sizeof(int32_t), ctx->buf_B_mod);
                        } else if (need_a) {
                            enc_ok = encode_operand_gpu(
                                ctx, cb, true, bm, bk, bm_pad, bk_pad, s,
                                a_src_buf, a_src_off, a_vec, a_elem,
                                ctx->buf_mu, (size_t)i0 * sizeof(int32_t), w.a_mod);
                        }
                    }

                    ozaki_mtl_gemm_params_t gp = {bm, bn, bm_pad, bn_pad, bk_pad, 0, 0, 0, 0, 0};
                    gp.swizzle_log2 = resolve_effective_swizzle(
                        ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, bm, bn, tile.sm, tile.sn);
                    bool step_ok = enc_ok && encode_safe_k_blocks(
                        ctx, tile, cb, s, kb, w.a_mod, ctx->buf_B_mod, w.c_rem,
                        ctx->buf_moduli, gp, nil, nil, true, !is_first_k);

                    if (step_ok && is_last_k && gpu_crt) {
                        ozaki_mtl_crt_params_t crt_params = {};
                        ozaki_mtl_fill_crt_params(&table, bm, bn, &crt_params);
                        id<MTLBuffer> c_dst_buf = has_full_c ? nocopy_C : w.c_f64;
                        const uint32_t c_pr = has_full_c
                            ? layout.c_row_stride : (layout.c_row_major ? (uint32_t)bn : 1u);
                        const uint32_t c_pc = has_full_c
                            ? layout.c_col_stride : (layout.c_row_major ? 1u : (uint32_t)bm);
                        const size_t c_off = has_full_c
                            ? (((size_t)i0 * (size_t)layout.c_row_stride +
                                (size_t)j0 * (size_t)layout.c_col_stride) * sizeof(double))
                            : 0;
                        const size_t nu_off = (size_t)j0 * sizeof(int32_t);
                        const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                                   beta_kind == 0 &&
                                                   c_pr == (uint32_t)bn && c_pc == 1u);
                        if (use_fast_crt) {
                            all_tiles_nf_tracked = false;
                            step_ok = encode_crt_fast_gpu(
                                ctx, cb, w, c_dst_buf, c_off, tile_slice, actual_crt, crt_params,
                                nil, nil, nil, nu_off);
                        } else {
                            ozaki_mtl_crt_epilogue_t ep = {};
                            ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
                            bool tile_nf_tracked = false;
                            step_ok = encode_crt_epilogue_gpu(
                                ctx, cb, w, c_dst_buf, c_off, tile_slice, actual_crt, crt_params, ep,
                                nil, nil, nil, &tile_nf_tracked, nu_off);
                            all_tiles_nf_tracked = all_tiles_nf_tracked && tile_nf_tracked;
                        }
                    }
                    if (!step_ok) return -3;

                    if (need_a) {
                        cached_a_i0 = i0;
                        cached_a_k0 = k0;
                    }
                    if (need_b) {
                        cached_b_j0 = j0;
                        cached_b_k0 = k0;
                    }

                    const uint64_t submit_ts = track_fused ? ozaki_mtl_now_ns() : 0;
                    drain_guard.push({{cb, OZAKI_METAL_STAGE_GPU_PANEL, submit_ts, submit_ts}, tile_slice});
                    [cb commit];

                    if (is_last_k && (!gpu_crt || need_tile_c_f64)) {
                        if (!drain_all()) return -3;
                        if (!gpu_crt) {
                            const auto *rem = static_cast<const uint8_t *>(w.c_rem.contents);
                            double *c_tile_ptr = C_host + (size_t)i0 * (size_t)layout.c_row_stride +
                                                 (size_t)j0 * (size_t)layout.c_col_stride;
                            if (!apply_df32_epilogue_panel(
                                    bm, bn, rem, mu + i0, nu + j0, &table,
                                    alpha_dec, alpha, beta, c_tile_ptr, 0,
                                    layout.c_row_stride, layout.c_col_stride)) {
                                return -3;
                            }
                        } else if (need_tile_c_f64) {
                            unpack_tight_to_subtile(
                                static_cast<const double *>(w.c_f64.contents), C_host,
                                i0, j0, bm, bn,
                                layout.c_row_stride, layout.c_col_stride, layout.c_row_major);
                        }
                    }
                }
            }
        }

        if (!drain_all()) return -3;
        if (out_c_nonfinite) {
            *out_c_nonfinite = (!all_tiles_nf_tracked) || read_crt_out_nf(ctx);
        }

        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    rec.finish(ctx, workspace);
    if (out_info) {
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->fell_back_nonfinite = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

/* Core Metal GPU BLAS execution (caller holds ctx->mutex and verified !async_in_flight).
 * Returns 0 on success, kMetalBlasNonFinite (1) if active A, B, or (beta!=0) C0 is
 * non-finite (leaving C 100% untouched), or <0 on error. */
static int run_metal_blas_gpu_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, int lda, size_t a_span_bytes,
    const double *B_host, int ldb, size_t b_span_bytes,
    double beta, double *C_host, int ldc, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding = nullptr,
    bool l21_is_b = false,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr,
    uint64_t ws_budget_bytes = UINT64_MAX) {
    bool budgeted_allow_gpu_scale = true;
    BudgetedPrewrappedNoCopy prewrapped = {};
    if (ws_budget_bytes < UINT64_MAX && !prebound && !l21_encoding) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return kMetalBlasNonFinite;
        }
        ozaki_alpha_decomp_t alpha_check = {};
        if (ozaki_decompose_alpha(alpha, &alpha_check) != 0) {
            return kMetalBlasNonFinite;
        }
        ozaki_moduli_table_t table_check = {};
        if (ozaki_init_moduli_table(ro.s, &table_check) != 0 || !valid_moduli_table(&table_check)) {
            return -1;
        }
        trim_large_standard_workspace_locked(ctx, 0);
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif

        const bool gpu_encode_plan = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
        const bool gpu_crt_plan = (ro.crt_mode != OZAKI_CRT_DF32);
        const bool want_sc_plan =
            (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
        const bool beta_nonzero_plan = (beta != 0.0);

        @autoreleasepool {
            prewrapped.active = true;
            if (gpu_encode_plan || want_sc_plan) {
                prewrapped.buf_a = wrap_nocopy_for_budget(ctx->dev, A_host, a_span_bytes);
                prewrapped.buf_b = wrap_nocopy_for_budget(ctx->dev, B_host, b_span_bytes);
            }
            if (gpu_crt_plan || (beta_nonzero_plan && want_sc_plan)) {
                prewrapped.buf_c = wrap_nocopy_for_budget(ctx->dev, C_host, c_span_bytes);
            }
        }
        const bool nc_a = (prewrapped.buf_a != nil);
        const bool nc_b = (prewrapped.buf_b != nil);
        const bool nc_c = (prewrapped.buf_c != nil);
        Large3DBlockConfig std_3d = {};
        const bool std_wants_3d = choose_large_3d_block_config(
            ctx, M, N, K, ro.s, ro, prebound, l21_encoding, std_3d);

        bool full_fits = false;
        if (!std_wants_3d) {
            uint64_t full_ws = 0;
            if (want_sc_plan &&
                estimate_standard_full_workspace_bytes(
                    ctx, layout, M, N, K, table_check.s, beta, ro, nc_a, nc_b, nc_c, true, full_ws) &&
                full_ws <= ws_budget_bytes) {
                full_fits = true;
                budgeted_allow_gpu_scale = true;
            } else if (estimate_standard_full_workspace_bytes(
                           ctx, layout, M, N, K, table_check.s, beta, ro, nc_a, nc_b, nc_c, false, full_ws) &&
                       full_ws <= ws_budget_bytes) {
                full_fits = true;
                budgeted_allow_gpu_scale = false;
            }
        }
        if (!full_fits) {
            Large3DBlockConfig bud_cfg = {};
            if (!choose_budgeted_3d_block_config(
                    ctx, M, N, K, table_check.s, ro, nc_a, nc_b, nc_c, ws_budget_bytes, bud_cfg)) {
                return -2;
            }
            return run_metal_blas_3d_blocked_locked(
                ctx, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, bud_cfg, start_ns, out_info, c_known_finite, out_c_nonfinite,
                ws_budget_bytes, &prewrapped);
        }
    } else {
        Large3DBlockConfig block_cfg = {};
        if (choose_large_3d_block_config(ctx, M, N, K, ro.s, ro, prebound, l21_encoding, block_cfg)) {
            return run_metal_blas_3d_blocked_locked(
                ctx, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, block_cfg, start_ns, out_info, c_known_finite, out_c_nonfinite);
        }
    }
    if (out_c_nonfinite) *out_c_nonfinite = true;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return kMetalBlasNonFinite;
    }

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    const int s = table.s;
    GemmShape g = {};
    if (!init_shape(ctx, M, N, K, s, ro.prof_opt, g)) {
        return -1;
    }

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);
    const bool want_gpu_scale =
        (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr) &&
        budgeted_allow_gpu_scale;
    const ozaki_crt_mode_t actual_crt = select_crt_mode(&table, ro.crt_mode, gpu_crt);
    const bool split_stages = (ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    ProfileRecorder rec(out_info ? &out_info->profile : nullptr, start_ns,
                        ro.prof_opt.collect_timeline, false);
    const PanelSlice all = {-1, -1, 0, M, 0};

    bool finiteness_ab_verified = false;
    bool finiteness_c_verified = (beta_kind == 0) || c_known_finite;
    if (!want_gpu_scale) {
        if (!all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride) ||
            !all_finite_strided(N, K, B_host, layout.b_vec_stride, layout.b_elem_stride)) {
            return kMetalBlasNonFinite;
        }
        if (!finiteness_c_verified &&
            !all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
            return kMetalBlasNonFinite;
        }
        finiteness_ab_verified = true;
        finiteness_c_verified = true;
    }
    rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start_ns);

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_b = 0;
    int packed_c = 0;

    @autoreleasepool {
        /* Declare temporary NoCopy wrappers BEFORE PanelQueue so any early unwind
         * drains GPU command buffers before releasing caller-backed memory. */
        id<MTLBuffer> nocopy_A = nil;
        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> nocopy_C = nil;

        const uint64_t alloc_start = rec.clock();
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, g.n_pad, g.k_pad}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace)) {
            return -2;
        }

        /* Bind C */
        id<MTLBuffer> buf_C = nil;
        size_t c_base_offset = 0;
        uint32_t c_gpu_row = layout.c_row_stride;
        uint32_t c_gpu_col = layout.c_col_stride;
        bool has_full_c = false;
        bool c_staged_full = false;
        if (prebound && prebound->buf_c) {
            buf_C = prebound->buf_c;
            c_base_offset = prebound->offset_c;
            has_full_c = true;
        } else if (gpu_crt) {
            nocopy_C = prewrapped.active
                ? prewrapped.buf_c : ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C_host, c_span_bytes);
            if (nocopy_C) {
                buf_C = nocopy_C;
                c_base_offset = 0;
                has_full_c = true;
            } else if (beta_kind != 0) {
                /* Stage full C0 when beta != 0 so GPU scaling can scan C0 before any write
                 * and panels can read/write disjoint slices of ctx->buf_C_f64 cleanly. */
                if (alloc_stage_shared_buf(ctx->dev, ctx->buf_C_f64, sizeof(double), {M, N}, workspace)) {
                    buf_C = ctx->buf_C_f64;
                    c_base_offset = 0;
                    c_gpu_row = layout.c_row_major ? (uint32_t)N : 1u;
                    c_gpu_col = layout.c_row_major ? 1u : (uint32_t)M;
                    has_full_c = true;
                    c_staged_full = true;
                    packed_c = 1;
                }
            }
        } else if (beta_kind != 0 && want_gpu_scale) {
            /* DF32 CPU CRT with GPU scaling: try zero-copy wrap of C only for GPU finiteness scan */
            nocopy_C = prewrapped.active
                ? prewrapped.buf_c : ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C_host, c_span_bytes);
            if (nocopy_C) {
                buf_C = nocopy_C;
                c_base_offset = 0;
                has_full_c = true;
            }
        }

        const bool need_panel_c_f64 = gpu_crt && !has_full_c;
        if (need_panel_c_f64) packed_c = 1;

        for (int i = 0; i < g.slot_count; ++i) {
            auto &w = ctx->panels[i];
            if (!ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, g.panel_rows_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, g.panel_rows, N}, workspace) ||
                (need_panel_c_f64 &&
                 !alloc_stage_shared_buf(ctx->dev, w.c_f64, sizeof(double), {g.panel_rows, N}, workspace))) {
                return -2;
            }
        }

        /* Bind B */
        id<MTLBuffer> buf_B = nil;
        size_t b_base_offset = 0;
        uint32_t b_gpu_vec = layout.b_vec_stride;
        uint32_t b_gpu_elem = layout.b_elem_stride;
        bool b_needs_copy = false;
        uint64_t scaling_upload = 0;

        if (prebound && prebound->buf_b) {
            buf_B = prebound->buf_b;
            b_base_offset = prebound->offset_b;
        } else if (gpu_encode || want_gpu_scale) {
            nocopy_B = prewrapped.active
                ? prewrapped.buf_b : ozaki_mtl_wrap_nocopy_buffer(ctx->dev, B_host, b_span_bytes);
            if (nocopy_B) {
                buf_B = nocopy_B;
                b_base_offset = 0;
            } else if (gpu_encode) {
                if (!alloc_stage_shared_buf(ctx->dev, ctx->buf_B_f64, sizeof(double), {N, K}, workspace)) {
                    return -2;
                }
                buf_B = ctx->buf_B_f64;
                b_needs_copy = true;
            } else if (alloc_stage_shared_buf(ctx->dev, ctx->buf_B_f64, sizeof(double), {N, K}, scaling_upload)) {
                buf_B = ctx->buf_B_f64;
                b_needs_copy = true;
            }
            if (b_needs_copy) {
                b_gpu_vec = layout.b_k_contig ? (uint32_t)K : 1u;
                b_gpu_elem = layout.b_k_contig ? 1u : (uint32_t)N;
                packed_b = 1;
            }
        }

        /* Bind A */
        id<MTLBuffer> buf_A = nil;
        size_t a_base_offset = 0;
        uint32_t a_gpu_vec = layout.a_vec_stride;
        uint32_t a_gpu_elem = layout.a_elem_stride;
        bool a_needs_full_copy = false;

        if (prebound && prebound->buf_a) {
            buf_A = prebound->buf_a;
            a_base_offset = prebound->offset_a;
        } else if (gpu_encode || want_gpu_scale) {
            nocopy_A = prewrapped.active
                ? prewrapped.buf_a : ozaki_mtl_wrap_nocopy_buffer(ctx->dev, A_host, a_span_bytes);
            if (nocopy_A) {
                buf_A = nocopy_A;
                a_base_offset = 0;
            } else if ((want_gpu_scale && buf_B) || (gpu_encode && g.panel_count == 1)) {
                uint64_t &acc_ws = want_gpu_scale ? scaling_upload : workspace;
                if (alloc_stage_shared_buf(ctx->dev, ctx->buf_scale_A, sizeof(double), {M, K}, acc_ws)) {
                    buf_A = ctx->buf_scale_A;
                    a_needs_full_copy = true;
                    a_gpu_vec = layout.a_k_contig ? (uint32_t)K : 1u;
                    a_gpu_elem = layout.a_k_contig ? 1u : (uint32_t)M;
                    packed_a = 1;
                }
            }
        }
        workspace += scaling_upload;

        const bool has_full_a = (buf_A != nil);
        const bool can_gpu_scale = want_gpu_scale && has_full_a && (buf_B != nil);
        if (gpu_encode && !has_full_a) {
            for (int i = 0; i < g.slot_count; ++i) {
                if (!alloc_stage_shared_buf(ctx->dev, ctx->panels[i].a_f64, sizeof(double),
                                  {g.panel_rows, K}, workspace)) {
                    return -2;
                }
            }
            packed_a = 1;
        }
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, alloc_start);
        rec.shape(ctx, g);

        /* Copy staged operands into Metal buffers (NEVER reading C0 when beta == 0) */
        const uint64_t input_start = rec.clock();
        if (a_needs_full_copy) {
            pack_strided_to_tight(A_host, layout.a_phys_outer, layout.a_phys_inner,
                                  lda, static_cast<double *>(buf_A.contents));
        }
        if (b_needs_copy) {
            pack_strided_to_tight(B_host, layout.b_phys_outer, layout.b_phys_inner,
                                  ldb, static_cast<double *>(buf_B.contents));
        }
        if (c_staged_full && beta_kind != 0) {
            pack_strided_to_tight(C_host, layout.c_phys_outer, layout.c_phys_inner,
                                  ldc, static_cast<double *>(buf_C.contents));
        }
        set_moduli(ctx->buf_moduli, s, table.m);
        rec.host(OZAKI_METAL_STAGE_INPUT_COPY, all, input_start);

        /* Scaling & Pre-Write Non-Finite Check */
        const uint64_t scale_start = rec.clock();
        auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
        auto *nu = static_cast<int32_t *>(ctx->buf_nu.contents);
        bool scaled_gpu = false;
        bool single_cb_done = false;
        ozaki_metal_scaling_stats scaling_stats = {};
        const bool gpu_check_c = (beta_kind != 0) && !c_known_finite && has_full_c && (buf_C != nil);

        const bool try_single_cb =
            !split_stages && can_gpu_scale &&
            (ro.scale_mode == OZAKI_SCALE_FAST ||
             (ro.scale_mode == OZAKI_SCALE_ACCU && g.tile.pso_raw_block && ctx->max_safe_k_block >= 32)) &&
            gpu_encode && gpu_crt && actual_crt == OZAKI_CRT_LIMB16 &&
            g.panel_count == 1 && (beta_kind == 0 || c_known_finite || gpu_check_c) &&
            ctx->pso_encode_direct_vec4_guarded && ctx->pso_encode_trans_vec4_128_guarded &&
            g.tile.pso_mod_u8_guarded &&
            ctx->pso_crt_limb16_fast_guarded && ctx->pso_crt_limb16_epilogue_guarded;

        /* Pipelined multi-CB fused-A + overlapped-B path for beta == 0 full-matrix calls:
         *  - Fuses direct A scaling + finalize + encode into one pass (eliminates 2nd DRAM read of A)
         *  - Splits page-aligned NoCopy A into sub-CBs so GPU starts immediately while IOGPU
         *    wires remaining A/B/C pages concurrently across cb_a*, cb_b, cb_c
         *  - Overlaps contiguous row-strip CPU NEON scale_B with cb_a* wiring + FUSED A
         *    (or fuses direct B when b_elem_stride == 1). */
        const bool try_pipelined_fast =
            ws_budget_bytes == UINT64_MAX &&
            try_single_cb &&
            ro.scale_mode == OZAKI_SCALE_FAST &&
            beta_kind == 0 &&
            !prebound &&
            ctx->pso_fused_scale_encode_direct &&
            ctx->pso_fused_scale_encode_direct.maxTotalThreadsPerThreadgroup >= 256 &&
            a_gpu_elem == 1u && (a_gpu_vec & 1u) == 0u && (a_base_offset & 15u) == 0u &&
            K <= 65536 && (g.k_pad & 3) == 0 &&
            M >= 1024 && N >= 1024 && K >= 1024;

        if (try_pipelined_fast) {
            const PanelSlice p = g.panel(0);
            auto &w = ctx->panels[0];
            const bool b_fused_direct =
                (b_gpu_elem == 1u) && ((b_gpu_vec & 1u) == 0u) && ((b_base_offset & 15u) == 0u);
            const bool b_on_cpu = !b_fused_direct && (b_gpu_vec == 1u) && (b_gpu_elem >= (uint32_t)N);
            const ozaki_metal_strided_view b_view = {buf_B, b_base_offset, b_gpu_vec, b_gpu_elem};

            struct AChunk {
                id<MTLBuffer> buf;
                size_t offset;
                uint32_t row_offset;
                uint32_t rows;
            };
            struct BChunk {
                id<MTLBuffer> buf;
                uint32_t k_offset;
                uint32_t k_len;
            };
            /* Declare chunk buffers strictly BEFORE drain_guard so any early unwind
             * waits for all committed CBs before releasing caller-backed NoCopy views. */
            std::vector<AChunk> a_chunks;
            std::vector<BChunk> b_chunks;
            auto try_split_a_nocopy = [&](std::initializer_list<int> splits) -> bool {
                if (!nocopy_A || a_needs_full_copy) return false;
                const size_t ps = ozaki_mtl_host_page_size();
                const size_t max_len = ctx->dev.maxBufferLength;
                std::vector<AChunk> cand;
                int row_off = 0;
                int idx = 0;
                const int n_splits = (int)splits.size();
                for (int r : splits) {
                    const bool is_last = (idx + 1 == n_splits);
                    if (r <= 0 || row_off + r > M) return false;
                    if (!is_last && row_off + r >= M) return false;
                    if (is_last && row_off + r != M) return false;
                    const size_t off_bytes = (size_t)row_off * (size_t)a_gpu_vec * sizeof(double);
                    if (off_bytes > a_span_bytes || (off_bytes % ps) != 0) return false;
                    const size_t rem_bytes = a_span_bytes - off_bytes;
                    const size_t chunk_bytes = is_last
                        ? rem_bytes
                        : ((size_t)r * (size_t)a_gpu_vec * sizeof(double));
                    if (chunk_bytes > rem_bytes || chunk_bytes < ps ||
                        (chunk_bytes % ps) != 0 || chunk_bytes > max_len) {
                        return false;
                    }
                    const uint8_t *base = reinterpret_cast<const uint8_t *>(A_host) + off_bytes;
                    id<MTLBuffer> sub = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, base, chunk_bytes);
                    if (!sub) return false;
                    cand.push_back({sub, 0, (uint32_t)row_off, (uint32_t)r});
                    row_off += r;
                    ++idx;
                }
                a_chunks = std::move(cand);
                return true;
            };
            auto try_split_b_nocopy = [&](std::initializer_list<int> splits) -> bool {
                if (!nocopy_B || b_needs_copy) return false;
                const size_t ps = ozaki_mtl_host_page_size();
                const size_t max_len = ctx->dev.maxBufferLength;
                std::vector<BChunk> cand;
                int k_off = 0;
                int idx = 0;
                const int n_splits = (int)splits.size();
                for (int kl : splits) {
                    const bool is_last = (idx + 1 == n_splits);
                    if (kl <= 0 || k_off + kl > K) return false;
                    if ((k_off & 127) != 0) return false;
                    if (!is_last && ((kl & 127) != 0 || k_off + kl >= K)) return false;
                    if (is_last && k_off + kl != K) return false;
                    const size_t off_bytes = (size_t)k_off * (size_t)b_gpu_elem * sizeof(double);
                    if (off_bytes > b_span_bytes || (off_bytes % ps) != 0) return false;
                    const size_t rem_bytes = b_span_bytes - off_bytes;
                    const size_t chunk_bytes = is_last
                        ? rem_bytes
                        : ((size_t)kl * (size_t)b_gpu_elem * sizeof(double));
                    if (chunk_bytes > rem_bytes || chunk_bytes < ps ||
                        (chunk_bytes % ps) != 0 || chunk_bytes > max_len) {
                        return false;
                    }
                    const uint8_t *base = reinterpret_cast<const uint8_t *>(B_host) + off_bytes;
                    id<MTLBuffer> sub = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, base, chunk_bytes);
                    if (!sub) return false;
                    cand.push_back({sub, (uint32_t)k_off, (uint32_t)kl});
                    k_off += kl;
                    ++idx;
                }
                b_chunks = std::move(cand);
                return true;
            };

            /* Apple10 monotonic K-chunked concurrent A+B NoCopy pipeline:
             *  - Decides split eligibility BEFORE preparing the scaling plan so
             *    a_lane_terms & FP32 finalize margins match the exact 128 vs 256 TG width
             *  - Submits A_pre={512, 1024} while CPU NEON computes nu(B)
             *  - Co-schedules remaining 5 A chunks (128-thread fused_A) with 5 K-chunked
             *    NoCopy B chunks (unguarded 128B transposed encode) inside
             *    MTLDispatchTypeConcurrent CBs so IOGPU wiring and GPU execution overlap
             *    without concurrent status_flag R/W hazards
             *  - Submits isolated single-dispatch cb_gemm + cb_crt matching raw_int8 geometry. */
            /* Activate monotonic K-chunked concurrent A+B overlap strictly above 4096^3
             * volume, where encode latency amortizes multi-chunk dispatch overhead; at
             * <= 4096^3, single-dispatch B encode avoids chunk fragmentation uniformly
             * across all moduli counts s and shapes. */
            const __uint128_t gemm_volume =
                (__uint128_t)(uint64_t)M * (__uint128_t)(uint64_t)N * (__uint128_t)(uint64_t)K;
            constexpr __uint128_t kConcurrentAbMinVolume =
                (__uint128_t)4096u * (__uint128_t)4096u * (__uint128_t)4096u;
            const bool want_concurrent_ab =
                ctx->supports_apple10 &&
                b_on_cpu && nocopy_A && !a_needs_full_copy && nocopy_B && !b_needs_copy &&
                ctx->pso_fused_scale_encode_direct_128 &&
                ctx->pso_fused_scale_encode_direct_128.maxTotalThreadsPerThreadgroup >= 128 &&
                ctx->pso_encode_trans_vec4_128_kchunk &&
                ctx->pso_encode_trans_vec4_128_kchunk.maxTotalThreadsPerThreadgroup >= 256 &&
                M >= 4096 && K >= 4096 && N >= 2048 &&
                gemm_volume > kConcurrentAbMinVolume;

            bool concurrent_ab_ok = false;
            if (want_concurrent_ab) {
                concurrent_ab_ok =
                    try_split_a_nocopy({512, 1024, 512, 768, 768, 384, M - 3968}) &&
                    try_split_b_nocopy({512, 1024, 1280, 1024, K - 3840});
                if (!concurrent_ab_ok) {
                    a_chunks.clear();
                    b_chunks.clear();
                }
            }

            ozaki_metal_fast_scale_plan scale_plan = {};
            ozaki_mtl_fused_se_params_t fused_a = {};
            ozaki_mtl_fused_se_params_t fused_b = {};
            id<MTLBuffer> a_scan_buf = nil;
            id<MTLBuffer> b_scan_buf = nil;
            const int prep_rc = ozaki_metal_prepare_fused_plan(
                ctx->scaling, M, N, K, p.rows_pad, g.n_pad, g.k_pad, s,
                a_gpu_vec, b_gpu_vec, b_gpu_elem, b_base_offset,
                b_on_cpu, b_fused_direct, &table,
                &scale_plan, &fused_a, b_fused_direct ? &fused_b : nullptr,
                &a_scan_buf, b_fused_direct ? &b_scan_buf : nullptr,
                concurrent_ab_ok ? 128u : 256u);

            if (prep_rc == OZAKI_METAL_SCALING_OK) {
                const uint32_t std_mod_tag = standard_moduli_tag_u16(s, table.m);
                fused_a.pad0 = std_mod_tag;
                if (b_fused_direct) fused_b.pad0 = std_mod_tag;

                ozaki_mtl_gemm_params_t gp = g.params(p);
                gp.swizzle_log2 = resolve_effective_swizzle(
                    ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, p.rows, g.n, g.tile_m, g.tile_n);
                ozaki_mtl_crt_params_t crt_params = {};
                ozaki_mtl_fill_crt_params(&table, p.rows, N, &crt_params);

                id<MTLBuffer> c_dst_buf = has_full_c ? buf_C : w.c_f64;
                const uint32_t c_pr = has_full_c
                    ? c_gpu_row : (layout.c_row_major ? (uint32_t)N : 1u);
                const uint32_t c_pc = has_full_c
                    ? c_gpu_col : (layout.c_row_major ? 1u : (uint32_t)p.rows);
                const size_t c_off = has_full_c ? c_base_offset : 0;
                const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                           beta_kind == 0 &&
                                           c_pr == (uint32_t)N && c_pc == 1u);
                ozaki_mtl_crt_epilogue_t ep = {};
                if (!use_fast_crt) {
                    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
                }

                if (!concurrent_ab_ok) {
                    bool split_ok = false;
                    if (nocopy_A && !a_needs_full_copy) {
                        if (M >= 2048) {
                            split_ok = try_split_a_nocopy({512, 1024, M - 1536}) ||
                                       try_split_a_nocopy({M / 2, M - M / 2});
                        } else if (M >= 1024) {
                            split_ok = try_split_a_nocopy({256, M - 256});
                        }
                    }
                    if (!split_ok) {
                        a_chunks.push_back({buf_A, a_base_offset, 0u, (uint32_t)M});
                    }
                }

                struct PipelinedCommand {
                    SubmittedCommand cmd;
                    PanelSlice slice;
                };
                struct PipelinedDrainGuard {
                    std::vector<PipelinedCommand> cbs;
                    ~PipelinedDrainGuard() {
                        for (const auto &pending : cbs) {
                            [pending.cmd.cb waitUntilCompleted];
                        }
                    }
                } drain_guard;
                const bool record_pipeline = out_info &&
                    ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_FUSED;
                auto submit_pipeline_cb = [&](id<MTLCommandBuffer> cb, ozaki_metal_stage_t stage,
                                              const PanelSlice &slice) {
                    const uint64_t submit = record_pipeline ? ozaki_mtl_now_ns() : 0;
                    drain_guard.cbs.push_back({{cb, stage, submit, submit}, slice});
                    [cb commit];
                };

                uint32_t cpu_b_fallback = 0u;
                if (concurrent_ab_ok) {
                    for (size_t ci = 0; ci < 2; ++ci) {
                        const auto &ch = a_chunks[ci];
                        ozaki_mtl_fused_se_params_t fc = fused_a;
                        fc.rows = ch.rows;
                        fc.row_offset = ch.row_offset;
                        id<MTLCommandBuffer> cb_a = [ctx->queue commandBuffer];
                        if (!cb_a || !encode_fused_scale_direct_cb(
                                ctx, cb_a, ch.buf, ch.offset, ctx->buf_mu, a_scan_buf,
                                w.a_mod, scale_plan.status_flag, fc, ch.rows, true)) {
                            return -3;
                        }
                        submit_pipeline_cb(cb_a, OZAKI_METAL_STAGE_GPU_PANEL,
                                           {p.index, p.slot, (int)ch.row_offset, (int)ch.rows, (int)ch.rows});
                    }

                    const int b_rc = cpu_neon_scale_cols_rowstrip(
                        K, N, B_host, (size_t)b_gpu_elem, scale_plan.log2_budget,
                        ctx->cpu_scale_sum_scratch, ctx->cpu_scale_max_scratch,
                        nu, &cpu_b_fallback);
                    if (b_rc == 1) {
                        return kMetalBlasNonFinite;
                    }
                    if (b_rc < 0) {
                        return b_rc;
                    }
                    workspace += (ctx->cpu_scale_sum_scratch.size() +
                                  ctx->cpu_scale_max_scratch.size()) * sizeof(double);

                    for (size_t ci = 0; ci < b_chunks.size(); ++ci) {
                        const auto &ach = a_chunks[2 + ci];
                        const auto &bch = b_chunks[ci];
                        const bool is_last = (ci + 1 == b_chunks.size());

                        ozaki_mtl_fused_se_params_t fc = fused_a;
                        fc.rows = ach.rows;
                        fc.row_offset = ach.row_offset;
                        const uint32_t tg_rows = is_last
                            ? ((uint32_t)p.rows_pad - ach.row_offset) : ach.rows;

                        const ozaki_mtl_encode_kchunk_params_t kp = {
                            N, K, g.n_pad, g.k_pad, s, std_mod_tag,
                            b_gpu_vec, b_gpu_elem, bch.k_offset, bch.k_len
                        };
                        const NSUInteger b_grid_x = is_last
                            ? (((NSUInteger)(g.k_pad - (int)bch.k_offset) + 127) / 128)
                            : ((NSUInteger)bch.k_len / 128);

                        id<MTLCommandBuffer> cb_conc = [ctx->queue commandBuffer];
                        if (!cb_conc) return -3;
                        id<MTLComputeCommandEncoder> enc =
                            [cb_conc computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        if (!enc) return -3;
                        const bool ok_a = encode_fused_scale_direct_enc(
                            ctx, enc, ctx->pso_fused_scale_encode_direct_128, 128,
                            ach.buf, ach.offset, ctx->buf_mu, a_scan_buf,
                            w.a_mod, scale_plan.status_flag, fc, tg_rows);
                        const bool ok_b = ok_a && encode_trans_vec4_128_kchunk_enc(
                            ctx, enc, bch.buf, ctx->buf_nu, ctx->buf_B_mod, kp, b_grid_x);
                        [enc endEncoding];
                        if (!ok_b) return -3;
                        submit_pipeline_cb(cb_conc, OZAKI_METAL_STAGE_GPU_PANEL,
                                           {p.index, p.slot, (int)ach.row_offset, (int)ach.rows, (int)tg_rows});
                    }

                    id<MTLCommandBuffer> cb_gemm = [ctx->queue commandBuffer];
                    if (!cb_gemm || !encode_safe_k_blocks(
                            ctx, g.tile, cb_gemm, s, g.k_block, w.a_mod, ctx->buf_B_mod,
                            w.c_rem, ctx->buf_moduli, gp, nil, scale_plan.status_flag)) {
                        return -3;
                    }
                    submit_pipeline_cb(cb_gemm, OZAKI_METAL_STAGE_GEMM_MOD_U8, p);
                } else {
                    for (size_t ci = 0; ci < a_chunks.size(); ++ci) {
                        const auto &ch = a_chunks[ci];
                        const bool is_last = (ci + 1 == a_chunks.size());
                        ozaki_mtl_fused_se_params_t fc = fused_a;
                        fc.rows = ch.rows;
                        fc.row_offset = ch.row_offset;
                        const uint32_t tg_rows = is_last
                            ? ((uint32_t)p.rows_pad - ch.row_offset) : ch.rows;
                        id<MTLCommandBuffer> cb_a = [ctx->queue commandBuffer];
                        if (!cb_a || !encode_fused_scale_direct_cb(
                                ctx, cb_a, ch.buf, ch.offset, ctx->buf_mu, a_scan_buf,
                                w.a_mod, scale_plan.status_flag, fc, tg_rows)) {
                            return -3;
                        }
                        submit_pipeline_cb(cb_a, OZAKI_METAL_STAGE_GPU_PANEL,
                                           {p.index, p.slot, (int)ch.row_offset, (int)ch.rows, (int)tg_rows});
                    }

                    if (b_on_cpu) {
                        const double *b_row_ptr = b_needs_copy
                            ? static_cast<const double *>(buf_B.contents) : B_host;
                        const int b_rc = cpu_neon_scale_cols_rowstrip(
                            K, N, b_row_ptr, (size_t)b_gpu_elem, scale_plan.log2_budget,
                            ctx->cpu_scale_sum_scratch, ctx->cpu_scale_max_scratch,
                            nu, &cpu_b_fallback);
                        if (b_rc == 1) {
                            return kMetalBlasNonFinite;
                        }
                        if (b_rc < 0) {
                            return b_rc;
                        }
                        workspace += (ctx->cpu_scale_sum_scratch.size() +
                                      ctx->cpu_scale_max_scratch.size()) * sizeof(double);
                    }

                    id<MTLCommandBuffer> cb_b = [ctx->queue commandBuffer];
                    if (!cb_b) return -3;
                    bool cb_b_ok = false;
                    if (b_fused_direct) {
                        cb_b_ok = encode_fused_scale_direct_cb(
                            ctx, cb_b, buf_B, b_base_offset, ctx->buf_nu, b_scan_buf,
                            ctx->buf_B_mod, scale_plan.status_flag, fused_b, (uint32_t)g.n_pad);
                    } else if (b_on_cpu) {
                        cb_b_ok = encode_operand_gpu(
                            ctx, cb_b, false, N, K, g.n_pad, g.k_pad, s,
                            buf_B, b_base_offset, b_gpu_vec, b_gpu_elem,
                            ctx->buf_nu, 0, ctx->buf_B_mod, scale_plan.status_flag);
                    } else {
                        cb_b_ok = (ozaki_metal_encode_fast_b_only_cb(
                                       ctx->scaling, cb_b, scale_plan, b_view, ctx->buf_nu) ==
                                   OZAKI_METAL_SCALING_OK) &&
                                  encode_operand_gpu(
                                      ctx, cb_b, false, N, K, g.n_pad, g.k_pad, s,
                                      buf_B, b_base_offset, b_gpu_vec, b_gpu_elem,
                                      ctx->buf_nu, 0, ctx->buf_B_mod, scale_plan.status_flag);
                    }
                    cb_b_ok = cb_b_ok && encode_safe_k_blocks(
                        ctx, g.tile, cb_b, s, g.k_block, w.a_mod, ctx->buf_B_mod,
                        w.c_rem, ctx->buf_moduli, gp, nil, scale_plan.status_flag);
                    if (!cb_b_ok) return -3;
                    submit_pipeline_cb(cb_b, OZAKI_METAL_STAGE_GPU_PANEL, p);
                }

                id<MTLCommandBuffer> cb_c = [ctx->queue commandBuffer];
                const bool cb_c_ok = cb_c && (use_fast_crt
                    ? encode_crt_fast_gpu(ctx, cb_c, w, c_dst_buf, c_off, p, actual_crt, crt_params,
                                          scale_plan.status_flag)
                    : encode_crt_epilogue_gpu(ctx, cb_c, w, c_dst_buf, c_off, p, actual_crt, crt_params,
                                              ep, scale_plan.status_flag));
                if (!cb_c_ok) return -3;
                submit_pipeline_cb(cb_c, OZAKI_METAL_STAGE_CRT, p);

                bool all_completed = true;
                for (const auto &pending : drain_guard.cbs) {
                    [pending.cmd.cb waitUntilCompleted];
                    if (pending.cmd.cb.status == MTLCommandBufferStatusCompleted) {
                        if (record_pipeline) rec.gpu(pending.cmd, pending.slice, ozaki_mtl_now_ns());
                    } else {
                        all_completed = false;
                    }
                }
                drain_guard.cbs.clear();
                if (!all_completed) return -3;

                const double *a_host_res = a_needs_full_copy
                    ? static_cast<const double *>(buf_A.contents) : A_host;
                const double *b_host_res = b_needs_copy
                    ? static_cast<const double *>(buf_B.contents) : B_host;
                const int res_rc = ozaki_metal_resolve_fast_shifts_partial(
                    ctx->scaling, scale_plan, a_host_res, b_host_res, b_on_cpu,
                    mu, nu, &scaling_stats);
                scaling_stats.fast_host_vectors += cpu_b_fallback;
                workspace += scaling_stats.active_bytes;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    return kMetalBlasNonFinite;
                }
                if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    return res_rc;
                }
                scaled_gpu = true;
                finiteness_ab_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    if (need_panel_c_f64) {
                        const uint64_t t = rec.clock();
                        unpack_tight_to_panel(
                            static_cast<const double *>(w.c_f64.contents), C_host,
                            p.row_begin, p.rows, N, layout.c_row_stride, layout.c_col_stride,
                            layout.c_row_major);
                        rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                    }
                    single_cb_done = true;
                }
            }
        }

        if (!scaled_gpu && try_single_cb) {
            const PanelSlice p = g.panel(0);
            auto &w = ctx->panels[0];
            const ozaki_metal_strided_view a_view = {buf_A, a_base_offset, a_gpu_vec, a_gpu_elem};
            const ozaki_metal_strided_view b_view = {buf_B, b_base_offset, b_gpu_vec, b_gpu_elem};
            const ozaki_metal_strided_view c_view = {buf_C, c_base_offset, c_gpu_row, c_gpu_col};
            ozaki_mtl_gemm_params_t gp = g.params(p);
            gp.swizzle_log2 = resolve_effective_swizzle(
                ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, p.rows, g.n, g.tile_m, g.tile_n);
            ozaki_mtl_crt_params_t crt_params = {};
            ozaki_mtl_fill_crt_params(&table, p.rows, N, &crt_params);

            id<MTLBuffer> c_dst_buf = has_full_c ? buf_C : w.c_f64;
            const uint32_t c_pr = has_full_c
                ? c_gpu_row : (layout.c_row_major ? (uint32_t)N : 1u);
            const uint32_t c_pc = has_full_c
                ? c_gpu_col : (layout.c_row_major ? 1u : (uint32_t)p.rows);
            const size_t c_off = has_full_c ? c_base_offset : 0;
            const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                       beta_kind == 0 &&
                                       c_pr == (uint32_t)N && c_pc == 1u);
            ozaki_mtl_crt_epilogue_t ep = {};
            if (!use_fast_crt) {
                ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
            }

            const bool use_vec4_c_check =
                gpu_check_c && (c_pc == 1u) && (ctx->pso_check_finite_vec4 != nil);
            reset_crt_out_nf(ctx);
            bool single_cb_nf_tracked = false;
            PanelQueue queue(ctx, rec);
            ozaki_metal_fast_scale_plan fast_plan = {};
            ozaki_metal_accu_scale_plan accu_plan = {};
            int enc_scale_rc = OZAKI_METAL_SCALING_FALLBACK;
            const bool submitted = queue.submit(p, OZAKI_METAL_STAGE_GPU_PANEL, [&](id<MTLCommandBuffer> cb) {
                id<MTLBuffer> status_flag = nil;
                if (ro.scale_mode == OZAKI_SCALE_ACCU) {
                    enc_scale_rc = ozaki_metal_encode_accu_scale_single_cb(
                        ctx->scaling, cb, g.tile.pso_raw_block,
                        g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                        M, N, K, a_view, b_view,
                        (gpu_check_c && !use_vec4_c_check) ? &c_view : nullptr, &table,
                        ctx->buf_mu, ctx->buf_nu, &accu_plan);
                    if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                    status_flag = accu_plan.status_flag;
                } else {
                    enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                        ctx->scaling, cb, M, N, K, a_view, b_view,
                        (gpu_check_c && !use_vec4_c_check) ? &c_view : nullptr, &table,
                        ctx->buf_mu, ctx->buf_nu, &fast_plan);
                    if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                    status_flag = fast_plan.status_flag;
                }
                return (!use_vec4_c_check ||
                        encode_check_finite_matrix_gpu(
                            ctx, cb, c_dst_buf, c_off, M, N, 0u, ep, status_flag)) &&
                       encode_ab_concurrent_gpu(
                           ctx, cb,
                           N, K, g.n_pad, g.k_pad, s,
                           buf_B, b_base_offset, b_gpu_vec, b_gpu_elem,
                           ctx->buf_nu, 0, ctx->buf_B_mod,
                           p.rows, K, p.rows_pad, g.k_pad,
                           buf_A, a_base_offset, a_gpu_vec, a_gpu_elem,
                           ctx->buf_mu, 0, w.a_mod,
                           status_flag) &&
                       encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, ctx->buf_B_mod,
                                            w.c_rem, ctx->buf_moduli, gp, nil, status_flag) &&
                       (use_fast_crt
                           ? encode_crt_fast_gpu(ctx, cb, w, c_dst_buf, c_off, p, actual_crt, crt_params,
                                                 status_flag)
                           : encode_crt_epilogue_gpu(ctx, cb, w, c_dst_buf, c_off, p, actual_crt, crt_params,
                                                     ep, status_flag, nil, nil,
                                                     &single_cb_nf_tracked));
            });
            if (submitted) {
                if (!queue.retire(p)) return -3;
                const int res_rc = (ro.scale_mode == OZAKI_SCALE_ACCU)
                    ? ozaki_metal_resolve_accu_shifts_cb(
                          ctx->scaling, ctx->queue, accu_plan, mu, nu, &scaling_stats)
                    : ozaki_metal_resolve_fast_shifts_cb(
                          ctx->scaling, fast_plan, a_view, b_view, mu, nu, &scaling_stats);
                if (ws_budget_bytes < UINT64_MAX) {
                    ozaki_metal_scaling_trim(ctx->scaling);
                }
                if (scaling_stats.active_bytes > UINT64_MAX - workspace) return -2;
                workspace += scaling_stats.active_bytes;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    return kMetalBlasNonFinite;
                }
                if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    return res_rc;
                }
                scaled_gpu = true;
                finiteness_ab_verified = true;
                if (gpu_check_c) finiteness_c_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    if (need_panel_c_f64) {
                        const uint64_t t = rec.clock();
                        unpack_tight_to_panel(
                            static_cast<const double *>(w.c_f64.contents), C_host,
                            p.row_begin, p.rows, N, layout.c_row_stride, layout.c_col_stride,
                            layout.c_row_major);
                        rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                    }
                    single_cb_done = true;
                    if (out_c_nonfinite) {
                        *out_c_nonfinite = (!single_cb_nf_tracked) || read_crt_out_nf(ctx);
                    }
                    if (ro.scale_mode == OZAKI_SCALE_FAST && l21_encoding && prebound &&
                        p.row_begin == 0 && p.rows == M) {
                        if (l21_is_b && buf_B == prebound->buf_b &&
                            b_base_offset == prebound->offset_b) {
                            *l21_encoding = {
                                buf_B, fast_plan.status_flag, b_base_offset, b_gpu_vec, b_gpu_elem,
                                N, K, g.n_pad, g.k_pad, s, g.tile_m, g.tile_n, g.tile_nsg,
                                g.k_block, true
                            };
                        } else if (!l21_is_b && buf_A == prebound->buf_a &&
                                   a_base_offset == prebound->offset_a && p.slot == 0) {
                            *l21_encoding = {
                                buf_A, fast_plan.status_flag, a_base_offset, a_gpu_vec, a_gpu_elem,
                                M, K, p.rows_pad, g.k_pad, s, g.tile_m, g.tile_n, g.tile_nsg,
                                g.k_block, false
                            };
                        }
                    }
                }
            } else if (enc_scale_rc != OZAKI_METAL_SCALING_FALLBACK) {
                return -3;
            }
        }

        if (!scaled_gpu && can_gpu_scale) {
            const ozaki_metal_strided_view a_view = {buf_A, a_base_offset, a_gpu_vec, a_gpu_elem};
            const ozaki_metal_strided_view b_view = {buf_B, b_base_offset, b_gpu_vec, b_gpu_elem};
            const ozaki_metal_strided_view c_view = {buf_C, c_base_offset, c_gpu_row, c_gpu_col};
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, g.tile.pso_raw_block,
                g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                M, N, K, a_view, b_view, gpu_check_c ? &c_view : nullptr,
                &table, ro.scale_mode, mu, nu, &scaling_stats);
            if (ws_budget_bytes < UINT64_MAX) {
                ozaki_metal_scaling_trim(ctx->scaling);
            }
            if (scaling_stats.active_bytes > UINT64_MAX - workspace) return -2;
            workspace += scaling_stats.active_bytes;
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                return kMetalBlasNonFinite;
            }
            if (rc == OZAKI_METAL_SCALING_ERROR) {
                return rc;
            }
            if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
                finiteness_ab_verified = true;
                if (gpu_check_c) finiteness_c_verified = true;
            }
        }
        if (!scaled_gpu) {
            if (!finiteness_ab_verified) {
                if (!all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride) ||
                    !all_finite_strided(N, K, B_host, layout.b_vec_stride, layout.b_elem_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_ab_verified = true;
            }
            if (!finiteness_c_verified) {
                if (!all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_c_verified = true;
            }
            const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(M, N, K, ro.scale_mode);
            if (scale_bytes == SIZE_MAX || scale_bytes > UINT64_MAX - workspace) return -2;
            workspace += scale_bytes;
            const int rc = ozaki_compute_shifts_strided_finite(
                M, N, K,
                A_host, layout.a_vec_stride, layout.a_elem_stride,
                B_host, layout.b_elem_stride, layout.b_vec_stride,
                &table, ro.scale_mode, mu, nu);
            if (rc != 0) return rc;
        } else if (!finiteness_c_verified) {
            /* GPU checked A & B, but C0 was not in a full Metal buffer (e.g. DF32 or huge matrix) */
            if (!all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kMetalBlasNonFinite;
            }
            finiteness_c_verified = true;
        }
        rec.host(OZAKI_METAL_STAGE_SCALE, all, scale_start);

        if (out_info) {
            out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
            out_info->profile.actual_crt_backend = gpu_crt ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_crt_mode = actual_crt;
            out_info->profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        }

        if (!single_cb_done) {
        if (!gpu_encode) {
            const uint64_t t = rec.clock();
            encode_cpu_padded(N, K, g.n_pad, g.k_pad, layout.b_vec_stride, layout.b_elem_stride,
                              B_host, nu, &table, static_cast<int8_t *>(ctx->buf_B_mod.contents));
            rec.host(OZAKI_METAL_STAGE_ENCODE_B, all, t);
        }

        ozaki_mtl_crt_params_t crt_params = {};
        if (gpu_crt) ozaki_mtl_fill_crt_params(&table, g.panel_rows, N, &crt_params);

        reset_crt_out_nf(ctx);
        bool all_panels_nf_tracked = gpu_crt;
        {
            PanelQueue queue(ctx, rec);
            auto retire = [&](const PanelSlice &p) -> bool {
                if (!queue.retire(p)) return false;
                const auto &w = ctx->panels[p.slot];
                const auto *rem = static_cast<const uint8_t *>(w.c_rem.contents);
                if (!gpu_crt) {
                    const uint64_t crt_start = rec.clock();
                    if (!apply_df32_epilogue_panel(
                            p.rows, N, rem, mu + p.row_begin, nu, &table,
                            alpha_dec, alpha, beta, C_host, p.row_begin,
                            layout.c_row_stride, layout.c_col_stride)) {
                        return false;
                    }
                    rec.host(OZAKI_METAL_STAGE_CRT, p, crt_start);
                } else if (need_panel_c_f64) {
                    const uint64_t t = rec.clock();
                    unpack_tight_to_panel(
                        static_cast<const double *>(w.c_f64.contents), C_host,
                        p.row_begin, p.rows, N, layout.c_row_stride, layout.c_col_stride,
                        layout.c_row_major);
                    rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                }
                return true;
            };

            for (int i = 0; i < g.panel_count; ++i) {
                if (!split_stages && i >= g.slot_count && !retire(g.panel(i - g.slot_count))) {
                    return -3;
                }
                const PanelSlice p = g.panel(i);
                auto &w = ctx->panels[p.slot];

                uint32_t a_panel_vec = a_gpu_vec;
                uint32_t a_panel_elem = a_gpu_elem;
                if (gpu_encode && !has_full_a) {
                    const uint64_t t = rec.clock();
                    pack_panel_to_tight(A_host, p.row_begin, p.rows, K,
                                        layout.a_vec_stride, layout.a_elem_stride,
                                        layout.a_k_contig,
                                        static_cast<double *>(w.a_f64.contents));
                    a_panel_vec = layout.a_k_contig ? (uint32_t)K : 1u;
                    a_panel_elem = layout.a_k_contig ? 1u : (uint32_t)p.rows;
                    rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
                } else if (!gpu_encode) {
                    const uint64_t t = rec.clock();
                    encode_cpu_padded(p.rows, K, p.rows_pad, g.k_pad,
                                      layout.a_vec_stride, layout.a_elem_stride,
                                      A_host + (size_t)p.row_begin * (size_t)layout.a_vec_stride,
                                      mu + p.row_begin, &table,
                                      static_cast<int8_t *>(w.a_mod.contents));
                    rec.host(OZAKI_METAL_STAGE_ENCODE_A, p, t);
                }

                if (need_panel_c_f64 && beta_kind != 0) {
                    const uint64_t t = rec.clock();
                    pack_panel_to_tight(C_host, p.row_begin, p.rows, N,
                                        layout.c_row_stride, layout.c_col_stride,
                                        layout.c_row_major,
                                        static_cast<double *>(w.c_f64.contents));
                    rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
                }

                auto encode_b = [&](id<MTLCommandBuffer> cb) -> bool {
                    return encode_operand_gpu(
                        ctx, cb, false, N, K, g.n_pad, g.k_pad, s,
                        buf_B, b_base_offset, b_gpu_vec, b_gpu_elem,
                        ctx->buf_nu, 0, ctx->buf_B_mod);
                };
                auto encode_a = [&](id<MTLCommandBuffer> cb) -> bool {
                    id<MTLBuffer> a_src_buf = has_full_a ? buf_A : w.a_f64;
                    const size_t a_off = has_full_a
                        ? (a_base_offset + (size_t)p.row_begin * (size_t)a_gpu_vec * sizeof(double))
                        : 0;
                    return encode_operand_gpu(
                        ctx, cb, true, p.rows, K, p.rows_pad, g.k_pad, s,
                        a_src_buf, a_off, a_panel_vec, a_panel_elem,
                        ctx->buf_mu, (size_t)p.row_begin * sizeof(int32_t), w.a_mod);
                };
                auto gemm = [&](id<MTLCommandBuffer> cb) -> bool {
                    ozaki_mtl_gemm_params_t gp = g.params(p);
                    gp.swizzle_log2 = resolve_effective_swizzle(
                        ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, p.rows, g.n,
                        g.tile_m, g.tile_n);
                    return encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, ctx->buf_B_mod,
                                                w.c_rem, ctx->buf_moduli, gp);
                };
                auto crt = [&](id<MTLCommandBuffer> cb) -> bool {
                    crt_params.M = p.rows;
                    id<MTLBuffer> c_dst_buf = has_full_c ? buf_C : w.c_f64;
                    const uint32_t c_pr = has_full_c
                        ? c_gpu_row : (layout.c_row_major ? (uint32_t)N : 1u);
                    const uint32_t c_pc = has_full_c
                        ? c_gpu_col : (layout.c_row_major ? 1u : (uint32_t)p.rows);
                    const size_t c_off = has_full_c
                        ? (c_base_offset + (size_t)p.row_begin * (size_t)c_gpu_row * sizeof(double))
                        : 0;
                    const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                               beta_kind == 0 &&
                                               c_pr == (uint32_t)N && c_pc == 1u);
                    if (use_fast_crt) {
                        all_panels_nf_tracked = false;
                        return encode_crt_fast_gpu(ctx, cb, w, c_dst_buf, c_off, p, actual_crt, crt_params);
                    }
                    ozaki_mtl_crt_epilogue_t ep = {};
                    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
                    bool panel_nf_tracked = false;
                    const bool ok = encode_crt_epilogue_gpu(
                        ctx, cb, w, c_dst_buf, c_off, p, actual_crt, crt_params, ep,
                        nil, nil, nil, &panel_nf_tracked);
                    all_panels_nf_tracked = all_panels_nf_tracked && panel_nf_tracked;
                    return ok;
                };

                const bool need_b = gpu_encode && (i == 0);
                if (split_stages) {
                    if ((need_b && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_B, encode_b) || !queue.retire(p))) ||
                        (gpu_encode && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_A, encode_a) || !queue.retire(p))) ||
                        !queue.submit(p, OZAKI_METAL_STAGE_GEMM_MOD_U8, gemm) || !queue.retire(p) ||
                        (gpu_crt && (!queue.submit(p, OZAKI_METAL_STAGE_CRT, crt) || !queue.retire(p)))) {
                        return -3;
                    }
                    if (!retire(p)) return -3;
                } else {
                    const auto stage = (gpu_encode || gpu_crt) ? OZAKI_METAL_STAGE_GPU_PANEL
                                                               : OZAKI_METAL_STAGE_GEMM_MOD_U8;
                    if (!queue.submit(p, stage, [&](id<MTLCommandBuffer> cb) {
                        bool enc_ok = true;
                        if (need_b && gpu_encode) {
                            id<MTLBuffer> a_src_buf = has_full_a ? buf_A : w.a_f64;
                            const size_t a_off = has_full_a
                                ? (a_base_offset + (size_t)p.row_begin * (size_t)a_gpu_vec * sizeof(double))
                                : 0;
                            enc_ok = encode_ab_concurrent_gpu(
                                ctx, cb,
                                N, K, g.n_pad, g.k_pad, s,
                                buf_B, b_base_offset, b_gpu_vec, b_gpu_elem,
                                ctx->buf_nu, 0, ctx->buf_B_mod,
                                p.rows, K, p.rows_pad, g.k_pad,
                                a_src_buf, a_off, a_panel_vec, a_panel_elem,
                                ctx->buf_mu, (size_t)p.row_begin * sizeof(int32_t), w.a_mod);
                        } else {
                            enc_ok = (!need_b || encode_b(cb)) && (!gpu_encode || encode_a(cb));
                        }
                        return enc_ok && gemm(cb) && (!gpu_crt || crt(cb));
                    })) {
                        return -3;
                    }
                }
            }

            if (!split_stages) {
                for (int i = g.panel_count - g.slot_count; i < g.panel_count; ++i) {
                    if (!retire(g.panel(i))) return -3;
                }
            }
        }
        if (out_c_nonfinite) {
            *out_c_nonfinite = (!all_panels_nf_tracked) || read_crt_out_nf(ctx);
        }
        }

        if (c_staged_full && gpu_crt) {
            const uint64_t t = rec.clock();
            unpack_tight_to_strided(static_cast<const double *>(buf_C.contents),
                                    layout.c_phys_outer, layout.c_phys_inner, C_host, ldc);
            rec.host(OZAKI_METAL_STAGE_OUTPUT, all, t);
        }

        buf_A = nil;
        buf_B = nil;
        buf_C = nil;
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    rec.finish(ctx, workspace);
    if (out_info) {
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->fell_back_nonfinite = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

/* Executes one validated BLAS DGEMM call with ctx->mutex ALREADY locked. */
static int run_dgemm_blas_single_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const BlasLayout &layout,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    bool skip_overlap_check,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding = nullptr,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr,
    uint64_t ws_budget_bytes = UINT64_MAX) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    ctx->last_gemm_pso_name.clear();

    if (!explicit_backend_available(ro.requested_backend)) {
        return -1;
    }

    /* M == 0 || N == 0: immediate no-op without touching A, B, or C */
    if (M == 0 || N == 0) {
        if (out_c_nonfinite) *out_c_nonfinite = false;
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!C || !matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }

    /* alpha == 0.0 || K == 0: skip A and B completely; scale C <- beta * C0 */
    if (alpha == 0.0 || K == 0) {
        const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);
        const bool is_explicit_metal = (ro.requested_backend == OZAKI_BACKEND_METAL);
        bool has_nonfinite = false;
        if (is_explicit_metal || is_auto) {
            has_nonfinite = !std::isfinite(alpha) || !std::isfinite(beta) ||
                (beta != 0.0 && !c_known_finite &&
                 !all_finite_strided(M, N, C, layout.c_row_stride, layout.c_col_stride));
            if (is_explicit_metal && has_nonfinite) {
                return -1;
            }
        }
        int run_backend = OZAKI_BACKEND_CPU_NEON;
        if (ro.requested_backend == OZAKI_BACKEND_ACCELERATE ||
            ro.requested_backend == OZAKI_BACKEND_OPENBLAS ||
            ro.requested_backend == OZAKI_BACKEND_CPU_SME_NEON) {
            run_backend = ro.requested_backend;
        } else if (is_auto) {
            run_backend = ro.cpu_fallback_backend;
            if (!explicit_backend_available(run_backend)) return -1;
        }
        int rc = 0;
        if (run_backend == OZAKI_BACKEND_CPU_NEON) {
            rc = ozaki_cpu_neon_scale_c((int)order, M, N, beta, C, ldc);
        } else {
            rc = run_cpu_dgemm_backend(run_backend, order, trans_a, trans_b,
                                       M, N, K, alpha, nullptr, lda, nullptr, ldb, beta, C, ldc);
        }
        if (rc != 0) return rc;
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = run_backend;
            out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            out_info->actual_s = 0;
            out_info->fell_back_nonfinite = (is_auto && has_nonfinite) ? 1 : 0;
        }
        return 0;
    }

    /* General path: M > 0, N > 0, K > 0, alpha != 0.0 */
    size_t a_span_bytes = 0;
    size_t b_span_bytes = 0;
    if (!A || !B ||
        !matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes) ||
        !matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        return -1;
    }
    if (!skip_overlap_check) {
        if (matrices_overlap_strided(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                     A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes) ||
            matrices_overlap_strided(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                     B, layout.b_phys_outer, layout.b_phys_inner, ldb, b_span_bytes)) {
            return -1;
        }
    }

    bool fell_back_nonfinite = false;
    const int target_backend = decide_target_backend(ctx, ro, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (target_backend == OZAKI_BACKEND_METAL) {
        /* Transpose ColMajor FAST full-matrix GPU GEMM to bit-identical RowMajor C^T = B^T * A^T
         * so CRT hits coalesced const_vec4 epilogue — EXCEPT for tall-skinny M > 2*N (e.g. solver
         * update_strip / RP where swapping moves huge L21 into B_mod and thrashes SLC 1.8x). */
        const bool swap_colmajor =
            (order == OZAKI_COL_MAJOR) &&
            (ro.scale_mode == OZAKI_SCALE_FAST) &&
            (ro.crt_mode != OZAKI_CRT_DF32) &&
            (ro.prof_opt.schedule == OZAKI_METAL_FULL_MATRIX) &&
            !(M > 2 * N);
        int rc = -1;
        if (swap_colmajor) {
            BlasLayout tlayout = {};
            const bool layout_ok = compute_blas_layout(
                OZAKI_ROW_MAJOR, trans_b, trans_a, N, M, K, ldb, lda, ldc, tlayout);
            PreboundMetalViews tpre = {};
            if (prebound) {
                tpre = {
                    prebound->buf_b, prebound->offset_b,
                    prebound->buf_a, prebound->offset_a,
                    prebound->buf_c, prebound->offset_c
                };
            }
            rc = layout_ok
                ? run_metal_blas_gpu_locked(
                      ctx, tlayout, N, M, K,
                      alpha, B, ldb, b_span_bytes,
                      A, lda, a_span_bytes,
                      beta, C, ldc, c_span_bytes,
                      ro, prebound ? &tpre : nullptr, start, out_info, l21_encoding, true,
                      c_known_finite, out_c_nonfinite, ws_budget_bytes)
                : -1;
            if (rc == 0 && out_info) {
                out_info->profile.panel_rows = M;
                std::swap(out_info->packed_a, out_info->packed_b);
            }
        } else {
            rc = run_metal_blas_gpu_locked(
                ctx, layout, M, N, K,
                alpha, A, lda, a_span_bytes,
                B, ldb, b_span_bytes,
                beta, C, ldc, c_span_bytes,
                ro, prebound, start, out_info, l21_encoding, false,
                c_known_finite, out_c_nonfinite, ws_budget_bytes);
        }
        if (rc == 0) return 0;
        ctx->last_gemm_pso_name.clear();
        if (rc != kMetalBlasNonFinite) return rc;
        if (!is_auto) {
            return -1; /* Explicit METAL rejects non-finite without modifying C */
        }
        /* AUTO falls back transparently to CPU to propagate IEEE-754 NaN/Inf */
        fell_back_nonfinite = true;
        init_gemm_info(out_info);
    }

    const int cpu_backend = (target_backend == OZAKI_BACKEND_METAL)
        ? ro.cpu_fallback_backend : target_backend;
    if (!explicit_backend_available(cpu_backend)) {
        return -1;
    }
    const int cpu_rc = run_cpu_dgemm_backend(
        cpu_backend, order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    if (cpu_rc != 0) return cpu_rc;
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
        out_info->actual_backend = cpu_backend;
        out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
        out_info->actual_s = 0;
        out_info->fell_back_nonfinite = fell_back_nonfinite ? 1 : 0;
    }
    return 0;
}

int ozaki_metal_dgemm_blas_budgeted(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    uint64_t ws_budget_bytes,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx) return -1;
    const OzakiBudgetedDelegationGuard budget_guard(ctx, ws_budget_bytes < UINT64_MAX);

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    const bool defer_to_3d_blocking =
        ro.prof_opt.schedule == OZAKI_METAL_FULL_MATRIX &&
        ro.prof_opt.panel_rows == 0 &&
        ro.prof_opt.k_block_size == 0 &&
        ro.prof_opt.collect_timeline != OZAKI_METAL_TIMELINE_STAGES &&
        ozaki_metal_panel_tiled_override() != 1 &&
        (ws_budget_bytes < UINT64_MAX || will_trigger_large_3d_blocking_dims(ctx, M, N, K));
    if (!defer_to_3d_blocking) {
        apply_resource_gemm_schedule(ctx, M, N, K, ro);
    }

    if (ws_budget_bytes < UINT64_MAX) {
        ozaki_metal_zgemm_trim_workspace_internal(ctx);
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx, ws_budget_bytes < UINT64_MAX);

    const int rc = run_dgemm_blas_single_locked(
        ctx, order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
        layout, ro, nullptr, false, out_info, nullptr, false, nullptr, ws_budget_bytes);
    if (ws_budget_bytes < UINT64_MAX) {
        if (rc == 0 && out_info && out_info->actual_backend == OZAKI_BACKEND_METAL) {
            const uint64_t peak_reserved = reserved_workspace(ctx);
            if (peak_reserved > out_info->profile.workspace_bytes) {
                out_info->profile.workspace_bytes = peak_reserved;
            }
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif
        @autoreleasepool {
            trim_large_standard_workspace_locked(ctx, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif
        if (rc == 0 && out_info && out_info->actual_backend == OZAKI_BACKEND_METAL) {
            out_info->profile.workspace_reserved_bytes = reserved_workspace(ctx);
        }
    }
    return rc;
}

int ozaki_metal_dgemm_blas(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    return ozaki_metal_dgemm_blas_budgeted(
        ctx, order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
        options, UINT64_MAX, out_info);
}

/* ============================================================================
 * Batched Overlap Validation & Execution Helpers
 * ============================================================================ */

struct BatchMatrixSpan {
    uintptr_t start;
    uintptr_t end;
    const void *ptr;
};

static int check_batch_c_self_overlap(
    const std::vector<double *> &c_ptrs, int outer, int inner, int ld, size_t span_bytes) {
    const size_t count = c_ptrs.size();
    if (count <= 1 || span_bytes == 0) return 0;

    std::vector<BatchMatrixSpan> spans;
    try {
        spans.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const uintptr_t s = (uintptr_t)c_ptrs[i];
            const uintptr_t e = (span_bytes > UINTPTR_MAX - s) ? UINTPTR_MAX : (s + span_bytes);
            spans.push_back({s, e, c_ptrs[i]});
        }
    } catch (const std::bad_alloc &) {
        return -2;
    }
    std::sort(spans.begin(), spans.end(), [](const BatchMatrixSpan &x, const BatchMatrixSpan &y) {
        return x.start < y.start;
    });

    for (size_t i = 0; i < count; ++i) {
        for (size_t j = i + 1; j < count && spans[j].start < spans[i].end; ++j) {
            if (matrices_overlap_strided(spans[i].ptr, outer, inner, ld, span_bytes,
                                         spans[j].ptr, outer, inner, ld, span_bytes)) {
                return 1;
            }
        }
    }
    return 0;
}

static int check_batch_c_vs_input_overlap(
    const std::vector<double *> &c_ptrs, int c_outer, int c_inner, int ldc, size_t c_span,
    const std::vector<const double *> &in_ptrs, int in_outer, int in_inner, int ldin, size_t in_span) {
    if (c_ptrs.empty() || in_ptrs.empty() || c_span == 0 || in_span == 0) return 0;

    std::vector<BatchMatrixSpan> c_spans;
    std::vector<BatchMatrixSpan> in_spans;
    try {
        c_spans.reserve(c_ptrs.size());
        for (double *p : c_ptrs) {
            const uintptr_t s = (uintptr_t)p;
            const uintptr_t e = (c_span > UINTPTR_MAX - s) ? UINTPTR_MAX : (s + c_span);
            c_spans.push_back({s, e, p});
        }
        in_spans.reserve(in_ptrs.size());
        for (const double *p : in_ptrs) {
            const uintptr_t s = (uintptr_t)p;
            const uintptr_t e = (in_span > UINTPTR_MAX - s) ? UINTPTR_MAX : (s + in_span);
            in_spans.push_back({s, e, p});
        }
    } catch (const std::bad_alloc &) {
        return -2;
    }
    std::sort(c_spans.begin(), c_spans.end(), [](const BatchMatrixSpan &x, const BatchMatrixSpan &y) {
        return x.start < y.start;
    });
    std::sort(in_spans.begin(), in_spans.end(), [](const BatchMatrixSpan &x, const BatchMatrixSpan &y) {
        return x.start < y.start;
    });
    /* Deduplicate identical input pointers (e.g. stride == 0 broadcasts) */
    in_spans.erase(std::unique(in_spans.begin(), in_spans.end(),
        [](const BatchMatrixSpan &x, const BatchMatrixSpan &y) { return x.start == y.start; }),
        in_spans.end());

    size_t j_start = 0;
    for (size_t i = 0; i < c_spans.size(); ++i) {
        while (j_start < in_spans.size() && in_spans[j_start].end <= c_spans[i].start) {
            ++j_start;
        }
        for (size_t j = j_start; j < in_spans.size() && in_spans[j].start < c_spans[i].end; ++j) {
            if (matrices_overlap_strided(c_spans[i].ptr, c_outer, c_inner, ldc, c_span,
                                         in_spans[j].ptr, in_outer, in_inner, ldin, in_span)) {
                return 1;
            }
        }
    }
    return 0;
}

struct ozaki_batched_prod_params_t {
    int32_t  M;
    int32_t  N;
    int32_t  K;
    int32_t  M_pad;
    int32_t  N_pad;
    int32_t  K_pad;
    int32_t  batch_count;
    int32_t  s;
    int32_t  swizzle_log2;
    uint32_t a_ld;
    uint32_t b_ld;
    uint32_t c_ld;
    uint64_t a_batch_stride;
    uint64_t b_batch_stride;
    uint64_t c_batch_stride;
    uint32_t c_vec4_aligned;
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin_direct;
    float    inv_one_plus_margin_direct;
    float    inv_one_minus_margin_trans;
    float    inv_one_plus_margin_trans;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t allow_gpu_accept;
    uint32_t a_plane_stride;
    uint32_t b_plane_stride;
    uint32_t c_plane_stride;
    uint32_t pad_align;
};
static_assert(sizeof(ozaki_batched_prod_params_t) == 128, "ozaki_batched_prod_params_t size mismatch");

struct ozaki_batched_op_desc_t {
    int32_t  vecs;
    int32_t  k_len;
    int32_t  vecs_pad;
    int32_t  k_pad;
    uint32_t ld;
    uint32_t flags;        /* bit 0: 16B-aligned rows (uint4 loads safe) */
    uint64_t batch_stride;
    uint32_t plane_stride; /* bytes per (b, t) plane in output planes (16B aligned) */
    uint32_t pad1;
};
static_assert(sizeof(ozaki_batched_op_desc_t) == 40, "ozaki_batched_op_desc_t size mismatch");

struct ozaki_batched_finite_desc_t {
    uint32_t rows;
    uint32_t cols;
    uint32_t ld;
    uint32_t batch_count;
    uint64_t batch_stride;
};
static_assert(sizeof(ozaki_batched_finite_desc_t) == 24, "ozaki_batched_finite_desc_t size mismatch");

struct StridedBatchHint {
    bool is_strided = false;
    const double *a_base = nullptr;
    int64_t stride_a = 0;
    const double *b_base = nullptr;
    int64_t stride_b = 0;
    double *c_base = nullptr;
    int64_t stride_c = 0;
    id<MTLBuffer> prebound_a = nil;
    size_t prebound_off_a = 0;
    id<MTLBuffer> prebound_b = nil;
    size_t prebound_off_b = 0;
    id<MTLBuffer> prebound_c = nil;
    size_t prebound_off_c = 0;
};

static inline size_t pad_plane_stride_bytes(size_t raw_bytes, bool stagger) {
    size_t s = (raw_bytes + 15u) & ~size_t{15u};
    if (stagger && (s & 2047u) == 0u) {
        s += 256u; /* Avoid 14..18-way power-of-2 L1/L2 cache-set aliasing across modulus planes */
    }
    return s;
}

static void fix_batched_ambiguous_shifts(
    int M_eff, int N_eff, int K, double log2_budget,
    const double *a_base_ptr, uint32_t a_ld, uint64_t a_bs, bool a_k_contig,
    const double *b_base_ptr, uint32_t b_ld, uint64_t b_bs, bool b_k_contig,
    int32_t *mu_ptr, int32_t *nu_ptr, int cnt)
{
    const size_t a_elem_stride = a_k_contig ? 1u : (size_t)a_ld;
    const size_t a_vec_stride  = a_k_contig ? (size_t)a_ld : 1u;
    const size_t b_elem_stride = b_k_contig ? 1u : (size_t)b_ld;
    const size_t b_vec_stride  = b_k_contig ? (size_t)b_ld : 1u;
    for (int bi = 0; bi < cnt; ++bi) {
        int32_t *mu_b = mu_ptr + (size_t)bi * (size_t)M_eff;
        const double *a_b = a_base_ptr + (size_t)bi * (size_t)a_bs;
        for (int r = 0; r < M_eff; ++r) {
            if (mu_b[r] == INT32_MIN) {
                mu_b[r] = ozaki_fast_shift_vector(
                    K, a_b + (size_t)r * a_vec_stride, a_elem_stride, log2_budget);
            }
        }
        int32_t *nu_b = nu_ptr + (size_t)bi * (size_t)N_eff;
        const double *b_b = b_base_ptr + (size_t)bi * (size_t)b_bs;
        for (int c = 0; c < N_eff; ++c) {
            if (nu_b[c] == INT32_MIN) {
                nu_b[c] = ozaki_fast_shift_vector(
                    K, b_b + (size_t)c * b_vec_stride, b_elem_stride, log2_budget);
            }
        }
    }
}

static bool ensure_batched_prod_lib(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev) return false;
    auto &bs = ctx->batched;
    if (bs.lib_checked) {
        return bs.lib != nil && bs.pso_scale_direct != nil && bs.pso_scale_direct_simd != nil &&
               bs.pso_scale_trans != nil && bs.pso_scale_trans_128 != nil &&
               bs.pso_check_finite != nil && bs.pso_fused_se_direct_simd != nil &&
               bs.pso_fused_se_trans_128 != nil && bs.pso_fused_se_trans_multi != nil &&
               bs.pso_encode_direct != nil && bs.pso_encode_trans != nil &&
               bs.pso_encode_trans_64 != nil && bs.pso_gemm_aligned != nil &&
               bs.pso_gemm_general != nil && bs.pso_gemm_aligned_32 != nil &&
               bs.pso_gemm_general_32 != nil;
    }
    bs.lib_checked = true;

    const ActiveTile tile = select_gemm_tile(ctx, 256, 256);
    bs.tile_sm = tile.sm;
    bs.tile_sn = tile.sn;
    bs.tile_nsg = tile.nsg;

    std::string src;
    const std::string path = ctx->shader_dir + "/ozaki_batched.metal";
    if (!ozaki_mtl_read_file_str(path, src)) {
        return false;
    }
    NSDictionary<NSString *, NSObject *> *macros = @{
        @"OZAKI_TILE_SM": @(bs.tile_sm),
        @"OZAKI_TILE_SN": @(bs.tile_sn),
        @"OZAKI_TILE_NSG": @(bs.tile_nsg)
    };
    std::string err;
    bs.lib = compile_lib_from_src(ctx->dev, src, macros, err);
    if (!bs.lib) return false;

    auto mk = [&](const char *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [bs.lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) return nil;
        return [ctx->dev newComputePipelineStateWithFunction:fn error:nullptr];
    };
    bs.pso_scale_direct         = mk("batched_prod_scale_direct_u2");
    bs.pso_scale_direct_simd    = mk("batched_prod_scale_direct_simd_u2");
    bs.pso_scale_trans          = mk("batched_prod_scale_trans_u2");
    bs.pso_scale_trans_128      = mk("batched_prod_scale_trans_128_u2");
    bs.pso_check_finite         = mk("batched_prod_check_finite_u2");
    bs.pso_fused_se_direct_simd = mk("batched_prod_fused_se_direct_simd_u2");
    bs.pso_fused_se_trans_128   = mk("batched_prod_fused_se_trans_128_u2");
    bs.pso_fused_se_trans_multi = mk("batched_prod_fused_se_trans_multi_u2");
    bs.pso_encode_direct        = mk("batched_prod_encode_direct");
    bs.pso_encode_trans         = mk("batched_prod_encode_trans_128");
    bs.pso_encode_trans_64      = mk("batched_prod_encode_trans_64");
    bs.pso_gemm_aligned         = mk("batched_prod_gemm_mod_u8_aligned");
    bs.pso_gemm_general         = mk("batched_prod_gemm_mod_u8_general");
    if (bs.tile_sm == 32 && bs.tile_sn == 32 && bs.tile_nsg == 1) {
        bs.pso_gemm_aligned_32 = bs.pso_gemm_aligned;
        bs.pso_gemm_general_32 = bs.pso_gemm_general;
    } else {
        bs.pso_gemm_aligned_32 = mk("batched_prod_gemm_mod_u8_aligned_32x32");
        bs.pso_gemm_general_32 = mk("batched_prod_gemm_mod_u8_general_32x32");
    }
    return bs.pso_scale_direct != nil && bs.pso_scale_direct_simd != nil &&
           bs.pso_scale_trans != nil && bs.pso_scale_trans_128 != nil &&
           bs.pso_check_finite != nil && bs.pso_fused_se_direct_simd != nil &&
           bs.pso_fused_se_trans_128 != nil && bs.pso_fused_se_trans_multi != nil &&
           bs.pso_encode_direct != nil && bs.pso_encode_trans != nil &&
           bs.pso_encode_trans_64 != nil && bs.pso_gemm_aligned != nil &&
           bs.pso_gemm_general != nil && bs.pso_gemm_aligned_32 != nil &&
           bs.pso_gemm_general_32 != nil;
}

static id<MTLComputePipelineState> get_batched_crt_pso(
    ozaki_metal_ctx_t *ctx, int s_idx, bool fast_vec4) {
    constexpr int kBatchedSlots = ozaki_metal_ctx::BatchedProdState::kBatchedCrtSlots;
    if (!ctx || !ctx->batched.lib || s_idx < 0 || s_idx >= kBatchedSlots) {
        return nil;
    }
    static const char *kVec4Names[kBatchedSlots] = {
        "batched_prod_crt_const_vec4_s8",  "batched_prod_crt_const_vec4_s9",
        "batched_prod_crt_const_vec4_s10", "batched_prod_crt_const_vec4_s11",
        "batched_prod_crt_const_vec4_s12", "batched_prod_crt_const_vec4_s14",
        "batched_prod_crt_const_vec4_s15", "batched_prod_crt_const_vec4_s16",
        "batched_prod_crt_const_vec4_s17", "batched_prod_crt_const_vec4_s18"
    };
    static const char *kEpNames[kBatchedSlots] = {
        "batched_prod_crt_epilogue_s8",  "batched_prod_crt_epilogue_s9",
        "batched_prod_crt_epilogue_s10", "batched_prod_crt_epilogue_s11",
        "batched_prod_crt_epilogue_s12", "batched_prod_crt_epilogue_s14",
        "batched_prod_crt_epilogue_s15", "batched_prod_crt_epilogue_s16",
        "batched_prod_crt_epilogue_s17", "batched_prod_crt_epilogue_s18"
    };
    auto &bs = ctx->batched;
    auto &slot = fast_vec4 ? bs.pso_crt_vec4[s_idx] : bs.pso_crt_ep[s_idx];
    auto &checked = fast_vec4 ? bs.crt_vec4_checked[s_idx] : bs.crt_ep_checked[s_idx];
    if (!checked) {
        checked = true;
        const char *name = fast_vec4 ? kVec4Names[s_idx] : kEpNames[s_idx];
        id<MTLFunction> fn = [bs.lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (fn) {
            slot = [ctx->dev newComputePipelineStateWithFunction:fn error:nullptr];
        }
    }
    return slot;
}

static id<MTLBuffer> try_wrap_batch_nocopy(
    id<MTLDevice> dev, bool is_strided, const void *base, int64_t stride,
    int batch_count, int phys_outer, int phys_inner, int ld) {
    if (!dev || !is_strided || !base || stride < 0 || batch_count <= 0 ||
        phys_outer <= 0 || phys_inner <= 0 || ld < phys_inner) {
        return nil;
    }
    size_t mat_span = 0;
    if (!matrix_span_bytes(phys_outer, phys_inner, ld, &mat_span)) return nil;
    const __int128 stride_bytes = (__int128)(batch_count - 1) * (__int128)stride * (__int128)sizeof(double);
    const __int128 total_bytes = stride_bytes + (__int128)mat_span;
    if (total_bytes <= 0 || total_bytes > (__int128)dev.maxBufferLength) return nil;
    return ozaki_mtl_wrap_nocopy_buffer(dev, base, (size_t)total_bytes);
}

static void pack_batch_chunk_to_tight(
    const std::vector<const double *> &ptrs, int b0, int cb_cnt,
    int phys_outer, int phys_inner, int ld, bool broadcast_single, double *dst) {
    const size_t mat_elems = (size_t)phys_outer * (size_t)phys_inner;
    const int count = broadcast_single ? 1 : cb_cnt;
    for (int bi = 0; bi < count; ++bi) {
        const double *src = ptrs[(size_t)(b0 + bi)];
        double *out = dst + (size_t)bi * mat_elems;
        if (ld == phys_inner) {
            memcpy(out, src, mat_elems * sizeof(double));
        } else {
            for (int r = 0; r < phys_outer; ++r) {
                memcpy(out + (size_t)r * (size_t)phys_inner,
                       src + (size_t)r * (size_t)ld,
                       (size_t)phys_inner * sizeof(double));
            }
        }
    }
}

static void pack_batch_chunk_c_in(
    const std::vector<double *> &ptrs, int b0, int cb_cnt,
    int rows, int cols, int ldc, double *dst) {
    const size_t mat_elems = (size_t)rows * (size_t)cols;
    for (int bi = 0; bi < cb_cnt; ++bi) {
        const double *src = ptrs[(size_t)(b0 + bi)];
        double *out = dst + (size_t)bi * mat_elems;
        if (ldc == cols) {
            memcpy(out, src, mat_elems * sizeof(double));
        } else {
            for (int r = 0; r < rows; ++r) {
                memcpy(out + (size_t)r * (size_t)cols,
                       src + (size_t)r * (size_t)ldc,
                       (size_t)cols * sizeof(double));
            }
        }
    }
}

static void unpack_batch_chunk_c_out(
    const double *src, const std::vector<double *> &ptrs, int b0, int cb_cnt,
    int rows, int cols, int ldc) {
    const size_t mat_elems = (size_t)rows * (size_t)cols;
    for (int bi = 0; bi < cb_cnt; ++bi) {
        const double *in = src + (size_t)bi * mat_elems;
        double *dst = ptrs[(size_t)(b0 + bi)];
        if (ldc == cols) {
            memcpy(dst, in, mat_elems * sizeof(double));
        } else {
            for (int r = 0; r < rows; ++r) {
                memcpy(dst + (size_t)r * (size_t)ldc,
                       in + (size_t)r * (size_t)cols,
                       (size_t)cols * sizeof(double));
            }
        }
    }
}

static constexpr int kBatchedFallback = 2;

static int try_run_gpu_batched_dgemm_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const std::vector<const double *> &a_ptrs, int lda,
    const std::vector<const double *> &b_ptrs, int ldb,
    double beta, const std::vector<double *> &c_ptrs, int ldc,
    const BlasLayout &layout, const ResolvedGemmOptions &ro,
    const StridedBatchHint &hint,
    bool reject_nonfinite_prebatch,
    uint64_t batch_start,
    ozaki_metal_gemm_info_t *out_info) {
    const int batch_count = (int)c_ptrs.size();
    if (batch_count < 2 || M <= 0 || N <= 0 || K <= 0 || alpha == 0.0) {
        return kBatchedFallback;
    }
    if (K > ctx->max_safe_k_block ||
        ro.scale_mode != OZAKI_SCALE_FAST ||
        ro.crt_mode != OZAKI_CRT_LIMB16 ||
        ro.prof_opt.schedule != OZAKI_METAL_FULL_MATRIX ||
        ro.prof_opt.scale_backend != OZAKI_METAL_GPU ||
        ro.prof_opt.encode_backend != OZAKI_METAL_GPU ||
        ro.prof_opt.collect_timeline != OZAKI_METAL_TIMELINE_OFF) {
        return kBatchedFallback;
    }
    const int s = ro.s;
    const int s_idx = const_crt_slot_index(s);
    if (s_idx < 0 || s_idx >= ozaki_metal_ctx::BatchedProdState::kBatchedCrtSlots) {
        return kBatchedFallback;
    }

    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);
    if (ro.requested_backend != OZAKI_BACKEND_METAL) {
        if (!is_auto) return kBatchedFallback;
        if (!std::isfinite(alpha) || !std::isfinite(beta)) return kBatchedFallback;
        const uint64_t one_flops = compute_gemm_flops_sat(M, N, K);
        const uint64_t total_flops = (one_flops > UINT64_MAX / (uint64_t)batch_count)
            ? UINT64_MAX : (one_flops * (uint64_t)batch_count);
        if (ctx->supports_apple10) {
            const uint64_t threshold = ro.has_explicit_min_flops
                ? ro.auto_min_flops : (2ULL * 512ULL * 512ULL * 512ULL);
            if (total_flops < threshold) return kBatchedFallback;
        } else {
            if (!ro.has_explicit_min_flops || total_flops < ro.auto_min_flops) {
                return kBatchedFallback;
            }
        }
    } else {
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return -1;
        }
    }

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return is_auto ? kBatchedFallback : -1;
    }

    /* ColMajor -> RowMajor bit-identical C^T = B^T * A^T swap */
    const bool swapped = (order == OZAKI_COL_MAJOR);
    const int M_eff = swapped ? N : M;
    const int N_eff = swapped ? M : N;
    const std::vector<const double *> &eff_a_ptrs = swapped ? b_ptrs : a_ptrs;
    const std::vector<const double *> &eff_b_ptrs = swapped ? a_ptrs : b_ptrs;
    const int eff_lda = swapped ? ldb : lda;
    const int eff_ldb = swapped ? lda : ldb;
    const double *eff_a_base = swapped ? hint.b_base : hint.a_base;
    const int64_t eff_a_stride = swapped ? hint.stride_b : hint.stride_a;
    const double *eff_b_base = swapped ? hint.a_base : hint.b_base;
    const int64_t eff_b_stride = swapped ? hint.stride_a : hint.stride_b;
    double *eff_c_base = hint.c_base;
    const int64_t eff_c_stride = hint.stride_c;
    id<MTLBuffer> eff_pre_a = swapped ? hint.prebound_b : hint.prebound_a;
    const size_t eff_pre_off_a = swapped ? hint.prebound_off_b : hint.prebound_off_a;
    id<MTLBuffer> eff_pre_b = swapped ? hint.prebound_a : hint.prebound_b;
    const size_t eff_pre_off_b = swapped ? hint.prebound_off_a : hint.prebound_off_b;
    id<MTLBuffer> eff_pre_c = hint.prebound_c;
    const size_t eff_pre_off_c = hint.prebound_off_c;

    BlasLayout rlayout = layout;
    if (swapped) {
        if (!compute_blas_layout(OZAKI_ROW_MAJOR, trans_b, trans_a,
                                 M_eff, N_eff, K, eff_lda, eff_ldb, ldc, rlayout)) {
            return kBatchedFallback;
        }
    }

    @autoreleasepool {
        if (!ensure_batched_prod_lib(ctx)) return kBatchedFallback;
        auto &bs = ctx->batched;
        const bool use_fast_vec4 = (alpha_dec.kind == 1 && beta == 0.0 && (N_eff & 3) == 0);
        id<MTLComputePipelineState> pso_crt = get_batched_crt_pso(ctx, s_idx, use_fast_vec4);
        if (!pso_crt) return kBatchedFallback;

        bool use_tile_32 = false;
        if (bs.tile_sm == 32 && bs.tile_sn == 32 && bs.tile_nsg == 1) {
            use_tile_32 = true;
        } else if (bs.pso_gemm_aligned_32 && bs.pso_gemm_general_32) {
            const char *env_tile = getenv("OZAKI_BATCHED_TILE");
            if (env_tile && strcmp(env_tile, "32") == 0) {
                use_tile_32 = true;
            } else if (env_tile && strcmp(env_tile, "64") == 0) {
                use_tile_32 = false;
            } else {
                /* Apple10 small-matrix micro-tile:
                 * 32x32/1sg eliminates padding waste on <128 or non-64-multiple shapes <=256,
                 * and quadruples grid occupancy when 64x64 would under-fill Apple10's 20 GPU cores.
                 * At 128x128 with large batch (e.g. 256x128^3), 64x64/2sg wins (1.94ms vs 2.02ms). */
                const int64_t tiles_64 = (int64_t)((M_eff + 63) / 64) *
                                         (int64_t)((N_eff + 63) / 64) *
                                         (int64_t)batch_count * (int64_t)s;
                use_tile_32 = (M_eff < 128 || N_eff < 128) ||
                              (M_eff <= 256 && N_eff <= 256 &&
                               (((M_eff & 63) != 0) || ((N_eff & 63) != 0))) ||
                              (M_eff <= 256 && N_eff <= 256 && tiles_64 < 160);
            }
        }
        const int sm = use_tile_32 ? 32 : bs.tile_sm;
        const int sn = use_tile_32 ? 32 : bs.tile_sn;
        const int nsg = use_tile_32 ? 1 : bs.tile_nsg;
        const int m_pad = ozaki_mtl_round_up_i(M_eff, sm);
        const int n_pad = ozaki_mtl_round_up_i(N_eff, sn);
        const int k_pad = ozaki_mtl_round_up_i(K, 32);
        if (m_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
            (int64_t)m_pad * (int64_t)k_pad > INT32_MAX - 512 ||
            (int64_t)n_pad * (int64_t)k_pad > INT32_MAX - 512 ||
            (int64_t)M_eff * (int64_t)N_eff > INT32_MAX - 512) {
            return kBatchedFallback;
        }

        bool pad_planes = true;
        if (const char *env_pp = getenv("OZAKI_BATCHED_PLANE_PAD")) {
            if (strcmp(env_pp, "0") == 0) pad_planes = false;
        }
        const size_t a_plane_stride = pad_plane_stride_bytes((size_t)m_pad * (size_t)k_pad, pad_planes);
        const size_t b_plane_stride = pad_plane_stride_bytes((size_t)n_pad * (size_t)k_pad, pad_planes);
        const size_t c_plane_stride = pad_plane_stride_bytes((size_t)M_eff * (size_t)N_eff, pad_planes);

        id<MTLBuffer> bufA_nc = (eff_pre_a && eff_a_stride >= 0) ? eff_pre_a
            : try_wrap_batch_nocopy(ctx->dev, hint.is_strided, eff_a_base, eff_a_stride, batch_count,
                                    rlayout.a_phys_outer, rlayout.a_phys_inner, eff_lda);
        id<MTLBuffer> bufB_nc = (eff_pre_b && eff_b_stride >= 0) ? eff_pre_b
            : try_wrap_batch_nocopy(ctx->dev, hint.is_strided, eff_b_base, eff_b_stride, batch_count,
                                    rlayout.b_phys_outer, rlayout.b_phys_inner, eff_ldb);
        id<MTLBuffer> bufC_nc = (eff_pre_c && eff_c_stride >= 0) ? eff_pre_c
            : try_wrap_batch_nocopy(ctx->dev, hint.is_strided, eff_c_base, eff_c_stride, batch_count,
                                    M_eff, N_eff, ldc);
        const size_t bufA_base_off = (eff_pre_a && eff_a_stride >= 0) ? eff_pre_off_a : 0u;
        const size_t bufB_base_off = (eff_pre_b && eff_b_stride >= 0) ? eff_pre_off_b : 0u;
        const size_t bufC_base_off = (eff_pre_c && eff_c_stride >= 0) ? eff_pre_off_c : 0u;

        const bool nocopy_a = (bufA_nc != nil);
        const bool nocopy_b = (bufB_nc != nil);
        const bool nocopy_c = (bufC_nc != nil);
        const bool a_broadcast_stage = !nocopy_a && hint.is_strided && (eff_a_stride == 0);
        const bool b_broadcast_stage = !nocopy_b && hint.is_strided && (eff_b_stride == 0);

        bool has_explicit_ws_mb = false;
        const uint64_t recommended = ctx->dev.recommendedMaxWorkingSetSize;
        const uint64_t default_limit = static_cast<uint64_t>(static_cast<double>(recommended) * 0.40);
        const uint64_t profile_limit = ozaki_mtl_profile_working_set_limit(
            recommended, ctx->resource_profile, default_limit);
        size_t max_ws_bytes = static_cast<size_t>(
            std::min({uint64_t{4} << 30, default_limit, profile_limit}));
        if (const char *env_mb = getenv("OZAKI_BATCHED_MAX_WS_MB")) {
            uint64_t mb = 0;
            if (parse_u64_env(env_mb, mb) && mb >= 1 && mb <= 4096) {
                max_ws_bytes = (size_t)mb * 1024u * 1024u;
                has_explicit_ws_mb = true;
            }
        }
        const size_t a_planes_per = (size_t)s * a_plane_stride;
        const size_t b_planes_per = (size_t)s * b_plane_stride;
        const size_t c_rem_per    = (size_t)s * c_plane_stride;
        const size_t plane_ws_per = a_planes_per + b_planes_per + c_rem_per;
        const size_t mu_per       = (size_t)M_eff * sizeof(int32_t);
        const size_t nu_per       = (size_t)N_eff * sizeof(int32_t);
        const size_t a_stage_per  = nocopy_a ? 0u : ((size_t)rlayout.a_phys_outer * (size_t)rlayout.a_phys_inner * sizeof(double));
        const size_t b_stage_per  = nocopy_b ? 0u : ((size_t)rlayout.b_phys_outer * (size_t)rlayout.b_phys_inner * sizeof(double));
        const size_t c_stage_per  = nocopy_c ? 0u : ((size_t)M_eff * (size_t)N_eff * sizeof(double));
        const size_t stage_ws_per = mu_per + nu_per +
                                    (a_broadcast_stage ? 0u : a_stage_per) +
                                    (b_broadcast_stage ? 0u : b_stage_per) + c_stage_per;

        const size_t per_mat = plane_ws_per + stage_ws_per;
        const size_t max_single = std::max({a_planes_per, b_planes_per, c_rem_per,
                                            a_stage_per, b_stage_per, c_stage_per, size_t{1}});
        const size_t by_ws = max_ws_bytes / std::max(per_mat, size_t{1});
        const size_t by_buf = (size_t)ctx->dev.maxBufferLength / max_single;
        const size_t by_grid = 65535u / (size_t)s;
        const bool single_chunk_fits = ((size_t)batch_count <= std::min({by_ws, by_buf, by_grid}));

        /* On Apple10, small/medium batches (M, N, K <= 512) that fit in one chunk default
         * to SLC=0 so fused single-pass scale+encode runs with zero sub-chunk barrier overhead
         * (1.94ms 256x128^3, 7.12ms 256x256^3, 34.01ms 256x512^3). Larger matrices (>=1024)
         * or multi-chunk batches default to 48MB SLC-resident overlapped sub-chunking
         * (212.80ms / 2.583 TF on 256x1024^3 in ONE CB with ~48MB plane workspace). */
        size_t slc_budget_bytes = 0u;
        if (ctx->supports_apple10) {
            const bool small_fused_ok = (M_eff <= 512 && N_eff <= 512 && K <= 512 && single_chunk_fits);
            slc_budget_bytes = small_fused_ok ? 0u : (size_t)(48u * 1024u * 1024u);
        }
        if (const char *env_slc = getenv("OZAKI_BATCHED_SLC_MB")) {
            uint64_t mb = 0;
            if (parse_u64_env(env_slc, mb) && mb <= 4096) {
                slc_budget_bytes = (size_t)mb * 1024u * 1024u; /* 0 disables SLC sub-chunking */
            }
        }

        int chunk_b = 0;
        int sub_b = 0;
        if (has_explicit_ws_mb || slc_budget_bytes == 0u) {
            const size_t cap = std::min({(size_t)batch_count, by_ws, by_buf, by_grid});
            if (cap < 2u) return kBatchedFallback;
            chunk_b = (int)cap;
            sub_b = (slc_budget_bytes == 0u)
                ? chunk_b
                : std::min(chunk_b, std::max(1, (int)(slc_budget_bytes / std::max(plane_ws_per, size_t{1}))));
        } else {
            const size_t max_plane_single = std::max({a_planes_per, b_planes_per, c_rem_per, size_t{1}});
            const size_t sub_by_buf = (size_t)ctx->dev.maxBufferLength / max_plane_single;
            const size_t sub_by_grid = 65535u / (size_t)s;
            const size_t sub_by_ws = max_ws_bytes / std::max(plane_ws_per, size_t{1});
            const size_t sub_by_slc = std::max(size_t{1}, slc_budget_bytes / std::max(plane_ws_per, size_t{1}));
            const size_t sub_cap = std::min({(size_t)batch_count, sub_by_slc, sub_by_buf, sub_by_grid, sub_by_ws});
            if (sub_cap < 1u) return kBatchedFallback;

            const size_t plane_reserved = sub_cap * plane_ws_per;
            const size_t rem_ws = (max_ws_bytes > plane_reserved) ? (max_ws_bytes - plane_reserved) : 0u;
            const size_t max_stage_single = std::max({a_stage_per, b_stage_per, c_stage_per,
                                                      mu_per, nu_per, size_t{1}});
            const size_t ch_by_ws = rem_ws / std::max(stage_ws_per, size_t{1});
            const size_t ch_by_buf = (size_t)ctx->dev.maxBufferLength / max_stage_single;
            const size_t ch_by_grid = 65535u;
            const size_t ch_cap = std::min({(size_t)batch_count, ch_by_ws, ch_by_buf, ch_by_grid});
            if (ch_cap < 2u) return kBatchedFallback;
            chunk_b = (int)ch_cap;
            sub_b = (int)std::min(sub_cap, ch_cap);
        }

        const bool multi_chunk = (chunk_b < batch_count);
        const bool fused_tail_gpu_precheck = multi_chunk && reject_nonfinite_prebatch &&
                                             nocopy_a && nocopy_b && (beta == 0.0 || nocopy_c) &&
                                             (batch_count - chunk_b) <= 65535;

        /* Pre-write non-finite contract for multi-chunk explicit METAL (or AUTO without CPU fallback):
         * when zero-copy GPU buffers are available, tail chunks [chunk_b..batch_count-1] are checked
         * INSIDE chunk 0's CB before Stage 4 CRT (zero extra CB & zero redundant chunk-0 scan).
         * When staged, validate all items on CPU before chunk 0 touches C. */
        if (multi_chunk && reject_nonfinite_prebatch && !fused_tail_gpu_precheck) {
            for (int b = 0; b < batch_count; ++b) {
                if (!all_finite_strided(rlayout.a_phys_outer, rlayout.a_phys_inner,
                                        eff_a_ptrs[(size_t)b], (size_t)eff_lda, 1u) ||
                    !all_finite_strided(rlayout.b_phys_outer, rlayout.b_phys_inner,
                                        eff_b_ptrs[(size_t)b], (size_t)eff_ldb, 1u) ||
                    (beta != 0.0 && !all_finite_strided(M_eff, N_eff, c_ptrs[(size_t)b], (size_t)ldc, 1u))) {
                    return -1;
                }
            }
        }

        const int max_num_sub = (chunk_b + sub_b - 1) / sub_b;
        constexpr size_t kStatusStrideBytes = 128u; /* 128B cache-line spacing avoids L1 false sharing across overlapped sub-chunks */
        constexpr size_t kStatusStrideU32   = kStatusStrideBytes / sizeof(uint32_t);
        const size_t req_mu = (size_t)chunk_b * mu_per;
        const size_t req_nu = (size_t)chunk_b * nu_per;
        const size_t req_ap = (size_t)sub_b * a_planes_per;
        const size_t req_bp = (size_t)sub_b * b_planes_per;
        const size_t req_cr = (size_t)sub_b * c_rem_per;
        const size_t req_st = (size_t)max_num_sub * kStatusStrideBytes;
        const size_t req_sa = nocopy_a ? 0u : ((a_broadcast_stage ? 1u : (size_t)chunk_b) * a_stage_per);
        const size_t req_sb = nocopy_b ? 0u : ((b_broadcast_stage ? 1u : (size_t)chunk_b) * b_stage_per);
        const size_t req_sc = nocopy_c ? 0u : ((size_t)chunk_b * c_stage_per);

        if (!ozaki_mtl_ensure_shared_buf(ctx->dev, bs.ws_mu, req_mu) ||
            !ozaki_mtl_ensure_shared_buf(ctx->dev, bs.ws_nu, req_nu) ||
            !ozaki_mtl_ensure_shared_buf(ctx->dev, bs.ws_a_planes, req_ap) ||
            !ozaki_mtl_ensure_shared_buf(ctx->dev, bs.ws_b_planes, req_bp) ||
            !ozaki_mtl_ensure_shared_buf(ctx->dev, bs.ws_c_rem, req_cr) ||
            !ozaki_mtl_ensure_shared_buf(ctx->dev, bs.ws_status, req_st) ||
            (req_sa > 0u && !ensure_stage_shared_buf(ctx->dev, bs.ws_stage_a, req_sa)) ||
            (req_sb > 0u && !ensure_stage_shared_buf(ctx->dev, bs.ws_stage_b, req_sb)) ||
            (req_sc > 0u && !ensure_stage_shared_buf(ctx->dev, bs.ws_stage_c, req_sc))) {
            return kBatchedFallback;
        }

        ozaki_moduli_table_t tbl;
        if (ozaki_init_moduli_table(s, &tbl) != 0) return kBatchedFallback;
        const double log2_budget = ozaki_scaling_log2_budget(&tbl);
        const double half_budget = 0.5 * log2_budget;
        const int32_t half_int = (int32_t)std::floor(half_budget);
        const float half_frac = (float)(half_budget - (double)half_int);

        const bool use_direct_simd = (K <= 2048);
        const uint32_t direct_terms = use_direct_simd
            ? (((uint32_t)K + 31u) / 32u + 8u)
            : (((uint32_t)K + 255u) / 256u + 8u);
        const uint32_t trans_terms  = ((uint32_t)K + 15u) / 16u + 16u;
        const double gpu_margin_dir = 0x1p-21 * ((double)direct_terms + 16.0);
        const double gpu_margin_trn = 0x1p-21 * ((double)trans_terms + 16.0);
        const double host_margin = 0x1p-46 * (double)K + 0x1p-32;
        const bool allow_gpu = (gpu_margin_dir < 0.25) && (gpu_margin_trn < 0.25);
        float inv_m_dir = 1.0f, inv_p_dir = 1.0f, inv_m_trn = 1.0f, inv_p_trn = 1.0f;
        if (allow_gpu) {
            inv_m_dir = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 - gpu_margin_dir)), INFINITY), INFINITY);
            inv_p_dir = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 + gpu_margin_dir)), 0.0f), 0.0f);
            inv_m_trn = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 - gpu_margin_trn)), INFINITY), INFINITY);
            inv_p_trn = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 + gpu_margin_trn)), 0.0f), 0.0f);
        }
        const double max_ns_d = 4.0 * (double)K;
        float max_ns_f = (float)max_ns_d;
        if ((double)max_ns_f > max_ns_d) max_ns_f = std::nextafterf(max_ns_f, 0.0f);
        const float fp32_margin = (float)(host_margin + 0x1p-20);

        const bool aligned_gemm = (M_eff == m_pad && N_eff == n_pad);
        id<MTLComputePipelineState> pso_gemm = use_tile_32
            ? (aligned_gemm ? bs.pso_gemm_aligned_32 : bs.pso_gemm_general_32)
            : (aligned_gemm ? bs.pso_gemm_aligned : bs.pso_gemm_general);
        const int swiz = ro.has_explicit_swizzle
            ? ro.tile_swizzle_log2
            : ((ctx->supports_apple10 && (n_pad / sn > 4) && (m_pad / sm >= 4)) ? 2 : 0);

        ozaki_mtl_crt_epilogue_t ep = {};
        ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, (uint32_t)(nocopy_c ? ldc : N_eff), 1u, ep);

        const uint32_t a_ld_eff = nocopy_a ? (uint32_t)eff_lda : (uint32_t)rlayout.a_phys_inner;
        const uint32_t b_ld_eff = nocopy_b ? (uint32_t)eff_ldb : (uint32_t)rlayout.b_phys_inner;
        const uint32_t c_ld_eff = nocopy_c ? (uint32_t)ldc : (uint32_t)N_eff;
        const uint64_t a_bs_eff = nocopy_a ? (uint64_t)eff_a_stride
            : (a_broadcast_stage ? 0ULL : (uint64_t)rlayout.a_phys_outer * (uint64_t)rlayout.a_phys_inner);
        const uint64_t b_bs_eff = nocopy_b ? (uint64_t)eff_b_stride
            : (b_broadcast_stage ? 0ULL : (uint64_t)rlayout.b_phys_outer * (uint64_t)rlayout.b_phys_inner);
        const uint64_t c_bs_eff = nocopy_c ? (uint64_t)eff_c_stride : (uint64_t)M_eff * (uint64_t)N_eff;

        bool allow_fused_se_env = true;
        if (const char *env_fse = getenv("OZAKI_BATCHED_FUSED_SE")) {
            if (strcmp(env_fse, "0") == 0) allow_fused_se_env = false;
        }
        bool allow_overlap_env = true;
        if (const char *env_ov = getenv("OZAKI_BATCHED_OVERLAP")) {
            if (strcmp(env_ov, "0") == 0) allow_overlap_env = false;
        }
        bool stage_profile = false;
        if (const char *env_sp = getenv("OZAKI_BATCHED_STAGE_PROFILE")) {
            if (strcmp(env_sp, "1") == 0) stage_profile = true;
        }

        auto disp_scale_op = [&](id<MTLComputeCommandEncoder> e, bool k_contig,
                                 id<MTLBuffer> buf, size_t off,
                                 id<MTLBuffer> sh_buf, size_t sh_off, size_t st_off,
                                 const ozaki_batched_prod_params_t &pp,
                                 const ozaki_batched_op_desc_t &opd, int vecs, int bcnt) {
            if (k_contig) {
                if (use_direct_simd) {
                    [e setComputePipelineState:bs.pso_scale_direct_simd];
                    [e setBuffer:buf offset:off atIndex:0];
                    [e setBuffer:sh_buf offset:sh_off atIndex:1];
                    [e setBuffer:bs.ws_status offset:st_off atIndex:2];
                    [e setBytes:&pp length:sizeof(pp) atIndex:3];
                    [e setBytes:&opd length:sizeof(opd) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 3) / 4), (NSUInteger)bcnt, 1)
                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                } else {
                    [e setComputePipelineState:bs.pso_scale_direct];
                    [e setBuffer:buf offset:off atIndex:0];
                    [e setBuffer:sh_buf offset:sh_off atIndex:1];
                    [e setBuffer:bs.ws_status offset:st_off atIndex:2];
                    [e setBytes:&pp length:sizeof(pp) atIndex:3];
                    [e setBytes:&opd length:sizeof(opd) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)vecs, (NSUInteger)bcnt, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (K <= 256) {
                [e setComputePipelineState:bs.pso_scale_trans_128];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:bs.ws_status offset:st_off atIndex:2];
                [e setBytes:&pp length:sizeof(pp) atIndex:3];
                [e setBytes:&opd length:sizeof(opd) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 15) / 16), (NSUInteger)bcnt, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [e setComputePipelineState:bs.pso_scale_trans];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:bs.ws_status offset:st_off atIndex:2];
                [e setBytes:&pp length:sizeof(pp) atIndex:3];
                [e setBytes:&opd length:sizeof(opd) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 15) / 16), (NSUInteger)bcnt, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        auto can_fuse_op = [&](bool k_contig, int vecs_pad, int bcnt) -> bool {
            if (!allow_fused_se_env) return false;
            if (k_contig) return use_direct_simd;
            if (K <= 128) return true;
            const int tgs = ((vecs_pad + 15) / 16) * bcnt;
            if (K <= 256) return tgs >= 64;
            if (K <= 512) return tgs >= 128;
            return false;
        };

        auto disp_fused_se_op = [&](id<MTLComputeCommandEncoder> e, bool k_contig,
                                    id<MTLBuffer> buf, size_t off,
                                    id<MTLBuffer> sh_buf, size_t sh_off,
                                    id<MTLBuffer> pl_buf, size_t st_off,
                                    const ozaki_batched_prod_params_t &pp,
                                    const ozaki_batched_op_desc_t &opd, int vecs_pad, int bcnt) {
            if (k_contig) {
                [e setComputePipelineState:bs.pso_fused_se_direct_simd];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:pl_buf offset:0 atIndex:2];
                [e setBuffer:bs.ws_status offset:st_off atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e setBytes:&opd length:sizeof(opd) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs_pad + 3) / 4), (NSUInteger)bcnt, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else if (K <= 128) {
                [e setComputePipelineState:bs.pso_fused_se_trans_128];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:pl_buf offset:0 atIndex:2];
                [e setBuffer:bs.ws_status offset:st_off atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e setBytes:&opd length:sizeof(opd) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)((vecs_pad + 15) / 16), (NSUInteger)bcnt)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            } else {
                [e setComputePipelineState:bs.pso_fused_se_trans_multi];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:pl_buf offset:0 atIndex:2];
                [e setBuffer:bs.ws_status offset:st_off atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e setBytes:&opd length:sizeof(opd) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)((vecs_pad + 15) / 16), (NSUInteger)bcnt)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        };

        auto disp_encode_op = [&](id<MTLComputeCommandEncoder> e, bool k_contig,
                                  id<MTLBuffer> buf, size_t off,
                                  id<MTLBuffer> sh_buf, size_t sh_off,
                                  id<MTLBuffer> pl_buf, size_t st_off,
                                  const ozaki_batched_prod_params_t &pp,
                                  const ozaki_batched_op_desc_t &opd, int vecs_pad, int bcnt) {
            if (k_contig) {
                const NSUInteger gx = (NSUInteger)(k_pad >> 2);
                const NSUInteger tgx = (gx >= 32u) ? 32u : std::min(gx, (NSUInteger)16u);
                const NSUInteger tgy = (tgx == 32u) ? std::min((NSUInteger)vecs_pad, (NSUInteger)4u)
                                                    : std::min((NSUInteger)vecs_pad, (NSUInteger)8u);
                [e setComputePipelineState:bs.pso_encode_direct];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:pl_buf offset:0 atIndex:2];
                [e setBuffer:bs.ws_status offset:st_off atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e setBytes:&opd length:sizeof(opd) atIndex:5];
                [e dispatchThreads:MTLSizeMake(gx, (NSUInteger)vecs_pad, (NSUInteger)bcnt)
             threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
            } else if (k_pad <= 64) {
                [e setComputePipelineState:bs.pso_encode_trans_64];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:pl_buf offset:0 atIndex:2];
                [e setBuffer:bs.ws_status offset:st_off atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e setBytes:&opd length:sizeof(opd) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((k_pad + 63) / 64),
                                                    (NSUInteger)((vecs_pad + 15) / 16),
                                                    (NSUInteger)bcnt)
                  threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            } else {
                [e setComputePipelineState:bs.pso_encode_trans];
                [e setBuffer:buf offset:off atIndex:0];
                [e setBuffer:sh_buf offset:sh_off atIndex:1];
                [e setBuffer:pl_buf offset:0 atIndex:2];
                [e setBuffer:bs.ws_status offset:st_off atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e setBytes:&opd length:sizeof(opd) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((k_pad + 127) / 128),
                                                    (NSUInteger)((vecs_pad + 15) / 16),
                                                    (NSUInteger)bcnt)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        };

        auto disp_gemm_sub = [&](id<MTLComputeCommandEncoder> e, size_t st_off,
                                 const ozaki_batched_prod_params_t &pp, int bcnt) {
            [e setComputePipelineState:pso_gemm];
            [e setBuffer:bs.ws_a_planes offset:0 atIndex:0];
            [e setBuffer:bs.ws_b_planes offset:0 atIndex:1];
            [e setBuffer:bs.ws_c_rem offset:0 atIndex:2];
            [e setBuffer:bs.ws_status offset:st_off atIndex:3];
            [e setBytes:&pp length:sizeof(pp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_pad / sn),
                                                (NSUInteger)(m_pad / sm),
                                                (NSUInteger)(bcnt * s))
              threadsPerThreadgroup:MTLSizeMake(pso_gemm.threadExecutionWidth * (NSUInteger)nsg, 1, 1)];
        };

        auto disp_crt_sub = [&](id<MTLComputeCommandEncoder> e,
                                id<MTLBuffer> bufC_in, size_t c_sub_off,
                                size_t mu_sub_off, size_t nu_sub_off, size_t st_off,
                                const ozaki_batched_prod_params_t &pp, int bcnt) {
            [e setComputePipelineState:pso_crt];
            [e setBuffer:bs.ws_c_rem offset:0 atIndex:0];
            [e setBuffer:bs.ws_mu offset:mu_sub_off atIndex:1];
            [e setBuffer:bs.ws_nu offset:nu_sub_off atIndex:2];
            [e setBuffer:bufC_in offset:c_sub_off atIndex:3];
            [e setBuffer:bs.ws_status offset:st_off atIndex:4];
            [e setBytes:&pp length:sizeof(pp) atIndex:5];
            if (use_fast_vec4) {
                const NSUInteger gx = (NSUInteger)(N_eff >> 2);
                const NSUInteger tgx = std::min(gx, (NSUInteger)32u);
                const NSUInteger tgy = (tgx == 32u) ? std::min((NSUInteger)M_eff, (NSUInteger)4u)
                                                    : std::min((NSUInteger)M_eff, (NSUInteger)8u);
                [e dispatchThreads:MTLSizeMake(gx, (NSUInteger)M_eff, (NSUInteger)bcnt)
             threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
            } else {
                [e setBytes:&ep length:sizeof(ep) atIndex:6];
                [e dispatchThreads:MTLSizeMake((NSUInteger)N_eff, (NSUInteger)M_eff, (NSUInteger)bcnt)
             threadsPerThreadgroup:MTLSizeMake(std::min((NSUInteger)N_eff, (NSUInteger)32u),
                                               std::min((NSUInteger)M_eff, (NSUInteger)4u), 1)];
            }
        };

        auto run_stage234_replay = [&](id<MTLBuffer> bufA_in, size_t base_a_off,
                                       id<MTLBuffer> bufB_in, size_t base_b_off,
                                       id<MTLBuffer> bufC_in, size_t base_c_off,
                                       int range_s0, int range_cnt, int step_sz,
                                       uint32_t a_u4_al, uint32_t b_u4_al,
                                       uint32_t c_vec4_al,
                                       double &gpu_ms_accum, bool &gpu_ts_ok) -> bool {
            uint32_t *st0 = static_cast<uint32_t *>(bs.ws_status.contents);
            st0[0] = 0u;
            id<MTLCommandBuffer> rcb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> renc =
                rcb ? [rcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!rcb || !renc) return false;

            bool has_prev = false;
            size_t prev_sc_off = 0u, prev_smu_off = 0u, prev_snu_off = 0u;
            ozaki_batched_prod_params_t prev_ps = {};
            int prev_sc = 0;

            for (int ls = 0; ls < range_cnt; ls += step_sz) {
                const int sc = std::min(step_sz, range_cnt - ls);
                const int gs = range_s0 + ls;
                const size_t sa_off = base_a_off + (size_t)gs * (size_t)a_bs_eff * sizeof(double);
                const size_t sb_off = base_b_off + (size_t)gs * (size_t)b_bs_eff * sizeof(double);
                const size_t sc_off = base_c_off + (size_t)gs * (size_t)c_bs_eff * sizeof(double);
                const size_t smu_off = (size_t)gs * mu_per;
                const size_t snu_off = (size_t)gs * nu_per;
                const ozaki_batched_prod_params_t ps = {
                    M_eff, N_eff, K, m_pad, n_pad, k_pad, sc, s, swiz,
                    a_ld_eff, b_ld_eff, c_ld_eff, a_bs_eff, b_bs_eff, c_bs_eff, c_vec4_al,
                    half_int, half_frac, inv_m_dir, inv_p_dir, inv_m_trn, inv_p_trn,
                    fp32_margin, max_ns_f, allow_gpu ? 1u : 0u,
                    (uint32_t)a_plane_stride, (uint32_t)b_plane_stride, (uint32_t)c_plane_stride, 0u
                };
                const ozaki_batched_op_desc_t opa = {
                    M_eff, K, m_pad, k_pad, a_ld_eff, a_u4_al, a_bs_eff, (uint32_t)a_plane_stride, 0u
                };
                const ozaki_batched_op_desc_t opb = {
                    N_eff, K, n_pad, k_pad, b_ld_eff, b_u4_al, b_bs_eff, (uint32_t)b_plane_stride, 0u
                };
                if (has_prev) {
                    disp_crt_sub(renc, bufC_in, prev_sc_off, prev_smu_off, prev_snu_off, 0u, prev_ps, prev_sc);
                }
                disp_encode_op(renc, rlayout.a_k_contig, bufA_in, sa_off, bs.ws_mu, smu_off,
                               bs.ws_a_planes, 0u, ps, opa, m_pad, sc);
                disp_encode_op(renc, rlayout.b_k_contig, bufB_in, sb_off, bs.ws_nu, snu_off,
                               bs.ws_b_planes, 0u, ps, opb, n_pad, sc);
                [renc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                disp_gemm_sub(renc, 0u, ps, sc);
                [renc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (allow_overlap_env && (ls + step_sz < range_cnt)) {
                    has_prev = true;
                    prev_sc_off = sc_off;
                    prev_smu_off = smu_off;
                    prev_snu_off = snu_off;
                    prev_ps = ps;
                    prev_sc = sc;
                } else {
                    disp_crt_sub(renc, bufC_in, sc_off, smu_off, snu_off, 0u, ps, sc);
                    has_prev = false;
                    if (ls + step_sz < range_cnt) {
                        [renc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
            }
            [renc endEncoding];
            [rcb commit];
            [rcb waitUntilCompleted];
            if (rcb.status != MTLCommandBufferStatusCompleted) return false;
            const double gs = rcb.GPUStartTime;
            const double ge = rcb.GPUEndTime;
            if (gs > 0.0 && ge > gs) gpu_ms_accum += (ge - gs) * 1000.0;
            else gpu_ts_ok = false;
            return true;
        };

        bool any_metal = false;
        bool any_fell_back_nf = false;
        bool all_gpu_ts = true;
        double total_gpu_ms = 0.0;
        int last_cpu_backend = ro.cpu_fallback_backend;
        uint32_t *status_ptr = static_cast<uint32_t *>(bs.ws_status.contents);

        for (int b0 = 0; b0 < batch_count; b0 += chunk_b) {
            const int cb_cnt = std::min(chunk_b, batch_count - b0);
            if (!nocopy_a) {
                if (!a_broadcast_stage || b0 == 0) {
                    pack_batch_chunk_to_tight(eff_a_ptrs, b0, cb_cnt,
                                              rlayout.a_phys_outer, rlayout.a_phys_inner, eff_lda,
                                              a_broadcast_stage,
                                              static_cast<double *>(bs.ws_stage_a.contents));
                }
            }
            if (!nocopy_b) {
                if (!b_broadcast_stage || b0 == 0) {
                    pack_batch_chunk_to_tight(eff_b_ptrs, b0, cb_cnt,
                                              rlayout.b_phys_outer, rlayout.b_phys_inner, eff_ldb,
                                              b_broadcast_stage,
                                              static_cast<double *>(bs.ws_stage_b.contents));
                }
            }
            if (!nocopy_c && beta != 0.0) {
                pack_batch_chunk_c_in(c_ptrs, b0, cb_cnt, M_eff, N_eff, ldc,
                                      static_cast<double *>(bs.ws_stage_c.contents));
            }

            const size_t a_off = nocopy_a ? (bufA_base_off + (size_t)b0 * (size_t)eff_a_stride * sizeof(double)) : 0u;
            const size_t b_off = nocopy_b ? (bufB_base_off + (size_t)b0 * (size_t)eff_b_stride * sizeof(double)) : 0u;
            const size_t c_off = nocopy_c ? (bufC_base_off + (size_t)b0 * (size_t)eff_c_stride * sizeof(double)) : 0u;
            id<MTLBuffer> bufA = nocopy_a ? bufA_nc : bs.ws_stage_a;
            id<MTLBuffer> bufB = nocopy_b ? bufB_nc : bs.ws_stage_b;
            id<MTLBuffer> bufC = nocopy_c ? bufC_nc : bs.ws_stage_c;

            const uint32_t a_u4_al = (rlayout.a_k_contig && (a_off & 15u) == 0u &&
                                      (a_ld_eff & 1u) == 0u && (a_bs_eff & 1u) == 0u) ? 1u : 0u;
            const uint32_t b_u4_al = (rlayout.b_k_contig && (b_off & 15u) == 0u &&
                                      (b_ld_eff & 1u) == 0u && (b_bs_eff & 1u) == 0u) ? 1u : 0u;
            const uint32_t c_vec4_al = ((c_off & 15u) == 0u && (c_ld_eff & 1u) == 0u && (c_bs_eff & 1u) == 0u) ? 1u : 0u;

            const int num_sub = (cb_cnt + sub_b - 1) / sub_b;
            const int sub_step = (cb_cnt + num_sub - 1) / num_sub;

            /* Fused single-pass scale+encode is safe whenever either:
             * (a) pre-write whole-batch non-finite rejection is not required (AUTO with CPU fallback), OR
             * (b) there is only 1 sub-chunk covering the entire batch (no C writes before all inputs checked). */
            const bool fuse_a_ok = can_fuse_op(rlayout.a_k_contig, m_pad, sub_step);
            const bool fuse_b_ok = can_fuse_op(rlayout.b_k_contig, n_pad, sub_step);
            const bool use_fused_se = (fuse_a_ok || fuse_b_ok) &&
                                      (!reject_nonfinite_prebatch || (num_sub == 1 && !multi_chunk));

            memset(status_ptr, 0, (size_t)num_sub * kStatusStrideBytes);

            const ozaki_batched_prod_params_t p_chunk = {
                M_eff, N_eff, K, m_pad, n_pad, k_pad, cb_cnt, s, swiz,
                a_ld_eff, b_ld_eff, c_ld_eff, a_bs_eff, b_bs_eff, c_bs_eff, c_vec4_al,
                half_int, half_frac, inv_m_dir, inv_p_dir, inv_m_trn, inv_p_trn,
                fp32_margin, max_ns_f, allow_gpu ? 1u : 0u,
                (uint32_t)a_plane_stride, (uint32_t)b_plane_stride, (uint32_t)c_plane_stride, 0u
            };
            const ozaki_batched_op_desc_t op_a_chunk = {
                M_eff, K, m_pad, k_pad, a_ld_eff, a_u4_al, a_bs_eff, (uint32_t)a_plane_stride, 0u
            };
            const ozaki_batched_op_desc_t op_b_chunk = {
                N_eff, K, n_pad, k_pad, b_ld_eff, b_u4_al, b_bs_eff, (uint32_t)b_plane_stride, 0u
            };

            double prof_scale_ms = 0.0, prof_enc_ms = 0.0, prof_gemm_ms = 0.0, prof_crt_ms = 0.0;

            if (stage_profile) {
                /* Back-to-back per-stage CBs (zero intermediate CPU wait, preserves SLC warmth) */
                struct StageCbRec { id<MTLCommandBuffer> cb; int kind; };
                std::vector<StageCbRec> recs;
                auto push_stage_cb = [&](int kind, auto &&fn) -> bool {
                    id<MTLCommandBuffer> scb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> senc =
                        scb ? [scb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                    if (!scb || !senc) return false;
                    fn(senc);
                    [senc endEncoding];
                    [scb commit];
                    recs.push_back({scb, kind});
                    return true;
                };
                bool ok_p = true;
                if (!use_fused_se) {
                    ok_p = ok_p && push_stage_cb(0, [&](id<MTLComputeCommandEncoder> senc) {
                        disp_scale_op(senc, rlayout.a_k_contig, bufA, a_off, bs.ws_mu, 0u, 0u,
                                      p_chunk, op_a_chunk, M_eff, cb_cnt);
                        disp_scale_op(senc, rlayout.b_k_contig, bufB, b_off, bs.ws_nu, 0u, 0u,
                                      p_chunk, op_b_chunk, N_eff, cb_cnt);
                        if (beta != 0.0) {
                            const ozaki_batched_finite_desc_t fc = {
                                (uint32_t)M_eff, (uint32_t)N_eff, c_ld_eff, (uint32_t)cb_cnt, c_bs_eff
                            };
                            [senc setComputePipelineState:bs.pso_check_finite];
                            [senc setBuffer:bufC offset:c_off atIndex:0];
                            [senc setBuffer:bs.ws_status offset:0 atIndex:1];
                            [senc setBytes:&fc length:sizeof(fc) atIndex:2];
                            [senc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N_eff + 127) / 128),
                                                                   (NSUInteger)((M_eff + 3) / 4),
                                                                   (NSUInteger)cb_cnt)
                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }
                        if (b0 == 0 && fused_tail_gpu_precheck) {
                            const uint32_t tail_cnt = (uint32_t)(batch_count - chunk_b);
                            [senc setComputePipelineState:bs.pso_check_finite];
                            auto disp_tail = [&](id<MTLBuffer> buf, size_t off, uint32_t rows, uint32_t cols,
                                                 uint32_t ld_v, uint32_t bcnt, uint64_t bstride) {
                                const ozaki_batched_finite_desc_t fd = {rows, cols, ld_v, bcnt, bstride};
                                [senc setBuffer:buf offset:off atIndex:0];
                                [senc setBuffer:bs.ws_status offset:0 atIndex:1];
                                [senc setBytes:&fd length:sizeof(fd) atIndex:2];
                                [senc dispatchThreadgroups:MTLSizeMake((cols + 127u) / 128u, (rows + 3u) / 4u, bcnt)
                                  threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            };
                            if (eff_a_stride != 0) {
                                disp_tail(bufA_nc, bufA_base_off + (size_t)chunk_b * (size_t)eff_a_stride * sizeof(double),
                                          (uint32_t)rlayout.a_phys_outer, (uint32_t)rlayout.a_phys_inner,
                                          (uint32_t)eff_lda, tail_cnt, (uint64_t)eff_a_stride);
                            }
                            if (eff_b_stride != 0) {
                                disp_tail(bufB_nc, bufB_base_off + (size_t)chunk_b * (size_t)eff_b_stride * sizeof(double),
                                          (uint32_t)rlayout.b_phys_outer, (uint32_t)rlayout.b_phys_inner,
                                          (uint32_t)eff_ldb, tail_cnt, (uint64_t)eff_b_stride);
                            }
                            if (beta != 0.0) {
                                disp_tail(bufC_nc, bufC_base_off + (size_t)chunk_b * (size_t)eff_c_stride * sizeof(double),
                                          (uint32_t)M_eff, (uint32_t)N_eff, (uint32_t)ldc, tail_cnt, (uint64_t)eff_c_stride);
                            }
                        }
                    });
                }
                for (int si = 0; ok_p && si < num_sub; ++si) {
                    const int s0 = si * sub_step;
                    const int sc = std::min(sub_step, cb_cnt - s0);
                    const size_t st_off = use_fused_se ? ((size_t)si * kStatusStrideBytes) : 0u;
                    const size_t sa_off = a_off + (size_t)s0 * (size_t)a_bs_eff * sizeof(double);
                    const size_t sb_off = b_off + (size_t)s0 * (size_t)b_bs_eff * sizeof(double);
                    const size_t sc_off = c_off + (size_t)s0 * (size_t)c_bs_eff * sizeof(double);
                    const size_t smu_off = (size_t)s0 * mu_per;
                    const size_t snu_off = (size_t)s0 * nu_per;
                    const ozaki_batched_prod_params_t ps = {
                        M_eff, N_eff, K, m_pad, n_pad, k_pad, sc, s, swiz,
                        a_ld_eff, b_ld_eff, c_ld_eff, a_bs_eff, b_bs_eff, c_bs_eff, c_vec4_al,
                        half_int, half_frac, inv_m_dir, inv_p_dir, inv_m_trn, inv_p_trn,
                        fp32_margin, max_ns_f, allow_gpu ? 1u : 0u,
                        (uint32_t)a_plane_stride, (uint32_t)b_plane_stride, (uint32_t)c_plane_stride, 0u
                    };
                    const ozaki_batched_op_desc_t opa = {
                        M_eff, K, m_pad, k_pad, a_ld_eff, a_u4_al, a_bs_eff, (uint32_t)a_plane_stride, 0u
                    };
                    const ozaki_batched_op_desc_t opb = {
                        N_eff, K, n_pad, k_pad, b_ld_eff, b_u4_al, b_bs_eff, (uint32_t)b_plane_stride, 0u
                    };
                    if (use_fused_se) {
                        ok_p = ok_p && push_stage_cb(1, [&](id<MTLComputeCommandEncoder> senc) {
                            if (fuse_a_ok) {
                                disp_fused_se_op(senc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                                 bs.ws_a_planes, st_off, ps, opa, m_pad, sc);
                            } else {
                                disp_scale_op(senc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                              st_off, ps, opa, M_eff, sc);
                            }
                            if (fuse_b_ok) {
                                disp_fused_se_op(senc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                                 bs.ws_b_planes, st_off, ps, opb, n_pad, sc);
                            } else {
                                disp_scale_op(senc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                              st_off, ps, opb, N_eff, sc);
                            }
                            if (beta != 0.0) {
                                const ozaki_batched_finite_desc_t fc = {
                                    (uint32_t)M_eff, (uint32_t)N_eff, c_ld_eff, (uint32_t)sc, c_bs_eff
                                };
                                [senc setComputePipelineState:bs.pso_check_finite];
                                [senc setBuffer:bufC offset:sc_off atIndex:0];
                                [senc setBuffer:bs.ws_status offset:st_off atIndex:1];
                                [senc setBytes:&fc length:sizeof(fc) atIndex:2];
                                [senc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N_eff + 127) / 128),
                                                                       (NSUInteger)((M_eff + 3) / 4),
                                                                       (NSUInteger)sc)
                                  threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            }
                            if (!fuse_a_ok || !fuse_b_ok) {
                                [senc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                if (!fuse_a_ok) {
                                    disp_encode_op(senc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                                   bs.ws_a_planes, st_off, ps, opa, m_pad, sc);
                                }
                                if (!fuse_b_ok) {
                                    disp_encode_op(senc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                                   bs.ws_b_planes, st_off, ps, opb, n_pad, sc);
                                }
                            }
                        });
                    } else {
                        ok_p = ok_p && push_stage_cb(1, [&](id<MTLComputeCommandEncoder> senc) {
                            disp_encode_op(senc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                           bs.ws_a_planes, 0u, ps, opa, m_pad, sc);
                            disp_encode_op(senc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                           bs.ws_b_planes, 0u, ps, opb, n_pad, sc);
                        });
                    }
                    ok_p = ok_p && push_stage_cb(2, [&](id<MTLComputeCommandEncoder> senc) {
                        disp_gemm_sub(senc, st_off, ps, sc);
                    });
                    ok_p = ok_p && push_stage_cb(3, [&](id<MTLComputeCommandEncoder> senc) {
                        disp_crt_sub(senc, bufC, sc_off, smu_off, snu_off, st_off, ps, sc);
                    });
                }
                if (!ok_p || recs.empty()) {
                    ctx->last_gemm_pso_name.clear();
                    return -3;
                }
                [recs.back().cb waitUntilCompleted];
                double sum_cb_ms = 0.0;
                for (const auto &r : recs) {
                    if (r.cb.status != MTLCommandBufferStatusCompleted) {
                        ctx->last_gemm_pso_name.clear();
                        return -3;
                    }
                    const double gs = r.cb.GPUStartTime, ge = r.cb.GPUEndTime;
                    if (gs > 0.0 && ge > gs) {
                        const double dt = (ge - gs) * 1000.0;
                        sum_cb_ms += dt;
                        if (r.kind == 0) prof_scale_ms += dt;
                        else if (r.kind == 1) prof_enc_ms += dt;
                        else if (r.kind == 2) prof_gemm_ms += dt;
                        else prof_crt_ms += dt;
                    } else {
                        all_gpu_ts = false;
                    }
                }
                total_gpu_ms += sum_cb_ms;
                fprintf(stderr,
                        "[batched_stage] %dx(%dx%dx%d) s=%d tile=%dx%d/%dsg sub=%d(%d) fused=%d | "
                        "scale=%.3f enc=%.3f gemm=%.3f crt=%.3f | sum=%.3f ms\n",
                        cb_cnt, M_eff, N_eff, K, s, sm, sn, nsg, sub_step, num_sub, use_fused_se ? 1 : 0,
                        prof_scale_ms, prof_enc_ms, prof_gemm_ms, prof_crt_ms, sum_cb_ms);
            } else {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                if (!cb || !enc) {
                    ctx->last_gemm_pso_name.clear();
                    return -3;
                }

                if (!use_fused_se) {
                    /* Phase 1: All-batch concurrent scale A || scale B || check C (+ tail precheck) */
                    disp_scale_op(enc, rlayout.a_k_contig, bufA, a_off, bs.ws_mu, 0u, 0u,
                                  p_chunk, op_a_chunk, M_eff, cb_cnt);
                    disp_scale_op(enc, rlayout.b_k_contig, bufB, b_off, bs.ws_nu, 0u, 0u,
                                  p_chunk, op_b_chunk, N_eff, cb_cnt);
                    if (beta != 0.0) {
                        const ozaki_batched_finite_desc_t fc = {
                            (uint32_t)M_eff, (uint32_t)N_eff, c_ld_eff, (uint32_t)cb_cnt, c_bs_eff
                        };
                        [enc setComputePipelineState:bs.pso_check_finite];
                        [enc setBuffer:bufC offset:c_off atIndex:0];
                        [enc setBuffer:bs.ws_status offset:0 atIndex:1];
                        [enc setBytes:&fc length:sizeof(fc) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N_eff + 127) / 128),
                                                              (NSUInteger)((M_eff + 3) / 4),
                                                              (NSUInteger)cb_cnt)
                          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                    if (b0 == 0 && fused_tail_gpu_precheck) {
                        const uint32_t tail_cnt = (uint32_t)(batch_count - chunk_b);
                        [enc setComputePipelineState:bs.pso_check_finite];
                        auto disp_tail = [&](id<MTLBuffer> buf, size_t off, uint32_t rows, uint32_t cols,
                                             uint32_t ld_v, uint32_t bcnt, uint64_t bstride) {
                            const ozaki_batched_finite_desc_t fd = {rows, cols, ld_v, bcnt, bstride};
                            [enc setBuffer:buf offset:off atIndex:0];
                            [enc setBuffer:bs.ws_status offset:0 atIndex:1];
                            [enc setBytes:&fd length:sizeof(fd) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((cols + 127u) / 128u, (rows + 3u) / 4u, bcnt)
                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        };
                        if (eff_a_stride != 0) {
                            disp_tail(bufA_nc, bufA_base_off + (size_t)chunk_b * (size_t)eff_a_stride * sizeof(double),
                                      (uint32_t)rlayout.a_phys_outer, (uint32_t)rlayout.a_phys_inner,
                                      (uint32_t)eff_lda, tail_cnt, (uint64_t)eff_a_stride);
                        }
                        if (eff_b_stride != 0) {
                            disp_tail(bufB_nc, bufB_base_off + (size_t)chunk_b * (size_t)eff_b_stride * sizeof(double),
                                      (uint32_t)rlayout.b_phys_outer, (uint32_t)rlayout.b_phys_inner,
                                      (uint32_t)eff_ldb, tail_cnt, (uint64_t)eff_b_stride);
                        }
                        if (beta != 0.0) {
                            disp_tail(bufC_nc, bufC_base_off + (size_t)chunk_b * (size_t)eff_c_stride * sizeof(double),
                                      (uint32_t)M_eff, (uint32_t)N_eff, (uint32_t)ldc, tail_cnt, (uint64_t)eff_c_stride);
                        }
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                /* Phase 2: SLC-resident sub-chunk pipeline (ONE CB, ONE concurrent encoder,
                 * optionally overlapping CRT_{si-1} || Encode_{si} to cut barriers by 33% and
                 * hide CRT DRAM stores behind next sub-chunk's Encode DRAM loads!) */
                bool has_prev = false;
                size_t prev_sc_off = 0u, prev_smu_off = 0u, prev_snu_off = 0u, prev_st_off = 0u;
                ozaki_batched_prod_params_t prev_ps = {};
                int prev_sc = 0;

                for (int si = 0; si < num_sub; ++si) {
                    const int s0 = si * sub_step;
                    const int sc = std::min(sub_step, cb_cnt - s0);
                    const size_t st_off = use_fused_se ? ((size_t)si * kStatusStrideBytes) : 0u;
                    const size_t sa_off = a_off + (size_t)s0 * (size_t)a_bs_eff * sizeof(double);
                    const size_t sb_off = b_off + (size_t)s0 * (size_t)b_bs_eff * sizeof(double);
                    const size_t sc_off = c_off + (size_t)s0 * (size_t)c_bs_eff * sizeof(double);
                    const size_t smu_off = (size_t)s0 * mu_per;
                    const size_t snu_off = (size_t)s0 * nu_per;
                    const ozaki_batched_prod_params_t ps = {
                        M_eff, N_eff, K, m_pad, n_pad, k_pad, sc, s, swiz,
                        a_ld_eff, b_ld_eff, c_ld_eff, a_bs_eff, b_bs_eff, c_bs_eff, c_vec4_al,
                        half_int, half_frac, inv_m_dir, inv_p_dir, inv_m_trn, inv_p_trn,
                        fp32_margin, max_ns_f, allow_gpu ? 1u : 0u,
                        (uint32_t)a_plane_stride, (uint32_t)b_plane_stride, (uint32_t)c_plane_stride, 0u
                    };
                    const ozaki_batched_op_desc_t opa = {
                        M_eff, K, m_pad, k_pad, a_ld_eff, a_u4_al, a_bs_eff, (uint32_t)a_plane_stride, 0u
                    };
                    const ozaki_batched_op_desc_t opb = {
                        N_eff, K, n_pad, k_pad, b_ld_eff, b_u4_al, b_bs_eff, (uint32_t)b_plane_stride, 0u
                    };

                    if (has_prev) {
                        disp_crt_sub(enc, bufC, prev_sc_off, prev_smu_off, prev_snu_off,
                                     prev_st_off, prev_ps, prev_sc);
                    }

                    if (use_fused_se) {
                        if (fuse_a_ok) {
                            disp_fused_se_op(enc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                             bs.ws_a_planes, st_off, ps, opa, m_pad, sc);
                        } else {
                            disp_scale_op(enc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                          st_off, ps, opa, M_eff, sc);
                        }
                        if (fuse_b_ok) {
                            disp_fused_se_op(enc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                             bs.ws_b_planes, st_off, ps, opb, n_pad, sc);
                        } else {
                            disp_scale_op(enc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                          st_off, ps, opb, N_eff, sc);
                        }
                        if (beta != 0.0) {
                            const ozaki_batched_finite_desc_t fc = {
                                (uint32_t)M_eff, (uint32_t)N_eff, c_ld_eff, (uint32_t)sc, c_bs_eff
                            };
                            [enc setComputePipelineState:bs.pso_check_finite];
                            [enc setBuffer:bufC offset:sc_off atIndex:0];
                            [enc setBuffer:bs.ws_status offset:st_off atIndex:1];
                            [enc setBytes:&fc length:sizeof(fc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N_eff + 127) / 128),
                                                                  (NSUInteger)((M_eff + 3) / 4),
                                                                  (NSUInteger)sc)
                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if (!fuse_a_ok || !fuse_b_ok) {
                            if (!fuse_a_ok) {
                                disp_encode_op(enc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                               bs.ws_a_planes, st_off, ps, opa, m_pad, sc);
                            }
                            if (!fuse_b_ok) {
                                disp_encode_op(enc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                               bs.ws_b_planes, st_off, ps, opb, n_pad, sc);
                            }
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    } else {
                        disp_encode_op(enc, rlayout.a_k_contig, bufA, sa_off, bs.ws_mu, smu_off,
                                       bs.ws_a_planes, 0u, ps, opa, m_pad, sc);
                        disp_encode_op(enc, rlayout.b_k_contig, bufB, sb_off, bs.ws_nu, snu_off,
                                       bs.ws_b_planes, 0u, ps, opb, n_pad, sc);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    disp_gemm_sub(enc, st_off, ps, sc);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (allow_overlap_env && (si + 1 < num_sub)) {
                        has_prev = true;
                        prev_sc_off = sc_off;
                        prev_smu_off = smu_off;
                        prev_snu_off = snu_off;
                        prev_st_off = st_off;
                        prev_ps = ps;
                        prev_sc = sc;
                    } else {
                        disp_crt_sub(enc, bufC, sc_off, smu_off, snu_off, st_off, ps, sc);
                        has_prev = false;
                        if (si + 1 < num_sub) {
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    }
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    ctx->last_gemm_pso_name.clear();
                    return -3;
                }
                const double gs = cb.GPUStartTime;
                const double ge = cb.GPUEndTime;
                if (gs > 0.0 && ge > gs) {
                    total_gpu_ms += (ge - gs) * 1000.0;
                } else {
                    all_gpu_ts = false;
                }
            }

            /* Post-CB status verification & surgical recovery */
            const double *a_chunk_host = reinterpret_cast<const double *>(
                static_cast<const uint8_t *>(bufA.contents) + a_off);
            const double *b_chunk_host = reinterpret_cast<const double *>(
                static_cast<const uint8_t *>(bufB.contents) + b_off);
            int32_t *mu_chunk_host = static_cast<int32_t *>(bs.ws_mu.contents);
            int32_t *nu_chunk_host = static_cast<int32_t *>(bs.ws_nu.contents);

            if (!use_fused_se) {
                const uint32_t flag = status_ptr[0];
                if ((flag & 1u) != 0u) {
                    if (!is_auto || !explicit_backend_available(ro.cpu_fallback_backend)) {
                        ctx->last_gemm_pso_name.clear();
                        return -1;
                    }
                    any_fell_back_nf = true;
                    last_cpu_backend = ro.cpu_fallback_backend;
                    for (int bi = 0; bi < cb_cnt; ++bi) {
                        const int idx = b0 + bi;
                        const int cpu_rc = run_cpu_dgemm_backend(
                            ro.cpu_fallback_backend, order, trans_a, trans_b, M, N, K,
                            alpha, a_ptrs[(size_t)idx], lda, b_ptrs[(size_t)idx], ldb,
                            beta, c_ptrs[(size_t)idx], ldc);
                        if (cpu_rc != 0) {
                            ctx->last_gemm_pso_name.clear();
                            return cpu_rc;
                        }
                    }
                } else if ((flag & 2u) != 0u) {
                    /* Fast exact ambiguity recovery: fix ONLY INT32_MIN shifts on CPU, then replay Stage 2-4! */
                    fix_batched_ambiguous_shifts(
                        M_eff, N_eff, K, log2_budget,
                        a_chunk_host, a_ld_eff, a_bs_eff, rlayout.a_k_contig,
                        b_chunk_host, b_ld_eff, b_bs_eff, rlayout.b_k_contig,
                        mu_chunk_host, nu_chunk_host, cb_cnt);
                    if (!run_stage234_replay(bufA, a_off, bufB, b_off, bufC, c_off,
                                             0, cb_cnt, sub_step, a_u4_al, b_u4_al, c_vec4_al,
                                             total_gpu_ms, all_gpu_ts)) {
                        ctx->last_gemm_pso_name.clear();
                        return -3;
                    }
                    any_metal = true;
                    if (!nocopy_c) {
                        unpack_batch_chunk_c_out(static_cast<const double *>(bs.ws_stage_c.contents),
                                                 c_ptrs, b0, cb_cnt, M_eff, N_eff, ldc);
                    }
                } else {
                    any_metal = true;
                    if (!nocopy_c) {
                        unpack_batch_chunk_c_out(static_cast<const double *>(bs.ws_stage_c.contents),
                                                 c_ptrs, b0, cb_cnt, M_eff, N_eff, ldc);
                    }
                }
            } else {
                for (int si = 0; si < num_sub; ++si) {
                    const int s0 = si * sub_step;
                    const int sc = std::min(sub_step, cb_cnt - s0);
                    const uint32_t flag = status_ptr[(size_t)si * kStatusStrideU32];
                    if ((flag & 1u) != 0u) {
                        if (!is_auto || !explicit_backend_available(ro.cpu_fallback_backend)) {
                            ctx->last_gemm_pso_name.clear();
                            return -1;
                        }
                        any_fell_back_nf = true;
                        last_cpu_backend = ro.cpu_fallback_backend;
                        for (int bi = 0; bi < sc; ++bi) {
                            const int idx = b0 + s0 + bi;
                            const int cpu_rc = run_cpu_dgemm_backend(
                                ro.cpu_fallback_backend, order, trans_a, trans_b, M, N, K,
                                alpha, a_ptrs[(size_t)idx], lda, b_ptrs[(size_t)idx], ldb,
                                beta, c_ptrs[(size_t)idx], ldc);
                            if (cpu_rc != 0) {
                                ctx->last_gemm_pso_name.clear();
                                return cpu_rc;
                            }
                        }
                    } else if ((flag & 2u) != 0u) {
                        fix_batched_ambiguous_shifts(
                            M_eff, N_eff, K, log2_budget,
                            a_chunk_host + (size_t)s0 * (size_t)a_bs_eff, a_ld_eff, a_bs_eff, rlayout.a_k_contig,
                            b_chunk_host + (size_t)s0 * (size_t)b_bs_eff, b_ld_eff, b_bs_eff, rlayout.b_k_contig,
                            mu_chunk_host + (size_t)s0 * (size_t)M_eff,
                            nu_chunk_host + (size_t)s0 * (size_t)N_eff, sc);
                        if (!run_stage234_replay(bufA, a_off, bufB, b_off, bufC, c_off,
                                                 s0, sc, sc, a_u4_al, b_u4_al, c_vec4_al,
                                                 total_gpu_ms, all_gpu_ts)) {
                            ctx->last_gemm_pso_name.clear();
                            return -3;
                        }
                        any_metal = true;
                        if (!nocopy_c) {
                            unpack_batch_chunk_c_out(
                                static_cast<const double *>(bs.ws_stage_c.contents) +
                                    (size_t)s0 * (size_t)M_eff * (size_t)N_eff,
                                c_ptrs, b0 + s0, sc, M_eff, N_eff, ldc);
                        }
                    } else {
                        any_metal = true;
                        if (!nocopy_c) {
                            unpack_batch_chunk_c_out(
                                static_cast<const double *>(bs.ws_stage_c.contents) +
                                    (size_t)s0 * (size_t)M_eff * (size_t)N_eff,
                                c_ptrs, b0 + s0, sc, M_eff, N_eff, ldc);
                        }
                    }
                }
            }
        }

        if (any_metal) {
            ctx->last_gemm_pso_name = aligned_gemm
                ? "batched_prod_gemm_mod_u8_aligned" : "batched_prod_gemm_mod_u8_general";
        } else {
            ctx->last_gemm_pso_name.clear();
        }

        if (out_info) {
            ozaki_metal_gemm_info_t agg = {};
            agg.profile.native_total_ms = (double)(ozaki_mtl_now_ns() - batch_start) * 1e-6;
            agg.profile.workspace_bytes = req_mu + req_nu + req_ap + req_bp + req_cr +
                                          req_sa + req_sb + req_sc + req_st;
            agg.profile.workspace_reserved_bytes = reserved_workspace(ctx);
            agg.fell_back_nonfinite = any_fell_back_nf ? 1 : 0;
            agg.packed_a = (swapped ? !nocopy_b : !nocopy_a) ? 1 : 0;
            agg.packed_b = (swapped ? !nocopy_a : !nocopy_b) ? 1 : 0;
            agg.packed_c = (!nocopy_c) ? 1 : 0;
            if (any_metal) {
                agg.profile.gpu_timestamps_available = all_gpu_ts ? 1 : 0;
                agg.profile.gemm_gpu_ms = all_gpu_ts ? total_gpu_ms : 0.0;
                agg.profile.gemm_gpu_sum_ms = agg.profile.gemm_gpu_ms;
                agg.profile.effective_k_block = ctx->max_safe_k_block;
                agg.profile.k_block_count = 1;
                agg.profile.actual_scale_backend = OZAKI_METAL_GPU;
                agg.profile.actual_encode_backend = OZAKI_METAL_GPU;
                agg.profile.actual_crt_backend = OZAKI_METAL_GPU;
                agg.profile.actual_crt_mode = OZAKI_CRT_LIMB16;
                agg.profile.panel_rows = M;
                agg.profile.panel_count = (batch_count + chunk_b - 1) / chunk_b;
                agg.profile.slot_count = 1;
                agg.profile.tile_m = sm;
                agg.profile.tile_n = sn;
                agg.profile.tile_simdgroups = nsg;
                agg.actual_backend = OZAKI_BACKEND_METAL;
                agg.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
                agg.actual_s = s;
            } else {
                agg.actual_backend = last_cpu_backend;
                agg.precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
                agg.actual_s = 0;
            }
            copy_gemm_info_preserve_events(out_info, agg);
        }
        return 0;
    }
}

static int run_dgemm_batch_ptrs_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const std::vector<const double *> &a_ptrs, int lda,
    const std::vector<const double *> &b_ptrs, int ldb,
    double beta, const std::vector<double *> &c_ptrs, int ldc,
    const BlasLayout &layout, const ResolvedGemmOptions &ro,
    const StridedBatchHint &hint,
    ozaki_metal_gemm_info_t *out_info) {
    const uint64_t batch_start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    ctx->last_gemm_pso_name.clear();

    if (!explicit_backend_available(ro.requested_backend)) {
        return -1;
    }

    const int batch_count = (int)c_ptrs.size();
    if (batch_count == 0 || M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - batch_start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }
    const int c_self_ov = check_batch_c_self_overlap(
        c_ptrs, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes);
    if (c_self_ov != 0) {
        return (c_self_ov < 0) ? c_self_ov : -1;
    }

    const bool ab_active = (alpha != 0.0 && K > 0);
    if (ab_active) {
        size_t a_span_bytes = 0;
        size_t b_span_bytes = 0;
        if (!matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes) ||
            !matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
            return -1;
        }
        const int ca_ov = check_batch_c_vs_input_overlap(
            c_ptrs, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
            a_ptrs, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes);
        if (ca_ov != 0) {
            return (ca_ov < 0) ? ca_ov : -1;
        }
        const int cb_ov = check_batch_c_vs_input_overlap(
            c_ptrs, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
            b_ptrs, layout.b_phys_outer, layout.b_phys_inner, ldb, b_span_bytes);
        if (cb_ov != 0) {
            return (cb_ov < 0) ? cb_ov : -1;
        }
    }

    /* Pre-write batch non-finite contract: whenever non-finite inputs would reject
     * the call with -1 (explicit METAL, or AUTO whose CPU fallback is unavailable),
     * validate active elements across ALL batch items BEFORE executing item 0 so
     * no C[b] is partially modified. Strictly respects: alpha==0 or K==0 never
     * reads A/B; beta==0.0 (including -0.0) never reads C0. */
    const bool reject_nonfinite_prebatch =
        (batch_count > 1) &&
        (ro.requested_backend == OZAKI_BACKEND_METAL ||
         (ro.requested_backend == OZAKI_BACKEND_AUTO &&
          !explicit_backend_available(ro.cpu_fallback_backend)));

    /* Production GPU-batched tgid.z = B * s fast path (chunk-guarded, single-CB).
     * Enforces pre-write non-finite preservation across all chunks before touching C. */
    if (ab_active) {
        const int bp_rc = try_run_gpu_batched_dgemm_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, a_ptrs, lda, b_ptrs, ldb, beta, c_ptrs, ldc,
            layout, ro, hint, reject_nonfinite_prebatch, batch_start, out_info);
        if (bp_rc != kBatchedFallback) {
            return bp_rc;
        }
    }

    if (reject_nonfinite_prebatch) {
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return -1;
        }
        if (ab_active) {
            std::vector<const double *> uniq_a;
            std::vector<const double *> uniq_b;
            try {
                uniq_a = a_ptrs;
                uniq_b = b_ptrs;
            } catch (...) {
                return -2;
            }
            std::sort(uniq_a.begin(), uniq_a.end());
            uniq_a.erase(std::unique(uniq_a.begin(), uniq_a.end()), uniq_a.end());
            for (const double *ap : uniq_a) {
                if (!all_finite_strided(layout.a_phys_outer, layout.a_phys_inner,
                                        ap, (size_t)lda, 1u)) {
                    return -1;
                }
            }
            std::sort(uniq_b.begin(), uniq_b.end());
            uniq_b.erase(std::unique(uniq_b.begin(), uniq_b.end()), uniq_b.end());
            for (const double *bp : uniq_b) {
                if (!all_finite_strided(layout.b_phys_outer, layout.b_phys_inner,
                                        bp, (size_t)ldb, 1u)) {
                    return -1;
                }
            }
        }
        if (beta != 0.0) {
            for (double *cp : c_ptrs) {
                if (!all_finite_strided(layout.c_phys_outer, layout.c_phys_inner,
                                        cp, (size_t)ldc, 1u)) {
                    return -1;
                }
            }
        }
    }

    ozaki_metal_stage_event_t *caller_events = out_info ? out_info->profile.events : nullptr;
    const size_t caller_cap = out_info ? out_info->profile.event_capacity : 0;
    size_t event_total = 0;

    ozaki_metal_gemm_info_t agg = {};
    agg.profile.actual_scale_backend = -1;
    agg.profile.actual_encode_backend = -1;
    agg.profile.actual_crt_backend = -1;
    agg.profile.actual_crt_mode = -1;
    bool any_metal = false;
    bool all_gpu_ts = true;
    bool all_gpu_comp = true;
    int last_backend = OZAKI_BACKEND_CPU_NEON;
    int last_prec = OZAKI_PRECISION_NONE;
    int last_s = 0;

    for (int b = 0; b < batch_count; ++b) {
        const uint64_t item_start = ozaki_mtl_now_ns();
        ozaki_metal_gemm_info_t item = {};
        const size_t avail = (caller_events && event_total < caller_cap) ? (caller_cap - event_total) : 0;
        item.profile.events = (avail > 0) ? (caller_events + event_total) : nullptr;
        item.profile.event_capacity = avail;

        const int rc = run_dgemm_blas_single_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, ab_active ? a_ptrs[(size_t)b] : nullptr, lda,
            ab_active ? b_ptrs[(size_t)b] : nullptr, ldb,
            beta, c_ptrs[(size_t)b], ldc,
            layout, ro, nullptr, true, out_info ? &item : nullptr);
        if (rc != 0) {
            return rc;
        }

        if (out_info) {
            const double item_off_ms = (double)(item_start - batch_start) * 1e-6;
            const size_t written = std::min(item.profile.event_count, avail);
            for (size_t e = 0; e < written; ++e) {
                caller_events[event_total + e].start_ms += item_off_ms;
                caller_events[event_total + e].end_ms += item_off_ms;
            }
            event_total += item.profile.event_count;

            agg.fell_back_nonfinite |= item.fell_back_nonfinite;
            agg.packed_a |= item.packed_a;
            agg.packed_b |= item.packed_b;
            agg.packed_c |= item.packed_c;
            last_backend = item.actual_backend;
            last_prec = item.precision_semantics;

            if (item.actual_backend == OZAKI_BACKEND_METAL) {
                any_metal = true;
                last_s = item.actual_s;
                agg.profile.gemm_gpu_ms += item.profile.gemm_gpu_ms;
                agg.profile.gemm_gpu_sum_ms += item.profile.gemm_gpu_sum_ms;
                agg.profile.gemm_wall_ms += item.profile.gemm_wall_ms;
                all_gpu_ts &= (item.profile.gpu_timestamps_available != 0);
                all_gpu_comp &= (item.profile.gpu_timeline_comparable != 0);
                agg.profile.stage_counters_available = item.profile.stage_counters_available;
                agg.profile.effective_k_block = item.profile.effective_k_block;
                agg.profile.k_block_count = item.profile.k_block_count;
                agg.profile.actual_scale_backend = item.profile.actual_scale_backend;
                agg.profile.actual_encode_backend = item.profile.actual_encode_backend;
                agg.profile.actual_crt_backend = item.profile.actual_crt_backend;
                agg.profile.actual_crt_mode = item.profile.actual_crt_mode;
                agg.profile.panel_rows = item.profile.panel_rows;
                agg.profile.panel_count += item.profile.panel_count;
                agg.profile.slot_count = item.profile.slot_count;
                agg.profile.tile_m = item.profile.tile_m;
                agg.profile.tile_n = item.profile.tile_n;
                agg.profile.tile_simdgroups = item.profile.tile_simdgroups;
                if (item.profile.workspace_bytes > agg.profile.workspace_bytes) {
                    agg.profile.workspace_bytes = item.profile.workspace_bytes;
                }
                if (item.profile.b_read_bytes_estimate > UINT64_MAX - agg.profile.b_read_bytes_estimate) {
                    agg.profile.b_read_bytes_estimate = UINT64_MAX;
                } else {
                    agg.profile.b_read_bytes_estimate += item.profile.b_read_bytes_estimate;
                }
                if (item.profile.fast_host_vectors > UINT32_MAX - agg.profile.fast_host_vectors) {
                    agg.profile.fast_host_vectors = UINT32_MAX;
                } else {
                    agg.profile.fast_host_vectors += item.profile.fast_host_vectors;
                }
            }
        }
    }

    if (out_info) {
        agg.profile.event_count = event_total;
        agg.profile.native_total_ms = (double)(ozaki_mtl_now_ns() - batch_start) * 1e-6;
        agg.profile.workspace_reserved_bytes = reserved_workspace(ctx);
        if (any_metal) {
            agg.profile.gpu_timestamps_available = all_gpu_ts ? 1 : 0;
            agg.profile.gpu_timeline_comparable = all_gpu_comp ? 1 : 0;
            if (!all_gpu_ts) {
                agg.profile.gemm_gpu_ms = 0.0;
                agg.profile.gemm_gpu_sum_ms = 0.0;
            }
            agg.actual_backend = OZAKI_BACKEND_METAL;
            agg.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            agg.actual_s = last_s;
        } else {
            agg.actual_backend = last_backend;
            agg.precision_semantics = last_prec;
            agg.actual_s = 0;
        }
        copy_gemm_info_preserve_events(out_info, agg);
    }
    return 0;
}

static bool compute_strided_ptr(
    const void *base, int b, int64_t stride, size_t span_bytes, uintptr_t &out_addr) {
    if (!base) return false;
    const __int128 byte_off = (__int128)b * (__int128)stride * (__int128)sizeof(double);
    const __int128 addr = (__int128)(uintptr_t)base + byte_off;
    if (addr <= 0 || addr > (__int128)UINTPTR_MAX) return false;
    if (addr + (__int128)span_bytes > (__int128)UINTPTR_MAX) return false;
    out_addr = (uintptr_t)addr;
    return true;
}

int ozaki_metal_dgemm_strided_batched(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda, int64_t stride_a,
    const double *B, int ldb, int64_t stride_b,
    double beta, double *C, int ldc, int64_t stride_c,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx || batch_count < 0) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx);

    if (!explicit_backend_available(ro.requested_backend)) return -1;
    if (batch_count == 0 || M == 0 || N == 0) {
        ctx->last_gemm_pso_name.clear();
        if (out_info) {
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span = 0, a_span = 0, b_span = 0;
    const bool ab_active = (alpha != 0.0 && K > 0);
    if (!C || !matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span)) {
        return -1;
    }
    if (ab_active &&
        (!A || !B ||
         !matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span) ||
         !matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span))) {
        return -1;
    }

    std::vector<double *> c_ptrs;
    std::vector<const double *> a_ptrs;
    std::vector<const double *> b_ptrs;
    try {
        c_ptrs.resize((size_t)batch_count);
        if (ab_active) {
            a_ptrs.resize((size_t)batch_count);
            b_ptrs.resize((size_t)batch_count);
        }
    } catch (...) {
        return -2;
    }

    for (int b = 0; b < batch_count; ++b) {
        uintptr_t c_addr = 0;
        if (!compute_strided_ptr(C, b, stride_c, c_span, c_addr)) return -1;
        c_ptrs[(size_t)b] = reinterpret_cast<double *>(c_addr);
        if (ab_active) {
            uintptr_t a_addr = 0, b_addr = 0;
            if (!compute_strided_ptr(A, b, stride_a, a_span, a_addr) ||
                !compute_strided_ptr(B, b, stride_b, b_span, b_addr)) {
                return -1;
            }
            a_ptrs[(size_t)b] = reinterpret_cast<const double *>(a_addr);
            b_ptrs[(size_t)b] = reinterpret_cast<const double *>(b_addr);
        }
    }

    const StridedBatchHint hint = {
        true, ab_active ? A : nullptr, stride_a, ab_active ? B : nullptr, stride_b, C, stride_c
    };
    return run_dgemm_batch_ptrs_locked(
        ctx, order, trans_a, trans_b, M, N, K,
        alpha, a_ptrs, lda, b_ptrs, ldb, beta, c_ptrs, ldc,
        layout, ro, hint, out_info);
}

int ozaki_metal_dgemm_batch(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *const *A_array, int lda,
    const double *const *B_array, int ldb,
    double beta, double *const *C_array, int ldc,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx || batch_count < 0) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx);

    if (!explicit_backend_available(ro.requested_backend)) return -1;
    if (batch_count == 0 || M == 0 || N == 0) {
        ctx->last_gemm_pso_name.clear();
        if (out_info) {
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    const bool ab_active = (alpha != 0.0 && K > 0);
    if (!C_array || (ab_active && (!A_array || !B_array))) {
        return -1;
    }

    std::vector<double *> c_ptrs;
    std::vector<const double *> a_ptrs;
    std::vector<const double *> b_ptrs;
    try {
        c_ptrs.resize((size_t)batch_count);
        if (ab_active) {
            a_ptrs.resize((size_t)batch_count);
            b_ptrs.resize((size_t)batch_count);
        }
    } catch (...) {
        return -2;
    }

    for (int b = 0; b < batch_count; ++b) {
        if (!C_array[b]) return -1;
        c_ptrs[(size_t)b] = C_array[b];
        if (ab_active) {
            if (!A_array[b] || !B_array[b]) return -1;
            a_ptrs[(size_t)b] = A_array[b];
            b_ptrs[(size_t)b] = B_array[b];
        }
    }

    const StridedBatchHint hint = {};
    return run_dgemm_batch_ptrs_locked(
        ctx, order, trans_a, trans_b, M, N, K,
        alpha, a_ptrs, lda, b_ptrs, ldb, beta, c_ptrs, ldc,
        layout, ro, hint, out_info);
}

/* ============================================================================
 * Internal Zero-Copy MTLBuffer & Async Submit/Wait (Milestone 4.4 Solvers)
 * ============================================================================ */

struct ozaki_metal_async_job {
    ozaki_metal_ctx_t *ctx = nullptr;
    id<MTLCommandBuffer> cb = nil;
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b = nil;
    id<MTLBuffer> buf_c = nil;
    uint64_t start_ns = 0;
    uint64_t submit_ns = 0;
    int rows = 0;
    int rows_pad = 0;
    bool gpu_encode = false;
    bool gpu_crt = false;
    ozaki_metal_gemm_info_t info = {};
    std::vector<ozaki_metal_stage_event_t> captured_events;

    /* Deferred single-CB FAST scale resolution state (used when async submit
     * bundles guarded scale + encode + GEMM + CRT into one async CB). */
    bool has_deferred_scale = false;
    bool deferred_reuse_b = false;
    bool deferred_reuse_b_from_a_slot = false;
    bool crt_nf_tracked = false;
    bool sync_c_nonfinite = true;
    bool is_auto = false;
    int cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
    ozaki_metal_fast_scale_plan scale_plan = {};
    ozaki_metal_strided_view eff_a_view = {};
    ozaki_metal_strided_view eff_b_view = {};
    /* Original caller args for AUTO CPU fallback on non-finite */
    ozaki_order_t orig_order = OZAKI_ROW_MAJOR;
    ozaki_transpose_t orig_trans_a = OZAKI_NO_TRANS;
    ozaki_transpose_t orig_trans_b = OZAKI_NO_TRANS;
    int orig_M = 0, orig_N = 0, orig_K = 0;
    double orig_alpha = 0.0, orig_beta = 0.0;
    const double *orig_A_host = nullptr;
    const double *orig_B_host = nullptr;
    double *orig_C_host = nullptr;
    int orig_lda = 0, orig_ldb = 0, orig_ldc = 0;
    /* Replay args for rare OZAKI_METAL_SCALING_AMBIGUOUS case */
    int eff_M = 0, eff_N = 0, eff_K = 0;
    int eff_m_pad = 0, eff_n_pad = 0, eff_k_pad = 0;
    int eff_s = 0, eff_k_block = 0;
    ActiveTile eff_tile = {};
    ozaki_mtl_gemm_params_t eff_gp = {};
    ozaki_mtl_crt_params_t eff_crt_params = {};
    ozaki_mtl_crt_epilogue_t eff_ep = {};
    size_t eff_c_offset = 0;
    bool eff_use_fast_crt = false;
};

id<MTLDevice> ozaki_metal_get_device(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->dev : nil;
}

static bool validate_buf_view(
    const ozaki_metal_ctx_t *ctx, const ozaki_metal_buf_view &v,
    int phys_outer, int phys_inner, size_t &out_span_bytes, void *&out_host_ptr) {
    out_span_bytes = 0;
    out_host_ptr = nullptr;
    if (!v.buf || v.buf.device != ctx->dev ||
        v.buf.storageMode != MTLStorageModeShared || !v.buf.contents) {
        return false;
    }
    if ((v.byte_offset % sizeof(double)) != 0) return false;
    if (!matrix_span_bytes(phys_outer, phys_inner, v.ld, &out_span_bytes)) return false;
    const size_t buf_len = (size_t)v.buf.length;
    if (v.byte_offset > buf_len || out_span_bytes > buf_len - v.byte_offset) return false;
    out_host_ptr = static_cast<uint8_t *>(v.buf.contents) + v.byte_offset;
    return true;
}

static int dgemm_blas_buffers_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    init_gemm_info(out_info);

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, A.ld, B.ld, C.ld, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);

    if (ctx->async_in_flight) return -1;

    if (!explicit_backend_available(ro.requested_backend)) return -1;
    if (M == 0 || N == 0) {
        if (out_c_nonfinite) *out_c_nonfinite = false;
        ctx->last_gemm_pso_name.clear();
        if (out_info) {
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span = 0;
    void *c_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, C, layout.c_phys_outer, layout.c_phys_inner, c_span, c_raw_ptr)) {
        return -1;
    }
    double *C_host = static_cast<double *>(c_raw_ptr);

    if (alpha == 0.0 || K == 0) {
        return run_dgemm_blas_single_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, nullptr, A.ld, nullptr, B.ld, beta, C_host, C.ld,
            layout, ro, nullptr, true, out_info, nullptr, c_known_finite, out_c_nonfinite);
    }

    size_t a_span = 0, b_span = 0;
    void *a_raw_ptr = nullptr, *b_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, A, layout.a_phys_outer, layout.a_phys_inner, a_span, a_raw_ptr) ||
        !validate_buf_view(ctx, B, layout.b_phys_outer, layout.b_phys_inner, b_span, b_raw_ptr)) {
        return -1;
    }
    const double *A_host = static_cast<const double *>(a_raw_ptr);
    const double *B_host = static_cast<const double *>(b_raw_ptr);

    const PreboundMetalViews prebound = {
        A.buf, A.byte_offset, B.buf, B.byte_offset, C.buf, C.byte_offset
    };
    return run_dgemm_blas_single_locked(
        ctx, order, trans_a, trans_b, M, N, K,
        alpha, A_host, A.ld, B_host, B.ld, beta, C_host, C.ld,
        layout, ro, &prebound, false, out_info, l21_encoding, c_known_finite, out_c_nonfinite);
}

int ozaki_metal_dgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    if (!ctx) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        init_gemm_info(out_info);
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    const StandardWorkspaceIdleGuard idle_workspace(ctx);
    return dgemm_blas_buffers_locked(ctx, order, trans_a, trans_b, M, N, K,
                                    alpha, A, B, beta, C, options, out_info, nullptr,
                                    c_known_finite, out_c_nonfinite);
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_dgemm_crt_finiteness_for_test(
    ozaki_metal_ctx_t *ctx, int overflow, int *out_nonfinite, double *out_value) {
    const double lhs = overflow ? 0x1p1023 : 2.0;
    const double rhs = overflow ? 1.0 : 3.0;
    const double c0 = overflow ? 0x1p1023 : 1.0;
    const double cells[] = {lhs, rhs, rhs, rhs, rhs, c0, c0, c0, c0};
    id<MTLBuffer> storage = [ctx->dev newBufferWithBytes:cells
        length:sizeof(cells) options:MTLResourceStorageModeShared];
    if (!storage) return -2;

    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    opts.backend = OZAKI_BACKEND_METAL;
    opts.s = 16;

    bool nonfinite = false;
    const size_t c_offset = 5 * sizeof(double);
    const int rc = ozaki_metal_dgemm_blas_buffers_sync(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 1, 4, 1,
        1.0, {storage, 0, 1}, {storage, sizeof(double), 4},
        1.0, {storage, c_offset, 4}, &opts, nullptr, true, &nonfinite);
    *out_nonfinite = nonfinite;
    *out_value = static_cast<double *>(storage.contents)[5];
    return rc;
}
#endif

int OzakiMetalL21Lease::update_strip(
    ozaki_transpose_t trans_b, int m, int n, int k,
    ozaki_metal_buf_view A, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options, bool allow_reuse,
    bool c_known_finite, bool *out_c_nonfinite) {
    if (!ctx_ || lock_.owns_lock()) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        return -1;
    }
    if (!allow_reuse) {
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans_b, m, n, k,
            -1.0, A, B, 1.0, C, options, nullptr, c_known_finite, out_c_nonfinite);
    }

    std::unique_lock<std::mutex> lock(ctx_->mutex);
    encoding_ = {};
    const int rc = dgemm_blas_buffers_locked(
        ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans_b, m, n, k,
        -1.0, A, B, 1.0, C, options, nullptr, &encoding_, c_known_finite, out_c_nonfinite);
    if (rc == 0 && encoding_.status) lock_ = std::move(lock);
    return rc;
}

static bool l21_encoding_matches_strides(
    const OzakiMetalL21Encoding *encoding, ozaki_metal_buf_view view,
    uint32_t vec_stride, uint32_t elem_stride,
    int rows, int k, int rows_pad, int k_pad, int s, const ActiveTile &tile, int k_block) {
    return encoding && encoding->status && encoding->source == view.buf &&
        encoding->byte_offset == view.byte_offset && encoding->vec_stride == vec_stride &&
        encoding->elem_stride == elem_stride && encoding->rows == rows &&
        encoding->k == k && encoding->rows_pad == rows_pad && encoding->k_pad == k_pad &&
        encoding->s == s && encoding->tile_m == tile.sm && encoding->tile_n == tile.sn &&
        encoding->tile_nsg == tile.nsg && encoding->k_block == k_block;
}

static bool l21_encoding_matches(
    const OzakiMetalL21Encoding *encoding, ozaki_metal_buf_view A, const BlasLayout &layout,
    int rows, int k, int rows_pad, int k_pad, int s, const ActiveTile &tile, int k_block) {
    return l21_encoding_matches_strides(
        encoding, A, layout.a_vec_stride, layout.a_elem_stride,
        rows, k, rows_pad, k_pad, s, tile, k_block);
}

#ifdef OZAKI_PHASE56_ABLATIONS
static thread_local uint64_t lu_l21_reuse_count = 0;

#ifdef OZAKI_ENABLE_TEST_HOOKS
uint64_t ozaki_metal_lu_l21_reuse_count_for_test(void) {
    return lu_l21_reuse_count;
}
#endif
#endif

static int async_gemm_submit_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    const OzakiMetalL21Encoding *l21_encoding,
    bool allow_single_cb_defer = false,
    bool c_known_finite = false) {
    if (!out_job) return -1;
    *out_job = nullptr;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, A.ld, B.ld, C.ld, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }

    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();
    if (!explicit_backend_available(ro.requested_backend)) return -1;

    const uint64_t start = ozaki_mtl_now_ns();

    /* Degenerate M==0 || N==0: return immediately-completed handle */
    if (M == 0 || N == 0) {
        ozaki_metal_async_job *job = new (std::nothrow) ozaki_metal_async_job();
        if (!job) return -2;
        init_gemm_info(&job->info);
        job->sync_c_nonfinite = false;
        job->info.profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
        job->info.actual_backend = OZAKI_BACKEND_CPU_NEON;
        job->info.precision_semantics = OZAKI_PRECISION_NONE;
        job->info.actual_s = 0;
        *out_job = job;
        return 0;
    }

    size_t c_span = 0;
    void *c_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, C, layout.c_phys_outer, layout.c_phys_inner, c_span, c_raw_ptr)) {
        return -1;
    }
    double *C_host = static_cast<double *>(c_raw_ptr);

    /* alpha == 0 || K == 0: execute synchronously and return completed handle */
    if (alpha == 0.0 || K == 0) {
        ozaki_metal_async_job *job = new (std::nothrow) ozaki_metal_async_job();
        if (!job) return -2;
        const int rc = run_dgemm_blas_single_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, nullptr, A.ld, nullptr, B.ld, beta, C_host, C.ld,
            layout, ro, nullptr, true, &job->info, nullptr,
            c_known_finite, &job->sync_c_nonfinite);
        if (rc != 0) {
            delete job;
            return rc;
        }
        *out_job = job;
        return 0;
    }

    size_t a_span = 0, b_span = 0;
    void *a_raw_ptr = nullptr, *b_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, A, layout.a_phys_outer, layout.a_phys_inner, a_span, a_raw_ptr) ||
        !validate_buf_view(ctx, B, layout.b_phys_outer, layout.b_phys_inner, b_span, b_raw_ptr)) {
        return -1;
    }
    const double *A_host = static_cast<const double *>(a_raw_ptr);
    const double *B_host = static_cast<const double *>(b_raw_ptr);

    if (matrices_overlap_strided(C_host, layout.c_phys_outer, layout.c_phys_inner, C.ld, c_span,
                                 A_host, layout.a_phys_outer, layout.a_phys_inner, A.ld, a_span) ||
        matrices_overlap_strided(C_host, layout.c_phys_outer, layout.c_phys_inner, C.ld, c_span,
                                 B_host, layout.b_phys_outer, layout.b_phys_inner, B.ld, b_span)) {
        return -1;
    }

    bool fell_back_nonfinite = false;
    const int target_backend = decide_target_backend(ctx, ro, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    /* CPU backends, DF32 CPU CRT, or paneled schedules run synchronously and return a ready handle */
    if (target_backend != OZAKI_BACKEND_METAL ||
        ro.crt_mode == OZAKI_CRT_DF32 ||
        ro.prof_opt.schedule != OZAKI_METAL_FULL_MATRIX ||
        ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES) {
        ozaki_metal_async_job *job = new (std::nothrow) ozaki_metal_async_job();
        if (!job) return -2;
        if (ro.prof_opt.collect_timeline != OZAKI_METAL_TIMELINE_OFF) {
            const int rows = (ro.prof_opt.schedule == OZAKI_METAL_FULL_MATRIX)
                ? M : std::min(M, ro.prof_opt.panel_rows);
            const size_t est_panels = (size_t)(1 + (M - 1) / rows);
            const size_t cap = std::min<size_t>(est_panels * 20u + 16u, 16384u);
            try {
                job->captured_events.resize(cap);
            } catch (...) {
                delete job;
                return -2;
            }
            job->info.profile.events = job->captured_events.data();
            job->info.profile.event_capacity = job->captured_events.size();
        }
        const PreboundMetalViews prebound = {
            A.buf, A.byte_offset, B.buf, B.byte_offset, C.buf, C.byte_offset
        };
        const int rc = run_dgemm_blas_single_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, A_host, A.ld, B_host, B.ld, beta, C_host, C.ld,
            layout, ro, &prebound, true, &job->info, nullptr,
            c_known_finite, &job->sync_c_nonfinite);
        if (rc != 0) {
            delete job;
            return rc;
        }
        const size_t captured = std::min(job->captured_events.size(), job->info.profile.event_count);
        job->captured_events.resize(captured);
        job->info.profile.events = nullptr;
        job->info.profile.event_capacity = 0;
        *out_job = job;
        return 0;
    }

    /* True Asynchronous Metal GPU Path (FULL_MATRIX, GPU CRT, pre-bound MTLBuffers) */
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return -1; /* Explicit METAL (AUTO already routed non-finite alpha/beta to CPU above) */
    }
    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) return -1;

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) return -1;

    const int s = table.s;
    /* Transpose ColMajor FAST to bit-identical RowMajor C^T = B^T * A^T so CRT hits
     * coalesced const_vec4 epilogue — skipping tall-skinny M > 2*N to avoid SLC thrash. */
    const bool swapped =
        (order == OZAKI_COL_MAJOR) && (ro.scale_mode == OZAKI_SCALE_FAST) && !(M > 2 * N);
    const int eff_M = swapped ? N : M;
    const int eff_N = swapped ? M : N;
    const ozaki_metal_buf_view eff_A = swapped ? B : A;
    const ozaki_metal_buf_view eff_B = swapped ? A : B;
    const double *eff_A_host = swapped ? B_host : A_host;
    const double *eff_B_host = swapped ? A_host : B_host;
    BlasLayout eff_layout = layout;
    if (swapped) {
        if (!compute_blas_layout(OZAKI_ROW_MAJOR, trans_b, trans_a,
                                 eff_M, eff_N, K, eff_A.ld, eff_B.ld, C.ld, eff_layout)) {
            return -1;
        }
    }

    GemmShape g = {};
    if (!init_shape(ctx, eff_M, eff_N, K, s, ro.prof_opt, g)) return -1;

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
    const ozaki_crt_mode_t actual_crt = select_crt_mode(&table, ro.crt_mode, true);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));
    const bool need_c_check = (beta_kind != 0) && !c_known_finite;
    const bool can_reuse = want_gpu_scale && gpu_encode && ro.scale_mode == OZAKI_SCALE_FAST &&
        actual_crt == OZAKI_CRT_LIMB16 && l21_encoding != nullptr;
    bool reuse_a = can_reuse && !swapped && !l21_encoding->in_b_slot &&
        l21_encoding_matches(l21_encoding, eff_A, eff_layout, eff_M, K, g.panel_rows_pad, g.k_pad,
                             s, g.tile, g.k_block);
    /* Zero-copy L21 reuse on swapped submit_right: matches both in_b_slot (swapped strip)
     * and !in_b_slot (unswapped tall-skinny update_strip cached in w.a_mod + ctx->buf_mu). */
    bool reuse_b = false;
    bool reuse_b_from_a_slot = false;
    if (can_reuse && swapped &&
        l21_encoding_matches_strides(l21_encoding, eff_B, eff_layout.b_vec_stride, eff_layout.b_elem_stride,
                                     eff_N, K, g.n_pad, g.k_pad, s, g.tile, g.k_block)) {
        if (l21_encoding->in_b_slot) {
            reuse_b = true;
        } else if (ctx->panels[0].a_mod &&
                   ctx->panels[0].a_mod.length >= (size_t)s * (size_t)g.n_pad * (size_t)g.k_pad &&
                   ctx->buf_mu && ctx->buf_mu.length >= (size_t)eff_N * sizeof(int32_t)) {
            reuse_b = true;
            reuse_b_from_a_slot = true;
        }
    }

    uint64_t workspace = 0;
    @autoreleasepool {
        auto &w = ctx->panels[0];
        if (reuse_b_from_a_slot) {
            /* Preserve w.a_mod (L21) & ctx->buf_mu (L21 shifts); use buf_B_mod & buf_nu for eff_A! */
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {eff_M}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, g.panel_rows_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, g.panel_rows, eff_N}, workspace)) {
                return -2;
            }
        } else {
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {eff_M}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {eff_N}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, g.n_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, g.panel_rows_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, g.panel_rows, eff_N}, workspace)) {
                return -2;
            }
        }
        id<MTLBuffer> a_mod_buf = reuse_b_from_a_slot ? ctx->buf_B_mod : w.a_mod;
        id<MTLBuffer> b_mod_buf = reuse_b_from_a_slot ? w.a_mod : ctx->buf_B_mod;
        id<MTLBuffer> mu_buf    = reuse_b_from_a_slot ? ctx->buf_nu : ctx->buf_mu;
        id<MTLBuffer> nu_buf    = reuse_b_from_a_slot ? ctx->buf_mu : ctx->buf_nu;
        set_moduli(ctx->buf_moduli, s, table.m);

        const PanelSlice p = g.panel(0);
        ozaki_mtl_gemm_params_t gp = g.params(p);
        gp.swizzle_log2 = resolve_effective_swizzle(
            ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, eff_M, eff_N, g.tile_m, g.tile_n);

        ozaki_mtl_crt_params_t crt_params = {};
        ozaki_mtl_fill_crt_params(&table, eff_M, eff_N, &crt_params);

        const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                   beta_kind == 0 &&
                                   eff_layout.c_row_stride == (uint32_t)eff_N &&
                                   eff_layout.c_col_stride == 1u);
        ozaki_mtl_crt_epilogue_t ep = {};
        ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, eff_layout.c_row_stride, eff_layout.c_col_stride, ep);

        const ozaki_metal_strided_view a_view = {
            eff_A.buf, eff_A.byte_offset, eff_layout.a_vec_stride, eff_layout.a_elem_stride
        };
        const ozaki_metal_strided_view b_view = {
            eff_B.buf, eff_B.byte_offset, eff_layout.b_vec_stride, eff_layout.b_elem_stride
        };
        const ozaki_metal_strided_view c_view = {
            C.buf, C.byte_offset, eff_layout.c_row_stride, eff_layout.c_col_stride
        };

        /* Single-CB Async Path: when allowed (AUTO or explicit single_cb caller),
         * bundle guarded FAST scale + optional C finiteness check + encode + GEMM + CRT
         * into ONE asynchronous command buffer with ZERO pre-commit GPU sync stall! */
        const bool try_single_cb_async =
            (allow_single_cb_defer || is_auto) &&
            want_gpu_scale && gpu_encode && ro.scale_mode == OZAKI_SCALE_FAST &&
            actual_crt == OZAKI_CRT_LIMB16 && !reuse_a &&
            ctx->pso_encode_direct_vec4_guarded && ctx->pso_encode_trans_vec4_128_guarded &&
            g.tile.pso_mod_u8_guarded &&
            ctx->pso_crt_limb16_fast_guarded && ctx->pso_crt_limb16_epilogue_guarded &&
            (!need_c_check || ctx->pso_check_finite_lower) &&
            (!reuse_b || ensure_dummy_scale_bufs(ctx));

        if (try_single_cb_async) {
            ozaki_metal_async_job *job = new (std::nothrow) ozaki_metal_async_job();
            if (!job) return -2;

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) {
                delete job;
                return -3;
            }
            const ozaki_metal_strided_view dummy_b_view = {
                ctx->buf_dummy_zero_f64, 0, 0u, 0u
            };
            const bool use_vec4_c_check_async =
                need_c_check && (eff_layout.c_col_stride == 1u) && (ctx->pso_check_finite_vec4 != nil);
            ozaki_metal_fast_scale_plan scale_plan = {};
            int enc_scale_rc = OZAKI_METAL_SCALING_FALLBACK;
            if (reuse_b) {
                enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                    ctx->scaling, cb, eff_M, 1, K, a_view, dummy_b_view, nullptr, &table,
                    mu_buf, ctx->buf_dummy_nu, &scale_plan);
            } else {
                enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                    ctx->scaling, cb, eff_M, eff_N, K, a_view, b_view,
                    (need_c_check && !use_vec4_c_check_async) ? &c_view : nullptr, &table,
                    mu_buf, nu_buf, &scale_plan);
            }
            if (enc_scale_rc == OZAKI_METAL_SCALING_OK) {
                reset_crt_out_nf(ctx);
                bool crt_nf_tracked = false;
                id<MTLBuffer> status = scale_plan.status_flag;
                const bool need_separate_c_check =
                    need_c_check && (reuse_b || use_vec4_c_check_async);
                const bool ok =
                    (!need_separate_c_check ||
                     encode_check_finite_matrix_gpu(ctx, cb, C.buf, C.byte_offset,
                                                    eff_M, eff_N, 0u, ep, status)) &&
                    (reuse_b
                        ? encode_operand_gpu(
                              ctx, cb, true, eff_M, K, g.panel_rows_pad, g.k_pad, s,
                              eff_A.buf, eff_A.byte_offset, eff_layout.a_vec_stride, eff_layout.a_elem_stride,
                              mu_buf, 0, a_mod_buf, status)
                        : encode_ab_concurrent_gpu(
                              ctx, cb,
                              eff_N, K, g.n_pad, g.k_pad, s,
                              eff_B.buf, eff_B.byte_offset, eff_layout.b_vec_stride, eff_layout.b_elem_stride,
                              nu_buf, 0, b_mod_buf,
                              eff_M, K, g.panel_rows_pad, g.k_pad,
                              eff_A.buf, eff_A.byte_offset, eff_layout.a_vec_stride, eff_layout.a_elem_stride,
                              mu_buf, 0, a_mod_buf, status)) &&
                    encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, a_mod_buf, b_mod_buf,
                                         w.c_rem, ctx->buf_moduli, gp, nil, status) &&
                    (use_fast_crt
                        ? encode_crt_fast_gpu(ctx, cb, w, C.buf, C.byte_offset, p, actual_crt, crt_params,
                                              status, nu_buf, mu_buf)
                        : encode_crt_epilogue_gpu(ctx, cb, w, C.buf, C.byte_offset, p,
                                                  actual_crt, crt_params, ep, status, nu_buf, mu_buf,
                                                  &crt_nf_tracked));
                if (!ok) {
                    delete job;
                    return -3;
                }

                job->ctx = ctx;
                job->cb = cb;
                job->buf_a = A.buf;
                job->buf_b = B.buf;
                job->buf_c = C.buf;
                job->start_ns = start;
                job->submit_ns = ozaki_mtl_now_ns();
                job->rows = M;
                job->rows_pad = ozaki_mtl_round_up_i(M, g.tile_m);
                job->gpu_encode = true;
                job->gpu_crt = true;

                job->has_deferred_scale = true;
                job->deferred_reuse_b = reuse_b;
                job->deferred_reuse_b_from_a_slot = reuse_b_from_a_slot;
                job->crt_nf_tracked = crt_nf_tracked;
                job->is_auto = is_auto;
                job->cpu_fallback_backend = ro.cpu_fallback_backend;
                job->scale_plan = scale_plan;
                job->eff_a_view = a_view;
                job->eff_b_view = reuse_b ? dummy_b_view : b_view;
                job->orig_order = order;
                job->orig_trans_a = trans_a;
                job->orig_trans_b = trans_b;
                job->orig_M = M; job->orig_N = N; job->orig_K = K;
                job->orig_alpha = alpha; job->orig_beta = beta;
                job->orig_A_host = A_host; job->orig_B_host = B_host; job->orig_C_host = C_host;
                job->orig_lda = A.ld; job->orig_ldb = B.ld; job->orig_ldc = C.ld;
                job->eff_M = eff_M; job->eff_N = eff_N; job->eff_K = K;
                job->eff_m_pad = g.panel_rows_pad; job->eff_n_pad = g.n_pad; job->eff_k_pad = g.k_pad;
                job->eff_s = s; job->eff_k_block = g.k_block;
                job->eff_tile = g.tile;
                job->eff_gp = gp;
                job->eff_crt_params = crt_params;
                job->eff_ep = ep;
                job->eff_c_offset = C.byte_offset;
                job->eff_use_fast_crt = use_fast_crt;

                init_gemm_info(&job->info);
                job->info.actual_backend = OZAKI_BACKEND_METAL;
                job->info.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
                job->info.actual_s = s;
                job->info.profile.stage_counters_available = ctx->stage_counters_available;
                job->info.profile.effective_k_block = g.k_block;
                job->info.profile.k_block_count = 1 + (g.k_pad - 1) / g.k_block;
                job->info.profile.actual_scale_backend = OZAKI_METAL_GPU;
                job->info.profile.actual_encode_backend = OZAKI_METAL_GPU;
                job->info.profile.actual_crt_backend = OZAKI_METAL_GPU;
                job->info.profile.actual_crt_mode = actual_crt;
                job->info.profile.panel_rows = M;
                job->info.profile.panel_count = 1;
                job->info.profile.slot_count = 1;
                job->info.profile.tile_m = g.tile_m;
                job->info.profile.tile_n = g.tile_n;
                job->info.profile.tile_simdgroups = g.tile_nsg;
                job->info.profile.workspace_bytes = workspace + scale_plan.active_bytes;
                const uint64_t tiles = (uint64_t)(g.panel_rows_pad / g.tile_m);
                const uint64_t b_bytes = (uint64_t)s * (uint64_t)g.n_pad * (uint64_t)g.k_pad;
                job->info.profile.b_read_bytes_estimate =
                    (tiles > 0 && b_bytes > UINT64_MAX / tiles) ? UINT64_MAX : (b_bytes * tiles);

                ctx->async_in_flight = true;
                [cb commit];
#ifdef OZAKI_PHASE56_ABLATIONS
                if (reuse_b) ++lu_l21_reuse_count;
#endif
                *out_job = job;
                return 0;
            }
            delete job;
            if (enc_scale_rc != OZAKI_METAL_SCALING_FALLBACK) {
                return -3;
            }
        }

        /* Synchronous scaling + pre-write finiteness check guarantees C is untouched on error */
        auto *mu = static_cast<int32_t *>(mu_buf.contents);
        auto *nu = static_cast<int32_t *>(nu_buf.contents);
        bool scaled_gpu = false;
        bool nonfinite = false;
        ozaki_metal_scaling_stats scaling_stats = {};

        if (want_gpu_scale) {
            int rc = OZAKI_METAL_SCALING_FALLBACK;
            const bool use_fast_sync_scale =
                (ro.scale_mode == OZAKI_SCALE_FAST) && (!reuse_a) &&
                (!need_c_check || (eff_layout.c_col_stride == 1u && ctx->pso_check_finite_vec4 != nil)) &&
                (!reuse_b || ensure_dummy_scale_bufs(ctx));
            if (use_fast_sync_scale) {
                id<MTLCommandBuffer> cb_sc = [ctx->queue commandBuffer];
                ozaki_metal_fast_scale_plan sc_plan = {};
                const ozaki_metal_strided_view dummy_b_view = {
                    ctx->buf_dummy_zero_f64, 0, 0u, 0u
                };
                int enc_sc = OZAKI_METAL_SCALING_FALLBACK;
                if (cb_sc) {
                    if (reuse_b) {
                        enc_sc = ozaki_metal_encode_fast_shifts_cb(
                            ctx->scaling, cb_sc, eff_M, 1, K, a_view, dummy_b_view, nullptr,
                            &table, mu_buf, ctx->buf_dummy_nu, &sc_plan);
                    } else {
                        enc_sc = ozaki_metal_encode_fast_shifts_cb(
                            ctx->scaling, cb_sc, eff_M, eff_N, K, a_view, b_view, nullptr,
                            &table, mu_buf, nu_buf, &sc_plan);
                    }
                }
                if (enc_sc == OZAKI_METAL_SCALING_OK &&
                    (!need_c_check ||
                     encode_check_finite_matrix_gpu(ctx, cb_sc, C.buf, C.byte_offset,
                                                    eff_M, eff_N, 0u, ep, sc_plan.status_flag))) {
                    [cb_sc commit];
                    [cb_sc waitUntilCompleted];
                    if (cb_sc.status != MTLCommandBufferStatusCompleted) {
                        rc = OZAKI_METAL_SCALING_ERROR;
                    } else {
                        int32_t dummy_nu_host = 0;
                        const int res_rc = ozaki_metal_resolve_fast_shifts_cb(
                            ctx->scaling, sc_plan, a_view, reuse_b ? dummy_b_view : b_view,
                            mu, reuse_b ? &dummy_nu_host : nu, &scaling_stats);
                        rc = (res_rc == OZAKI_METAL_SCALING_AMBIGUOUS)
                            ? OZAKI_METAL_SCALING_OK : res_rc;
                    }
                } else if (enc_sc != OZAKI_METAL_SCALING_FALLBACK) {
                    rc = OZAKI_METAL_SCALING_ERROR;
                }
            }
            if (rc == OZAKI_METAL_SCALING_FALLBACK) {
                if (reuse_b) {
                    const ozaki_metal_strided_view orig_c_view = {
                        C.buf, C.byte_offset, layout.c_row_stride, layout.c_col_stride
                    };
                    /* Pass L21 as first arg with reuse_fast_a=true (untouched!) and eff_A as second arg -> mu */
                    rc = ozaki_metal_gpu_shifts_strided(
                        ctx->scaling, ctx->queue, g.tile.pso_raw_block,
                        g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                        eff_N, eff_M, K, b_view, a_view, need_c_check ? &orig_c_view : nullptr,
                        &table, ro.scale_mode, nu, mu, &scaling_stats, true);
                } else {
                    rc = ozaki_metal_gpu_shifts_strided(
                        ctx->scaling, ctx->queue, g.tile.pso_raw_block,
                        g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                        eff_M, eff_N, K, a_view, b_view, need_c_check ? &c_view : nullptr,
                        &table, ro.scale_mode, mu, nu, &scaling_stats, reuse_a);
                }
            }
            workspace += scaling_stats.active_bytes;
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                nonfinite = true;
            } else if (rc == OZAKI_METAL_SCALING_ERROR) {
                return rc;
            } else if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
            }
        }
        if (!scaled_gpu && !nonfinite) {
            reuse_a = false;
            reuse_b = false;
            if (!all_finite_strided(eff_M, K, eff_A_host, eff_layout.a_vec_stride, eff_layout.a_elem_stride) ||
                !all_finite_strided(eff_N, K, eff_B_host, eff_layout.b_vec_stride, eff_layout.b_elem_stride) ||
                (need_c_check &&
                 !all_finite_strided(eff_M, eff_N, C_host, eff_layout.c_row_stride, eff_layout.c_col_stride))) {
                nonfinite = true;
            } else {
                const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(eff_M, eff_N, K, ro.scale_mode);
                if (scale_bytes > UINT64_MAX - workspace) return -2;
                workspace += scale_bytes;
                const int rc = ozaki_compute_shifts_strided_finite(
                    eff_M, eff_N, K,
                    eff_A_host, eff_layout.a_vec_stride, eff_layout.a_elem_stride,
                    eff_B_host, eff_layout.b_elem_stride, eff_layout.b_vec_stride,
                    &table, ro.scale_mode, mu, nu);
                if (rc != 0) return rc;
            }
        }

        if (nonfinite) {
            if (!is_auto) return -1;
            if (!explicit_backend_available(ro.cpu_fallback_backend)) return -1;
            ozaki_metal_async_job *job = new (std::nothrow) ozaki_metal_async_job();
            if (!job) return -2;
            const int cpu_rc = run_cpu_dgemm_backend(
                ro.cpu_fallback_backend, order, trans_a, trans_b, M, N, K,
                alpha, A_host, A.ld, B_host, B.ld, beta, C_host, C.ld);
            if (cpu_rc != 0) {
                delete job;
                return cpu_rc;
            }
            init_gemm_info(&job->info);
            job->sync_c_nonfinite = true;
            job->info.profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            job->info.actual_backend = ro.cpu_fallback_backend;
            job->info.precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            job->info.actual_s = 0;
            job->info.fell_back_nonfinite = 1;
            *out_job = job;
            return 0;
        }

        if (!gpu_encode) {
            encode_cpu_padded(eff_N, K, g.n_pad, g.k_pad, eff_layout.b_vec_stride, eff_layout.b_elem_stride,
                              eff_B_host, nu, &table, static_cast<int8_t *>(b_mod_buf.contents));
            encode_cpu_padded(eff_M, K, g.panel_rows_pad, g.k_pad, eff_layout.a_vec_stride, eff_layout.a_elem_stride,
                              eff_A_host, mu, &table, static_cast<int8_t *>(a_mod_buf.contents));
        }

        /* Allocate job handle BEFORE committing command buffer so OOM cannot happen post-commit */
        ozaki_metal_async_job *job = new (std::nothrow) ozaki_metal_async_job();
        if (!job) return -2;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) {
            delete job;
            return -3;
        }

        reset_crt_out_nf(ctx);
        bool crt_nf_tracked = false;
        const bool encoded_ok =
            (!gpu_encode || (reuse_a
                ? encode_operand_gpu(
                      ctx, cb, false, eff_N, K, g.n_pad, g.k_pad, s,
                      eff_B.buf, eff_B.byte_offset, eff_layout.b_vec_stride, eff_layout.b_elem_stride,
                      nu_buf, 0, b_mod_buf)
                : (reuse_b
                    ? encode_operand_gpu(
                          ctx, cb, true, eff_M, K, g.panel_rows_pad, g.k_pad, s,
                          eff_A.buf, eff_A.byte_offset, eff_layout.a_vec_stride, eff_layout.a_elem_stride,
                          mu_buf, 0, a_mod_buf)
                    : encode_ab_concurrent_gpu(
                          ctx, cb,
                          eff_N, K, g.n_pad, g.k_pad, s,
                          eff_B.buf, eff_B.byte_offset, eff_layout.b_vec_stride, eff_layout.b_elem_stride,
                          nu_buf, 0, b_mod_buf,
                          eff_M, K, g.panel_rows_pad, g.k_pad,
                          eff_A.buf, eff_A.byte_offset, eff_layout.a_vec_stride, eff_layout.a_elem_stride,
                          mu_buf, 0, a_mod_buf)))) &&
            encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, a_mod_buf, b_mod_buf,
                                 w.c_rem, ctx->buf_moduli, gp) &&
            (use_fast_crt
                ? encode_crt_fast_gpu(ctx, cb, w, C.buf, C.byte_offset, p, actual_crt, crt_params,
                                      nil, nu_buf, mu_buf)
                : encode_crt_epilogue_gpu(ctx, cb, w, C.buf, C.byte_offset, p,
                                          actual_crt, crt_params, ep, nil, nu_buf, mu_buf,
                                          &crt_nf_tracked));
        if (!encoded_ok) {
            delete job;
            return -3;
        }

        job->ctx = ctx;
        job->cb = cb;
        job->buf_a = A.buf;
        job->buf_b = B.buf;
        job->buf_c = C.buf;
        job->start_ns = start;
        job->submit_ns = ozaki_mtl_now_ns();
        job->rows = M;
        job->rows_pad = ozaki_mtl_round_up_i(M, g.tile_m);
        job->gpu_encode = gpu_encode;
        job->gpu_crt = true;
        job->crt_nf_tracked = crt_nf_tracked;

        init_gemm_info(&job->info);
        job->info.actual_backend = OZAKI_BACKEND_METAL;
        job->info.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        job->info.actual_s = s;
        job->info.profile.stage_counters_available = ctx->stage_counters_available;
        job->info.profile.effective_k_block = g.k_block;
        job->info.profile.k_block_count = 1 + (g.k_pad - 1) / g.k_block;
        job->info.profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        job->info.profile.actual_encode_backend = ro.prof_opt.encode_backend;
        job->info.profile.actual_crt_backend = OZAKI_METAL_GPU;
        job->info.profile.actual_crt_mode = actual_crt;
        job->info.profile.panel_rows = M;
        job->info.profile.panel_count = g.panel_count;
        job->info.profile.slot_count = g.slot_count;
        job->info.profile.tile_m = g.tile_m;
        job->info.profile.tile_n = g.tile_n;
        job->info.profile.tile_simdgroups = g.tile_nsg;
        job->info.profile.workspace_bytes = workspace;
        job->info.profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        const uint64_t tiles = (uint64_t)(g.panel_rows_pad / g.tile_m);
        const uint64_t b_bytes = (uint64_t)s * (uint64_t)g.n_pad * (uint64_t)g.k_pad;
        job->info.profile.b_read_bytes_estimate =
            (tiles > 0 && b_bytes > UINT64_MAX / tiles) ? UINT64_MAX : (b_bytes * tiles);

        ctx->async_in_flight = true;
        [cb commit];
#ifdef OZAKI_PHASE56_ABLATIONS
        if (reuse_a || reuse_b) ++lu_l21_reuse_count;
#endif
        *out_job = job;
    }
    return 0;
}

int ozaki_metal_async_gemm_submit(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    bool c_known_finite) {
    if (!ctx) {
        if (out_job) *out_job = nullptr;
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return async_gemm_submit_locked(ctx, order, trans_a, trans_b, M, N, K,
                                    alpha, A, B, beta, C, options, out_job, nullptr, false,
                                    c_known_finite);
}

int ozaki_metal_async_gemm_submit_single_cb(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    bool c_known_finite) {
    if (!ctx) {
        if (out_job) *out_job = nullptr;
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return async_gemm_submit_locked(ctx, order, trans_a, trans_b, M, N, K,
                                    alpha, A, B, beta, C, options, out_job, nullptr, true,
                                    c_known_finite);
}

int OzakiMetalL21Lease::submit_right(
    int m, int n, int k, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_metal_buf_view C, const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    bool c_known_finite) {
    if (!lock_.owns_lock()) {
        return ozaki_metal_async_gemm_submit(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k,
            -1.0, A, B, 1.0, C, options, out_job, c_known_finite);
    }
    std::unique_lock<std::mutex> lock(std::move(lock_));
    return async_gemm_submit_locked(
        ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k,
        -1.0, A, B, 1.0, C, options, out_job, &encoding_, false, c_known_finite);
}

int OzakiMetalL21Lease::submit_right_single_cb(
    int m, int n, int k, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_metal_buf_view C, const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    bool c_known_finite) {
    if (!lock_.owns_lock()) {
        return ozaki_metal_async_gemm_submit_single_cb(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k,
            -1.0, A, B, 1.0, C, options, out_job, c_known_finite);
    }
    std::unique_lock<std::mutex> lock(std::move(lock_));
    return async_gemm_submit_locked(
        ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k,
        -1.0, A, B, 1.0, C, options, out_job, &encoding_, true, c_known_finite);
}

int ozaki_metal_async_gemm_wait_ex(
    ozaki_metal_async_job *job,
    ozaki_metal_gemm_info_t *out_info,
    bool *out_c_nonfinite) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    init_gemm_info(out_info);
    if (!job) return -1;

    if (!job->cb) {
        if (out_c_nonfinite) *out_c_nonfinite = job->sync_c_nonfinite;
        if (out_info) {
            copy_gemm_info_preserve_events(out_info, job->info);
            if (out_info->profile.event_count > job->captured_events.size()) {
                out_info->profile.event_count = job->captured_events.size();
            }
            if (out_info->profile.events && out_info->profile.event_capacity > 0) {
                const size_t ncopy = std::min(job->captured_events.size(),
                                              out_info->profile.event_capacity);
                if (ncopy > 0) {
                    memcpy(out_info->profile.events, job->captured_events.data(),
                           ncopy * sizeof(ozaki_metal_stage_event_t));
                }
            }
        }
        delete job;
        return 0;
    }

    int rc = 0;
    @autoreleasepool {
        [job->cb waitUntilCompleted];
        const bool cb_ok = (job->cb.status == MTLCommandBufferStatusCompleted);
        bool ok = cb_ok;
        rc = ok ? 0 : -3;

        const double gpu_start = job->cb.GPUStartTime;
        const double gpu_end = job->cb.GPUEndTime;
        const bool has_gpu = cb_ok && gpu_start > 0.0 && gpu_end > gpu_start;

        bool fell_back_cpu = false;
        bool job_c_nonfinite = true;
        {
            std::lock_guard<std::mutex> lock(job->ctx->mutex);
            if (cb_ok && job->has_deferred_scale) {
                auto &w = job->ctx->panels[0];
                const bool from_a = job->deferred_reuse_b_from_a_slot;
                id<MTLBuffer> a_mod_buf = from_a ? job->ctx->buf_B_mod : w.a_mod;
                id<MTLBuffer> b_mod_buf = from_a ? w.a_mod : job->ctx->buf_B_mod;
                id<MTLBuffer> mu_buf    = from_a ? job->ctx->buf_nu : job->ctx->buf_mu;
                id<MTLBuffer> nu_buf    = from_a ? job->ctx->buf_mu : job->ctx->buf_nu;
                auto *mu = static_cast<int32_t *>(mu_buf.contents);
                auto *nu = static_cast<int32_t *>(nu_buf.contents);
                int32_t dummy_nu = 0;
                ozaki_metal_scaling_stats sc_stats = {};
                const int res_rc = ozaki_metal_resolve_fast_shifts_cb(
                    job->ctx->scaling, job->scale_plan,
                    job->eff_a_view, job->eff_b_view,
                    mu, job->deferred_reuse_b ? &dummy_nu : nu, &sc_stats);
                job->info.profile.fast_host_vectors = sc_stats.fast_host_vectors;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    job->ctx->last_gemm_pso_name.clear();
                    if (job->is_auto) {
                        if (!explicit_backend_available(job->cpu_fallback_backend)) {
                            rc = -1;
                            ok = false;
                        } else {
                            const int cpu_rc = run_cpu_dgemm_backend(
                                job->cpu_fallback_backend,
                                job->orig_order, job->orig_trans_a, job->orig_trans_b,
                                job->orig_M, job->orig_N, job->orig_K,
                                job->orig_alpha, job->orig_A_host, job->orig_lda,
                                job->orig_B_host, job->orig_ldb,
                                job->orig_beta, job->orig_C_host, job->orig_ldc);
                            if (cpu_rc != 0) {
                                rc = cpu_rc;
                                ok = false;
                            } else {
                                fell_back_cpu = true;
                                init_gemm_info(&job->info);
                                job->info.actual_backend = job->cpu_fallback_backend;
                                job->info.precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
                                job->info.actual_s = 0;
                                job->info.fell_back_nonfinite = 1;
                                rc = 0;
                                ok = true;
                            }
                        }
                    } else {
                        rc = OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        ok = false;
                    }
                } else if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    job->ctx->last_gemm_pso_name.clear();
                    rc = res_rc;
                    ok = false;
                } else if (res_rc == OZAKI_METAL_SCALING_AMBIGUOUS) {
                    /* C is 100% untouched; mu/nu are now resolved on CPU — replay unguarded CB2. */
                    id<MTLCommandBuffer> cb2 = [job->ctx->queue commandBuffer];
                    const PanelSlice p = {0, 0, 0, job->eff_M, job->eff_m_pad};
                    reset_crt_out_nf(job->ctx);
                    bool cb2_nf_tracked = false;
                    const bool enc2_ok = cb2 &&
                        (job->deferred_reuse_b
                            ? encode_operand_gpu(
                                  job->ctx, cb2, true, job->eff_M, job->eff_K,
                                  job->eff_m_pad, job->eff_k_pad, job->eff_s,
                                  job->eff_a_view.buf, job->eff_a_view.byte_offset,
                                  job->eff_a_view.vec_stride, job->eff_a_view.elem_stride,
                                  mu_buf, 0, a_mod_buf)
                            : encode_ab_concurrent_gpu(
                                  job->ctx, cb2,
                                  job->eff_N, job->eff_K, job->eff_n_pad, job->eff_k_pad, job->eff_s,
                                  job->eff_b_view.buf, job->eff_b_view.byte_offset,
                                  job->eff_b_view.vec_stride, job->eff_b_view.elem_stride,
                                  nu_buf, 0, b_mod_buf,
                                  job->eff_M, job->eff_K, job->eff_m_pad, job->eff_k_pad,
                                  job->eff_a_view.buf, job->eff_a_view.byte_offset,
                                  job->eff_a_view.vec_stride, job->eff_a_view.elem_stride,
                                  mu_buf, 0, a_mod_buf)) &&
                        encode_safe_k_blocks(job->ctx, job->eff_tile, cb2, job->eff_s, job->eff_k_block,
                                             a_mod_buf, b_mod_buf, w.c_rem,
                                             job->ctx->buf_moduli, job->eff_gp) &&
                        (job->eff_use_fast_crt
                            ? encode_crt_fast_gpu(job->ctx, cb2, w, job->buf_c, job->eff_c_offset,
                                                  p, OZAKI_CRT_LIMB16, job->eff_crt_params,
                                                  nil, nu_buf, mu_buf)
                            : encode_crt_epilogue_gpu(job->ctx, cb2, w, job->buf_c, job->eff_c_offset,
                                                      p, OZAKI_CRT_LIMB16, job->eff_crt_params,
                                                      job->eff_ep, nil, nu_buf, mu_buf,
                                                      &cb2_nf_tracked));
                    if (!enc2_ok) {
                        rc = -3;
                        ok = false;
                    } else {
                        [cb2 commit];
                        [cb2 waitUntilCompleted];
                        if (cb2.status != MTLCommandBufferStatusCompleted) {
                            rc = -3;
                            ok = false;
                        } else {
                            job->crt_nf_tracked = cb2_nf_tracked;
                        }
                    }
                }
            }
            if (ok && !fell_back_cpu) {
                job_c_nonfinite = (!job->crt_nf_tracked) || read_crt_out_nf(job->ctx);
            }
            job->info.profile.workspace_reserved_bytes = reserved_workspace(job->ctx);
            job->ctx->async_in_flight = false;
        }
        if (out_c_nonfinite) *out_c_nonfinite = job_c_nonfinite;

        const uint64_t done_ns = ozaki_mtl_now_ns();
        const double submit_rel_ms = (double)(job->submit_ns - job->start_ns) * 1e-6;
        const double done_rel_ms = (double)(done_ns - job->start_ns) * 1e-6;
        const double gpu_start_rel_ms = gpu_start * 1000.0 - (double)job->start_ns * 1e-6;
        const double gpu_end_rel_ms = gpu_end * 1000.0 - (double)job->start_ns * 1e-6;
        const bool comparable = has_gpu &&
                                gpu_start_rel_ms >= submit_rel_ms - 0.025 &&
                                gpu_end_rel_ms <= done_rel_ms + 0.025;
        job->info.profile.native_total_ms = done_rel_ms;
        if (!fell_back_cpu) {
            job->info.profile.gpu_timestamps_available = has_gpu ? 1 : 0;
            job->info.profile.gpu_timeline_comparable = comparable ? 1 : 0;
            if (!job->gpu_encode && !job->gpu_crt) {
                job->info.profile.gemm_wall_ms = (double)(done_ns - job->submit_ns) * 1e-6;
                if (has_gpu) {
                    job->info.profile.gemm_gpu_ms = (gpu_end - gpu_start) * 1000.0;
                    job->info.profile.gemm_gpu_sum_ms = job->info.profile.gemm_gpu_ms;
                }
            }
        }

        if (ok && out_info) {
            if (fell_back_cpu) {
                copy_gemm_info_preserve_events(out_info, job->info);
            } else {
                const bool emit_event = (out_info->profile.events != nullptr &&
                                         out_info->profile.event_capacity >= 1);
                job->info.profile.event_count = 1;
                copy_gemm_info_preserve_events(out_info, job->info);
                if (emit_event) {
                    out_info->profile.events[0] = {
                        OZAKI_METAL_STAGE_GPU_PANEL,
                        has_gpu ? OZAKI_METAL_TIME_GPU_COMMAND_BUFFER : OZAKI_METAL_TIME_COMMAND_BUFFER_WALL,
                        0,
                        0,
                        0,
                        job->rows,
                        job->rows_pad,
                        has_gpu ? gpu_start_rel_ms : submit_rel_ms,
                        has_gpu ? gpu_end_rel_ms : done_rel_ms
                    };
                }
            }
        }

        job->cb = nil;
        job->buf_a = nil;
        job->buf_b = nil;
        job->buf_c = nil;
        job->scale_plan.status_flag = nil;
        job->eff_a_view.buf = nil;
        job->eff_b_view.buf = nil;
    }
    delete job;
    return rc;
}

int ozaki_metal_async_gemm_wait(
    ozaki_metal_async_job *job,
    ozaki_metal_gemm_info_t *out_info) {
    return ozaki_metal_async_gemm_wait_ex(job, out_info, nullptr);
}

int ozaki_metal_dgemm_blas_arena_sync(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx || !arena_ptr || arena_bytes == 0) return -1;
    @autoreleasepool {
        id<MTLBuffer> arena_buf = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, arena_ptr, arena_bytes);
        if (!arena_buf) return -1;
        const ozaki_metal_buf_view A = {arena_buf, a_byte_offset, lda};
        const ozaki_metal_buf_view B = {arena_buf, b_byte_offset, ldb};
        const ozaki_metal_buf_view C = {arena_buf, c_byte_offset, ldc};
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx, order, trans_a, trans_b, M, N, K, alpha, A, B, beta, C, options, out_info);
    }
}

int ozaki_metal_async_gemm_submit_arena(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job) {
    if (!out_job) return -1;
    *out_job = nullptr;
    if (!ctx || !arena_ptr || arena_bytes == 0) return -1;
    @autoreleasepool {
        id<MTLBuffer> arena_buf = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, arena_ptr, arena_bytes);
        if (!arena_buf) return -1;
        const ozaki_metal_buf_view A = {arena_buf, a_byte_offset, lda};
        const ozaki_metal_buf_view B = {arena_buf, b_byte_offset, ldb};
        const ozaki_metal_buf_view C = {arena_buf, c_byte_offset, ldc};
        return ozaki_metal_async_gemm_submit(
            ctx, order, trans_a, trans_b, M, N, K, alpha, A, B, beta, C, options, out_job);
    }
}

/* ============================================================================
 * Phase 5: Runtime Accessors, Direct MTLBuffer Entry, GPU Lower-Tri DSYRK,
 *          and Prepared-B DGEMM Reuse
 * ============================================================================ */

int ozaki_metal_supports_apple10(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->supports_apple10 : 0;
}

int ozaki_metal_get_zgemm_runtime(
    const ozaki_metal_ctx_t *ctx,
    ozaki_metal_zgemm_runtime_t *out) {
    if (!ctx || !out) return -1;
    const ActiveTile tile = select_gemm_tile(ctx, 0, 0);
    out->dev = ctx->dev;
    out->queue = ctx->queue;
    out->supports_apple10 = ctx->supports_apple10;
    out->int8_lowbit_exact_gt24 = ctx->int8_lowbit_exact_gt24;
    out->max_safe_k_block = ctx->max_safe_k_block;
    out->tile_m = tile.sm;
    out->tile_n = tile.sn;
    out->tile_sg = tile.nsg;
    out->pso_gemm_mod_u8 = tile.pso_mod_u8;
    out->pso_gemm_mod_u8_guarded = tile.pso_mod_u8_guarded;
    out->pso_gemm_mod_u8_aligned = tile.pso_mod_u8_aligned;
    out->pso_gemm_mod_u8_aligned_guarded = tile.pso_mod_u8_aligned_guarded;
    out->pso_gemm_mod_u8_aligned_accum = tile.pso_mod_u8_aligned_accum;
    out->pso_gemm_mod_u8_aligned_accum_guarded = tile.pso_mod_u8_aligned_accum_guarded;
    out->pso_gemm_raw_block = tile.pso_raw_block;
    out->pso_gemm_raw_block_aligned = tile.pso_raw_block_aligned;
    out->pso_reduce_i32 = ctx->pso_reduce_i32;
    out->lib_dir = ctx->shader_dir.c_str();
    return 0;
}

void *ozaki_metal_get_zgemm_state(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return nullptr;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return ctx->zgemm_state;
}

void ozaki_metal_set_zgemm_state(
    ozaki_metal_ctx_t *ctx,
    void *state,
    void (*destroy_fn)(void *),
    bool (*trim_fn)(void *, bool)) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->zgemm_state && ctx->zgemm_state != state && ctx->zgemm_state_destroy) {
        ctx->zgemm_state_destroy(ctx->zgemm_state);
    }
    ctx->zgemm_state = state;
    ctx->zgemm_state_destroy = destroy_fn;
    ctx->zgemm_state_trim = trim_fn;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
void *ozaki_metal_alloc_buffer_for_test(
    ozaki_metal_ctx_t *ctx, size_t bytes, int is_private, void **out_contents) {
    if (out_contents) *out_contents = nullptr;
    if (!ctx || !ctx->dev || bytes == 0 || bytes > ctx->dev.maxBufferLength) return nullptr;
    @autoreleasepool {
        const MTLResourceOptions opts = is_private
            ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [ctx->dev newBufferWithLength:bytes options:opts];
        if (!buf) return nullptr;
        if (out_contents && !is_private) {
            *out_contents = buf.contents;
        }
        return (void *)CFBridgingRetain(buf);
    }
}
#endif

#ifdef OZAKI_ENABLE_TEST_HOOKS
void ozaki_metal_release_buffer_for_test(void *mtl_buf) {
    if (!mtl_buf) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (id<MTLBuffer>)CFBridgingRelease(mtl_buf);
        (void)buf;
    }
}
#endif

static bool bridge_mtl_buffer(void *raw, id<MTLBuffer> __strong &out_buf) {
    out_buf = nil;
    if (!raw) return true;
    id obj = (__bridge id)raw;
    if (![obj conformsToProtocol:@protocol(MTLBuffer)]) {
        return false;
    }
    out_buf = (id<MTLBuffer>)obj;
    return true;
}

int ozaki_metal_dgemm_mtl_buffers(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha,
    void *mtl_buf_a, size_t off_a, int lda,
    void *mtl_buf_b, size_t off_b, int ldb,
    double beta,
    void *mtl_buf_c, size_t off_c, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, {nil, off_a, lda}, {nil, off_b, ldb}, beta, {nil, off_c, ldc},
            options, out_info);
    }

    @autoreleasepool {
        id<MTLBuffer> buf_c = nil;
        if (!bridge_mtl_buffer(mtl_buf_c, buf_c)) return -1;
        id<MTLBuffer> buf_a = nil;
        id<MTLBuffer> buf_b = nil;
        if (alpha != 0.0 && K > 0) {
            if (!bridge_mtl_buffer(mtl_buf_a, buf_a) ||
                !bridge_mtl_buffer(mtl_buf_b, buf_b)) {
                return -1;
            }
        }
        const ozaki_metal_buf_view view_a = {buf_a, off_a, lda};
        const ozaki_metal_buf_view view_b = {buf_b, off_b, ldb};
        const ozaki_metal_buf_view view_c = {buf_c, off_c, ldc};
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, view_a, view_b, beta, view_c, options, out_info);
    }
}

static bool validate_batched_mtl_buf(
    const ozaki_metal_ctx_t *ctx, void *raw_buf, size_t base_off, int64_t stride,
    size_t mat_span, int batch_count, id<MTLBuffer> __strong &out_buf,
    std::vector<uintptr_t> &out_addrs) {
    out_buf = nil;
    if (!ctx || !ctx->dev || !bridge_mtl_buffer(raw_buf, out_buf)) return false;
    if (out_buf.device != ctx->dev ||
        out_buf.storageMode != MTLStorageModeShared ||
        !out_buf.contents ||
        (base_off & (sizeof(double) - 1u)) != 0u) {
        return false;
    }
    const size_t buf_len = (size_t)out_buf.length;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(out_buf.contents);
    out_addrs.resize((size_t)batch_count);
    for (int b = 0; b < batch_count; ++b) {
        const __int128 off = (__int128)base_off + (__int128)b * (__int128)stride * (__int128)sizeof(double);
        if (off < 0 || off + (__int128)mat_span > (__int128)buf_len) {
            return false;
        }
        out_addrs[(size_t)b] = base_addr + (uintptr_t)off;
    }
    return true;
}

int ozaki_metal_dgemm_strided_batched_mtl_buffers(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha,
    void *mtl_buf_a, size_t off_a, int lda, int64_t stride_a,
    void *mtl_buf_b, size_t off_b, int ldb, int64_t stride_b,
    double beta,
    void *mtl_buf_c, size_t off_c, int ldc, int64_t stride_c,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx || batch_count < 0) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx);

    if (!explicit_backend_available(ro.requested_backend)) return -1;
    if (batch_count == 0 || M == 0 || N == 0) {
        ctx->last_gemm_pso_name.clear();
        if (out_info) {
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    const bool ab_active = (alpha != 0.0 && K > 0);
    size_t c_span = 0, a_span = 0, b_span = 0;
    if (!matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span)) {
        return -1;
    }
    if (ab_active &&
        (!matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span) ||
         !matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span))) {
        return -1;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_c = nil, buf_a = nil, buf_b = nil;
        std::vector<uintptr_t> c_addrs, a_addrs, b_addrs;
        std::vector<double *> c_ptrs;
        std::vector<const double *> a_ptrs, b_ptrs;
        try {
            if (!validate_batched_mtl_buf(ctx, mtl_buf_c, off_c, stride_c, c_span, batch_count, buf_c, c_addrs)) {
                return -1;
            }
            c_ptrs.resize((size_t)batch_count);
            for (int b = 0; b < batch_count; ++b) c_ptrs[(size_t)b] = reinterpret_cast<double *>(c_addrs[(size_t)b]);
            if (ab_active) {
                if (!validate_batched_mtl_buf(ctx, mtl_buf_a, off_a, stride_a, a_span, batch_count, buf_a, a_addrs) ||
                    !validate_batched_mtl_buf(ctx, mtl_buf_b, off_b, stride_b, b_span, batch_count, buf_b, b_addrs)) {
                    return -1;
                }
                a_ptrs.resize((size_t)batch_count);
                b_ptrs.resize((size_t)batch_count);
                for (int b = 0; b < batch_count; ++b) {
                    a_ptrs[(size_t)b] = reinterpret_cast<const double *>(a_addrs[(size_t)b]);
                    b_ptrs[(size_t)b] = reinterpret_cast<const double *>(b_addrs[(size_t)b]);
                }
            }
        } catch (...) {
            return -2;
        }

        const StridedBatchHint hint = {
            true,
            ab_active ? a_ptrs[0] : nullptr, stride_a,
            ab_active ? b_ptrs[0] : nullptr, stride_b,
            c_ptrs[0], stride_c,
            (ab_active && stride_a >= 0) ? buf_a : nil, off_a,
            (ab_active && stride_b >= 0) ? buf_b : nil, off_b,
            (stride_c >= 0) ? buf_c : nil, off_c
        };
        return run_dgemm_batch_ptrs_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, a_ptrs, lda, b_ptrs, ldb, beta, c_ptrs, ldc,
            layout, ro, hint, out_info);
    }
}

static void scale_lower_strided_host(
    int N, double beta, double *C, uint32_t row_stride, uint32_t col_stride) {
    if (beta == 1.0) return;
    const bool col_major = (col_stride > row_stride);
    if (beta == 0.0) {
        if (col_major) {
            for (int col = 0; col < N; ++col) {
                const size_t col_off = (size_t)col * (size_t)col_stride;
                for (int row = col; row < N; ++row) {
                    C[(size_t)row * (size_t)row_stride + col_off] = 0.0;
                }
            }
        } else {
            for (int row = 0; row < N; ++row) {
                const size_t row_off = (size_t)row * (size_t)row_stride;
                for (int col = 0; col <= row; ++col) {
                    C[row_off + (size_t)col * (size_t)col_stride] = 0.0;
                }
            }
        }
        return;
    }
    if (col_major) {
        for (int col = 0; col < N; ++col) {
            const size_t col_off = (size_t)col * (size_t)col_stride;
            for (int row = col; row < N; ++row) {
                const size_t idx = (size_t)row * (size_t)row_stride + col_off;
                C[idx] = beta * C[idx];
            }
        }
    } else {
        for (int row = 0; row < N; ++row) {
            const size_t row_off = (size_t)row * (size_t)row_stride;
            for (int col = 0; col <= row; ++col) {
                const size_t idx = row_off + (size_t)col * (size_t)col_stride;
                C[idx] = beta * C[idx];
            }
        }
    }
}

#ifdef OZAKI_PHASE56_ABLATIONS
static thread_local uint64_t chol_l21_reuse_count = 0;

#ifdef OZAKI_ENABLE_TEST_HOOKS
uint64_t ozaki_metal_chol_l21_reuse_count_for_test(void) {
    return chol_l21_reuse_count;
}
#endif
#endif

static int dsyrk_buffers_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans,
    int N, int K,
    double alpha, ozaki_metal_buf_view A,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    const OzakiMetalL21Encoding *l21_encoding,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);

    const ozaki_transpose_t trans_b =
        (trans == OZAKI_NO_TRANS) ? OZAKI_TRANS : OZAKI_NO_TRANS;
    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans, trans_b, N, N, K, A.ld, A.ld, C.ld, layout) ||
        !resolve_gemm_options(options, ro) || ro.requested_backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return -1;
    }

    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();

    if (N == 0) {
        if (out_c_nonfinite) *out_c_nonfinite = false;
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span = 0;
    void *c_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, C, layout.c_phys_outer, layout.c_phys_inner, c_span, c_raw_ptr)) {
        return -1;
    }
    double *C_host = static_cast<double *>(c_raw_ptr);

    if (alpha == 0.0 || K == 0) {
        if (!std::isfinite(alpha) || !std::isfinite(beta) ||
            (beta != 0.0 && !c_known_finite &&
             !all_finite_lower_strided(N, C_host, layout.c_row_stride, layout.c_col_stride))) {
            return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
        }
        scale_lower_strided_host(N, beta, C_host, layout.c_row_stride, layout.c_col_stride);
        if (out_c_nonfinite && (beta == 0.0 || (beta == 1.0 && c_known_finite))) {
            *out_c_nonfinite = false;
        }
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t a_span = 0;
    void *a_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, A, layout.a_phys_outer, layout.a_phys_inner, a_span, a_raw_ptr)) {
        return -1;
    }
    const double *A_host = static_cast<const double *>(a_raw_ptr);

    if (matrices_overlap_strided(C_host, layout.c_phys_outer, layout.c_phys_inner, C.ld, c_span,
                                 A_host, layout.a_phys_outer, layout.a_phys_inner, A.ld, a_span)) {
        return -1;
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
    }

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) return -1;

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) return -1;

    const int s = table.s;
    const ActiveTile tile = select_gemm_tile(ctx, N, N);
    const int tile_lcm = std::lcm(tile.sm, tile.sn);
    const int n_pad = ozaki_mtl_round_up_i(N, tile_lcm);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int k_block = resolve_safe_k_block(ctx, ro.prof_opt.k_block_size);
    if (n_pad <= 0 || k_pad <= 0 ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);
    const ozaki_crt_mode_t actual_crt = select_crt_mode(&table, ro.crt_mode, gpu_crt);
    const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));
    const bool need_c_check = (beta_kind != 0) && !c_known_finite;
    /* For ColMajor lower-triangular DSYRK on GPU, transpose C to RowMajor upper-triangular
     * (c_row_stride = C.ld, c_col_stride = 1) so CRT hits coalesced const_vec4_epilogue_upper
     * and check_finite_lower scans contiguous columns! */
    const bool use_upper = (order == OZAKI_COL_MAJOR && gpu_crt);

    ozaki_mtl_gemm_params_t gp = {N, N, n_pad, n_pad, k_pad, 0, 0, 0, 0, 0};
    gp.swizzle_log2 = resolve_effective_swizzle(
        ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, N, N, tile.sm, tile.sn);

    ozaki_mtl_crt_params_t crt_params = {};
    if (gpu_crt) {
        ozaki_mtl_fill_crt_params(&table, N, N, &crt_params);
    }
    ozaki_mtl_crt_epilogue_t ep = {};
    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta,
                      use_upper ? (uint32_t)C.ld : layout.c_row_stride,
                      use_upper ? 1u : layout.c_col_stride, ep);

    uint64_t workspace = 0;
    bool scaled_gpu = false;
    ozaki_metal_scaling_stats scaling_stats = {};

    @autoreleasepool {
        auto &w = ctx->panels[0];
        const bool guarded_fast =
            want_gpu_scale && ro.scale_mode == OZAKI_SCALE_FAST &&
            gpu_encode && gpu_crt && actual_crt == OZAKI_CRT_LIMB16 &&
            (use_upper ? (tile.pso_mod_u8_syrk_upper_guarded != nil)
                       : (tile.pso_mod_u8_syrk_lower_guarded != nil)) &&
            (use_upper ? (ctx->pso_crt_limb16_epilogue_upper_guarded != nil)
                       : (ctx->pso_crt_limb16_epilogue_lower_guarded != nil)) &&
            (!need_c_check || ctx->pso_check_finite_lower != nil);
        const bool use_l21 = guarded_fast &&
            l21_encoding_matches(l21_encoding, A, layout, N, K, n_pad, k_pad, s, tile, k_block);
        const bool l21_in_b = use_l21 && l21_encoding->in_b_slot &&
            ctx->buf_B_mod && ctx->buf_B_mod.length >= (size_t)s * (size_t)n_pad * (size_t)k_pad &&
            ctx->buf_nu && ctx->buf_nu.length >= (size_t)N * sizeof(int32_t);
        const bool use_l21_eff = use_l21 && (!l21_encoding->in_b_slot || l21_in_b);

        if ((!l21_in_b && !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {N}, workspace)) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
            (!l21_in_b && !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, n_pad, k_pad}, workspace)) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, N, N}, workspace)) {
            return -2;
        }
        set_moduli(ctx->buf_moduli, s, table.m);

        bool single_cb_done = false;
        bool finiteness_c_verified = !need_c_check;

        if (use_l21_eff || (guarded_fast && ctx->pso_encode_direct_vec4_guarded &&
                            ctx->pso_encode_trans_vec4_128_guarded && ensure_dummy_scale_bufs(ctx))) {
            const ozaki_metal_strided_view a_view = {
                A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride
            };
            const ozaki_metal_strided_view dummy_b_view = {
                ctx->buf_dummy_zero_f64, 0, 0u, 0u
            };
            ozaki_metal_fast_scale_plan scale_plan = {};
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return -3;

            int enc_scale_rc = OZAKI_METAL_SCALING_OK;
            if (use_l21_eff) {
                /* RP completed before this reset. RR checks its own active
                 * C in full before either guarded kernel can run (unless c_known_finite). */
                scale_plan.status_flag = l21_encoding->status;
                *static_cast<uint32_t *>(scale_plan.status_flag.contents) = 0u;
            } else {
                enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                    ctx->scaling, cb, N, 1, K, a_view, dummy_b_view, nullptr, &table,
                    ctx->buf_mu, ctx->buf_dummy_nu, &scale_plan);
            }
            if (enc_scale_rc == OZAKI_METAL_SCALING_OK) {
                reset_crt_out_nf(ctx);
                bool crt_nf_tracked = false;
                id<MTLBuffer> status = scale_plan.status_flag;
                id<MTLBuffer> sym_mod = l21_in_b ? ctx->buf_B_mod : w.a_mod;
                id<MTLBuffer> sym_mu  = l21_in_b ? ctx->buf_nu    : ctx->buf_mu;
                const bool ok =
                    (!need_c_check || encode_check_finite_matrix_gpu(
                         ctx, cb, C.buf, C.byte_offset, N, N, use_upper ? 2u : 1u, ep, status)) &&
                    (use_l21_eff || encode_operand_gpu(
                         ctx, cb, true, N, K, n_pad, k_pad, s,
                         A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride,
                         ctx->buf_mu, 0, w.a_mod, status)) &&
                    encode_safe_k_blocks_syrk_tri(
                        ctx, tile, cb, s, k_block, sym_mod, sym_mod,
                        w.c_rem, ctx->buf_moduli, gp, use_upper, status) &&
                    (use_upper
                        ? encode_crt_epilogue_upper_gpu(
                              ctx, cb, w, C.buf, C.byte_offset, actual_crt, crt_params, ep,
                              sym_mu, sym_mu, status, &crt_nf_tracked)
                        : encode_crt_epilogue_lower_gpu(
                              ctx, cb, w, C.buf, C.byte_offset, actual_crt, crt_params, ep,
                              sym_mu, sym_mu, status, &crt_nf_tracked));
                if (!ok) return -3;

                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -3;

                int res_rc = OZAKI_METAL_SCALING_OK;
                if (use_l21_eff) {
#ifdef OZAKI_PHASE56_ABLATIONS
                    ++chol_l21_reuse_count;
#endif
                    if (*static_cast<const uint32_t *>(status.contents) != 0u) {
                        res_rc = OZAKI_METAL_SCALING_NONFINITE;
                    }
                } else {
                    auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
                    int32_t dummy_nu_host = 0;
                    res_rc = ozaki_metal_resolve_fast_shifts_cb(
                        ctx->scaling, scale_plan, a_view, dummy_b_view,
                        mu, &dummy_nu_host, &scaling_stats);
                    workspace += scaling_stats.active_bytes;
                }
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    ctx->last_gemm_pso_name.clear();
                    return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                }
                if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    ctx->last_gemm_pso_name.clear();
                    return res_rc;
                }
                scaled_gpu = true;
                finiteness_c_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    single_cb_done = true;
                    if (out_c_nonfinite) {
                        *out_c_nonfinite = (!crt_nf_tracked) || read_crt_out_nf(ctx);
                    }
                }
            } else if (enc_scale_rc != OZAKI_METAL_SCALING_FALLBACK) {
                return -3;
            }
        }

        if (!single_cb_done) {
            if (l21_in_b) {
                if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {N}, workspace) ||
                    !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, n_pad, k_pad}, workspace)) {
                    return -2;
                }
            }
            auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
            bool same_shifts = true;
            if (!scaled_gpu) {
                if (!finiteness_c_verified) {
                    if (!all_finite_lower_strided(N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                        return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                    }
                    finiteness_c_verified = true;
                }
                if (ro.scale_mode == OZAKI_SCALE_ACCU) {
                    if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace)) {
                        return -2;
                    }
                    auto *nu = static_cast<int32_t *>(ctx->buf_nu.contents);
                    if (want_gpu_scale) {
                        const ozaki_metal_strided_view a_view = {
                            A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride
                        };
                        const int rc = ozaki_metal_gpu_shifts_strided(
                            ctx->scaling, ctx->queue, tile.pso_raw_block,
                            tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                            N, N, K, a_view, a_view, nullptr,
                            &table, OZAKI_SCALE_ACCU, mu, nu, &scaling_stats);
                        workspace += scaling_stats.active_bytes;
                        if (rc == OZAKI_METAL_SCALING_NONFINITE) return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                        if (rc == OZAKI_METAL_SCALING_OK) scaled_gpu = true;
                    }
                    if (!scaled_gpu) {
                        if (!all_finite_strided(N, K, A_host, layout.a_vec_stride, layout.a_elem_stride)) {
                            return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        }
                        const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(N, N, K, OZAKI_SCALE_ACCU);
                        if (scale_bytes > UINT64_MAX - workspace) return -2;
                        workspace += scale_bytes;
                        const int rc = ozaki_compute_shifts_strided_finite(
                            N, N, K,
                            A_host, layout.a_vec_stride, layout.a_elem_stride,
                            A_host, layout.a_elem_stride, layout.a_vec_stride,
                            &table, OZAKI_SCALE_ACCU, mu, nu);
                        if (rc != 0) return rc;
                    }
                    same_shifts = (memcmp(mu, nu, (size_t)N * sizeof(int32_t)) == 0);
                } else {
                    if (want_gpu_scale && ensure_dummy_scale_bufs(ctx)) {
                        const ozaki_metal_strided_view a_view = {
                            A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride
                        };
                        const ozaki_metal_strided_view dummy_b_view = {
                            ctx->buf_dummy_zero_f64, 0, 0u, 0u
                        };
                        int32_t dummy_nu_host = 0;
                        const int rc = ozaki_metal_gpu_shifts_strided(
                            ctx->scaling, ctx->queue, tile.pso_raw_block,
                            tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                            N, 1, K, a_view, dummy_b_view, nullptr,
                            &table, OZAKI_SCALE_FAST, mu, &dummy_nu_host, &scaling_stats);
                        workspace += scaling_stats.active_bytes;
                        if (rc == OZAKI_METAL_SCALING_NONFINITE) return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                        if (rc == OZAKI_METAL_SCALING_OK) scaled_gpu = true;
                    }
                    if (!scaled_gpu) {
                        if (!all_finite_strided(N, K, A_host, layout.a_vec_stride, layout.a_elem_stride)) {
                            return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        }
                        const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(N, 1, K, OZAKI_SCALE_FAST);
                        if (scale_bytes > UINT64_MAX - workspace) return -2;
                        workspace += scale_bytes;
                        const double zero_val = 0.0;
                        int32_t dummy_nu_host = 0;
                        const int rc = ozaki_compute_shifts_strided_finite(
                            N, 1, K,
                            A_host, layout.a_vec_stride, layout.a_elem_stride,
                            &zero_val, 0, 0,
                            &table, OZAKI_SCALE_FAST, mu, &dummy_nu_host);
                        if (rc != 0) return rc;
                    }
                    same_shifts = true;
                }
            }

            id<MTLBuffer> b_mod_buf = w.a_mod;
            id<MTLBuffer> nu_buf = ctx->buf_mu;
            const int32_t *nu_host = mu;
            if (!same_shifts) {
                if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, n_pad, k_pad}, workspace)) {
                    return -2;
                }
                b_mod_buf = ctx->buf_B_mod;
                nu_buf = ctx->buf_nu;
                nu_host = static_cast<const int32_t *>(ctx->buf_nu.contents);
            }

            if (!gpu_encode) {
                encode_cpu_padded(N, K, n_pad, k_pad, layout.a_vec_stride, layout.a_elem_stride,
                                  A_host, mu, &table, static_cast<int8_t *>(w.a_mod.contents));
                if (!same_shifts) {
                    encode_cpu_padded(N, K, n_pad, k_pad, layout.a_vec_stride, layout.a_elem_stride,
                                      A_host, nu_host, &table, static_cast<int8_t *>(ctx->buf_B_mod.contents));
                }
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return -3;
            reset_crt_out_nf(ctx);
            bool crt_nf_tracked = false;
            const bool enc_ok =
                (!gpu_encode ||
                 (encode_operand_gpu(
                      ctx, cb, true, N, K, n_pad, k_pad, s,
                      A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride,
                      ctx->buf_mu, 0, w.a_mod) &&
                  (same_shifts ||
                   encode_operand_gpu(
                       ctx, cb, false, N, K, n_pad, k_pad, s,
                       A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride,
                       ctx->buf_nu, 0, ctx->buf_B_mod)))) &&
                encode_safe_k_blocks_syrk_tri(
                    ctx, tile, cb, s, k_block, w.a_mod, b_mod_buf,
                    w.c_rem, ctx->buf_moduli, gp, use_upper) &&
                (!gpu_crt ||
                 (use_upper
                     ? encode_crt_epilogue_upper_gpu(
                           ctx, cb, w, C.buf, C.byte_offset, actual_crt, crt_params, ep,
                           ctx->buf_mu, nu_buf, nil, &crt_nf_tracked)
                     : encode_crt_epilogue_lower_gpu(
                           ctx, cb, w, C.buf, C.byte_offset, actual_crt, crt_params, ep,
                           ctx->buf_mu, nu_buf, nil, &crt_nf_tracked)));
            if (!enc_ok) return -3;

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;

            if (!gpu_crt) {
                const auto *rem = static_cast<const uint8_t *>(w.c_rem.contents);
                if (!apply_df32_epilogue_panel(
                        N, N, rem, mu, nu_host, &table, alpha_dec, alpha, beta,
                        C_host, 0, layout.c_row_stride, layout.c_col_stride, true)) {
                    return -3;
                }
            } else if (out_c_nonfinite) {
                *out_c_nonfinite = (!crt_nf_tracked) || read_crt_out_nf(ctx);
            }
        }
    }

    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
        out_info->profile.stage_counters_available = ctx->stage_counters_available;
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
        out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
        out_info->profile.actual_crt_backend = gpu_crt ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_crt_mode = actual_crt;
        out_info->profile.panel_rows = N;
        out_info->profile.panel_count = 1;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = tile.sm;
        out_info->profile.tile_n = tile.sn;
        out_info->profile.tile_simdgroups = tile.nsg;
        out_info->profile.workspace_bytes = workspace;
        out_info->profile.workspace_reserved_bytes = reserved_workspace(ctx);
        out_info->profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
    }
    return 0;
}

int ozaki_metal_dsyrk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans,
    int N, int K,
    double alpha, ozaki_metal_buf_view A,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    if (!ctx) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        init_gemm_info(out_info);
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return dsyrk_buffers_locked(ctx, order, trans, N, K, alpha, A, beta, C,
                                options, out_info, nullptr, c_known_finite, out_c_nonfinite);
}

int OzakiMetalL21Lease::update_rr(
    int r, int k, ozaki_metal_buf_view A, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    bool c_known_finite, bool *out_c_nonfinite) {
    if (!lock_.owns_lock()) {
        return ozaki_metal_dsyrk_buffers_sync(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, r, k,
            -1.0, A, 1.0, C, options, nullptr, c_known_finite, out_c_nonfinite);
    }
    std::unique_lock<std::mutex> lock(std::move(lock_));
    return dsyrk_buffers_locked(ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, r, k,
                                -1.0, A, 1.0, C, options, nullptr, &encoding_,
                                c_known_finite, out_c_nonfinite);
}

#if defined(OZAKI_PHASE56_ABLATIONS) && defined(OZAKI_ENABLE_TEST_HOOKS)
int ozaki_metal_lu_l21_pair_for_test(
    ozaki_metal_ctx_t *ctx, void *buffer, int m, int strip_n, int right_n, int k, int ld,
    const size_t offsets[6], const ozaki_metal_gemm_options_t *options,
    int *strip_rc, int *submitted) {
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        const auto view = [&](int i) -> ozaki_metal_buf_view { return {buf, offsets[i], ld}; };
        OzakiMetalL21Lease l21(ctx);
        *strip_rc = l21.update_strip(OZAKI_NO_TRANS, m, strip_n, k,
                                     view(0), view(1), view(2), options, true);
        ozaki_metal_async_job *job = nullptr;
        const int rc = l21.submit_right(
            m, right_n, k, view(3), view(4), view(5), options, &job);
        /* On failure the contract leaves the handle null and C untouched.
         * Drain a live job even if a regression violates that contract. */
        *submitted = job != nullptr;
        const int wait_rc = job ? ozaki_metal_async_gemm_wait(job, nullptr) : 0;
        return rc != 0 ? rc : wait_rc;
    }
}

int ozaki_metal_chol_l21_pair_for_test(
    ozaki_metal_ctx_t *ctx, void *buffer, int r, int p, int k, int ld,
    size_t a_offset, size_t b_offset, size_t rp_offset, size_t rr_a_offset, size_t rr_offset,
    const ozaki_metal_gemm_options_t *options, int *rp_rc) {
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        OzakiMetalL21Lease l21(ctx);
        *rp_rc = l21.update_strip(OZAKI_TRANS, r, p, k, {buf, a_offset, ld}, {buf, b_offset, ld},
                               {buf, rp_offset, ld}, options, true);
        return l21.update_rr(r, k, {buf, rr_a_offset, ld}, {buf, rr_offset, ld}, options);
    }
}
#endif

struct ozaki_metal_prepared_b {
    ozaki_metal_ctx_t *ctx = nullptr;
    ozaki_order_t order = OZAKI_ROW_MAJOR;
    ozaki_transpose_t trans_b = OZAKI_NO_TRANS;
    int K = 0;
    int N = 0;
    int s = 0;
    int tile_m = 0;
    int tile_n = 0;
    int tile_nsg = 0;
    int n_pad = 0;
    int k_pad = 0;
    int b_phys_outer = 0;
    int b_phys_inner = 0;
    bool b_k_contig = false;
    ozaki_moduli_table_t table = {};
    id<MTLBuffer> buf_B_mod = nil;
    id<MTLBuffer> buf_nu = nil;
    std::vector<double> b_f64_tight;
};

int ozaki_metal_prepare_b_dgemm(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order,
    ozaki_transpose_t trans_b,
    int K, int N,
    const double *B, int ldb,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_prepared_b_t **out_pb) {
    if (!out_pb) return -1;
    *out_pb = nullptr;
    if (!ctx || K < 0 || N < 0) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    const int dummy_lda = (order == OZAKI_ROW_MAJOR) ? std::max(1, K) : 1;
    const int dummy_ldc = (order == OZAKI_ROW_MAJOR) ? std::max(1, N) : 1;
    if (!compute_blas_layout(order, OZAKI_NO_TRANS, trans_b, 1, N, K, dummy_lda, ldb, dummy_ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    if (ro.scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;

    ozaki_metal_prepared_b_t *pb = new (std::nothrow) ozaki_metal_prepared_b_t();
    if (!pb) return -2;

    const ActiveTile tile = select_gemm_tile(ctx, 0, N);
    pb->ctx = ctx;
    pb->order = order;
    pb->trans_b = trans_b;
    pb->K = K;
    pb->N = N;
    pb->s = table.s;
    pb->tile_m = tile.sm;
    pb->tile_n = tile.sn;
    pb->tile_nsg = tile.nsg;
    pb->b_phys_outer = layout.b_phys_outer;
    pb->b_phys_inner = layout.b_phys_inner;
    pb->b_k_contig = layout.b_k_contig;
    pb->table = table;

    if (K == 0 || N == 0) {
        *out_pb = pb;
        return 0;
    }

    size_t b_span_bytes = 0;
    if (!B || !matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        delete pb;
        return -1;
    }

    const int s = table.s;
    const int n_pad = ozaki_mtl_round_up_i(N, tile.sn);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    if (n_pad <= 0 || k_pad <= 0 || (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        delete pb;
        return -1;
    }
    pb->n_pad = n_pad;
    pb->k_pad = k_pad;

    size_t b_mod_bytes = 0;
    size_t nu_bytes = 0;
    size_t tight_elems = 0;
    if (!ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {s, n_pad, k_pad}, b_mod_bytes) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {N}, nu_bytes) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {layout.b_phys_outer, layout.b_phys_inner}, tight_elems)) {
        delete pb;
        return -2;
    }

    try {
        pb->b_f64_tight.resize(tight_elems);
    } catch (...) {
        delete pb;
        return -2;
    }
    pack_strided_to_tight(B, layout.b_phys_outer, layout.b_phys_inner, ldb, pb->b_f64_tight.data());
    const uint32_t b_tight_vec = layout.b_k_contig ? (uint32_t)K : 1u;
    const uint32_t b_tight_elem = layout.b_k_contig ? 1u : (uint32_t)N;

    @autoreleasepool {
        pb->buf_nu = [ctx->dev newBufferWithLength:std::max(nu_bytes, size_t{256})
                                           options:MTLResourceStorageModeShared];
        pb->buf_B_mod = [ctx->dev newBufferWithLength:std::max(b_mod_bytes, size_t{256})
                                              options:MTLResourceStorageModeShared];
        if (!pb->buf_nu || !pb->buf_B_mod) {
            pb->buf_nu = nil;
            pb->buf_B_mod = nil;
            delete pb;
            return -2;
        }

        auto *nu_ptr = static_cast<int32_t *>(pb->buf_nu.contents);
        const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
        const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) &&
                                    (ctx->scaling != nullptr);

        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> buf_B = nil;
        uint32_t b_gpu_vec = layout.b_vec_stride;
        uint32_t b_gpu_elem = layout.b_elem_stride;
        uint64_t unused_ws = 0;

        if (gpu_encode || want_gpu_scale) {
            nocopy_B = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, B, b_span_bytes);
            if (nocopy_B) {
                buf_B = nocopy_B;
            } else if (ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_f64, sizeof(double), {N, K}, unused_ws)) {
                buf_B = ctx->buf_B_f64;
                memcpy(buf_B.contents, pb->b_f64_tight.data(), tight_elems * sizeof(double));
                b_gpu_vec = b_tight_vec;
                b_gpu_elem = b_tight_elem;
            } else if (gpu_encode) {
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -2;
            }
        }

        bool scaled_gpu = false;
        if (want_gpu_scale && buf_B != nil && ensure_dummy_scale_bufs(ctx)) {
            const ozaki_metal_strided_view dummy_a_view = {ctx->buf_dummy_zero_f64, 0, 0u, 0u};
            const ozaki_metal_strided_view b_view = {buf_B, 0, b_gpu_vec, b_gpu_elem};
            int32_t dummy_mu = 0;
            ozaki_metal_scaling_stats stats = {};
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, tile.pso_raw_block,
                tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                1, N, K, dummy_a_view, b_view, nullptr,
                &table, OZAKI_SCALE_FAST, &dummy_mu, nu_ptr, &stats);
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -1;
            }
            if (rc == OZAKI_METAL_SCALING_ERROR) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return rc;
            }
            if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
            }
        }

        if (!scaled_gpu) {
            if (!all_finite(pb->b_f64_tight.data(), pb->b_f64_tight.size())) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -1;
            }
            const double zero_val = 0.0;
            int32_t dummy_mu = 0;
            const int rc = ozaki_compute_shifts_strided_finite(
                1, N, K,
                &zero_val, 0, 0,
                pb->b_f64_tight.data(), b_tight_elem, b_tight_vec,
                &table, OZAKI_SCALE_FAST, &dummy_mu, nu_ptr);
            if (rc != 0) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return rc;
            }
        }

        if (gpu_encode) {
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, unused_ws)) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -2;
            }
            set_moduli(ctx->buf_moduli, s, table.m);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb || !encode_operand_gpu(
                    ctx, cb, false, N, K, n_pad, k_pad, s,
                    buf_B, 0, b_gpu_vec, b_gpu_elem,
                    pb->buf_nu, 0, pb->buf_B_mod)) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -3;
            }
        } else {
            encode_cpu_padded(N, K, n_pad, k_pad, b_tight_vec, b_tight_elem,
                              pb->b_f64_tight.data(), nu_ptr, &table,
                              static_cast<int8_t *>(pb->buf_B_mod.contents));
        }

        buf_B = nil;
        nocopy_B = nil;
    }

    *out_pb = pb;
    return 0;
}

void ozaki_metal_prepared_b_destroy(ozaki_metal_prepared_b_t *pb) {
    if (!pb) return;
    @autoreleasepool {
        pb->buf_B_mod = nil;
        pb->buf_nu = nil;
        delete pb;
    }
}

static int run_metal_prepared_b_gpu_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, int lda, size_t a_span_bytes,
    const ozaki_metal_prepared_b_t *pb,
    double beta, double *C_host, int ldc, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info) {
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return -1;
    }

    const ozaki_moduli_table_t &table = pb->table;
    const int s = pb->s;
    GemmShape g = {};
    if (!init_shape(ctx, M, N, K, s, ro.prof_opt, g)) {
        return -1;
    }
    if (g.n_pad != pb->n_pad || g.k_pad != pb->k_pad) {
        return -1;
    }

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);
    const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
    const ozaki_crt_mode_t actual_crt = select_crt_mode(&table, ro.crt_mode, gpu_crt);
    const bool split_stages = (ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    ProfileRecorder rec(out_info ? &out_info->profile : nullptr, start_ns,
                        ro.prof_opt.collect_timeline, false);
    const PanelSlice all = {-1, -1, 0, M, 0};

    bool finiteness_a_verified = false;
    bool finiteness_c_verified = (beta_kind == 0);
    if (!want_gpu_scale) {
        if (!all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride)) {
            return kMetalBlasNonFinite;
        }
        if (beta_kind != 0 &&
            !all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
            return kMetalBlasNonFinite;
        }
        finiteness_a_verified = true;
        finiteness_c_verified = true;
    }
    rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start_ns);

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_c = 0;

    @autoreleasepool {
        id<MTLBuffer> nocopy_A = nil;
        id<MTLBuffer> nocopy_C = nil;

        const uint64_t alloc_start = rec.clock();
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace)) {
            return -2;
        }

        /* Bind C */
        id<MTLBuffer> buf_C = nil;
        uint32_t c_gpu_row = layout.c_row_stride;
        uint32_t c_gpu_col = layout.c_col_stride;
        bool has_full_c = false;
        bool c_staged_full = false;
        if (gpu_crt) {
            nocopy_C = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C_host, c_span_bytes);
            if (nocopy_C) {
                buf_C = nocopy_C;
                has_full_c = true;
            } else if (beta_kind != 0) {
                if (ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_C_f64, sizeof(double), {M, N}, workspace)) {
                    buf_C = ctx->buf_C_f64;
                    c_gpu_row = layout.c_row_major ? (uint32_t)N : 1u;
                    c_gpu_col = layout.c_row_major ? 1u : (uint32_t)M;
                    has_full_c = true;
                    c_staged_full = true;
                    packed_c = 1;
                }
            }
        } else if (beta_kind != 0 && want_gpu_scale) {
            nocopy_C = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C_host, c_span_bytes);
            if (nocopy_C) {
                buf_C = nocopy_C;
                has_full_c = true;
            }
        }

        const bool need_panel_c_f64 = gpu_crt && !has_full_c;
        if (need_panel_c_f64) packed_c = 1;

        for (int i = 0; i < g.slot_count; ++i) {
            auto &w = ctx->panels[i];
            if (!ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, g.panel_rows_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, g.panel_rows, N}, workspace) ||
                (need_panel_c_f64 &&
                 !ozaki_mtl_alloc_shared(ctx->dev, w.c_f64, sizeof(double), {g.panel_rows, N}, workspace))) {
                return -2;
            }
        }

        /* Bind A */
        id<MTLBuffer> buf_A = nil;
        uint32_t a_gpu_vec = layout.a_vec_stride;
        uint32_t a_gpu_elem = layout.a_elem_stride;
        bool a_needs_full_copy = false;
        uint64_t scaling_upload = 0;

        if (gpu_encode || want_gpu_scale) {
            nocopy_A = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, A_host, a_span_bytes);
            if (nocopy_A) {
                buf_A = nocopy_A;
            } else if (want_gpu_scale || (gpu_encode && g.panel_count == 1)) {
                uint64_t &acc_ws = want_gpu_scale ? scaling_upload : workspace;
                if (ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_scale_A, sizeof(double), {M, K}, acc_ws)) {
                    buf_A = ctx->buf_scale_A;
                    a_needs_full_copy = true;
                    a_gpu_vec = layout.a_k_contig ? (uint32_t)K : 1u;
                    a_gpu_elem = layout.a_k_contig ? 1u : (uint32_t)M;
                    packed_a = 1;
                }
            }
        }
        workspace += scaling_upload;

        const bool has_full_a = (buf_A != nil);
        const bool can_gpu_scale = want_gpu_scale && has_full_a;
        if (gpu_encode && !has_full_a) {
            for (int i = 0; i < g.slot_count; ++i) {
                if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->panels[i].a_f64, sizeof(double),
                                  {g.panel_rows, K}, workspace)) {
                    return -2;
                }
            }
            packed_a = 1;
        }
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, alloc_start);
        rec.shape(ctx, g);

        const uint64_t input_start = rec.clock();
        if (a_needs_full_copy) {
            pack_strided_to_tight(A_host, layout.a_phys_outer, layout.a_phys_inner,
                                  lda, static_cast<double *>(buf_A.contents));
        }
        if (c_staged_full && beta_kind != 0) {
            pack_strided_to_tight(C_host, layout.c_phys_outer, layout.c_phys_inner,
                                  ldc, static_cast<double *>(buf_C.contents));
        }
        set_moduli(ctx->buf_moduli, s, table.m);
        rec.host(OZAKI_METAL_STAGE_INPUT_COPY, all, input_start);

        const uint64_t scale_start = rec.clock();
        auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
        const auto *nu_pb = static_cast<const int32_t *>(pb->buf_nu.contents);
        bool scaled_gpu = false;
        bool single_cb_done = false;
        ozaki_metal_scaling_stats scaling_stats = {};
        const bool gpu_check_c = (beta_kind != 0) && has_full_c && (buf_C != nil) &&
                                 (ctx->pso_check_finite_lower != nil);

        const bool try_single_cb =
            !split_stages && can_gpu_scale && gpu_encode && gpu_crt &&
            actual_crt == OZAKI_CRT_LIMB16 && g.panel_count == 1 &&
            (beta_kind == 0 || gpu_check_c) &&
            ctx->pso_encode_direct_vec4_guarded && ctx->pso_encode_trans_vec4_128_guarded &&
            g.tile.pso_mod_u8_guarded &&
            ctx->pso_crt_limb16_fast_guarded && ctx->pso_crt_limb16_epilogue_guarded;

        /* Path 1: Fused scale+encode A + GEMM(A, pb->buf_B_mod) + CRT in 1 CB */
        const bool try_fused_a =
            try_single_cb &&
            ctx->pso_fused_scale_encode_direct &&
            ctx->pso_fused_scale_encode_direct.maxTotalThreadsPerThreadgroup >= 256 &&
            a_gpu_elem == 1u && (a_gpu_vec & 1u) == 0u &&
            K <= 65536 && (g.k_pad & 3) == 0;

        if (try_fused_a) {
            const PanelSlice p = g.panel(0);
            auto &w = ctx->panels[0];
            ozaki_metal_fast_scale_plan scale_plan = {};
            ozaki_mtl_fused_se_params_t fused_a = {};
            id<MTLBuffer> a_scan_buf = nil;
            const int prep_rc = ozaki_metal_prepare_fused_plan(
                ctx->scaling, M, N, K, p.rows_pad, g.n_pad, g.k_pad, s,
                a_gpu_vec, 1u, 1u, 0, true /* b_on_cpu */, false /* b_fused_direct */,
                &table, &scale_plan, &fused_a, nullptr, &a_scan_buf, nullptr, 256u);
            if (prep_rc == OZAKI_METAL_SCALING_OK) {
                fused_a.pad0 = standard_moduli_tag_u16(s, table.m);
                ozaki_mtl_gemm_params_t gp = g.params(p);
                gp.swizzle_log2 = resolve_effective_swizzle(
                    ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, p.rows, g.n, g.tile_m, g.tile_n);
                ozaki_mtl_crt_params_t crt_params = {};
                ozaki_mtl_fill_crt_params(&table, p.rows, N, &crt_params);

                id<MTLBuffer> c_dst_buf = has_full_c ? buf_C : w.c_f64;
                const uint32_t c_pr = has_full_c
                    ? c_gpu_row : (layout.c_row_major ? (uint32_t)N : 1u);
                const uint32_t c_pc = has_full_c
                    ? c_gpu_col : (layout.c_row_major ? 1u : (uint32_t)p.rows);
                const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                           beta_kind == 0 &&
                                           c_pr == (uint32_t)N && c_pc == 1u);
                ozaki_mtl_crt_epilogue_t ep = {};
                if (!use_fast_crt || beta_kind != 0) {
                    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
                }

                PanelQueue queue(ctx, rec);
                const bool submitted = queue.submit(p, OZAKI_METAL_STAGE_GPU_PANEL, [&](id<MTLCommandBuffer> cb) {
                    return encode_fused_scale_direct_cb(
                               ctx, cb, buf_A, 0, ctx->buf_mu, a_scan_buf,
                               w.a_mod, scale_plan.status_flag, fused_a, (uint32_t)p.rows_pad) &&
                           (beta_kind == 0 ||
                            encode_check_finite_matrix_gpu(
                                ctx, cb, c_dst_buf, 0, M, N, 0u, ep, scale_plan.status_flag)) &&
                           encode_safe_k_blocks(
                               ctx, g.tile, cb, s, g.k_block, w.a_mod, pb->buf_B_mod,
                               w.c_rem, ctx->buf_moduli, gp, nil, scale_plan.status_flag) &&
                           (use_fast_crt
                               ? encode_crt_fast_gpu(
                                     ctx, cb, w, c_dst_buf, 0, p, actual_crt, crt_params,
                                     scale_plan.status_flag, pb->buf_nu)
                               : encode_crt_epilogue_gpu(
                                     ctx, cb, w, c_dst_buf, 0, p, actual_crt, crt_params,
                                     ep, scale_plan.status_flag, pb->buf_nu));
                });
                if (!submitted || !queue.retire(p)) return -3;

                const double *a_host_res = a_needs_full_copy
                    ? static_cast<const double *>(buf_A.contents) : A_host;
                const int res_rc = ozaki_metal_resolve_fast_shifts_partial(
                    ctx->scaling, scale_plan, a_host_res, nullptr, true,
                    mu, nullptr, &scaling_stats);
                workspace += scaling_stats.active_bytes;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    return kMetalBlasNonFinite;
                }
                if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    return res_rc;
                }
                scaled_gpu = true;
                finiteness_a_verified = true;
                if (gpu_check_c) finiteness_c_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    if (need_panel_c_f64) {
                        const uint64_t t = rec.clock();
                        unpack_tight_to_panel(
                            static_cast<const double *>(w.c_f64.contents), C_host,
                            p.row_begin, p.rows, N, layout.c_row_stride, layout.c_col_stride,
                            layout.c_row_major);
                        rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                    }
                    single_cb_done = true;
                }
            }
        }

        /* Path 2: General strided/transposed A single-CB skipping scale_B + encode_B */
        if (!scaled_gpu && try_single_cb && ensure_dummy_scale_bufs(ctx)) {
            const PanelSlice p = g.panel(0);
            auto &w = ctx->panels[0];
            const ozaki_metal_strided_view a_view = {buf_A, 0, a_gpu_vec, a_gpu_elem};
            const ozaki_metal_strided_view dummy_b_view = {ctx->buf_dummy_zero_f64, 0, 0u, 0u};
            ozaki_mtl_gemm_params_t gp = g.params(p);
            gp.swizzle_log2 = resolve_effective_swizzle(
                ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, p.rows, g.n, g.tile_m, g.tile_n);
            ozaki_mtl_crt_params_t crt_params = {};
            ozaki_mtl_fill_crt_params(&table, p.rows, N, &crt_params);

            id<MTLBuffer> c_dst_buf = has_full_c ? buf_C : w.c_f64;
            const uint32_t c_pr = has_full_c
                ? c_gpu_row : (layout.c_row_major ? (uint32_t)N : 1u);
            const uint32_t c_pc = has_full_c
                ? c_gpu_col : (layout.c_row_major ? 1u : (uint32_t)p.rows);
            const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                       beta_kind == 0 &&
                                       c_pr == (uint32_t)N && c_pc == 1u);
            ozaki_mtl_crt_epilogue_t ep = {};
            if (!use_fast_crt || beta_kind != 0) {
                ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
            }

            PanelQueue queue(ctx, rec);
            ozaki_metal_fast_scale_plan scale_plan = {};
            int enc_scale_rc = OZAKI_METAL_SCALING_FALLBACK;
            const bool submitted = queue.submit(p, OZAKI_METAL_STAGE_GPU_PANEL, [&](id<MTLCommandBuffer> cb) {
                enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                    ctx->scaling, cb, M, 1, K, a_view, dummy_b_view, nullptr, &table,
                    ctx->buf_mu, ctx->buf_dummy_nu, &scale_plan);
                if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                return (beta_kind == 0 ||
                        encode_check_finite_matrix_gpu(
                            ctx, cb, c_dst_buf, 0, M, N, 0u, ep, scale_plan.status_flag)) &&
                       encode_operand_gpu(
                           ctx, cb, true, p.rows, K, p.rows_pad, g.k_pad, s,
                           buf_A, 0, a_gpu_vec, a_gpu_elem,
                           ctx->buf_mu, 0, w.a_mod, scale_plan.status_flag) &&
                       encode_safe_k_blocks(
                           ctx, g.tile, cb, s, g.k_block, w.a_mod, pb->buf_B_mod,
                           w.c_rem, ctx->buf_moduli, gp, nil, scale_plan.status_flag) &&
                       (use_fast_crt
                           ? encode_crt_fast_gpu(
                                 ctx, cb, w, c_dst_buf, 0, p, actual_crt, crt_params,
                                 scale_plan.status_flag, pb->buf_nu)
                           : encode_crt_epilogue_gpu(
                                 ctx, cb, w, c_dst_buf, 0, p, actual_crt, crt_params,
                                 ep, scale_plan.status_flag, pb->buf_nu));
            });
            if (submitted) {
                if (!queue.retire(p)) return -3;
                int32_t dummy_nu_host = 0;
                const int res_rc = ozaki_metal_resolve_fast_shifts_cb(
                    ctx->scaling, scale_plan, a_view, dummy_b_view,
                    mu, &dummy_nu_host, &scaling_stats);
                workspace += scaling_stats.active_bytes;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    return kMetalBlasNonFinite;
                }
                if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    return res_rc;
                }
                scaled_gpu = true;
                finiteness_a_verified = true;
                if (gpu_check_c) finiteness_c_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    if (need_panel_c_f64) {
                        const uint64_t t = rec.clock();
                        unpack_tight_to_panel(
                            static_cast<const double *>(w.c_f64.contents), C_host,
                            p.row_begin, p.rows, N, layout.c_row_stride, layout.c_col_stride,
                            layout.c_row_major);
                        rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                    }
                    single_cb_done = true;
                }
            } else if (enc_scale_rc != OZAKI_METAL_SCALING_FALLBACK) {
                return -3;
            }
        }

        /* Path 3: Standalone A scaling + panel loop reusing pb->buf_B_mod & pb->buf_nu */
        if (!scaled_gpu && can_gpu_scale && ensure_dummy_scale_bufs(ctx)) {
            const ozaki_metal_strided_view a_view = {buf_A, 0, a_gpu_vec, a_gpu_elem};
            const ozaki_metal_strided_view dummy_b_view = {ctx->buf_dummy_zero_f64, 0, 0u, 0u};
            int32_t dummy_nu_host = 0;
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, g.tile.pso_raw_block,
                g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                M, 1, K, a_view, dummy_b_view, nullptr,
                &table, OZAKI_SCALE_FAST, mu, &dummy_nu_host, &scaling_stats);
            workspace += scaling_stats.active_bytes;
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                return kMetalBlasNonFinite;
            }
            if (rc == OZAKI_METAL_SCALING_ERROR) {
                return rc;
            }
            if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
                finiteness_a_verified = true;
            }
        }
        if (!scaled_gpu) {
            if (!finiteness_a_verified) {
                if (!all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_a_verified = true;
            }
            if (!finiteness_c_verified) {
                if (!all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_c_verified = true;
            }
            const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(M, 1, K, OZAKI_SCALE_FAST);
            if (scale_bytes > UINT64_MAX - workspace) return -2;
            workspace += scale_bytes;
            const double zero_val = 0.0;
            int32_t dummy_nu_host = 0;
            const int rc = ozaki_compute_shifts_strided_finite(
                M, 1, K,
                A_host, layout.a_vec_stride, layout.a_elem_stride,
                &zero_val, 0, 0,
                &table, OZAKI_SCALE_FAST, mu, &dummy_nu_host);
            if (rc != 0) return rc;
        } else if (!finiteness_c_verified) {
            if (!all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kMetalBlasNonFinite;
            }
            finiteness_c_verified = true;
        }
        rec.host(OZAKI_METAL_STAGE_SCALE, all, scale_start);

        if (out_info) {
            out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
            out_info->profile.actual_crt_backend = gpu_crt ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_crt_mode = actual_crt;
            out_info->profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        }

        if (!single_cb_done) {
            ozaki_mtl_crt_params_t crt_params = {};
            if (gpu_crt) ozaki_mtl_fill_crt_params(&table, g.panel_rows, N, &crt_params);

            PanelQueue queue(ctx, rec);
            auto retire = [&](const PanelSlice &p) -> bool {
                if (!queue.retire(p)) return false;
                const auto &w = ctx->panels[p.slot];
                const auto *rem = static_cast<const uint8_t *>(w.c_rem.contents);
                if (!gpu_crt) {
                    const uint64_t crt_start = rec.clock();
                    if (!apply_df32_epilogue_panel(
                            p.rows, N, rem, mu + p.row_begin, nu_pb, &table,
                            alpha_dec, alpha, beta, C_host, p.row_begin,
                            layout.c_row_stride, layout.c_col_stride)) {
                        return false;
                    }
                    rec.host(OZAKI_METAL_STAGE_CRT, p, crt_start);
                } else if (need_panel_c_f64) {
                    const uint64_t t = rec.clock();
                    unpack_tight_to_panel(
                        static_cast<const double *>(w.c_f64.contents), C_host,
                        p.row_begin, p.rows, N, layout.c_row_stride, layout.c_col_stride,
                        layout.c_row_major);
                    rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
                }
                return true;
            };

            for (int i = 0; i < g.panel_count; ++i) {
                if (!split_stages && i >= g.slot_count && !retire(g.panel(i - g.slot_count))) {
                    return -3;
                }
                const PanelSlice p = g.panel(i);
                auto &w = ctx->panels[p.slot];

                uint32_t a_panel_vec = a_gpu_vec;
                uint32_t a_panel_elem = a_gpu_elem;
                if (gpu_encode && !has_full_a) {
                    const uint64_t t = rec.clock();
                    pack_panel_to_tight(A_host, p.row_begin, p.rows, K,
                                        layout.a_vec_stride, layout.a_elem_stride,
                                        layout.a_k_contig,
                                        static_cast<double *>(w.a_f64.contents));
                    a_panel_vec = layout.a_k_contig ? (uint32_t)K : 1u;
                    a_panel_elem = layout.a_k_contig ? 1u : (uint32_t)p.rows;
                    rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
                } else if (!gpu_encode) {
                    const uint64_t t = rec.clock();
                    encode_cpu_padded(p.rows, K, p.rows_pad, g.k_pad,
                                      layout.a_vec_stride, layout.a_elem_stride,
                                      A_host + (size_t)p.row_begin * (size_t)layout.a_vec_stride,
                                      mu + p.row_begin, &table,
                                      static_cast<int8_t *>(w.a_mod.contents));
                    rec.host(OZAKI_METAL_STAGE_ENCODE_A, p, t);
                }

                if (need_panel_c_f64 && beta_kind != 0) {
                    const uint64_t t = rec.clock();
                    pack_panel_to_tight(C_host, p.row_begin, p.rows, N,
                                        layout.c_row_stride, layout.c_col_stride,
                                        layout.c_row_major,
                                        static_cast<double *>(w.c_f64.contents));
                    rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
                }

                auto encode_a = [&](id<MTLCommandBuffer> cb) -> bool {
                    id<MTLBuffer> a_src_buf = has_full_a ? buf_A : w.a_f64;
                    const size_t a_off = has_full_a
                        ? ((size_t)p.row_begin * (size_t)a_gpu_vec * sizeof(double))
                        : 0;
                    return encode_operand_gpu(
                        ctx, cb, true, p.rows, K, p.rows_pad, g.k_pad, s,
                        a_src_buf, a_off, a_panel_vec, a_panel_elem,
                        ctx->buf_mu, (size_t)p.row_begin * sizeof(int32_t), w.a_mod);
                };
                auto gemm = [&](id<MTLCommandBuffer> cb) -> bool {
                    ozaki_mtl_gemm_params_t gp = g.params(p);
                    gp.swizzle_log2 = resolve_effective_swizzle(
                        ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, p.rows, g.n,
                        g.tile_m, g.tile_n);
                    return encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, pb->buf_B_mod,
                                                w.c_rem, ctx->buf_moduli, gp);
                };
                auto crt = [&](id<MTLCommandBuffer> cb) -> bool {
                    crt_params.M = p.rows;
                    id<MTLBuffer> c_dst_buf = has_full_c ? buf_C : w.c_f64;
                    const uint32_t c_pr = has_full_c
                        ? c_gpu_row : (layout.c_row_major ? (uint32_t)N : 1u);
                    const uint32_t c_pc = has_full_c
                        ? c_gpu_col : (layout.c_row_major ? 1u : (uint32_t)p.rows);
                    const size_t c_off = has_full_c
                        ? ((size_t)p.row_begin * (size_t)c_gpu_row * sizeof(double))
                        : 0;
                    const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                               beta_kind == 0 &&
                                               c_pr == (uint32_t)N && c_pc == 1u);
                    if (use_fast_crt) {
                        return encode_crt_fast_gpu(
                            ctx, cb, w, c_dst_buf, c_off, p, actual_crt, crt_params, nil, pb->buf_nu);
                    }
                    ozaki_mtl_crt_epilogue_t ep = {};
                    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
                    return encode_crt_epilogue_gpu(
                        ctx, cb, w, c_dst_buf, c_off, p, actual_crt, crt_params, ep, nil, pb->buf_nu);
                };

                if (split_stages) {
                    if ((gpu_encode && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_A, encode_a) || !queue.retire(p))) ||
                        !queue.submit(p, OZAKI_METAL_STAGE_GEMM_MOD_U8, gemm) || !queue.retire(p) ||
                        (gpu_crt && (!queue.submit(p, OZAKI_METAL_STAGE_CRT, crt) || !queue.retire(p)))) {
                        return -3;
                    }
                    if (!retire(p)) return -3;
                } else {
                    const auto stage = (gpu_encode || gpu_crt) ? OZAKI_METAL_STAGE_GPU_PANEL
                                                               : OZAKI_METAL_STAGE_GEMM_MOD_U8;
                    if (!queue.submit(p, stage, [&](id<MTLCommandBuffer> cb) {
                        return (!gpu_encode || encode_a(cb)) && gemm(cb) && (!gpu_crt || crt(cb));
                    })) {
                        return -3;
                    }
                }
            }

            if (!split_stages) {
                for (int i = g.panel_count - g.slot_count; i < g.panel_count; ++i) {
                    if (!retire(g.panel(i))) return -3;
                }
            }
        }

        if (c_staged_full && gpu_crt) {
            const uint64_t t = rec.clock();
            unpack_tight_to_strided(static_cast<const double *>(buf_C.contents),
                                    layout.c_phys_outer, layout.c_phys_inner, C_host, ldc);
            rec.host(OZAKI_METAL_STAGE_OUTPUT, all, t);
        }

        buf_A = nil;
        buf_C = nil;
        nocopy_A = nil;
        nocopy_C = nil;
    }

    rec.finish(ctx, workspace);
    if (out_info) {
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->fell_back_nonfinite = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = 0;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

int ozaki_metal_dgemm_prepared_b(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order,
    ozaki_transpose_t trans_a,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const ozaki_metal_prepared_b_t *pb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    if (!ctx || !pb || pb->ctx != ctx || pb->order != order || pb->K != K || pb->N != N) {
        return -1;
    }

    const int ldb_tight = (pb->b_phys_inner > 0) ? pb->b_phys_inner : 1;
    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!compute_blas_layout(order, trans_a, pb->trans_b, M, N, K, lda, ldb_tight, ldc, layout) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);
    if (ro.scale_mode != OZAKI_SCALE_FAST || ro.s != pb->s) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx);
    ctx->last_gemm_pso_name.clear();

    if (!explicit_backend_available(ro.requested_backend)) return -1;
    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!C || !matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }

    if (alpha == 0.0 || K == 0) {
        return run_dgemm_blas_single_locked(
            ctx, order, trans_a, pb->trans_b, M, N, K,
            alpha, nullptr, lda, nullptr, ldb_tight, beta, C, ldc,
            layout, ro, nullptr, true, out_info);
    }

    size_t a_span_bytes = 0;
    if (!A || !matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes)) {
        return -1;
    }
    if (matrices_overlap_strided(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                 A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes)) {
        return -1;
    }

    bool fell_back_nonfinite = false;
    const int target_backend = decide_target_backend(ctx, ro, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (target_backend == OZAKI_BACKEND_METAL) {
        const int rc = run_metal_prepared_b_gpu_locked(
            ctx, layout, M, N, K,
            alpha, A, lda, a_span_bytes,
            pb, beta, C, ldc, c_span_bytes,
            ro, start, out_info);
        if (rc == 0) return 0;
        ctx->last_gemm_pso_name.clear();
        if (rc != kMetalBlasNonFinite) return rc;
        if (!is_auto) {
            return -1;
        }
        fell_back_nonfinite = true;
        init_gemm_info(out_info);
    }

    const int cpu_backend = (target_backend == OZAKI_BACKEND_METAL)
        ? ro.cpu_fallback_backend : target_backend;
    if (!explicit_backend_available(cpu_backend)) {
        return -1;
    }
    const int cpu_rc = run_cpu_dgemm_backend(
        cpu_backend, order, trans_a, pb->trans_b, M, N, K,
        alpha, A, lda, pb->b_f64_tight.data(), ldb_tight, beta, C, ldc);
    if (cpu_rc != 0) return cpu_rc;
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
        out_info->actual_backend = cpu_backend;
        out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
        out_info->actual_s = 0;
        out_info->fell_back_nonfinite = fell_back_nonfinite ? 1 : 0;
    }
    return 0;
}

/* ============================================================================
 * Pre-Encoded INT8 Plane Reuse Helpers (for 4M ZGEMM and Multi-GEMM Reuse)
 * ============================================================================ */

int ozaki_metal_prepared_b_get_encoded(
    const ozaki_metal_prepared_b_t *pb,
    id<MTLBuffer> __strong *out_b_mod,
    id<MTLBuffer> __strong *out_nu,
    int *out_n_pad, int *out_k_pad, int *out_s) {
    if (!pb || !out_b_mod || !out_nu) return -1;
    *out_b_mod = pb->buf_B_mod;
    *out_nu = pb->buf_nu;
    if (out_n_pad) *out_n_pad = pb->n_pad;
    if (out_k_pad) *out_k_pad = pb->k_pad;
    if (out_s) *out_s = pb->s;
    return 0;
}

int ozaki_metal_encode_operand_buf(
    ozaki_metal_ctx_t *ctx,
    int rows, int K,
    ozaki_metal_buf_view src_rowmajor,
    int s, int scale_mode, int is_b,
    id<MTLBuffer> __strong *io_mod_buf,
    id<MTLBuffer> __strong *io_shift_buf,
    int *out_rows_pad, int *out_k_pad,
    uint32_t *out_host_vecs) {
    if (out_rows_pad) *out_rows_pad = 0;
    if (out_k_pad) *out_k_pad = 0;
    if (out_host_vecs) *out_host_vecs = 0u;
    if (!ctx || rows < 0 || K < 0 || !io_mod_buf || !io_shift_buf ||
        scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    ozaki_moduli_table_t table = {};
    const int req_s = (s == 0) ? 16 : s;
    if (ozaki_init_moduli_table(req_s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;

    const ActiveTile tile = select_gemm_tile(ctx, is_b ? 0 : rows, is_b ? rows : 0);
    if (rows == 0 || K == 0) {
        return 0;
    }

    size_t src_span = 0;
    void *src_raw = nullptr;
    if (!validate_buf_view(ctx, src_rowmajor, rows, K, src_span, src_raw)) {
        return -1;
    }
    const double *src_host = static_cast<const double *>(src_raw);

    const int eff_s = table.s;
    const int rows_pad = ozaki_mtl_round_up_i(rows, is_b ? tile.sn : tile.sm);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    if (rows_pad <= 0 || k_pad <= 0 || (int64_t)rows_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    size_t mod_bytes = 0;
    size_t shift_bytes = 0;
    if (!ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {eff_s, rows_pad, k_pad}, mod_bytes) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {rows}, shift_bytes)) {
        return -2;
    }

    @autoreleasepool {
        auto ensure_caller_shared = [&](id<MTLBuffer> __strong &buf, size_t need) -> bool {
            const size_t alloc_len = std::max(need, size_t{256});
            if (buf && buf.device == ctx->dev &&
                buf.storageMode == MTLStorageModeShared && buf.length >= need) {
                return true;
            }
            buf = [ctx->dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
            return buf != nil;
        };

        uint64_t unused_ws = 0;
        if (!ensure_caller_shared(*io_mod_buf, mod_bytes) ||
            !ensure_caller_shared(*io_shift_buf, shift_bytes) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, unused_ws)) {
            return -2;
        }
        set_moduli(ctx->buf_moduli, eff_s, table.m);

        id<MTLBuffer> mod_buf = *io_mod_buf;
        id<MTLBuffer> shift_buf = *io_shift_buf;
        auto *shifts_host = static_cast<int32_t *>(shift_buf.contents);
        const uint32_t vec_stride = (uint32_t)src_rowmajor.ld;
        bool encoded_done = false;
        bool scaled_ok = false;

        /* Fast path: fused single-pass GPU scale + direct RowMajor encode */
        const bool try_fused =
            ctx->scaling != nullptr &&
            ctx->pso_fused_scale_encode_direct &&
            ctx->pso_fused_scale_encode_direct.maxTotalThreadsPerThreadgroup >= 256 &&
            (vec_stride & 1u) == 0u &&
            (src_rowmajor.byte_offset & 15u) == 0u &&
            K <= 65536 && (k_pad & 3) == 0;

        if (try_fused) {
            ozaki_metal_fast_scale_plan scale_plan = {};
            ozaki_mtl_fused_se_params_t fused_a = {};
            id<MTLBuffer> scan_buf = nil;
            const int prep_rc = ozaki_metal_prepare_fused_plan(
                ctx->scaling, rows, 1, K, rows_pad, 1, k_pad, eff_s,
                vec_stride, 1u, 1u, 0, true /* b_on_cpu */, false /* b_fused_direct */,
                &table, &scale_plan, &fused_a, nullptr, &scan_buf, nullptr, 256u);
            if (prep_rc == OZAKI_METAL_SCALING_OK) {
                fused_a.pad0 = standard_moduli_tag_u16(eff_s, table.m);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (!cb || !encode_fused_scale_direct_cb(
                        ctx, cb, src_rowmajor.buf, src_rowmajor.byte_offset,
                        shift_buf, scan_buf, mod_buf, scale_plan.status_flag,
                        fused_a, (uint32_t)rows_pad)) {
                    return -3;
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -3;

                ozaki_metal_scaling_stats stats = {};
                const int res_rc = ozaki_metal_resolve_fast_shifts_partial(
                    ctx->scaling, scale_plan, src_host, nullptr, true,
                    shifts_host, nullptr, &stats);
                if (out_host_vecs) *out_host_vecs = stats.fast_host_vectors;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) return 1;
                if (res_rc == OZAKI_METAL_SCALING_ERROR) return res_rc;
                scaled_ok = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    encoded_done = true;
                }
            }
        }

        if (!scaled_ok) {
            if (ctx->scaling && ensure_dummy_scale_bufs(ctx)) {
                const ozaki_metal_strided_view a_view = {
                    src_rowmajor.buf, src_rowmajor.byte_offset, vec_stride, 1u
                };
                const ozaki_metal_strided_view dummy_b_view = {
                    ctx->buf_dummy_zero_f64, 0, 0u, 0u
                };
                int32_t dummy_nu = 0;
                ozaki_metal_scaling_stats stats = {};
                const int rc = ozaki_metal_gpu_shifts_strided(
                    ctx->scaling, ctx->queue, tile.pso_raw_block,
                    tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                    rows, 1, K, a_view, dummy_b_view, nullptr,
                    &table, OZAKI_SCALE_FAST, shifts_host, &dummy_nu, &stats);
                if (out_host_vecs) *out_host_vecs = stats.fast_host_vectors;
                if (rc == OZAKI_METAL_SCALING_NONFINITE) return 1;
                if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                if (rc == OZAKI_METAL_SCALING_OK) scaled_ok = true;
            }
            if (!scaled_ok) {
                if (!all_finite_strided(rows, K, src_host, vec_stride, 1u)) {
                    return 1;
                }
                const double zero_val = 0.0;
                int32_t dummy_nu = 0;
                const int rc = ozaki_compute_shifts_strided_finite(
                    rows, 1, K, src_host, vec_stride, 1u, &zero_val, 0, 0,
                    &table, OZAKI_SCALE_FAST, shifts_host, &dummy_nu);
                if (rc != 0) return rc;
            }
        }

        if (!encoded_done) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb || !encode_operand_gpu(
                    ctx, cb, !is_b, rows, K, rows_pad, k_pad, eff_s,
                    src_rowmajor.buf, src_rowmajor.byte_offset, vec_stride, 1u,
                    shift_buf, 0, mod_buf)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
    }

    if (out_rows_pad) *out_rows_pad = rows_pad;
    if (out_k_pad) *out_k_pad = k_pad;
    return 0;
}

int ozaki_metal_dgemm_preencoded_sync(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    int m_pad, int n_pad, int k_pad, int s,
    double alpha,
    id<MTLBuffer> a_mod, id<MTLBuffer> mu_buf,
    id<MTLBuffer> b_mod, id<MTLBuffer> nu_buf,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    if (!ctx || M < 0 || N < 0 || K < 0) return -1;

    ResolvedGemmOptions ro = {};
    if (!resolve_gemm_options(options, ro)) return -1;

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_METAL;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span = 0;
    void *c_raw = nullptr;
    if (!validate_buf_view(ctx, C, M, N, c_span, c_raw)) return -1;
    double *C_host = static_cast<double *>(c_raw);

    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    if (alpha == 0.0 || K == 0) {
        if (beta_kind != 0 && !all_finite_strided(M, N, C_host, (uint32_t)C.ld, 1u)) {
            return kMetalBlasNonFinite;
        }
        if (beta_kind == 0) {
            for (int i = 0; i < M; ++i) {
                memset(C_host + (size_t)i * (size_t)C.ld, 0, (size_t)N * sizeof(double));
            }
        } else if (beta_kind != 1) {
            for (int i = 0; i < M; ++i) {
                double *row = C_host + (size_t)i * (size_t)C.ld;
                for (int j = 0; j < N; ++j) row[j] *= beta;
            }
        }
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            out_info->actual_s = 0;
        }
        return 0;
    }

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) return kMetalBlasNonFinite;

    ozaki_moduli_table_t table = {};
    const int req_s = (s == 0) ? ro.s : s;
    if (ozaki_init_moduli_table(req_s, &table) != 0 || !valid_moduli_table(&table)) return -1;
    const int eff_s = table.s;

    const ActiveTile tile = select_gemm_tile(ctx, M, N);
    if (m_pad < M || n_pad < N || k_pad < K ||
        (m_pad % tile.sm) != 0 || (n_pad % tile.sn) != 0 || (k_pad % 32) != 0 ||
        (int64_t)m_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    size_t a_need = 0, b_need = 0, mu_need = 0, nu_need = 0;
    if (!ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {eff_s, m_pad, k_pad}, a_need) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {eff_s, n_pad, k_pad}, b_need) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {M}, mu_need) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {N}, nu_need)) {
        return -1;
    }
    auto valid_shared = [&](id<MTLBuffer> buf, size_t need) -> bool {
        return buf && buf.device == ctx->dev &&
               buf.storageMode == MTLStorageModeShared && buf.length >= need;
    };
    if (!valid_shared(a_mod, a_need) || !valid_shared(b_mod, b_need) ||
        !valid_shared(mu_buf, mu_need) || !valid_shared(nu_buf, nu_need)) {
        return -1;
    }

    const int k_block = resolve_safe_k_block(ctx, ro.prof_opt.k_block_size);
    const bool gpu_crt = (ro.crt_mode != OZAKI_CRT_DF32);
    const ozaki_crt_mode_t actual_crt = select_crt_mode(&table, ro.crt_mode, gpu_crt);

    uint64_t workspace = 0;
    @autoreleasepool {
        auto &w = ctx->panels[0];
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {eff_s, M, N}, workspace)) {
            return -2;
        }
        set_moduli(ctx->buf_moduli, eff_s, table.m);

        ozaki_mtl_gemm_params_t gp = {M, N, m_pad, n_pad, k_pad, 0, 0, 0, 0, 0};
        gp.swizzle_log2 = resolve_effective_swizzle(
            ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, M, N, tile.sm, tile.sn);

        ozaki_mtl_crt_params_t crt_params = {};
        if (gpu_crt) ozaki_mtl_fill_crt_params(&table, M, N, &crt_params);

        const uint32_t c_row_stride = (uint32_t)C.ld;
        const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                   beta_kind == 0 && c_row_stride == (uint32_t)N);
        ozaki_mtl_crt_epilogue_t ep = {};
        if (!use_fast_crt || beta_kind != 0) {
            ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_row_stride, 1u, ep);
        }

        const bool use_gpu_c_guard = (beta_kind != 0) && gpu_crt &&
            actual_crt == OZAKI_CRT_LIMB16 &&
            ctx->pso_check_finite_lower != nil &&
            tile.pso_mod_u8_guarded != nil &&
            ctx->pso_crt_limb16_epilogue_guarded != nil &&
            ensure_dummy_scale_bufs(ctx);

        if (beta_kind != 0 && !use_gpu_c_guard) {
            if (!all_finite_strided(M, N, C_host, c_row_stride, 1u)) {
                return kMetalBlasNonFinite;
            }
        }

        id<MTLBuffer> status = nil;
        if (use_gpu_c_guard) {
            status = ctx->buf_dummy_nu;
            *static_cast<uint32_t *>(status.contents) = 0u;
        }

        const PanelSlice p = {0, 0, 0, M, m_pad};
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -3;
        const bool enc_ok =
            (!use_gpu_c_guard ||
             encode_check_finite_matrix_gpu(ctx, cb, C.buf, C.byte_offset, M, N, 0u, ep, status)) &&
            encode_safe_k_blocks(ctx, tile, cb, eff_s, k_block, a_mod, b_mod,
                                 w.c_rem, ctx->buf_moduli, gp, nil, status) &&
            (!gpu_crt ||
             (use_fast_crt
                 ? encode_crt_fast_gpu(ctx, cb, w, C.buf, C.byte_offset, p,
                                       actual_crt, crt_params, status, nu_buf, mu_buf)
                 : encode_crt_epilogue_gpu(ctx, cb, w, C.buf, C.byte_offset, p,
                                           actual_crt, crt_params, ep, status, nu_buf, mu_buf)));
        if (!enc_ok) return -3;

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        if (use_gpu_c_guard && *static_cast<const uint32_t *>(status.contents) != 0u) {
            ctx->last_gemm_pso_name.clear();
            return kMetalBlasNonFinite;
        }

        if (!gpu_crt) {
            const auto *rem = static_cast<const uint8_t *>(w.c_rem.contents);
            const auto *mu_host = static_cast<const int32_t *>(mu_buf.contents);
            const auto *nu_host = static_cast<const int32_t *>(nu_buf.contents);
            if (!apply_df32_epilogue_panel(
                    M, N, rem, mu_host, nu_host, &table, alpha_dec, alpha, beta,
                    C_host, 0, c_row_stride, 1u)) {
                return -3;
            }
        }

        if (out_info) {
            const double gpu_start = cb.GPUStartTime;
            const double gpu_end = cb.GPUEndTime;
            const bool has_gpu = gpu_start > 0.0 && gpu_end > gpu_start;
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->profile.gpu_timestamps_available = has_gpu ? 1 : 0;
            out_info->profile.gemm_gpu_ms = has_gpu ? (gpu_end - gpu_start) * 1000.0 : 0.0;
            out_info->profile.gemm_gpu_sum_ms = out_info->profile.gemm_gpu_ms;
            out_info->profile.effective_k_block = k_block;
            out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
            out_info->profile.actual_scale_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_backend = gpu_crt ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_crt_mode = actual_crt;
            out_info->profile.panel_rows = M;
            out_info->profile.panel_count = 1;
            out_info->profile.slot_count = 1;
            out_info->profile.tile_m = tile.sm;
            out_info->profile.tile_n = tile.sn;
            out_info->profile.tile_simdgroups = tile.nsg;
            out_info->profile.workspace_bytes = workspace;
            out_info->profile.workspace_reserved_bytes = reserved_workspace(ctx);
            out_info->actual_backend = OZAKI_BACKEND_METAL;
            out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            out_info->actual_s = eff_s;
        }
    }
    return 0;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_wave1_hooks_self_test_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->dev;
        if (!dev) return -2;

        /* 0. Verify all 16 specialized const-CRT slots (s=8..12, 14..24) compile non-nil across all 12 PSOs,
         *    plus all 6 high-s vec2 fast-path slots (s=19..24) across unguarded + guarded PSOs.
         *    Also verify lib_crt_high_s stays unloaded through s<=18 and loads lazily at s>=19. */
        {
            std::lock_guard<std::mutex> lk(ctx->mutex);
            for (int si = 0; si < ozaki_metal_ctx::kLowSConstCrtSlots; ++si) {
                for (int g = 0; g < 2; ++g) {
                    const bool guarded = (g != 0);
                    if (!get_crt_const_vec4_pso(ctx, si, guarded)) return -260 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, true,  false, guarded)) return -280 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, true,  true,  guarded)) return -300 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, false, false, guarded)) return -320 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, false, true,  guarded)) return -340 - si;
                    if (!get_crt_const_colmajor_ep_pow2_pso(ctx, si, guarded)) return -360 - si;
                }
            }
            if (ctx->lib_crt_high_s_checked || ctx->lib_crt_high_s != nil) return -259;
            for (int si = ozaki_metal_ctx::kLowSConstCrtSlots; si < ozaki_metal_ctx::kConstCrtSlots; ++si) {
                for (int g = 0; g < 2; ++g) {
                    const bool guarded = (g != 0);
                    if (!get_crt_const_vec4_pso(ctx, si, guarded)) return -260 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, true,  false, guarded)) return -280 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, true,  true,  guarded)) return -300 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, false, false, guarded)) return -320 - si;
                    if (!get_crt_const_vec4_ep_pso(ctx, si, false, true,  guarded)) return -340 - si;
                    if (!get_crt_const_colmajor_ep_pow2_pso(ctx, si, guarded)) return -360 - si;
                }
            }
            if (!ctx->lib_crt_high_s_checked || ctx->lib_crt_high_s == nil) return -258;
            for (int hs = 19; hs <= 24; ++hs) {
                for (int g = 0; g < 2; ++g) {
                    const bool guarded = (g != 0);
                    if (!get_crt_const_vec2_high_s_pso(ctx, hs, guarded)) return -380 - (hs - 19);
                }
            }
        }

        /* 1. Pre-encoded operand reuse + prepared_b_get_encoded + non-finite guard */
        const int M = 68, N = 132, K = 72;
        const size_t a_bytes = (size_t)M * (size_t)K * sizeof(double);
        const size_t b_bytes = (size_t)N * (size_t)K * sizeof(double);
        const size_t c_bytes = (size_t)M * (size_t)N * sizeof(double);
        id<MTLBuffer> buf_A = [dev newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_Bt = [dev newBufferWithLength:b_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_C = [dev newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_C_ref = [dev newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];
        if (!buf_A || !buf_Bt || !buf_C || !buf_C_ref) return -3;
        auto *Ap = static_cast<double *>(buf_A.contents);
        auto *Btp = static_cast<double *>(buf_Bt.contents);
        auto *Cp = static_cast<double *>(buf_C.contents);
        auto *Cref = static_cast<double *>(buf_C_ref.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) Ap[i] = std::sin((double)(i * 7 + 3)) * 0.75;
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) Btp[i] = std::cos((double)(i * 11 + 5)) * 0.75;

        id<MTLBuffer> a_mod = nil, mu_buf = nil, b_mod = nil, nu_buf = nil;
        const int ss[10] = {8, 9, 10, 11, 12, 14, 15, 16, 17, 18};
        for (int si = 0; si < 10; ++si) {
            const int s = ss[si];
            int mp = 0, np = 0, kp_a = 0, kp_b = 0;
            uint32_t hv = 0;
            if (ozaki_metal_encode_operand_buf(ctx, M, K, {buf_A, 0, K}, s, OZAKI_SCALE_FAST, 0,
                                               &a_mod, &mu_buf, &mp, &kp_a, &hv) != 0) return -10 - si;
            if (ozaki_metal_encode_operand_buf(ctx, N, K, {buf_Bt, 0, K}, s, OZAKI_SCALE_FAST, 1,
                                               &b_mod, &nu_buf, &np, &kp_b, &hv) != 0) return -20 - si;
            if (kp_a != kp_b) return -30 - si;

            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = s;
            opt.scale_mode = OZAKI_SCALE_FAST;
            opt.crt_mode = OZAKI_CRT_LIMB16;

            /* alpha=1, beta=0 */
            memset(Cp, 0xA5, c_bytes);
            memset(Cref, 0x5A, c_bytes);
            if (ozaki_metal_dgemm_preencoded_sync(
                    ctx, M, N, K, mp, np, kp_a, s, 1.0, a_mod, mu_buf, b_mod, nu_buf,
                    0.0, {buf_C, 0, N}, &opt, nullptr) != 0) return -40 - si;
            if (ozaki_metal_dgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, M, N, K,
                    1.0, {buf_A, 0, K}, {buf_Bt, 0, K}, 0.0, {buf_C_ref, 0, N},
                    &opt, nullptr) != 0) return -50 - si;
            if (memcmp(Cp, Cref, c_bytes) != 0) return -60 - si;

            /* alpha=0.1, beta=-0.3 */
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
                Cp[i] = Cref[i] = std::sin((double)(i * 3 + 1)) * 0.25;
            }
            if (ozaki_metal_dgemm_preencoded_sync(
                    ctx, M, N, K, mp, np, kp_a, s, 0.1, a_mod, mu_buf, b_mod, nu_buf,
                    -0.3, {buf_C, 0, N}, &opt, nullptr) != 0) return -70 - si;
            if (ozaki_metal_dgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, M, N, K,
                    0.1, {buf_A, 0, K}, {buf_Bt, 0, K}, -0.3, {buf_C_ref, 0, N},
                    &opt, nullptr) != 0) return -80 - si;
            if (memcmp(Cp, Cref, c_bytes) != 0) return -90 - si;
        }

        /* Non-finite C rejected by preencoded_sync leaving C 100% untouched */
        {
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 18;
            int mp = 0, np = 0, kp = 0;
            if (ozaki_metal_encode_operand_buf(ctx, M, K, {buf_A, 0, K}, 18, OZAKI_SCALE_FAST, 0,
                                               &a_mod, &mu_buf, &mp, &kp, nullptr) != 0) return -100;
            if (ozaki_metal_encode_operand_buf(ctx, N, K, {buf_Bt, 0, K}, 18, OZAKI_SCALE_FAST, 1,
                                               &b_mod, &nu_buf, &np, &kp, nullptr) != 0) return -101;
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) Cp[i] = (double)(i + 1);
            Cp[M * N - 3] = NAN;
            memcpy(Cref, Cp, c_bytes);
            const int nf_rc = ozaki_metal_dgemm_preencoded_sync(
                ctx, M, N, K, mp, np, kp, 18, -1.0, a_mod, mu_buf, b_mod, nu_buf,
                1.0, {buf_C, 0, N}, &opt, nullptr);
            if (nf_rc != 1) return -102;
            if (memcmp(Cp, Cref, c_bytes) != 0) return -103;
            /* Non-finite operand rejected by encode_operand_buf */
            const double saved_a = Ap[17];
            Ap[17] = INFINITY;
            const int enc_nf = ozaki_metal_encode_operand_buf(
                ctx, M, K, {buf_A, 0, K}, 16, OZAKI_SCALE_FAST, 0,
                &a_mod, &mu_buf, &mp, &kp, nullptr);
            Ap[17] = saved_a;
            if (enc_nf != 1) return -104;
        }

        /* prepared_b_get_encoded + preencoded_sync bit-exact vs prepared_b */
        {
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 16;
            ozaki_metal_prepared_b_t *pb = nullptr;
            if (ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_TRANS, K, N,
                                            Btp, K, &opt, &pb) != 0 || !pb) return -110;
            id<MTLBuffer> pb_mod = nil, pb_nu = nil;
            int pb_np = 0, pb_kp = 0, pb_s = 0;
            if (ozaki_metal_prepared_b_get_encoded(pb, &pb_mod, &pb_nu, &pb_np, &pb_kp, &pb_s) != 0 ||
                pb_s != 16 || !pb_mod || !pb_nu) {
                ozaki_metal_prepared_b_destroy(pb);
                return -111;
            }
            int mp = 0, kp = 0;
            if (ozaki_metal_encode_operand_buf(ctx, M, K, {buf_A, 0, K}, 16, OZAKI_SCALE_FAST, 0,
                                               &a_mod, &mu_buf, &mp, &kp, nullptr) != 0) {
                ozaki_metal_prepared_b_destroy(pb);
                return -112;
            }
            memset(Cp, 0xCC, c_bytes);
            memset(Cref, 0x33, c_bytes);
            const int r1 = ozaki_metal_dgemm_preencoded_sync(
                ctx, M, N, K, mp, pb_np, pb_kp, pb_s, 1.0, a_mod, mu_buf, pb_mod, pb_nu,
                0.0, {buf_C, 0, N}, &opt, nullptr);
            const int r2 = ozaki_metal_dgemm_prepared_b(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K, 1.0, Ap, K, pb, 0.0, Cref, N,
                &opt, nullptr);
            ozaki_metal_prepared_b_destroy(pb);
            if (r1 != 0 || r2 != 0 || memcmp(Cp, Cref, c_bytes) != 0) return -113;
        }

        /* 2. DSYRK ColMajor (syrk_upper + const_vec4_epilogue_upper) & RowMajor (syrk_lower)
         * across N=128 (exact tile), N=132 (vec4 non-tile), N=131 (odd scalar), s=9..12, 15, 16, 18. */
        const int dsyrk_ns[3] = {128, 132, 131};
        const int dsyrk_ss[7] = {9, 10, 11, 12, 15, 16, 18};
        for (int ni = 0; ni < 3; ++ni) {
            const int dn = dsyrk_ns[ni];
            const int dk = 72;
            const int ld = dn + 5;
            const size_t da_bytes = (size_t)ld * (size_t)dk * sizeof(double);
            const size_t dc_bytes = (size_t)ld * (size_t)dn * sizeof(double);
            id<MTLBuffer> buf_dA = [dev newBufferWithLength:da_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_dC = [dev newBufferWithLength:dc_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_dC_ref = [dev newBufferWithLength:dc_bytes options:MTLResourceStorageModeShared];
            if (!buf_dA || !buf_dC || !buf_dC_ref) return -120;
            auto *dA = static_cast<double *>(buf_dA.contents);
            auto *dC = static_cast<double *>(buf_dC.contents);
            auto *dCref = static_cast<double *>(buf_dC_ref.contents);
            for (int c = 0; c < dk; ++c) {
                for (int r = 0; r < dn; ++r) dA[(size_t)c * (size_t)ld + (size_t)r] = std::sin((double)(r * 5 + c * 7)) * 0.5;
                for (int r = dn; r < ld; ++r) dA[(size_t)c * (size_t)ld + (size_t)r] = NAN;
            }

            for (int si = 0; si < 7; ++si) {
                ozaki_metal_gemm_options_t opt;
                ozaki_metal_gemm_options_init(&opt);
                opt.backend = OZAKI_BACKEND_METAL;
                opt.s = dsyrk_ss[si];
                opt.scale_mode = OZAKI_SCALE_FAST;
                opt.crt_mode = OZAKI_CRT_LIMB16;

                /* ColMajor: poison strict upper triangle with NaN canaries! */
                for (int c = 0; c < dn; ++c) {
                    for (int r = 0; r < c; ++r) {
                        uint64_t nan_bits = 0x7FF8000000000001ULL + (uint64_t)(r * 257 + c);
                        double nv = 0.0;
                        memcpy(&nv, &nan_bits, sizeof(double));
                        dC[(size_t)c * (size_t)ld + (size_t)r] = nv;
                        dCref[(size_t)c * (size_t)ld + (size_t)r] = 0.0; /* finite for full GEMM ref */
                    }
                    for (int r = c; r < dn; ++r) {
                        const double v = std::cos((double)(r * 3 + c * 11)) * 0.3;
                        dC[(size_t)c * (size_t)ld + (size_t)r] = v;
                        dCref[(size_t)c * (size_t)ld + (size_t)r] = v;
                    }
                    for (int r = dn; r < ld; ++r) {
                        dC[(size_t)c * (size_t)ld + (size_t)r] = NAN;
                        dCref[(size_t)c * (size_t)ld + (size_t)r] = NAN;
                    }
                }
                if (ozaki_metal_dsyrk_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, dn, dk,
                        -1.0, {buf_dA, 0, ld}, 1.0, {buf_dC, 0, ld}, &opt, nullptr) != 0) {
                    return -130 - ni * 7 - si;
                }
                if (ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, dn, dn, dk,
                        -1.0, {buf_dA, 0, ld}, {buf_dA, 0, ld}, 1.0, {buf_dC_ref, 0, ld},
                        &opt, nullptr) != 0) {
                    return -160 - ni * 7 - si;
                }
                /* Verify lower triangle bit-exact vs full GEMM AND strict upper NaN payloads intact! */
                for (int c = 0; c < dn; ++c) {
                    for (int r = 0; r < c; ++r) {
                        uint64_t expected = 0x7FF8000000000001ULL + (uint64_t)(r * 257 + c);
                        uint64_t got = 0;
                        memcpy(&got, &dC[(size_t)c * (size_t)ld + (size_t)r], sizeof(double));
                        if (got != expected) return -190 - ni * 7 - si;
                    }
                    for (int r = c; r < dn; ++r) {
                        if (memcmp(&dC[(size_t)c * (size_t)ld + (size_t)r],
                                   &dCref[(size_t)c * (size_t)ld + (size_t)r], sizeof(double)) != 0) {
                            return -212 - ni * 7 - si;
                        }
                    }
                }
            }
        }

        /* 3. Single-CB async deferred submit: finite parity + non-finite METAL & AUTO */
        {
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 16;
            opt.scale_mode = OZAKI_SCALE_FAST;
            opt.crt_mode = OZAKI_CRT_LIMB16;

            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) Cp[i] = Cref[i] = std::cos((double)(i * 5 + 2)) * 0.4;
            ozaki_metal_async_job *job = nullptr;
            if (ozaki_metal_async_gemm_submit_single_cb(
                    ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                    -1.0, {buf_A, 0, M}, {buf_Bt, 0, K}, 1.0, {buf_C, 0, M}, &opt, &job) != 0 || !job) {
                return -210;
            }
            if (ozaki_metal_async_gemm_wait(job, nullptr) != 0) return -211;
            if (ozaki_metal_dgemm_blas_buffers_sync(
                    ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                    -1.0, {buf_A, 0, M}, {buf_Bt, 0, K}, 1.0, {buf_C_ref, 0, M}, &opt, nullptr) != 0) {
                return -212;
            }
            if (memcmp(Cp, Cref, c_bytes) != 0) return -213;

            /* Non-finite C under explicit METAL returns OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE from wait, C untouched */
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) Cp[i] = (double)(i + 7);
            Cp[M * N / 2] = NAN;
            memcpy(Cref, Cp, c_bytes);
            job = nullptr;
            if (ozaki_metal_async_gemm_submit_single_cb(
                    ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                    -1.0, {buf_A, 0, M}, {buf_Bt, 0, K}, 1.0, {buf_C, 0, M}, &opt, &job) != 0 || !job) {
                return -214;
            }
            const int nf_wait_rc = ozaki_metal_async_gemm_wait(job, nullptr);
            if (nf_wait_rc != OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE) return -215;
            if (memcmp(Cp, Cref, c_bytes) != 0) return -216;
        }

        /* 4. Wave 3 tests:
         *  (a) Tall-skinny update_strip (m=192 > 2*p=128 -> unswapped, in_b_slot==false)
         *      followed by swapped submit_right & submit_right_single_cb (nr=128 -> cross-slot
         *      reuse_b_from_a_slot) with c_known_finite=true and out_c_nonfinite tracking.
         *  (b) Even-ld (16B uint4 ep.pad0==1) DSYRK via update_rr with c_known_finite=true,
         *      strict upper NaN canary preservation, and out_c_nonfinite==false.
         *  (c) Exact output-overflow detection (out_c_nonfinite==true) across update_strip,
         *      submit_right, and update_rr when finite inputs overflow to Inf. */
        {
            const int m = 192, p_strip = 64, nr = 128, k = 64, ld = 196; /* even ld => uint4 path */
            const size_t l21_bytes = (size_t)ld * (size_t)k * sizeof(double);
            const size_t us_bytes  = (size_t)k * (size_t)p_strip * sizeof(double);
            const size_t ur_bytes  = (size_t)k * (size_t)nr * sizeof(double);
            const size_t cs_bytes  = (size_t)ld * (size_t)p_strip * sizeof(double);
            const size_t cr_bytes  = (size_t)ld * (size_t)nr * sizeof(double);
            const size_t rr_bytes  = (size_t)ld * (size_t)m * sizeof(double);

            id<MTLBuffer> bL21 = [dev newBufferWithLength:l21_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bUs  = [dev newBufferWithLength:us_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bUr  = [dev newBufferWithLength:ur_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCs  = [dev newBufferWithLength:cs_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCsR = [dev newBufferWithLength:cs_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCr  = [dev newBufferWithLength:cr_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCrR = [dev newBufferWithLength:cr_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bRr  = [dev newBufferWithLength:rr_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bRrR = [dev newBufferWithLength:rr_bytes  options:MTLResourceStorageModeShared];
            if (!bL21 || !bUs || !bUr || !bCs || !bCsR || !bCr || !bCrR || !bRr || !bRrR) return -220;

            auto *L21 = static_cast<double *>(bL21.contents);
            auto *Us  = static_cast<double *>(bUs.contents);
            auto *Ur  = static_cast<double *>(bUr.contents);
            auto *Cs  = static_cast<double *>(bCs.contents);
            auto *CsR = static_cast<double *>(bCsR.contents);
            auto *Cr  = static_cast<double *>(bCr.contents);
            auto *CrR = static_cast<double *>(bCrR.contents);
            auto *Rr  = static_cast<double *>(bRr.contents);
            auto *RrR = static_cast<double *>(bRrR.contents);

            for (int c = 0; c < k; ++c) {
                for (int r = 0; r < m; ++r) L21[(size_t)c * (size_t)ld + (size_t)r] = std::sin((double)(r * 3 + c * 7 + 1)) * 0.4;
                for (int r = m; r < ld; ++r) L21[(size_t)c * (size_t)ld + (size_t)r] = NAN;
            }
            for (int i = 0; i < k * p_strip; ++i) Us[i] = std::cos((double)(i * 5 + 3)) * 0.35;
            for (int i = 0; i < k * nr; ++i)      Ur[i] = std::sin((double)(i * 11 + 2)) * 0.35;
            for (int c = 0; c < p_strip; ++c) {
                for (int r = 0; r < m; ++r) Cs[(size_t)c * (size_t)ld + (size_t)r] = CsR[(size_t)c * (size_t)ld + (size_t)r] = std::cos((double)(r + c * 13)) * 0.2;
                for (int r = m; r < ld; ++r) Cs[(size_t)c * (size_t)ld + (size_t)r] = CsR[(size_t)c * (size_t)ld + (size_t)r] = NAN;
            }
            for (int c = 0; c < nr; ++c) {
                for (int r = 0; r < m; ++r) Cr[(size_t)c * (size_t)ld + (size_t)r] = CrR[(size_t)c * (size_t)ld + (size_t)r] = std::sin((double)(r * 2 + c * 9)) * 0.25;
                for (int r = m; r < ld; ++r) Cr[(size_t)c * (size_t)ld + (size_t)r] = CrR[(size_t)c * (size_t)ld + (size_t)r] = NAN;
            }

            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 16;
            opt.scale_mode = OZAKI_SCALE_FAST;
            opt.crt_mode = OZAKI_CRT_LIMB16;

            /* (a1) Cross-slot LU lease: unswapped update_strip + swapped submit_right */
            {
                bool strip_nf = true, right_nf = true;
                OzakiMetalL21Lease lease(ctx);
                if (lease.update_strip(OZAKI_NO_TRANS, m, p_strip, k,
                                       {bL21, 0, ld}, {bUs, 0, k}, {bCs, 0, ld},
                                       &opt, true, true, &strip_nf) != 0 || strip_nf) {
                    return -221;
                }
                ozaki_metal_async_job *job = nullptr;
                if (lease.submit_right(m, nr, k, {bL21, 0, ld}, {bUr, 0, k}, {bCr, 0, ld},
                                       &opt, &job, true) != 0 || !job) {
                    return -222;
                }
                if (ozaki_metal_async_gemm_wait_ex(job, nullptr, &right_nf) != 0 || right_nf) {
                    return -223;
                }
                if (ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, p_strip, k,
                        -1.0, {bL21, 0, ld}, {bUs, 0, k}, 1.0, {bCsR, 0, ld}, &opt, nullptr) != 0 ||
                    ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, nr, k,
                        -1.0, {bL21, 0, ld}, {bUr, 0, k}, 1.0, {bCrR, 0, ld}, &opt, nullptr) != 0) {
                    return -224;
                }
                for (int c = 0; c < p_strip; ++c) {
                    if (memcmp(Cs + (size_t)c * (size_t)ld, CsR + (size_t)c * (size_t)ld,
                               (size_t)m * sizeof(double)) != 0) return -225;
                }
                for (int c = 0; c < nr; ++c) {
                    if (memcmp(Cr + (size_t)c * (size_t)ld, CrR + (size_t)c * (size_t)ld,
                               (size_t)m * sizeof(double)) != 0) return -226;
                }
            }

            /* (a2) Cross-slot LU lease: unswapped update_strip + swapped submit_right_single_cb */
            {
                bool strip_nf = true, right_nf = true;
                OzakiMetalL21Lease lease(ctx);
                if (lease.update_strip(OZAKI_NO_TRANS, m, p_strip, k,
                                       {bL21, 0, ld}, {bUs, 0, k}, {bCs, 0, ld},
                                       &opt, true, true, &strip_nf) != 0 || strip_nf) {
                    return -227;
                }
                ozaki_metal_async_job *job = nullptr;
                if (lease.submit_right_single_cb(m, nr, k, {bL21, 0, ld}, {bUr, 0, k}, {bCr, 0, ld},
                                                 &opt, &job, true) != 0 || !job) {
                    return -228;
                }
                if (ozaki_metal_async_gemm_wait_ex(job, nullptr, &right_nf) != 0 || right_nf) {
                    return -229;
                }
                if (ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, nr, k,
                        -1.0, {bL21, 0, ld}, {bUr, 0, k}, 1.0, {bCrR, 0, ld}, &opt, nullptr) != 0) {
                    return -230;
                }
                for (int c = 0; c < nr; ++c) {
                    if (memcmp(Cr + (size_t)c * (size_t)ld, CrR + (size_t)c * (size_t)ld,
                               (size_t)m * sizeof(double)) != 0) return -231;
                }
            }

            /* (b) Even-ld Cholesky lease: update_strip + update_rr (uint4 ep.pad0==1) with NaN upper canary */
            {
                for (int c = 0; c < m; ++c) {
                    for (int r = 0; r < c; ++r) {
                        uint64_t nb = 0x7FF8000000001001ULL + (uint64_t)(r * 131 + c);
                        memcpy(&Rr[(size_t)c * (size_t)ld + (size_t)r], &nb, sizeof(double));
                        RrR[(size_t)c * (size_t)ld + (size_t)r] = 0.0;
                    }
                    for (int r = c; r < m; ++r) {
                        const double v = std::sin((double)(r * 7 + c * 5)) * 0.3;
                        Rr[(size_t)c * (size_t)ld + (size_t)r] = RrR[(size_t)c * (size_t)ld + (size_t)r] = v;
                    }
                    for (int r = m; r < ld; ++r) {
                        Rr[(size_t)c * (size_t)ld + (size_t)r] = RrR[(size_t)c * (size_t)ld + (size_t)r] = NAN;
                    }
                }
                bool rp_nf = true, rr_nf = true;
                OzakiMetalL21Lease lease(ctx);
                if (lease.update_strip(OZAKI_TRANS, m, p_strip, k,
                                       {bL21, 0, ld}, {bL21, 0, ld}, {bCs, 0, ld},
                                       &opt, true, true, &rp_nf) != 0 || rp_nf) {
                    return -232;
                }
                if (lease.update_rr(m, k, {bL21, 0, ld}, {bRr, 0, ld}, &opt, true, &rr_nf) != 0 || rr_nf) {
                    return -233;
                }
                if (ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, m, m, k,
                        -1.0, {bL21, 0, ld}, {bL21, 0, ld}, 1.0, {bRrR, 0, ld}, &opt, nullptr) != 0) {
                    return -234;
                }
                for (int c = 0; c < m; ++c) {
                    for (int r = 0; r < c; ++r) {
                        uint64_t expected = 0x7FF8000000001001ULL + (uint64_t)(r * 131 + c);
                        uint64_t got = 0;
                        memcpy(&got, &Rr[(size_t)c * (size_t)ld + (size_t)r], sizeof(double));
                        if (got != expected) return -235;
                    }
                    for (int r = c; r < m; ++r) {
                        if (memcmp(&Rr[(size_t)c * (size_t)ld + (size_t)r],
                                   &RrR[(size_t)c * (size_t)ld + (size_t)r], sizeof(double)) != 0) {
                            return -236;
                        }
                    }
                }
            }

            /* (c) Output-overflow detection (out_c_nonfinite == true) on finite inputs producing Inf */
            {
                L21[0] = 1.0e155;
                Us[0]  = 1.0e155;
                Ur[0]  = 1.0e155;
                Cs[0]  = 0.0;
                Cr[0]  = 0.0;
                Rr[0]  = 0.0;
                bool strip_nf = false, right_nf = false, rr_nf = false;
                OzakiMetalL21Lease lease(ctx);
                if (lease.update_strip(OZAKI_NO_TRANS, m, p_strip, k,
                                       {bL21, 0, ld}, {bUs, 0, k}, {bCs, 0, ld},
                                       &opt, true, true, &strip_nf) != 0 || !strip_nf) {
                    return -237;
                }
                ozaki_metal_async_job *job = nullptr;
                if (lease.submit_right(m, nr, k, {bL21, 0, ld}, {bUr, 0, k}, {bCr, 0, ld},
                                       &opt, &job, true) != 0 || !job) {
                    return -238;
                }
                if (ozaki_metal_async_gemm_wait_ex(job, nullptr, &right_nf) != 0 || !right_nf) {
                    return -239;
                }
                if (ozaki_metal_dsyrk_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, m, k,
                        -1.0, {bL21, 0, ld}, 1.0, {bRr, 0, ld}, &opt, nullptr, true, &rr_nf) != 0 ||
                    !rr_nf) {
                    return -240;
                }
            }

            /* (d) Wave 3b: TIMELINE_STAGES out_c_nonfinite==false + odd-M/non-16-N ColMajor
             * coalesced const_colmajor_ep_pow2 bit-exact parity across s=14..18 & beta={0,1,-1}. */
            {
                L21[0] = 0.25; Us[0] = 0.25; Ur[0] = 0.25;
                Cs[0] = 0.1; Cr[0] = 0.1;
                ozaki_metal_gemm_options_t opt_st = opt;
                opt_st.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
                bool stages_nf = true;
                if (ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, nr, k,
                        -1.0, {bL21, 0, ld}, {bUr, 0, k}, 1.0, {bCr, 0, ld},
                        &opt_st, nullptr, true, &stages_nf) != 0 || stages_nf) {
                    return -241;
                }
                const int om = 195, on = 68, ok = 40, old = 199; /* om > 2*on => unswapped ColMajor */
                const size_t oa_b = (size_t)old * (size_t)ok * sizeof(double);
                const size_t ob_b = (size_t)ok * (size_t)on * sizeof(double);
                const size_t oc_b = (size_t)old * (size_t)on * sizeof(double);
                id<MTLBuffer> boA = [dev newBufferWithLength:oa_b options:MTLResourceStorageModeShared];
                id<MTLBuffer> boB = [dev newBufferWithLength:ob_b options:MTLResourceStorageModeShared];
                id<MTLBuffer> boC = [dev newBufferWithLength:oc_b options:MTLResourceStorageModeShared];
                id<MTLBuffer> boR = [dev newBufferWithLength:oc_b options:MTLResourceStorageModeShared];
                if (!boA || !boB || !boC || !boR) return -242;
                auto *oA = static_cast<double *>(boA.contents);
                auto *oB = static_cast<double *>(boB.contents);
                auto *oC = static_cast<double *>(boC.contents);
                auto *oR = static_cast<double *>(boR.contents);
                for (int c = 0; c < ok; ++c) {
                    for (int r = 0; r < om; ++r) oA[(size_t)c * (size_t)old + (size_t)r] = std::sin((double)(r * 5 + c * 3 + 1)) * 0.4;
                    for (int r = om; r < old; ++r) oA[(size_t)c * (size_t)old + (size_t)r] = NAN;
                }
                for (int i = 0; i < ok * on; ++i) oB[i] = std::cos((double)(i * 7 + 2)) * 0.35;
                const double betas[3] = {0.0, 1.0, -1.0};
                const int col_ss[9] = {9, 10, 11, 12, 14, 15, 16, 17, 18};
                for (int csi = 0; csi < 9; ++csi) {
                    const int s_cur = col_ss[csi];
                    for (int bi = 0; bi < 3; ++bi) {
                        for (int c = 0; c < on; ++c) {
                            for (int r = 0; r < om; ++r) {
                                const double v = (bi == 0) ? NAN : std::sin((double)(r * 3 + c * 11)) * 0.2;
                                oC[(size_t)c * (size_t)old + (size_t)r] = v;
                                oR[(size_t)c * (size_t)old + (size_t)r] = v;
                            }
                            for (int r = om; r < old; ++r) {
                                oC[(size_t)c * (size_t)old + (size_t)r] = NAN;
                                oR[(size_t)c * (size_t)old + (size_t)r] = NAN;
                            }
                        }
                        ozaki_metal_gemm_options_t opt_c;
                        ozaki_metal_gemm_options_init(&opt_c);
                        opt_c.backend = OZAKI_BACKEND_METAL;
                        opt_c.s = s_cur;
                        opt_c.scale_mode = OZAKI_SCALE_FAST;
                        opt_c.crt_mode = OZAKI_CRT_LIMB16;
                        bool col_nf = true;
                        if (ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, om, on, ok,
                                -1.0, {boA, 0, old}, {boB, 0, ok}, betas[bi], {boC, 0, old},
                                &opt_c, nullptr, false, &col_nf) != 0 || col_nf) {
                            return -243;
                        }
                        /* Compare against ACCU (hits scalar crt_limb16_epilogue_u2 on ColMajor)
                         * using exact FAST reference via RowMajor transpose! */
                        if (ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, on, om, ok,
                                -1.0, {boB, 0, ok}, {boA, 0, old}, betas[bi], {boR, 0, old},
                                &opt_c, nullptr) != 0) {
                            return -244;
                        }
                        for (int c = 0; c < on; ++c) {
                            if (memcmp(oC + (size_t)c * (size_t)old, oR + (size_t)c * (size_t)old,
                                       (size_t)om * sizeof(double)) != 0) {
                                return -245;
                            }
                            for (int r = om; r < old; ++r) {
                                if (!std::isnan(oC[(size_t)c * (size_t)old + (size_t)r])) return -246;
                            }
                        }
                    }
                }
                /* Also verify out_c_nonfinite == true overflow detection on s=10 (vec4_ep_pow2,
                 * vec4_ep_pow2_upper, and colmajor_ep_pow2) */
                {
                    ozaki_metal_gemm_options_t opt_s10;
                    ozaki_metal_gemm_options_init(&opt_s10);
                    opt_s10.backend = OZAKI_BACKEND_METAL;
                    opt_s10.s = 10;
                    opt_s10.scale_mode = OZAKI_SCALE_FAST;
                    opt_s10.crt_mode = OZAKI_CRT_LIMB16;
                    oA[0] = 1.0e155; oB[0] = 1.0e155; oC[0] = 0.0;
                    bool nf_col = false;
                    if (ozaki_metal_dgemm_blas_buffers_sync(
                            ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, om, on, ok,
                            -1.0, {boA, 0, old}, {boB, 0, ok}, 1.0, {boC, 0, old},
                            &opt_s10, nullptr, false, &nf_col) != 0 || !nf_col) {
                        return -247;
                    }
                    L21[0] = 1.0e155; Rr[0] = 0.0;
                    bool nf_syrk = false;
                    if (ozaki_metal_dsyrk_buffers_sync(
                            ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, m, k,
                            -1.0, {bL21, 0, ld}, 1.0, {bRr, 0, ld},
                            &opt_s10, nullptr, true, &nf_syrk) != 0 || !nf_syrk) {
                        return -248;
                    }
                }
            }
        }

        /* 6. Direct MTLBuffer strided-batched entry point (zero IOMMU re-wiring, non-zero offset,
         *    multi-chunk fused tail-NaN preservation, Private buffer & aliased-C rejection) */
        {
            const int B = 12, Bm = 64, Bn = 64, Bk = 64;
            const size_t mat = (size_t)Bm * (size_t)Bn;
            const size_t off_bytes = 64u; /* non-zero 16B-aligned offset */
            const size_t buf_bytes = off_bytes + (size_t)B * mat * sizeof(double);
            id<MTLBuffer> bA = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPriv = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModePrivate];
            if (!bA || !bB || !bC || !bPriv) return -320;
            auto *pA = reinterpret_cast<double *>(static_cast<uint8_t *>(bA.contents) + off_bytes);
            auto *pB = reinterpret_cast<double *>(static_cast<uint8_t *>(bB.contents) + off_bytes);
            auto *pC = reinterpret_cast<double *>(static_cast<uint8_t *>(bC.contents) + off_bytes);
            for (size_t i = 0; i < (size_t)B * mat; ++i) {
                pA[i] = std::sin((double)(i * 7u + 1u)) * 0.75;
                pB[i] = std::cos((double)(i * 11u + 3u)) * 0.75;
            }
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 16;
            ozaki_metal_gemm_info_t binfo = {};
            if (ozaki_metal_dgemm_strided_batched_mtl_buffers(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    Bm, Bn, Bk, 1.0,
                    (__bridge void *)bA, off_bytes, Bk, (int64_t)mat,
                    (__bridge void *)bB, off_bytes, Bn, (int64_t)mat,
                    0.0, (__bridge void *)bC, off_bytes, Bn, (int64_t)mat,
                    B, &opt, &binfo) != 0) return -321;
            if (binfo.packed_a != 0 || binfo.packed_b != 0 || binfo.packed_c != 0) return -322;
            std::vector<double> cref(mat, 0.0);
            for (int b = 0; b < B; ++b) {
                if (ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         Bm, Bn, Bk, 1.0, pA + (size_t)b * mat, Bk,
                                         pB + (size_t)b * mat, Bn, 0.0, cref.data(), Bn,
                                         16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                         OZAKI_ENCODE_U32_BITOPS, 0) != 0) return -323;
                if (memcmp(pC + (size_t)b * mat, cref.data(), mat * sizeof(double)) != 0) return -324;
            }
            /* Reject Private buffer */
            if (ozaki_metal_dgemm_strided_batched_mtl_buffers(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    Bm, Bn, Bk, 1.0,
                    (__bridge void *)bPriv, off_bytes, Bk, (int64_t)mat,
                    (__bridge void *)bB, off_bytes, Bn, (int64_t)mat,
                    0.0, (__bridge void *)bC, off_bytes, Bn, (int64_t)mat,
                    B, &opt, &binfo) != -1) return -325;
            /* Reject aliased C */
            if (ozaki_metal_dgemm_strided_batched_mtl_buffers(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    Bm, Bn, Bk, 1.0,
                    (__bridge void *)bA, off_bytes, Bk, (int64_t)mat,
                    (__bridge void *)bB, off_bytes, Bn, (int64_t)mat,
                    0.0, (__bridge void *)bC, off_bytes, Bn, 0,
                    B, &opt, &binfo) != -1) return -326;
            /* Multi-chunk fused tail-chunk NaN check leaves ALL C untouched */
            setenv("OZAKI_BATCHED_MAX_WS_MB", "2", 1);
            std::vector<double> csnap((size_t)B * mat);
            memcpy(csnap.data(), pC, csnap.size() * sizeof(double));
            pA[(size_t)(B - 1) * mat + 5u] = NAN;
            const int nf_rc = ozaki_metal_dgemm_strided_batched_mtl_buffers(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                Bm, Bn, Bk, 1.0,
                (__bridge void *)bA, off_bytes, Bk, (int64_t)mat,
                (__bridge void *)bB, off_bytes, Bn, (int64_t)mat,
                0.5, (__bridge void *)bC, off_bytes, Bn, (int64_t)mat,
                B, &opt, &binfo);
            unsetenv("OZAKI_BATCHED_MAX_WS_MB");
            if (nf_rc != -1 || memcmp(pC, csnap.data(), csnap.size() * sizeof(double)) != 0) return -327;

            /* 6b. Extended strided_batched_mtl_buffers parity sweep across
             * N in {17, 32, 64, 96, 128, 192, 256, 320, 512}, B in {1, 3, 16, 64},
             * s in {8, 10, 14, 16}, all 8 layouts, SLC overlap, and METAL + AUTO. */
            const struct {
                int N, B, s;
                ozaki_order_t ord;
                ozaki_transpose_t tA, tB;
                int use_auto;
                int use_slc_ov;
            } mtl_cases[] = {
                { 17,  1,  8, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0},
                { 17, 64, 14, OZAKI_COL_MAJOR, OZAKI_TRANS,    OZAKI_NO_TRANS, 1, 0},
                { 32, 16, 10, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,    1, 0},
                { 64,  3, 16, OZAKI_COL_MAJOR, OZAKI_TRANS,    OZAKI_TRANS,    0, 0},
                { 96, 16, 14, OZAKI_ROW_MAJOR, OZAKI_TRANS,    OZAKI_NO_TRANS, 1, 1},
                {128, 64, 16, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 1, 1},
                {192, 16, 14, OZAKI_ROW_MAJOR, OZAKI_TRANS,    OZAKI_TRANS,    0, 1},
                {256, 16, 14, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,    1, 1},
                {320,  3, 10, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 1, 0},
                {512,  3, 16, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 1, 0},
            };
            for (size_t ci = 0; ci < sizeof(mtl_cases) / sizeof(mtl_cases[0]); ++ci) {
                const int N = mtl_cases[ci].N;
                const int Bc = mtl_cases[ci].B;
                const int sc = mtl_cases[ci].s;
                const size_t msz = (size_t)N * (size_t)N;
                const size_t tsz = (size_t)Bc * msz;
                const size_t off_c = 128u;
                id<MTLBuffer> mbA = [dev newBufferWithLength:off_c + tsz * sizeof(double)
                                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> mbB = [dev newBufferWithLength:off_c + tsz * sizeof(double)
                                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> mbC = [dev newBufferWithLength:off_c + tsz * sizeof(double)
                                                     options:MTLResourceStorageModeShared];
                if (!mbA || !mbB || !mbC) return -330 - (int)ci;
                auto *dA = reinterpret_cast<double *>(static_cast<uint8_t *>(mbA.contents) + off_c);
                auto *dB = reinterpret_cast<double *>(static_cast<uint8_t *>(mbB.contents) + off_c);
                auto *dC = reinterpret_cast<double *>(static_cast<uint8_t *>(mbC.contents) + off_c);
                for (size_t i = 0; i < tsz; ++i) {
                    dA[i] = std::sin((double)((i + ci * 13u) * 5u + 1u)) * 0.75;
                    dB[i] = std::cos((double)((i + ci * 17u) * 7u + 3u)) * 0.75;
                }
                memset(dC, 0xCC, tsz * sizeof(double));
                if (mtl_cases[ci].use_slc_ov) {
                    setenv("OZAKI_BATCHED_SLC_MB", "4", 1);
                    setenv("OZAKI_BATCHED_OVERLAP", "1", 1);
                }
                ozaki_metal_gemm_options_t opt_c;
                ozaki_metal_gemm_options_init(&opt_c);
                opt_c.s = sc;
                opt_c.backend = mtl_cases[ci].use_auto ? OZAKI_BACKEND_AUTO : OZAKI_BACKEND_METAL;
                if (mtl_cases[ci].use_auto) opt_c.auto_min_flops = 1;
                ozaki_metal_gemm_info_t cinfo = {};
                const int rc_c = ozaki_metal_dgemm_strided_batched_mtl_buffers(
                    ctx, mtl_cases[ci].ord, mtl_cases[ci].tA, mtl_cases[ci].tB,
                    N, N, N, 1.0,
                    (__bridge void *)mbA, off_c, N, (int64_t)msz,
                    (__bridge void *)mbB, off_c, N, (int64_t)msz,
                    0.0, (__bridge void *)mbC, off_c, N, (int64_t)msz,
                    Bc, &opt_c, &cinfo);
                if (mtl_cases[ci].use_slc_ov) {
                    unsetenv("OZAKI_BATCHED_SLC_MB");
                    unsetenv("OZAKI_BATCHED_OVERLAP");
                }
                if (rc_c != 0 || cinfo.actual_backend != OZAKI_BACKEND_METAL ||
                    (Bc >= 2 && (cinfo.packed_a != 0 || cinfo.packed_b != 0 || cinfo.packed_c != 0))) {
                    return -350 - (int)ci;
                }
                ozaki_metal_gemm_options_t opt_r;
                ozaki_metal_gemm_options_init(&opt_r);
                opt_r.backend = OZAKI_BACKEND_METAL;
                opt_r.s = sc;
                std::vector<double> ref_m(msz, 0.0);
                for (int b = 0; b < Bc; ++b) {
                    if (ozaki_metal_dgemm_blas(
                            ctx, mtl_cases[ci].ord, mtl_cases[ci].tA, mtl_cases[ci].tB,
                            N, N, N, 1.0, dA + (size_t)b * msz, N, dB + (size_t)b * msz, N,
                            0.0, ref_m.data(), N, &opt_r, nullptr) != 0) {
                        return -370 - (int)ci;
                    }
                    if (memcmp(dC + (size_t)b * msz, ref_m.data(), msz * sizeof(double)) != 0) {
                        return -390 - (int)ci;
                    }
                }
            }
        }
    }
    return 0;
}
#endif
