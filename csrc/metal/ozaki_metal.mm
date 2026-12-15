#include "ozaki_metal_gemm_encode.h"
#include "ozaki_mxp.h"
#include "ozaki_zmxp.h"
#include "ozaki_smirnov.h"
#include <unordered_map>

using namespace ozaki::gemm;

static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232);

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

static int probe_int8_lowbit_exact_gt24(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev || !ctx->queue || !ctx->pso_gemm_raw) {
        return 0;
    }
    const int M = ctx->tile.sm;
    const int N = ctx->tile.sn;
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
    if (!cb || !ozaki_metal_encode_raw_k_block(cb, ctx->pso_gemm_raw, ctx->tile.sm, ctx->tile.sn,
                                             ctx->tile.nsg, 1, bufA, bufB, bufC, gp)) return 0;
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
                    if (!cb_raw || !ozaki_metal_encode_raw_k_block(
                            cb_raw, pso_raw, tile.sm, tile.sn, tile.nsg, kBatch, bufA, bufB, bufRaw, gp_blk)) {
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
                                                     bufA, bufB, bufC, bufM, gp_base, nil, ProductMode::Write, false, bufRaw)) {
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
                                                     bufA, bufB, bufC, bufM, gp_base, nil, ProductMode::Write, false)) {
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
                                                     bufA, bufB, bufC, bufM, gp_base, bufStatus, ProductMode::Write, false)) {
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
                                                     bufA, bufB, bufC, bufM, gp_base, bufStatus, ProductMode::Write, false)) {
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
        std::string gemm_src, enc_src, crt_src, err;
        if (!ozaki_mtl::load_source(shader_dir, "ozaki_gemm_mpp.metal", gemm_src, &err) ||
            !ozaki_mtl::load_source(shader_dir, "ozaki_encode.metal", enc_src, &err) ||
            !ozaki_mtl::load_source(shader_dir, "ozaki_crt.metal", crt_src, &err)) {
            set_err(err);
            return nullptr;
        }

        OzakiMetalCompileLease compile_lease;
        NSDictionary<NSString *, NSObject *> *gemm_macros = @{
            @"OZAKI_TILE_SM": @(sm),
            @"OZAKI_TILE_SN": @(sn),
            @"OZAKI_TILE_NSG": @(nsg),
        };
        id<MTLLibrary> lib_gemm = ozaki_mtl::compile(dev, gemm_src, gemm_macros, &err);
        if (!lib_gemm) { set_err("gemm_mpp compile: " + err); return nullptr; }
        id<MTLLibrary> lib_enc = ozaki_mtl::compile(dev, enc_src, nil, &err);
        if (!lib_enc) { set_err("encode compile: " + err); return nullptr; }
        id<MTLLibrary> lib_crt = ozaki_mtl::compile(dev, crt_src, nil, &err);
        if (!lib_crt) { set_err("crt compile: " + err); return nullptr; }

        auto make_pso = [&](id<MTLLibrary> lib, const char *name) -> id<MTLComputePipelineState> {
            return ozaki_mtl::pipeline(dev, lib, name, &err);
        };
        auto make_optional_pso = [&](id<MTLLibrary> lib, const char *name) -> id<MTLComputePipelineState> {
            return ozaki_mtl::pipeline(dev, lib, name);
        };

        ozaki_metal_ctx_t *ctx = new (std::nothrow) ozaki_metal_ctx_t(std::move(compile_lease));
        if (!ctx) { set_err("Cannot allocate the Metal context"); return nullptr; }
        ctx->resource_profile = resource_profile;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->stage_counters_available = has_stage_timestamps(dev);
        ctx->shader_dir = shader_dir;

        // Validate the same required entry points for both geometries.
        // Missing aligned accumulation falls back to the strided kernel.
        auto load_tile = [&](ActiveTile &tile, id<MTLLibrary> lib, int m, int n, int groups) {
            tile.sm = m;
            tile.sn = n;
            tile.nsg = groups;
            tile.library = lib;
            tile.pso_raw_block = make_pso(lib, "mpp_int8_gemm_raw_block");
            tile.pso_raw_block_aligned = make_pso(lib, "mpp_int8_gemm_raw_block_aligned");
            tile.pso_mod_u8 = make_pso(lib, "mpp_int8_gemm_mod_u8");
            tile.pso_mod_u8_guarded = make_pso(lib, "mpp_int8_gemm_mod_u8_guarded");
            tile.pso_mod_u8_aligned = make_pso(lib, "mpp_int8_gemm_mod_u8_aligned");
            tile.pso_mod_u8_aligned_guarded = make_pso(lib, "mpp_int8_gemm_mod_u8_aligned_guarded");
            tile.pso_mod_u8_aligned_accum = make_optional_pso(lib, "mpp_int8_gemm_mod_u8_aligned_accum");
            tile.pso_mod_u8_aligned_accum_guarded = make_optional_pso(lib, "mpp_int8_gemm_mod_u8_aligned_accum_guarded");
            tile.pso_mod_u8_syrk_lower = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_lower");
            tile.pso_mod_u8_syrk_lower_guarded = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_lower_guarded");
            tile.pso_mod_u8_syrk_lower_aligned = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_lower_aligned");
            tile.pso_mod_u8_syrk_lower_aligned_guarded = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded");
            tile.pso_mod_u8_syrk_upper = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_upper");
            tile.pso_mod_u8_syrk_upper_guarded = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_upper_guarded");
            tile.pso_mod_u8_syrk_upper_aligned = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_upper_aligned");
            tile.pso_mod_u8_syrk_upper_aligned_guarded = make_pso(lib, "mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded");
            return tile.pso_raw_block && tile.pso_raw_block_aligned &&
                   tile.pso_mod_u8 && tile.pso_mod_u8_guarded &&
                   tile.pso_mod_u8_aligned && tile.pso_mod_u8_aligned_guarded &&
                   tile.pso_mod_u8_syrk_lower && tile.pso_mod_u8_syrk_lower_guarded &&
                   tile.pso_mod_u8_syrk_lower_aligned && tile.pso_mod_u8_syrk_lower_aligned_guarded &&
                   tile.pso_mod_u8_syrk_upper && tile.pso_mod_u8_syrk_upper_guarded &&
                   tile.pso_mod_u8_syrk_upper_aligned && tile.pso_mod_u8_syrk_upper_aligned_guarded;
        };

        ctx->pso_gemm_raw                        = make_pso(lib_gemm, "mpp_int8_gemm_raw");
        const bool tile_ok = load_tile(ctx->tile, lib_gemm, sm, sn, nsg);
        ctx->pso_reduce_i32                      = make_pso(lib_gemm, "reduce_i32_to_mod_u8");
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
        ctx->pso_crt_limb16_epilogue             = make_pso(lib_crt, "crt_limb16_epilogue_u2");
        ctx->pso_crt_limb16_epilogue_guarded     = make_pso(lib_crt, "crt_limb16_epilogue_guarded_u2");
        ctx->pso_crt_limb16_epilogue_lower         = make_pso(lib_crt, "crt_limb16_epilogue_lower_u2");
        ctx->pso_crt_limb16_epilogue_lower_guarded = make_pso(lib_crt, "crt_limb16_epilogue_lower_guarded_u2");
        ctx->pso_crt_limb16_epilogue_upper         = make_pso(lib_crt, "crt_limb16_epilogue_upper_u2");
        ctx->pso_crt_limb16_epilogue_upper_guarded = make_pso(lib_crt, "crt_limb16_epilogue_upper_guarded_u2");
        ctx->pso_check_finite_lower                = make_pso(lib_crt, "check_finite_lower_u2");
        ctx->pso_check_finite_vec4                 = make_pso(lib_crt, "check_finite_vec4_u2");
        ctx->pso_check_finite_upper_vec4           = make_pso(lib_crt, "check_finite_upper_vec4_u2");

        if (!tile_ok || !ctx->pso_gemm_raw || !ctx->pso_reduce_i32 ||
            !ctx->pso_encode_direct_strided || !ctx->pso_encode_trans_strided ||
            !ctx->pso_encode_direct_vec4 || !ctx->pso_encode_direct_vec4_guarded ||
            !ctx->pso_encode_trans_vec4 || !ctx->pso_encode_trans_vec4_128 ||
            !ctx->pso_encode_trans_vec4_128_guarded ||
            !ctx->pso_encode_trans_vec4_128_kchunk ||
            !ctx->pso_fused_scale_encode_direct || !ctx->pso_fused_scale_encode_direct_128 ||
            !ctx->pso_crt_limb16 || !ctx->pso_crt_limb16_fast || !ctx->pso_crt_limb16_fast_guarded ||
            !ctx->pso_crt_limb16_fast_vec2 || !ctx->pso_crt_limb16_fast_vec2_guarded ||
            !ctx->pso_crt_limb16_epilogue || !ctx->pso_crt_limb16_epilogue_guarded ||
            !ctx->pso_crt_limb16_epilogue_lower || !ctx->pso_crt_limb16_epilogue_lower_guarded ||
            !ctx->pso_crt_limb16_epilogue_upper || !ctx->pso_crt_limb16_epilogue_upper_guarded ||
            !ctx->pso_check_finite_lower || !ctx->pso_check_finite_vec4 ||
            !ctx->pso_check_finite_upper_vec4) {
            set_err(err);
            delete ctx;
            return nullptr;
        }
        ctx->supports_apple10 = supports_apple10;
        ctx->int8_lowbit_exact_gt24 = probe_int8_lowbit_exact_gt24(ctx);
        int prod_kb65536_ok = (ctx->supports_apple10 && ctx->int8_lowbit_exact_gt24)
            ? probe_kblock65536_exact_tile(ctx, ctx->tile) : 0;

        /* Apple10 adaptive tile: 64x64_2sg beats 128x64_4sg across 256..8192 (+43% at 1024^3,
         * +34% on 3840x3840x256 LU trailing, 62.5-63.2 TOPS across 2048/4096/8192 with sw=2
         * and zero L2 cliff). Verify exact 65536 K-block on 64x64_2sg before enabling. */
        if (tile_preset == OZAKI_METAL_TILE_AUTO && supports_apple10) {
            NSDictionary<NSString *, NSObject *> *gemm_64x64_macros = @{
                @"OZAKI_TILE_SM": @(64),
                @"OZAKI_TILE_SN": @(64),
                @"OZAKI_TILE_NSG": @(2),
            };
            id<MTLLibrary> lib_64x64 = ozaki_mtl::compile(dev, gemm_src, gemm_64x64_macros);
            ActiveTile candidate{};
            if (lib_64x64 && load_tile(candidate, lib_64x64, 64, 64, 2) &&
                prod_kb65536_ok && probe_kblock65536_exact_tile(ctx, candidate)) {
                ctx->tile = std::move(candidate);
            }
        }
        ctx->max_safe_k_block = prod_kb65536_ok ? 65536 : 1024;
        std::string scale_src;
        if (ozaki_mtl::load_source(shader_dir, "ozaki_scaling.metal", scale_src)) {
            id<MTLLibrary> lib_scale = ozaki_mtl::compile(dev, scale_src);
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
    return ctx ? ctx->resource_profile : ozaki_cpu_current_profile();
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
            auto worker = std::make_unique<OzakiAsyncWorker>(ctx->resource_profile);
            ctx->solver_worker = registry.workers.emplace(ctx, std::move(worker)).first->second.get();
        } catch (const std::bad_alloc &) {
            return nullptr;
        }
    }
    return ctx->solver_worker;
}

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

uint64_t ozaki_metal_real_reserved_bytes(ozaki_metal_ctx_t *ctx) {
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return reserved_workspace(ctx);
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
    if (sm) *sm = ctx->tile.sm;
    if (sn) *sn = ctx->tile.sn;
    if (nsg) *nsg = ctx->tile.nsg;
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

id<MTLDevice> ozaki_metal_get_device(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->dev : nil;
}

int ozaki_metal_supports_apple10(const ozaki_metal_ctx_t *ctx) {
    return ctx ? ctx->supports_apple10 : 0;
}

__attribute__((visibility("hidden"))) OzakiMetalVariants *ozaki_metal_get_variants(const ozaki_metal_ctx_t *ctx) {
    return ctx ? &ctx->variants : nullptr;
}

int ozaki_metal_get_zgemm_runtime(
    const ozaki_metal_ctx_t *ctx,
    ozaki_metal_zgemm_runtime_t *out) {
    if (!ctx || !out) return -1;
    const ActiveTile &tile = ctx->tile;
    out->dev = ctx->dev;
    out->queue = ctx->queue;
    out->profile = ctx->resource_profile;
    out->supports_apple10 = ctx->supports_apple10;
    out->max_safe_k_block = ctx->max_safe_k_block;
    out->tile = &tile;
    out->tile_m = tile.sm;
    out->tile_n = tile.sn;
    out->tile_sg = tile.nsg;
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
