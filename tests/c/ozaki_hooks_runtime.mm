#ifndef OZAKI_ENABLE_TEST_HOOKS
#error "Test hooks require the instrumented runtime"
#endif

#include "ozaki_metal_gemm_encode.h"

using namespace ozaki::gemm;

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

int ozaki_metal_scale_cols_rowstrip_for_test(
    int K, int N, const double *B, double log2_budget, int32_t *nu_out, int *workers) {
    std::vector<double> scratch_sum, scratch_max;
    const int rc = cpu_neon_scale_cols_rowstrip(
        K, N, B, N, log2_budget, scratch_sum, scratch_max, nu_out, nullptr);
    if (workers) *workers = N > 0 ? static_cast<int>(scratch_sum.size() / std::min(N, 4096)) : 0;
    return rc;
}
