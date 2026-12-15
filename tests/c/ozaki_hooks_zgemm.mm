#include "ozaki_metal_zgemm_state.h"
#include "ozaki_metal_zgemm_test.h"
#include "ozaki_metal_common.h"
#include <atomic>
#include <unistd.h>

#ifdef OZAKI_ENABLE_TEST_HOOKS

namespace ozaki_zgemm_host {

thread_local int z_test_panel_limit = 0;
thread_local bool z_test_skip_preencode = false;

extern "C" void ozaki_test_z_panel_limit(int rows) { z_test_panel_limit = rows; }
extern "C" void ozaki_test_z_skip_preencode(int skip) { z_test_skip_preencode = skip != 0; }

static std::atomic<int> g_zgemm_test_fail_blocked_cb_countdown{0};

bool z_test_should_fail_blocked_cb(void) {
    int cur = g_zgemm_test_fail_blocked_cb_countdown.load(std::memory_order_acquire);
    while (cur > 0) {
        if (g_zgemm_test_fail_blocked_cb_countdown.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel)) {
            return cur == 1;
        }
    }
    return false;
}

static std::atomic<int> g_zgemm_test_fail_nocopy_wrap{0};

bool z_test_should_fail_nocopy_wrap(void) {
    return g_zgemm_test_fail_nocopy_wrap.load(std::memory_order_acquire) != 0;
}

} // namespace ozaki_zgemm_host

using namespace ozaki_zgemm_host;

int ozaki_metal_zgemm_pressure_retry_for_test(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return 0;
    {
        std::lock_guard<std::mutex> lock(st->mutex);
        if (st->async_in_flight || !ozaki_mtl_ensure_shared_buf(rt.dev, st->buf_A_z, 256)) return 0;
        if (ozaki_metal_simulate_pressure_for_test(1) <= 0 || !st->buf_A_z) return 0;
        st->async_in_flight = true;
    }

    // An async call can keep using the state after releasing its mutex.
    const bool delivered = ozaki_metal_simulate_pressure_for_test(1) > 0;
    bool retained;
    {
        std::lock_guard<std::mutex> lock(st->mutex);
        st->async_in_flight = false;
        retained = st->buf_A_z != nil;
    }
    if (!delivered || !retained) return 0;

    const uint64_t deadline = ozaki_mtl_now_ns() + 2000000000ULL;
    do {
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            if (!st->buf_A_z) return 1;
        }
        usleep(1000);
    } while (ozaki_mtl_now_ns() < deadline);
    return 0;
}

extern "C" void ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(int n) {
    g_zgemm_test_fail_blocked_cb_countdown.store(n, std::memory_order_release);
}

extern "C" void ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(int fail) {
    g_zgemm_test_fail_nocopy_wrap.store(fail ? 1 : 0, std::memory_order_release);
}

extern "C" uint64_t ozaki_metal_zgemm_workspace_bytes_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return 0;
    void *raw = ozaki_metal_get_zgemm_state(ctx);
    if (!raw) return 0;
    auto *st = static_cast<ZgemmMetalState *>(raw);
    std::lock_guard<std::mutex> lock(st->mutex);
    return z_reserved_bytes(st);
}

#endif
