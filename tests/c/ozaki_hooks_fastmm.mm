#include "ozaki_metal_fastmm_cache.h"
#include "ozaki_metal_fastmm_test.h"
#include <algorithm>

#ifdef OZAKI_ENABLE_TEST_HOOKS

namespace ozaki_fastmm_host {

thread_local unsigned fastmm_completed_command_buffers = 0;
thread_local double fastmm_longest_command_buffer_ms = 0.0;

} // namespace ozaki_fastmm_host

using namespace ozaki_fastmm_host;

extern "C" {

unsigned ozaki_smirnov_command_buffers_for_test(void) {
    return fastmm_completed_command_buffers;
}

double ozaki_smirnov_longest_command_buffer_ms_for_test(void) {
    return fastmm_longest_command_buffer_ms;
}

uint64_t ozaki_smirnov_cached_workspace_bytes_for_test(void) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    uint64_t bytes = 0;
    for (auto &[key, state] : g_states) {
        std::lock_guard<std::mutex> state_lock(state->mutex);
        bytes += state->workspace_bytes();
    }
    return bytes;
}

size_t ozaki_smirnov_cached_states_for_test(void) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    return g_states.size();
}

ozaki_test_fastmm_plan ozaki_fastmm_exec_plan_for_test(
    ozaki_fastmm_algo_t requested, int n, int s, int z, int tile,
    ozaki_resource_profile_t profile, uint64_t recommended, uint64_t max_buffer,
    uint64_t cap, int staging, int profiled) {
    const bool apple10 = tile >= 64;
    const Limits limits{tile, tile, apple10 ? 65536 : 1024, apple10, profile,
                        recommended, max_buffer, cap, 0, profiled ? counter_bytes : 0,
                        bool(staging), bool(staging), bool(staging)};
    const auto p = select_plan(requested, {n, n, n}, s, z, limits);
    return {p.kind == Execution::Blocked, p.kind == Execution::DelegateStandard,
            p.kind == Execution::OutOfMemory, int(p.algo), p.group, p.wave, p.dual,
            p.stream, p.fused_crt, p.scratch, p.total, limits.budget()};
}

} // extern "C"

#endif
