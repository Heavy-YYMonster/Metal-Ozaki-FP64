#ifndef OZAKI_METAL_FASTMM_TEST_H
#define OZAKI_METAL_FASTMM_TEST_H

#ifdef OZAKI_ENABLE_TEST_HOOKS

#include "ozaki_smirnov.h"
#include "../../csrc/ozaki_cpu_threads.h"

#ifdef __cplusplus
namespace ozaki_fastmm_host {
__attribute__((visibility("hidden"))) extern thread_local unsigned fastmm_completed_command_buffers;
__attribute__((visibility("hidden"))) extern thread_local double fastmm_longest_command_buffer_ms;
}
extern "C" {
#endif

typedef struct {
    int blocked, delegated, oom;
    int algo, group, wave, dual, stream, fused_crt;
    uint64_t scratch, total, limit;
} ozaki_test_fastmm_plan;

ozaki_test_fastmm_plan ozaki_fastmm_exec_plan_for_test(
    ozaki_fastmm_algo_t requested, int n, int s, int z, int tile,
    ozaki_resource_profile_t profile, uint64_t recommended, uint64_t max_buffer,
    uint64_t cap, int staging, int profiled);

#ifdef __cplusplus
}
#endif

#endif
#endif
