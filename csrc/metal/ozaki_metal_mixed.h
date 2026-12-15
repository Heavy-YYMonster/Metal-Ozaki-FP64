#ifndef OZAKI_METAL_MIXED_H
#define OZAKI_METAL_MIXED_H

#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <cstdint>
#include <vector>
#include "ozaki_metal_team_wait.h"
#include "../sme/ozaki_sme_internal.h"

namespace ozaki::mixed {

#pragma GCC visibility push(hidden)
int cpu_count();
bool bool_env(const char *name, bool fallback);
int run_gcd(int requested, ozaki_sme_team_fn fn, void *opaque);
int run_real_team(int requested, ozaki_sme_team_fn fn, void *opaque);
int run_complex_team(int requested, ozaki_sme_team_fn fn, void *opaque);

struct PivotCycles {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> rows;

    void init(int n);
    uint32_t build(int first, int last, const int *pivots);

private:
    std::vector<int> perm;
    std::vector<uint8_t> seen;
    std::vector<int> touched;
};

using TeamBarrier = OzakiTeamBarrier<OzakiMetalTeamSense>;

inline double gpu_ms(id<MTLCommandBuffer> cb, double fallback_ms = 0.0) {
    if (cb) {
        const double s = cb.GPUStartTime;
        const double e = cb.GPUEndTime;
        if (e > s && s > 0.0) {
            return (e - s) * 1e3;
        }
    }
    return fallback_ms;
}

struct PendingCommand {
    id<MTLCommandBuffer> cb = nil;

    PendingCommand() = default;
    PendingCommand(const PendingCommand &) = delete;
    PendingCommand &operator=(const PendingCommand &) = delete;

    ~PendingCommand() {
        if (cb) {
            [cb waitUntilCompleted];
            cb = nil;
        }
    }

    // No submission preserves the caller’s initial timing value.
    bool wait_ok(double *out_gpu_ms = nullptr) {
        if (!cb) return true;
        id<MTLCommandBuffer> cur = cb;
        cb = nil;
        [cur waitUntilCompleted];
        if (out_gpu_ms) *out_gpu_ms = gpu_ms(cur, -1.0);
        return cur.status == MTLCommandBufferStatusCompleted;
    }
};

struct GroupJoin {
    dispatch_group_t group = nullptr;
    GroupJoin() = default;
    GroupJoin(const GroupJoin &) = delete;
    GroupJoin &operator=(const GroupJoin &) = delete;
    ~GroupJoin() { wait(); }
    void wait() {
        if (group) {
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            group = nullptr;
        }
    }
};

#pragma GCC visibility pop

} // namespace ozaki::mixed

#endif
