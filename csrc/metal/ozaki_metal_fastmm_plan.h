#ifndef OZAKI_METAL_FASTMM_PLAN_H
#define OZAKI_METAL_FASTMM_PLAN_H

#include "ozaki_smirnov.h"
#include "ozaki_metal_internal.h"
#include <array>

namespace ozaki_fastmm_host {

using Runtime = ozaki_metal_zgemm_runtime_t;

struct Shape {
    int m, n, k;
};

enum class Execution { Full, Blocked, DelegateStandard, OutOfMemory };

// A single layout drives budget checks, allocation, trimming and reporting.
// Only the last seven slots contribute to the public extra-scratch estimate.
enum Slot {
    StageA, StageB, StageC, Mu, Nu, Moduli, Repeated, ZModuli, AMod, BMod, Rem,
    Status, ScanA, ScanB, Partials, U0, U1, V0, V1, P0, P1, EvenAccum, SlotCount
};

struct FastMMPlan {
    Execution kind = Execution::OutOfMemory;
    ozaki_fastmm_algo_t algo = OZAKI_FASTMM_ALGO_AUTO;
    Shape tile{}, padded{}, sub{}, even{};
    int planes = 0;
    int group = 0;
    int wave = 1;
    bool sliced = false;
    bool dual = false;
    bool stream = false;
    bool fused_crt = false;
    bool single_t = false;
    size_t even_s1_offset = 0;

    std::array<uint64_t, SlotCount> bytes{};
    uint64_t scratch = 0;
    uint64_t total = 0;

    __attribute__((visibility("hidden"))) void shrink_to(Shape tile, const struct Limits &limits);
    bool winograd() const { return algo == OZAKI_FASTMM_ALGO_WINOGRAD; }
    bool has_even_winograd() const { return even.m > 0; }
    uint64_t u_stride() const { return uint64_t(sub.m) * sub.k; }
    uint64_t v_stride() const { return uint64_t(sub.n) * sub.k; }
    uint64_t p_stride() const { return uint64_t(sub.m) * sub.n; }
};

struct Limits {
    int tm, tn, safe_k;
    bool apple10;
    ozaki_resource_profile_t profile;
    uint64_t recommended, max_buffer, cap;
    int block;
    uint64_t counters;
    bool stage_a, stage_b, stage_c;

    __attribute__((visibility("hidden"))) uint64_t budget() const;
};

constexpr uint64_t counter_bytes = 4096 * sizeof(MTLCounterResultTimestamp);

__attribute__((visibility("hidden"))) Limits limits_for(
    const ozaki_metal_ctx_t *ctx, const Runtime &rt, uint64_t counters,
    bool stage_a, bool stage_b, bool stage_c);

__attribute__((visibility("hidden"))) FastMMPlan select_plan(
    ozaki_fastmm_algo_t requested, Shape dims, int s, bool complex, const Limits &limits);

} // namespace ozaki_fastmm_host

#endif
