#include "ozaki_metal_mixed.h"
#include "ozaki_cpu_blas.h"
#include "../ozaki_cpu_threads.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <unistd.h>

namespace ozaki::mixed {

int cpu_count(void) {
    static const int n = []() {
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        if (c < 1) return 1;
        return (c > 32) ? 32 : static_cast<int>(c);
    }();
    return n;
}

bool bool_env(const char *name, bool fallback) {
    const char *v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    if (std::strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0) return true;
    if (std::strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 || strcasecmp(v, "off") == 0) return false;
    return fallback;
}

static int dispatch_workers(int nw, ozaki_sme_team_fn fn, void *opaque) {
    if (nw <= 1) {
        fn(0, 1, opaque);
        return 1;
    }
    const auto profile = ozaki_cpu_task_profile;
    dispatch_apply(static_cast<size_t>(nw), DISPATCH_APPLY_AUTO, ^(size_t t) {
        const OzakiCpuScope cpu(profile);
        fn(static_cast<int>(t), nw, opaque);
    });
    return nw;
}

int run_gcd(int requested, ozaki_sme_team_fn fn, void *opaque) {
    return dispatch_workers(ozaki_cpu_limit_threads(std::min(requested, cpu_count())), fn, opaque);
}

struct CountedTeam {
    ozaki_sme_team_fn fn;
    void *opaque;
    int actual_threads = 0;
};

static void counted_worker(int tid, int nthreads, void *opaque) {
    auto &team = *static_cast<CountedTeam *>(opaque);
    if (tid == 0) team.actual_threads = nthreads;
    team.fn(tid, nthreads, team.opaque);
}

template <class Fallback>
static int run_team(int max_threads, ozaki_sme_team_fn fn, void *opaque, Fallback fallback) {
    const int limit = ozaki_cpu_limit_threads(max_threads);
    if (limit <= 1) {
        fn(0, 1, opaque);
        return 1;
    }
    if (ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int nw = std::min(limit, std::max(1, sme + neon));
        if (nw >= 2) {
            // The persistent pool can supply fewer workers than requested.
            CountedTeam team{fn, opaque};
            if (ozaki_sme_run_team(nw, counted_worker, &team) == 0 &&
                team.actual_threads > 0) {
                return team.actual_threads;
            }
        }
    }
    return fallback(limit, fn, opaque);
}

int run_real_team(int requested, ozaki_sme_team_fn fn, void *opaque) {
    return run_team(requested, fn, opaque, run_gcd);
}

int run_complex_team(int requested, ozaki_sme_team_fn fn, void *opaque) {
    return run_team(requested, fn, opaque, [](int limit, ozaki_sme_team_fn worker, void *data) {
        return dispatch_workers(std::min(limit, cpu_count()), worker, data);
    });
}

void PivotCycles::init(int N) {
    perm.resize(static_cast<size_t>(N));
    seen.assign(static_cast<size_t>(N), 0u);
    for (int i = 0; i < N; ++i) perm[static_cast<size_t>(i)] = i;
    touched.reserve(4096);
    offsets.reserve(2048);
    rows.reserve(4096);
}

uint32_t PivotCycles::build(int k1, int k2, const int *ipiv) {
    touched.clear();
    offsets.clear();
    rows.clear();
    auto touch = [&](int row) {
        if (!seen[row]) {
            seen[row] = 1;
            touched.push_back(row);
        }
    };
    for (int i = k1; i < k2; ++i) {
        const int p = ipiv[i];
        if (p == i) continue;
        touch(i);
        touch(p);
        std::swap(perm[i], perm[p]);
    }
    offsets.push_back(0);
    for (int start : touched) {
        if (seen[start] == 2 || perm[start] == start) continue;
        for (int row = start; seen[row] != 2; row = perm[row]) {
            seen[row] = 2;
            rows.push_back(static_cast<uint32_t>(row));
        }
        offsets.push_back(static_cast<uint32_t>(rows.size()));
    }
    // Restore only rows touched by this panel.
    for (int row : touched) {
        perm[row] = row;
        seen[row] = 0;
    }
    return static_cast<uint32_t>(offsets.size() - 1);
}

} // namespace ozaki::mixed
