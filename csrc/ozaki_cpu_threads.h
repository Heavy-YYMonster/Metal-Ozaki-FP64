#ifndef OZAKI_CPU_THREADS_H
#define OZAKI_CPU_THREADS_H

#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    OZAKI_RESOURCE_PROFILE_INHERIT = -1,
    OZAKI_RESOURCE_PROFILE_PERFORMANCE = 0,
    OZAKI_RESOURCE_PROFILE_BALANCED = 1,
    OZAKI_RESOURCE_PROFILE_BACKGROUND = 2
} ozaki_resource_profile_t;

static inline ozaki_resource_profile_t ozaki_resource_profile_parse(const char *name) {
    if (name && strcmp(name, "performance") == 0) return OZAKI_RESOURCE_PROFILE_PERFORMANCE;
    if (name && strcmp(name, "background") == 0) return OZAKI_RESOURCE_PROFILE_BACKGROUND;
    return OZAKI_RESOURCE_PROFILE_BALANCED;
}

static inline ozaki_resource_profile_t ozaki_resource_profile_from_env(void) {
    return ozaki_resource_profile_parse(getenv("OZAKI_RESOURCE_PROFILE"));
}

/* One task slot in the core library, shared by C and Metal callers.
 * CPU-only calls outside a context inherit the process default. */
#ifdef __cplusplus
/* Clang's C++ thread_local would expect a wrapper absent from the C dylib. */
extern "C" __thread ozaki_resource_profile_t ozaki_cpu_task_profile;

class OzakiCpuScope {
    const ozaki_resource_profile_t previous = ozaki_cpu_task_profile;
public:
    explicit OzakiCpuScope(ozaki_resource_profile_t profile) { ozaki_cpu_task_profile = profile; }
    ~OzakiCpuScope() { ozaki_cpu_task_profile = previous; }
    OzakiCpuScope(const OzakiCpuScope &) = delete;
    OzakiCpuScope &operator=(const OzakiCpuScope &) = delete;
};
#else
extern _Thread_local ozaki_resource_profile_t ozaki_cpu_task_profile;
#endif

static inline ozaki_resource_profile_t ozaki_cpu_current_profile(void) {
    return ozaki_cpu_task_profile == OZAKI_RESOURCE_PROFILE_INHERIT
        ? ozaki_resource_profile_from_env() : ozaki_cpu_task_profile;
}

static inline const char *ozaki_resource_profile_name(ozaki_resource_profile_t profile) {
    switch (profile) {
        case OZAKI_RESOURCE_PROFILE_PERFORMANCE: return "performance";
        case OZAKI_RESOURCE_PROFILE_BACKGROUND: return "background";
        default: return "balanced";
    }
}

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#ifndef __cplusplus
#include <stdatomic.h>
#endif

static inline int ozaki_cpu_perflevel_name_is(const char *key, const char *name) {
    char value[32];
    size_t size = sizeof(value);
    const size_t expected_size = strlen(name) + 1;
    return sysctlbyname(key, value, &size, NULL, 0) == 0 &&
           size == expected_size && memcmp(value, name, expected_size) == 0;
}

static inline int ozaki_cpu_query_performance_threads(int reserve_for_desktop) {
    int n = 0;
    size_t size = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, NULL, 0) == 0 && n > 0) {
        /* Super and Performance tiers both contribute to the worker budget. */
        if (ozaki_cpu_perflevel_name_is("hw.perflevel0.name", "Super") &&
            ozaki_cpu_perflevel_name_is("hw.perflevel1.name", "Performance")) {
            int performance = 0;
            size_t bytes = sizeof(performance);
            if (sysctlbyname("hw.perflevel1.physicalcpu", &performance, &bytes, NULL, 0) == 0 &&
                performance > 0 && performance <= INT_MAX - n) {
                n += performance;
                if (reserve_for_desktop) {
                    int levels = 0;
                    bytes = sizeof(levels);
                    if (sysctlbyname("hw.nperflevels", &levels, &bytes, NULL, 0) == 0 && levels == 2) {
                        return n > 4 ? n - 4 : 1;
                    }
                }
            }
        }
        return n;
    }
    size = sizeof(n);
    if (sysctlbyname("hw.ncpu", &n, &size, NULL, 0) == 0 && n > 0) {
        return n;
    }
    return 1;
}

static inline int ozaki_cpu_query_default_thread_budget(void) {
    return ozaki_cpu_query_performance_threads(0);
}

static inline int ozaki_cpu_default_thread_budget(int reserve_for_desktop) {
#ifdef __cplusplus
    if (reserve_for_desktop) {
        static const int balanced = ozaki_cpu_query_performance_threads(1);
        return balanced;
    }
    static const int performance = ozaki_cpu_query_default_thread_budget();
    return performance;
#else
    static atomic_int cached_budgets[2];
    atomic_int *cached = &cached_budgets[reserve_for_desktop != 0];
    int budget = atomic_load_explicit(cached, memory_order_relaxed);
    if (budget == 0) {
        budget = ozaki_cpu_query_performance_threads(reserve_for_desktop);
        atomic_store_explicit(cached, budget, memory_order_relaxed);
    }
    return budget;
#endif
}

#endif

static inline int ozaki_cpu_env_thread_limit(const char *name) {
    const char *text = getenv(name);
    if (!text || !*text) return 0;
    char *end = NULL;
    const long n = strtol(text, &end, 10);
    return end != text && *end == '\0' && n > 0 && n <= INT_MAX ? (int)n : 0;
}

static inline int ozaki_cpu_thread_budget_for_profile(ozaki_resource_profile_t profile) {
    const int limit = ozaki_cpu_env_thread_limit("OZAKI_CPU_MAX_THREADS");
#if defined(__APPLE__) && defined(__aarch64__)
    const int cores = ozaki_cpu_default_thread_budget(profile == OZAKI_RESOURCE_PROFILE_BALANCED);
    const int budget = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND ? cores / 2 + cores % 2 : cores;
#else
    (void)profile;
    const int budget = INT_MAX;
#endif
    return limit > 0 && limit < budget ? limit : budget;
}

static inline int ozaki_cpu_thread_budget(void) {
    return ozaki_cpu_thread_budget_for_profile(ozaki_cpu_current_profile());
}

static inline int ozaki_cpu_limit_threads(int requested) {
    if (requested <= 1) return 1;
    const int budget = ozaki_cpu_thread_budget();
    return requested < budget ? requested : budget;
}

#ifdef __APPLE__
#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("hidden"))) int ozaki_cpu_in_owner_process(void);

typedef void (*ozaki_cpu_team_fn)(int tid, int nthreads, void *ctx);

/* Private linkage between the core and Metal dylibs. Start an exact, already
 * capped team, or return -1 before invoking any callback. Nested calls refuse
 * the team so the caller can use its existing non-team path. */
int ozaki_cpu_run_pthread_team(int nthreads, ozaki_cpu_team_fn fn, void *ctx);

#ifdef __cplusplus
}
#endif
#endif

#if defined(__APPLE__) && defined(__BLOCKS__)
#include <dispatch/dispatch.h>

/* Limit active dispatch blocks without changing the caller's logical partitions. */
static inline void ozaki_cpu_dispatch_apply(size_t tasks, void (^fn)(size_t)) {
    if (!tasks) return;
    const size_t budget = (size_t)ozaki_cpu_thread_budget();
    if (budget == 1 || tasks == 1) {
        for (size_t task = 0; task < tasks; ++task) fn(task);
    } else {
        const ozaki_resource_profile_t profile = ozaki_cpu_task_profile;
        const size_t width = tasks < budget ? tasks : budget;
        const size_t block = tasks / width;
        const size_t extra = tasks % width;
        dispatch_apply(width, DISPATCH_APPLY_AUTO, ^(size_t worker) {
            const ozaki_resource_profile_t previous = ozaki_cpu_task_profile;
            ozaki_cpu_task_profile = profile;
            const size_t start = worker * block + (worker < extra ? worker : extra);
            const size_t end = start + block + (worker < extra);
            for (size_t task = start; task < end; ++task) fn(task);
            ozaki_cpu_task_profile = previous;
        });
    }
}

/* Core CPU work uses independent partitions. In a forked child preserve
 * each logical index and reduction order without entering libdispatch. */
static inline void ozaki_cpu_dispatch_owned(size_t tasks, void (^fn)(size_t)) {
    if (ozaki_cpu_in_owner_process()) {
        ozaki_cpu_dispatch_apply(tasks, fn);
    } else {
        for (size_t task = 0; task < tasks; ++task) fn(task);
    }
}
#endif

#endif
