#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "ozaki_cpu_blas.h"
#include "ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"

#include <strings.h>

enum {
    OZAKI_TIMING_OVERLAP_MIN_PCT = 70,
    OZAKI_SME_MAX_WORKERS = 64
};

bool ozaki_sme_validate_cluster_samples(const uint64_t *samples, size_t count,
                                        size_t cpu_budget, int *out_clusters)
{
    if (out_clusters) *out_clusters = 0;
    if (!samples || count < 2 || cpu_budget == 0) return false;

    const size_t max_cpu = cpu_budget < 64 ? 64 : cpu_budget;
    uint32_t cluster_mask = 0;
    uint32_t seen_cpus[64];
    size_t distinct_cpus = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t v = samples[i];
        if ((v >> 20) != 0) return false;
        const uint32_t cpu = (uint32_t)(v & 0xfffu);
        const uint32_t cluster = (uint32_t)((v >> 12) & 0xffu);
        if ((size_t)cpu >= max_cpu || cluster >= (uint32_t)OZAKI_SME_MAX_CLUSTERS) {
            return false;
        }
        cluster_mask |= (1u << cluster);
        bool found = false;
        for (size_t j = 0; j < distinct_cpus; ++j) {
            if (seen_cpus[j] == cpu) {
                found = true;
                break;
            }
        }
        if (!found && distinct_cpus < 64) {
            seen_cpus[distinct_cpus++] = cpu;
        }
    }
    if (distinct_cpus < 2 || cluster_mask == 0) return false;
    int distinct_clusters = 0;
    for (unsigned c = 0; c < (unsigned)OZAKI_SME_MAX_CLUSTERS; ++c) {
        if ((cluster_mask & (1u << c)) != 0u) ++distinct_clusters;
    }
    if (out_clusters) *out_clusters = distinct_clusters;
    return distinct_clusters >= 1;
}

bool ozaki_sme_probe_round_overlap_ok(const uint64_t *starts, const uint64_t *ends,
                                      uint64_t mask, int worker_count)
{
    if (!starts || !ends || worker_count <= 0) return false;
    const int expected = __builtin_popcountll(mask);
    if (expected == 0) return false;
    const int limit = worker_count < OZAKI_SME_MAX_WORKERS ? worker_count : OZAKI_SME_MAX_WORKERS;
    int seen = 0;
    uint64_t ov_start = 0;
    uint64_t ov_end = UINT64_MAX;
    uint64_t max_dur = 0;
    for (int w = 0; w < limit; ++w) {
        if ((mask & (1ULL << w)) == 0) continue;
        const uint64_t s = starts[w];
        const uint64_t e = ends[w];
        if (e <= s) return false;
        const uint64_t dur = e - s;
        if (seen == 0 || s > ov_start) ov_start = s;
        if (seen == 0 || e < ov_end) ov_end = e;
        if (dur > max_dur) max_dur = dur;
        ++seen;
    }
    if (seen != expected || max_dur == 0) return false;
    if (seen == 1) return true;
    const uint64_t overlap = ov_end > ov_start ? (ov_end - ov_start) : 0;
    return ((__uint128_t)overlap * (__uint128_t)100u) >=
           ((__uint128_t)max_dur * (__uint128_t)OZAKI_TIMING_OVERLAP_MIN_PCT);
}

bool ozaki_sme_probe_cross_tier_overlap_ok(const uint64_t *starts, const uint64_t *ends,
                                           int w0, int w1)
{
    if (!starts || !ends || w0 < 0 || w1 < 0 || w0 == w1 ||
        w0 >= OZAKI_SME_MAX_WORKERS || w1 >= OZAKI_SME_MAX_WORKERS) {
        return false;
    }
    const uint64_t s0 = starts[w0], e0 = ends[w0];
    const uint64_t s1 = starts[w1], e1 = ends[w1];
    if (e0 <= s0 || e1 <= s1) return false;
    const uint64_t d0 = e0 - s0;
    const uint64_t d1 = e1 - s1;
    const uint64_t min_dur = d0 < d1 ? d0 : d1;
    const uint64_t ov_start = s0 > s1 ? s0 : s1;
    const uint64_t ov_end = e0 < e1 ? e0 : e1;
    const uint64_t overlap = ov_end > ov_start ? (ov_end - ov_start) : 0;
    return min_dur > 0 &&
        ((__uint128_t)overlap * (__uint128_t)100u) >=
        ((__uint128_t)min_dur * (__uint128_t)OZAKI_TIMING_OVERLAP_MIN_PCT);
}

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

/* Packed native IEEE-754 FP64 SME + .S NEON DGEMM engine with 100% public-API
 * CLUSTER_TIMING dynamic cluster scheduler (ported from M5-Pro-SME-Research). */
#pragma STDC FP_CONTRACT OFF

enum {
    TILE_M = 32,
    TILE_N = 128,
    PANEL_K = 512,
    SHARED_K_BLOCK = 4096,
    NEON_KC = 128,
    NEON_TAIL_RESERVE = 14,
    NEON_MR = 4,
    NEON_NR = 8,
    SME_MR = 16,
    SME_NR = 16,
    DEFAULT_SME = 6,
    DEFAULT_NEON = 12,
    MAX_WORKERS = OZAKI_SME_MAX_WORKERS,
    MAX_TIERS = 2,
    SHARED_B_BYTES = 64 * 1024 * 1024,
    SHARED_A_BYTES = 128 * 1024 * 1024,
    TIMING_PROBE_ITERS = 6000,
    TIMING_CROSS_TIER_ITERS = 12000,
    TIMING_DUEL_COLLIDE_PCT = 135,
    TIMING_SUPER_SPEED_PCT = 165,
    TIMING_OVERLAP_MAX_RETRIES = 5,
    TIMING_SUPER_LEAK_MAX_RETRIES = 3,
    ROW_OUTER_MAX_TC = 8,
    ROW_OUTER_MIN_TR = 32,
    ROW_OUTER_MAX_K = 2048,
    COL_OUTER_MAX_TR = 16,
    COL_OUTER_MIN_TC = 18,
    SGEMM_TILE_M = 64,
    SGEMM_TILE_N = 128,
    SGEMM_PANEL_K = 512,
    SGEMM_SHARED_K_BLOCK = 4096,
    SGEMM_NEON_KC = 128,
    SGEMM_NEON_TAIL_RESERVE = 40,
    SGEMM_SME_MR = 32,
    SGEMM_SME_NR = 32,
    SGEMM_ROW_OUTER_MAX_TC = 16,
    SGEMM_ROW_OUTER_MIN_TR = 16,
    SGEMM_ROW_OUTER_MAX_K = 2048,
    SGEMM_COL_OUTER_MAX_TR = 16,
    SGEMM_COL_OUTER_MIN_TC = 18
};

static const uint64_t TIMING_WARMUP_ACTIVE_NS      = 2000000ULL;    /* 2 ms real GEMM before 1st election */
static const uint64_t TIMING_SUPER_WAKE_STEP_NS    = 250000ULL;     /* 250 us adaptive Super-wakeup step */
static const uint64_t TIMING_SUPER_WAKE_MAX_NS     = 4000000ULL;    /* 4 ms cap on Super-wakeup wait */
static const uint64_t TIMING_SPREAD_NS             = 1000000ULL;    /* 1 ms fallback rescan spread */
static const uint64_t TIMING_WAKE_REELECT_SPREAD_NS = 500000ULL;    /* 500 us post-idle re-elect spread */
static const uint64_t TIMING_SUPER_LEAK_SPREAD_NS  = 500000ULL;     /* 500 us Super-leak retry spread */
static const uint64_t TIMING_ARRIVE_YIELD_NS       = 500000ULL;     /* 500 us arrival anti-starvation yield */
static const uint64_t TIMING_PROBE_YIELD_NS        = 500000ULL;     /* 500 us round anti-starvation yield */
static const uint64_t TIMING_POST_YIELD_SPREAD_NS  = 150000ULL;     /* 150 us re-saturate after backoff */
static const uint64_t TIMING_ARRIVE_TIMEOUT_NS     = 50000000ULL;   /* 50 ms defensive arrival cap */
static const uint64_t TIMING_IDLE_REPROBE_NS       = 500000000ULL;  /* 500 ms idle verify (skip GPU waits) */
static const uint64_t TIMING_DEEP_IDLE_NS          = 2000000000ULL; /* 2 s deep-idle settle */
static const uint64_t TIMING_PERIODIC_VERIFY_NS    = 1000000000ULL; /* 1 s periodic verify */
static const uint64_t TIMING_PROBE_MIN_OPS         = 128ULL * 1024ULL * 1024ULL; /* >=128M MACs to probe */

_Static_assert(TILE_M % SME_MR == 0 && TILE_N % SME_NR == 0,
               "invalid output tile dimensions");
_Static_assert(SHARED_K_BLOCK % PANEL_K == 0,
               "shared K block must be a multiple of pack chunk PANEL_K");
_Static_assert(SGEMM_TILE_M % SGEMM_SME_MR == 0 && SGEMM_TILE_N % SGEMM_SME_NR == 0,
               "invalid FP32 output tile dimensions");
_Static_assert(SGEMM_SHARED_K_BLOCK % SGEMM_PANEL_K == 0,
               "shared FP32 K block must be a multiple of SGEMM_PANEL_K");

typedef struct {
    int order, trans_a, trans_b;
    int m, n, k;
    double alpha;
    const double *a;
    int lda;
    const double *b;
    int ldb;
    double beta;
    double *c;
    int ldc;
} dgemm_matrix_t;

typedef struct {
    int order, trans_a, trans_b;
    int m, n, k;
    float alpha;
    const float *a;
    int lda;
    const float *b;
    int ldb;
    float beta;
    float *c;
    int ldc;
} sgemm_matrix_t;

typedef struct sme_pool sme_pool_t;

typedef struct {
    uintptr_t first, end;
    size_t count, width, step;
} active_intervals_t;

typedef struct {
    size_t row, col;
} strides_t;

typedef struct {
    _Alignas(128) atomic_size_t next;
    size_t end;
} tile_queue_t;

typedef struct {
    _Alignas(128) atomic_int busy;
} cluster_sme_slot_t;

_Static_assert(sizeof(cluster_sme_slot_t) == 128 && _Alignof(cluster_sme_slot_t) == 128,
               "each SME slot must occupy a whole Apple Silicon cache line");

typedef enum {
    CLUSTER_STATIC,
    CLUSTER_PER_TILE,
    CLUSTER_STICKY,
    CLUSTER_TIMING
} cluster_mode_t;

typedef enum {
    PACK_INPUTS,
    COMPUTE_C,
    COMPUTE_C_ROW_OUTER,
    COMPUTE_C_COL_OUTER,
    PIPELINED_GEMM,
    SGEMM_PACK_INPUTS,
    SGEMM_COMPUTE_C,
    SGEMM_COMPUTE_C_ROW_OUTER,
    SGEMM_COMPUTE_C_COL_OUTER,
    SGEMM_PIPELINED_GEMM,
    RUN_TEAM
} gemm_stage_t;

typedef struct {
    _Alignas(128) atomic_size_t chunks_claimed;
    atomic_size_t chunks_done;
} a_slot_t;

typedef struct {
    _Alignas(128) atomic_size_t active_tc;
    atomic_size_t chunks_claimed;
    atomic_size_t chunks_done;
    atomic_size_t tiles_done;
} b_slot_t;

typedef struct {
    dgemm_matrix_t matrix;
    strides_t a, b;
    double *shared_a, *shared_b;
    a_slot_t *a_slots;
    b_slot_t *b_slots;
    size_t pack_a_tasks;
    size_t tile_rows, tile_cols, k_panels, k_block;
    size_t row_slab_start, slab_start, slab_cols, b_slot_count;
    gemm_stage_t stage;
    ozaki_sme_exec_mode_t exec_mode;
    _Alignas(128) atomic_size_t a_pack_cursor;
    _Alignas(128) atomic_size_t b_pack_cursor;
} gemm_job_t;

typedef struct {
    sgemm_matrix_t matrix;
    strides_t a, b;
    float *shared_a, *shared_b;
    a_slot_t *a_slots;
    b_slot_t *b_slots;
    size_t pack_a_tasks;
    size_t tile_rows, tile_cols, k_panels, k_block;
    size_t row_slab_start, slab_start, slab_cols, b_slot_count;
    gemm_stage_t stage;
    ozaki_sme_exec_mode_t exec_mode;
    _Alignas(128) atomic_size_t a_pack_cursor;
    _Alignas(128) atomic_size_t b_pack_cursor;
} sgemm_job_t;

typedef struct {
    double a[TILE_M * PANEL_K];
    double b[TILE_N * PANEL_K];
    double acc[TILE_M * TILE_N];
} tile_scratch_t;

_Static_assert(sizeof(((tile_scratch_t *)0)->b) >=
                   (size_t)ROW_OUTER_MAX_TC * TILE_M * TILE_N * sizeof(double),
               "scratch->b must hold ROW_OUTER_MAX_TC accumulator tiles");
_Static_assert(sizeof(((tile_scratch_t *)0)->a) >=
                   (size_t)SGEMM_TILE_M * SGEMM_PANEL_K * sizeof(float),
               "scratch->a must hold FP32 A tile panel");
_Static_assert(sizeof(((tile_scratch_t *)0)->b) >=
                   (size_t)SGEMM_TILE_N * SGEMM_PANEL_K * sizeof(float),
               "scratch->b must hold FP32 B tile panel");
_Static_assert(sizeof(((tile_scratch_t *)0)->b) >=
                   (size_t)SGEMM_ROW_OUTER_MAX_TC * SGEMM_TILE_M * SGEMM_TILE_N * sizeof(float),
               "scratch->b must hold SGEMM_ROW_OUTER_MAX_TC FP32 accumulator tiles");
_Static_assert(sizeof(((tile_scratch_t *)0)->acc) >=
                   (size_t)SGEMM_TILE_M * SGEMM_TILE_N * sizeof(float),
               "scratch->acc must hold FP32 accumulator tile");

typedef struct {
    int start;
    int count;
    int target_clusters;
    qos_class_t qos;
    int anchors[OZAKI_SME_MAX_CLUSTERS];
    uint64_t anchor_solo_ns[OZAKI_SME_MAX_CLUSTERS];
    int n_anchors;
    uint64_t ref_probe_ns;
    bool probe_fallback;
} timing_tier_t;

typedef struct {
    bool full_election;
    bool from_idle;
    bool deep_idle;
    unsigned seq;
    int participant_count;
    size_t probe_iters;
    _Alignas(128) atomic_int arrived;
    _Alignas(128) atomic_bool all_arrived;
    _Alignas(128) atomic_bool need_yield;
    _Alignas(128) atomic_bool done;
    _Alignas(128) atomic_int ready_count;
    _Alignas(128) atomic_uint go_seq;
    _Alignas(128) atomic_int finished_count;
    _Alignas(128) uint64_t start_ns[MAX_WORKERS];
    uint64_t end_ns[MAX_WORKERS];
    uint64_t measured_ns[MAX_WORKERS];
} timing_probe_t;

typedef struct {
    struct sme_pool *pool;
    pthread_t thread;
    tile_scratch_t *scratch;
    size_t queue;
    bool use_sme;
    int tier_idx;
    uint64_t startup_placement;
    _Alignas(128) atomic_bool timing_use_sme;
    atomic_uint probe_cmd_seq;
#ifdef OZAKI_PHASE56_ABLATIONS
    uint64_t sme_tiles;
#endif
} gemm_worker_t;

struct sme_pool {
    int sme_threads, neon_threads;
    int worker_count, tier0_workers, pending;
    pthread_mutex_t mutex;
    pthread_cond_t avail[2], finished;
    bool stopping;
    size_t generation[2];
    cluster_mode_t requested_cluster_mode;
    ozaki_resource_profile_t resource_profile;
    bool requested_static_qos;
    cluster_mode_t cluster_mode;
    bool sampling_placement;
    atomic_bool placement_failed;
    atomic_bool startup_abort;
    atomic_int startup_arrived;
    int sampled_workers;
    unsigned cpu_budget, detected_clusters;
    bool tiered_qos_active;
    cluster_sme_slot_t cluster_sme[OZAKI_SME_MAX_CLUSTERS];
    int num_tiers;
    timing_tier_t tiers[MAX_TIERS];
    timing_probe_t probe;
    uint64_t last_job_end_ns;
    uint64_t timing_active_ns;
    uint64_t timing_last_verify_ns;
    uint64_t timing_solo_probe_ns;
    bool timing_startup_timeout;
    bool timing_election_done;
    bool inline_timing_probe;
    gemm_stage_t stage;
    gemm_job_t *job;
    sgemm_job_t *sjob;
    ozaki_sme_team_fn team_fn;
    void *team_ctx;
    int team_threads;
    tile_queue_t shared_queue;
    size_t tail_reserve;
    double *shared_a, *shared_b;
    size_t shared_a_bytes, shared_b_bytes;
    a_slot_t *a_slots;
    b_slot_t *b_slots;
    size_t a_slots_cap, b_slots_cap;
    gemm_worker_t workers[];
};

static inline uint64_t now_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint64_t read_tpidr_el0_raw(void)
{
    uint64_t value = 0;
    __asm__ volatile("isb\n\tmrs %0, TPIDR_EL0" : "=r"(value) :: "memory");
    return value;
}

static inline uint64_t read_cntvct_el0(void)
{
    uint64_t ticks = 0;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(ticks) :: "memory");
    return ticks;
}

static inline uint64_t read_cntfrq_el0(void)
{
    uint64_t freq = 0;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(freq));
    return freq;
}

static size_t smaller(size_t a, size_t b)
{
    return a < b ? a : b;
}

static bool has_product(const dgemm_matrix_t *mat)
{
    return mat->k != 0 && mat->alpha != 0.0;
}

static bool active_intervals(const double *p, int count, int width, int ld,
                             active_intervals_t *result)
{
    const uintptr_t begin = (uintptr_t)p;
    if (!p || begin % _Alignof(double) != 0 || ld < width) return false;

    const size_t max_elements = (size_t)PTRDIFF_MAX / sizeof(double);
    if ((size_t)ld > max_elements ||
        (size_t)(count - 1) > (max_elements - (size_t)width) / (size_t)ld) {
        return false;
    }
    const size_t bytes = ((size_t)(count - 1) * (size_t)ld + (size_t)width) * sizeof(double);
    if (bytes > UINTPTR_MAX - begin) return false;

    result->first = begin;
    result->end = begin + bytes;
    result->count = (size_t)count;
    result->width = (size_t)width * sizeof(double);
    result->step = (size_t)ld * sizeof(double);
    if (width == ld) {
        result->count = 1;
        result->width = bytes;
        result->step = bytes;
    }
    return true;
}

static bool intervals_overlap(const active_intervals_t *a, const active_intervals_t *b)
{
    if (a->first >= b->end || b->first >= a->end) return false;

    if (a->step == b->step && a->count > 1 && b->count > 1) {
        if (b->first < a->first) {
            const active_intervals_t *tmp = a;
            a = b;
            b = tmp;
        }
        const size_t offset = (size_t)(b->first - a->first);
        const size_t lane = offset % a->step;
        return lane < a->width ||
               (b->width > a->step - lane && offset / a->step + 1 < a->count);
    }

    if (b->count < a->count) {
        const active_intervals_t *tmp = a;
        a = b;
        b = tmp;
    }
    size_t first = 0;
    if (b->first > a->first && b->first - a->first >= a->width) {
        first = (size_t)(b->first - a->first - a->width) / a->step + 1;
    }
    const size_t end = smaller(a->count, (size_t)(b->end - 1 - a->first) / a->step + 1);
    for (size_t i = first; i < end; ++i) {
        const uintptr_t lo = a->first + i * a->step;
        if (lo <= b->first) return true;
        const size_t offset = (size_t)(lo - b->first);
        const size_t index = offset / b->step;
        const size_t lane = offset % b->step;
        if (lane < b->width || (index + 1 < b->count && a->width > b->step - lane)) {
            return true;
        }
    }
    return false;
}

static int validate_dgemm(const dgemm_matrix_t *mat)
{
    if ((mat->order != OZAKI_CPU_ROW_MAJOR && mat->order != OZAKI_CPU_COL_MAJOR) ||
        (mat->trans_a != OZAKI_CPU_NO_TRANS && mat->trans_a != OZAKI_CPU_TRANS) ||
        (mat->trans_b != OZAKI_CPU_NO_TRANS && mat->trans_b != OZAKI_CPU_TRANS) ||
        mat->m < 0 || mat->n < 0 || mat->k < 0) {
        return -1;
    }
    if (mat->m == 0 || mat->n == 0) return 0;

    const bool c_row = mat->order == OZAKI_CPU_ROW_MAJOR;
    const int c_width = c_row ? mat->n : mat->m;
    active_intervals_t c;
    if (!active_intervals(mat->c, c_row ? mat->m : mat->n, c_width, mat->ldc, &c)) {
        return -1;
    }
    if (!has_product(mat)) return 0;

    const bool a_row = c_row == (mat->trans_a == OZAKI_CPU_NO_TRANS);
    const bool b_row = c_row == (mat->trans_b == OZAKI_CPU_NO_TRANS);
    const int a_width = a_row ? mat->k : mat->m;
    const int b_width = b_row ? mat->n : mat->k;
    active_intervals_t a, b;
    if (!active_intervals(mat->a, a_row ? mat->m : mat->k, a_width, mat->lda, &a) ||
        !active_intervals(mat->b, b_row ? mat->k : mat->n, b_width, mat->ldb, &b) ||
        intervals_overlap(&c, &a) || intervals_overlap(&c, &b)) {
        return -1;
    }
    return 0;
}

static bool has_product_f32(const sgemm_matrix_t *mat)
{
    return mat->k != 0 && mat->alpha != 0.0f;
}

static bool active_intervals_f32(const float *p, int count, int width, int ld,
                                 active_intervals_t *result)
{
    const uintptr_t begin = (uintptr_t)p;
    if (!p || begin % _Alignof(float) != 0 || ld < width) return false;

    const size_t max_elements = (size_t)PTRDIFF_MAX / sizeof(float);
    if ((size_t)ld > max_elements ||
        (size_t)(count - 1) > (max_elements - (size_t)width) / (size_t)ld) {
        return false;
    }
    const size_t bytes = ((size_t)(count - 1) * (size_t)ld + (size_t)width) * sizeof(float);
    if (bytes > UINTPTR_MAX - begin) return false;

    result->first = begin;
    result->end = begin + bytes;
    result->count = (size_t)count;
    result->width = (size_t)width * sizeof(float);
    result->step = (size_t)ld * sizeof(float);
    if (width == ld) {
        result->count = 1;
        result->width = bytes;
        result->step = bytes;
    }
    return true;
}

static int validate_sgemm(const sgemm_matrix_t *mat)
{
    if ((mat->order != OZAKI_CPU_ROW_MAJOR && mat->order != OZAKI_CPU_COL_MAJOR) ||
        (mat->trans_a != OZAKI_CPU_NO_TRANS && mat->trans_a != OZAKI_CPU_TRANS) ||
        (mat->trans_b != OZAKI_CPU_NO_TRANS && mat->trans_b != OZAKI_CPU_TRANS) ||
        mat->m < 0 || mat->n < 0 || mat->k < 0) {
        return -1;
    }
    if (mat->m == 0 || mat->n == 0) return 0;

    const bool c_row = mat->order == OZAKI_CPU_ROW_MAJOR;
    const int c_width = c_row ? mat->n : mat->m;
    active_intervals_t c;
    if (!active_intervals_f32(mat->c, c_row ? mat->m : mat->n, c_width, mat->ldc, &c)) {
        return -1;
    }
    if (!has_product_f32(mat)) return 0;

    const bool a_row = c_row == (mat->trans_a == OZAKI_CPU_NO_TRANS);
    const bool b_row = c_row == (mat->trans_b == OZAKI_CPU_NO_TRANS);
    const int a_width = a_row ? mat->k : mat->m;
    const int b_width = b_row ? mat->n : mat->k;
    active_intervals_t a, b;
    if (!active_intervals_f32(mat->a, a_row ? mat->m : mat->k, a_width, mat->lda, &a) ||
        !active_intervals_f32(mat->b, b_row ? mat->k : mat->n, b_width, mat->ldb, &b) ||
        intervals_overlap(&c, &a) || intervals_overlap(&c, &b)) {
        return -1;
    }
    return 0;
}

static int scale_c_f32(int order, int m, int n, float beta, float *c, int ldc)
{
    if (m == 0 || n == 0 || beta == 1.0f) return 0;
    const bool row_major = (order == OZAKI_CPU_ROW_MAJOR);
    const size_t outer = (size_t)(row_major ? m : n);
    const size_t inner = (size_t)(row_major ? n : m);
    const size_t ld = (size_t)ldc;
    if (beta == 0.0f) {
        for (size_t i = 0; i < outer; ++i) {
            memset(c + i * ld, 0, inner * sizeof(float));
        }
        return 0;
    }
    const float32x4_t vb = vdupq_n_f32(beta);
    for (size_t i = 0; i < outer; ++i) {
        float *line = c + i * ld;
        size_t j = 0;
        for (; j + 7u < inner; j += 8u) {
            vst1q_f32(line + j,      vmulq_f32(vb, vld1q_f32(line + j)));
            vst1q_f32(line + j + 4u, vmulq_f32(vb, vld1q_f32(line + j + 4u)));
        }
        for (; j + 3u < inner; j += 4u) {
            vst1q_f32(line + j, vmulq_f32(vb, vld1q_f32(line + j)));
        }
        for (; j < inner; ++j) {
            line[j] = beta * line[j];
        }
    }
    return 0;
}

static strides_t matrix_strides(bool row_major, int ld)
{
    const strides_t strides = {
        .row = row_major ? (size_t)ld : 1,
        .col = row_major ? 1 : (size_t)ld,
    };
    return strides;
}

/*
 * Pack one cache panel in k-major micro-panels with strip K stride strip_k.
 * Preserves conflict-free 16x16 stack-tile transpose for large power-of-2
 * strides (e.g. lda = 4096/8192/16384 in LU/Cholesky panels & TRSM).
 */
static inline void pack_panel_strided(const double *src, size_t vec_stride, size_t k_stride,
                                      size_t vectors, size_t kc, size_t width,
                                      size_t strip_k, double *packed)
{
    for (size_t start = 0; start < vectors; start += width) {
        const size_t live = smaller(width, vectors - start);
        const double *block = src + start * vec_stride;
        double *out = packed + start * strip_k;
        if (vec_stride == 1) {
            if (width == 16 && live == 16) {
                for (size_t p = 0; p < kc; ++p) {
                    const double *s = block + p * k_stride;
                    double *d = out + p * 16;
                    const float64x2_t v0 = vld1q_f64(s + 0);
                    const float64x2_t v1 = vld1q_f64(s + 2);
                    const float64x2_t v2 = vld1q_f64(s + 4);
                    const float64x2_t v3 = vld1q_f64(s + 6);
                    const float64x2_t v4 = vld1q_f64(s + 8);
                    const float64x2_t v5 = vld1q_f64(s + 10);
                    const float64x2_t v6 = vld1q_f64(s + 12);
                    const float64x2_t v7 = vld1q_f64(s + 14);
                    vst1q_f64(d + 0, v0);
                    vst1q_f64(d + 2, v1);
                    vst1q_f64(d + 4, v2);
                    vst1q_f64(d + 6, v3);
                    vst1q_f64(d + 8, v4);
                    vst1q_f64(d + 10, v5);
                    vst1q_f64(d + 12, v6);
                    vst1q_f64(d + 14, v7);
                }
            } else {
                for (size_t p = 0; p < kc; ++p) {
                    const double *slice = block + p * k_stride;
                    for (size_t v = 0; v + 1 < live; v += 2) {
                        vst1q_f64(out + p * width + v, vld1q_f64(slice + v));
                    }
                    if (live % 2 != 0) out[p * width + live - 1] = slice[live - 1];
                }
            }
        } else {
            size_t p = 0;
            if (live <= 16 && vec_stride >= 512) {
                double tile[16][16];
                for (; p + 15 < kc; p += 16) {
                    for (size_t v = 0; v < live; ++v) {
                        const double *src_v = block + v * vec_stride + p;
                        double *dst_v = tile[v];
                        vst1q_f64(dst_v + 0,  vld1q_f64(src_v + 0));
                        vst1q_f64(dst_v + 2,  vld1q_f64(src_v + 2));
                        vst1q_f64(dst_v + 4,  vld1q_f64(src_v + 4));
                        vst1q_f64(dst_v + 6,  vld1q_f64(src_v + 6));
                        vst1q_f64(dst_v + 8,  vld1q_f64(src_v + 8));
                        vst1q_f64(dst_v + 10, vld1q_f64(src_v + 10));
                        vst1q_f64(dst_v + 12, vld1q_f64(src_v + 12));
                        vst1q_f64(dst_v + 14, vld1q_f64(src_v + 14));
                    }
                    for (size_t pk = 0; pk < 16; pk += 2) {
                        double *o0 = out + (p + pk) * width;
                        double *o1 = o0 + width;
                        for (size_t v = 0; v + 1 < live; v += 2) {
                            const float64x2_t a = vld1q_f64(&tile[v][pk]);
                            const float64x2_t b = vld1q_f64(&tile[v + 1][pk]);
                            vst1q_f64(o0 + v, vtrn1q_f64(a, b));
                            vst1q_f64(o1 + v, vtrn2q_f64(a, b));
                        }
                        if (live % 2 != 0) {
                            o0[live - 1] = tile[live - 1][pk];
                            o1[live - 1] = tile[live - 1][pk + 1];
                        }
                    }
                }
            }
            for (; p + 1 < kc; p += 2) {
                for (size_t v = 0; v + 1 < live; v += 2) {
                    const float64x2_t a = vld1q_f64(block + v * vec_stride + p);
                    const float64x2_t b = vld1q_f64(block + (v + 1) * vec_stride + p);
                    vst1q_f64(out + p * width + v, vtrn1q_f64(a, b));
                    vst1q_f64(out + (p + 1) * width + v, vtrn2q_f64(a, b));
                }
                if (live % 2 != 0) {
                    const double *tail = block + (live - 1) * vec_stride + p;
                    out[p * width + live - 1] = tail[0];
                    out[(p + 1) * width + live - 1] = tail[1];
                }
            }
            if (p < kc) {
                for (size_t v = 0; v < live; ++v) {
                    out[p * width + v] = block[v * vec_stride + p];
                }
            }
        }
    }
}

static void scalar_edge(size_t mr, size_t nr, size_t kc, const double *a, size_t a_step,
                        const double *b, size_t b_step, double *acc, bool continuation)
{
    for (size_t i = 0; i < mr; ++i) {
        double *row = acc + i * TILE_N;
        for (size_t j = 0; j < nr; ++j) {
            double value = continuation ? row[j] : 0.0;
            for (size_t p = 0; p < kc; ++p) {
                value = fma(a[p * a_step + i], b[p * b_step + j], value);
            }
            row[j] = value;
        }
    }
}

/* Dispatch hand-tuned AArch64 NEON .S microkernels (5+5+6 across each 16-row
 * SME strip to center on the k_acc=20 plateau and avoid 4x8 on full tiles). */
static void update_microtile(size_t mr, size_t nr, size_t kc,
                             const double *a, size_t a_step, const double *b, size_t b_step,
                             double *acc, bool continuation)
{
    size_t i = 0;
    while (i < mr) {
        const size_t rows_left = mr - i;
        size_t live_m;
        if (rows_left == 6 || rows_left == 12) {
            live_m = 6;
        } else if (rows_left == 5 || rows_left == 7 || rows_left == 9 ||
                   rows_left == 10 || rows_left == 11 || rows_left >= 13) {
            live_m = 5;
        } else if (rows_left >= NEON_MR) {
            live_m = NEON_MR;
        } else {
            live_m = rows_left;
        }
        for (size_t j = 0; j < nr; j += NEON_NR) {
            const size_t live_n = smaller(NEON_NR, nr - j);
            double *micro = acc + i * TILE_N + j;
            if (live_m == 5 && live_n == NEON_NR && a_step == SME_MR && b_step == SME_NR) {
                ozaki_neon_f64_5x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else if (live_m == 6 && live_n == NEON_NR && a_step == SME_MR && b_step == SME_NR) {
                ozaki_neon_f64_6x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else if (live_m == NEON_MR && live_n == NEON_NR &&
                       a_step == SME_MR && b_step == SME_NR) {
                ozaki_neon_f64_4x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else {
                scalar_edge(live_m, live_n, kc, a + i, a_step, b + j, b_step, micro, continuation);
            }
        }
        i += live_m;
    }
}

static inline void store_line(double *dst, const double *acc, size_t acc_step,
                              size_t count, double alpha, double beta)
{
    if (beta == 0.0) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step];
    } else if (beta == 1.0) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + dst[i];
    } else {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + beta * dst[i];
    }
}

static void store_colmajor_tile(double *dst, size_t ld, const double *acc,
                                size_t rows, size_t cols, double alpha, double beta)
{
    const float64x2_t av = vdupq_n_f64(alpha);
    const float64x2_t bv = vdupq_n_f64(beta);
    size_t col = 0;
    for (; col + 1 < cols; col += 2) {
        double *left = dst + col * ld;
        double *right = left + ld;
        size_t row = 0;
        for (; row + 1 < rows; row += 2) {
            const double *top = acc + row * TILE_N + col;
            const float64x2_t a = vld1q_f64(top);
            const float64x2_t b = vld1q_f64(top + TILE_N);
            float64x2_t x = vmulq_f64(av, vtrn1q_f64(a, b));
            float64x2_t y = vmulq_f64(av, vtrn2q_f64(a, b));
            if (beta != 0.0) {
                float64x2_t old_x = vld1q_f64(left + row);
                float64x2_t old_y = vld1q_f64(right + row);
                if (beta != 1.0) {
                    old_x = vmulq_f64(bv, old_x);
                    old_y = vmulq_f64(bv, old_y);
                }
                x = vaddq_f64(x, old_x);
                y = vaddq_f64(y, old_y);
            }
            vst1q_f64(left + row, x);
            vst1q_f64(right + row, y);
        }
        if (row < rows) {
            const double *tail = acc + row * TILE_N + col;
            store_line(left + row, tail, TILE_N, 1, alpha, beta);
            store_line(right + row, tail + 1, TILE_N, 1, alpha, beta);
        }
    }
    if (col < cols) store_line(dst + col * ld, acc + col, TILE_N, rows, alpha, beta);
}

static void store_rowmajor_tile(double *dst, size_t ld, const double *acc,
                                size_t rows, size_t cols, double alpha, double beta)
{
    const float64x2_t av = vdupq_n_f64(alpha);
    const float64x2_t bv = vdupq_n_f64(beta);
    for (size_t row = 0; row < rows; ++row) {
        double *out = dst + row * ld;
        const double *in = acc + row * TILE_N;
        size_t col = 0;
        if (beta == 0.0) {
            for (; col + 1 < cols; col += 2) {
                vst1q_f64(out + col, vmulq_f64(av, vld1q_f64(in + col)));
            }
        } else if (beta == 1.0) {
            for (; col + 1 < cols; col += 2) {
                const float64x2_t x = vmulq_f64(av, vld1q_f64(in + col));
                vst1q_f64(out + col, vaddq_f64(x, vld1q_f64(out + col)));
            }
        } else {
            for (; col + 1 < cols; col += 2) {
                const float64x2_t x = vmulq_f64(av, vld1q_f64(in + col));
                const float64x2_t old = vmulq_f64(bv, vld1q_f64(out + col));
                vst1q_f64(out + col, vaddq_f64(x, old));
            }
        }
        if (col < cols) store_line(out + col, in + col, 1, cols - col, alpha, beta);
    }
}

static void pack_b_panel_strided(const gemm_job_t *job, size_t j0, size_t k0, size_t kc,
                                 size_t strip_k, double *dst)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const double *b = mat->b + k0 * job->b.row + j0 * job->b.col;
    pack_panel_strided(b, job->b.col, job->b.row, cols, kc, SME_NR, strip_k, dst);
}

static void pack_b_panel(const gemm_job_t *job, size_t j0, size_t k0, size_t kc, double *dst)
{
    pack_b_panel_strided(job, j0, k0, kc, kc, dst);
}

static size_t packed_offset(size_t tile, size_t k0, size_t k, size_t width)
{
    return (tile * k + k0) * width;
}

static void pack_a_panel_strided(const gemm_job_t *job, size_t i0, size_t k0, size_t kc,
                                 size_t strip_k, double *dst)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const double *a = mat->a + i0 * job->a.row + k0 * job->a.col;
    pack_panel_strided(a, job->a.row, job->a.col, rows, kc, SME_MR, strip_k, dst);
}

static void pack_a_panel(const gemm_job_t *job, size_t i0, size_t k0, size_t kc, double *dst)
{
    pack_a_panel_strided(job, i0, k0, kc, kc, dst);
}

static void pack_a_chunk(const gemm_job_t *job, size_t tile_row, size_t k_idx)
{
    const size_t k0 = k_idx * PANEL_K;
    const size_t k = (size_t)job->matrix.k;
    const size_t k_blk = (k0 / job->k_block) * job->k_block;
    const size_t kb = smaller(job->k_block, k - k_blk);
    const size_t k_off = k0 - k_blk;
    double *block = job->shared_a + packed_offset(tile_row, k_blk, k, TILE_M);
    pack_a_panel_strided(job, (job->row_slab_start + tile_row) * TILE_M, k0,
                         smaller(PANEL_K, k - k0), kb, block + k_off * SME_MR);
}

static void pack_b_chunk(const gemm_job_t *job, size_t tile_col, size_t slot_idx, size_t k_idx)
{
    const size_t k0 = k_idx * PANEL_K;
    const size_t k = (size_t)job->matrix.k;
    const size_t k_blk = (k0 / job->k_block) * job->k_block;
    const size_t kb = smaller(job->k_block, k - k_blk);
    const size_t k_off = k0 - k_blk;
    double *block = job->shared_b + packed_offset(slot_idx, k_blk, k, TILE_N);
    pack_b_panel_strided(job, tile_col * TILE_N, k0, smaller(PANEL_K, k - k0), kb,
                         block + k_off * SME_NR);
}

static void pack_shared_b(const gemm_job_t *job, size_t task)
{
    const size_t tile_col = task / job->k_panels;
    const size_t k_idx = task % job->k_panels;
    pack_b_chunk(job, job->slab_start + tile_col, tile_col, k_idx);
}

static void pack_shared_inputs(const gemm_job_t *job, size_t task)
{
    if (task >= job->pack_a_tasks) {
        pack_shared_b(job, task - job->pack_a_tasks);
        return;
    }
    pack_a_chunk(job, task / job->k_panels, task % job->k_panels);
}

static bool try_pack_a_row(gemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < job->k_panels) {
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_a_chunk(job, tr, c);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

static bool try_pack_b_col(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
    const size_t base = epoch * job->k_panels;
    const size_t limit = base + job->k_panels;
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < limit) {
        if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_b_chunk(job, tc, slot_idx, c - base);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

enum { PACK_WAIT_FAST_POLLS = 512, PACK_WAIT_CLOCK_INTERVAL = 64 };

typedef bool (*pack_wait_pack_fn)(void *job, size_t index);

/* No timing state lives in the usual ready/help-pack path. */
static __attribute__((noinline, cold)) void pack_wait_long(atomic_size_t *done, size_t target,
                                                         pack_wait_pack_fn try_pack, void *job, size_t index)
{
    const uint64_t frequency = read_cntfrq_el0();
    const uint64_t yield_ticks = frequency * 3 / 10000;
    const uint64_t sleep_ticks = frequency / 500;
    uint64_t started = read_cntvct_el0();
    unsigned spins = 0;
    bool scheduling = false;
    while (atomic_load_explicit(done, memory_order_acquire) < target) {
        if (try_pack && try_pack(job, index)) {
            started = read_cntvct_el0();
            spins = 0;
            scheduling = false;
            continue;
        }

        if (scheduling || (++spins & (PACK_WAIT_CLOCK_INTERVAL - 1)) == 0) {
            const uint64_t elapsed = read_cntvct_el0() - started;
            if (elapsed >= sleep_ticks) {
                scheduling = true;
                usleep(50);
                continue;
            }
            if (elapsed >= yield_ticks) {
                scheduling = true;
                sched_yield();
                continue;
            }
        }
        __asm__ volatile("yield" ::: "memory");
    }
}

static bool wait_a_ready(gemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    const size_t target = job->k_panels;
    if (__builtin_expect(atomic_load_explicit(&s->chunks_done, memory_order_acquire) >= target, 1)) {
        return false;
    }
    unsigned remaining = PACK_WAIT_FAST_POLLS;
    do {
        if (try_pack_a_row(job, tr)) {
            remaining = PACK_WAIT_FAST_POLLS;
        } else if (__builtin_expect(--remaining == 0, 0)) {
            /* A's failed claim means every chunk was already taken. */
            pack_wait_long(&s->chunks_done, target, NULL, NULL, 0);
            break;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    } while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target);
    return true;
}

static bool pack_wait_b(void *job, size_t tc)
{
    return try_pack_b_col((gemm_job_t *)job, tc);
}

static bool wait_b_ready(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t target = (epoch + 1) * job->k_panels;
    if (__builtin_expect(atomic_load_explicit(&s->chunks_done, memory_order_acquire) >= target, 1)) {
        return false;
    }
    unsigned remaining = PACK_WAIT_FAST_POLLS;
    do {
        if (try_pack_b_col(job, tc)) {
            remaining = PACK_WAIT_FAST_POLLS;
        } else if (__builtin_expect(--remaining == 0, 0)) {
            pack_wait_long(&s->chunks_done, target, pack_wait_b, job, tc);
            break;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    } while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target);
    return true;
}

static void release_b_tile(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t done = atomic_fetch_add_explicit(&s->tiles_done, 1, memory_order_acq_rel) + 1;
    if (done == (epoch + 1) * job->tile_rows && tc + job->b_slot_count < job->tile_cols) {
        atomic_store_explicit(&s->active_tc, tc + job->b_slot_count, memory_order_release);
    }
}

static bool neon_help_pack(sme_pool_t *pool, gemm_job_t *job, size_t tail_reserve)
{
    const size_t cur_tile = atomic_load_explicit(&pool->shared_queue.next, memory_order_relaxed);
    const size_t cur_tc = smaller(job->tile_cols, cur_tile / job->tile_rows);
    size_t b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    while (b_cur <= cur_tc && b_cur < job->tile_cols) {
        if (try_pack_b_col(job, b_cur)) return true;
        const size_t slot_idx = b_cur % job->b_slot_count;
        const size_t epoch = b_cur / job->b_slot_count;
        if (atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) < (epoch + 1) * job->k_panels) {
            break;
        }
        if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, b_cur + 1,
                                                    memory_order_relaxed, memory_order_relaxed)) {
            ++b_cur;
        }
    }
    size_t a_cur = atomic_load_explicit(&job->a_pack_cursor, memory_order_relaxed);
    while (a_cur < job->tile_rows) {
        if (try_pack_a_row(job, a_cur)) return true;
        atomic_compare_exchange_weak_explicit(&job->a_pack_cursor, &a_cur, a_cur + 1,
                                              memory_order_relaxed, memory_order_relaxed);
    }
    b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    const size_t lookahead =
        (tail_reserve > 0 && cur_tile + tail_reserve >= pool->shared_queue.end)
            ? job->tile_cols
            : smaller(job->tile_cols, cur_tc + 2);
    for (size_t tc = b_cur; tc < lookahead; ++tc) {
        if (try_pack_b_col(job, tc)) return true;
        const size_t slot_idx = tc % job->b_slot_count;
        const size_t epoch = tc / job->b_slot_count;
        if (tc == b_cur &&
            atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) >= (epoch + 1) * job->k_panels) {
            if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, tc + 1,
                                                        memory_order_relaxed, memory_order_relaxed)) {
                b_cur = tc + 1;
            }
        }
    }
    return false;
}

static void compute_tile(gemm_worker_t *worker, const gemm_job_t *job, size_t tile, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_col = tile / job->tile_rows;
    const size_t tile_row = tile % job->tile_rows;
    const size_t b_idx = job->b_slot_count ? (tile_col % job->b_slot_count) : tile_col;
    const size_t i0 = (job->row_slab_start + tile_row) * TILE_M;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    size_t full_sme_rows = 0, full_sme_cols = 0;
    if (use_sme) {
        full_sme_rows = rows / SME_MR;
        full_sme_cols = cols / SME_NR;
    }
    tile_scratch_t *scratch = worker->scratch;

    const size_t k = (size_t)mat->k;
    const size_t k_block = job->k_block;
#ifdef OZAKI_PHASE56_ABLATIONS
    size_t k_blocks_done = 0;
#endif
    for (size_t k0 = 0; k0 < k; k0 += k_block) {
#ifdef OZAKI_PHASE56_ABLATIONS
        ++k_blocks_done;
#endif
        const size_t kc = smaller(k_block, k - k0);
        const double *a = scratch->a;
        if (job->shared_a) {
            a = job->shared_a + packed_offset(tile_row, k0, k, TILE_M);
        } else {
            pack_a_panel(job, i0, k0, kc, scratch->a);
        }

        const double *b = scratch->b;
        if (job->shared_b) {
            b = job->shared_b + packed_offset(b_idx, k0, k, TILE_N);
        } else {
            pack_b_panel(job, j0, k0, kc, scratch->b);
        }

        if (k <= k_block && rows % SME_MR == 0 && cols % SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
            if (row_major) {
                double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f64_rowmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f64_colmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
#ifdef OZAKI_PHASE56_ABLATIONS
            worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
            return;
        }

        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f64_macro(kc, a, b, scratch->acc,
                                full_sme_rows, full_sme_cols, TILE_N, k0 != 0);
        }
        if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
            for (size_t kk = 0; kk < kc; kk += NEON_KC) {
                const size_t k_sub = smaller(NEON_KC, kc - kk);
                const bool cont = (k0 != 0) || (kk != 0);
                for (size_t i = 0; i < rows; i += SME_MR) {
                    const size_t first_col = i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                    const double *ai = a + i * kc + kk * SME_MR;
                    const size_t live_m = smaller(SME_MR, rows - i);
                    for (size_t j = first_col; j < cols; j += SME_NR) {
                        update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                         ai, SME_MR, b + j * kc + kk * SME_NR, SME_NR,
                                         scratch->acc + i * TILE_N + j, cont);
                    }
                }
            }
        }
    }

    if (row_major) {
        double *row = mat->c + i0 * (size_t)mat->ldc + j0;
        store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                            rows, cols, mat->alpha, mat->beta);
    } else {
        double *col = mat->c + j0 * (size_t)mat->ldc + i0;
        store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                            rows, cols, mat->alpha, mat->beta);
    }
#ifdef OZAKI_PHASE56_ABLATIONS
    worker->sme_tiles += full_sme_rows * full_sme_cols * k_blocks_done;
#endif
}

/* Tall-skinny row-outer L1D-A fast path: pack each 32 x kc strip of A ONCE into
 * L1D-hot scratch->a, then sweep across all tile_cols (<= ROW_OUTER_MAX_TC)
 * multiplying against L2-resident shared_b. Eliminates shared_a DRAM writes and
 * repeated tile_cols x shared_a DRAM reloads on tall LU panel & hybrid trailing GEMMs. */
static void compute_row_strip(gemm_worker_t *worker, const gemm_job_t *job,
                              size_t tile_row, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t i0 = (job->row_slab_start + tile_row) * TILE_M;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const size_t tile_cols = job->slab_cols;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_rows = use_sme ? (rows / SME_MR) : 0;
    tile_scratch_t *scratch = worker->scratch;

    if (k <= PANEL_K) {
        pack_a_panel(job, i0, 0, k, scratch->a);
        const double *a = scratch->a;
        const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * TILE_N;
            const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SME_NR) : 0;
            const double *b = job->shared_b + packed_offset(tc, 0, k, TILE_N);
            if (rows % SME_MR == 0 && cols % SME_NR == 0 &&
                full_sme_rows != 0 && full_sme_cols != 0) {
                if (row_major) {
                    double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                    ozaki_sme_f64_rowmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                } else {
                    double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                    ozaki_sme_f64_colmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                }
#ifdef OZAKI_PHASE56_ABLATIONS
                worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
                continue;
            }
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f64_macro(k, a, b, scratch->acc,
                                    full_sme_rows, full_sme_cols, TILE_N, 0);
            }
            if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
                for (size_t kk = 0; kk < k; kk += NEON_KC) {
                    const size_t k_sub = smaller(NEON_KC, k - kk);
                    const bool cont = (kk != 0);
                    for (size_t i = 0; i < rows; i += SME_MR) {
                        const size_t first_col =
                            i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                        const double *ai = a + i * k + kk * SME_MR;
                        const size_t live_m = smaller(SME_MR, rows - i);
                        for (size_t j = first_col; j < cols; j += SME_NR) {
                            update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                             ai, SME_MR, b + j * k + kk * SME_NR, SME_NR,
                                             scratch->acc + i * TILE_N + j, cont);
                        }
                    }
                }
            }
            if (row_major) {
                double *row = mat->c + i0 * (size_t)mat->ldc + j0;
                store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                                    rows, cols, mat->alpha, mat->beta);
            } else {
                double *col = mat->c + j0 * (size_t)mat->ldc + i0;
                store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                                    rows, cols, mat->alpha, mat->beta);
            }
#ifdef OZAKI_PHASE56_ABLATIONS
            worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
        }
        return;
    }

    /* Multi-panel K (k > PANEL_K): reuse unused scratch->b (512 KB) to hold up to
     * ROW_OUTER_MAX_TC (<= 8 -> 256 KB) independent 32 x 128 accumulators across K panels. */
    double *acc_base = scratch->b;
    for (size_t k0 = 0; k0 < k; k0 += PANEL_K) {
        const size_t kc = smaller(PANEL_K, k - k0);
        pack_a_panel(job, i0, k0, kc, scratch->a);
        const double *a = scratch->a;
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * TILE_N;
            const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SME_NR) : 0;
            const double *b = job->shared_b + packed_offset(tc, k0, k, TILE_N);
            double *acc = acc_base + tc * (TILE_M * TILE_N);
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f64_macro(kc, a, b, acc,
                                    full_sme_rows, full_sme_cols, TILE_N, k0 != 0);
            }
            if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
                for (size_t kk = 0; kk < kc; kk += NEON_KC) {
                    const size_t k_sub = smaller(NEON_KC, kc - kk);
                    const bool cont = (k0 != 0) || (kk != 0);
                    for (size_t i = 0; i < rows; i += SME_MR) {
                        const size_t first_col =
                            i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                        const double *ai = a + i * kc + kk * SME_MR;
                        const size_t live_m = smaller(SME_MR, rows - i);
                        for (size_t j = first_col; j < cols; j += SME_NR) {
                            update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                             ai, SME_MR, b + j * kc + kk * SME_NR, SME_NR,
                                             acc + i * TILE_N + j, cont);
                        }
                    }
                }
            }
#ifdef OZAKI_PHASE56_ABLATIONS
            worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
        }
    }
    for (size_t tc = 0; tc < tile_cols; ++tc) {
        const size_t j0 = (job->slab_start + tc) * TILE_N;
        const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
        const double *acc = acc_base + tc * (TILE_M * TILE_N);
        if (row_major) {
            double *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile(row, (size_t)mat->ldc, acc,
                                rows, cols, mat->alpha, mat->beta);
        } else {
            double *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile(col, (size_t)mat->ldc, acc,
                                rows, cols, mat->alpha, mat->beta);
        }
    }
}

/* Wide-short col-outer L1D-B fast path: pack tiny L2-resident shared_a once,
 * then each worker packs one 128 x k strip of B into L1D/L2-hot scratch->b
 * and sweeps all tile_rows (<= COL_OUTER_MAX_TR) without allocating or writing
 * shared_b to DRAM/SLC (targets U12 TRSM sub-GEMMs). */
static void compute_col_strip(gemm_worker_t *worker, const gemm_job_t *job,
                              size_t tile_col, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const size_t tile_rows = job->tile_rows;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_cols = use_sme ? (cols / SME_NR) : 0;
    tile_scratch_t *scratch = worker->scratch;

    pack_b_panel(job, j0, 0, k, scratch->b);
    const double *b = scratch->b;
    const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
    for (size_t tr = 0; tr < tile_rows; ++tr) {
        const size_t i0 = (job->row_slab_start + tr) * TILE_M;
        const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
        const size_t full_sme_rows = use_sme ? (rows / SME_MR) : 0;
        const double *a = job->shared_a + packed_offset(tr, 0, k, TILE_M);
        if (rows % SME_MR == 0 && cols % SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            if (row_major) {
                double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f64_rowmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f64_colmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
#ifdef OZAKI_PHASE56_ABLATIONS
            worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
            continue;
        }
        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f64_macro(k, a, b, scratch->acc,
                                full_sme_rows, full_sme_cols, TILE_N, 0);
        }
        if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
            for (size_t kk = 0; kk < k; kk += NEON_KC) {
                const size_t k_sub = smaller(NEON_KC, k - kk);
                const bool cont = (kk != 0);
                for (size_t i = 0; i < rows; i += SME_MR) {
                    const size_t first_col =
                        i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                    const double *ai = a + i * k + kk * SME_MR;
                    const size_t live_m = smaller(SME_MR, rows - i);
                    for (size_t j = first_col; j < cols; j += SME_NR) {
                        update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                         ai, SME_MR, b + j * k + kk * SME_NR, SME_NR,
                                         scratch->acc + i * TILE_N + j, cont);
                    }
                }
            }
        }
        if (row_major) {
            double *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                                rows, cols, mat->alpha, mat->beta);
        } else {
            double *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                                rows, cols, mat->alpha, mat->beta);
        }
#ifdef OZAKI_PHASE56_ABLATIONS
        worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
    }
}

/* ============================================================================
 * Native IEEE-754 FP32 SME + .S NEON SGEMM Engine
 * ============================================================================ */

static inline void transpose4x4_store_f32(const float *r0, const float *r1,
                                          const float *r2, const float *r3,
                                          float *o0, float *o1, float *o2, float *o3)
{
    const float32x4_t a0 = vld1q_f32(r0);
    const float32x4_t a1 = vld1q_f32(r1);
    const float32x4_t a2 = vld1q_f32(r2);
    const float32x4_t a3 = vld1q_f32(r3);
    const float32x4x2_t t01 = vtrnq_f32(a0, a1);
    const float32x4x2_t t23 = vtrnq_f32(a2, a3);
    const float64x2_t p0 = vreinterpretq_f64_f32(t01.val[0]);
    const float64x2_t p1 = vreinterpretq_f64_f32(t01.val[1]);
    const float64x2_t p2 = vreinterpretq_f64_f32(t23.val[0]);
    const float64x2_t p3 = vreinterpretq_f64_f32(t23.val[1]);
    vst1q_f32(o0, vreinterpretq_f32_f64(vtrn1q_f64(p0, p2)));
    vst1q_f32(o1, vreinterpretq_f32_f64(vtrn1q_f64(p1, p3)));
    vst1q_f32(o2, vreinterpretq_f32_f64(vtrn2q_f64(p0, p2)));
    vst1q_f32(o3, vreinterpretq_f32_f64(vtrn2q_f64(p1, p3)));
}

static inline void pack_panel_strided_f32(const float *src, size_t vec_stride, size_t k_stride,
                                          size_t vectors, size_t kc, size_t width,
                                          size_t strip_k, float *packed)
{
    for (size_t start = 0; start < vectors; start += width) {
        const size_t live = smaller(width, vectors - start);
        const float *block = src + start * vec_stride;
        float *out = packed + start * strip_k;
        if (vec_stride == 1) {
            if (width == 32 && live == 32) {
                for (size_t p = 0; p < kc; ++p) {
                    const float *s = block + p * k_stride;
                    float *d = out + p * 32;
                    const float32x4_t v0 = vld1q_f32(s + 0);
                    const float32x4_t v1 = vld1q_f32(s + 4);
                    const float32x4_t v2 = vld1q_f32(s + 8);
                    const float32x4_t v3 = vld1q_f32(s + 12);
                    const float32x4_t v4 = vld1q_f32(s + 16);
                    const float32x4_t v5 = vld1q_f32(s + 20);
                    const float32x4_t v6 = vld1q_f32(s + 24);
                    const float32x4_t v7 = vld1q_f32(s + 28);
                    vst1q_f32(d + 0,  v0);
                    vst1q_f32(d + 4,  v1);
                    vst1q_f32(d + 8,  v2);
                    vst1q_f32(d + 12, v3);
                    vst1q_f32(d + 16, v4);
                    vst1q_f32(d + 20, v5);
                    vst1q_f32(d + 24, v6);
                    vst1q_f32(d + 28, v7);
                }
            } else {
                for (size_t p = 0; p < kc; ++p) {
                    const float *slice = block + p * k_stride;
                    float *dst = out + p * width;
                    size_t v = 0;
                    for (; v + 3 < live; v += 4) {
                        vst1q_f32(dst + v, vld1q_f32(slice + v));
                    }
                    for (; v < live; ++v) dst[v] = slice[v];
                }
            }
        } else {
            size_t p = 0;
            if (live <= 32 && vec_stride >= 512) {
                float tile[32][16];
                for (; p + 15 < kc; p += 16) {
                    for (size_t v = 0; v < live; ++v) {
                        const float *src_v = block + v * vec_stride + p;
                        float *dst_v = tile[v];
                        vst1q_f32(dst_v + 0,  vld1q_f32(src_v + 0));
                        vst1q_f32(dst_v + 4,  vld1q_f32(src_v + 4));
                        vst1q_f32(dst_v + 8,  vld1q_f32(src_v + 8));
                        vst1q_f32(dst_v + 12, vld1q_f32(src_v + 12));
                    }
                    for (size_t pk = 0; pk < 16; pk += 4) {
                        float *o0 = out + (p + pk + 0) * width;
                        float *o1 = out + (p + pk + 1) * width;
                        float *o2 = out + (p + pk + 2) * width;
                        float *o3 = out + (p + pk + 3) * width;
                        size_t v = 0;
                        for (; v + 3 < live; v += 4) {
                            transpose4x4_store_f32(
                                &tile[v + 0][pk], &tile[v + 1][pk],
                                &tile[v + 2][pk], &tile[v + 3][pk],
                                o0 + v, o1 + v, o2 + v, o3 + v);
                        }
                        for (; v < live; ++v) {
                            o0[v] = tile[v][pk + 0];
                            o1[v] = tile[v][pk + 1];
                            o2[v] = tile[v][pk + 2];
                            o3[v] = tile[v][pk + 3];
                        }
                    }
                }
            }
            for (; p + 3 < kc; p += 4) {
                float *o0 = out + (p + 0) * width;
                float *o1 = out + (p + 1) * width;
                float *o2 = out + (p + 2) * width;
                float *o3 = out + (p + 3) * width;
                size_t v = 0;
                for (; v + 3 < live; v += 4) {
                    transpose4x4_store_f32(
                        block + (v + 0) * vec_stride + p,
                        block + (v + 1) * vec_stride + p,
                        block + (v + 2) * vec_stride + p,
                        block + (v + 3) * vec_stride + p,
                        o0 + v, o1 + v, o2 + v, o3 + v);
                }
                for (; v < live; ++v) {
                    const float *tail = block + v * vec_stride + p;
                    o0[v] = tail[0];
                    o1[v] = tail[1];
                    o2[v] = tail[2];
                    o3[v] = tail[3];
                }
            }
            for (; p < kc; ++p) {
                float *o0 = out + p * width;
                for (size_t v = 0; v < live; ++v) {
                    o0[v] = block[v * vec_stride + p];
                }
            }
        }
    }
}

static void scalar_edge_f32(size_t mr, size_t nr, size_t kc, const float *a, size_t a_step,
                            const float *b, size_t b_step, float *acc, bool continuation)
{
    for (size_t i = 0; i < mr; ++i) {
        float *row = acc + i * SGEMM_TILE_N;
        for (size_t j = 0; j < nr; ++j) {
            float value = continuation ? row[j] : 0.0f;
            for (size_t p = 0; p < kc; ++p) {
                value = fmaf(a[p * a_step + i], b[p * b_step + j], value);
            }
            row[j] = value;
        }
    }
}

/* Dispatch hand-tuned AArch64 NEON FP32 .S microkernels:
 *   - 5x16 (exact 20 accumulators) + 4x16 (16 accumulators) tile 32-row strips
 *     as 5+5+5+5+4+4+4 with zero 24-acc M-core drop.
 *   - 8x8 (16 accumulators) covers nr = 8..15 partial column tails. */
static void update_microtile_f32(size_t mr, size_t nr, size_t kc,
                                 const float *a, size_t a_step, const float *b, size_t b_step,
                                 float *acc, bool continuation)
{
    const bool packed_32 = (a_step == SGEMM_SME_MR && b_step == SGEMM_SME_NR);
    size_t j = 0;
    while (j < nr) {
        const size_t cols_left = nr - j;
        if (packed_32 && cols_left >= 16) {
            size_t i = 0;
            while (i < mr) {
                const size_t rows_left = mr - i;
                size_t live_m;
                if (rows_left == 4 || rows_left == 8 || rows_left == 12 || rows_left == 16) {
                    live_m = 4;
                } else if (rows_left >= 5) {
                    live_m = 5;
                } else {
                    live_m = rows_left;
                }
                float *micro = acc + i * SGEMM_TILE_N + j;
                if (live_m == 5) {
                    ozaki_neon_f32_5x16(kc, a + i, b + j, micro, SGEMM_TILE_N, continuation);
                } else if (live_m == 4) {
                    ozaki_neon_f32_4x16(kc, a + i, b + j, micro, SGEMM_TILE_N, continuation);
                } else {
                    scalar_edge_f32(live_m, 16, kc, a + i, a_step, b + j, b_step, micro, continuation);
                }
                i += live_m;
            }
            j += 16;
        } else if (packed_32 && cols_left >= 8) {
            size_t i = 0;
            while (i + 7 < mr) {
                ozaki_neon_f32_8x8(kc, a + i, b + j, acc + i * SGEMM_TILE_N + j,
                                   SGEMM_TILE_N, continuation);
                i += 8;
            }
            if (i < mr) {
                scalar_edge_f32(mr - i, 8, kc, a + i, a_step, b + j, b_step,
                                acc + i * SGEMM_TILE_N + j, continuation);
            }
            j += 8;
        } else {
            scalar_edge_f32(mr, cols_left, kc, a, a_step, b + j, b_step, acc + j, continuation);
            j += cols_left;
        }
    }
}

static inline void store_line_f32(float *dst, const float *acc, size_t acc_step,
                                  size_t count, float alpha, float beta)
{
    if (beta == 0.0f) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step];
    } else if (beta == 1.0f) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + dst[i];
    } else {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + beta * dst[i];
    }
}

static void store_colmajor_tile_f32(float *dst, size_t ld, const float *acc,
                                    size_t rows, size_t cols, float alpha, float beta)
{
    const float32x4_t av = vdupq_n_f32(alpha);
    const float32x4_t bv = vdupq_n_f32(beta);
    size_t col = 0;
    for (; col + 3 < cols; col += 4) {
        float *c0 = dst + (col + 0) * ld;
        float *c1 = dst + (col + 1) * ld;
        float *c2 = dst + (col + 2) * ld;
        float *c3 = dst + (col + 3) * ld;
        size_t row = 0;
        for (; row + 3 < rows; row += 4) {
            const float *top = acc + row * SGEMM_TILE_N + col;
            const float32x4_t a0 = vld1q_f32(top + 0 * SGEMM_TILE_N);
            const float32x4_t a1 = vld1q_f32(top + 1 * SGEMM_TILE_N);
            const float32x4_t a2 = vld1q_f32(top + 2 * SGEMM_TILE_N);
            const float32x4_t a3 = vld1q_f32(top + 3 * SGEMM_TILE_N);
            const float32x4x2_t t01 = vtrnq_f32(a0, a1);
            const float32x4x2_t t23 = vtrnq_f32(a2, a3);
            const float64x2_t p0 = vreinterpretq_f64_f32(t01.val[0]);
            const float64x2_t p1 = vreinterpretq_f64_f32(t01.val[1]);
            const float64x2_t p2 = vreinterpretq_f64_f32(t23.val[0]);
            const float64x2_t p3 = vreinterpretq_f64_f32(t23.val[1]);
            float32x4_t x0 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn1q_f64(p0, p2)));
            float32x4_t x1 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn1q_f64(p1, p3)));
            float32x4_t x2 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn2q_f64(p0, p2)));
            float32x4_t x3 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn2q_f64(p1, p3)));
            if (beta != 0.0f) {
                float32x4_t o0 = vld1q_f32(c0 + row);
                float32x4_t o1 = vld1q_f32(c1 + row);
                float32x4_t o2 = vld1q_f32(c2 + row);
                float32x4_t o3 = vld1q_f32(c3 + row);
                if (beta != 1.0f) {
                    o0 = vmulq_f32(bv, o0);
                    o1 = vmulq_f32(bv, o1);
                    o2 = vmulq_f32(bv, o2);
                    o3 = vmulq_f32(bv, o3);
                }
                x0 = vaddq_f32(x0, o0);
                x1 = vaddq_f32(x1, o1);
                x2 = vaddq_f32(x2, o2);
                x3 = vaddq_f32(x3, o3);
            }
            vst1q_f32(c0 + row, x0);
            vst1q_f32(c1 + row, x1);
            vst1q_f32(c2 + row, x2);
            vst1q_f32(c3 + row, x3);
        }
        if (row < rows) {
            const float *tail = acc + row * SGEMM_TILE_N + col;
            store_line_f32(c0 + row, tail + 0, SGEMM_TILE_N, rows - row, alpha, beta);
            store_line_f32(c1 + row, tail + 1, SGEMM_TILE_N, rows - row, alpha, beta);
            store_line_f32(c2 + row, tail + 2, SGEMM_TILE_N, rows - row, alpha, beta);
            store_line_f32(c3 + row, tail + 3, SGEMM_TILE_N, rows - row, alpha, beta);
        }
    }
    for (; col < cols; ++col) {
        store_line_f32(dst + col * ld, acc + col, SGEMM_TILE_N, rows, alpha, beta);
    }
}

static void store_rowmajor_tile_f32(float *dst, size_t ld, const float *acc,
                                    size_t rows, size_t cols, float alpha, float beta)
{
    const float32x4_t av = vdupq_n_f32(alpha);
    const float32x4_t bv = vdupq_n_f32(beta);
    for (size_t row = 0; row < rows; ++row) {
        float *out = dst + row * ld;
        const float *in = acc + row * SGEMM_TILE_N;
        size_t col = 0;
        if (beta == 0.0f) {
            for (; col + 3 < cols; col += 4) {
                vst1q_f32(out + col, vmulq_f32(av, vld1q_f32(in + col)));
            }
        } else if (beta == 1.0f) {
            for (; col + 3 < cols; col += 4) {
                const float32x4_t x = vmulq_f32(av, vld1q_f32(in + col));
                vst1q_f32(out + col, vaddq_f32(x, vld1q_f32(out + col)));
            }
        } else {
            for (; col + 3 < cols; col += 4) {
                const float32x4_t x = vmulq_f32(av, vld1q_f32(in + col));
                const float32x4_t old = vmulq_f32(bv, vld1q_f32(out + col));
                vst1q_f32(out + col, vaddq_f32(x, old));
            }
        }
        if (col < cols) store_line_f32(out + col, in + col, 1, cols - col, alpha, beta);
    }
}

static void pack_b_panel_strided_f32(const sgemm_job_t *job, size_t j0, size_t k0, size_t kc,
                                     size_t strip_k, float *dst)
{
    const sgemm_matrix_t *mat = &job->matrix;
    const size_t cols = smaller(SGEMM_TILE_N, (size_t)mat->n - j0);
    const float *b = mat->b + k0 * job->b.row + j0 * job->b.col;
    pack_panel_strided_f32(b, job->b.col, job->b.row, cols, kc, SGEMM_SME_NR, strip_k, dst);
}

static void pack_b_panel_f32(const sgemm_job_t *job, size_t j0, size_t k0, size_t kc, float *dst)
{
    pack_b_panel_strided_f32(job, j0, k0, kc, kc, dst);
}

static void pack_a_panel_strided_f32(const sgemm_job_t *job, size_t i0, size_t k0, size_t kc,
                                     size_t strip_k, float *dst)
{
    const sgemm_matrix_t *mat = &job->matrix;
    const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
    const float *a = mat->a + i0 * job->a.row + k0 * job->a.col;
    pack_panel_strided_f32(a, job->a.row, job->a.col, rows, kc, SGEMM_SME_MR, strip_k, dst);
}

static void pack_a_panel_f32(const sgemm_job_t *job, size_t i0, size_t k0, size_t kc, float *dst)
{
    pack_a_panel_strided_f32(job, i0, k0, kc, kc, dst);
}

static void pack_a_chunk_f32(const sgemm_job_t *job, size_t tile_row, size_t k_idx)
{
    const size_t k0 = k_idx * SGEMM_PANEL_K;
    const size_t k = (size_t)job->matrix.k;
    const size_t k_blk = (k0 / job->k_block) * job->k_block;
    const size_t kb = smaller(job->k_block, k - k_blk);
    const size_t k_off = k0 - k_blk;
    float *block = job->shared_a + packed_offset(tile_row, k_blk, k, SGEMM_TILE_M);
    pack_a_panel_strided_f32(job, (job->row_slab_start + tile_row) * SGEMM_TILE_M, k0,
                             smaller(SGEMM_PANEL_K, k - k0), kb, block + k_off * SGEMM_SME_MR);
}

static void pack_b_chunk_f32(const sgemm_job_t *job, size_t tile_col, size_t slot_idx, size_t k_idx)
{
    const size_t k0 = k_idx * SGEMM_PANEL_K;
    const size_t k = (size_t)job->matrix.k;
    const size_t k_blk = (k0 / job->k_block) * job->k_block;
    const size_t kb = smaller(job->k_block, k - k_blk);
    const size_t k_off = k0 - k_blk;
    float *block = job->shared_b + packed_offset(slot_idx, k_blk, k, SGEMM_TILE_N);
    pack_b_panel_strided_f32(job, tile_col * SGEMM_TILE_N, k0,
                             smaller(SGEMM_PANEL_K, k - k0), kb, block + k_off * SGEMM_SME_NR);
}

static void pack_shared_b_f32(const sgemm_job_t *job, size_t task)
{
    const size_t tile_col = task / job->k_panels;
    const size_t k_idx = task % job->k_panels;
    pack_b_chunk_f32(job, job->slab_start + tile_col, tile_col, k_idx);
}

static void pack_shared_inputs_f32(const sgemm_job_t *job, size_t task)
{
    if (task >= job->pack_a_tasks) {
        pack_shared_b_f32(job, task - job->pack_a_tasks);
        return;
    }
    pack_a_chunk_f32(job, task / job->k_panels, task % job->k_panels);
}

static bool try_pack_a_row_f32(sgemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < job->k_panels) {
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_a_chunk_f32(job, tr, c);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

static bool try_pack_b_col_f32(sgemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
    const size_t base = epoch * job->k_panels;
    const size_t limit = base + job->k_panels;
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < limit) {
        if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_b_chunk_f32(job, tc, slot_idx, c - base);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

static bool wait_a_ready_f32(sgemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    const size_t target = job->k_panels;
    if (__builtin_expect(atomic_load_explicit(&s->chunks_done, memory_order_acquire) >= target, 1)) {
        return false;
    }
    unsigned remaining = PACK_WAIT_FAST_POLLS;
    do {
        if (try_pack_a_row_f32(job, tr)) {
            remaining = PACK_WAIT_FAST_POLLS;
        } else if (__builtin_expect(--remaining == 0, 0)) {
            /* A's failed claim means every chunk was already taken. */
            pack_wait_long(&s->chunks_done, target, NULL, NULL, 0);
            break;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    } while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target);
    return true;
}

static bool pack_wait_b_f32(void *job, size_t tc)
{
    return try_pack_b_col_f32((sgemm_job_t *)job, tc);
}

static bool wait_b_ready_f32(sgemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t target = (epoch + 1) * job->k_panels;
    if (__builtin_expect(atomic_load_explicit(&s->chunks_done, memory_order_acquire) >= target, 1)) {
        return false;
    }
    unsigned remaining = PACK_WAIT_FAST_POLLS;
    do {
        if (try_pack_b_col_f32(job, tc)) {
            remaining = PACK_WAIT_FAST_POLLS;
        } else if (__builtin_expect(--remaining == 0, 0)) {
            pack_wait_long(&s->chunks_done, target, pack_wait_b_f32, job, tc);
            break;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    } while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target);
    return true;
}

static void release_b_tile_f32(sgemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t done = atomic_fetch_add_explicit(&s->tiles_done, 1, memory_order_acq_rel) + 1;
    if (done == (epoch + 1) * job->tile_rows && tc + job->b_slot_count < job->tile_cols) {
        atomic_store_explicit(&s->active_tc, tc + job->b_slot_count, memory_order_release);
    }
}

static bool neon_help_pack_f32(sme_pool_t *pool, sgemm_job_t *job, size_t tail_reserve)
{
    const size_t cur_tile = atomic_load_explicit(&pool->shared_queue.next, memory_order_relaxed);
    const size_t cur_tc = smaller(job->tile_cols, cur_tile / job->tile_rows);
    size_t b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    while (b_cur <= cur_tc && b_cur < job->tile_cols) {
        if (try_pack_b_col_f32(job, b_cur)) return true;
        const size_t slot_idx = b_cur % job->b_slot_count;
        const size_t epoch = b_cur / job->b_slot_count;
        if (atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) < (epoch + 1) * job->k_panels) {
            break;
        }
        if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, b_cur + 1,
                                                    memory_order_relaxed, memory_order_relaxed)) {
            ++b_cur;
        }
    }
    size_t a_cur = atomic_load_explicit(&job->a_pack_cursor, memory_order_relaxed);
    while (a_cur < job->tile_rows) {
        if (try_pack_a_row_f32(job, a_cur)) return true;
        atomic_compare_exchange_weak_explicit(&job->a_pack_cursor, &a_cur, a_cur + 1,
                                              memory_order_relaxed, memory_order_relaxed);
    }
    b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    const size_t lookahead =
        (tail_reserve > 0 && cur_tile + tail_reserve >= pool->shared_queue.end)
            ? job->tile_cols
            : smaller(job->tile_cols, cur_tc + 2);
    for (size_t tc = b_cur; tc < lookahead; ++tc) {
        if (try_pack_b_col_f32(job, tc)) return true;
        const size_t slot_idx = tc % job->b_slot_count;
        const size_t epoch = tc / job->b_slot_count;
        if (tc == b_cur &&
            atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) >= (epoch + 1) * job->k_panels) {
            if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, tc + 1,
                                                        memory_order_relaxed, memory_order_relaxed)) {
                b_cur = tc + 1;
            }
        }
    }
    return false;
}

static inline void accumulate_neon_remainder_f32(
    size_t rows, size_t cols, size_t kc,
    size_t full_sme_rows, size_t full_sme_cols,
    const float *a, const float *b, float *acc, bool k_continuation)
{
    for (size_t kk = 0; kk < kc; kk += SGEMM_NEON_KC) {
        const size_t k_sub = smaller(SGEMM_NEON_KC, kc - kk);
        const bool cont = k_continuation || (kk != 0);
        if (full_sme_rows == 0 && full_sme_cols == 0) {
            for (size_t j = 0; j < cols; j += SGEMM_SME_NR) {
                const float *bj = b + j * kc + kk * SGEMM_SME_NR;
                const size_t live_n = smaller(SGEMM_SME_NR, cols - j);
                for (size_t i = 0; i < rows; i += SGEMM_SME_MR) {
                    update_microtile_f32(smaller(SGEMM_SME_MR, rows - i), live_n, k_sub,
                                         a + i * kc + kk * SGEMM_SME_MR, SGEMM_SME_MR,
                                         bj, SGEMM_SME_NR,
                                         acc + i * SGEMM_TILE_N + j, cont);
                }
            }
        } else {
            for (size_t i = 0; i < rows; i += SGEMM_SME_MR) {
                const size_t first_col =
                    i < full_sme_rows * SGEMM_SME_MR ? full_sme_cols * SGEMM_SME_NR : 0;
                const float *ai = a + i * kc + kk * SGEMM_SME_MR;
                const size_t live_m = smaller(SGEMM_SME_MR, rows - i);
                for (size_t j = first_col; j < cols; j += SGEMM_SME_NR) {
                    update_microtile_f32(live_m, smaller(SGEMM_SME_NR, cols - j), k_sub,
                                         ai, SGEMM_SME_MR, b + j * kc + kk * SGEMM_SME_NR,
                                         SGEMM_SME_NR, acc + i * SGEMM_TILE_N + j, cont);
                }
            }
        }
    }
}

static void compute_tile_f32_scratch(tile_scratch_t *scratch, const sgemm_job_t *job,
                                     size_t tile, bool use_sme)
{
    const sgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_col = tile / job->tile_rows;
    const size_t tile_row = tile % job->tile_rows;
    const size_t b_idx = job->b_slot_count ? (tile_col % job->b_slot_count) : tile_col;
    const size_t i0 = (job->row_slab_start + tile_row) * SGEMM_TILE_M;
    const size_t j0 = (job->slab_start + tile_col) * SGEMM_TILE_N;
    const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
    const size_t cols = smaller(SGEMM_TILE_N, (size_t)mat->n - j0);
    const size_t full_sme_rows = use_sme ? (rows / SGEMM_SME_MR) : 0;
    const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;

    float *sa = (float *)scratch->a;
    float *sb = (float *)scratch->b;
    float *acc = (float *)scratch->acc;

    const size_t k = (size_t)mat->k;
    const size_t k_block = job->k_block;
    for (size_t k0 = 0; k0 < k; k0 += k_block) {
        const size_t kc = smaller(k_block, k - k0);
        const float *a = sa;
        if (job->shared_a) {
            a = job->shared_a + packed_offset(tile_row, k0, k, SGEMM_TILE_M);
        } else {
            pack_a_panel_f32(job, i0, k0, kc, sa);
        }

        const float *b = sb;
        if (job->shared_b) {
            b = job->shared_b + packed_offset(b_idx, k0, k, SGEMM_TILE_N);
        } else {
            pack_b_panel_f32(job, j0, k0, kc, sb);
        }

        if (k <= k_block && rows % SGEMM_SME_MR == 0 && cols % SGEMM_SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            const int beta_mode = mat->beta == 0.0f ? 0 : mat->beta == 1.0f ? 1 : 2;
            if (row_major) {
                float *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f32_rowmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                float *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f32_colmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
            return;
        }

        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f32_macro(kc, a, b, acc, full_sme_rows, full_sme_cols,
                                SGEMM_TILE_N, k0 != 0);
        }
        if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
            accumulate_neon_remainder_f32(rows, cols, kc, full_sme_rows, full_sme_cols,
                                          a, b, acc, k0 != 0);
        }
    }

    if (row_major) {
        float *row = mat->c + i0 * (size_t)mat->ldc + j0;
        store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
    } else {
        float *col = mat->c + j0 * (size_t)mat->ldc + i0;
        store_colmajor_tile_f32(col, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
    }
}

static void compute_tile_f32(gemm_worker_t *worker, const sgemm_job_t *job,
                             size_t tile, bool use_sme)
{
    compute_tile_f32_scratch(worker->scratch, job, tile, use_sme);
}

static void compute_row_strip_f32(gemm_worker_t *worker, const sgemm_job_t *job,
                                  size_t tile_row, bool use_sme)
{
    const sgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t i0 = (job->row_slab_start + tile_row) * SGEMM_TILE_M;
    const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
    const size_t tile_cols = job->slab_cols;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_rows = use_sme ? (rows / SGEMM_SME_MR) : 0;
    tile_scratch_t *scratch = worker->scratch;
    float *sa = (float *)scratch->a;
    float *acc_single = (float *)scratch->acc;

    if (k <= SGEMM_PANEL_K) {
        pack_a_panel_f32(job, i0, 0, k, sa);
        const int beta_mode = mat->beta == 0.0f ? 0 : mat->beta == 1.0f ? 1 : 2;
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * SGEMM_TILE_N;
            const size_t cols = smaller(SGEMM_TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;
            const float *b = job->shared_b + packed_offset(tc, 0, k, SGEMM_TILE_N);
            if (rows % SGEMM_SME_MR == 0 && cols % SGEMM_SME_NR == 0 &&
                full_sme_rows != 0 && full_sme_cols != 0) {
                if (row_major) {
                    float *c = mat->c + i0 * (size_t)mat->ldc + j0;
                    ozaki_sme_f32_rowmajor(k, sa, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                } else {
                    float *c = mat->c + j0 * (size_t)mat->ldc + i0;
                    ozaki_sme_f32_colmajor(k, sa, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                }
                continue;
            }
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f32_macro(k, sa, b, acc_single, full_sme_rows, full_sme_cols,
                                    SGEMM_TILE_N, 0);
            }
            if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
                accumulate_neon_remainder_f32(rows, cols, k, full_sme_rows, full_sme_cols,
                                              sa, b, acc_single, false);
            }
            if (row_major) {
                float *row = mat->c + i0 * (size_t)mat->ldc + j0;
                store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc_single,
                                        rows, cols, mat->alpha, mat->beta);
            } else {
                float *col = mat->c + j0 * (size_t)mat->ldc + i0;
                store_colmajor_tile_f32(col, (size_t)mat->ldc, acc_single,
                                        rows, cols, mat->alpha, mat->beta);
            }
        }
        return;
    }

    float *acc_base = (float *)scratch->b;
    for (size_t k0 = 0; k0 < k; k0 += SGEMM_PANEL_K) {
        const size_t kc = smaller(SGEMM_PANEL_K, k - k0);
        pack_a_panel_f32(job, i0, k0, kc, sa);
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * SGEMM_TILE_N;
            const size_t cols = smaller(SGEMM_TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;
            const float *b = job->shared_b + packed_offset(tc, k0, k, SGEMM_TILE_N);
            float *acc = acc_base + tc * (SGEMM_TILE_M * SGEMM_TILE_N);
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f32_macro(kc, sa, b, acc, full_sme_rows, full_sme_cols,
                                    SGEMM_TILE_N, k0 != 0);
            }
            if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
                accumulate_neon_remainder_f32(rows, cols, kc, full_sme_rows, full_sme_cols,
                                              sa, b, acc, k0 != 0);
            }
        }
    }
    for (size_t tc = 0; tc < tile_cols; ++tc) {
        const size_t j0 = (job->slab_start + tc) * SGEMM_TILE_N;
        const size_t cols = smaller(SGEMM_TILE_N, (size_t)mat->n - j0);
        const float *acc = acc_base + tc * (SGEMM_TILE_M * SGEMM_TILE_N);
        if (row_major) {
            float *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        } else {
            float *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile_f32(col, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        }
    }
}

static void compute_col_strip_f32(gemm_worker_t *worker, const sgemm_job_t *job,
                                  size_t tile_col, bool use_sme)
{
    const sgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t j0 = (job->slab_start + tile_col) * SGEMM_TILE_N;
    const size_t cols = smaller(SGEMM_TILE_N, (size_t)mat->n - j0);
    const size_t tile_rows = job->tile_rows;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;
    tile_scratch_t *scratch = worker->scratch;
    float *sb = (float *)scratch->b;
    float *acc = (float *)scratch->acc;

    pack_b_panel_f32(job, j0, 0, k, sb);
    const int beta_mode = mat->beta == 0.0f ? 0 : mat->beta == 1.0f ? 1 : 2;
    for (size_t tr = 0; tr < tile_rows; ++tr) {
        const size_t i0 = (job->row_slab_start + tr) * SGEMM_TILE_M;
        const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
        const size_t full_sme_rows = use_sme ? (rows / SGEMM_SME_MR) : 0;
        const float *a = job->shared_a + packed_offset(tr, 0, k, SGEMM_TILE_M);
        if (rows % SGEMM_SME_MR == 0 && cols % SGEMM_SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            if (row_major) {
                float *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f32_rowmajor(k, a, sb, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                float *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f32_colmajor(k, a, sb, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
            continue;
        }
        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f32_macro(k, a, sb, acc, full_sme_rows, full_sme_cols, SGEMM_TILE_N, 0);
        }
        if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
            accumulate_neon_remainder_f32(rows, cols, k, full_sme_rows, full_sme_cols,
                                          a, sb, acc, false);
        }
        if (row_major) {
            float *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        } else {
            float *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile_f32(col, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        }
    }
}

static bool claim_tile(tile_queue_t *queue, size_t *task, size_t reserve)
{
    const size_t limit = queue->end > reserve ? queue->end - reserve : 0;
    size_t next = atomic_load_explicit(&queue->next, memory_order_relaxed);
    while (next < limit) {
        if (atomic_compare_exchange_weak_explicit(&queue->next, &next, next + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            *task = next;
            return true;
        }
    }
    return false;
}

#ifdef OZAKI_PHASE56_ABLATIONS
static _Atomic uint64_t completed_sme_tiles;
#endif

static inline void release_cluster(sme_pool_t *pool, int *held_cluster)
{
    if (*held_cluster >= 0) {
        atomic_store_explicit(&pool->cluster_sme[*held_cluster].busy, 0, memory_order_seq_cst);
        *held_cluster = -1;
    }
}

static bool dynamic_tile_kernel(gemm_worker_t *worker, int *held_cluster)
{
    sme_pool_t *pool = worker->pool;
    if (atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
        release_cluster(pool, held_cluster);
        return worker->use_sme;
    }
    const uint64_t raw = read_tpidr_el0_raw();
    const unsigned cpu = (unsigned)(raw & 0xfffu);
    const unsigned cluster = (unsigned)((raw >> 12) & 0xffu);
    if ((raw >> 20) != 0 || cpu >= pool->cpu_budget || cluster >= (unsigned)OZAKI_SME_MAX_CLUSTERS) {
        atomic_store_explicit(&pool->placement_failed, true, memory_order_release);
        release_cluster(pool, held_cluster);
        return worker->use_sme;
    }
    if (*held_cluster >= 0 && *held_cluster != (int)cluster) {
        release_cluster(pool, held_cluster);
    }
    if (*held_cluster < 0) {
        int available = 0;
        atomic_int *busy = &pool->cluster_sme[cluster].busy;
        if (atomic_load_explicit(busy, memory_order_seq_cst) == 0 &&
            atomic_compare_exchange_strong_explicit(busy, &available, 1, memory_order_seq_cst,
                                                     memory_order_relaxed)) {
            *held_cluster = (int)cluster;
        }
    }
    if (atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
        release_cluster(pool, held_cluster);
        return worker->use_sme;
    }
    return *held_cluster >= 0;
}

static inline size_t active_tail_reserve(const sme_pool_t *pool, cluster_mode_t mode,
                                         bool use_sme, int tier_idx, size_t tail_reserve,
                                         bool is_sgemm)
{
    if (use_sme || tail_reserve == 0) return 0;
    if (mode != CLUSTER_STATIC && mode != CLUSTER_TIMING &&
        atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
        return 0;
    }
    if (mode == CLUSTER_TIMING && pool->num_tiers >= 2 && tier_idx == 0 &&
        pool->sme_threads > 0) {
        const size_t t0_cap = is_sgemm ? ((size_t)pool->sme_threads * 8u)
                                       : (size_t)pool->sme_threads;
        return smaller(tail_reserve, t0_cap);
    }
    return tail_reserve;
}

/* ============================================================================
 * 100% Public-API CLUSTER_TIMING Dynamic Cluster Scheduler
 * ============================================================================ */

static inline double probe_bg_burn(double acc)
{
    float64x2_t v0 = vdupq_n_f64(acc);
    const float64x2_t v1 = vdupq_n_f64(1.0000001);
    const float64x2_t v2 = vdupq_n_f64(0.9999999);
    for (int i = 0; i < 8; ++i) {
        v0 = vfmaq_f64(v0, v1, v2);
        __asm__ volatile("" : "+w"(v0));
    }
    const double out = vgetq_lane_f64(v0, 0);
    return out > 1e6 ? 1.0 : out;
}

static inline bool timing_ge_pct(uint64_t lhs, uint64_t rhs, uint64_t pct)
{
    return ((__uint128_t)lhs * (__uint128_t)100u) >=
           ((__uint128_t)rhs * (__uint128_t)pct);
}

static inline bool timing_le_pct(uint64_t lhs, uint64_t rhs, uint64_t pct)
{
    return ((__uint128_t)lhs * (__uint128_t)100u) <=
           ((__uint128_t)rhs * (__uint128_t)pct);
}

static inline bool is_super_speed_outlier(uint64_t meas_ns, uint64_t tier0_solo,
                                          uint64_t tier1_ref)
{
    if (meas_ns == 0 || tier0_solo == 0) return false;
    if (timing_le_pct(meas_ns, tier0_solo, TIMING_SUPER_SPEED_PCT)) return true;
    return tier1_ref >= tier0_solo * 2ULL &&
        meas_ns < tier0_solo * 3ULL &&
        !timing_ge_pct(meas_ns, tier1_ref, 65);
}

static bool has_multi_cluster_tier(const sme_pool_t *pool)
{
    for (int t = 0; t < pool->num_tiers; ++t) {
        if (pool->tiers[t].target_clusters > 1) return true;
    }
    return false;
}

static void assign_initial_tier_anchors(timing_tier_t *tier)
{
    tier->n_anchors = tier->target_clusters;
    for (int a = 0; a < tier->target_clusters; ++a) {
        const int rel = (tier->target_clusters <= 1) ? 0
            : (a * (tier->count - 1)) / (tier->target_clusters - 1);
        tier->anchors[a] = tier->start + rel;
        tier->anchor_solo_ns[a] = 0;
    }
}

static void update_pool_solo_probe_ns(sme_pool_t *pool)
{
    if (pool->num_tiers >= 2 && pool->tiers[1].ref_probe_ns > 0) {
        pool->timing_solo_probe_ns = pool->tiers[1].ref_probe_ns;
    } else if (pool->num_tiers >= 1 && pool->tiers[0].ref_probe_ns > 0) {
        pool->timing_solo_probe_ns = pool->tiers[0].ref_probe_ns;
    }
}

typedef enum {
    TIMING_ACTION_NONE = 0,
    TIMING_ACTION_DEFER_WARMUP,
    TIMING_ACTION_FULL_ELECTION,
    TIMING_ACTION_VERIFY_PERIODIC,
    TIMING_ACTION_VERIFY_IDLE,
    TIMING_ACTION_VERIFY_DEEP_IDLE
} timing_action_t;

static timing_action_t decide_timing_action(const sme_pool_t *pool, uint64_t now_ns)
{
    if (pool->cluster_mode != CLUSTER_TIMING || !has_multi_cluster_tier(pool)) {
        return TIMING_ACTION_NONE;
    }
    if (!pool->timing_election_done) {
        return pool->timing_active_ns >= TIMING_WARMUP_ACTIVE_NS
            ? TIMING_ACTION_FULL_ELECTION
            : TIMING_ACTION_DEFER_WARMUP;
    }
    if (pool->last_job_end_ns != 0 && now_ns >= pool->last_job_end_ns) {
        const uint64_t idle_ns = now_ns - pool->last_job_end_ns;
        if (idle_ns >= TIMING_DEEP_IDLE_NS) return TIMING_ACTION_VERIFY_DEEP_IDLE;
        if (idle_ns >= TIMING_IDLE_REPROBE_NS) return TIMING_ACTION_VERIFY_IDLE;
    }
    if (pool->timing_last_verify_ns != 0 && now_ns >= pool->timing_last_verify_ns &&
        (now_ns - pool->timing_last_verify_ns) >= TIMING_PERIODIC_VERIFY_NS) {
        return TIMING_ACTION_VERIFY_PERIODIC;
    }
    return TIMING_ACTION_NONE;
}

static void timing_active_spread(uint64_t duration_ns)
{
    double bg_acc = 1.0;
    const uint64_t spread_until = now_uptime_ns() + duration_ns;
    while (now_uptime_ns() < spread_until) {
        bg_acc = probe_bg_burn(bg_acc);
    }
    (void)bg_acc;
}

static void execute_probe_participant(sme_pool_t *pool, int w, unsigned seq)
{
    timing_probe_t *p = &pool->probe;
    const int r = atomic_fetch_add_explicit(&p->ready_count, 1, memory_order_acq_rel) + 1;
    if (r == p->participant_count) {
        atomic_store_explicit(&p->go_seq, seq, memory_order_release);
    } else {
        const uint64_t wait_start = (w == 0) ? now_uptime_ns() : 0;
        unsigned spin_iters = 0;
        while (atomic_load_explicit(&p->go_seq, memory_order_acquire) != seq) {
            if (w == 0 && (++spin_iters & 255u) == 0 &&
                !atomic_load_explicit(&p->need_yield, memory_order_relaxed)) {
                const uint64_t now = now_uptime_ns();
                if (now >= wait_start && (now - wait_start) >= TIMING_PROBE_YIELD_NS) {
                    atomic_store_explicit(&p->need_yield, true, memory_order_release);
                }
            }
            if (atomic_load_explicit(&p->need_yield, memory_order_acquire)) {
                sched_yield();
            } else {
                __asm__ volatile("yield" ::: "memory");
            }
        }
    }
    const uint64_t t0 = now_uptime_ns();
    ozaki_sme_f64_probe_spin(p->probe_iters);
    const uint64_t t1 = now_uptime_ns();
    p->start_ns[w] = t0;
    p->end_ns[w] = t1;
    p->measured_ns[w] = t1 >= t0 ? (t1 - t0) : 0;
    atomic_fetch_add_explicit(&p->finished_count, 1, memory_order_release);
}

static void run_probe_round(sme_pool_t *pool, uint64_t mask, size_t iters)
{
    const int count = __builtin_popcountll(mask);
    if (count == 0) return;
    timing_probe_t *p = &pool->probe;
    const unsigned seq = ++p->seq;
    p->participant_count = count;
    p->probe_iters = iters;
    for (int w = 0; w < pool->worker_count; ++w) {
        if ((mask & (1ULL << w)) != 0) {
            p->start_ns[w] = 0;
            p->end_ns[w] = 0;
            p->measured_ns[w] = 0;
        }
    }
    atomic_store_explicit(&p->ready_count, 0, memory_order_relaxed);
    atomic_store_explicit(&p->finished_count, 0, memory_order_relaxed);
    for (int w = 1; w < pool->worker_count; ++w) {
        if ((mask & (1ULL << w)) != 0) {
            atomic_store_explicit(&pool->workers[w].probe_cmd_seq, seq, memory_order_release);
        }
    }
    if ((mask & 1ULL) != 0) {
        execute_probe_participant(pool, 0, seq);
    }
    const uint64_t round_start = now_uptime_ns();
    bool yielded = atomic_load_explicit(&p->need_yield, memory_order_relaxed);
    double bg_acc = 1.0;
    while (atomic_load_explicit(&p->finished_count, memory_order_acquire) < count) {
        if (!yielded) {
            const uint64_t now = now_uptime_ns();
            if (now >= round_start && (now - round_start) >= TIMING_PROBE_YIELD_NS) {
                atomic_store_explicit(&p->need_yield, true, memory_order_release);
                yielded = true;
            }
        }
        if (yielded) {
            usleep(50);
        } else {
            bg_acc = probe_bg_burn(bg_acc);
        }
    }
    if (yielded || atomic_load_explicit(&p->need_yield, memory_order_relaxed)) {
        atomic_store_explicit(&p->need_yield, false, memory_order_release);
        timing_active_spread(TIMING_POST_YIELD_SPREAD_NS);
    }
    (void)bg_acc;
}

static uint64_t measure_worker_solo(sme_pool_t *pool, int w)
{
    run_probe_round(pool, 1ULL << w, TIMING_PROBE_ITERS);
    const uint64_t warmup_ns = pool->probe.measured_ns[w];
    run_probe_round(pool, 1ULL << w, TIMING_PROBE_ITERS);
    uint64_t solo_ns = pool->probe.measured_ns[w];
    if (warmup_ns > 0 &&
        (!timing_le_pct(solo_ns, warmup_ns, 150) ||
         !timing_le_pct(warmup_ns, solo_ns, TIMING_DUEL_COLLIDE_PCT))) {
        run_probe_round(pool, 1ULL << w, TIMING_PROBE_ITERS);
        if (pool->probe.measured_ns[w] > 0 &&
            pool->probe.measured_ns[w] < solo_ns) {
            solo_ns = pool->probe.measured_ns[w];
        }
    }
    return solo_ns > 0 ? solo_ns : 1;
}

static uint64_t measure_fresh_solo(sme_pool_t *pool, int w, uint64_t old_ref)
{
    run_probe_round(pool, 1ULL << w, TIMING_PROBE_ITERS);
    uint64_t solo_ns = pool->probe.measured_ns[w];
    if (solo_ns == 0 || (old_ref > 0 && timing_ge_pct(solo_ns, old_ref, 160))) {
        run_probe_round(pool, 1ULL << w, TIMING_PROBE_ITERS);
        const uint64_t retry_ns = pool->probe.measured_ns[w];
        if (retry_ns > 0 && (solo_ns == 0 || retry_ns < solo_ns)) {
            solo_ns = retry_ns;
        }
    }
    return solo_ns > 0 ? solo_ns : (old_ref > 0 ? old_ref : 1);
}

static void measure_tier0_solo(sme_pool_t *pool)
{
    if (pool->num_tiers < 2 || pool->tiers[0].count <= 0) return;
    const int w0 = pool->tiers[0].start;
    const timing_tier_t *t1_tier = &pool->tiers[1];
    const int w1_last = t1_tier->count > 0 ? (t1_tier->start + t1_tier->count - 1) : -1;
    const int w1_mid = t1_tier->count >= 2 ? (t1_tier->start + t1_tier->count / 2) : -1;

    uint64_t t0 = measure_worker_solo(pool, w0);
    if (w1_last >= 0) {
        uint64_t t1 = measure_worker_solo(pool, w1_last);
        bool separated = timing_ge_pct(t1, t0, TIMING_SUPER_SPEED_PCT);
        if (!separated && w1_mid >= 0 && w1_mid != w1_last) {
            const uint64_t t1m = measure_worker_solo(pool, w1_mid);
            if (t1m > t1) t1 = t1m;
            separated = timing_ge_pct(t1, t0, TIMING_SUPER_SPEED_PCT);
        }
        const uint64_t wake_start = now_uptime_ns();
        const unsigned max_steps =
            (unsigned)(TIMING_SUPER_WAKE_MAX_NS / TIMING_SUPER_WAKE_STEP_NS);
        for (unsigned step = 0; !separated && step < max_steps; ++step) {
            const uint64_t now = now_uptime_ns();
            if (now >= wake_start && (now - wake_start) >= TIMING_SUPER_WAKE_MAX_NS) break;
            timing_active_spread(TIMING_SUPER_WAKE_STEP_NS);
            run_probe_round(pool, 1ULL << w0, TIMING_PROBE_ITERS);
            if (pool->probe.measured_ns[w0] > 0) t0 = pool->probe.measured_ns[w0];
            const int ref_w1 = (w1_mid >= 0 && (step & 1u) != 0) ? w1_mid : w1_last;
            run_probe_round(pool, 1ULL << ref_w1, TIMING_PROBE_ITERS);
            if (pool->probe.measured_ns[ref_w1] > 0) t1 = pool->probe.measured_ns[ref_w1];
            separated = timing_ge_pct(t1, t0, TIMING_SUPER_SPEED_PCT);
        }
    }
    run_probe_round(pool, 1ULL << w0, TIMING_PROBE_ITERS);
    if (pool->probe.measured_ns[w0] > 0 && pool->probe.measured_ns[w0] < t0) {
        t0 = pool->probe.measured_ns[w0];
    }
    pool->tiers[0].ref_probe_ns = t0 > 0 ? t0 : 1;
    pool->tiers[0].anchor_solo_ns[0] = pool->tiers[0].ref_probe_ns;
}

static bool run_cross_tier_duel_with_overlap(sme_pool_t *pool, int w0, int w1, size_t iters)
{
    const uint64_t mask = (1ULL << w0) | (1ULL << w1);
    for (int attempt = 0; attempt <= TIMING_OVERLAP_MAX_RETRIES; ++attempt) {
        run_probe_round(pool, mask, iters);
        if (ozaki_sme_probe_cross_tier_overlap_ok(pool->probe.start_ns, pool->probe.end_ns, w0, w1)) {
            return true;
        }
    }
    return false;
}

static void commit_tier_anchors(sme_pool_t *pool, timing_tier_t *tier)
{
    for (int rel = 0; rel < tier->count; ++rel) {
        const int w = tier->start + rel;
        bool is_sme = false;
        for (int a = 0; a < tier->n_anchors; ++a) {
            if (tier->anchors[a] == w) {
                is_sme = true;
                break;
            }
        }
        atomic_store_explicit(&pool->workers[w].timing_use_sme, is_sme, memory_order_release);
    }
}

static int super_leak_candidate_rel(int attempt, int count)
{
    if (count <= 1) return 0;
    if (count == 2) return attempt & 1;
    if (count == 3) {
        static const int ord3[4] = {0, 2, 1, 0};
        return ord3[attempt & 3];
    }
    switch (attempt) {
    case 0:  return 0;
    case 1:  return count - 1;
    case 2:  return count / 2;
    default: return 1 + ((attempt - 3) % (count - 1));
    }
}

static void elect_tier_anchors(sme_pool_t *pool, timing_tier_t *tier)
{
    if (tier->count <= 0) return;
    if (tier->target_clusters <= 1) {
        tier->anchors[0] = tier->start;
        tier->anchor_solo_ns[0] = tier->ref_probe_ns;
        tier->n_anchors = 1;
        tier->probe_fallback = false;
        commit_tier_anchors(pool, tier);
        return;
    }

    const uint64_t prev_ref_probe_ns = tier->ref_probe_ns;
    const bool check_tier0_leak = (pool->num_tiers >= 2 && tier != &pool->tiers[0] &&
                                   pool->tiers[0].ref_probe_ns > 0);
    const int tier0_w0 = check_tier0_leak ? pool->tiers[0].start : -1;
    const uint64_t tier0_solo = check_tier0_leak ? pool->tiers[0].ref_probe_ns : 0;

    int anchor0 = tier->start;
    uint64_t solo_ns = 1;
    bool anchor0_verified = true;
    uint64_t leaked_mask = 0;
    if (!check_tier0_leak) {
        solo_ns = measure_worker_solo(pool, anchor0);
    } else {
        anchor0_verified = false;
        const uint64_t cross_scale =
            (uint64_t)(TIMING_CROSS_TIER_ITERS / TIMING_PROBE_ITERS);
        for (int attempt = 0; attempt <= TIMING_SUPER_LEAK_MAX_RETRIES; ++attempt) {
            if (attempt > 0) {
                timing_active_spread(TIMING_SUPER_LEAK_SPREAD_NS);
            }
            const int rel = super_leak_candidate_rel(attempt, tier->count);
            const int cand0 = tier->start + rel;
            const uint64_t cand0_solo = measure_worker_solo(pool, cand0);
            const bool ov_ok = run_cross_tier_duel_with_overlap(
                pool, tier0_w0, cand0, TIMING_CROSS_TIER_ITERS);
            bool leaked = !ov_ok;
            if (!leaked &&
                ((__uint128_t)pool->probe.measured_ns[tier0_w0] * (__uint128_t)100u) >=
                    ((__uint128_t)tier0_solo * (__uint128_t)cross_scale *
                     (__uint128_t)TIMING_DUEL_COLLIDE_PCT)) {
                leaked = true;
            }
            if (!leaked &&
                timing_le_pct(cand0_solo, tier0_solo, 250) &&
                tier->count >= 2) {
                int probe_rel = -1;
                for (int r = tier->count - 1; r >= 0; --r) {
                    if (r != rel && (leaked_mask & (1ULL << r)) == 0) {
                        probe_rel = r;
                        break;
                    }
                }
                if (probe_rel < 0) probe_rel = (rel == tier->count - 1) ? 0 : (tier->count - 1);
                const uint64_t other_solo = measure_worker_solo(pool, tier->start + probe_rel);
                if (!timing_le_pct(other_solo, tier0_solo, TIMING_SUPER_SPEED_PCT) &&
                    !timing_le_pct(other_solo, cand0_solo, TIMING_SUPER_SPEED_PCT)) {
                    leaked = true;
                } else if (timing_le_pct(cand0_solo, tier0_solo, TIMING_SUPER_SPEED_PCT) &&
                           !timing_le_pct(other_solo, tier0_solo, TIMING_SUPER_SPEED_PCT)) {
                    leaked = true;
                }
            }
            anchor0 = cand0;
            solo_ns = cand0_solo;
            if (!leaked) {
                anchor0_verified = true;
                break;
            }
            leaked_mask |= (1ULL << rel);
        }
    }

    if (!anchor0_verified && prev_ref_probe_ns > 0) {
        solo_ns = prev_ref_probe_ns;
    }
    tier->anchors[0] = anchor0;
    tier->anchor_solo_ns[0] = solo_ns;
    tier->n_anchors = 1;
    tier->ref_probe_ns = solo_ns > 0 ? solo_ns : 1;
    update_pool_solo_probe_ns(pool);

    uint64_t min_probe_ns = solo_ns > 0 ? solo_ns : 1;
    const bool reject_super_fast = check_tier0_leak &&
        tier->anchor_solo_ns[0] >= tier0_solo * 2ULL;
    for (int scan_pass = 0;
         scan_pass < 2 && anchor0_verified && tier->n_anchors < tier->target_clusters;
         ++scan_pass) {
        if (scan_pass > 0) {
            timing_active_spread(TIMING_SPREAD_NS);
        }
        bool saw_verified_collision = false;
        bool saw_super_fast = false;
        for (int rel = tier->count - 1;
             rel >= 0 && tier->n_anchors < tier->target_clusters; --rel) {
            if (scan_pass == 0 && (leaked_mask & (1ULL << rel)) != 0) continue;
            const int cand = tier->start + rel;
            bool already = false;
            for (int a = 0; a < tier->n_anchors; ++a) {
                if (tier->anchors[a] == cand) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            uint64_t mask = 1ULL << cand;
            for (int a = 0; a < tier->n_anchors; ++a) {
                mask |= (1ULL << tier->anchors[a]);
            }

            bool ov_ok = false;
            bool super_fast_cand = false;
            for (int attempt = 0; attempt <= TIMING_OVERLAP_MAX_RETRIES; ++attempt) {
                run_probe_round(pool, mask, TIMING_PROBE_ITERS);
                if (reject_super_fast) {
                    if (is_super_speed_outlier(pool->probe.measured_ns[cand],
                                               tier0_solo, tier->anchor_solo_ns[0])) {
                        super_fast_cand = true;
                        break;
                    }
                    for (int a = 0; a < tier->n_anchors; ++a) {
                        const int aw = tier->anchors[a];
                        if (is_super_speed_outlier(pool->probe.measured_ns[aw],
                                                   tier0_solo, tier->anchor_solo_ns[a])) {
                            super_fast_cand = true;
                            break;
                        }
                    }
                    if (super_fast_cand) break;
                }
                if (ozaki_sme_probe_round_overlap_ok(pool->probe.start_ns, pool->probe.end_ns,
                                                     mask, pool->worker_count)) {
                    ov_ok = true;
                    break;
                }
            }

            bool collided = super_fast_cand || !ov_ok;
            if (!collided) {
                collided = timing_ge_pct(pool->probe.measured_ns[cand],
                                         tier->anchor_solo_ns[0], TIMING_DUEL_COLLIDE_PCT);
                for (int a = 0; a < tier->n_anchors && !collided; ++a) {
                    const int aw = tier->anchors[a];
                    if (timing_ge_pct(pool->probe.measured_ns[aw],
                                      tier->anchor_solo_ns[a], TIMING_DUEL_COLLIDE_PCT)) {
                        collided = true;
                    }
                }
            }
            if (super_fast_cand) saw_super_fast = true;
            if (!super_fast_cand && ov_ok && collided) {
                saw_verified_collision = true;
            }
            if (!collided) {
                const uint64_t c_ns = pool->probe.measured_ns[cand] > 0
                    ? pool->probe.measured_ns[cand] : solo_ns;
                tier->anchors[tier->n_anchors] = cand;
                tier->anchor_solo_ns[tier->n_anchors] = c_ns;
                ++tier->n_anchors;
                if (c_ns > 0 && c_ns < min_probe_ns) min_probe_ns = c_ns;
            }
        }
        if (!saw_verified_collision && !saw_super_fast) break;
    }

    tier->ref_probe_ns = min_probe_ns > 0 ? min_probe_ns : 1;
    update_pool_solo_probe_ns(pool);

    bool used_fallback = !anchor0_verified;
    if (tier->n_anchors < tier->target_clusters) {
        used_fallback = true;
        for (int pass = 0; pass < 2 && tier->n_anchors < tier->target_clusters; ++pass) {
            for (int rel = tier->count - 1;
                 rel >= 0 && tier->n_anchors < tier->target_clusters; --rel) {
                if (pass == 0 && (leaked_mask & (1ULL << rel)) != 0) continue;
                const int w = tier->start + rel;
                bool already = false;
                for (int a = 0; a < tier->n_anchors; ++a) {
                    if (tier->anchors[a] == w) {
                        already = true;
                        break;
                    }
                }
                if (!already) {
                    tier->anchors[tier->n_anchors] = w;
                    tier->anchor_solo_ns[tier->n_anchors] = tier->ref_probe_ns;
                    ++tier->n_anchors;
                }
            }
        }
    }
    tier->probe_fallback = used_fallback;
    commit_tier_anchors(pool, tier);
}

static bool duel_anchors_ok(const sme_pool_t *pool, const timing_tier_t *tier,
                            uint64_t fallback_base, bool use_uniform_base,
                            uint64_t tier0_solo, bool reject_super_fast)
{
    for (int a = 0; a < tier->n_anchors; ++a) {
        const int aw = tier->anchors[a];
        const uint64_t m_ns = pool->probe.measured_ns[aw];
        const uint64_t base = use_uniform_base
            ? fallback_base
            : (tier->anchor_solo_ns[a] > 0 ? tier->anchor_solo_ns[a] : fallback_base);
        if (reject_super_fast && is_super_speed_outlier(m_ns, tier0_solo, base)) {
            return false;
        }
        if (m_ns == 0 || timing_ge_pct(m_ns, base, TIMING_DUEL_COLLIDE_PCT)) {
            return false;
        }
    }
    return true;
}

static bool run_tier_check_duel(sme_pool_t *pool, const timing_tier_t *tier,
                                uint64_t mask, uint64_t fallback_base,
                                bool use_uniform_base, uint64_t tier0_solo,
                                bool reject_super_fast, bool *super_outlier_out)
{
    if (super_outlier_out) *super_outlier_out = false;
    for (int attempt = 0; attempt <= TIMING_OVERLAP_MAX_RETRIES; ++attempt) {
        run_probe_round(pool, mask, TIMING_PROBE_ITERS);
        if (reject_super_fast) {
            for (int a = 0; a < tier->n_anchors; ++a) {
                const int aw = tier->anchors[a];
                const uint64_t m_ns = pool->probe.measured_ns[aw];
                const uint64_t base = use_uniform_base
                    ? fallback_base
                    : (tier->anchor_solo_ns[a] > 0 ? tier->anchor_solo_ns[a] : fallback_base);
                if (is_super_speed_outlier(m_ns, tier0_solo, base)) {
                    if (super_outlier_out) *super_outlier_out = true;
                    return false;
                }
            }
        }
        if (ozaki_sme_probe_round_overlap_ok(pool->probe.start_ns, pool->probe.end_ns,
                                             mask, pool->worker_count)) {
            return true;
        }
    }
    return false;
}

static void verify_or_reelect_tier(sme_pool_t *pool, timing_tier_t *tier,
                                   bool spread_on_reelect, bool already_settled)
{
    if (tier->target_clusters <= 1) return;
    const bool is_tier1 = (pool->num_tiers >= 2 && tier != &pool->tiers[0]);
    if (tier->n_anchors < tier->target_clusters || tier->ref_probe_ns == 0 ||
        tier->probe_fallback) {
        if (spread_on_reelect) timing_active_spread(TIMING_WAKE_REELECT_SPREAD_NS);
        if (is_tier1) measure_tier0_solo(pool);
        elect_tier_anchors(pool, tier);
        return;
    }

    uint64_t mask = 0;
    for (int a = 0; a < tier->n_anchors; ++a) {
        mask |= (1ULL << tier->anchors[a]);
    }
    const uint64_t tier0_solo = is_tier1 ? pool->tiers[0].ref_probe_ns : 0;
    const bool reject_super_fast = tier0_solo > 0 && tier->ref_probe_ns >= tier0_solo * 2ULL;

    bool super_outlier1 = false;
    bool ov1 = run_tier_check_duel(pool, tier, mask, tier->ref_probe_ns, false,
                                   tier0_solo, reject_super_fast, &super_outlier1);
    if (super_outlier1 && !already_settled) {
        timing_active_spread(TIMING_SUPER_WAKE_STEP_NS);
        super_outlier1 = false;
        ov1 = run_tier_check_duel(pool, tier, mask, tier->ref_probe_ns, false,
                                  tier0_solo, reject_super_fast, &super_outlier1);
    }
    if (ov1 && duel_anchors_ok(pool, tier, tier->ref_probe_ns, false,
                               tier0_solo, reject_super_fast)) {
        uint64_t min_ns = tier->ref_probe_ns;
        for (int a = 0; a < tier->n_anchors; ++a) {
            const uint64_t m_ns = pool->probe.measured_ns[tier->anchors[a]];
            const uint64_t prev_base = tier->anchor_solo_ns[a] > 0
                ? tier->anchor_solo_ns[a] : tier->ref_probe_ns;
            const bool safe_tighten = m_ns > 0 &&
                (!reject_super_fast || !is_super_speed_outlier(m_ns, tier0_solo, prev_base)) &&
                (prev_base == 0 || timing_ge_pct(m_ns, prev_base, 65));
            if (safe_tighten &&
                (tier->anchor_solo_ns[a] == 0 || m_ns < tier->anchor_solo_ns[a])) {
                tier->anchor_solo_ns[a] = m_ns;
            }
            if (tier->anchor_solo_ns[a] > 0 && tier->anchor_solo_ns[a] < min_ns) {
                min_ns = tier->anchor_solo_ns[a];
            }
        }
        tier->ref_probe_ns = min_ns > 0 ? min_ns : 1;
        update_pool_solo_probe_ns(pool);
        return;
    }

    uint64_t fresh_tier0_solo = tier0_solo;
    if (is_tier1 && pool->tiers[0].count > 0) {
        fresh_tier0_solo = measure_fresh_solo(pool, pool->tiers[0].start, tier0_solo);
    }
    const uint64_t fresh_solo = measure_fresh_solo(pool, tier->anchors[0], tier->ref_probe_ns);
    const bool fresh_tier0_fast = fresh_tier0_solo > 0 &&
        tier->ref_probe_ns >= fresh_tier0_solo * 2ULL;
    const bool fresh_a0_super_leaked = reject_super_fast && fresh_tier0_fast &&
        is_super_speed_outlier(fresh_solo, fresh_tier0_solo, tier->ref_probe_ns);
    const bool fresh_reject_super = fresh_tier0_solo > 0 &&
        fresh_solo >= fresh_tier0_solo * 2ULL;

    bool confirmed_ok = false;
    if (!fresh_a0_super_leaked) {
        bool super_outlier2 = false;
        const bool ov2 = run_tier_check_duel(pool, tier, mask, fresh_solo, true,
                                             fresh_tier0_solo, fresh_reject_super,
                                             &super_outlier2);
        if (ov2 && duel_anchors_ok(pool, tier, fresh_solo, true,
                                   fresh_tier0_solo, fresh_reject_super)) {
            confirmed_ok = true;
        }
    }

    if (confirmed_ok) {
        uint64_t min_ns = fresh_solo;
        for (int a = 0; a < tier->n_anchors; ++a) {
            const uint64_t m_ns = pool->probe.measured_ns[tier->anchors[a]];
            const uint64_t updated = (m_ns > 0 && m_ns < fresh_solo) ? m_ns : fresh_solo;
            tier->anchor_solo_ns[a] = updated;
            if (updated < min_ns) min_ns = updated;
        }
        tier->ref_probe_ns = min_ns > 0 ? min_ns : 1;
        if (is_tier1 && fresh_tier0_solo > 0 &&
            (tier0_solo == 0 || fresh_tier0_solo < tier0_solo ||
             min_ns >= fresh_tier0_solo * 2ULL)) {
            pool->tiers[0].ref_probe_ns = fresh_tier0_solo;
            pool->tiers[0].anchor_solo_ns[0] = fresh_tier0_solo;
        }
        update_pool_solo_probe_ns(pool);
        return;
    }

    if (spread_on_reelect) {
        timing_active_spread(TIMING_WAKE_REELECT_SPREAD_NS);
    }
    if (is_tier1) {
        measure_tier0_solo(pool);
    }
    elect_tier_anchors(pool, tier);
}

static void run_timing_probe_worker(gemm_worker_t *worker)
{
    sme_pool_t *pool = worker->pool;
    timing_probe_t *p = &pool->probe;
    const int w = (int)worker->queue;
    double bg_acc = 1.0 + (double)w * 0.01;
    if (p->full_election) {
        ozaki_sme_f64_probe_spin(1);
    }
    atomic_fetch_add_explicit(&p->arrived, 1, memory_order_acq_rel);

    if (w != 0) {
        while (!atomic_load_explicit(&p->all_arrived, memory_order_acquire) &&
               !atomic_load_explicit(&p->done, memory_order_acquire)) {
            if (atomic_load_explicit(&p->need_yield, memory_order_acquire)) {
                usleep(50);
            } else {
                sched_yield();
            }
        }
        unsigned last_seq = 0;
        while (!atomic_load_explicit(&p->done, memory_order_acquire)) {
            const unsigned cmd = atomic_load_explicit(&worker->probe_cmd_seq, memory_order_acquire);
            if (cmd != last_seq) {
                last_seq = cmd;
                execute_probe_participant(pool, w, cmd);
            } else if (atomic_load_explicit(&p->need_yield, memory_order_acquire)) {
                usleep(50);
            } else {
                bg_acc = probe_bg_burn(bg_acc);
            }
        }
        (void)bg_acc;
        return;
    }

    const uint64_t probe_start_ns = now_uptime_ns();
    const uint64_t arrive_deadline = probe_start_ns + TIMING_ARRIVE_TIMEOUT_NS;
    bool arrive_yielded = false;
    while (atomic_load_explicit(&p->arrived, memory_order_acquire) < pool->worker_count) {
        const uint64_t now = now_uptime_ns();
        if (now >= arrive_deadline) {
            atomic_store_explicit(&p->need_yield, false, memory_order_release);
            for (int t = 0; t < pool->num_tiers; ++t) {
                if (pool->tiers[t].target_clusters > 1) {
                    pool->tiers[t].probe_fallback = true;
                }
            }
            if (p->full_election) {
                pool->timing_startup_timeout = true;
                pool->timing_election_done = true;
            }
            pool->timing_last_verify_ns = now_uptime_ns();
            atomic_store_explicit(&p->done, true, memory_order_release);
            return;
        }
        if (!arrive_yielded && now >= probe_start_ns &&
            (now - probe_start_ns) >= TIMING_ARRIVE_YIELD_NS) {
            atomic_store_explicit(&p->need_yield, true, memory_order_release);
            arrive_yielded = true;
        }
        if (arrive_yielded) {
            usleep(50);
        } else {
            sched_yield();
        }
    }
    if (arrive_yielded) {
        atomic_store_explicit(&p->need_yield, false, memory_order_release);
    }
    atomic_store_explicit(&p->all_arrived, true, memory_order_release);

    if (p->full_election) {
        pool->timing_startup_timeout = false;
        if (pool->num_tiers >= 2) {
            measure_tier0_solo(pool);
        }
        for (int t = 0; t < pool->num_tiers; ++t) {
            if (pool->tiers[t].target_clusters > 1) {
                elect_tier_anchors(pool, &pool->tiers[t]);
            }
        }
        update_pool_solo_probe_ns(pool);
        pool->timing_election_done = true;
        pool->timing_last_verify_ns = now_uptime_ns();
    } else {
        if (p->deep_idle) {
            timing_active_spread(TIMING_WAKE_REELECT_SPREAD_NS);
        }
        const bool spread_on_reelect = p->from_idle && !p->deep_idle;
        for (int t = 0; t < pool->num_tiers; ++t) {
            if (pool->tiers[t].target_clusters > 1) {
                verify_or_reelect_tier(pool, &pool->tiers[t], spread_on_reelect, p->deep_idle);
            }
        }
        update_pool_solo_probe_ns(pool);
        bool any_fallback = false;
        for (int t = 0; t < pool->num_tiers; ++t) {
            if (pool->tiers[t].probe_fallback) any_fallback = true;
        }
        if (!any_fallback) pool->timing_startup_timeout = false;
        pool->timing_last_verify_ns = now_uptime_ns();
    }
    atomic_store_explicit(&p->done, true, memory_order_release);
    (void)bg_acc;
}

static bool worker_is_sme_anchor(const gemm_worker_t *worker, cluster_mode_t mode)
{
    if (mode == CLUSTER_TIMING) {
        return atomic_load_explicit(&worker->timing_use_sme, memory_order_acquire);
    }
    return worker->use_sme;
}

static _Thread_local bool inside_sme_team;

static void *worker_main(void *opaque)
{
    gemm_worker_t *worker = opaque;
    sme_pool_t *pool = worker->pool;
    const int bucket = ((int)worker->queue < pool->tier0_workers) ? 0 : 1;
    size_t generation = 0;
    if (pool->sampling_placement) {
        const int expected = pool->sme_threads + pool->neon_threads;
        atomic_fetch_add_explicit(&pool->startup_arrived, 1, memory_order_acq_rel);
        if (expected >= 2) {
            const uint64_t freq = read_cntfrq_el0();
            const uint64_t wait_until = read_cntvct_el0() + (freq >= 100 ? freq / 100 : 100000);
            while (atomic_load_explicit(&pool->startup_arrived, memory_order_acquire) < expected &&
                   !atomic_load_explicit(&pool->startup_abort, memory_order_acquire) &&
                   read_cntvct_el0() < wait_until) {
                __asm__ volatile("yield" ::: "memory");
            }
            const uint64_t spread_until = read_cntvct_el0() + (freq >= 2000 ? freq / 2000 : 1000);
            while (!atomic_load_explicit(&pool->startup_abort, memory_order_acquire) &&
                   read_cntvct_el0() < spread_until) {
                __asm__ volatile("yield" ::: "memory");
            }
        }
        worker->startup_placement = read_tpidr_el0_raw();
    }
    pthread_mutex_lock(&pool->mutex);
    if (pool->sampling_placement &&
        ++pool->sampled_workers == pool->sme_threads + pool->neon_threads) {
        pthread_cond_signal(&pool->finished);
    }
    for (;;) {
        while (generation == pool->generation[bucket] && !pool->stopping) {
            pthread_cond_wait(&pool->avail[bucket], &pool->mutex);
        }
        if (pool->stopping) break;
        generation = pool->generation[bucket];
        gemm_job_t *job = pool->job;
        sgemm_job_t *sjob = pool->sjob;
        const gemm_stage_t stage = pool->stage;
        const size_t tail_reserve = pool->tail_reserve;
        const bool inline_probe = pool->inline_timing_probe;
        const ozaki_sme_team_fn team_fn = pool->team_fn;
        void *team_ctx = pool->team_ctx;
        const int team_threads = pool->team_threads;
        pthread_mutex_unlock(&pool->mutex);

        int held_cluster = -1;
        const cluster_mode_t mode = pool->cluster_mode == CLUSTER_STATIC ||
            (pool->cluster_mode != CLUSTER_TIMING &&
             atomic_load_explicit(&pool->placement_failed, memory_order_acquire))
            ? CLUSTER_STATIC : pool->cluster_mode;

        if (stage == RUN_TEAM) {
            if ((int)worker->queue < team_threads && team_fn) {
                inside_sme_team = true;
                team_fn((int)worker->queue, team_threads, team_ctx);
                inside_sme_team = false;
            }
        } else {
            if (inline_probe) {
                run_timing_probe_worker(worker);
            }
            const ozaki_sme_exec_mode_t exec_mode = job ? job->exec_mode :
                (sjob ? sjob->exec_mode : OZAKI_SME_EXEC_DEFAULT);
            const bool sme3_only = (exec_mode == OZAKI_SME_EXEC_SME3) && (pool->sme_threads > 0);
            const bool neon_only = (exec_mode == OZAKI_SME_EXEC_NEON);
            const bool is_anchor = worker_is_sme_anchor(worker, mode);

            if (stage == PACK_INPUTS) {
                if (!sme3_only || is_anchor) {
                    size_t task;
                    while (claim_tile(&pool->shared_queue, &task, 0)) {
                        pack_shared_inputs(job, task);
                    }
                }
            } else if (stage == SGEMM_PACK_INPUTS) {
                if (!sme3_only || is_anchor) {
                    size_t task;
                    while (claim_tile(&pool->shared_queue, &task, 0)) {
                        pack_shared_inputs_f32(sjob, task);
                    }
                }
            } else if (stage == PIPELINED_GEMM) {
                const bool timing_sme = (mode == CLUSTER_TIMING)
                    ? atomic_load_explicit(&worker->timing_use_sme, memory_order_acquire)
                    : false;
                for (;;) {
                    bool use_sme = neon_only ? false :
                        (mode == CLUSTER_STATIC) ? worker->use_sme :
                        (mode == CLUSTER_TIMING) ? timing_sme
                            : dynamic_tile_kernel(worker, &held_cluster);
                    const size_t reserve = neon_only ? 0 :
                        active_tail_reserve(pool, mode, use_sme, worker->tier_idx, tail_reserve, false);
                    if (!use_sme && neon_help_pack(pool, job, reserve)) {
                        if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                        continue;
                    }
                    size_t task;
                    if (!claim_tile(&pool->shared_queue, &task, reserve)) {
                        if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                        break;
                    }
                    const size_t tile_col = task / job->tile_rows;
                    const size_t tile_row = task % job->tile_rows;
                    const bool waited_b = wait_b_ready(job, tile_col);
                    const bool waited_a = wait_a_ready(job, tile_row);
                    if (!neon_only && (waited_b || waited_a) &&
                        (mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY)) {
                        use_sme = dynamic_tile_kernel(worker, &held_cluster);
                    }
                    compute_tile(worker, job, task, use_sme);
                    release_b_tile(job, tile_col);
                    if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                }
            } else if (stage == SGEMM_PIPELINED_GEMM) {
                const bool timing_sme = (mode == CLUSTER_TIMING)
                    ? atomic_load_explicit(&worker->timing_use_sme, memory_order_acquire)
                    : false;
                for (;;) {
                    bool use_sme = neon_only ? false :
                        (mode == CLUSTER_STATIC) ? worker->use_sme :
                        (mode == CLUSTER_TIMING) ? timing_sme
                            : dynamic_tile_kernel(worker, &held_cluster);
                    const size_t reserve = neon_only ? 0 :
                        active_tail_reserve(pool, mode, use_sme, worker->tier_idx, tail_reserve, true);
                    if (!use_sme && neon_help_pack_f32(pool, sjob, reserve)) {
                        if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                        continue;
                    }
                    size_t task;
                    if (!claim_tile(&pool->shared_queue, &task, reserve)) {
                        if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                        break;
                    }
                    const size_t tile_col = task / sjob->tile_rows;
                    const size_t tile_row = task % sjob->tile_rows;
                    const bool waited_b = wait_b_ready_f32(sjob, tile_col);
                    const bool waited_a = wait_a_ready_f32(sjob, tile_row);
                    if (!neon_only && (waited_b || waited_a) &&
                        (mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY)) {
                        use_sme = dynamic_tile_kernel(worker, &held_cluster);
                    }
                    compute_tile_f32(worker, sjob, task, use_sme);
                    release_b_tile_f32(sjob, tile_col);
                    if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                }
            } else {
                /* COMPUTE_C*, SGEMM_COMPUTE_C* */
                if (!sme3_only || is_anchor) {
                    const bool timing_sme = (mode == CLUSTER_TIMING)
                        ? atomic_load_explicit(&worker->timing_use_sme, memory_order_acquire)
                        : false;
                    for (;;) {
                        const bool use_sme = neon_only ? false :
                            sme3_only ? true :
                            (mode == CLUSTER_STATIC) ? worker->use_sme :
                            (mode == CLUSTER_TIMING) ? timing_sme
                                : dynamic_tile_kernel(worker, &held_cluster);
                        const bool is_sgemm_stage =
                            (stage == SGEMM_COMPUTE_C || stage == SGEMM_COMPUTE_C_ROW_OUTER ||
                             stage == SGEMM_COMPUTE_C_COL_OUTER);
                        const size_t reserve = (neon_only || sme3_only) ? 0 :
                            active_tail_reserve(pool, mode, use_sme, worker->tier_idx,
                                                tail_reserve, is_sgemm_stage);
                        size_t task;
                        if (!claim_tile(&pool->shared_queue, &task, reserve)) {
                            if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                            break;
                        }
                        if (stage == COMPUTE_C_ROW_OUTER) {
                            compute_row_strip(worker, job, task, use_sme);
                        } else if (stage == COMPUTE_C_COL_OUTER) {
                            compute_col_strip(worker, job, task, use_sme);
                        } else if (stage == COMPUTE_C) {
                            compute_tile(worker, job, task, use_sme);
                        } else if (stage == SGEMM_COMPUTE_C_ROW_OUTER) {
                            compute_row_strip_f32(worker, sjob, task, use_sme);
                        } else if (stage == SGEMM_COMPUTE_C_COL_OUTER) {
                            compute_col_strip_f32(worker, sjob, task, use_sme);
                        } else {
                            compute_tile_f32(worker, sjob, task, use_sme);
                        }
                        if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                    }
                }
            }
            release_cluster(pool, &held_cluster);
        }

        pthread_mutex_lock(&pool->mutex);
        while (pool->pending == 1 &&
               (stage == PIPELINED_GEMM || stage == COMPUTE_C ||
                stage == COMPUTE_C_ROW_OUTER || stage == COMPUTE_C_COL_OUTER ||
                stage == SGEMM_PIPELINED_GEMM || stage == SGEMM_COMPUTE_C ||
                stage == SGEMM_COMPUTE_C_ROW_OUTER || stage == SGEMM_COMPUTE_C_COL_OUTER) &&
               atomic_load_explicit(&pool->shared_queue.next, memory_order_acquire) <
                   pool->shared_queue.end) {
            pthread_mutex_unlock(&pool->mutex);
            const ozaki_sme_exec_mode_t exec_mode = job ? job->exec_mode :
                (sjob ? sjob->exec_mode : OZAKI_SME_EXEC_DEFAULT);
            const bool drain_sme = (exec_mode == OZAKI_SME_EXEC_NEON) ? false :
                (pool->cluster_mode == CLUSTER_TIMING)
                ? atomic_load_explicit(&worker->timing_use_sme, memory_order_relaxed)
                : worker->use_sme;
            size_t task;
            while (claim_tile(&pool->shared_queue, &task, 0)) {
                if (stage == PIPELINED_GEMM) {
                    const size_t tile_col = task / job->tile_rows;
                    const size_t tile_row = task % job->tile_rows;
                    wait_b_ready(job, tile_col);
                    wait_a_ready(job, tile_row);
                    compute_tile(worker, job, task, drain_sme);
                    release_b_tile(job, tile_col);
                } else if (stage == COMPUTE_C_ROW_OUTER) {
                    compute_row_strip(worker, job, task, drain_sme);
                } else if (stage == COMPUTE_C_COL_OUTER) {
                    compute_col_strip(worker, job, task, drain_sme);
                } else if (stage == COMPUTE_C) {
                    compute_tile(worker, job, task, drain_sme);
                } else if (stage == SGEMM_PIPELINED_GEMM) {
                    const size_t tile_col = task / sjob->tile_rows;
                    const size_t tile_row = task % sjob->tile_rows;
                    wait_b_ready_f32(sjob, tile_col);
                    wait_a_ready_f32(sjob, tile_row);
                    compute_tile_f32(worker, sjob, task, drain_sme);
                    release_b_tile_f32(sjob, tile_col);
                } else if (stage == SGEMM_COMPUTE_C_ROW_OUTER) {
                    compute_row_strip_f32(worker, sjob, task, drain_sme);
                } else if (stage == SGEMM_COMPUTE_C_COL_OUTER) {
                    compute_col_strip_f32(worker, sjob, task, drain_sme);
                } else {
                    compute_tile_f32(worker, sjob, task, drain_sme);
                }
            }
            pthread_mutex_lock(&pool->mutex);
        }
#ifdef OZAKI_PHASE56_ABLATIONS
        if (worker->sme_tiles != 0) {
            atomic_fetch_add_explicit(&completed_sme_tiles, worker->sme_tiles,
                                      memory_order_relaxed);
            worker->sme_tiles = 0;
        }
#endif
        if (--pool->pending == 0) pthread_cond_broadcast(&pool->finished);
    }
    pthread_mutex_unlock(&pool->mutex);
    return NULL;
}

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0 || size != sizeof(value)) {
        return 0;
    }
    return value > 0 ? value : 0;
}

static pid_t owner_pid;
static pthread_mutex_t submission = PTHREAD_MUTEX_INITIALIZER;
static sme_pool_t *active_pool;
static bool cleanup_registered;
static atomic_bool shutting_down = false;
static atomic_int cached_svl = -1;

__attribute__((constructor))
static void remember_owner_process(void)
{
    owner_pid = getpid();
}

static int streaming_vector_bytes(void)
{
    if (getpid() != owner_pid || atomic_load_explicit(&shutting_down, memory_order_relaxed)) {
        return 0;
    }
    int svl = atomic_load_explicit(&cached_svl, memory_order_relaxed);
    if (svl >= 0) return svl;

    svl = 0;
    if (sysctl_int("hw.optional.arm.FEAT_SME") == 1 &&
        sysctl_int("hw.optional.arm.FEAT_SME_F64F64") == 1) {
        svl = (int)ozaki_sme_f64_svl();
    }
    atomic_store_explicit(&cached_svl, svl, memory_order_relaxed);
    return svl;
}

int ozaki_cpu_sme_neon_available(void)
{
    return streaming_vector_bytes() == 64;
}

static int requested_threads(const char *name)
{
    const char *value = getenv(name);
    if (!value || *value < '0' || *value > '9') return -1;
    char *end = NULL;
    errno = 0;
    const long count = strtol(value, &end, 10);
    if (*end != '\0') return -1;
    return errno == ERANGE || count > MAX_WORKERS ? MAX_WORKERS : (int)count;
}

static bool perflevel_name_is(unsigned level, const char *name)
{
    const char *key = level == 0 ? "hw.perflevel0.name" : "hw.perflevel1.name";
    char value[32];
    size_t bytes = sizeof(value);
    return sysctlbyname(key, value, &bytes, NULL, 0) == 0 &&
        bytes == strlen(name) + 1 && memcmp(value, name, bytes) == 0;
}

static bool static_qos_requested(void)
{
    const char *sched = getenv("OZAKI_SME_SCHEDULER");
    return sched && strcasecmp(sched, "static_qos") == 0;
}

/* Scheduler selection precedence:
 *   1. Explicit OZAKI_SME_THREADS / OZAKI_NEON_THREADS -> CLUSTER_STATIC
 *   2. Explicit OZAKI_SME_SCHEDULER={timing,tpidr,sticky,per-tile,static_qos,static}
 *   3. Legacy OZAKI_SME_DYNAMIC_CLUSTER=0 -> CLUSTER_STATIC; =1 -> CLUSTER_STICKY
 *   4. Default -> CLUSTER_TIMING (100% public-API QoS + FMOPA contention probe) */
static cluster_mode_t requested_cluster_mode(void)
{
    if (requested_threads("OZAKI_SME_THREADS") >= 0 ||
        requested_threads("OZAKI_NEON_THREADS") >= 0) {
        return CLUSTER_STATIC;
    }
    const char *sched = getenv("OZAKI_SME_SCHEDULER");
    if (sched && sched[0] != '\0') {
        if (strcasecmp(sched, "timing") == 0) return CLUSTER_TIMING;
        if (strcasecmp(sched, "tpidr") == 0 || strcasecmp(sched, "sticky") == 0) {
            return CLUSTER_STICKY;
        }
        if (strcasecmp(sched, "per-tile") == 0 || strcasecmp(sched, "per_tile") == 0) {
            return CLUSTER_PER_TILE;
        }
        if (strcasecmp(sched, "static") == 0 || strcasecmp(sched, "static_qos") == 0) {
            return CLUSTER_STATIC;
        }
    }
    const char *dyn = getenv("OZAKI_SME_DYNAMIC_CLUSTER");
    if (dyn) {
        if (strcmp(dyn, "0") == 0) return CLUSTER_STATIC;
        if (strcmp(dyn, "1") == 0) return CLUSTER_STICKY;
    }
    return CLUSTER_TIMING;
}

static bool has_super_perf_tiers(size_t *perf_out, size_t *secondary_out)
{
    const size_t perf = smaller(MAX_WORKERS, (size_t)sysctl_int("hw.perflevel0.physicalcpu"));
    const size_t secondary = smaller(MAX_WORKERS, (size_t)sysctl_int("hw.perflevel1.physicalcpu"));
    if (perf_out) *perf_out = perf;
    if (secondary_out) *secondary_out = secondary;
    return perf > 0 && secondary > 0 &&
        perflevel_name_is(0, "Super") && perflevel_name_is(1, "Performance");
}

static size_t tier_clusters(size_t cpus, const char *cpusperl2_key, size_t fallback_per_cluster)
{
    if (cpus == 0) return 0;
    const int per_l2 = sysctl_int(cpusperl2_key);
    const size_t width = per_l2 > 0 ? (size_t)per_l2 : fallback_per_cluster;
    return width > 0 ? (cpus + width - 1) / width : 1;
}

static void default_config(ozaki_resource_profile_t profile, int *sme_threads, int *neon_threads)
{
    size_t perf = 0, secondary = 0;
    const bool two_tier = has_super_perf_tiers(&perf, &secondary);
    const int online = sysctl_int("hw.activecpu");
    const size_t topology = perf + secondary;
    const size_t online_budget = online > 0 ? (size_t)online :
        (topology > 0 ? topology : DEFAULT_SME + DEFAULT_NEON);
    const size_t budget = smaller(
        smaller(MAX_WORKERS, online_budget), (size_t)ozaki_cpu_thread_budget_for_profile(profile));
    const int requested_sme = requested_threads("OZAKI_SME_THREADS");
    const int requested_neon = requested_threads("OZAKI_NEON_THREADS");
    size_t sme_default = perf > 0 ? smaller(DEFAULT_SME, perf) : DEFAULT_SME;
    size_t neon_default = two_tier ? secondary : DEFAULT_NEON;
    const bool qos_static = two_tier && static_qos_requested();
    const bool timing_mode = requested_cluster_mode() == CLUSTER_TIMING;

    if (timing_mode && two_tier) {
        const size_t t0_count = smaller(perf, budget);
        const size_t t1_count = budget - t0_count;
        const size_t sc = t0_count > 0
            ? smaller(t0_count, tier_clusters(perf, "hw.perflevel0.cpusperl2", perf)) : 0;
        const size_t pc = t1_count > 0
            ? smaller(t1_count, tier_clusters(secondary, "hw.perflevel1.cpusperl2", 6)) : 0;
        const size_t t0_sme = t0_count > 0 ? smaller(OZAKI_SME_MAX_CLUSTERS, sc > 0 ? sc : 1) : 0;
        const size_t t1_sme = t1_count > 0 ? smaller(OZAKI_SME_MAX_CLUSTERS, pc > 0 ? pc : 1) : 0;
        sme_default = smaller(budget, t0_sme + t1_sme);
        neon_default = budget > sme_default ? budget - sme_default : 0;
    } else if (qos_static) {
        const size_t super_clusters = tier_clusters(perf, "hw.perflevel0.cpusperl2", perf);
        const size_t perf_clusters = tier_clusters(secondary, "hw.perflevel1.cpusperl2", 6);
        sme_default = smaller(budget, super_clusters + perf_clusters);
        neon_default = budget > sme_default ? budget - sme_default : 0;
    } else if (timing_mode) {
        const size_t t0_cpus = perf > 0 ? smaller(perf, budget) : budget;
        const size_t t0_clusters = tier_clusters(t0_cpus, "hw.perflevel0.cpusperl2", t0_cpus);
        sme_default = smaller(budget, smaller(OZAKI_SME_MAX_CLUSTERS, t0_clusters > 0 ? t0_clusters : 1));
        neon_default = budget > sme_default ? budget - sme_default : 0;
    }

    size_t sme, neon;
    if (requested_sme < 0 && requested_neon >= 0) {
        neon = smaller((size_t)requested_neon, budget);
        sme = smaller(sme_default, budget - neon);
    } else {
        sme = smaller(requested_sme < 0 ? sme_default : (size_t)requested_sme, budget);
        const size_t neon_fallback = (qos_static && requested_sme >= 0) ? (budget - sme) : neon_default;
        neon = smaller(requested_neon < 0 ? neon_fallback : (size_t)requested_neon, budget - sme);
    }
    if (sme + neon == 0) sme = 1;
    *sme_threads = (int)sme;
    *neon_threads = (int)neon;
}

int ozaki_cpu_sme_neon_get_config(int *svl_bytes, int *sme_threads, int *neon_threads)
{
    const int svl = streaming_vector_bytes();
    int sme = 0, neon = 0;
    if (svl == 64 && (sme_threads || neon_threads)) {
        const ozaki_resource_profile_t profile = ozaki_resource_profile_from_env();
        if (inside_sme_team) {
            default_config(profile, &sme, &neon);
        } else {
            pthread_mutex_lock(&submission);
            if (active_pool && active_pool->resource_profile == profile &&
                active_pool->worker_count <= ozaki_cpu_thread_budget_for_profile(profile)) {
                sme = active_pool->sme_threads;
                neon = active_pool->neon_threads;
            } else {
                default_config(profile, &sme, &neon);
            }
            pthread_mutex_unlock(&submission);
        }
    }
    if (svl_bytes) *svl_bytes = svl;
    if (sme_threads) *sme_threads = sme;
    if (neon_threads) *neon_threads = neon;
    return svl == 64;
}

static bool pool_timing_in_fallback(const sme_pool_t *pool)
{
    if (!pool || pool->cluster_mode != CLUSTER_TIMING) return false;
    if (pool->timing_startup_timeout) return true;
    for (int t = 0; t < pool->num_tiers; ++t) {
        if (pool->tiers[t].probe_fallback) return true;
    }
    return false;
}

const char *ozaki_sme_neon_scheduler_name(void)
{
    if (getpid() != owner_pid) return "uninit";
    pthread_mutex_lock(&submission);
    const char *name = "uninit";
    if (active_pool) {
        if (active_pool->cluster_mode == CLUSTER_TIMING) {
            name = pool_timing_in_fallback(active_pool) ? "timing_fallback" : "timing";
        } else if (active_pool->cluster_mode == CLUSTER_PER_TILE) {
            name = atomic_load_explicit(&active_pool->placement_failed, memory_order_acquire)
                ? (active_pool->tiered_qos_active ? "static_qos" : "static") : "per-tile";
        } else if (active_pool->cluster_mode == CLUSTER_STICKY) {
            name = atomic_load_explicit(&active_pool->placement_failed, memory_order_acquire)
                ? (active_pool->tiered_qos_active ? "static_qos" : "static") : "sticky";
        } else {
            name = active_pool->tiered_qos_active ? "static_qos" : "static";
        }
    }
    pthread_mutex_unlock(&submission);
    return name;
}

static void destroy_pool(sme_pool_t *pool)
{
    if (!pool) return;
    atomic_store_explicit(&pool->startup_abort, true, memory_order_release);
    pthread_mutex_lock(&pool->mutex);
    pool->stopping = true;
    pthread_cond_broadcast(&pool->avail[0]);
    pthread_cond_broadcast(&pool->avail[1]);
    pthread_mutex_unlock(&pool->mutex);
    for (int i = 0; i < pool->worker_count; ++i) {
        pthread_join(pool->workers[i].thread, NULL);
        free(pool->workers[i].scratch);
    }
    pthread_cond_destroy(&pool->finished);
    pthread_cond_destroy(&pool->avail[1]);
    pthread_cond_destroy(&pool->avail[0]);
    pthread_mutex_destroy(&pool->mutex);
    free(pool->shared_a);
    free(pool->shared_b);
    free(pool->a_slots);
    free(pool->b_slots);
    free(pool);
}

static void cleanup_pool(void)
{
    if (getpid() != owner_pid) return;
    pthread_mutex_lock(&submission);
    atomic_store_explicit(&shutting_down, true, memory_order_relaxed);
    destroy_pool(active_pool);
    active_pool = NULL;
    pthread_mutex_unlock(&submission);
}

static void prepare_timing_probe_locked(sme_pool_t *pool, bool full_election,
                                        bool from_idle, bool deep_idle)
{
    pool->probe.full_election = full_election;
    pool->probe.from_idle = from_idle;
    pool->probe.deep_idle = deep_idle;
    pool->probe.seq = 0;
    atomic_store_explicit(&pool->probe.arrived, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->probe.all_arrived, false, memory_order_relaxed);
    atomic_store_explicit(&pool->probe.need_yield, false, memory_order_relaxed);
    atomic_store_explicit(&pool->probe.done, false, memory_order_relaxed);
    atomic_store_explicit(&pool->probe.ready_count, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->probe.go_seq, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->probe.finished_count, 0, memory_order_relaxed);
    for (int i = 0; i < pool->worker_count; ++i) {
        atomic_store_explicit(&pool->workers[i].probe_cmd_seq, 0, memory_order_relaxed);
    }
}

static unsigned probe_dynamic_cluster_sme(sme_pool_t *pool)
{
    uint64_t samples[MAX_WORKERS];
    pthread_mutex_lock(&pool->mutex);
    while (pool->sampled_workers != pool->worker_count) {
        pthread_cond_wait(&pool->finished, &pool->mutex);
    }
    for (int i = 0; i < pool->worker_count; ++i) samples[i] = pool->workers[i].startup_placement;
    pthread_mutex_unlock(&pool->mutex);
    int clusters = 0;
    return ozaki_sme_validate_cluster_samples(samples, (size_t)pool->worker_count,
                                              pool->cpu_budget, &clusters)
        ? (unsigned)clusters : 0u;
}

static sme_pool_t *create_pool(int sme, int neon, ozaki_resource_profile_t profile)
{
    const size_t total = (size_t)sme + (size_t)neon;
    const size_t bytes = sizeof(sme_pool_t) + total * sizeof(gemm_worker_t);
    void *storage = NULL;
    if (posix_memalign(&storage, _Alignof(sme_pool_t), bytes) != 0 || !storage) return NULL;
    sme_pool_t *pool = storage;
    memset(pool, 0, bytes);
    pool->sme_threads = sme;
    pool->neon_threads = neon;
    pool->resource_profile = profile;
    const cluster_mode_t mode = requested_cluster_mode();
    pool->requested_cluster_mode = mode;
    pool->requested_static_qos = (mode == CLUSTER_STATIC && static_qos_requested());
    const bool tpidr_dynamic = (mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY);
    pool->sampling_placement = tpidr_dynamic;
    atomic_init(&pool->placement_failed, false);
    atomic_init(&pool->startup_abort, false);
    atomic_init(&pool->startup_arrived, 0);
    atomic_init(&pool->shared_queue.next, 0);

    if (pool->sampling_placement) {
        const int active_cpus = sysctl_int("hw.activecpu");
        pool->cpu_budget = active_cpus > 64 ? (unsigned)active_cpus : 64;
        for (int i = 0; i < OZAKI_SME_MAX_CLUSTERS; ++i) {
            atomic_init(&pool->cluster_sme[i].busy, 0);
        }
    }

    if (pthread_mutex_init(&pool->mutex, NULL) != 0) goto fail_pool;
    if (pthread_cond_init(&pool->avail[0], NULL) != 0) goto fail_mutex;
    if (pthread_cond_init(&pool->avail[1], NULL) != 0) goto fail_avail0;
    if (pthread_cond_init(&pool->finished, NULL) != 0) goto fail_avail1;

    size_t perf = 0, secondary = 0;
    const bool two_tier = has_super_perf_tiers(&perf, &secondary);
    const bool tiered_qos = two_tier && (mode != CLUSTER_STATIC || static_qos_requested());
    const qos_class_t tier0_qos = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND ? QOS_CLASS_UTILITY :
        (profile == OZAKI_RESOURCE_PROFILE_BALANCED ? QOS_CLASS_USER_INITIATED : QOS_CLASS_USER_INTERACTIVE);
    const qos_class_t tier1_qos = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND
        ? QOS_CLASS_UTILITY : QOS_CLASS_DEFAULT;
    pool->tiered_qos_active = tiered_qos;

    size_t tier0_sme = 0, tier0_neon = 0;
    if (mode == CLUSTER_TIMING) {
        if (two_tier) {
            const size_t t0_count = smaller(perf, total);
            const size_t t1_count = total - t0_count;
            if (t0_count > 0) {
                const size_t sc = smaller(t0_count, tier_clusters(perf, "hw.perflevel0.cpusperl2", perf));
                pool->tiers[pool->num_tiers].start = 0;
                pool->tiers[pool->num_tiers].count = (int)t0_count;
                pool->tiers[pool->num_tiers].target_clusters = sc > 0 ? (int)sc : 1;
                pool->tiers[pool->num_tiers].qos = tier0_qos;
                ++pool->num_tiers;
            }
            if (t1_count > 0) {
                const size_t pc = smaller(t1_count, tier_clusters(secondary, "hw.perflevel1.cpusperl2", 6));
                pool->tiers[pool->num_tiers].start = (int)t0_count;
                pool->tiers[pool->num_tiers].count = (int)t1_count;
                pool->tiers[pool->num_tiers].target_clusters = pc > 0 ? (int)pc : 1;
                pool->tiers[pool->num_tiers].qos = tier1_qos;
                ++pool->num_tiers;
            }
        } else {
            const size_t tc = smaller(total, sme > 0 ? (size_t)sme : 1);
            pool->tiers[0].start = 0;
            pool->tiers[0].count = (int)total;
            pool->tiers[0].target_clusters = tc > 0 ? (int)tc : 1;
            pool->tiers[0].qos = tier0_qos;
            pool->num_tiers = 1;
        }
        int target_sme = 0;
        for (int t = 0; t < pool->num_tiers; ++t) {
            timing_tier_t *tier = &pool->tiers[t];
            if (tier->target_clusters > OZAKI_SME_MAX_CLUSTERS) {
                tier->target_clusters = OZAKI_SME_MAX_CLUSTERS;
            }
            if (tier->target_clusters > tier->count) {
                tier->target_clusters = tier->count;
            }
            assign_initial_tier_anchors(tier);
            target_sme += tier->target_clusters;
        }
        pool->sme_threads = target_sme;
        pool->neon_threads = (int)total - target_sme;
        pool->tiered_qos_active = pool->num_tiers > 1;
    } else if (tiered_qos) {
        const size_t super_clusters = tier_clusters(perf, "hw.perflevel0.cpusperl2", perf);
        tier0_sme = sme > 0 ? smaller((size_t)sme, super_clusters) : 0;
        tier0_neon = perf > tier0_sme ? smaller(perf - tier0_sme, (size_t)neon) : 0;
    }

    if (mode == CLUSTER_TIMING && pool->num_tiers >= 2 &&
        pool->tiers[0].count > 0 && pool->tiers[0].count < (int)total) {
        pool->tier0_workers = pool->tiers[0].count;
    } else {
        pool->tier0_workers = (int)total;
    }

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) goto fail_finished;
    for (size_t i = 0; i < total; ++i) {
        qos_class_t qos = tier0_qos;
        bool init_sme = i < (size_t)sme;
        int tier_idx = -1;
        if (mode == CLUSTER_TIMING) {
            for (int t = 0; t < pool->num_tiers; ++t) {
                if ((int)i >= pool->tiers[t].start &&
                    (int)i < pool->tiers[t].start + pool->tiers[t].count) {
                    tier_idx = t;
                    qos = pool->tiers[t].qos;
                    init_sme = false;
                    for (int a = 0; a < pool->tiers[t].n_anchors; ++a) {
                        if (pool->tiers[t].anchors[a] == (int)i) {
                            init_sme = true;
                            break;
                        }
                    }
                    break;
                }
            }
        } else if (tiered_qos) {
            const bool is_tier0 = i < (size_t)sme
                ? (i < tier0_sme)
                : ((i - (size_t)sme) < tier0_neon);
            qos = is_tier0 ? tier0_qos : tier1_qos;
        }
        (void)pthread_attr_set_qos_class_np(&attr, qos, 0);
        gemm_worker_t *worker = &pool->workers[i];
        worker->pool = pool;
        worker->queue = i;
        worker->tier_idx = tier_idx;
        worker->use_sme = init_sme;
        atomic_init(&worker->timing_use_sme, init_sme);
        atomic_init(&worker->probe_cmd_seq, 0);
        void *scratch = NULL;
        if (posix_memalign(&scratch, 64, sizeof(tile_scratch_t)) != 0) break;
        worker->scratch = scratch;
        if (pthread_create(&worker->thread, &attr, worker_main, worker) != 0) {
            free(scratch);
            break;
        }
        ++pool->worker_count;
    }
    pthread_attr_destroy(&attr);
    if ((size_t)pool->worker_count == total) {
        if (pool->sampling_placement) {
            pool->detected_clusters = probe_dynamic_cluster_sme(pool);
            if (pool->detected_clusters > 0) {
                pool->cluster_mode = mode;
            } else {
                atomic_store_explicit(&pool->placement_failed, true, memory_order_release);
            }
        } else if (mode == CLUSTER_TIMING) {
            pool->cluster_mode = CLUSTER_TIMING;
            pool->timing_election_done = !has_multi_cluster_tier(pool);
            pool->timing_active_ns = 0;
            pool->timing_last_verify_ns = 0;
            pool->last_job_end_ns = 0;
        }
        return pool;
    }
    destroy_pool(pool);
    return NULL;

fail_finished:
    pthread_cond_destroy(&pool->finished);
fail_avail1:
    pthread_cond_destroy(&pool->avail[1]);
fail_avail0:
    pthread_cond_destroy(&pool->avail[0]);
fail_mutex:
    pthread_mutex_destroy(&pool->mutex);
fail_pool:
    free(pool);
    return NULL;
}

static sme_pool_t *ensure_pool_locked(void)
{
    const ozaki_resource_profile_t profile = ozaki_resource_profile_from_env();
    if (active_pool && (active_pool->resource_profile != profile ||
                        active_pool->worker_count > ozaki_cpu_thread_budget_for_profile(profile))) {
        destroy_pool(active_pool);
        active_pool = NULL;
    }
    if (!active_pool && !atomic_load_explicit(&shutting_down, memory_order_relaxed)) {
        if (!cleanup_registered) cleanup_registered = atexit(cleanup_pool) == 0;
        if (cleanup_registered) {
            int sme, neon;
            default_config(profile, &sme, &neon);
            active_pool = create_pool(sme, neon, profile);
        }
    }
    return active_pool;
}

static void dispatch_workers(sme_pool_t *pool, int active_count)
{
    const bool wake_b1 = (active_count > pool->tier0_workers) &&
                         (pool->tier0_workers < pool->worker_count);
    const int expected = wake_b1 ? pool->worker_count : pool->tier0_workers;
    pool->pending = expected;
    ++pool->generation[0];
    pthread_cond_broadcast(&pool->avail[0]);
    if (wake_b1) {
        ++pool->generation[1];
        pthread_cond_broadcast(&pool->avail[1]);
    }
    while (pool->pending != 0) pthread_cond_wait(&pool->finished, &pool->mutex);
}

static void run_stage(sme_pool_t *pool, size_t tasks, gemm_stage_t stage)
{
    const bool dynamic = pool->cluster_mode != CLUSTER_STATIC &&
        (pool->cluster_mode == CLUSTER_TIMING ||
         !atomic_load_explicit(&pool->placement_failed, memory_order_acquire));
    atomic_store_explicit(&pool->shared_queue.next, 0, memory_order_relaxed);
    pool->shared_queue.end = tasks;
    size_t reserve = 0;
    if (stage == COMPUTE_C || stage == COMPUTE_C_ROW_OUTER ||
        stage == COMPUTE_C_COL_OUTER || stage == PIPELINED_GEMM) {
        if (pool->cluster_mode == CLUSTER_TIMING) {
            reserve = smaller(NEON_TAIL_RESERVE, (size_t)pool->sme_threads * 5);
        } else if (dynamic) {
            reserve = NEON_TAIL_RESERVE;
        } else if (pool->sme_threads > 0) {
            reserve = smaller(NEON_TAIL_RESERVE, (size_t)pool->sme_threads * 4);
        }
        reserve = smaller(reserve, tasks / 8);
    } else if (stage == SGEMM_COMPUTE_C || stage == SGEMM_COMPUTE_C_ROW_OUTER ||
               stage == SGEMM_COMPUTE_C_COL_OUTER || stage == SGEMM_PIPELINED_GEMM) {
        if (pool->cluster_mode == CLUSTER_TIMING) {
            reserve = smaller(SGEMM_NEON_TAIL_RESERVE, (size_t)pool->sme_threads * 14u);
        } else if (dynamic) {
            reserve = SGEMM_NEON_TAIL_RESERVE;
        } else if (pool->sme_threads > 0) {
            reserve = smaller(SGEMM_NEON_TAIL_RESERVE, (size_t)pool->sme_threads * 10u);
        }
        reserve = smaller(reserve, tasks / 8);
    }
    pool->tail_reserve = reserve;
    pool->stage = stage;
    if (pool->job) pool->job->stage = stage;
    if (pool->sjob) pool->sjob->stage = stage;
    dispatch_workers(pool, pool->worker_count);
}

static double *prepare_shared_panel(double **panel, size_t *capacity, size_t bytes)
{
    if (bytes > *capacity) {
        free(*panel);
        *panel = NULL;
        *capacity = 0;
        void *storage = NULL;
        if (posix_memalign(&storage, 64, bytes) != 0) return NULL;
        *panel = storage;
        *capacity = bytes;
    }
    return *panel;
}

static void *prepare_slots(void **buf, size_t *cap, size_t count, size_t elem_size)
{
    if (count > *cap) {
        free(*buf);
        *buf = NULL;
        *cap = 0;
        void *storage = NULL;
        if (posix_memalign(&storage, 128, count * elem_size) != 0) return NULL;
        *buf = storage;
        *cap = count;
    }
    return *buf;
}

static void run_dgemm(sme_pool_t *pool, gemm_job_t *job, size_t tile_cols)
{
    pthread_mutex_lock(&pool->mutex);
    pool->job = job;
    pool->sjob = NULL;
    job->tile_cols = tile_cols;
    const size_t total_tile_rows = job->tile_rows;
    const size_t k = (size_t)job->matrix.k;
    const size_t total_tiles = total_tile_rows * tile_cols;
    const uint64_t work_ops = (uint64_t)job->matrix.m * (uint64_t)job->matrix.n * (uint64_t)k;

    /* Inline fast-path for tiny recursive solver sub-blocks: avoids thread-pool
     * dispatch overhead on <= 8 tiles & <= 8M multiply-adds. */
    if (job->exec_mode == OZAKI_SME_EXEC_DEFAULT &&
        total_tiles <= 8 && work_ops <= 8ULL * 1024ULL * 1024ULL) {
        job->row_slab_start = 0;
        job->slab_start = 0;
        job->slab_cols = tile_cols;
        job->b_slot_count = 0;
        job->k_block = PANEL_K;
        gemm_worker_t *w0 = &pool->workers[0];
        const bool use_sme = pool->sme_threads > 0;
        for (size_t tile = 0; tile < total_tiles; ++tile) {
            compute_tile(w0, job, tile, use_sme);
        }
#ifdef OZAKI_PHASE56_ABLATIONS
        if (w0->sme_tiles != 0) {
            atomic_fetch_add_explicit(&completed_sme_tiles, w0->sme_tiles,
                                      memory_order_relaxed);
            w0->sme_tiles = 0;
        }
#endif
        pool->job = NULL;
        pthread_mutex_unlock(&pool->mutex);
        return;
    }

    bool need_timing_probe = false;
    bool full_timing_election = false;
    bool timing_from_idle = false;
    bool timing_deep_idle = false;
    bool track_timing_active = false;
    uint64_t job_start_ns = 0;
    if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON &&
        work_ops >= TIMING_PROBE_MIN_OPS) {
        const uint64_t now_ns = now_uptime_ns();
        const timing_action_t action = decide_timing_action(pool, now_ns);
        if (action == TIMING_ACTION_DEFER_WARMUP) {
            track_timing_active = true;
            job_start_ns = now_ns;
        } else if (action == TIMING_ACTION_FULL_ELECTION) {
            need_timing_probe = true;
            full_timing_election = true;
        } else if (action == TIMING_ACTION_VERIFY_IDLE ||
                   action == TIMING_ACTION_VERIFY_DEEP_IDLE ||
                   action == TIMING_ACTION_VERIFY_PERIODIC) {
            need_timing_probe = true;
            full_timing_election = false;
            timing_from_idle = (action == TIMING_ACTION_VERIFY_IDLE ||
                                action == TIMING_ACTION_VERIFY_DEEP_IDLE);
            timing_deep_idle = (action == TIMING_ACTION_VERIFY_DEEP_IDLE);
        }
    }

    const size_t a_capacity = SHARED_A_BYTES / sizeof(double) / TILE_M / k;
    const size_t b_capacity = SHARED_B_BYTES / sizeof(double) / TILE_N / k;

    /* Tall-skinny row-outer L1D-A fast path: avoids allocating/writing shared_a and
     * re-reading it tile_cols times from DRAM on LU panel & hybrid trailing GEMMs. */
    if (tile_cols >= 2 && tile_cols <= ROW_OUTER_MAX_TC &&
        total_tile_rows >= ROW_OUTER_MIN_TR && k <= ROW_OUTER_MAX_K &&
        tile_cols <= b_capacity) {
        double *sb = prepare_shared_panel(&pool->shared_b, &pool->shared_b_bytes,
                                          tile_cols * k * TILE_N * sizeof(double));
        if (sb) {
            job->row_slab_start = 0;
            job->tile_rows = total_tile_rows;
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = 0;
            job->shared_a = NULL;
            job->shared_b = sb;
            job->a_slots = NULL;
            job->b_slots = NULL;
            job->pack_a_tasks = 0;
            job->k_block = PANEL_K;
            const size_t b_tasks = tile_cols * job->k_panels;
            if (b_tasks == 1 || (b_tasks == 2 && k <= 256)) {
                for (size_t t = 0; t < b_tasks; ++t) {
                    pack_shared_inputs(job, t);
                }
            } else if (b_tasks > 0) {
                run_stage(pool, b_tasks, PACK_INPUTS);
            }
            if (need_timing_probe) {
                prepare_timing_probe_locked(pool, full_timing_election,
                                            timing_from_idle, timing_deep_idle);
                pool->inline_timing_probe = true;
            }
            run_stage(pool, job->tile_rows, COMPUTE_C_ROW_OUTER);
            pool->inline_timing_probe = false;
            pool->job = NULL;
            if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON) {
                const uint64_t end_ns = now_uptime_ns();
                pool->last_job_end_ns = end_ns;
                if (track_timing_active && !pool->timing_election_done && end_ns >= job_start_ns) {
                    pool->timing_active_ns += (end_ns - job_start_ns);
                }
            }
            pthread_mutex_unlock(&pool->mutex);
            return;
        }
    }

    /* Wide-short col-outer L1D-B fast path: avoids allocating/writing shared_b and
     * re-reading it from DRAM/SLC on U12 TRSM sub-GEMMs (m<=512, k<=512, large n). */
    if (total_tile_rows >= 2 && total_tile_rows <= COL_OUTER_MAX_TR &&
        tile_cols >= COL_OUTER_MIN_TC && k <= PANEL_K &&
        total_tile_rows <= a_capacity) {
        double *sa = prepare_shared_panel(&pool->shared_a, &pool->shared_a_bytes,
                                          total_tile_rows * k * TILE_M * sizeof(double));
        if (sa) {
            job->row_slab_start = 0;
            job->tile_rows = total_tile_rows;
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = 0;
            job->shared_a = sa;
            job->shared_b = NULL;
            job->a_slots = NULL;
            job->b_slots = NULL;
            job->pack_a_tasks = total_tile_rows * job->k_panels;
            job->k_block = PANEL_K;
            if (job->pack_a_tasks <= 2 && k <= 256) {
                for (size_t t = 0; t < job->pack_a_tasks; ++t) {
                    pack_shared_inputs(job, t);
                }
            } else if (job->pack_a_tasks > 0) {
                run_stage(pool, job->pack_a_tasks, PACK_INPUTS);
            }
            if (need_timing_probe) {
                prepare_timing_probe_locked(pool, full_timing_election,
                                            timing_from_idle, timing_deep_idle);
                pool->inline_timing_probe = true;
            }
            run_stage(pool, tile_cols, COMPUTE_C_COL_OUTER);
            pool->inline_timing_probe = false;
            pool->job = NULL;
            if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON) {
                const uint64_t end_ns = now_uptime_ns();
                pool->last_job_end_ns = end_ns;
                if (track_timing_active && !pool->timing_election_done && end_ns >= job_start_ns) {
                    pool->timing_active_ns += (end_ns - job_start_ns);
                }
            }
            pthread_mutex_unlock(&pool->mutex);
            return;
        }
    }

    size_t m_slab_step = total_tile_rows;
    if (tile_cols > 1 && a_capacity > 0 && total_tile_rows > a_capacity) {
        const size_t n_slabs = (total_tile_rows + a_capacity - 1) / a_capacity;
        m_slab_step = (total_tile_rows + n_slabs - 1) / n_slabs;
    }

    for (size_t r_start = 0; r_start < total_tile_rows; r_start += m_slab_step) {
        job->row_slab_start = r_start;
        job->tile_rows = smaller(m_slab_step, total_tile_rows - r_start);
        job->shared_a = NULL;
        job->shared_b = NULL;
        job->a_slots = NULL;
        job->b_slots = NULL;
        job->pack_a_tasks = 0;

        if (tile_cols > 1 && job->tile_rows <= a_capacity) {
            job->shared_a = prepare_shared_panel(&pool->shared_a, &pool->shared_a_bytes,
                                                 job->tile_rows * k * TILE_M * sizeof(double));
            if (job->shared_a) job->pack_a_tasks = job->tile_rows * job->k_panels;
        }
        size_t shared_cols = smaller(tile_cols, b_capacity);
        if (job->tile_rows > 1 && shared_cols > 0) {
            job->shared_b = prepare_shared_panel(&pool->shared_b, &pool->shared_b_bytes,
                                                 shared_cols * k * TILE_N * sizeof(double));
        }
        if (!job->shared_b) shared_cols = tile_cols;
        job->k_block = (job->shared_a && job->shared_b) ? SHARED_K_BLOCK : PANEL_K;

        if (job->exec_mode != OZAKI_SME_EXEC_SME3 &&
            job->shared_a && job->shared_b && shared_cols > 0) {
            job->a_slots = prepare_slots((void **)&pool->a_slots, &pool->a_slots_cap,
                                         job->tile_rows, sizeof(a_slot_t));
            job->b_slots = prepare_slots((void **)&pool->b_slots, &pool->b_slots_cap,
                                         shared_cols, sizeof(b_slot_t));
        }

        if (job->a_slots && job->b_slots &&
            (pool->cluster_mode != CLUSTER_STATIC || pool->neon_threads > 0)) {
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = shared_cols;
            atomic_init(&job->a_pack_cursor, 0);
            atomic_init(&job->b_pack_cursor, 0);
            for (size_t tr = 0; tr < job->tile_rows; ++tr) {
                atomic_init(&job->a_slots[tr].chunks_claimed, 0);
                atomic_init(&job->a_slots[tr].chunks_done, 0);
            }
            for (size_t s = 0; s < shared_cols; ++s) {
                atomic_init(&job->b_slots[s].active_tc, s);
                atomic_init(&job->b_slots[s].chunks_claimed, 0);
                atomic_init(&job->b_slots[s].chunks_done, 0);
                atomic_init(&job->b_slots[s].tiles_done, 0);
            }
            if (need_timing_probe) {
                prepare_timing_probe_locked(pool, full_timing_election,
                                            timing_from_idle, timing_deep_idle);
                pool->inline_timing_probe = true;
                need_timing_probe = false;
            }
            run_stage(pool, tile_cols * job->tile_rows, PIPELINED_GEMM);
            pool->inline_timing_probe = false;
        } else {
            job->b_slot_count = 0;
            for (size_t start = 0; start < tile_cols; start += shared_cols) {
                job->slab_start = start;
                job->slab_cols = smaller(shared_cols, tile_cols - start);
                const size_t b_tasks = job->shared_b ? job->slab_cols * job->k_panels : 0;
                const size_t packing_tasks = job->pack_a_tasks + b_tasks;
                if (packing_tasks == 1 || (packing_tasks == 2 && k <= 256)) {
                    for (size_t t = 0; t < packing_tasks; ++t) {
                        pack_shared_inputs(job, t);
                    }
                } else if (packing_tasks > 0) {
                    run_stage(pool, packing_tasks, PACK_INPUTS);
                }
                job->pack_a_tasks = 0;
                if (need_timing_probe) {
                    prepare_timing_probe_locked(pool, full_timing_election,
                                                timing_from_idle, timing_deep_idle);
                    pool->inline_timing_probe = true;
                    need_timing_probe = false;
                }
                run_stage(pool, job->slab_cols * job->tile_rows, COMPUTE_C);
                pool->inline_timing_probe = false;
            }
        }
    }
    pool->job = NULL;
    if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON) {
        const uint64_t end_ns = now_uptime_ns();
        pool->last_job_end_ns = end_ns;
        if (track_timing_active && !pool->timing_election_done && end_ns >= job_start_ns) {
            pool->timing_active_ns += (end_ns - job_start_ns);
        }
    }
    pthread_mutex_unlock(&pool->mutex);
}

int ozaki_cpu_sme_neon_dgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                double alpha, const double *a, int lda,
                                const double *b, int ldb, double beta, double *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    if (!ozaki_cpu_sme_neon_available()) return -1;
    const dgemm_matrix_t mat = {
        .order = order, .trans_a = trans_a, .trans_b = trans_b, .m = m, .n = n, .k = k,
        .alpha = alpha, .a = a, .lda = lda, .b = b, .ldb = ldb,
        .beta = beta, .c = c, .ldc = ldc,
    };
    if (validate_dgemm(&mat) != 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!has_product(&mat)) return ozaki_cpu_neon_scale_c(order, m, n, beta, c, ldc);

    const bool c_row = order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_cols = ((size_t)n + TILE_N - 1) / TILE_N;
    gemm_job_t job = {
        .matrix = mat,
        .a = matrix_strides(c_row == (trans_a == OZAKI_CPU_NO_TRANS), lda),
        .b = matrix_strides(c_row == (trans_b == OZAKI_CPU_NO_TRANS), ldb),
        .tile_rows = ((size_t)m + TILE_M - 1) / TILE_M,
        .k_panels = ((size_t)k + PANEL_K - 1) / PANEL_K,
        .exec_mode = exec_mode,
    };
    if (job.tile_rows > SIZE_MAX / tile_cols || job.k_panels > SIZE_MAX / tile_cols) return -1;

    int previous_cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous_cancel_state);
    pthread_mutex_lock(&submission);
    sme_pool_t *pool = ensure_pool_locked();
    const int rc = pool ? 0 : -1;
    if (pool) run_dgemm(pool, &job, tile_cols);
    pthread_mutex_unlock(&submission);
    pthread_setcancelstate(previous_cancel_state, NULL);
    return rc;
}

int ozaki_cpu_sme_neon_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                             double alpha, const double *a, int lda,
                             const double *b, int ldb, double beta, double *c, int ldc)
{
    return ozaki_cpu_sme_neon_dgemm_ex(order, trans_a, trans_b, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc,
                                       OZAKI_SME_EXEC_DEFAULT);
}

static void run_sgemm(sme_pool_t *pool, sgemm_job_t *job, size_t tile_cols)
{
    pthread_mutex_lock(&pool->mutex);
    pool->job = NULL;
    pool->sjob = job;
    job->tile_cols = tile_cols;
    const size_t total_tile_rows = job->tile_rows;
    const size_t k = (size_t)job->matrix.k;
    const size_t total_tiles = total_tile_rows * tile_cols;
    const uint64_t work_ops = (uint64_t)job->matrix.m * (uint64_t)job->matrix.n * (uint64_t)k;

    /* Inline fast-path for tiny recursive solver sub-blocks: avoids thread-pool
     * dispatch overhead on <= 8 tiles & <= 16M multiply-adds. */
    if (job->exec_mode == OZAKI_SME_EXEC_DEFAULT &&
        total_tiles <= 8 && work_ops <= 16ULL * 1024ULL * 1024ULL) {
        job->row_slab_start = 0;
        job->slab_start = 0;
        job->slab_cols = tile_cols;
        job->b_slot_count = 0;
        job->k_block = SGEMM_PANEL_K;
        gemm_worker_t *w0 = &pool->workers[0];
        const bool use_sme = pool->sme_threads > 0;
        for (size_t tile = 0; tile < total_tiles; ++tile) {
            compute_tile_f32(w0, job, tile, use_sme);
        }
        pool->sjob = NULL;
        pthread_mutex_unlock(&pool->mutex);
        return;
    }

    bool need_timing_probe = false;
    bool full_timing_election = false;
    bool timing_from_idle = false;
    bool timing_deep_idle = false;
    bool track_timing_active = false;
    uint64_t job_start_ns = 0;
    if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON &&
        work_ops >= TIMING_PROBE_MIN_OPS) {
        const uint64_t now_ns = now_uptime_ns();
        const timing_action_t action = decide_timing_action(pool, now_ns);
        if (action == TIMING_ACTION_DEFER_WARMUP) {
            track_timing_active = true;
            job_start_ns = now_ns;
        } else if (action == TIMING_ACTION_FULL_ELECTION) {
            need_timing_probe = true;
            full_timing_election = true;
        } else if (action == TIMING_ACTION_VERIFY_IDLE ||
                   action == TIMING_ACTION_VERIFY_DEEP_IDLE ||
                   action == TIMING_ACTION_VERIFY_PERIODIC) {
            need_timing_probe = true;
            full_timing_election = false;
            timing_from_idle = (action == TIMING_ACTION_VERIFY_IDLE ||
                                action == TIMING_ACTION_VERIFY_DEEP_IDLE);
            timing_deep_idle = (action == TIMING_ACTION_VERIFY_DEEP_IDLE);
        }
    }

    const size_t a_capacity = SHARED_A_BYTES / sizeof(float) / SGEMM_TILE_M / k;
    const size_t b_capacity = SHARED_B_BYTES / sizeof(float) / SGEMM_TILE_N / k;

    /* Tall-skinny row-outer L1D-A fast path (targets FP32 panel LU internal GEMMs
     * m = 1024..16384, n = 32..2048, k = 32..2048). */
    if (tile_cols >= 1 && tile_cols <= SGEMM_ROW_OUTER_MAX_TC &&
        total_tile_rows >= SGEMM_ROW_OUTER_MIN_TR && k <= SGEMM_ROW_OUTER_MAX_K &&
        tile_cols <= b_capacity) {
        float *sb = (float *)prepare_shared_panel(
            &pool->shared_b, &pool->shared_b_bytes,
            tile_cols * k * SGEMM_TILE_N * sizeof(float));
        if (sb) {
            job->row_slab_start = 0;
            job->tile_rows = total_tile_rows;
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = 0;
            job->shared_a = NULL;
            job->shared_b = sb;
            job->a_slots = NULL;
            job->b_slots = NULL;
            job->pack_a_tasks = 0;
            job->k_block = SGEMM_PANEL_K;
            const size_t b_tasks = tile_cols * job->k_panels;
            if (b_tasks == 1 || (b_tasks == 2 && k <= 256)) {
                for (size_t t = 0; t < b_tasks; ++t) {
                    pack_shared_inputs_f32(job, t);
                }
            } else if (b_tasks > 0) {
                run_stage(pool, b_tasks, SGEMM_PACK_INPUTS);
            }
            if (need_timing_probe) {
                prepare_timing_probe_locked(pool, full_timing_election,
                                            timing_from_idle, timing_deep_idle);
                pool->inline_timing_probe = true;
            }
            run_stage(pool, job->tile_rows, SGEMM_COMPUTE_C_ROW_OUTER);
            pool->inline_timing_probe = false;
            pool->sjob = NULL;
            if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON) {
                const uint64_t end_ns = now_uptime_ns();
                pool->last_job_end_ns = end_ns;
                if (track_timing_active && !pool->timing_election_done && end_ns >= job_start_ns) {
                    pool->timing_active_ns += (end_ns - job_start_ns);
                }
            }
            pthread_mutex_unlock(&pool->mutex);
            return;
        }
    }

    /* Wide-short col-outer L1D-B fast path. */
    if (total_tile_rows >= 1 && total_tile_rows <= SGEMM_COL_OUTER_MAX_TR &&
        tile_cols >= SGEMM_COL_OUTER_MIN_TC && k <= SGEMM_PANEL_K &&
        total_tile_rows <= a_capacity) {
        float *sa = (float *)prepare_shared_panel(
            &pool->shared_a, &pool->shared_a_bytes,
            total_tile_rows * k * SGEMM_TILE_M * sizeof(float));
        if (sa) {
            job->row_slab_start = 0;
            job->tile_rows = total_tile_rows;
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = 0;
            job->shared_a = sa;
            job->shared_b = NULL;
            job->a_slots = NULL;
            job->b_slots = NULL;
            job->pack_a_tasks = total_tile_rows * job->k_panels;
            job->k_block = SGEMM_PANEL_K;
            if (job->pack_a_tasks <= 2 && k <= 256) {
                for (size_t t = 0; t < job->pack_a_tasks; ++t) {
                    pack_shared_inputs_f32(job, t);
                }
            } else if (job->pack_a_tasks > 0) {
                run_stage(pool, job->pack_a_tasks, SGEMM_PACK_INPUTS);
            }
            if (need_timing_probe) {
                prepare_timing_probe_locked(pool, full_timing_election,
                                            timing_from_idle, timing_deep_idle);
                pool->inline_timing_probe = true;
            }
            run_stage(pool, tile_cols, SGEMM_COMPUTE_C_COL_OUTER);
            pool->inline_timing_probe = false;
            pool->sjob = NULL;
            if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON) {
                const uint64_t end_ns = now_uptime_ns();
                pool->last_job_end_ns = end_ns;
                if (track_timing_active && !pool->timing_election_done && end_ns >= job_start_ns) {
                    pool->timing_active_ns += (end_ns - job_start_ns);
                }
            }
            pthread_mutex_unlock(&pool->mutex);
            return;
        }
    }

    size_t m_slab_step = total_tile_rows;
    if (tile_cols > 1 && a_capacity > 0 && total_tile_rows > a_capacity) {
        const size_t n_slabs = (total_tile_rows + a_capacity - 1) / a_capacity;
        m_slab_step = (total_tile_rows + n_slabs - 1) / n_slabs;
    }

    for (size_t r_start = 0; r_start < total_tile_rows; r_start += m_slab_step) {
        job->row_slab_start = r_start;
        job->tile_rows = smaller(m_slab_step, total_tile_rows - r_start);
        job->shared_a = NULL;
        job->shared_b = NULL;
        job->a_slots = NULL;
        job->b_slots = NULL;
        job->pack_a_tasks = 0;

        if (tile_cols > 1 && job->tile_rows <= a_capacity) {
            job->shared_a = (float *)prepare_shared_panel(
                &pool->shared_a, &pool->shared_a_bytes,
                job->tile_rows * k * SGEMM_TILE_M * sizeof(float));
            if (job->shared_a) job->pack_a_tasks = job->tile_rows * job->k_panels;
        }
        size_t shared_cols = smaller(tile_cols, b_capacity);
        if (job->tile_rows > 1 && shared_cols > 0) {
            job->shared_b = (float *)prepare_shared_panel(
                &pool->shared_b, &pool->shared_b_bytes,
                shared_cols * k * SGEMM_TILE_N * sizeof(float));
        }
        if (!job->shared_b) shared_cols = tile_cols;
        job->k_block = (job->shared_a && job->shared_b) ? SGEMM_SHARED_K_BLOCK : SGEMM_PANEL_K;

        if (job->exec_mode != OZAKI_SME_EXEC_SME3 &&
            job->shared_a && job->shared_b && shared_cols > 0) {
            job->a_slots = prepare_slots((void **)&pool->a_slots, &pool->a_slots_cap,
                                         job->tile_rows, sizeof(a_slot_t));
            job->b_slots = prepare_slots((void **)&pool->b_slots, &pool->b_slots_cap,
                                         shared_cols, sizeof(b_slot_t));
        }

        if (job->a_slots && job->b_slots &&
            (pool->cluster_mode != CLUSTER_STATIC || pool->neon_threads > 0)) {
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = shared_cols;
            atomic_init(&job->a_pack_cursor, 0);
            atomic_init(&job->b_pack_cursor, 0);
            for (size_t tr = 0; tr < job->tile_rows; ++tr) {
                atomic_init(&job->a_slots[tr].chunks_claimed, 0);
                atomic_init(&job->a_slots[tr].chunks_done, 0);
            }
            for (size_t s = 0; s < shared_cols; ++s) {
                atomic_init(&job->b_slots[s].active_tc, s);
                atomic_init(&job->b_slots[s].chunks_claimed, 0);
                atomic_init(&job->b_slots[s].chunks_done, 0);
                atomic_init(&job->b_slots[s].tiles_done, 0);
            }
            if (need_timing_probe) {
                prepare_timing_probe_locked(pool, full_timing_election,
                                            timing_from_idle, timing_deep_idle);
                pool->inline_timing_probe = true;
                need_timing_probe = false;
            }
            run_stage(pool, tile_cols * job->tile_rows, SGEMM_PIPELINED_GEMM);
            pool->inline_timing_probe = false;
        } else {
            job->b_slot_count = 0;
            for (size_t start = 0; start < tile_cols; start += shared_cols) {
                job->slab_start = start;
                job->slab_cols = smaller(shared_cols, tile_cols - start);
                const size_t b_tasks = job->shared_b ? job->slab_cols * job->k_panels : 0;
                const size_t packing_tasks = job->pack_a_tasks + b_tasks;
                if (packing_tasks == 1 || (packing_tasks == 2 && k <= 256)) {
                    for (size_t t = 0; t < packing_tasks; ++t) {
                        pack_shared_inputs_f32(job, t);
                    }
                } else if (packing_tasks > 0) {
                    run_stage(pool, packing_tasks, SGEMM_PACK_INPUTS);
                }
                job->pack_a_tasks = 0;
                if (need_timing_probe) {
                    prepare_timing_probe_locked(pool, full_timing_election,
                                                timing_from_idle, timing_deep_idle);
                    pool->inline_timing_probe = true;
                    need_timing_probe = false;
                }
                run_stage(pool, job->slab_cols * job->tile_rows, SGEMM_COMPUTE_C);
                pool->inline_timing_probe = false;
            }
        }
    }
    pool->sjob = NULL;
    if (pool->cluster_mode == CLUSTER_TIMING && job->exec_mode != OZAKI_SME_EXEC_NEON) {
        const uint64_t end_ns = now_uptime_ns();
        pool->last_job_end_ns = end_ns;
        if (track_timing_active && !pool->timing_election_done && end_ns >= job_start_ns) {
            pool->timing_active_ns += (end_ns - job_start_ns);
        }
    }
    pthread_mutex_unlock(&pool->mutex);
}

/* Non-SME Apple Silicon (e.g. M2) & post-fork fallback using our hand-tuned FP32 NEON
 * .S microkernels (zero SME instructions, zero persistent pool state). */
static int run_sgemm_neon_fallback(sgemm_job_t *job, size_t tile_cols)
{
    job->tile_cols = tile_cols;
    job->row_slab_start = 0;
    job->slab_start = 0;
    job->slab_cols = tile_cols;
    job->b_slot_count = 0;
    job->shared_a = NULL;
    job->shared_b = NULL;
    job->a_slots = NULL;
    job->b_slots = NULL;
    job->pack_a_tasks = 0;
    job->k_block = SGEMM_PANEL_K;

    const size_t total_tiles = job->tile_rows * tile_cols;
    const uint64_t work_ops =
        (uint64_t)job->matrix.m * (uint64_t)job->matrix.n * (uint64_t)job->matrix.k;

    if (getpid() == owner_pid && total_tiles >= 4 && work_ops >= 256ULL * 1024ULL) {
        const int online = sysctl_int("hw.activecpu");
        size_t nworkers = online > 0 ? (size_t)online : 4u;
        if (nworkers > 16u) nworkers = 16u;
        nworkers = (size_t)ozaki_cpu_limit_threads((int)nworkers);
        if (nworkers > total_tiles) nworkers = total_tiles;
        void *mem = NULL;
        if (nworkers <= SIZE_MAX / sizeof(tile_scratch_t) &&
            posix_memalign(&mem, 64, nworkers * sizeof(tile_scratch_t)) == 0 && mem) {
            tile_scratch_t *scratches = (tile_scratch_t *)mem;
            atomic_size_t cursor = 0;
            atomic_size_t *cursor_ptr = &cursor;
            const sgemm_job_t *job_ptr = job;
            ozaki_cpu_dispatch_apply(nworkers, ^(size_t w) {
                tile_scratch_t *scratch = &scratches[w];
                for (;;) {
                    const size_t tile =
                        atomic_fetch_add_explicit(cursor_ptr, 1, memory_order_relaxed);
                    if (tile >= total_tiles) break;
                    compute_tile_f32_scratch(scratch, job_ptr, tile, false);
                }
            });
            free(mem);
            return 0;
        }
    }

    void *mem = NULL;
    if (posix_memalign(&mem, 64, sizeof(tile_scratch_t)) != 0 || !mem) return -1;
    tile_scratch_t *scratch = (tile_scratch_t *)mem;
    for (size_t tile = 0; tile < total_tiles; ++tile) {
        compute_tile_f32_scratch(scratch, job, tile, false);
    }
    free(mem);
    return 0;
}

int ozaki_cpu_sme_neon_sgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                float alpha, const float *a, int lda,
                                const float *b, int ldb, float beta, float *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    const sgemm_matrix_t mat = {
        .order = order, .trans_a = trans_a, .trans_b = trans_b, .m = m, .n = n, .k = k,
        .alpha = alpha, .a = a, .lda = lda, .b = b, .ldb = ldb,
        .beta = beta, .c = c, .ldc = ldc,
    };
    if (validate_sgemm(&mat) != 0) return -1;
    if (exec_mode != OZAKI_SME_EXEC_DEFAULT &&
        exec_mode != OZAKI_SME_EXEC_SME3 &&
        exec_mode != OZAKI_SME_EXEC_NEON) {
        return -1;
    }
    if (m == 0 || n == 0) return 0;
    if (!has_product_f32(&mat)) return scale_c_f32(order, m, n, beta, c, ldc);

    const bool c_row = order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_cols = ((size_t)n + SGEMM_TILE_N - 1) / SGEMM_TILE_N;
    sgemm_job_t job = {
        .matrix = mat,
        .a = matrix_strides(c_row == (trans_a == OZAKI_CPU_NO_TRANS), lda),
        .b = matrix_strides(c_row == (trans_b == OZAKI_CPU_NO_TRANS), ldb),
        .tile_rows = ((size_t)m + SGEMM_TILE_M - 1) / SGEMM_TILE_M,
        .k_panels = ((size_t)k + SGEMM_PANEL_K - 1) / SGEMM_PANEL_K,
        .exec_mode = exec_mode,
    };
    if (job.tile_rows > SIZE_MAX / tile_cols || job.k_panels > SIZE_MAX / tile_cols) return -1;

    if (!ozaki_cpu_sme_neon_available()) {
        if (exec_mode == OZAKI_SME_EXEC_SME3) return -1;
        return run_sgemm_neon_fallback(&job, tile_cols);
    }

    int previous_cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous_cancel_state);
    pthread_mutex_lock(&submission);
    sme_pool_t *pool = ensure_pool_locked();
    if (pool) {
        run_sgemm(pool, &job, tile_cols);
        pthread_mutex_unlock(&submission);
        pthread_setcancelstate(previous_cancel_state, NULL);
        return 0;
    }
    pthread_mutex_unlock(&submission);
    pthread_setcancelstate(previous_cancel_state, NULL);
    if (exec_mode == OZAKI_SME_EXEC_SME3) return -1;
    return run_sgemm_neon_fallback(&job, tile_cols);
}

int ozaki_cpu_sme_neon_sgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                             float alpha, const float *a, int lda,
                             const float *b, int ldb, float beta, float *c, int ldc)
{
    return ozaki_cpu_sme_neon_sgemm_ex(order, trans_a, trans_b, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc,
                                       OZAKI_SME_EXEC_DEFAULT);
}

int ozaki_sme_run_team(int max_threads, ozaki_sme_team_fn fn, void *ctx)
{
    if (!fn || max_threads <= 0 || inside_sme_team || !ozaki_cpu_sme_neon_available()) return -1;
    max_threads = ozaki_cpu_limit_threads(max_threads);
    if (max_threads == 1) {
        inside_sme_team = true;
        fn(0, 1, ctx);
        inside_sme_team = false;
        return 0;
    }

    int previous_cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous_cancel_state);
    pthread_mutex_lock(&submission);
    sme_pool_t *pool = ensure_pool_locked();
    if (!pool || pool->worker_count <= 0) {
        pthread_mutex_unlock(&submission);
        pthread_setcancelstate(previous_cancel_state, NULL);
        return -1;
    }
    const int nthreads = max_threads < pool->worker_count ? max_threads : pool->worker_count;
    pthread_mutex_lock(&pool->mutex);
    pool->job = NULL;
    pool->sjob = NULL;
    pool->inline_timing_probe = false;
    pool->team_fn = fn;
    pool->team_ctx = ctx;
    pool->team_threads = nthreads;
    pool->stage = RUN_TEAM;
    dispatch_workers(pool, nthreads);
    pool->team_fn = NULL;
    pool->team_ctx = NULL;
    pool->team_threads = 0;
    if (pool->cluster_mode == CLUSTER_TIMING) {
        pool->last_job_end_ns = now_uptime_ns();
    }
    pthread_mutex_unlock(&pool->mutex);
    pthread_mutex_unlock(&submission);
    pthread_setcancelstate(previous_cancel_state, NULL);
    return 0;
}

#ifdef OZAKI_PHASE56_ABLATIONS
uint64_t ozaki_sme_neon_bench_tiles(void)
{
    if (getpid() != owner_pid) return 0;
    return atomic_load_explicit(&completed_sme_tiles, memory_order_relaxed);
}
#endif

#else

int ozaki_cpu_sme_neon_available(void)
{
    return 0;
}

int ozaki_cpu_sme_neon_get_config(int *svl_bytes, int *sme_threads, int *neon_threads)
{
    if (svl_bytes) *svl_bytes = 0;
    if (sme_threads) *sme_threads = 0;
    if (neon_threads) *neon_threads = 0;
    return 0;
}

const char *ozaki_sme_neon_scheduler_name(void)
{
    return "uninit";
}

int ozaki_cpu_sme_neon_dgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                double alpha, const double *a, int lda,
                                const double *b, int ldb, double beta, double *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    (void)order; (void)trans_a; (void)trans_b; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc;
    (void)exec_mode;
    return -1;
}

int ozaki_cpu_sme_neon_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                             double alpha, const double *a, int lda,
                             const double *b, int ldb, double beta, double *c, int ldc)
{
    return ozaki_cpu_sme_neon_dgemm_ex(order, trans_a, trans_b, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc,
                                       OZAKI_SME_EXEC_DEFAULT);
}

int ozaki_cpu_sme_neon_sgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                float alpha, const float *a, int lda,
                                const float *b, int ldb, float beta, float *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    (void)exec_mode;
    if ((order != OZAKI_CPU_ROW_MAJOR && order != OZAKI_CPU_COL_MAJOR) ||
        (trans_a != OZAKI_CPU_NO_TRANS && trans_a != OZAKI_CPU_TRANS) ||
        (trans_b != OZAKI_CPU_NO_TRANS && trans_b != OZAKI_CPU_TRANS) ||
        m < 0 || n < 0 || k < 0) {
        return -1;
    }
    if (m == 0 || n == 0) return 0;
    const bool c_row = (order == OZAKI_CPU_ROW_MAJOR);
    if (!c || ldc < (c_row ? n : m)) return -1;
    if (k == 0 || alpha == 0.0f) {
        if (beta == 1.0f) return 0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const size_t idx = c_row ? ((size_t)i * (size_t)ldc + (size_t)j)
                                         : ((size_t)j * (size_t)ldc + (size_t)i);
                c[idx] = (beta == 0.0f) ? 0.0f : (beta * c[idx]);
            }
        }
        return 0;
    }
    const bool a_row = (c_row == (trans_a == OZAKI_CPU_NO_TRANS));
    const bool b_row = (c_row == (trans_b == OZAKI_CPU_NO_TRANS));
    if (!a || !b || lda < (a_row ? k : m) || ldb < (b_row ? n : k)) return -1;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                const size_t ai = a_row ? ((size_t)i * (size_t)lda + (size_t)p)
                                        : ((size_t)p * (size_t)lda + (size_t)i);
                const size_t bi = b_row ? ((size_t)p * (size_t)ldb + (size_t)j)
                                        : ((size_t)j * (size_t)ldb + (size_t)p);
                acc = fmaf(a[ai], b[bi], acc);
            }
            const size_t ci = c_row ? ((size_t)i * (size_t)ldc + (size_t)j)
                                    : ((size_t)j * (size_t)ldc + (size_t)i);
            c[ci] = (beta == 0.0f) ? (alpha * acc)
                                   : ((beta == 1.0f) ? (alpha * acc + c[ci])
                                                     : (alpha * acc + beta * c[ci]));
        }
    }
    return 0;
}

int ozaki_cpu_sme_neon_sgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                             float alpha, const float *a, int lda,
                             const float *b, int ldb, float beta, float *c, int ldc)
{
    return ozaki_cpu_sme_neon_sgemm_ex(order, trans_a, trans_b, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc,
                                       OZAKI_SME_EXEC_DEFAULT);
}

int ozaki_sme_run_team(int max_threads, ozaki_sme_team_fn fn, void *ctx)
{
    (void)max_threads; (void)fn; (void)ctx;
    return -1;
}

#ifdef OZAKI_PHASE56_ABLATIONS
uint64_t ozaki_sme_neon_bench_tiles(void)
{
    return 0;
}
#endif

#endif
