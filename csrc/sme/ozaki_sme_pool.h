#ifndef OZAKI_SME_POOL_H
#define OZAKI_SME_POOL_H

#include "ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"

#if defined(__APPLE__) && defined(__aarch64__)
#include <pthread.h>
#include <stdatomic.h>

/* Both precisions use the same queues and K slabs. The FP32/FP64 kernels
 * retain distinct row tiles, ready-queue reserves and skinny cutoffs. */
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
    MAX_WORKERS = 64,
    MAX_TIERS = 2,
    SHARED_B_BYTES = 64 * 1024 * 1024,
    SHARED_A_BYTES = 128 * 1024 * 1024,
    ROW_OUTER_MAX_TC = 8,
    ROW_OUTER_MIN_TR = 32,
    ROW_OUTER_MAX_K = 2048,
    COL_OUTER_MAX_TR = 16,
    COL_OUTER_MIN_TC = 18,
    SGEMM_TILE_M = 64,
    SGEMM_NEON_TAIL_RESERVE = 40,
    SGEMM_SME_MR = 32,
    SGEMM_SME_NR = 32,
    SGEMM_ROW_OUTER_MAX_TC = 16,
    SGEMM_ROW_OUTER_MIN_TR = 16,
};
_Static_assert(TILE_M % SME_MR == 0 && TILE_N % SME_NR == 0,
               "invalid output tile dimensions");
_Static_assert(SHARED_K_BLOCK % PANEL_K == 0,
               "shared K block must be a multiple of pack chunk PANEL_K");
_Static_assert(SGEMM_TILE_M % SGEMM_SME_MR == 0 && TILE_N % SGEMM_SME_NR == 0,
               "invalid FP32 output tile dimensions");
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
    size_t row, col;
} strides_t;

typedef struct {
    _Alignas(128) atomic_size_t next;
    size_t end;
} tile_queue_t;

typedef enum {
    CLUSTER_STATIC,
    CLUSTER_TIMING
} cluster_mode_t;

typedef enum {
    PACK_INPUTS,
    COMPUTE_C,
    COMPUTE_C_ROW_OUTER,
    COMPUTE_C_COL_OUTER,
    PIPELINED_GEMM,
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
    bool fp32;
    union {
        dgemm_matrix_t d;
        sgemm_matrix_t s;
    };
    size_t k;
    uint64_t work_ops;
    strides_t a, b;
    void *shared_a, *shared_b;
    a_slot_t *a_slots;
    b_slot_t *b_slots;
    size_t pack_a_tasks;
    size_t tile_rows, tile_cols, k_panels, k_block;
    size_t row_slab_start, slab_start, slab_cols, b_slot_count;
    ozaki_sme_exec_mode_t exec_mode;
    _Alignas(128) atomic_size_t a_pack_cursor;
    _Alignas(128) atomic_size_t b_pack_cursor;
} gemm_job_t;

typedef struct {
    double a[TILE_M * PANEL_K];
    double b[TILE_N * PANEL_K];
    double acc[TILE_M * TILE_N];
} tile_scratch_t;

_Static_assert(sizeof(((tile_scratch_t *)0)->b) >=
                   (size_t)ROW_OUTER_MAX_TC * TILE_M * TILE_N * sizeof(double),
               "scratch->b must hold ROW_OUTER_MAX_TC accumulator tiles");
_Static_assert(sizeof(((tile_scratch_t *)0)->a) >=
                   (size_t)SGEMM_TILE_M * PANEL_K * sizeof(float),
               "scratch->a must hold FP32 A tile panel");
_Static_assert(sizeof(((tile_scratch_t *)0)->b) >=
                   (size_t)TILE_N * PANEL_K * sizeof(float),
               "scratch->b must hold FP32 B tile panel");
_Static_assert(sizeof(((tile_scratch_t *)0)->b) >=
                   (size_t)SGEMM_ROW_OUTER_MAX_TC * SGEMM_TILE_M * TILE_N * sizeof(float),
               "scratch->b must hold SGEMM_ROW_OUTER_MAX_TC FP32 accumulator tiles");
_Static_assert(sizeof(((tile_scratch_t *)0)->acc) >=
                   (size_t)SGEMM_TILE_M * TILE_N * sizeof(float),
               "scratch->acc must hold FP32 accumulator tile");

typedef struct {
    int start;
    int count;
    int target_clusters;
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
    _Alignas(128) atomic_bool timing_use_sme;
    atomic_uint probe_cmd_seq;
} gemm_worker_t;

typedef enum {
    TIMING_ACTION_NONE = 0,
    TIMING_ACTION_DEFER_WARMUP,
    TIMING_ACTION_FULL_ELECTION,
    TIMING_ACTION_VERIFY_PERIODIC,
    TIMING_ACTION_VERIFY_IDLE,
    TIMING_ACTION_VERIFY_DEEP_IDLE
} timing_action_t;

struct sme_pool {
    int sme_threads, neon_threads;
    int capacity, tier0_workers; /* Live pthreads and their fixed wake buckets. */
    int budget, worker_count; /* Current profile cap and configured width. */
    int dispatched, pending; /* Participants in this stage only. */
    pthread_mutex_t mutex;
    pthread_cond_t avail[2], finished;
    bool stopping;
    size_t generation[2];
    ozaki_resource_profile_t resource_profile;
    cluster_mode_t cluster_mode;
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
    timing_action_t pending_probe;
    gemm_stage_t stage;
    gemm_job_t *job;
    ozaki_sme_team_fn team_fn;
    void *team_ctx;
    int team_threads;
    tile_queue_t shared_queue;
    size_t tail_reserve;
    void *shared_a, *shared_b;
    size_t shared_a_bytes, shared_b_bytes;
    void *a_slots, *b_slots;
    size_t a_slots_cap, b_slots_cap;
    gemm_worker_t workers[];
};

static inline size_t smaller(size_t a, size_t b)
{
    return a < b ? a : b;
}

/* Submission is serialized. Workers borrow the job until every active
 * thread has completed its stage and the submitter holds the mutex again. */
__attribute__((visibility("hidden"))) int sme_submit(gemm_job_t *job);
__attribute__((visibility("hidden"))) void sme_run_stage(sme_pool_t *, size_t, gemm_stage_t);
__attribute__((visibility("hidden"))) void sme_run_job(sme_pool_t *, gemm_job_t *, bool tiny);
__attribute__((visibility("hidden"))) void sme_do_tiles(gemm_worker_t *, bool drain);
__attribute__((visibility("hidden"))) int sme_neon_active_cpus(void);

#endif
#endif
