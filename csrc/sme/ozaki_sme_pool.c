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
#include "ozaki_sme_pool.h"
#include "ozaki_sme_util.h"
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

enum {
    TIMING_PROBE_ITERS = 6000,
    TIMING_CROSS_TIER_ITERS = 12000,
    TIMING_DUEL_COLLIDE_PCT = 135,
    TIMING_SUPER_SPEED_PCT = 165,
    TIMING_OVERLAP_MAX_RETRIES = 5,
    TIMING_SUPER_LEAK_MAX_RETRIES = 3,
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

static inline uint64_t now_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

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

/* With a pool callback the submitting thread holds submission until all
 * workers return. An inline callback owns no such lock. */
static _Thread_local enum { TEAM_NONE, TEAM_INLINE, TEAM_POOL } team_scope;

static qos_class_t worker_qos(ozaki_resource_profile_t profile, int tier)
{
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) return QOS_CLASS_UTILITY;
    if (tier == 1) return QOS_CLASS_DEFAULT;
    return profile == OZAKI_RESOURCE_PROFILE_BALANCED ? QOS_CLASS_USER_INITIATED : QOS_CLASS_USER_INTERACTIVE;
}

static void *worker_main(void *opaque)
{
    gemm_worker_t *worker = opaque;
    sme_pool_t *pool = worker->pool;
    const int bucket = ((int)worker->queue < pool->tier0_workers) ? 0 : 1;
    qos_class_t qos = QOS_CLASS_UNSPECIFIED;
    size_t generation = 0;
    pthread_mutex_lock(&pool->mutex);
    for (;;) {
        while (generation == pool->generation[bucket] && !pool->stopping) {
            pthread_cond_wait(&pool->avail[bucket], &pool->mutex);
        }
        if (pool->stopping) break;
        generation = pool->generation[bucket];
        if ((int)worker->queue >= pool->dispatched) continue;
        const ozaki_resource_profile_t profile = pool->resource_profile;
        const gemm_stage_t stage = pool->stage;
        const bool inline_probe = pool->inline_timing_probe;
        const ozaki_sme_team_fn team_fn = pool->team_fn;
        void *team_ctx = pool->team_ctx;
        const int team_threads = pool->team_threads;
        pthread_mutex_unlock(&pool->mutex);

        const qos_class_t requested = worker_qos(profile, worker->tier_idx);
        if (qos != requested && pthread_set_qos_class_self_np(requested, 0) == 0) qos = requested;
        ozaki_cpu_task_profile = profile;
        if (stage == RUN_TEAM) {
            team_scope = TEAM_POOL;
            team_fn((int)worker->queue, team_threads, team_ctx);
            team_scope = TEAM_NONE;
        } else {
            if (inline_probe) run_timing_probe_worker(worker);
            sme_do_tiles(worker, false);
        }

        pthread_mutex_lock(&pool->mutex);
        /* The last worker also drains any tiles reserved for SME anchors.
         * No job or stage can change until pending reaches zero. */
        while (pool->pending == 1 && stage != RUN_TEAM && stage != PACK_INPUTS &&
               atomic_load_explicit(&pool->shared_queue.next, memory_order_acquire) <
                   pool->shared_queue.end) {
            pthread_mutex_unlock(&pool->mutex);
            sme_do_tiles(worker, true);
            pthread_mutex_lock(&pool->mutex);
        }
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

static pthread_mutex_t submission = PTHREAD_MUTEX_INITIALIZER;
static sme_pool_t *active_pool;
static bool cleanup_registered;
static atomic_bool shutting_down = false;
static atomic_int cached_svl = -1;

static int streaming_vector_bytes(void)
{
    if (!ozaki_cpu_in_owner_process() || atomic_load_explicit(&shutting_down, memory_order_relaxed)) {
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

/* An explicit thread split always selects fixed anchors. */
static cluster_mode_t requested_cluster_mode(void)
{
    if (requested_threads("OZAKI_SME_THREADS") >= 0 ||
        requested_threads("OZAKI_NEON_THREADS") >= 0) {
        return CLUSTER_STATIC;
    }
    const char *sched = getenv("OZAKI_SME_SCHEDULER");
    return sched && strcasecmp(sched, "static") == 0 ? CLUSTER_STATIC : CLUSTER_TIMING;
}

static bool has_super_perf_tiers(size_t *perf_out, size_t *secondary_out)
{
    const size_t perf = smaller(MAX_WORKERS, (size_t)sysctl_int("hw.perflevel0.physicalcpu"));
    const size_t secondary = smaller(MAX_WORKERS, (size_t)sysctl_int("hw.perflevel1.physicalcpu"));
    if (perf_out) *perf_out = perf;
    if (secondary_out) *secondary_out = secondary;
    return perf > 0 && secondary > 0 &&
        ozaki_cpu_perflevel_name_is("hw.perflevel0.name", "Super") &&
        ozaki_cpu_perflevel_name_is("hw.perflevel1.name", "Performance");
}

static size_t tier_clusters(size_t cpus, const char *cpusperl2_key, size_t fallback_per_cluster)
{
    if (cpus == 0) return 0;
    const int per_l2 = sysctl_int(cpusperl2_key);
    const size_t width = per_l2 > 0 ? (size_t)per_l2 : fallback_per_cluster;
    return width > 0 ? (cpus + width - 1) / width : 1;
}

static void default_config(int cpu_budget, int *sme_threads, int *neon_threads)
{
    size_t perf = 0, secondary = 0;
    const bool two_tier = has_super_perf_tiers(&perf, &secondary);
    const int online = sysctl_int("hw.activecpu");
    const size_t topology = perf + secondary;
    const size_t online_budget = online > 0 ? (size_t)online :
        (topology > 0 ? topology : DEFAULT_SME + DEFAULT_NEON);
    const size_t budget = smaller(
        smaller(MAX_WORKERS, online_budget), (size_t)cpu_budget);
    const int requested_sme = requested_threads("OZAKI_SME_THREADS");
    const int requested_neon = requested_threads("OZAKI_NEON_THREADS");
    size_t sme_default = perf > 0 ? smaller(DEFAULT_SME, perf) : DEFAULT_SME;
    size_t neon_default = two_tier ? secondary : DEFAULT_NEON;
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
        neon = smaller(requested_neon < 0 ? neon_default : (size_t)requested_neon, budget - sme);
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
        const ozaki_resource_profile_t profile = ozaki_cpu_current_profile();
        const int budget = ozaki_cpu_thread_budget_for_profile(profile);
        if (team_scope != TEAM_NONE) {
            default_config(budget, &sme, &neon);
        } else {
            pthread_mutex_lock(&submission);
            if (active_pool && active_pool->resource_profile == profile &&
                active_pool->budget == budget) {
                sme = active_pool->sme_threads;
                neon = active_pool->neon_threads;
            } else {
                default_config(budget, &sme, &neon);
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
    if (!ozaki_cpu_in_owner_process()) return "uninit";
    const bool in_worker = team_scope == TEAM_POOL;
    if (!in_worker) pthread_mutex_lock(&submission);
    const char *name = "uninit";
    if (active_pool) {
        if (active_pool->cluster_mode == CLUSTER_TIMING) {
            name = pool_timing_in_fallback(active_pool) ? "timing_fallback" : "timing";
        } else {
            name = "static";
        }
    }
    if (!in_worker) pthread_mutex_unlock(&submission);
    return name;
}

static void destroy_pool(sme_pool_t *pool)
{
    if (!pool) return;
    pthread_mutex_lock(&pool->mutex);
    pool->stopping = true;
    pthread_cond_broadcast(&pool->avail[0]);
    pthread_cond_broadcast(&pool->avail[1]);
    pthread_mutex_unlock(&pool->mutex);
    for (int i = 0; i < pool->capacity; ++i) {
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
    if (!ozaki_cpu_in_owner_process()) return;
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

/* Submission owns the pool between jobs. Rebind only the active prefix,
 * keeping both the worker threads and their scratch across profile changes. */
static void configure_pool(sme_pool_t *pool, int sme, int neon,
                           ozaki_resource_profile_t profile, int budget)
{
    const size_t total = (size_t)(sme + neon);
    pool->budget = budget;
    pool->worker_count = sme + neon;
    pool->sme_threads = sme;
    pool->neon_threads = neon;
    pool->resource_profile = profile;
    pool->cluster_mode = requested_cluster_mode();
    pool->num_tiers = 0;
    memset(pool->tiers, 0, sizeof(pool->tiers));
    size_t perf = 0, secondary = 0;
    const bool two_tier = has_super_perf_tiers(&perf, &secondary);
    if (pool->cluster_mode == CLUSTER_TIMING) {
        if (two_tier) {
            const size_t t0_count = smaller(perf, total);
            const size_t t1_count = total - t0_count;
            if (t0_count > 0) {
                const size_t sc = smaller(t0_count, tier_clusters(perf, "hw.perflevel0.cpusperl2", perf));
                pool->tiers[pool->num_tiers].start = 0;
                pool->tiers[pool->num_tiers].count = (int)t0_count;
                pool->tiers[pool->num_tiers].target_clusters = sc > 0 ? (int)sc : 1;
                ++pool->num_tiers;
            }
            if (t1_count > 0) {
                const size_t pc = smaller(t1_count, tier_clusters(secondary, "hw.perflevel1.cpusperl2", 6));
                pool->tiers[pool->num_tiers].start = (int)t0_count;
                pool->tiers[pool->num_tiers].count = (int)t1_count;
                pool->tiers[pool->num_tiers].target_clusters = pc > 0 ? (int)pc : 1;
                ++pool->num_tiers;
            }
        } else {
            const size_t tc = smaller(total, sme > 0 ? (size_t)sme : 1);
            pool->tiers[0].start = 0;
            pool->tiers[0].count = (int)total;
            pool->tiers[0].target_clusters = tc > 0 ? (int)tc : 1;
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
    }

    pool->timing_election_done = !has_multi_cluster_tier(pool);
    pool->timing_startup_timeout = false;
    pool->timing_active_ns = pool->timing_last_verify_ns = pool->last_job_end_ns = 0;
    pool->timing_solo_probe_ns = 0;
    pool->pending_probe = TIMING_ACTION_NONE;
    for (int i = 0; i < pool->worker_count; ++i) {
        gemm_worker_t *worker = &pool->workers[i];
        worker->use_sme = i < sme;
        worker->tier_idx = -1;
        if (pool->num_tiers) {
            worker->tier_idx = i >= pool->tiers[0].count;
            const timing_tier_t *tier = &pool->tiers[worker->tier_idx];
            bool anchor = false;
            for (int a = 0; a < tier->n_anchors; ++a) anchor |= tier->anchors[a] == i;
            atomic_store_explicit(&worker->timing_use_sme, anchor, memory_order_relaxed);
        }
    }
}

static sme_pool_t *create_pool(int sme, int neon, ozaki_resource_profile_t profile, int budget)
{
    const int total = sme + neon;
    const size_t bytes = sizeof(sme_pool_t) + (size_t)total * sizeof(gemm_worker_t);
    void *storage = NULL;
    if (posix_memalign(&storage, _Alignof(sme_pool_t), bytes) != 0 || !storage) return NULL;
    sme_pool_t *pool = storage;
    memset(pool, 0, bytes);
    atomic_init(&pool->shared_queue.next, 0);
    for (int i = 0; i < total; ++i) atomic_init(&pool->workers[i].timing_use_sme, false);
    configure_pool(pool, sme, neon, profile, budget);
    pool->tier0_workers = pool->num_tiers ? pool->tiers[0].count : total;

    if (pthread_mutex_init(&pool->mutex, NULL) != 0) goto fail_pool;
    if (pthread_cond_init(&pool->avail[0], NULL) != 0) goto fail_mutex;
    if (pthread_cond_init(&pool->avail[1], NULL) != 0) goto fail_avail0;
    if (pthread_cond_init(&pool->finished, NULL) != 0) goto fail_avail1;

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) goto fail_finished;
    for (int i = 0; i < total; ++i) {
        gemm_worker_t *worker = &pool->workers[i];
        (void)pthread_attr_set_qos_class_np(&attr, worker_qos(profile, worker->tier_idx), 0);
        worker->pool = pool;
        worker->queue = i;
        atomic_init(&worker->probe_cmd_seq, 0);
        void *scratch = NULL;
        if (posix_memalign(&scratch, 64, sizeof(tile_scratch_t)) != 0) break;
        worker->scratch = scratch;
        if (pthread_create(&worker->thread, &attr, worker_main, worker) != 0) {
            free(scratch);
            break;
        }
        ++pool->capacity;
    }
    pthread_attr_destroy(&attr);
    if (pool->capacity == total) return pool;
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
    const ozaki_resource_profile_t profile = ozaki_cpu_current_profile();
    const int budget = ozaki_cpu_thread_budget_for_profile(profile);
    if (active_pool && active_pool->resource_profile == profile && active_pool->budget == budget)
        return active_pool;
    if (atomic_load_explicit(&shutting_down, memory_order_relaxed)) return NULL;
    if (!cleanup_registered) cleanup_registered = atexit(cleanup_pool) == 0;
    if (!cleanup_registered) return NULL;

    int sme, neon;
    default_config(budget, &sme, &neon);
    if (active_pool && sme + neon <= active_pool->capacity) {
        pthread_mutex_lock(&active_pool->mutex);
        configure_pool(active_pool, sme, neon, profile, budget);
        pthread_mutex_unlock(&active_pool->mutex);
    } else {
        destroy_pool(active_pool);
        active_pool = create_pool(sme, neon, profile, budget);
    }
    return active_pool;
}

static void dispatch_workers(sme_pool_t *pool, int active_count)
{
    pool->dispatched = pool->pending = active_count;
    ++pool->generation[0];
    pthread_cond_broadcast(&pool->avail[0]);
    if (active_count > pool->tier0_workers) {
        ++pool->generation[1];
        pthread_cond_broadcast(&pool->avail[1]);
    }
    while (pool->pending != 0) pthread_cond_wait(&pool->finished, &pool->mutex);
}

void sme_run_stage(sme_pool_t *pool, size_t tasks, gemm_stage_t stage)
{
    const bool fp32 = pool->job->fp32;
    const bool timing = pool->cluster_mode == CLUSTER_TIMING;
    const size_t cap = fp32 ? SGEMM_NEON_TAIL_RESERVE : NEON_TAIL_RESERVE;
    const size_t per_sme = fp32 ? (timing ? 14 : 10) : (timing ? 5 : 4);
    const size_t reserve = smaller(cap, (size_t)pool->sme_threads * per_sme);
    atomic_store_explicit(&pool->shared_queue.next, 0, memory_order_relaxed);
    pool->shared_queue.end = tasks;
    pool->tail_reserve = stage == PACK_INPUTS ? 0 : smaller(reserve, tasks / 8);
    pool->stage = stage;

    /* Run at most one probe, immediately before the first compute stage. */
    const timing_action_t action = pool->pending_probe;
    if (stage != PACK_INPUTS && action != TIMING_ACTION_NONE) {
        const bool deep = action == TIMING_ACTION_VERIFY_DEEP_IDLE;
        prepare_timing_probe_locked(pool, action == TIMING_ACTION_FULL_ELECTION,
                                    action == TIMING_ACTION_VERIFY_IDLE || deep, deep);
        pool->pending_probe = TIMING_ACTION_NONE;
        pool->inline_timing_probe = true;
    }
    dispatch_workers(pool, pool->worker_count);
    pool->inline_timing_probe = false;
}

static void run_locked(sme_pool_t *pool, gemm_job_t *job)
{
    const bool tiny = job->exec_mode == OZAKI_SME_EXEC_DEFAULT &&
        job->tile_rows * job->tile_cols <= 8 &&
        job->work_ops <= (job->fp32 ? 16u : 8u) * 1024u * 1024u;
    const bool timing = !tiny && pool->cluster_mode == CLUSTER_TIMING &&
                        job->exec_mode != OZAKI_SME_EXEC_NEON;
    uint64_t start = 0;
    pool->job = job;
    if (timing && job->work_ops >= TIMING_PROBE_MIN_OPS) {
        const uint64_t now = now_uptime_ns();
        const timing_action_t action = decide_timing_action(pool, now);
        if (action == TIMING_ACTION_DEFER_WARMUP) start = now;
        else pool->pending_probe = action;
    }

    sme_run_job(pool, job, tiny);
    pool->job = NULL;

    if (timing) {
        const uint64_t end = now_uptime_ns();
        pool->last_job_end_ns = end;
        if (start && !pool->timing_election_done && end >= start) {
            pool->timing_active_ns += end - start;
        }
    }
}

int sme_submit(gemm_job_t *job)
{
    if (team_scope == TEAM_POOL) return -1;
    int previous;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous);
    pthread_mutex_lock(&submission);
    sme_pool_t *pool = ensure_pool_locked();
    if (pool) {
        pthread_mutex_lock(&pool->mutex);
        run_locked(pool, job);
        pthread_mutex_unlock(&pool->mutex);
    }
    const int result = pool ? 0 : -1;
    pthread_mutex_unlock(&submission);
    pthread_setcancelstate(previous, NULL);
    return result;
}

int sme_neon_active_cpus(void)
{
    return ozaki_cpu_in_owner_process() ? sysctl_int("hw.activecpu") : -1;
}

int ozaki_sme_run_team(int max_threads, ozaki_sme_team_fn fn, void *ctx)
{
    if (!fn || max_threads <= 0 || team_scope != TEAM_NONE || !ozaki_cpu_sme_neon_available()) return -1;
    max_threads = ozaki_cpu_limit_threads(max_threads);
    if (max_threads == 1) {
        team_scope = TEAM_INLINE;
        fn(0, 1, ctx);
        team_scope = TEAM_NONE;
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

int ozaki_sme_run_team(int max_threads, ozaki_sme_team_fn fn, void *ctx)
{
    (void)max_threads; (void)fn; (void)ctx;
    return -1;
}

#endif
