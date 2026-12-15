#ifndef OZAKI_ENABLE_TEST_HOOKS
#error "Solver test hooks require OZAKI_ENABLE_TEST_HOOKS"
#endif

#include "ozaki_metal_solver_internal.h"
#include "ozaki_solver_settings.h"
#include "ozaki_metal_solver_solve.h"
#include "ozaki_metal_krylov.h"
#include "ozaki_metal_scalar.h"

#include <algorithm>
#include <pthread.h>

thread_local PanelSettings *PanelSettings::current = nullptr;

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

TestCounts trtri_counts, panel_counts, zlu_counts, zchol_counts;
static int test_trtri_min = 0;
int test_split_min = 0;
std::atomic<int> test_splits{0};

void override_panel_policy(PanelPolicy &policy, const ResolvedSolverOptions &ro, Stage stage) {
    if (const auto *s = PanelSettings::current) {
        if (stage == Stage::Primary && ro.s <= 12) policy.fp32 = s->fp32.value_or(policy.fp32);
        if (stage != Stage::Fallback) policy.trtri = s->inverse.value_or(policy.trtri);
        if (s->condition) {
            // Do not import the much looser IR limit into a direct complex solve.
            policy.cond_limit = ro.complex && stage == Stage::Direct
                ? std::min(policy.cond_limit, *s->condition) : *s->condition;
        }
    }
    if (test_trtri_min > 0) {
        policy.min_trailing = test_trtri_min;
        if (!ro.complex) policy.min_panel = test_trtri_min <= 256 ? 32 : 128;
    }
}

} // namespace ozaki_metal_solver_detail

using namespace ozaki_metal_solver_detail;

template<class T>
static bool pcg_breakdown() {
    using Ops = ozaki::KrylovOps<T>;
    // The first PCG direction has positive curvature, the next one negative.
    // The first correction is smaller than one ULP of the current solution.
    const T big = Ops::from_real(0x1p60), one = Ops::from_real(1);
    T b[] = {one, one}, x[] = {big, big}, r[] = {one, one};
    int used = 0, products = 0, residuals = 0;
    auto solve = [](T *) { return 0; };
    auto matvec = [&](const T *p, T *q) {
        ++products;
        q[0] = Ops::scale(p[0], 2);
        q[1] = Ops::negate(p[1]);
        return 0;
    };
    auto residual = [&](const T *, T *) { ++residuals; return -1; };
    const double initial = Ops::error(2, 1, 2, x, b, r);
    double hpl = initial;
    bool ok = ozaki::krylov::refine<Ops, ozaki::krylov::Pcg>(
        2, 2, b, x, r, hpl, 3, 1e-6, used, solve, matvec, residual);
    return !ok && products == 2 && used == 1 && !residuals && hpl == initial &&
           !memcmp(x, &big, sizeof(T)) && !memcmp(x + 1, &big, sizeof(T)) && !memcmp(r, b, sizeof(r));
}

template<class T>
static bool hpl_extremes() {
    using Ops = ozaki::KrylovOps<T>;
    auto eta = [](double a, double x, double b, double r) {
        const T xx = Ops::from_real(x), bb = Ops::from_real(b), rr = Ops::from_real(r);
        return Ops::error(1, 1, a, &xx, &bb, &rr);
    };
    // Fraction reference for |b-3*x| / ((3*|x|+|b|)*2^-52), with one FMA.
    const double b = 1.4e308, x = b / 3;
    const double large = eta(3, x, b, std::fma(-3., x, b));
    return std::fabs(large - 0x1.48b89572574a1p-3) <= 0x1p-54 &&
           std::fabs(eta(DBL_MAX, 2, DBL_MAX, DBL_MAX) - 0x1.5555555555555p50) <= 0.25 &&
           eta(3, 0, DBL_TRUE_MIN, DBL_TRUE_MIN) == 0x1p52 &&
           eta(DBL_TRUE_MIN, 0.5, 0, DBL_TRUE_MIN) == 0x1p53 &&
           eta(1, 0, 0, 0) == 0 && std::isinf(eta(1, 0, 0, 1)) &&
           std::isinf(eta(1, 0, NAN, 1));
}

extern "C" int ozaki_solver_hpl_extremes_for_test(void) {
    return hpl_extremes<double>() && hpl_extremes<ozaki_complex64_t>();
}

extern "C" int ozaki_solver_pcg_breakdown_for_test(void) {
    return pcg_breakdown<double>() && pcg_breakdown<ozaki_complex64_t>();
}

extern "C" int ozaki_solver_barrier_for_test(void) {
    struct Trial {
        SolverTeamBarrier barrier;
        std::atomic<bool> started{false};
        int first = 0;
        int second = 0;
        bool worker_saw_second = false;
    } trial;
    trial.barrier.init(2);

    pthread_t worker;
    if (pthread_create(&worker, nullptr, [](void *opaque) -> void * {
        auto &t = *static_cast<Trial *>(opaque);
        int sense = 0;
        t.first = 1;
        t.started.store(true, std::memory_order_release);
        t.barrier.wait(sense);
        t.worker_saw_second = t.second == 2;
        t.barrier.wait(sense);
        return nullptr;
    }, &trial) != 0) return -1;

    while (!trial.started.load(std::memory_order_acquire)) sched_yield();
    usleep(20000); // Give the waiting worker time to enter the backoff path.
    int sense = 0;
    trial.second = 2;
    trial.barrier.wait(sense);
    const bool saw_first = trial.first == 1;
    trial.barrier.wait(sense);
    pthread_join(worker, nullptr);
    return saw_first && trial.worker_saw_second && sense == 0 ? 0 : -1;
}

extern "C" int ozaki_solver_real_residual_for_test(
    int is_sym_lower, int N, int nrhs, const double *A, int lda,
    const double *X, const double *B_orig, double *R) {
    std::vector<double> scratch;
    if (is_sym_lower) {
        return ir_compute_residual_sym_lower(N, nrhs, A, lda, X, B_orig, R, &scratch);
    }
    return ir_compute_residual_general(
        nullptr, N, nrhs, A, lda, X, B_orig, R,
        OZAKI_BACKEND_CPU_NEON, false, nullptr, &scratch);
}

/* Internal test hook (non-ABI): exercises exact chip-aware option resolution and
 * GPU eligibility policy for both pre-Apple10 and Apple10 targets. */
extern "C" int ozaki_solver_trailing_uses_gpu_for_test(
    int is_apple10,
    int N,
    int is_chol,
    const ozaki_solver_options_t *opts,
    int m, int n, int k,
    int is_syrk_half) {
    ResolvedSolverOptions ro = {};
    if (!resolve_options(is_apple10 != 0, N, is_chol != 0, opts, ro)) {
        return -1;
    }
    return ro.gpu(m, n, k, is_syrk_half != 0);
}

/* Smaller dimensions make guarded GPU updates reachable on a development machine. */
extern "C" void ozaki_solver_limits_for_test(int trtri, int split) {
    test_trtri_min = trtri;
    test_split_min = split;
    test_splits = 0;
}

extern "C" int ozaki_solver_split_count_for_test(void) {
    return test_splits;
}

/* Exercise the live lookahead routing policy for both chip classes. */
extern "C" int ozaki_solver_chol_lookahead_route_for_test(
    int is_apple10, int N, const ozaki_solver_options_t *opts, int jb, int m_rem) {
    ResolvedSolverOptions ro = {};
    if (!resolve_options(is_apple10 != 0, N, true, opts, ro)) {
        return -1;
    }
    const int p = std::min(m_rem, ro.nb);
    return static_cast<int>(ro.chol_route(p, m_rem - p, jb));
}

extern "C" void ozaki_solver_trtri_reset_stats_for_test(void) {
    trtri_counts.read(nullptr, nullptr, nullptr, true);
}

extern "C" void ozaki_solver_trtri_stats_for_test(
    uint64_t *attempted, uint64_t *accepted, uint64_t *rejected) {
    trtri_counts.read(attempted, accepted, rejected);
}

extern "C" void ozaki_solver_fp32_panel_reset_stats_for_test(void) {
    panel_counts.read(nullptr, nullptr, nullptr, true);
}

extern "C" void ozaki_solver_fp32_panel_stats_for_test(
    uint64_t *attempted, uint64_t *accepted, uint64_t *rejected) {
    panel_counts.read(attempted, accepted, rejected);
}
