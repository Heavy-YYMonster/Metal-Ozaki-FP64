#ifndef OZAKI_METAL_SOLVER_SOLVE_H
#define OZAKI_METAL_SOLVER_SOLVE_H

#include "ozaki_solver.h"
#include "ozaki_metal_team_wait.h"
#include <sched.h>
#include <unistd.h>
#include <vector>

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

// Short backsolve barriers retain their spin, yield and sleep schedule.
struct SolverTeamSense {
    std::atomic<int> state{0};

    void reset() { state.store(0, std::memory_order_relaxed); }
    void release(int target) { state.store(target, std::memory_order_release); }

    void wait(int target) const {
        unsigned spins = 0;
        while (state.load(std::memory_order_acquire) != target) {
            if (spins < 4096u) {
                ++spins;
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#endif
            } else if (spins < 32768u) {
                ++spins;
                sched_yield();
            } else {
                usleep(50);
            }
        }
    }
};

using SolverTeamBarrier = OzakiTeamBarrier<SolverTeamSense>;

void neon_gemv_sub_col_block(
    int rows, int kb, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy);

void neon_gemv_col_accum_add_4col(
    int rows, int j0, int j1, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *y_loc, size_t ldy);

int dgetrs_impl(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb, int backend, bool legacy_auto);

int dpotrs_impl(
    int N, int nrhs, const double *L, int lda,
    double *B, int ldb, int backend, bool legacy_auto);

int ir_compute_residual_general(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda,
    const double *X, const double *B_orig, double *R,
    int cpu_backend, bool use_gpu_residual, const ozaki_metal_gemm_options_t *gpu_opts,
    std::vector<double> *y_partials_scratch = nullptr);

int ir_compute_residual_sym_lower(
    int N, int nrhs, const double *A, int lda,
    const double *X, const double *B_orig, double *R,
    std::vector<double> *y_partials_scratch = nullptr);

} // namespace ozaki_metal_solver_detail

#endif /* OZAKI_METAL_SOLVER_SOLVE_H */
