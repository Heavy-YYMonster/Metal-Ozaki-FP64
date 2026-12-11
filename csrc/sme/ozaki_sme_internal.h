#ifndef OZAKI_SME_INTERNAL_H
#define OZAKI_SME_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    OZAKI_SME_MAX_CLUSTERS = 16
};

/* Execution mode for SME/NEON DGEMM & SYRK (supports Wave 2 hybrid GPU+CPU trailing). */
typedef enum {
    OZAKI_SME_EXEC_DEFAULT = 0, /* Full SME+NEON pool */
    OZAKI_SME_EXEC_SME3    = 1, /* Low-power SME-only (active cluster SME anchors only, <=3 on M5 Pro) */
    OZAKI_SME_EXEC_NEON    = 2  /* NEON-only (all workers run hand-tuned .S NEON microkernels, 0 SME) */
} ozaki_sme_exec_mode_t;

/* Validate raw Darwin TPIDR_EL0 samples (cpu = v & 0xfff, cluster = (v >> 12) & 0xff).
 * Pure C helper so non-SME hosts and unit tests can verify fallback guards directly. */
bool ozaki_sme_validate_cluster_samples(const uint64_t *samples, size_t count,
                                        size_t cpu_budget, int *out_clusters);

/* Pure C timing-probe overlap validators (unit-testable on non-SME hosts too). */
bool ozaki_sme_probe_round_overlap_ok(const uint64_t *starts, const uint64_t *ends,
                                      uint64_t mask, int worker_count);
bool ozaki_sme_probe_cross_tier_overlap_ok(const uint64_t *starts, const uint64_t *ends,
                                           int w0, int w1);

/* Internal execution-mode-aware SME/NEON DGEMM & SYRK entry points. */
int ozaki_cpu_sme_neon_dgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                double alpha, const double *a, int lda,
                                const double *b, int ldb, double beta, double *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode);

/* Native IEEE-754 FP32 SME+NEON SGEMM (shared by real & complex FP32 panels).
 * On Apple Silicon with SME (M5 Pro), uses 3-cluster FP32 SME (32x32 4-tile
 * FMOPA) + remaining NEON cores via the persistent CLUSTER_TIMING pool.
 * On non-SME Apple Silicon (e.g. M2), cleanly executes via hand-tuned FP32 NEON. */
int ozaki_cpu_sme_neon_sgemm(
    int order, int trans_a, int trans_b, int m, int n, int k,
    float alpha, const float *a, int lda,
    const float *b, int ldb, float beta, float *c, int ldc);

int ozaki_cpu_sme_neon_sgemm_ex(
    int order, int trans_a, int trans_b, int m, int n, int k,
    float alpha, const float *a, int lda,
    const float *b, int ldb, float beta, float *c, int ldc,
    ozaki_sme_exec_mode_t exec_mode);

/* Power-of-2 scaled guarded FP32 panel LU (ColMajor):
 * - Returns 0 on success (A and ipiv updated with scale-invariant L and unscaled U).
 * - Returns >0 on guard rejection (non-finite, all-zero, exp_max - exp_min_nz > 96,
 *   |piv| outside [1e-24f, 1e24f], or non-finite output), leaving A and ipiv untouched.
 * - Returns <0 on invalid arguments. */
int ozaki_sme_neon_dgetrf_panel_fp32_guarded(
    int m, int n, double *A, int lda, int *ipiv);

/* Power-of-2 (even-exponent) scaled guarded FP32 Cholesky lower panel (ColMajor):
 * - Strictly reads/writes lower triangle only; preserves strict upper triangle bit-exact.
 * - Returns 0 on success, >0 on guard rejection (leaving A untouched), <0 on invalid args. */
int ozaki_sme_neon_dpotrf_panel_fp32_guarded(
    int n, double *A, int lda);

int ozaki_sme_neon_syrk_lower_ex(int n, int k, double alpha, const double *A, int lda,
                                 double beta, double *C, int ldc,
                                 ozaki_sme_exec_mode_t exec_mode);

/* Out-of-place blocked/recursive lower-triangular inversion: W = L^{-1} (ColMajor).
 * - L is strictly read-only; inactive upper entries (i<=j for unit, i<j for nonunit)
 *   are NEVER read (safe with upper U11 values or NaN canaries).
 * - Strict upper triangle of W (i < j) is explicitly zeroed so W is GPU-DGEMM-ready.
 * - lower_nonunit verifies every diagonal entry is finite and strictly > 0 before inverting.
 * - Returns 0 on success, >0 on singular/non-SPD/non-finite rejection, <0 on invalid args. */
int ozaki_sme_neon_dtrtri_lower_unit(int n, const double *L, int ldL, double *W, int ldW);
int ozaki_sme_neon_dtrtri_lower_nonunit(int n, const double *L, int ldL, double *W, int ldW);

/* Guarded lower-triangular inversion with exact scale-invariant infinity-norm check:
 * computes ||L||_inf and ||W||_inf; rejects (returns >0) if any active entry of L or W
 * is non-finite, if any non-unit diagonal <= 0, or if !(||L||_inf * ||W||_inf <= cond_limit).
 * out_cond_est (optional) receives the computed ||L||_inf * ||W||_inf (or INFINITY on reject). */
int ozaki_sme_neon_dtrtri_lower_guarded(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW,
    double cond_limit, double *out_cond_est);

/* Run a barrier-capable parallel task on the persistent SME pool's worker threads
 * (workers [0..nthreads-1], where [0..tier0-1] are Super USER_INTERACTIVE cores on M5 Pro).
 * Avoids GCD <-> pthread pool contention and guarantees all nthreads are distinct OS threads.
 * Returns 0 on success, -1 if unavailable or pool cannot be initialized. */
typedef void (*ozaki_sme_team_fn)(int tid, int nthreads, void *ctx);
int ozaki_sme_run_team(int max_threads, ozaki_sme_team_fn fn, void *ctx);

/* Returns the active scheduler name ("timing", "timing_fallback", "sticky", "per-tile",
 * "static_qos", "static", or "uninit"). */
const char *ozaki_sme_neon_scheduler_name(void);

#if defined(__APPLE__) && defined(__aarch64__)
void ozaki_neon_f64_5x8(size_t kc, const double *a, const double *b,
                        double *acc, size_t acc_ld, int continuation);
void ozaki_neon_f64_6x8(size_t kc, const double *a, const double *b,
                        double *acc, size_t acc_ld, int continuation);
void ozaki_neon_f64_4x8(size_t kc, const double *a, const double *b,
                        double *acc, size_t acc_ld, int continuation);

void ozaki_neon_f32_5x16(size_t kc, const float *a, const float *b,
                         float *acc, size_t acc_ld, int continuation);
void ozaki_neon_f32_4x16(size_t kc, const float *a, const float *b,
                         float *acc, size_t acc_ld, int continuation);
void ozaki_neon_f32_8x8(size_t kc, const float *a, const float *b,
                        float *acc, size_t acc_ld, int continuation);

size_t ozaki_sme_f64_svl(void);
void ozaki_sme_f64_probe_spin(size_t iters);
void ozaki_sme_f64_macro(size_t kc, const double *pack_a, const double *pack_b,
                         double *accumulator, size_t a_groups, size_t b_groups,
                         size_t acc_ld, int continuation);

void ozaki_sme_f64_colmajor(size_t kc, const double *pack_a, const double *pack_b,
                            double *c, size_t a_groups, size_t b_groups,
                            size_t ldc, int beta_mode, double alpha, double beta);

void ozaki_sme_f64_rowmajor(size_t kc, const double *pack_a, const double *pack_b,
                            double *c, size_t a_groups, size_t b_groups,
                            size_t ldc, int beta_mode, double alpha, double beta);

void ozaki_sme_f32_macro(size_t kc, const float *pack_a, const float *pack_b,
                         float *accumulator, size_t a_groups, size_t b_groups,
                         size_t acc_ld, int continuation);

void ozaki_sme_f32_colmajor(size_t kc, const float *pack_a, const float *pack_b,
                            float *c, size_t a_groups, size_t b_groups,
                            size_t ldc, int beta_mode, float alpha, float beta);

void ozaki_sme_f32_rowmajor(size_t kc, const float *pack_a, const float *pack_b,
                            float *c, size_t a_groups, size_t b_groups,
                            size_t ldc, int beta_mode, float alpha, float beta);

#ifdef OZAKI_SME_ABI_TEST
int ozaki_neon_f64_test_5x8_abi(size_t kc, const double *a, const double *b,
                                double *acc, size_t acc_ld, int continuation);
int ozaki_neon_f64_test_6x8_abi(size_t kc, const double *a, const double *b,
                                double *acc, size_t acc_ld, int continuation);
int ozaki_neon_f64_test_4x8_abi(size_t kc, const double *a, const double *b,
                                double *acc, size_t acc_ld, int continuation);
int ozaki_neon_f32_test_5x16_abi(size_t kc, const float *a, const float *b,
                                 float *acc, size_t acc_ld, int continuation);
int ozaki_neon_f32_test_4x16_abi(size_t kc, const float *a, const float *b,
                                 float *acc, size_t acc_ld, int continuation);
int ozaki_neon_f32_test_8x8_abi(size_t kc, const float *a, const float *b,
                                float *acc, size_t acc_ld, int continuation);
int ozaki_sme_f64_test_probe_spin_abi(size_t iters);
int ozaki_sme_f64_test_macro_abi(size_t kc, const double *pack_a, const double *pack_b,
                                 double *accumulator, size_t a_groups, size_t b_groups,
                                 size_t acc_ld, int continuation);
int ozaki_sme_f64_test_colmajor_abi(size_t kc, const double *pack_a, const double *pack_b,
                                    double *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, double alpha, double beta);
int ozaki_sme_f64_test_rowmajor_abi(size_t kc, const double *pack_a, const double *pack_b,
                                    double *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, double alpha, double beta);
int ozaki_sme_f32_test_macro_abi(size_t kc, const float *pack_a, const float *pack_b,
                                 float *accumulator, size_t a_groups, size_t b_groups,
                                 size_t acc_ld, int continuation);
int ozaki_sme_f32_test_colmajor_abi(size_t kc, const float *pack_a, const float *pack_b,
                                    float *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, float alpha, float beta);
int ozaki_sme_f32_test_rowmajor_abi(size_t kc, const float *pack_a, const float *pack_b,
                                    float *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, float alpha, float beta);
#endif
#endif

#ifdef OZAKI_PHASE56_ABLATIONS
/* Count completed 16x16 SME microkernel calls, including K-panel continuations. */
uint64_t ozaki_sme_neon_bench_tiles(void);
#endif

#ifdef __cplusplus
}
#endif

#endif