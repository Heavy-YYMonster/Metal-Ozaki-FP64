#ifndef OZAKI_METAL_SOLVER_INTERNAL_H
#define OZAKI_METAL_SOLVER_INTERNAL_H

#include "ozaki_solver.h"
#include "ozaki_zsolver.h"
#include "ozaki_metal_scalar.h"
#include <atomic>

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

using Complex = ozaki_complex64_t;

template<class T> struct SolverTraits : ozaki::ScalarTraits<T> {
    static constexpr bool real = std::is_same_v<T, double>;
    using Options = std::conditional_t<real, ozaki_solver_options_t, ozaki_zsolver_options_t>;
    using Profile = std::conditional_t<real, ozaki_solver_profile_t, ozaki_zsolver_profile_t>;
    using Gemm = std::conditional_t<real, ozaki_metal_gemm_options_t, ozaki_metal_zgemm_options_t>;
    using GemmInfo = std::conditional_t<real, ozaki_metal_gemm_info_t, ozaki_metal_zgemm_info_t>;
    using Ir = std::conditional_t<real, ozaki_ir_options_t, ozaki_zir_options_t>;
    using IrInfo = std::conditional_t<real, ozaki_ir_info_t, ozaki_zir_info_t>;
    static constexpr int ir_moduli = real ? 10 : 8;
    static constexpr int full_moduli = real ? 16 : 18;
};

enum class Stage { Direct, Primary, Fallback };
enum class CholLookaheadRoute { Serial, MetalPP, CpuPP };

struct ResolvedSolverOptions {
    int nb, s, scale_mode, crt_mode;
    int panel_backend, trailing_backend, tile_swizzle_log2;
    int gpu_min_trailing, leaf;
    int zgemm_algo, imbalance_delta_bits;
    bool complex, apple10, adaptive_nb, lookahead, trailing_was_auto, gpu_min_is_default;

    bool metal() const { return trailing_backend == OZAKI_BACKEND_METAL; }
    bool fast() const { return scale_mode == OZAKI_SCALE_FAST && crt_mode == OZAKI_CRT_LIMB16; }
    int cpu_trailing() const { return metal() ? panel_backend : trailing_backend; }
    int step(bool chol, int total, int k, bool fp32 = false) const;
    bool gpu(int m, int n, int k, bool lower = false) const;
    CholLookaheadRoute chol_route(int p, int r, int jb) const;
};

template<class Options>
bool resolve_options(bool apple10, int n, bool chol, const Options *options, ResolvedSolverOptions &ro);

template<class T>
typename SolverTraits<T>::Gemm gemm_options(const ResolvedSolverOptions &ro);

struct PanelPolicy {
    bool fp32;
    bool trtri;
    double cond_limit;
    int min_trailing;
    int min_panel;
};

PanelPolicy panel_policy(const ResolvedSolverOptions &ro, bool chol, Stage stage);

bool solver_cpu_backend_available(int backend, bool need_lapack);
int resolve_solver_auto_panel_backend(int n = 0);

// External BLAS backends use the same native row-swap routine as NEON.
struct CpuPanel {
    decltype(&ozaki_cpu_neon_getrf_panel) getrf;
    decltype(&ozaki_cpu_neon_potrf_lower) potrf;
    decltype(&ozaki_cpu_neon_laswp) laswp;
    decltype(&ozaki_cpu_neon_trsm_left_lower_unit) lower_unit;
    decltype(&ozaki_cpu_neon_trsm_left_upper) upper;
    decltype(&ozaki_cpu_neon_trsm_right_lower_trans) right;
    decltype(&ozaki_cpu_neon_trsm_left_lower_notrans) lower;
    decltype(&ozaki_cpu_neon_trsm_left_lower_trans) lower_trans;
    decltype(&ozaki_cpu_neon_syrk_lower) syrk;
    decltype(&ozaki_cpu_neon_dgemm) gemm;
};

const CpuPanel &cpu(int backend);

template<class T>
int factor(ozaki_metal_ctx_t *ctx, bool chol, int m, int n, T *a, int lda, int *pivots,
           const typename SolverTraits<T>::Options *options, int *info,
           typename SolverTraits<T>::Profile *profile, Stage stage = Stage::Direct,
           bool known_finite = false, bool diag_finite = true, bool *used_fp32 = nullptr);

#ifdef OZAKI_ENABLE_TEST_HOOKS
struct TestCounts {
    std::atomic<uint64_t> attempted{0}, accepted{0}, rejected{0};
    void record(int rc) {
        ++attempted;
        if (rc == 0) ++accepted;
        if (rc > 0) ++rejected;
    }
    void read(uint64_t *attempt, uint64_t *accept, uint64_t *reject, bool reset = false) {
        if (attempt) *attempt = attempted;
        if (accept) *accept = accepted;
        if (reject) *reject = rejected;
        if (reset) {
            attempted = 0;
            accepted = 0;
            rejected = 0;
        }
    }
};

extern TestCounts trtri_counts, panel_counts, zlu_counts, zchol_counts;
extern int test_split_min;
void override_panel_policy(PanelPolicy &policy, const ResolvedSolverOptions &ro, Stage stage);
extern std::atomic<int> test_splits;
#endif

} // namespace ozaki_metal_solver_detail

#endif
