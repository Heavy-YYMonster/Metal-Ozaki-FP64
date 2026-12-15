#ifndef OZAKI_METAL_SOLVER_WORKSPACE_H
#define OZAKI_METAL_SOLVER_WORKSPACE_H

#include "ozaki_metal_factor_matrix.h"
#include "ozaki_metal_solver_internal.h"
#include "ozaki_metal_zgemm_internal.h"
#include "../sme/ozaki_sme_internal.h"

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

struct ZIrWorkArenaCache {
    std::mutex mu;
    void *cached_ptr = nullptr;
    size_t cached_bytes = 0;
    uint64_t generation = 0;

    ~ZIrWorkArenaCache();

    void trim();

    void *acquire(size_t need_bytes, size_t &out_cap, uint64_t &out_generation);

    void release(void *p, size_t cap, uint64_t lease_generation);
};

extern ZIrWorkArenaCache g_zir_work_cache;

using View = ozaki_metal_buf_view;
using ozaki::solver::FactorMatrix;

inline double elapsed(uint64_t start) {
    return ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - start);
}

inline double overlap(uint64_t begin_a, uint64_t end_a, uint64_t begin_b, uint64_t end_b) {
    const auto start = std::max(begin_a, begin_b);
    const auto end = std::min(end_a, end_b);
    return end > start ? ozaki_mtl_ns_to_ms(end - start) : 0.0;
}

template<class T>
struct AsyncJob {
    using Job = std::conditional_t<SolverTraits<T>::real, ozaki_metal_async_job, ozaki_metal_zgemm_async_job>;
    Job *job = nullptr;

    AsyncJob() = default;
    AsyncJob(const AsyncJob &) = delete;
    AsyncJob &operator=(const AsyncJob &) = delete;
    ~AsyncJob() { (void)wait(); }

    int wait(typename SolverTraits<T>::GemmInfo *info = nullptr, bool *nonfinite = nullptr) {
        if (nonfinite) *nonfinite = false;
        if (!job) return 0;
        auto *current = std::exchange(job, nullptr);
        if constexpr (SolverTraits<T>::real)
            return ozaki_metal_async_gemm_wait_ex(current, info, nonfinite);
        else
            return ozaki_metal_zgemm_async_wait_ex(current, info, nonfinite);
    }
};

// Real TRTRI packs W and its right-hand sides into a single page-aligned buffer.

inline int trtri_w_ld(int jb) {
    int ld = (jb + 15) & ~15;
    if (ld < jb) ld = jb;
    if ((ld & 127) == 0) ld += 16;
    return ld;
}

struct TrtriScratch {
    id<MTLBuffer> buf = nil;
    void *mem = nullptr;
    size_t cap_bytes = 0;
    size_t w_offset = 0;
    size_t tmp_offset = 0;

    TrtriScratch() = default;
    TrtriScratch(const TrtriScratch &) = delete;
    TrtriScratch &operator=(const TrtriScratch &) = delete;

    ~TrtriScratch();

    double *w_ptr() const {
        return reinterpret_cast<double *>(static_cast<uint8_t *>(mem) + w_offset);
    }

    double *tmp_ptr() const {
        return reinterpret_cast<double *>(static_cast<uint8_t *>(mem) + tmp_offset);
    }

    bool has_capacity(size_t w_elems, size_t tmp_elems) const;

    bool ensure(id<MTLDevice> dev, size_t w_elems, size_t tmp_elems, size_t min_cap_bytes = 0);
};

// Complex LU uses two inverse slots so the next CPU panel may prepare W
// while the GPU reads its predecessor's transpose.
struct InverseSlot {
    id<MTLBuffer> buf = nil;
    int ld = 0;
    size_t offset = 0;

    View view() const { return {buf, offset, ld}; }
    bool ensure(id<MTLDevice> dev, int jb);
    int invert(int jb, const Complex *a, int lda, bool chol, double limit) const;
};

struct ZTrtriScratch {
    InverseSlot slots[2];
    id<MTLBuffer> tmp = nil;

    bool ensure_tmp(id<MTLDevice> dev, int ld, int cols);
    bool ensure(id<MTLDevice> dev, int slot, int jb, int tmp_ld, int tmp_cols) {
        return slots[slot].ensure(dev, jb) && ensure_tmp(dev, tmp_ld, tmp_cols);
    }
    Complex *data() const { return static_cast<Complex *>(tmp.contents); }
};

template<class T>
bool finite_matrix(int rows, int cols, const T *a, size_t ld, bool *chol_diag_finite = nullptr);

template<class T>
void copy_columns(int rows, int cols, const T *src, size_t lds, T *dst, size_t ldd);

void pivot_copy(int rows, int cols, int k, double *a, size_t lda, const int *ipiv, double *dst, size_t ldd);

template<class T>
struct Factor {
    using Traits = SolverTraits<T>;
    static constexpr bool real = Traits::real;
    using Lease = std::conditional_t<real, OzakiMetalL21Lease, OzakiMetalZL21Lease>;
    using GemmInfo = typename Traits::GemmInfo;

    ozaki_metal_ctx_t *ctx;
    int m, n;
    int *ipiv;
    const ResolvedSolverOptions &ro;
    const PanelPolicy policy;
    typename Traits::Profile &prof;
    T *a;
    int ld;
    id<MTLBuffer> buf;
    id<MTLDevice> dev;
    OzakiAsyncWorker *worker;
    bool known_finite;
    std::atomic<bool> used_fp32{false};
    const typename Traits::Gemm gemm = gemm_options<T>(ro);
    typename Traits::Gemm inverse_gemm = gemm;
    std::conditional_t<real, TrtriScratch, ZTrtriScratch> scratch{};

    T *at(int i, int j) const { return a + size_t(j) * ld + i; }
    View view(int i, int j) const { return {buf, (size_t(j) * ld + i) * sizeof(T), ld}; }
    int lu();
    int cholesky();


    template<class Guarded>
    int guarded_panel(bool chol, Guarded run) {
        const int rc = run();
#ifdef OZAKI_ENABLE_TEST_HOOKS
        (real ? panel_counts : (chol ? zchol_counts : zlu_counts)).record(rc);
#else
        (void)chol;
#endif
        if (!rc) used_fp32.store(true, std::memory_order_relaxed);
        // A rejected panel is untouched. The complex implementation reports
        // infrastructure errors separately from numerical rejection.
        return real && rc < 0 ? 1 : rc;
    }

    int invert_real(int width, bool unit, const double *src, double *w, int ldw) const {
        double cond;
        int rc = ozaki_sme_neon_dtrtri_lower_guarded(width, unit, src, ld, w, ldw,
                                                      policy.cond_limit, &cond);
#ifdef OZAKI_ENABLE_TEST_HOOKS
        trtri_counts.record(rc);
#endif
        return rc;
    }

    int cpu_update(int rows, int cols, int width, const T *left, const T *right, T *dst,
                   int trans = OZAKI_NO_TRANS) const {
        if constexpr (real)
            return cpu(ro.cpu_trailing()).gemm(OZAKI_CPU_COL_MAJOR, OZAKI_NO_TRANS, trans,
                    rows, cols, width, -1, left, ld, right, ld, 1, dst, ld);
        else
            return ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans,
                    rows, cols, width, {-1, 0}, left, ld, right, ld, {1, 0}, dst, ld);
    }

    int update_strip(Lease &lease, int trans, int rows, int cols, int width,
                     View left, View right, View dst, bool reuse, GemmInfo &info, bool &nonfinite) const {
        if constexpr (real)
            return lease.update_strip(static_cast<ozaki_transpose_t>(trans), rows, cols, width,
                                      left, right, dst, &gemm, reuse, known_finite, &nonfinite);
        else
            return lease.update_strip(trans, rows, cols, width, left, right, dst,
                                      &gemm, &info, reuse, known_finite, &nonfinite);
    }

    void count_gpu(uint64_t start, bool nonfinite, const GemmInfo &info, uint64_t end = ozaki_mtl_now_ns()) {
        prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(end - start);
        ++prof.trailing_gpu_calls;
        if (nonfinite) known_finite = false;
        if constexpr (!real) prof.fell_back_4m_calls += (info.fell_back_imbalance != 0);
    }
};

} // namespace ozaki_metal_solver_detail

#endif
