#include "ozaki_metal_krylov.h"
#include "ozaki_metal_scalar.h"
#include "ozaki_metal_solver_internal.h"
#include "ozaki_metal_solver_solve.h"
#include "ozaki_metal_solver_workspace.h"

#include <stdexcept>

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

ZIrWorkArenaCache::~ZIrWorkArenaCache() { std::free(cached_ptr); }

void ZIrWorkArenaCache::trim() {
    std::lock_guard<std::mutex> lk(mu);
    ++generation;
    std::free(cached_ptr);
    cached_ptr = nullptr;
    cached_bytes = 0;
}

void *ZIrWorkArenaCache::acquire(size_t need_bytes, size_t &out_cap, uint64_t &out_generation) {
    std::lock_guard<std::mutex> lk(mu);
    out_generation = generation;
    if (cached_ptr && cached_bytes >= need_bytes && cached_bytes / 2u <= need_bytes) {
        void *p = cached_ptr;
        out_cap = cached_bytes;
        cached_ptr = nullptr;
        cached_bytes = 0;
        return p;
    }
    return nullptr;
}

void ZIrWorkArenaCache::release(void *p, size_t cap, uint64_t lease_generation) {
    if (!p) return;
    static constexpr size_t kMaxCacheBytes = 5ULL * 1024ULL * 1024ULL * 1024ULL;
    if (cap > kMaxCacheBytes) {
        std::free(p);
        return;
    }
    void *to_free = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (lease_generation != generation) {
            to_free = p;
        } else if (!cached_ptr) {
            cached_ptr = p;
            cached_bytes = cap;
        } else if (cap > cached_bytes) {
            to_free = cached_ptr;
            cached_ptr = p;
            cached_bytes = cap;
        } else {
            to_free = p;
        }
    }
    if (to_free) std::free(to_free);
}

ZIrWorkArenaCache g_zir_work_cache;

template<class T>
struct IrWork {
    T *ptr = nullptr;
    bool cache = false;
    size_t capacity = 0;
    uint64_t generation = 0;

    IrWork() = default;
    IrWork(const IrWork &) = delete;
    IrWork &operator=(const IrWork &) = delete;
    ~IrWork() {
        if (cache) g_zir_work_cache.release(ptr, capacity, generation);
        else std::free(ptr);
    }

    bool allocate(int n, int ld, bool has_context) {
        const size_t page = ozaki_mtl_host_page_size();
        size_t bytes;
        if (!ozaki_mtl_checked_size(SIZE_MAX - page, sizeof(T), {ld, n}, bytes)) return false;
        capacity = (bytes + page - 1) / page * page;
        cache = !SolverTraits<T>::real && has_context && capacity >= (16u << 20);
        if (cache) {
            ptr = static_cast<T *>(g_zir_work_cache.acquire(capacity, capacity, generation));
            if (ptr) return true;
        }
        void *mem = nullptr;
        if (posix_memalign(&mem, page, capacity) != 0 || !mem) return false;
        ptr = static_cast<T *>(mem);
        if constexpr (SolverTraits<T>::real)
            std::memset(static_cast<uint8_t *>(mem) + bytes, 0, capacity - bytes);
        return true;
    }
};

// Fused copy and infinity norm. Keep the two vector reductions independent:
// the real diagonal seeds the column sum, the complex one enters its row first.
template<bool lower>
static void real_column(const double *src, double *dst, double *loc, int j, int n) {
    int i = lower ? j + 1 : 0;
    double upper = 0;
    if constexpr (lower) {
        dst[j] = src[j];
        upper = std::fabs(src[j]);
    }
#if defined(__APPLE__) && defined(__aarch64__)
    auto copy = [&](int row) {
        const auto value = vld1q_f64(src + row);
        const auto mag = vabsq_f64(value);
        vst1q_f64(dst + row, value);
        vst1q_f64(loc + row, vaddq_f64(vld1q_f64(loc + row), mag));
        return mag;
    };
    float64x2_t acc0 = vdupq_n_f64(0), acc1 = vdupq_n_f64(0);
    for (; i + 3 < n; i += 4) {
        const auto a0 = copy(i);
        const auto a1 = copy(i+2);
        if constexpr (lower) {
            acc0 = vaddq_f64(acc0, a0);
            acc1 = vaddq_f64(acc1, a1);
        }
    }
    if (i + 1 < n) {
        const auto a0 = copy(i);
        if constexpr (lower) acc0 = vaddq_f64(acc0, a0);
        i += 2;
    }
    if constexpr (lower) {
        auto sums = vaddq_f64(acc0, acc1);
        upper += vgetq_lane_f64(sums, 0) + vgetq_lane_f64(sums, 1);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = src[i];
        const double mag = std::fabs(src[i]);
        loc[i] += mag;
        if constexpr (lower) upper += mag;
    }
    if constexpr (lower) loc[j] += upper;
}

static inline void complex_column(
    const Complex *src, Complex *dst,
    double *rsum, int start, int end, double *out_col_sum, int *out_bad_od) {
    int i = start;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t vzero_u  = vdupq_n_u64(0ULL);
    const uint64x2_t vlo_bits = vdupq_n_u64(0x21F0000000000000ULL); /* 2^-480 */
    const uint64x2_t vhi_bits = vdupq_n_u64(0x5DF0000000000000ULL); /* 2^+480 */
    float64x2_t vcol = vdupq_n_f64(0.0);
    for (; i + 1 < end; i += 2) {
        const float64x2x2_t z = vld2q_f64(reinterpret_cast<const double *>(src + i));
        vst2q_f64(reinterpret_cast<double *>(dst + i), z);
        const uint64x2_t u_ar = vreinterpretq_u64_f64(vabsq_f64(z.val[0]));
        const uint64x2_t u_ai = vreinterpretq_u64_f64(vabsq_f64(z.val[1]));
        const uint64x2_t both_hi = vandq_u64(vcleq_u64(u_ar, vhi_bits),
                                             vcleq_u64(u_ai, vhi_bits));
        const uint64x2_t both_zero = vceqq_u64(vorrq_u64(u_ar, u_ai), vzero_u);
        const uint64x2_t either_lo = vorrq_u64(vcgeq_u64(u_ar, vlo_bits),
                                               vcgeq_u64(u_ai, vlo_bits));
        const uint64x2_t ok = vandq_u64(both_hi, vorrq_u64(both_zero, either_lo));
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != 0ULL) {
            const float64x2_t sq = vaddq_f64(vmulq_f64(z.val[0], z.val[0]),
                                             vmulq_f64(z.val[1], z.val[1]));
            const float64x2_t mag = vsqrtq_f64(sq);
            vst1q_f64(rsum + i, vaddq_f64(vld1q_f64(rsum + i), mag));
            if (out_col_sum) vcol = vaddq_f64(vcol, mag);
        } else {
            for (int t = 0; t < 2; ++t) {
                const double re = src[i + t].re;
                const double im = src[i + t].im;
                if (!std::isfinite(re) || !std::isfinite(im)) *out_bad_od = 1;
                const double mag = std::hypot(re, im);
                rsum[i + t] += mag;
                if (out_col_sum) *out_col_sum += mag;
            }
        }
    }
    if (out_col_sum) {
        *out_col_sum += vgetq_lane_f64(vcol, 0) + vgetq_lane_f64(vcol, 1);
    }
#endif
    for (; i < end; ++i) {
        dst[i] = src[i];
        const double re = src[i].re;
        const double im = src[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) *out_bad_od = 1;
        const double mag = std::hypot(re, im);
        rsum[i] += mag;
        if (out_col_sum) *out_col_sum += mag;
    }
}

template<class T>
struct IrCopy {
    int n;
    bool chol;
    const T *a;
    size_t lda;
    T *work;
    size_t ld;
    double *partials = nullptr;
    int used = 1;
    int invalid[18]{};
    bool nonfinite_diag[18]{};

    template<bool norm>
    static void worker(int tid, int threads, void *opaque) {
        auto &c = *static_cast<IrCopy *>(opaque);
        const size_t n = c.n;
        if (!tid) c.used = threads;
        auto column = [&](int j) {
            const T *src = c.a + j * c.lda;
            T *dst = c.work + j * c.ld;
            if constexpr (!norm) {
                const int start = c.chol ? j : 0;
                std::memcpy(dst + start, src + start, (n - start) * sizeof(T));
            } else {
                auto *sum = c.partials + tid * n;
                if constexpr (SolverTraits<T>::real) {
                    if (c.chol) real_column<true>(src, dst, sum, j, c.n);
                    else real_column<false>(src, dst, sum, j, c.n);
                } else if (c.chol) {
                    const Complex d = dst[j] = src[j];
                    if (!SolverTraits<T>::finite(d)) {
                        c.nonfinite_diag[tid] = true;
                        if (d.re > 0 && !std::isfinite(d.re) && d.im == 0) c.invalid[tid] = 1;
                    }
                    sum[j] += SolverTraits<T>::abs(d);
                    double upper = 0;
                    complex_column(src, dst, sum, j + 1, c.n, &upper, &c.invalid[tid]);
                    sum[j] += upper;
                } else {
                    complex_column(src, dst, sum, 0, c.n, nullptr, &c.invalid[tid]);
                }
            }
        };
        if (c.chol && (norm || !SolverTraits<T>::real)) {
            for (int first = tid * 32; first < c.n; first += threads * 32)
                for (int j = first; j < std::min(first + 32, c.n); ++j) column(j);
        } else {
            const int last = n * (tid + 1) / threads;
            for (int j = n * tid / threads; j < last; ++j) column(j);
        }
    }

    template<bool norm>
    void run(int team, int fallback) {
        if (team > 0 && !ozaki_sme_run_team(team, worker<norm>, this)) return;
        if (fallback == 1) worker<norm>(0, 1, this);
        else ozaki_cpu_dispatch_apply(fallback, ^(size_t t) { worker<norm>(t, fallback, this); });
    }

    double copy_and_norm(bool &preflight, bool &diag_finite) {
        int team = 0, fallback = 1;
        if constexpr (SolverTraits<T>::real) {
            if (n >= 512 && ozaki_cpu_sme_neon_available()) {
                int sme, neon;
                ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
                fallback = ozaki_cpu_limit_threads(std::min(18, sme + neon));
                if (fallback >= 2) team = fallback;
            } else if (n >= 512) fallback = 16;
        } else if (n >= 128) {
            int sme, neon;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            fallback = std::min(8, (n + 63) / 64);
            const int count = sme + neon > 0 ? std::min(18, sme + neon) : fallback;
            fallback = std::min(fallback, count);
            if (count > 1) team = ozaki_cpu_limit_threads(count);
        }
        std::vector<double> rows(size_t(n) * std::max(team, fallback));
        partials = rows.data();
        run<true>(team, fallback);
        for (int t = 0; t < used; ++t) {
            if (invalid[t]) preflight = false;
            if (nonfinite_diag[t]) diag_finite = false;
        }
        double best = 0;
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int t = 0; t < used; ++t) sum += rows[size_t(t) * n + i];
            if (!std::isfinite(sum)) return SolverTraits<T>::real ? sum : INFINITY;
            best = std::max(best, sum);
        }
        return best;
    }

    void restore() {
        if constexpr (SolverTraits<T>::real) run<false>(0, n < 512 ? 1 : 16);
        else if (n < 128) run<false>(0, 1);
        else run<false>(ozaki_cpu_limit_threads(18), std::min(8, (n + 63) / 64));
    }
};

struct IrGemvColCtx {
    int N;
    int nrhs;
    const double *A;
    size_t lda_sz;
    const double *X;
    const double *B_orig; /* nullptr => R = +A*X; non-null => R = B_orig - A*X */
    double *R;
    double *y_partials;
    size_t part_stride;
    int actual_threads;
    alignas(128) std::atomic<int> col_cursor{0};
    SolverTeamBarrier bar;
};

static inline void ir_reduce_rows_range(
    size_t idx0, size_t idx1, int nthreads,
    const double *yp_base, size_t part_stride,
    const double *B_orig, double *R) {
    size_t idx = idx0;
#if defined(__APPLE__) && defined(__aarch64__)
    if (B_orig) {
        for (; idx + 3u < idx1; idx += 4u) {
            float64x2_t s0 = vld1q_f64(yp_base + idx);
            float64x2_t s1 = vld1q_f64(yp_base + idx + 2u);
            for (int t = 1; t < nthreads; ++t) {
                const double *yt = yp_base + static_cast<size_t>(t) * part_stride + idx;
                s0 = vaddq_f64(s0, vld1q_f64(yt));
                s1 = vaddq_f64(s1, vld1q_f64(yt + 2u));
            }
            vst1q_f64(R + idx,      vsubq_f64(vld1q_f64(B_orig + idx),      s0));
            vst1q_f64(R + idx + 2u, vsubq_f64(vld1q_f64(B_orig + idx + 2u), s1));
        }
    } else {
        for (; idx + 3u < idx1; idx += 4u) {
            float64x2_t s0 = vld1q_f64(yp_base + idx);
            float64x2_t s1 = vld1q_f64(yp_base + idx + 2u);
            for (int t = 1; t < nthreads; ++t) {
                const double *yt = yp_base + static_cast<size_t>(t) * part_stride + idx;
                s0 = vaddq_f64(s0, vld1q_f64(yt));
                s1 = vaddq_f64(s1, vld1q_f64(yt + 2u));
            }
            vst1q_f64(R + idx,      s0);
            vst1q_f64(R + idx + 2u, s1);
        }
    }
#endif
    for (; idx < idx1; ++idx) {
        double y_sum = yp_base[idx];
        for (int t = 1; t < nthreads; ++t) {
            y_sum += yp_base[static_cast<size_t>(t) * part_stride + idx];
        }
        R[idx] = B_orig ? (B_orig[idx] - y_sum) : y_sum;
    }
}

static void ir_gemv_col_team_worker(int tid, int nthreads, void *opaque) {
    IrGemvColCtx *ctx = static_cast<IrGemvColCtx *>(opaque);
    const int N = ctx->N;
    const int nrhs = ctx->nrhs;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t block_elems = n_sz * static_cast<size_t>(nrhs);
    double *y_loc = ctx->y_partials + static_cast<size_t>(tid) * ctx->part_stride;
    std::memset(y_loc, 0, block_elems * sizeof(double));
    for (;;) {
        const int j0 = ctx->col_cursor.fetch_add(16, std::memory_order_relaxed);
        if (j0 >= N) break;
        const int j1 = std::min(j0 + 16, N);
        neon_gemv_col_accum_add_4col(N, j0, j1, nrhs, ctx->A, ctx->lda_sz, ctx->X, n_sz, y_loc, n_sz);
    }
    int local_sense = 0;
    ctx->bar.wait_n(local_sense, nthreads);
    const size_t idx0 = (block_elems * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t idx1 = (block_elems * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    ir_reduce_rows_range(idx0, idx1, nthreads, ctx->y_partials, ctx->part_stride, ctx->B_orig, ctx->R);
}

// A null right-hand side selects +A*X for Krylov. Otherwise compute B-A*X.
int ir_compute_residual_general(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda,
    const double *X, const double *B_orig, double *R,
    int cpu_backend, bool use_gpu_residual, const ozaki_metal_gemm_options_t *gpu_opts,
    std::vector<double> *y_partials_scratch) {
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t block_elems = n_sz * static_cast<size_t>(nrhs);
    if (nrhs <= 4) {
        auto serial = [&] {
            if (B_orig) {
                memcpy(R, B_orig, block_elems * sizeof(double));
                neon_gemv_sub_col_block(N, N, nrhs, A, lda_sz, X, n_sz, R, n_sz);
            } else {
                memset(R, 0, block_elems * sizeof(double));
                neon_gemv_col_accum_add_4col(N, 0, N, nrhs, A, lda_sz, X, n_sz, R, n_sz);
            }
            return 0;
        };
        if (N < 512) return serial();
        int nworkers = 16;
        bool use_sme_team = false;
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            nworkers = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            use_sme_team = (nworkers >= 2);
        }
        const size_t part_stride = (block_elems + 7u) & ~size_t{7};
        std::vector<double> local_partials;
        std::vector<double> &y_partials = y_partials_scratch ? *y_partials_scratch : local_partials;
        const size_t need_elems = static_cast<size_t>(nworkers) * part_stride;
        try {
            if (y_partials.size() < need_elems) {
                y_partials.resize(need_elems);
            }
        } catch (...) {
            return serial();
        }
        IrGemvColCtx gctx;
        gctx.N = N;
        gctx.nrhs = nrhs;
        gctx.A = A;
        gctx.lda_sz = lda_sz;
        gctx.X = X;
        gctx.B_orig = B_orig;
        gctx.R = R;
        gctx.y_partials = y_partials.data();
        gctx.part_stride = part_stride;
        gctx.actual_threads = nworkers;
        gctx.col_cursor.store(0, std::memory_order_relaxed);
        gctx.bar.init(nworkers);
        if (use_sme_team && ozaki_sme_run_team(nworkers, ir_gemv_col_team_worker, &gctx) == 0) {
            return 0;
        }
        // Two independent passes avoid a barrier in the GCD fallback.
        double *yp_base = y_partials.data();
        ozaki_cpu_dispatch_apply(static_cast<size_t>(nworkers), ^(size_t t) {
            const int j0 = static_cast<int>((n_sz * t) / static_cast<size_t>(nworkers));
            const int j1 = static_cast<int>((n_sz * (t + 1u)) / static_cast<size_t>(nworkers));
            double *yl = yp_base + t * part_stride;
            std::memset(yl, 0, block_elems * sizeof(double));
            neon_gemv_col_accum_add_4col(N, j0, j1, nrhs, A, lda_sz, X, n_sz, yl, n_sz);
        });
        ir_reduce_rows_range(0u, block_elems, nworkers, yp_base, part_stride, B_orig, R);
        return 0;
    }
    if (B_orig) {
        memcpy(R, B_orig, block_elems * sizeof(double));
    } else {
        memset(R, 0, block_elems * sizeof(double));
    }
    if (use_gpu_residual && ctx && gpu_opts && B_orig) {
        ozaki_metal_gemm_options_t ropt = *gpu_opts;
        ropt.s = 16;
        ropt.backend = OZAKI_BACKEND_METAL;
        if (ozaki_metal_dgemm_blas(
                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                N, nrhs, N, -1.0, A, lda, X, N, 1.0, R, N, &ropt, nullptr) == 0) {
            return 0;
        }
        memcpy(R, B_orig, block_elems * sizeof(double));
    }
    return cpu(cpu_backend).gemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        N, nrhs, N, B_orig ? -1.0 : 1.0, A, lda, X, N, B_orig ? 1.0 : 0.0, R, N);
}

struct IrSymLowerTeamCtx {
    int N;
    int cb;
    const double *A;
    size_t lda_sz;
    const double *X_sub;
    const double *B_sub; /* nullptr => R_sub = +A_sym * X_sub */
    double *R_sub;
    double *yp_base;
    size_t part_stride;
    alignas(128) std::atomic<int> col_cursor{0};
    SolverTeamBarrier bar;
};

static inline void ir_sym_lower_col_range_add(
    int j0, int j1, int N, int cb,
    const double *A, size_t lda_sz, const double *X_sub, double *y_loc) {
    const size_t n_sz = static_cast<size_t>(N);
    for (int j = j0; j < j1; ++j) {
        const double *col = A + static_cast<size_t>(j) * lda_sz;
        const double diag = col[j];
        for (int c = 0; c < cb; ++c) {
            const double *xc = X_sub + static_cast<size_t>(c) * n_sz;
            double *yc = y_loc + static_cast<size_t>(c) * n_sz;
            const double xj = xc[j];
            double dot = diag * xj;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vxj = vdupq_n_f64(xj);
            float64x2_t vd0 = vdupq_n_f64(0.0);
            float64x2_t vd1 = vdupq_n_f64(0.0);
            for (; i + 3 < N; i += 4) {
                const float64x2_t a0 = vld1q_f64(col + i);
                const float64x2_t a1 = vld1q_f64(col + i + 2);
                vst1q_f64(yc + i,     vfmaq_f64(vld1q_f64(yc + i),     a0, vxj));
                vst1q_f64(yc + i + 2, vfmaq_f64(vld1q_f64(yc + i + 2), a1, vxj));
                vd0 = vfmaq_f64(vd0, a0, vld1q_f64(xc + i));
                vd1 = vfmaq_f64(vd1, a1, vld1q_f64(xc + i + 2));
            }
            for (; i + 1 < N; i += 2) {
                const float64x2_t a0 = vld1q_f64(col + i);
                vst1q_f64(yc + i, vfmaq_f64(vld1q_f64(yc + i), a0, vxj));
                vd0 = vfmaq_f64(vd0, a0, vld1q_f64(xc + i));
            }
            const float64x2_t vd = vaddq_f64(vd0, vd1);
            dot += vgetq_lane_f64(vd, 0) + vgetq_lane_f64(vd, 1);
#endif
            for (; i < N; ++i) {
                const double aij = col[i];
                yc[i] = std::fma(aij, xj, yc[i]);
                dot = std::fma(aij, xc[i], dot);
            }
            yc[j] += dot;
        }
    }
}

static inline void ir_sym_lower_accum_stripes(
    int tid, int nthreads, int N, int cb,
    const double *A, size_t lda_sz, const double *X_sub, double *y_loc) {
    const size_t n_sz = static_cast<size_t>(N);
    std::memset(y_loc, 0, n_sz * static_cast<size_t>(cb) * sizeof(double));
    const int stripe = 32;
    const int step = nthreads * stripe;
    for (int j0 = tid * stripe; j0 < N; j0 += step) {
        ir_sym_lower_col_range_add(j0, std::min(j0 + stripe, N), N, cb, A, lda_sz, X_sub, y_loc);
    }
}

static void ir_sym_lower_team_worker(int tid, int nthreads, void *opaque) {
    IrSymLowerTeamCtx *ctx = static_cast<IrSymLowerTeamCtx *>(opaque);
    const size_t block_elems = static_cast<size_t>(ctx->N) * static_cast<size_t>(ctx->cb);
    double *y_loc = ctx->yp_base + static_cast<size_t>(tid) * ctx->part_stride;
    std::memset(y_loc, 0, block_elems * sizeof(double));
    for (;;) {
        const int j0 = ctx->col_cursor.fetch_add(16, std::memory_order_relaxed);
        if (j0 >= ctx->N) break;
        const int j1 = std::min(j0 + 16, ctx->N);
        ir_sym_lower_col_range_add(j0, j1, ctx->N, ctx->cb, ctx->A, ctx->lda_sz, ctx->X_sub, y_loc);
    }
    int local_sense = 0;
    ctx->bar.wait_n(local_sense, nthreads);
    const size_t idx0 = (block_elems * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t idx1 = (block_elems * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    ir_reduce_rows_range(idx0, idx1, nthreads, ctx->yp_base, ctx->part_stride, ctx->B_sub, ctx->R_sub);
}

/* Compute R = B_orig - A_sym * X (or R = +A_sym * X when B_orig == nullptr) reading ONLY
 * lower triangle of A (i >= j). Persistent 18-core SME team + parallel reduction (~4.8ms @ 16K). */
int ir_compute_residual_sym_lower(
    int N, int nrhs, const double *A, int lda,
    const double *X, const double *B_orig, double *R,
    std::vector<double> *y_partials_scratch) {
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = static_cast<size_t>(lda);
    int nworkers = 1;
    bool use_sme_team = false;
    if (N >= 512) {
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            nworkers = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            use_sme_team = (nworkers >= 2);
        } else {
            nworkers = 16;
        }
    }

    std::vector<double> local_partials;
    std::vector<double> &y_partials = y_partials_scratch ? *y_partials_scratch : local_partials;

    /* Process up to 4 RHS columns per pass to bound thread-local accumulation scratch. */
    for (int c0 = 0; c0 < nrhs; c0 += 4) {
        const int cb = std::min(4, nrhs - c0);
        const size_t block_elems = n_sz * static_cast<size_t>(cb);
        const size_t part_stride = (block_elems + 7u) & ~size_t{7};
        try {
            const size_t need = static_cast<size_t>(nworkers) * part_stride;
            if (y_partials.size() < need) y_partials.resize(need);
        } catch (...) {
            return -2;
        }
        double *yp_base = y_partials.data();
        const double *X_sub = X + static_cast<size_t>(c0) * n_sz;
        const double *B_sub = B_orig ? (B_orig + static_cast<size_t>(c0) * n_sz) : nullptr;
        double *R_sub = R + static_cast<size_t>(c0) * n_sz;

        if (nworkers == 1) {
            ir_sym_lower_accum_stripes(0, 1, N, cb, A, lda_sz, X_sub, yp_base);
            ir_reduce_rows_range(0u, block_elems, 1, yp_base, part_stride, B_sub, R_sub);
            continue;
        }
        IrSymLowerTeamCtx sctx;
        sctx.N = N;
        sctx.cb = cb;
        sctx.A = A;
        sctx.lda_sz = lda_sz;
        sctx.X_sub = X_sub;
        sctx.B_sub = B_sub;
        sctx.R_sub = R_sub;
        sctx.yp_base = yp_base;
        sctx.part_stride = part_stride;
        sctx.col_cursor.store(0, std::memory_order_relaxed);
        sctx.bar.init(nworkers);
        if (use_sme_team && ozaki_sme_run_team(nworkers, ir_sym_lower_team_worker, &sctx) == 0) {
            continue;
        }
        ozaki_cpu_dispatch_apply(static_cast<size_t>(nworkers), ^(size_t t) {
            ir_sym_lower_accum_stripes(
                static_cast<int>(t), nworkers, N, cb, A, lda_sz, X_sub,
                yp_base + t * part_stride);
        });
        ir_reduce_rows_range(0u, block_elems, nworkers, yp_base, part_stride, B_sub, R_sub);
    }
    return 0;
}

// A group may finish individual columns at different steps. The public
// iteration count is their maximum, never the budget for another column.
#ifdef OZAKI_ENABLE_TEST_HOOKS
static thread_local int test_fail_best_alloc = 0;
#endif

template<class T>
struct KrylovColumns {
    using Traits = SolverTraits<T>;
    using Ops = ozaki::KrylovOps<T>;
    static constexpr int group_width = ozaki::krylov::group_width;
    int n, nrhs, budget;
    double norm, stop, target;
    bool chol, low_precision;
    const T *b;
    T *x, *r;
    int &iterations;
    double &hpl;

    double column_error(int j) const {
        const size_t k = size_t(j) * n;
        return Ops::error(n, 1, norm, x+k, b+k, r+k);
    }

    // Compare only residuals from the original RHS width. A compact
    // product may use a different kernel and rounding order.
    std::vector<T> best_x{};
    std::vector<double> best_error{};

    void record_column(int j, const T *candidate, double e) {
        if (!std::isfinite(e)) return;
        if (best_error.empty()) {
            std::vector<T> next_x;
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (test_fail_best_alloc == 1) {
                test_fail_best_alloc = 0;
                throw std::bad_alloc();
            }
#endif
            next_x.resize(size_t(n) * nrhs);
            std::vector<double> next_error;
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (test_fail_best_alloc == 2) {
                test_fail_best_alloc = 0;
                throw std::bad_alloc();
            }
#endif
            next_error.assign(nrhs, INFINITY);
            best_x.swap(next_x);
            best_error.swap(next_error);
        }
        if (!(e < best_error[j])) return;
        best_error[j] = e;
        std::copy_n(candidate, n, best_x.data() + size_t(j) * n);
    }

    void remember() {
        for (int j = 0; j < nrhs; ++j)
            record_column(j, x + size_t(j) * n, column_error(j));
    }

    template<class Measure>
    int restore(Measure &measure) {
        bool restored = false;
        for (size_t j = 0; j < best_error.size(); ++j) {
            if (!std::isfinite(best_error[j]) || column_error(j) <= best_error[j]) continue;
            const size_t k = j * n;
            std::copy_n(best_x.data() + k, n, x + k);
            restored = true;
        }
        return restored ? measure() : 0;
    }

    template<class Solve, class Measure>
    int correct_selected(double limit, int *steps, Solve &solve, Measure &measure) {
        // Check all columns before modifying X. Only a failing column
        // that has exhausted its own budget requires a new factor.
        std::vector<unsigned char> retry(nrhs);
        bool any = false;
        for (int j = 0; j < nrhs; ++j) {
            if (column_error(j) <= limit) continue;
            if (steps[j] >= budget) return 0;
            retry[j] = 1;
            any = true;
        }
        if (!any) return 0;
        remember();
        for (int base = 0; base < nrhs;) {
            const int width = std::min(group_width, nrhs - base);
            auto offset = [&](int i) { return size_t(base + i) * n; };
            auto column = [&](int i) { return r + offset(i); };
            auto selected = [&](int i) { return retry[base + i] != 0; };
            const int active = std::count(retry.begin() + base, retry.begin() + base + width, 1);
            if (active == width) {
                if (int rc = solve(width, column(0))) return rc;
            } else if (active) {
                ozaki::krylov::ActiveColumns<T> batch(n, width);
                if (int rc = batch.solve(selected, column, solve)) return rc;
            }
            for (int i = 0; i < width; ++i) {
                if (!selected(i)) continue;
                T *dst = x + offset(i);
                for (int j = 0; j < n; ++j) dst[j] = Traits::add(dst[j], column(i)[j]);
                ++steps[base + i];
                iterations = std::max(iterations, steps[base + i]);
            }
            base += width;
        }
        return measure();
    }

    // Only replace a solution after an explicit residual demonstrates
    // improvement. The two work vectors are allocated lazily and reused.
    template<class Solve, class Product>
    int improve(T *dst, T *res, const T *rhs, int &used, double &error, double limit,
                Solve &solve, Product &product, std::vector<T> &scratch, bool &recheck) {
        scratch.resize(size_t(n) * 2);
        T *trial = scratch.data(), *next = trial + n;
        const int initial = used;
        while (used < budget && error > limit) {
            std::copy_n(res, n, trial);
            if (int rc = solve(1, trial)) return rc;
            ++used;
            for (int j = 0; j < n; ++j) trial[j] = Traits::add(dst[j], trial[j]);
            if (!std::memcmp(trial, dst, size_t(n) * sizeof(T))) break;
            if (int rc = product(1, trial, next, rhs)) return rc;
            const double candidate = Ops::error(n, 1, norm, trial, rhs, next);
            if (!(candidate < error)) break;
            std::copy_n(trial, n, dst);
            std::copy_n(next, n, res);
            recheck |= nrhs > 1;
            const double previous = error;
            error = candidate;
            if (used > initial + 1 && error > 0.5 * previous) break;
        }
        return 0;
    }

    template<class Solve, class Product, class Measure>
    int run(bool initial_correction, bool try_unit, Solve &solve, Product &product, Measure &measure, const bool &oom) {
        std::vector<T> packed, scratch;
        std::vector<int> column_steps(nrhs > 1 ? nrhs : 0);
        int *steps = nrhs > 1 ? column_steps.data() : &iterations;
        if (initial_correction) {
            if (int rc = correct_selected(stop, steps, solve, measure)) return rc;
        }
        if (nrhs > 1 || initial_correction) remember();
        auto matvec = [&](int width, const T *src, T *dst) { return product(width, src, dst, nullptr); };
        bool recheck = false;
        double worst = 0;
        for (int base = 0; base < nrhs;) {
            const int width = std::min(group_width, nrhs - base);
            const size_t offset = size_t(base) * n;
            const T *b0 = b + offset;
            T *x0 = x + offset, *r0 = r + offset;
            double errors[group_width]{};
            int *used = steps + base;
            bool accepted[group_width]{};
            for (int i = 0; i < width; ++i) {
                const int j = base + i;
                errors[i] = best_error.empty() || initial_correction ? column_error(j) : best_error[j];
            }
            auto check = [&](int active, const int *indices, const T *src, T *dst) {
                // Lower-triangle products already use four columns per pass.
                recheck |= active != width || (!chol && width != nrhs);
                bool contiguous = true;
                for (int i = 1; i < active; ++i) contiguous &= indices[i] == indices[0] + i;
                if (contiguous) return product(active, src, dst, b0 + size_t(indices[0]) * n);
                packed.resize(size_t(active) * n);
                for (int i = 0; i < active; ++i)
                    std::copy_n(b0 + size_t(indices[i]) * n, n, packed.data() + size_t(i) * n);
                return product(active, src, dst, packed.data());
            };
            using namespace ozaki::krylov;
            if (chol)
                refine_group<Ops, Pcg>(n, width, norm, b0, x0, r0, errors, budget, stop,
                                       used, solve, matvec, check, accepted);
            else if (try_unit) {
                auto record = [&](const T *cand, double err) { record_column(base, cand, err); };
                refine_group<Ops, Fgmres>(n, width, norm, b0, x0, r0, errors, budget, stop,
                                          used, solve, matvec, check, accepted, record);
            } else
                refine_group<Ops, Fgmres>(n, width, norm, b0, x0, r0, errors, budget, stop,
                                          used, solve, matvec, check, accepted);
            if (oom) return -2;
            for (int i = 0; i < width; ++i) {
                // Krylov can stop without a breakdown and still miss the target.
                // If no more accurate factorization is available, try a classical
                // correction with this column's remaining steps.
                const double limit = accepted[i] ? target : stop;
                if ((!accepted[i] || !low_precision) && used[i] < budget &&
                    std::isfinite(errors[i]) && errors[i] > limit) {
                    const size_t j = size_t(i) * n;
                    if (int rc = improve(x0+j, r0+j, b0+j, used[i], errors[i], limit,
                                         solve, product, scratch, recheck)) return rc;
                }
                iterations = std::max(iterations, used[i]);
                worst = std::isfinite(errors[i]) ? std::max(worst, errors[i]) : INFINITY;
            }
            base += width;
        }
        // A compacted trial and a full-width residual may round differently.
        // Recheck every returned column with the original residual kernel.
        hpl = worst;
        if (recheck) {
            if (int rc = measure()) return rc;
        }
        // A compacted trial can pass locally and miss the target at
        // full width. Use one remaining correction before refactorizing.
        if (nrhs > 1 && low_precision && hpl > target && std::isfinite(hpl)) {
            if (int rc = correct_selected(target, steps, solve, measure)) return rc;
        }
        return 0;
    }
};

template<class T>
static int solve_ir_common(
    ozaki_metal_ctx_t *ctx, int n, int nrhs, const T *a, int lda, T *b, int ldb,
    const typename SolverTraits<T>::Ir *opts, typename SolverTraits<T>::IrInfo *out, bool chol) try {
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    using Traits = SolverTraits<T>;
    using Ops = ozaki::KrylovOps<T>;
    constexpr bool real = Traits::real;
    const auto start = ozaki_mtl_now_ns();
    if (out) *out = {};
    if (n < 0 || nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n)) return -1;

    typename Traits::Ir ir;
    if (opts) ir = *opts;
    else if constexpr (real) ozaki_ir_options_init(&ir);
    else ozaki_zir_options_init(&ir);
    auto fo = ir.solver_opts;
    const int primary = ir.s_factor ? ir.s_factor : Traits::ir_moduli;
    int fallback = ir.s_fallback ? ir.s_fallback : Traits::full_moduli;
    const int budget = ir.max_iters ? ir.max_iters : 10;
    const double target = ir.target_hpl_err <= 0 ? 0.01 : ir.target_hpl_err;
    constexpr int max_s = real ? OZAKI_MAX_MODULI : OZAKI_Z2M_MAX_MODULI;
    if (primary < 8 || primary > max_s || fallback < (real ? 14 : 15) || fallback > max_s ||
        budget < 1 || budget > 64 || !std::isfinite(target) ||
        (ir.use_gpu_residual != 0 && ir.use_gpu_residual != 1)) return -1;
    if (!real) fallback = std::max(primary, fallback);
    fo.s = primary;
    ResolvedSolverOptions ro;
    if (!resolve_options(ctx && ozaki_metal_supports_apple10(ctx), n, chol, &fo, ro) ||
        (ro.metal() && !ctx)) return -1;

    typename Traits::IrInfo info{};
    info.used_s_factor = primary;
    auto finish = [&](int rc) {
        info.total_ms = elapsed(start);
        if (out) *out = info;
        return rc;
    };
    if (!n || !nrhs) return finish(0);
    if (!ozaki::solver::disjoint(a, n, n, lda, b, n, nrhs, ldb)) return -1;

    const int ld = real ? n : ozaki_mtl_round_up_i(n, 8);
    IrWork<T> work;
    if (!work.allocate(n, ld, ctx != nullptr)) return -2;
    const size_t count = size_t(n) * nrhs;
    std::vector<T> original(count), x(count), r(count), zeros;
    std::vector<int> pivots(chol ? 0 : n);
    for (int c = 0; c < nrhs; ++c)
        std::memcpy(original.data() + size_t(c) * n, b + size_t(c) * ldb, n * sizeof(T));
    const bool finite_b = real || finite_matrix(n, nrhs, original.data(), n);

    auto tf = ozaki_mtl_now_ns();
    IrCopy<T> copy{n, chol, a, size_t(lda), work.ptr, size_t(ld)};
    bool preflight = true, diag_finite = true, used_fp32 = false;
    const double norm = copy.copy_and_norm(preflight, diag_finite);
    if (!real && ro.metal() && !preflight) {
        if (!ro.trailing_was_auto) return -1;
        fo.trailing_backend = ro.panel_backend;
    }
    auto run_factor = [&](Stage stage) {
        if (stage == Stage::Fallback) {
            copy.restore();
            fo.s = fallback;
            info.fell_back_full_s = 1;
            info.used_s_factor = fallback;
        }
        return factor(ctx, chol, n, n, work.ptr, ld, pivots.data(), &fo, nullptr, &info.factor_profile,
                      stage, !real || std::isfinite(norm), diag_finite, &used_fp32);
    };
    if constexpr (real) tf = ozaki_mtl_now_ns();
    int status = run_factor(Stage::Primary);
    info.factor_ms = elapsed(tf);
    if (status < 0) return status;

    // Real low-precision singularity retries before the regular solve.
    // Complex retries only if a GPU update or a guarded FP32 panel ran.
    if (real && status > 0 && primary < fallback) {
        const auto begin = ozaki_mtl_now_ns();
        status = run_factor(Stage::Fallback);
        info.fallback_ms = elapsed(begin);
        if (status < 0) return status;
    }
    if (status && (real || primary >= fallback)) {
        if (!real) info.final_hpl_err = INFINITY;
        return finish(status);
    }

    const bool bounded = !real && n >= 24 * 1024;
    typename Traits::Gemm gpu_opts{};
    if constexpr (real) gpu_opts = gemm_options<T>(ro);
    std::vector<double> partials;
    bool oom = false;
    auto checked = [&](int rc) {
        if (rc == -2) oom = true;
        return rc;
    };
    auto solve = [&](int columns, T *rhs) {
        if constexpr (real) {
            return checked(chol ? dpotrs_impl(n, columns, work.ptr, ld, rhs, n, ro.panel_backend, false)
                                : dgetrs_impl(n, columns, work.ptr, ld, pivots.data(), rhs, n, ro.panel_backend, false));
        } else {
            for (int c = 0; c < columns;) {
                const int width = bounded ? std::min(8, columns - c) : columns;
                auto *cols = rhs + size_t(c) * n;
                const int rc = chol ? ozaki_metal_zpotrs(n, width, work.ptr, ld, cols, n)
                                    : ozaki_metal_zgetrs(n, width, work.ptr, ld, pivots.data(), cols, n);
                if (rc) return checked(rc);
                c += width;
            }
            return 0;
        }
    };

    // A null right-hand side requests +A*x for the Krylov operator.
    auto product = [&](int columns, const T *src, T *dst, const T *rhs) -> int {
        if constexpr (real) {
            if (chol)
                return checked(ir_compute_residual_sym_lower(n, columns, a, lda, src, rhs, dst, &partials));
            return checked(ir_compute_residual_general(ctx, n, columns, a, lda, src, rhs, dst,
                           ro.panel_backend, rhs && ir.use_gpu_residual, &gpu_opts, &partials));
        } else {
            auto residual = chol ? ozaki_sme_neon_zresidual_herm_lower : ozaki_sme_neon_zresidual_general;
            if (!rhs) {
                const size_t values = size_t(n) * columns;
                if (zeros.size() < values) zeros.resize(values);
                int rc = residual(n, columns, a, lda, src, n, zeros.data(), n, dst, n);
                if (rc) return checked(rc);
                for (size_t i = 0; i < values; ++i) dst[i] = Traits::negate(dst[i]);
                return 0;
            }
            if (ir.use_gpu_residual && !chol && columns > 4 && ro.metal() && preflight && finite_b) {
                std::memcpy(dst, rhs, size_t(n) * columns * sizeof(T));
                ozaki_metal_zgemm_options_t opt;
                ozaki_zgemm_options_init(&opt);
                opt.s = fallback;
                opt.backend = OZAKI_BACKEND_METAL;
                opt.zgemm_algo = fo.zgemm_algo;
                opt.imbalance_delta_bits = fo.imbalance_delta_bits;
                if (!ozaki_metal_zgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            n, columns, n, {-1, 0}, a, lda, src, n, {1, 0}, dst, n, &opt, nullptr)) return 0;
            }
            for (int c = 0; c < columns;) {
                const int width = bounded && !chol ? std::min(4, columns - c) : columns;
                const size_t j = size_t(c) * n;
                const int rc = residual(n, width, a, lda, src + j, n, rhs + j, n, dst + j, n);
                if (rc) return checked(rc);
                c += width;
            }
            return 0;
        }
    };

    const double stop = real ? target : target * 0.75;
    const int mode = ozaki::krylov_mode();
    auto initialize = [&] {
        std::memcpy(x.data(), original.data(), count * sizeof(T));
        return solve(nrhs, x.data());
    };
    double hpl = INFINITY;
    auto measure = [&] {
        if (int rc = product(nrhs, x.data(), r.data(), original.data())) return rc;
        hpl = Ops::error(n, nrhs, norm, x.data(), original.data(), r.data());
        return 0;
    };
    const bool low_precision = real ? !info.fell_back_full_s && primary < fallback
                                    : used_fp32 || (primary < fallback && info.factor_profile.trailing_gpu_calls);
    KrylovColumns<T> columns{n, nrhs, budget, norm, stop, target, chol, low_precision,
                              original.data(), x.data(), r.data(), info.iterations, hpl};
    auto correct = [&] {
        columns.remember();
        if (int rc = solve(nrhs, r.data())) return rc;
        for (size_t i = 0; i < count; ++i) x[i] = Traits::add(x[i], r[i]);
        ++info.iterations;
        return measure();
    };

    if (status == 0) {
        const auto ts = ozaki_mtl_now_ns();
        if (int rc = initialize()) return rc;
        info.solve_ms = elapsed(ts);
        const auto tr = ozaki_mtl_now_ns();
        if (int rc = measure()) return rc;
        if (mode && finite_b && hpl > stop && std::isfinite(hpl) && std::isfinite(norm)) {
            const bool try_unit = real && mode == 1 && !chol && nrhs == 1 && low_precision;
            if (int rc = columns.run(mode == 2, try_unit, solve, product, measure, oom)) return rc;
        } else {
            while (info.iterations < budget && !(hpl <= stop)) {
                const double previous = hpl;
                if (int rc = correct()) return rc;
                if (!std::isfinite(hpl) || hpl > (info.iterations == 1 ? 10.0 : 0.5) * previous) break;
            }
        }
        if (int rc = columns.restore(measure)) return rc;
        info.refine_ms = elapsed(tr);
    }

    if ((status > 0 || (finite_b && !(hpl <= target))) && low_precision) {
        const auto begin = ozaki_mtl_now_ns();
        if (!status) columns.remember();
        status = run_factor(Stage::Fallback);
        if (!status) {
            if (int rc = initialize()) return rc;
            if (int rc = measure()) return rc;
            for (int i = 0; i < 2 && !(hpl <= target); ++i) {
                if (int rc = correct()) return rc;
            }
            if (int rc = columns.restore(measure)) return rc;
        }
        info.fallback_ms = elapsed(begin);
        if (real && status < 0) return status;
    }
    if (status) {
        if (!real) info.final_hpl_err = INFINITY;
        return finish(status);
    }
    for (int c = 0; c < nrhs; ++c)
        std::memcpy(b + size_t(c) * ldb, x.data() + size_t(c) * n, n * sizeof(T));
    info.final_hpl_err = hpl;
    return finish(0);
} catch (const std::bad_alloc &) {
    return -2;
} catch (const std::length_error &) {
    return -2;
}

} // namespace ozaki_metal_solver_detail

void ozaki_ir_options_init(ozaki_ir_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    ozaki_solver_options_init(&opts->solver_opts);
    opts->s_factor = 10;
    opts->s_fallback = 16;
    opts->max_iters = 10;
    opts->target_hpl_err = 0.01;
    opts->use_gpu_residual = 0;
}

int ozaki_metal_dgesv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info) {
    return ozaki_metal_solver_detail::solve_ir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, false);
}

int ozaki_metal_dposv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info) {
    return ozaki_metal_solver_detail::solve_ir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, true);
}

void ozaki_zir_options_init(ozaki_zir_options_t *opts) {
    if (!opts) return;
    ozaki_zsolver_options_init(&opts->solver_opts);
    opts->s_factor         = 8;
    opts->s_fallback       = 18;
    opts->max_iters        = 10;
    opts->target_hpl_err   = 0.01;
    opts->use_gpu_residual = 0;
}

int ozaki_metal_zgesv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info) {
    return ozaki_metal_solver_detail::solve_ir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, false);
}

int ozaki_metal_zposv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info) {
    return ozaki_metal_solver_detail::solve_ir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, true);
}

void ozaki_zsolver_trim_workspace(void) {
    ozaki_metal_solver_detail::g_zir_work_cache.trim();
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern "C" int ozaki_solver_record_oom_for_test(void) {
    using Ops = ozaki::KrylovOps<double>;
    for (int fail_at : {1, 2}) {
        double b[] = {1.0, 1.0}, x[] = {0.0, 0.0}, r[] = {1.0, 1.0};
        int iterations = 0;
        double hpl = Ops::error(2, 1, 1.5, x, b, r);
        const double initial = hpl;
        ozaki_metal_solver_detail::KrylovColumns<double> cols{
            2, 1, 2, 1.5, .005, .005, false, true, b, x, r, iterations, hpl};
        auto solve = [](int, double *) { return 0; };
        auto product = [](int, const double *v, double *dst, const double *rhs) {
            dst[0] = rhs ? rhs[0] - 1.5 * v[0] : 1.5 * v[0];
            dst[1] = rhs ? rhs[1] - 0.5 * v[1] : 0.5 * v[1];
            return 0;
        };
        auto measure = [&] {
            product(1, x, r, b);
            hpl = Ops::error(2, 1, 1.5, x, b, r);
            return 0;
        };
        bool oom = false;
        ozaki_metal_solver_detail::test_fail_best_alloc = fail_at;
        if (cols.run(false, true, solve, product, measure, oom) != 0 || oom) return 0;
        if (ozaki_metal_solver_detail::test_fail_best_alloc != 0) return 0;
        if (!cols.best_x.empty() || !cols.best_error.empty()) return 0;
        cols.remember();
        if (cols.best_x.size() != 2 || cols.best_error.size() != 1) return 0;
        x[0] = 100.0;
        x[1] = 100.0;
        measure();
        if (cols.restore(measure) != 0) return 0;
        if (!std::isfinite(hpl) || !(hpl < initial) ||
            x[0] != cols.best_x[0] || x[1] != cols.best_x[1] || hpl != cols.best_error[0]) return 0;
    }
    return 1;
}
#endif
