#ifndef OZAKI_SOLVER_TEST_H
#define OZAKI_SOLVER_TEST_H

#include "ozaki_solver.h"
#include "ozaki_solver_settings.h"
#include "ozaki_zsolver.h"
#include "../../csrc/sme/ozaki_sme_zpanel.h"
#include "../../csrc/metal/ozaki_metal_krylov.h"
#include "../../csrc/metal/ozaki_metal_scalar.h"
#include "../../csrc/metal/ozaki_metal_internal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <float.h>
#include <mach/mach.h>
#include <math.h>
#include <memory>
#include <numeric>
#include <pthread.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
extern void ozaki_solver_limits_for_test(int trtri, int split);
extern int ozaki_solver_split_count_for_test(void);
extern int ozaki_solver_barrier_for_test(void);
extern int ozaki_solver_hpl_extremes_for_test(void);
extern int ozaki_solver_pcg_breakdown_for_test(void);
extern int ozaki_solver_record_oom_for_test(void);

extern int ozaki_solver_trailing_uses_gpu_for_test(
    int is_apple10, int N, int is_chol, const ozaki_solver_options_t *opts,
    int m, int n, int k, int is_syrk_half);

extern int ozaki_solver_chol_lookahead_route_for_test(
    int is_apple10, int N, const ozaki_solver_options_t *opts, int jb, int m_rem);

extern void ozaki_solver_trtri_reset_stats_for_test(void);
extern void ozaki_solver_trtri_stats_for_test(
    uint64_t *out_attempted, uint64_t *out_accepted, uint64_t *out_rejected);

extern void ozaki_solver_fp32_panel_reset_stats_for_test(void);
extern void ozaki_solver_fp32_panel_stats_for_test(
    uint64_t *out_attempted, uint64_t *out_accepted, uint64_t *out_rejected);
extern int ozaki_solver_real_residual_for_test(
    int is_sym_lower, int N, int nrhs, const double *A, int lda,
    const double *X, const double *B_orig, double *R);
extern int ozaki_cpu_sme_neon_sgemm(
    int order, int trans_a, int trans_b, int m, int n, int k,
    float alpha, const float *a, int lda,
    const float *b, int ldb, float beta, float *c, int ldc);
extern int ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc);
extern int ozaki_sme_neon_zgemm_sub_fp32_guarded(
    int conj_b, int M, int N, int K,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t *C, int ldc);
extern void ozaki_zsolver_fp32_stats_for_test(
    uint64_t *lu_att, uint64_t *lu_acc, uint64_t *lu_rej,
    uint64_t *chol_att, uint64_t *chol_acc, uint64_t *chol_rej,
    int reset);

}

using Z = ozaki_complex64_t;
using Context = ozaki_metal_ctx_t *;
using std::max;
using std::min;
inline std::atomic<int> g_checks;
inline std::atomic<int> g_failures;

#define CHECK(expr, ...) do {                                                \
    ++g_checks;                                                              \
    if (!(expr)) {                                                           \
        ++g_failures;                                                        \
        fprintf(stderr, "%s:%d ", __FILE__, __LINE__);                       \
        fprintf(stderr, __VA_ARGS__);                                        \
        fputc('\n', stderr);                                                 \
    }                                                                        \
} while (0)

struct Env {
    const char *name;
    bool present;
    std::string saved;
    explicit Env(const char *key) : name(key), present(getenv(key)), saved(present ? getenv(key) : "") {}
    void set(const char *value) const {
        if (value) setenv(name, value, 1);
        else unsetenv(name);
    }
    ~Env() { set(present ? saved.c_str() : nullptr); }
};

struct SolverLimits {
    SolverLimits(int trtri, int split) { ozaki_solver_limits_for_test(trtri, split); }
    ~SolverLimits() { ozaki_solver_limits_for_test(0, 0); }
};

inline size_t get_page_size() { return size_t(getpagesize()); }

template<class T>
class Buffer {
    std::unique_ptr<void, decltype(&free)> storage{nullptr, &free};
public:
    T *data;
    size_t bytes;
    explicit Buffer(size_t n, bool aligned = true) : bytes(n * sizeof(T)) {
        const size_t page = get_page_size();
        const size_t size = max(page, ((bytes + sizeof(T) * !aligned + page - 1) / page) * page);
        void *p = nullptr;
        if (posix_memalign(&p, page, size)) throw std::bad_alloc();
        storage.reset(p);
        data = static_cast<T *>(p) + !aligned;
        std::fill_n(data, n, T{});
    }
    operator T *() const { return data; }
    void copy(const T *source) { memcpy(data, source, bytes); }
    bool matches(const T *source) const { return !memcmp(data, source, bytes); }
};

inline Z operator+(Z a, Z b) { return {a.re + b.re, a.im + b.im}; }
inline Z operator-(Z a, Z b) { return {a.re - b.re, a.im - b.im}; }
inline Z operator*(Z a, Z b) { return {a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; }
inline Z z_conj(Z a) { return {a.re, -a.im}; }
inline double z_conj(double a) { return a; }
inline double z_cabs(Z a) { return hypot(a.re, a.im); }
inline double z_cabs(double a) { return fabs(a); }
template<class T> inline T scalar(double re, double im = 0) {
    if constexpr (std::is_same_v<T, Z>) return {re, im};
    else return re;
}

inline uint64_t g_rng = 0x20261126ABCDEF01ULL;

inline uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}

inline double rand_uniform(double lo, double hi) {
    double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

inline double bits_to_f64(uint64_t u) {
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

inline uint64_t f64_to_bits(double d) {
    uint64_t u = 0;
    memcpy(&u, &d, sizeof(u));
    return u;
}

inline double make_nan_canary(uint64_t tag) {
    /* Quiet NaN with distinct payload per element */
    uint64_t u = 0x7ff8000000000001ULL | ((tag & 0x0007FFFFFFFFFFFEULL));
    return bits_to_f64(u);
}

inline void fill_lu_matrix(int n, double *a, int ld, uint64_t seed, int kind) {
    g_rng = seed;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double x = rand_uniform(-1, 1);
            if (kind == 0 && i == j) x += x >= 0 ? 2.5 : -2.5;
            else if (kind == 1) x = rand_uniform(-.5, .5);
            a[j * ld + i] = x;
        }
        for (int i = n; i < ld; ++i) a[j * ld + i] = make_nan_canary(j * 10000 + i);
    }
}

inline void fill_spd_matrix(int n, double *a, int ld, uint64_t seed) {
    g_rng = seed;
    std::vector<double> m(n * n), gram(n * n);
    for (auto &x : m) x = rand_uniform(-1, 1);
    if (n) CHECK(!ozaki_cpu_neon_dgemm(OZAKI_COL_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
        n, n, n, 1.0/n, m.data(), n, m.data(), n, 0, gram.data(), n), "SPD generator");
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ld; ++i) {
            double x = make_nan_canary(0x20000000ULL + j * 65536 + i);
            if (i < n) {
                x = .5 * (gram[i + n*j] + gram[j + n*i]) + (i == j ? 1.5 : 0);
                if (i < j) x = make_nan_canary(0x10000000ULL + j * 65536 + i);
            }
            a[i + ld*j] = x;
        }
    }
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double u64_to_unit_signed(uint64_t x) {
    /* Uniform in [-1, 1) with 53-bit mantissa */
    return ((double)(x >> 11) * 0x1.0p-52) - 1.0;
}

inline Z gen_general_entry(int i, int j, uint64_t seed, double im_scale) {
    const uint64_t key = seed ^ ((uint64_t)(uint32_t)i * 0x9e3779b185ebca87ULL)
                              ^ ((uint64_t)(uint32_t)j * 0xc2b2ae3d27d4eb4fULL);
    const double re = u64_to_unit_signed(splitmix64(key));
    const double im = u64_to_unit_signed(splitmix64(key ^ 0x517cc1b727220a95ULL)) * im_scale;
    return {re, im};
}

// A Hermitian fixture with a strictly dominant, real diagonal.
inline Z gen_hpd_entry(int n, int i, int j, uint64_t seed, double im_scale) {
    if (i == j) {
        uint64_t k = seed ^ (uint64_t(i) * 0x2545f4914f6cdd1dULL);
        double jitter = .5 * (u64_to_unit_signed(splitmix64(k)) + 1);
        return {n * 1.5 + 1 + jitter, 0};
    }
    Z v = gen_general_entry(max(i, j), min(i, j), seed, im_scale);
    v.re *= .5;
    v.im *= .5;
    return i > j ? v : z_conj(v);
}

inline void fill_hpd_colmajor(int n, Z *a, int ld, uint64_t seed, double scale) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) a[i + j * ld] = gen_hpd_entry(n, i, j, seed, scale);
}

inline void fill_general_colmajor(int m, int n, Z *a, int ld, uint64_t seed, double scale) {
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            auto v = gen_general_entry(i, j, seed, scale);
            if (i == j) v.re += 2;
            a[i + j * ld] = v;
        }
    }
}

template<class T>
void fill_rhs(int n, int nrhs, T *b, int ld, uint64_t seed) {
    if constexpr (std::is_same_v<T, double>) g_rng = seed;
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) {
            if constexpr (std::is_same_v<T, double>) b[i + j * ld] = rand_uniform(-1, 1);
            else b[i + j * ld] = gen_general_entry(i, j, seed, 1);
        }
        for (int i = n; i < ld; ++i)
            b[i + j * ld] = scalar<T>(make_nan_canary(0x30000000ULL + j * 65536 + i), NAN);
    }
}

template<class T>
bool padding(int rows, int cols, const T *a, const T *b, int ld) {
    for (int j = 0; j < cols; ++j) {
        int i = rows + j * ld;
        if (memcmp(a + i, b + i, (ld - rows) * sizeof(T))) return false;
    }
    return true;
}

template<class T>
bool upper(int n, const T *a, const T *b, int ld) {
    for (int j = 1; j < n; ++j)
        if (memcmp(a + j * ld, b + j * ld, j * sizeof(T))) return false;
    return true;
}

template<class T> double norm_inf(const T *x, int n) {
    double result = 0;
    for (int i = 0; i < n; ++i) {
        const double value = z_cabs(x[i]);
        if (!isfinite(value)) return INFINITY;
        result = max(result, value);
    }
    return result;
}

// Compensate both components of the complex dot product independently.
struct Sum {
    double main = 0, error = 0;
    void add(double x) {
        double t = main + x;
        error += fabs(main) >= fabs(x) ? (main - t) + x : (x - t) + main;
        main = t;
    }
    double residual(double b) const { return (main - b) + error; }
};

template<class T>
double hpl_error(int n, int nrhs, const T *a, int lda, const T *x, int ldx,
                 const T *b, int ldb, bool lower = false) {
    if (!n || !nrhs) return 0;
    std::vector<T> residual(n * nrhs);
    std::vector<double> rows(n);
    auto entry = [&](int i, int j) {
        return lower && i < j ? z_conj(a[j + i * lda]) : a[i + j * lda];
    };
    if constexpr (std::is_same_v<T, double>) {
        std::vector<T> sym(lower ? n * n : 0);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                auto v = entry(i, j);
                rows[i] += fabs(v);
                if (lower) sym[i + j * n] = v;
            }
        }
        for (int r = 0; r < nrhs; ++r) std::copy_n(b + r * ldb, n, residual.data() + r * n);
        if (ozaki_cpu_neon_dgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                n, nrhs, n, 1, lower ? sym.data() : a, lower ? n : lda, x, ldx,
                -1, residual.data(), n)) return INFINITY;
    } else {
        for (int i = 0; i < n; ++i) {
            for (int r = 0; r < nrhs; ++r) {
                Sum re, im;
                for (int j = 0; j < n; ++j) {
                    Z v = entry(i, j);
                    if (!r) rows[i] += z_cabs(v);
                    Z prod = v * x[j + r * ldx];
                    re.add(prod.re);
                    im.add(prod.im);
                }
                Z rhs = b[i + r * ldb];
                residual[i + r * n] = {re.residual(rhs.re), im.residual(rhs.im)};
            }
        }
    }
    double norm = norm_inf(rows.data(), n), worst = 0;
    for (int r = 0; r < nrhs; ++r) {
        double res = norm_inf(residual.data() + r * n, n);
        double den = n * DBL_EPSILON * (norm * norm_inf(x + r * ldx, n) + norm_inf(b + r * ldb, n));
        if (!isfinite(res) || !isfinite(den)) return INFINITY;
        worst = max(worst, den ? res / den : (res ? INFINITY : 0.0));
    }
    return worst;
}

// Keep the real Frobenius metric and the complex epsilon-scaled infinity metric.
template<class T>
double factor_error(int m, int n, const T *a, int lda, const T *lu, int ld, const int *pivots) {
    const bool chol = !pivots;
    constexpr bool real = std::is_same_v<T, double>;
    std::vector<int> perm(m);
    std::iota(perm.begin(), perm.end(), 0);
    if (!chol) {
        for (int k = 0; k < min(m, n); ++k) {
            if (pivots[k] < k || pivots[k] >= m) return INFINITY;
            std::swap(perm[k], perm[pivots[k]]);
        }
    }
    double base = 0, diff = 0;
    for (int i = 0; i < m; ++i) {
        double row = 0, err = 0;
        for (int j = 0; j < n; ++j) {
            T orig = chol && i < j ? z_conj(a[j + i*lda]) : a[perm[i] + j*lda];
            T prod{};
            for (int k = 0; k <= min(i, j); ++k) {
                T l = !chol && i == k ? scalar<T>(1) : lu[i + k*ld];
                T r = chol ? z_conj(lu[j + k*ld]) : lu[k + j*ld];
                prod = prod + l * r;
            }
            double v = z_cabs(orig), d = z_cabs(orig - prod);
            if (!isfinite(d) || !isfinite(v)) return INFINITY;
            // Squaring tiny finite LU entries directly can erase the entire error.
            row = real ? hypot(row, v) : row + v;
            err = real ? hypot(err, d) : err + d;
        }
        base = real ? hypot(base, row) : max(base, row);
        diff = real ? hypot(diff, err) : max(diff, err);
    }
    // Overflow in the reference norm must not turn a wrong factor into a zero error.
    if (!isfinite(base) || !isfinite(diff)) return INFINITY;
    if (!base) return diff ? INFINITY : 0;
    return (diff / base) / (real ? n : max(m, n) * DBL_EPSILON);
}

template<class T>
struct System {
    static constexpr bool real = std::is_same_v<T, double>;
    using Options = std::conditional_t<real, ozaki_solver_options_t, ozaki_zsolver_options_t>;
    using Profile = std::conditional_t<real, ozaki_solver_profile_t, ozaki_zsolver_profile_t>;
    using Ir = std::conditional_t<real, ozaki_ir_options_t, ozaki_zir_options_t>;
    using Info = std::conditional_t<real, ozaki_ir_info_t, ozaki_zir_info_t>;

    int m, n, nrhs, lda, ldb;
    Buffer<T> a, b, factors, x;
    std::vector<int> pivots;
    Options options{};
    Profile profile{};
    Ir ir{};
    Info info{};
    bool chol;

    System(bool lower, int cols, int rhs = 1, int ld = 0, int ldb_ = 0, int rows = 0, bool aligned = true)
        : m(rows ? rows : cols), n(cols), nrhs(rhs), lda(ld ? ld : max(m, 1)),
          ldb(ldb_ ? ldb_ : max(n, 1)), a(lda*n), b(ldb*nrhs), factors(lda*n, aligned),
          x(ldb*nrhs), pivots(min(m, n), -1), chol(lower) {
        if constexpr (real) {
            ozaki_solver_options_init(&options);
            ozaki_ir_options_init(&ir);
        } else {
            ozaki_zsolver_options_init(&options);
            ozaki_zir_options_init(&ir);
        }
    }

    void fill(uint64_t seed, uint64_t rhs_seed, double scale = 1, int kind = 0) {
        if constexpr (real) {
            if (chol) fill_spd_matrix(n, a, lda, seed);
            else fill_lu_matrix(n, a, lda, seed, kind);
        } else {
            if (chol) fill_hpd_colmajor(n, a, lda, seed, scale);
            else fill_general_colmajor(m, n, a, lda, seed, scale);
            for (int j = 0; j < n; ++j) {
                for (int i = m; i < lda; ++i) a[i + j*lda] = {NAN, NAN};
                if (chol) {
                    for (int i = 0; i < j; ++i) {
                        uint64_t tag = splitmix64((uint64_t(j) << 20) | i);
                        a[i + j*lda] = (i+j)%5 ? Z{double(int64_t(tag)), -1e200} : Z{NAN, -0.0};
                    }
                }
            }
        }
        fill_rhs(n, nrhs, b.data, ldb, rhs_seed);
    }

    int factor(Context ctx) {
        factors.copy(a);
        if constexpr (real) {
            if (chol) return ozaki_metal_dpotrf(ctx, n, factors, lda, &options, &profile);
            return ozaki_metal_dgetrf(ctx, n, factors, lda, pivots.data(), &options, &profile);
        } else {
            int lapack = -1;
            int rc = chol ? ozaki_metal_zpotrf(ctx, n, factors, lda, &options, &lapack, &profile)
                          : ozaki_metal_zgetrf(ctx, m, n, factors, lda, pivots.data(), &options, &lapack, &profile);
            CHECK(rc < 0 || lapack == rc, "LAPACK info=%d rc=%d", lapack, rc);
            return rc;
        }
    }

    int solve() {
        x.copy(b);
        if constexpr (real) {
            if (chol) return ozaki_dpotrs(n, nrhs, factors, lda, x, ldb);
            return ozaki_dgetrs(n, nrhs, factors, lda, pivots.data(), x, ldb);
        } else {
            if (chol) return ozaki_metal_zpotrs(n, nrhs, factors, lda, x, ldb);
            return ozaki_metal_zgetrs(n, nrhs, factors, lda, pivots.data(), x, ldb);
        }
    }

    int refine(Context ctx, bool defaults = false) {
        x.copy(b);
        factors.copy(a);
        int rc;
        if constexpr (real) {
            auto run = chol ? ozaki_metal_dposv_ir : ozaki_metal_dgesv_ir;
            rc = run(ctx, n, nrhs, a, lda, x, ldb, defaults ? nullptr : &ir, &info);
        } else {
            auto run = chol ? ozaki_metal_zposv_ir : ozaki_metal_zgesv_ir;
            rc = run(ctx, n, nrhs, a, lda, x, ldb, defaults ? nullptr : &ir, &info);
        }
        CHECK(factors.matches(a), "IR changed A at n=%d", n);
        CHECK(rc ? x.matches(b) : padding(n, nrhs, x.data, b.data, ldb), "IR changed B outside result");
        return rc;
    }

    // Both residual kernels accept contiguous copies of the RHS and solution.
    int packed_residual(const T *solution, const T *rhs, T *r) const {
        if constexpr (real) {
            return ozaki_solver_real_residual_for_test(chol, n, nrhs, a, lda, solution, rhs, r);
        } else {
            auto run = chol ? ozaki_sme_neon_zresidual_herm_lower : ozaki_sme_neon_zresidual_general;
            return run(n, nrhs, a, lda, solution, n, rhs, n, r, n);
        }
    }

    double hpl() const { return hpl_error(n, nrhs, a.data, lda, x.data, ldb, b.data, ldb, chol); }

    void direct(Context ctx, double tolerance, double factor_limit, bool expect4m = false) {
        int rc = factor(ctx);
        CHECK(rc == 0, "%s %dx%d nb=%d s=%d rc=%d", chol ? "Cholesky" : "LU", m, n, options.nb, options.s, rc);
        if (rc) return;
        CHECK(padding(m, n, factors.data, a.data, lda), "factor wrote into padding");
        if (chol) {
            CHECK(upper(n, factors.data, a.data, lda), "Cholesky changed upper triangle");
            if constexpr (!real) for (int j = 0; j < n; ++j) {
                Z diag = factors[j + j*lda];
                CHECK(diag.im == 0 && diag.re > 0 && isfinite(diag.re), "HPD diagonal %d", j);
            }
        } else {
            for (int j = 0; j < min(m, n); ++j)
                CHECK(j <= pivots[j] && pivots[j] < m, "invalid pivot %d at %d", pivots[j], j);
        }
        if constexpr (real) {
            int panel = options.panel_backend ? options.panel_backend : ozaki_cpu_resolve_auto_backend(1);
            CHECK(profile.effective_nb == min(n, options.nb), "panel width %d", profile.effective_nb);
            CHECK(profile.actual_panel_backend == panel && panel, "panel backend %d", profile.actual_panel_backend);
            CHECK(profile.lookahead_overlap_ms >= 0, "negative overlap");
            const bool metal = options.trailing_backend == OZAKI_BACKEND_METAL;
            if (metal && n > options.nb && n - options.nb >= options.gpu_min_trailing)
                CHECK(profile.trailing_gpu_calls > 0, "expected GPU update n=%d", n);
            size_t span = ((n-1) * lda + n) * sizeof(T), page = get_page_size();
            bool nocopy = metal && uintptr_t(factors.data) % page == 0 && span >= page && span % page == 0;
            CHECK(profile.nocopy_active == nocopy, "NoCopy n=%d lda=%d", n, lda);
        } else if (expect4m) {
            CHECK(profile.fell_back_4m_calls > 0, "expected 4M fallback for %dx%d", m, n);
        }
        if (factor_limit) {
            double err = factor_error(m, n, a.data, lda, factors.data, lda, chol ? nullptr : pivots.data());
            CHECK(err <= factor_limit, "factor %dx%d error %.6g > %.6g", m, n, err, factor_limit);
        }
        if (m == n && nrhs) {
            CHECK(!solve() && padding(n, nrhs, x.data, b.data, ldb), "solve failed or wrote into padding");
            double err = hpl();
            CHECK(err <= tolerance, "%s n=%d rhs=%d s=%d nb=%d HPL %.6g > %.6g",
                  chol ? "Cholesky" : "LU", n, nrhs, options.s, options.nb, err, tolerance);
        }
    }
};

struct Counts {
    uint64_t attempts{}, accepted{}, rejected{};
};

template<class T> Counts panel_stats(bool chol, bool reset = true) {
    Counts lu, spd;
    if constexpr (std::is_same_v<T, double>) {
        ozaki_solver_fp32_panel_stats_for_test(&lu.attempts, &lu.accepted, &lu.rejected);
        if (reset) ozaki_solver_fp32_panel_reset_stats_for_test();
        return lu;
    }
    ozaki_zsolver_fp32_stats_for_test(&lu.attempts, &lu.accepted, &lu.rejected,
        &spd.attempts, &spd.accepted, &spd.rejected, reset);
    return chol ? spd : lu;
}

// Small Krylov fixtures have known matrix norms. Recompute the residual for the
// returned X, including the one-dimensional case and the first failed correction.
template<class T> void residual_case(bool chol, int n, int budget, double target) {
    System<T> sys(chol, n);
    T *a = sys.a, *b = sys.b;
    for (int j = 0; j < n; ++j) {
        a[j + j*n] = scalar<T>(3);
        b[j] = scalar<T>(1);
        if (chol) for (int i = 0; i < j; ++i) a[i + j*n] = scalar<T>(make_nan_canary(i + j*n), NAN);
    }
    if constexpr (System<T>::real) {
        if (n == 1) {
            a[0] = .3;
            b[0] = chol ? .7 : .1;
        } else {
            a[1] = 1;
            a[0] = n == 2 ? (chol ? 2 : 6) : 3;
            a[1+n] = n == 2 ? (chol ? 7 : 3) : 4;
            b[1] = n == 2 ? (chol ? -1 : -3) : -2;
        }
    } else {
        if (n == 1) {
            a[0] = {.3, chol ? 0.0 : .1};
            b[0] = {.1, -.7};
        } else {
            if (n == 2) a[0].re = 2;
            else a[1+n].re = 4;
            a[1] = {n == 2 && !chol ? .5 : 1.0, -.5};
            b[1].re = n == 2 && !chol ? -1 : -2;
        }
    }
    if (!chol && n > 1) a[n] = z_conj(a[1]);
    const double na = n == 1 ? z_cabs(a[0]) : max(z_cabs(a[0]), z_cabs(a[1+n])) + z_cabs(a[1]);
    auto &o = sys.ir;
    o.solver_opts.panel_backend = o.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
    if (n <= 2) o.s_factor = o.s_fallback;
    if (n == 64) o.s_factor = 8;
    if (budget) o.max_iters = budget;
    o.target_hpl_err = target;
    panel_stats<T>(chol);
    int rc = sys.refine(nullptr);
    CHECK(!rc, "Krylov n=%d chol=%d rc=%d", n, chol, rc);
    if (rc) return;
    auto &info = sys.info;
    T r[64];
    rc = sys.packed_residual(sys.x, b, r);
    CHECK(!rc, "explicit residual rc=%d", rc);
    if (rc) return;
    double nr = norm_inf(r, n), nb = norm_inf(b, n), nx = norm_inf(sys.x.data, n);
    double s = max(nx, nb);
    double hpl = (nr / s) / (n * DBL_EPSILON * (na * (nx / s) + nb / s));
    CHECK(isfinite(hpl) && fabs(info.final_hpl_err - hpl) <= 4 * DBL_EPSILON * hpl,
          "chol=%d n=%d budget=%d reported %.17g explicit %.17g", chol, n, budget, info.final_hpl_err, hpl);
    if (n == 2) {
        CHECK(info.iterations == budget && (budget == 1 ? hpl > target : hpl == 0),
              "second correction must start from the verified residual");
    } else if (n == 64) {
        bool fallback = target == .001;
        CHECK(panel_stats<T>(chol).accepted && info.fell_back_full_s == fallback &&
              info.used_s_factor == (fallback ? o.s_fallback : o.s_factor) &&
              info.iterations <= budget + 2 * fallback && (fallback || hpl <= target),
              "FP32 acceptance and fallback target=%g HPL=%.17g", target, hpl);
    } else if (n == 4) {
        o.s_factor = o.s_fallback;
        std::vector<T> saved(b, b + n);
        std::fill_n(b, n, T{});
        CHECK(!sys.refine(nullptr) && !info.iterations && !info.final_hpl_err, "zero RHS");
        sys.b.copy(saved.data());
        a[2 + 2*n] = {};
        CHECK(sys.refine(nullptr) == 3, "singular third pivot");
    }
}

// Inject a failure after a compacted step. The exhausted lane and zero column
// must stay isolated. A trial cannot replace a verified iterate without a check.
template<class T, template<class> class Method>
void group_failures() {
    using Ops = ozaki::KrylovOps<T>;
    const T one = scalar<T>(1);
    T b[] = {one, {}, {}, {}, {}, one, one, one};
    for (int failure : {0, 1, 2, 3}) {
        T x[8]{}, r[8];
        std::copy_n(b, 8, r);
        int used[] = {0, 0, 0, 2};
        double errors[] = {1e12, 0, 1e12, 1e12};
        int verifies = 0;
        auto solve = [&](int width, T *) {
            CHECK(width == 2, "only unconverged columns may enter grouped solve");
            return failure == 1 ? -1 : 0;
        };
        auto product = [&](int width, const T *p, T *q) {
            std::copy_n(p, width * 2, q);
            return failure == 2 ? -1 : 0;
        };
        auto residual = [&](int width, const int *indices, const T *trial, T *out) {
            ++verifies;
            CHECK(width == 2 && indices[0] == 0 && indices[1] == 2, "original RHS indices");
            for (int i = 0; i < 2*width; ++i) out[i] = b[2*indices[i/2] + i%2] - trial[i];
            return failure == 3 ? -1 : 0;
        };
        bool ok = ozaki::krylov::refine_group<Ops, Method>(
            2, 4, 1, b, x, r, errors, 2, .01, used, solve, product, residual);
        CHECK(ok == !failure && !used[1] && used[3] == 2, "group status and budget for failure %d", failure);
        CHECK(verifies == (!failure || failure == 3), "failure %d checks=%d", failure, verifies);
        if (!failure) CHECK(!errors[0] && !errors[2] && used[0] == 1 && used[2] == 1, "identity solve");
        for (int i = 0; i < 8; ++i) {
            T want = !failure && i < 6 ? b[i] : T{};
            CHECK(!z_cabs(x[i] - want) && !z_cabs(r[i] - (b[i] - want)), "group X and R %d", i);
        }
    }
}

template<class T> void grouped_case(int budget, bool mixed) {
    constexpr int n = 65;
    for (int rhs : {1, 2, 3, 4, 5, 7, 16}) for (bool chol : {false, true}) {
        System<T> sys(chol, n, rhs, n+2, n+3);
        auto &o = sys.ir;
        o.solver_opts.panel_backend = o.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
        o.s_factor = mixed ? 8 : o.s_fallback;
        o.max_iters = budget;
        o.target_hpl_err = mixed && budget > 1 ? .01 : 1e-6;
        sys.fill(0x7021, 0x1123);
        // A nonzero imaginary subdiagonal exercises conjugation and the HPD norm.
        for (int j = 0; j < n; ++j) {
            for (int i = chol ? j : 0; i < n; ++i) sys.a[i + j*sys.lda] = {};
            sys.a[j + j*sys.lda] = scalar<T>(3);
        }
        sys.a[1] = scalar<T>(1, -.5);
        if (!chol) sys.a[sys.lda] = z_conj(sys.a[1]);
        for (int j = 1; j < rhs; j += 4) std::fill_n(sys.b.data + j * sys.ldb, n, T{});
        if (mixed) {
            // Isolate an exactly solvable column between two independent lanes.
            sys.a[n-1 + (n-1)*sys.lda] = scalar<T>(4);
            for (int j = 2; j < rhs; j += 4) {
                std::fill_n(sys.b.data + j*sys.ldb, n, T{});
                sys.b[n-1 + j*sys.ldb] = scalar<T>(4);
            }
            for (int j = 3; j < rhs; j += 4) {
                double scale = j & 4 ? 1e-100 : 1e100;
                for (int i = 0; i < n; ++i)
                    sys.b[i + j*sys.ldb] = ozaki::KrylovOps<T>::scale(sys.b[i + j*sys.ldb], scale);
            }
        }
        int status = sys.refine(nullptr);
        auto &info = sys.info;
        int fallback = info.fell_back_full_s;
        CHECK(!status && info.iterations <= budget + 2*fallback &&
              info.used_s_factor == (fallback ? o.s_fallback : o.s_factor),
              "grouped solve width %d budget=%d iterations=%d", rhs, budget, info.iterations);
        Buffer<T> x(n*rhs), b(n*rhs), r(n*rhs);
        for (int j = 0; j < rhs; ++j) {
            std::copy_n(sys.x.data + j*sys.ldb, n, x.data + j*n);
            std::copy_n(sys.b.data + j*sys.ldb, n, b.data + j*n);
            if (j%4 == 1) CHECK(!norm_inf(x.data + j*n, n), "zero RHS %d", j);
            if (mixed && j%4 == 2) CHECK(!norm_inf(x.data + j*n, n-1) &&
                !z_cabs(x[n-1 + j*n] - scalar<T>(1)), "converged column %d", j);
        }
        int rc = sys.packed_residual(x, b, r);
        CHECK(!rc, "grouped explicit residual");
        double worst = 0;
        for (int j = 0; j < rhs; ++j) {
            double den = (3 + z_cabs(sys.a[1])) * norm_inf(x.data + j*n, n) + norm_inf(b.data + j*n, n);
            double error = norm_inf(r.data + j*n, n);
            CHECK(isfinite(error) && isfinite(den) && (den || !error), "finite residual column %d", j);
            if (den) worst = max(worst, error / (den * n * DBL_EPSILON));
        }
        CHECK(fabs(worst - sys.info.final_hpl_err) <= 4 * DBL_EPSILON * worst,
              "width=%d chol=%d explicit %.17g reported %.17g", rhs, chol, worst, sys.info.final_hpl_err);
    }
}

// The largest iteration count can belong to an already-converged RHS.
// A later group may still have one step left after the full-width recheck.
template<class T> void independent_column_budgets() {
    constexpr int n = 64, seed = System<T>::real ? 71 : 86;
    constexpr int budget = System<T>::real ? 2 : 4;
    System<T> sys(false, n, System<T>::real ? 5 : 8);
    sys.fill(seed, seed + 4096);
    for (int i = 0; i < n; ++i) {
        T &d = sys.a[i * (n + 1)];
        d = d + scalar<T>(n);
    }
    auto &opt = sys.ir.solver_opts;
    opt.panel_backend = opt.trailing_backend = OZAKI_BACKEND_CPU_NEON;
    sys.ir.max_iters = budget;
    const int rc = sys.refine(nullptr);
    const auto &info = sys.info;
    CHECK(!rc && !info.fell_back_full_s && info.iterations <= budget && info.final_hpl_err <= .01,
          "per-column budget rc=%d fallback=%d steps=%d HPL=%.6g", rc, info.fell_back_full_s,
          info.iterations, info.final_hpl_err);
}

template<class T> void krylov_residuals() {
    group_failures<T, ozaki::krylov::Pcg>();
    group_failures<T, ozaki::krylov::Fgmres>();
    Env mode("OZAKI_IR_KRYLOV");
    // One rounded correction can worsen an already verified solution,
    // even after refactoring at full precision.
    System<T> trial(false, System<T>::real ? 2 : 1);
    if constexpr (System<T>::real) {
        trial.a[0] = trial.a[2] = .1;
        trial.a[1] = 0;
        trial.a[3] = trial.b[0] = .5;
        trial.b[1] = 5;
    } else {
        trial.a[0] = {.1, .1};
        trial.b[0] = {.1, .3};
    }
    auto &o = trial.ir;
    o.solver_opts.panel_backend = o.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
    o.s_factor = o.s_fallback = System<T>::real ? 16 : 18;
    o.max_iters = 1;
    o.target_hpl_err = 1;
    CHECK(!trial.refine(nullptr) && !trial.info.iterations, "initial solution");
    const double best = trial.info.final_hpl_err;
    const T first = trial.x[0];
    o.target_hpl_err = .01;
    for (const char *value : {"classic", "hybrid", "1"}) {
        mode.set(value);
        const bool fallback = System<T>::real && !std::strcmp(value, "1");
        if (fallback) o.s_factor = 9;
        CHECK(!trial.refine(nullptr) && trial.info.fell_back_full_s == fallback &&
              trial.info.iterations == (fallback ? 3 : 1) &&
              trial.info.final_hpl_err == best && !std::memcmp(&first, trial.x.data, sizeof(T)),
              "lost a verified solution in mode %s", value);
    }
    PanelSettings settings;
    mode.set("1");
    independent_column_budgets<T>();
    settings.fp32 = true;
    for (const char *value : {"1", "2", "3"}) {
        mode.set(value);
        grouped_case<T>(2, false);
        grouped_case<T>(1, true);
        grouped_case<T>(4, true);
    }
    CHECK(ozaki_solver_pcg_breakdown_for_test(), "PCG indefinite step must fall back");
    CHECK(ozaki_solver_hpl_extremes_for_test(), "HPL denominator range");
    for (bool chol : {false, true}) {
        mode.set("3");
        for (int n : {1, 2, 4}) residual_case<T>(chol, n, n == 4 ? 0 : 1, .01);
        residual_case<T>(chol, 2, 2, .01);
        mode.set(nullptr);
        for (double target : {.01, .001}) residual_case<T>(chol, 64, chol ? 2 : 1, target);
    }
}

inline int worker_thread_is_live(uint64_t id) {
    thread_act_array_t threads = NULL;
    mach_msg_type_number_t count = 0;
    const mach_port_t self = mach_task_self();
    if (task_threads(self, &threads, &count) != KERN_SUCCESS) return -1;
    int live = 0;
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
        thread_identifier_info_data_t info;
        mach_msg_type_number_t info_count = THREAD_IDENTIFIER_INFO_COUNT;
        if (thread_info(threads[i], THREAD_IDENTIFIER_INFO, (thread_info_t)&info, &info_count) == KERN_SUCCESS &&
            info.thread_id == id) live = 1;
        (void)mach_port_deallocate(self, threads[i]);
    }
    (void)vm_deallocate(self, (vm_address_t)threads, (vm_size_t)count * sizeof(*threads));
    return live;
}

template<class T> bool concurrent_solve(Context ctx, bool chol) {
    constexpr int n = 1024, ldb = n + 3;
    System<T> sys(chol, n, 2, n, ldb);
    const T canary = scalar<T>(-3.25, 7);
    auto expected = [](int i, int j) { return scalar<T>((i+j)%19 - 9, (i+j)%11 - 5); };
    const T off = scalar<T>(1, .5);
    for (int j = 0; j < n; ++j) {
        sys.a[j + j*n] = scalar<T>(j ? (sys.real ? 4.25 : 4.3125) : 4);
        if (j + 1 < n) sys.a[j + 1 + j*n] = off;
        if (chol) std::fill_n(sys.a.data + j*n, j, canary);
        else if (j) sys.a[j - 1 + j*n] = z_conj(off);
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < n; ++i) {
            T rhs = sys.a[i + i*n] * expected(i,j);
            if (i) rhs = rhs + off * expected(i-1,j);
            if (i+1 < n) rhs = rhs + z_conj(off) * expected(i+1,j);
            sys.b[i + j*ldb] = rhs;
        }
        std::fill_n(sys.b.data + j*ldb + n, ldb-n, sys.real ? scalar<T>(-91) : canary);
    }
    sys.options.nb = 128;
    if (sys.real) sys.options.panel_backend = OZAKI_BACKEND_CPU_NEON;
    sys.options.gpu_min_trailing = 1;
    if (sys.factor(ctx) || !sys.profile.trailing_gpu_calls || sys.solve()) return false;
    if (chol && !upper(n, sys.factors.data, sys.a.data, n)) return false;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < n; ++i)
            if (z_cabs(sys.x[i + j*ldb] - expected(i,j)) != 0) return false;
    return padding(n, 2, sys.x.data, sys.b.data, ldb);
}

template<class T> void thread_budget(Context ctx) {
    int budget = ozaki_cpu_thread_budget();
    char err[512]{};
    Context other = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    CHECK(other, "second context %s", err);
    if (!other) return;
    if (System<T>::real)
        CHECK(!ozaki_metal_solver_worker_join_slot_for_test(other), "worker slot held until join");
    else
        CHECK(!ozaki_metal_trim_lock_order_for_test(other), "trim outside the context lock");
    const uint64_t first = ozaki_metal_solver_worker_thread_for_test(ctx);
    const uint64_t second = ozaki_metal_solver_worker_thread_for_test(other);
    if (budget == 1) {
        CHECK(first == 0 && second == 0, "cap=1 must not create lookahead workers");
    } else {
        CHECK(first != 0 && second != 0 && first != second, "each context owns a worker");
        CHECK(worker_thread_is_live(first) == 1 && worker_thread_is_live(second) == 1,
              "both workers idle and alive after their first jobs");
    }

    bool lu = false;
    std::thread caller([&] { lu = concurrent_solve<T>(ctx, false); });
    bool chol = concurrent_solve<T>(other, true);
    caller.join();
    CHECK(lu && chol, "concurrent factorization and backsolve with padding");
    CHECK(ozaki_metal_solver_worker_thread_for_test(ctx) == first &&
          ozaki_metal_solver_worker_thread_for_test(other) == second,
          "each context reuses its worker after factorization");
    ozaki_metal_destroy(other);
    if (budget > 1 && first && second) {
        CHECK(worker_thread_is_live(second) == 0 && worker_thread_is_live(first) == 1,
              "destroying one context joins only its worker");
    }
}

template<class T> void backsolve_inputs() {
    constexpr int n = 4, ld = 2 * n;
    int pivots[n] = {0, 1, 2, 3};
    T factor[n * ld]{}, saved[n * ld]{};
    for (int j = 0; j < n; ++j) factor[j * ld + j] = scalar<T>(2);
    factor[1] = scalar<T>(1);
    for (bool chol : {false, true}) {
        auto solve = [&](T *rhs, const int *piv, int columns = 1) {
            if constexpr (std::is_same_v<T, double>) {
                const int cpu = OZAKI_BACKEND_CPU_NEON;
                return chol ? ozaki_dpotrs_with_backend(n, columns, factor, ld, rhs, ld, cpu)
                            : ozaki_dgetrs_with_backend(n, columns, factor, ld, piv, rhs, ld, cpu);
            } else {
                return chol ? ozaki_metal_zpotrs(n, columns, factor, ld, rhs, ld)
                            : ozaki_metal_zgetrs(n, columns, factor, ld, piv, rhs, ld);
            }
        };
        std::memcpy(saved, factor, sizeof(saved));
        for (int off : {0, 1, n + 1}) {
            CHECK(solve(factor + off, pivots) == -1 && !std::memcmp(saved, factor, sizeof(saved)),
                  "active factor overlap at offset %d", off);
        }
        T *rhs = factor + n;
        if (!chol) {
            int backward[n] = {0, 1, 0, 3};
            CHECK(solve(rhs, backward) == -1 && !std::memcmp(saved, factor, sizeof(saved)),
                  "backwards swap must be rejected before permuting B");
            CHECK(solve(rhs, reinterpret_cast<const int *>(rhs)) == -1 &&
                  !std::memcmp(saved, factor, sizeof(saved)), "pivot/RHS overlap");
            T strided[ld + n]{};
            auto *in_padding = reinterpret_cast<int *>(strided + n);
            std::memcpy(in_padding, pivots, sizeof(pivots));
            strided[n - 1] = strided[ld + n - 1] = scalar<T>(4);
            CHECK(!solve(strided, in_padding, 2) && !std::memcmp(in_padding, pivots, sizeof(pivots)) &&
                  !z_cabs(strided[n-1] - scalar<T>(2)) && !z_cabs(strided[ld+n-1] - scalar<T>(2)),
                  "pivots in RHS padding");
        }
        // Two RHS columns held entirely in padding. The last basis vector
        // avoids the nonzero entry in the leading lower triangle.
        rhs[n - 1] = rhs[ld + n - 1] = scalar<T>(4);
        const T want = scalar<T>(chol ? 1 : 2);
        CHECK(solve(rhs, pivots, 2) == 0 && z_cabs(rhs[n-1] - want) == 0 &&
              z_cabs(rhs[ld+n-1] - want) == 0, "legal padding overlap");
        for (int j = 0; j < n; ++j)
            CHECK(!std::memcmp(saved + j*ld, factor + j*ld, n*sizeof(T)), "factor changed at %d", j);
    }
}

template<class T, class Suite, class Stress>
int run_solver_tests(int argc, char **argv, Suite suite, Stress stress,
                     void (*limits)() = nullptr, void (*cpu)() = nullptr) {
    std::string mode = argc > 1 ? argv[1] : "";
    if (argc > 2 || (!mode.empty() && mode != "--krylov-residual" && mode != "--thread-budget" &&
                     mode != "--stress-2048")) return 2;
    backsolve_inputs<T>();
    if (cpu) cpu();
    if (mode == "--krylov-residual") {
        krylov_residuals<T>();
    } else {
        char error[512]{};
        Context ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, error, sizeof(error));
        if (!ctx) {
            fprintf(stderr, "Could not create Metal context %s\n", error);
            return 1;
        }
        if (mode == "--stress-2048") stress(ctx);
        else {
            if (limits) limits();
            thread_budget<T>(ctx);
            if (mode.empty()) {
                krylov_residuals<T>();
                suite(ctx);
            }
        }
        uint64_t tid = ozaki_metal_solver_worker_thread_for_test(ctx);
        ozaki_metal_destroy(ctx);
        if (tid) CHECK(!worker_thread_is_live(tid), "last context joined its worker");
    }
    printf("%d checks, %d failed\n", g_checks.load(), g_failures.load());
    return g_failures != 0;
}

#endif
