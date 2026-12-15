#ifndef OZAKI_MXP_TEST_H
#define OZAKI_MXP_TEST_H

#include "ozaki_mxp.h"
#include "ozaki_zmxp.h"
#include "../../csrc/ozaki_cpu_threads.h"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

extern "C" {
int ozaki_mxp_bf16_supported_for_test(ozaki_metal_ctx_t *);
int ozaki_mxp_fp8_supported_for_test(ozaki_metal_ctx_t *);
int ozaki_zmxp_bf16_supported_for_test(ozaki_metal_ctx_t *);
int ozaki_zmxp_fp8_supported_for_test(ozaki_metal_ctx_t *);
int ozaki_mxp_clamped_workers_for_test(void);
int ozaki_zmxp_clamped_workers_for_test(void);
int ozaki_mxp_thread_discipline_for_test(double *wait_cpu_ms);
int ozaki_zmxp_thread_discipline_for_test(double *wait_cpu_ms);
void ozaki_mxp_batch_stats_for_test(int *workers, int *waves, int *scalar);
int ozaki_zmxp_accepted_krylov_waves_for_test(void);
int ozaki_mxp_arena_backing_for_test(ozaki_metal_ctx_t *);
int ozaki_zmxp_mapped_workspace_for_test(ozaki_metal_ctx_t *);
}

namespace mxp_test {
using Z = ozaki_complex64_t;
using Context = ozaki_metal_ctx_t;
template<class T> constexpr bool is_z = std::is_same_v<T, Z>;
inline int failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d] " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++mxp_test::failures; \
    } \
} while (0)

class ScopedEnv {
    const char *key;
    bool present;
    std::string saved;
public:
    explicit ScopedEnv(const char *name) : key(name), present(getenv(key) != nullptr) {
        if (present) saved = getenv(key);
    }
    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv &operator=(const ScopedEnv &) = delete;
    void set(const char *value) const {
        const int rc = value ? setenv(key, value, 1) : unsetenv(key);
        CHECK(rc == 0, "set %s=%s", key, value ? value : "(unset)");
    }
    ~ScopedEnv() { set(present ? saved.c_str() : nullptr); }
};

template<class T> struct Api;
template<> struct Api<double> {
    using Options = ozaki_mxp_options_t;
    using Info = ozaki_mxp_info_t;
    static constexpr auto init = ozaki_mxp_options_init;
    static constexpr auto lu = ozaki_metal_dgesv_mxp;
    static constexpr auto chol = ozaki_metal_dposv_mxp;
    static constexpr auto bf16 = ozaki_mxp_bf16_supported_for_test;
    static constexpr auto fp8 = ozaki_mxp_fp8_supported_for_test;
    static constexpr auto discipline = ozaki_mxp_thread_discipline_for_test;
    static constexpr auto clamped = ozaki_mxp_clamped_workers_for_test;
    static constexpr auto resident = "OZAKI_MXP_RESIDENT";
    static constexpr auto prec = "OZAKI_MXP_PREC";
};

template<> struct Api<Z> {
    using Options = ozaki_zmxp_options_t;
    using Info = ozaki_zmxp_info_t;
    static constexpr auto init = ozaki_zmxp_options_init;
    static constexpr auto lu = ozaki_metal_zgesv_mxp;
    static constexpr auto chol = ozaki_metal_zposv_mxp;
    static constexpr auto bf16 = ozaki_zmxp_bf16_supported_for_test;
    static constexpr auto fp8 = ozaki_zmxp_fp8_supported_for_test;
    static constexpr auto discipline = ozaki_zmxp_thread_discipline_for_test;
    static constexpr auto clamped = ozaki_zmxp_clamped_workers_for_test;
    static constexpr auto resident = "OZAKI_ZMXP_RESIDENT";
    static constexpr auto prec = "OZAKI_ZMXP_PREC";
};

// Use one case table only while the C API values match across scalar domains.
constexpr int Auto = OZAKI_MXP_PREC_AUTO, F16 = OZAKI_MXP_PREC_FP16, BF16 = OZAKI_MXP_PREC_BF16;
constexpr int F32 = OZAKI_MXP_PREC_FP32, F8 = OZAKI_MXP_PREC_FP8;
constexpr int Stage2 = OZAKI_MXP_PREC_STAGE2_ONLY, Stage3 = OZAKI_MXP_PREC_STAGE3_ONLY;
constexpr int Forced = OZAKI_MXP_ESCALATE_FORCED, Range = OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT;
constexpr int Nonconverged = OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
static_assert(Auto == OZAKI_ZMXP_PREC_AUTO && F16 == OZAKI_ZMXP_PREC_FP16 &&
              BF16 == OZAKI_ZMXP_PREC_BF16 && F32 == OZAKI_ZMXP_PREC_FP32 && F8 == OZAKI_ZMXP_PREC_FP8 &&
              Stage2 == OZAKI_ZMXP_PREC_STAGE2_ONLY && Stage3 == OZAKI_ZMXP_PREC_STAGE3_ONLY &&
              Forced == OZAKI_ZMXP_ESCALATE_FORCED && Range == OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT &&
              Nonconverged == OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED);

template<class T>
auto options(int precision = Auto, int nb = 0) {
    typename Api<T>::Options opts{};
    Api<T>::init(&opts);
    opts.stage1_prec = precision;
    opts.nb = nb;
    return opts;
}

inline double uniform(uint64_t &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return double((s * 0x2545F4914F6CDD1DULL) >> 11) * 0x1p-52 - 1.0;
}

template<class T>
T scalar(double re, double im = 0) {
    if constexpr (is_z<T>) return {re, im};
    else return re;
}

template<class T>
T draw(uint64_t &s, double scale = 1.0) {
    if constexpr (is_z<T>) return {scale * uniform(s), scale * uniform(s)};
    else return scale * uniform(s);
}

inline double payload(uint64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

inline double magnitude(double x) { return std::abs(x); }
inline double magnitude(Z x) { return std::hypot(x.re, x.im); }
inline double difference(double a, double b) { return std::abs(a - b); }
inline double difference(Z a, Z b) { return std::hypot(a.re - b.re, a.im - b.im); }

// TwoProd + TwoSum. Keep the correction separate until subtracting the RHS.
struct Dot {
    double hi = 0, lo = 0;
    void add(double a, double b) {
        const double p = a * b, e = std::fma(a, b, -p);
        const double s = hi + p, bb = s - hi;
        const double err = (hi - (s - bb)) + (p - bb);
        hi = s;
        lo += err + e;
    }
    double residual(double b) const { return (b - hi) - lo; }
};

// Column-major. The public input and the output each have an independent
// snapshot so repeated precision and storage modes see identical problems.
template<class T>
struct Problem {
    int n, columns, lda, ldb;
    bool chol;
    std::vector<T> a, x, rhs, out, a_work;

    Problem(int size, bool lower, int count = 1, bool padded = false)
        : n(size), columns(count), lda(n + (padded ? 5 : 0)), ldb(n + (padded ? 7 : 0)),
          chol(lower), a(lda * n), x(n * columns), rhs(ldb * columns) {}

    const char *op() const { return chol ? "Chol" : "LU"; }

    void fill(uint64_t &s, double scale = 1, double imag = 1, bool poison_upper = true) {
        const double boost = std::sqrt(double(n)) + (is_z<T> ? 2.5 : 2.0);
        for (int j = 0; j < n; ++j) {
            T *col = a.data() + j * lda;
            if (!chol) {
                for (int i = 0; i < n; ++i) {
                    if constexpr (is_z<T>) col[i] = {uniform(s) * scale, uniform(s) * scale * imag};
                    else col[i] = uniform(s) * scale;
                }
                const double sign = (j & 1) ? -boost : boost;
                if constexpr (is_z<T>) {
                    col[j].re += sign * scale;
                    col[j].im += ((j & 2) ? -0.5 : 0.5) * boost * scale * imag;
                } else col[j] += sign * scale;
                continue;
            }
            col[j] = scalar<T>((n + 2.5 + 0.5 * std::abs(uniform(s))) * scale);
            for (int i = j + 1; i < n; ++i) {
                T &upper = a[i * lda + j];
                if constexpr (is_z<T>) {
                    col[i] = {0.4 * uniform(s) * scale, 0.4 * uniform(s) * scale * imag};
                    upper = {col[i].re, -col[i].im};
                } else upper = col[i] = 0.5 * uniform(s) * scale;
                if (poison_upper)
                    upper = scalar<T>(payload(0x7FF8000000001000ULL + i * 131 + j),
                                      payload(0x7FF8000000008000ULL + i * 97 + j));
            }
        }
    }

    T entry(int i, int j) const {
        if (!chol) return a[j * lda + i];
        T v = i >= j ? a[j * lda + i] : a[i * lda + j];
        if constexpr (is_z<T>) {
            if (i < j) v.im = -v.im;
            if (i == j) v.im = 0;
        }
        return v;
    }

    void compute_rhs() {
        for (int c = 0; c < columns; ++c) {
            for (int i = 0; i < n; ++i) {
                T sum{};
                for (int j = 0; j < n; ++j) {
                    const T v = entry(i, j), w = x[c * n + j];
                    if constexpr (is_z<T>) {
                        sum.re = std::fma(v.re, w.re, std::fma(-v.im, w.im, sum.re));
                        sum.im = std::fma(v.re, w.im, std::fma( v.im, w.re, sum.im));
                    } else sum = std::fma(v, w, sum);
                }
                rhs[c * ldb + i] = sum;
            }
        }
    }

    void random_rhs(uint64_t &s) {
        for (T &v : x) v = draw<T>(s);
        compute_rhs();
    }

    double hpl(int width) const {
        double norm_a = 0, worst = 0;
        for (int i = 0; i < n; ++i) {
            double row = 0;
            for (int j = 0; j < n; ++j) row += magnitude(entry(i, j));
            if (!std::isfinite(row)) return INFINITY;
            norm_a = std::max(norm_a, row);
        }
        for (int c = 0; c < width; ++c) {
            const T *xc = out.data() + c * ldb, *bc = rhs.data() + c * ldb;
            double nr = 0, nx = 0, nb = 0;
            for (int i = 0; i < n; ++i) {
                Dot re, im;
                for (int j = 0; j < n; ++j) {
                    const T v = entry(i, j);
                    if constexpr (is_z<T>) {
                        re.add(v.re, xc[j].re);
                        re.add(-v.im, xc[j].im);
                        im.add(v.re, xc[j].im);
                        im.add(v.im, xc[j].re);
                    } else re.add(v, xc[j]);
                }
                double residual;
                if constexpr (is_z<T>)
                    residual = std::hypot(re.residual(bc[i].re), im.residual(bc[i].im));
                else residual = std::abs(re.residual(bc[i]));
                if (!std::isfinite(residual) || !std::isfinite(magnitude(xc[i]))) return INFINITY;
                nr = std::max(nr, residual);
                nx = std::max(nx, magnitude(xc[i]));
                nb = std::max(nb, magnitude(bc[i]));
            }
            const double denom = n * DBL_EPSILON * (norm_a * nx + nb);
            worst = std::max(worst, denom > 0 ? nr / denom : nr);
        }
        return worst;
    }

    double relative_error(int first = 0, int stride = 1) const {
        double err = 0, norm = 0;
        for (int i = first; i < n; i += stride) {
            err = std::max(err, difference(out[i], x[i]));
            norm = std::max(norm, magnitude(x[i]));
        }
        return err / norm;
    }

    int call(Context *ctx, const typename Api<T>::Options *opts, typename Api<T>::Info &info, int width) {
        // Keep the reference arrays immutable even if a bad driver writes through const.
        a_work = a;
        out = rhs;
        const auto solve = chol ? Api<T>::chol : Api<T>::lu;
        const int rc = solve(ctx, n, width, a_work.data(), lda, out.data(), ldb, opts, &info);
        CHECK(!memcmp(a.data(), a_work.data(), a.size() * sizeof(T)), "%s n=%d A changed", op(), n);
        for (int c = 0; c < columns; ++c) {
            const int first = c < width ? n : 0;
            if (first == ldb) continue;
            const int at = c * ldb + first;
            CHECK(!memcmp(out.data() + at, rhs.data() + at, (ldb - first) * sizeof(T)),
                  "%s n=%d %s column %d changed", op(), n, first ? "padding" : "inactive", c);
        }
        return rc;
    }

    typename Api<T>::Info check(Context *ctx, const typename Api<T>::Options &opts,
                                int stage, double tol = 0.01, int width = 0) {
        if (!width) width = columns;
        typename Api<T>::Info info{};
        const int rc = call(ctx, &opts, info, width);
        const double residual = hpl(width);
        CHECK(rc == 0 && (!stage || info.stage_used == stage) && residual <= tol,
              "%s n=%d nrhs=%d prec=%d rc=%d stage=%d (expected %d) reason=%d HPL=%.3e limit=%.3e",
              op(), n, width, opts.stage1_prec, rc, info.stage_used, stage, info.escalate_reason, residual, tol);
        return info;
    }
};

// Use matched left and right Householder transforms for SPD/HPD, independent
// transforms for LU. Left and right passes intentionally use different products.
template<class T>
void reflect(Problem<T> &p, uint64_t seed, bool right) {
    const int n = p.n;
    std::vector<T> u(n), w(n);
    for (int pass = 0; pass < (is_z<T> ? 10 : 12); ++pass) {
        double ss = 0;
        for (T &v : u) {
            v = draw<T>(seed);
            if constexpr (is_z<T>) ss += v.re * v.re + v.im * v.im;
            else ss += v * v;
        }
        const double beta = 2.0 / ss;
        if (right) {
            std::fill(w.begin(), w.end(), T{});
            for (int j = 0; j < n; ++j) {
                const T *a = p.a.data() + j * p.lda;
                for (int i = 0; i < n; ++i) {
                    if constexpr (is_z<T>) {
                        w[i].re += a[i].re * u[j].re - a[i].im * u[j].im;
                        w[i].im += a[i].re * u[j].im + a[i].im * u[j].re;
                    } else w[i] = std::fma(a[i], u[j], w[i]);
                }
            }
        }
        for (int j = 0; j < n; ++j) {
            T *a = p.a.data() + j * p.lda;
            T s{};
            if (right) {
                if constexpr (is_z<T>) s = {beta * u[j].re, -beta * u[j].im};
                else s = beta * u[j];
            } else {
                for (int i = 0; i < n; ++i) {
                    if constexpr (is_z<T>) {
                        s.re += u[i].re * a[i].re + u[i].im * a[i].im;
                        s.im += u[i].re * a[i].im - u[i].im * a[i].re;
                    } else s = std::fma(u[i], a[i], s);
                }
                if constexpr (is_z<T>) s = {beta * s.re, beta * s.im};
                else s *= beta;
            }
            const T *v = right ? w.data() : u.data();
            for (int i = 0; i < n; ++i) {
                if constexpr (is_z<T>) {
                    a[i].re -= v[i].re * s.re - v[i].im * s.im;
                    a[i].im -= v[i].re * s.im + v[i].im * s.re;
                } else a[i] -= s * v[i];
            }
        }
    }
}

template<class T>
void condition(Problem<T> &p, double kappa, bool bimodal, uint64_t seed) {
    const double log_k = std::log(kappa);
    std::fill(p.a.begin(), p.a.end(), T{});
    for (int i = 0; i < p.n; ++i) {
        const double t = p.n > 1 ? double(i) / (p.n - 1) : 0;
        const double sv = bimodal ? (i < p.n / 2 ? 1 : 1 / kappa) : std::exp(-t * log_k);
        p.a[i * p.lda + i] = scalar<T>(sv);
    }
    reflect(p, seed, false);
    reflect(p, p.chol ? seed : seed ^ 0x9E3779B97F4A7C15ULL, true);
    if (!p.chol) return;
    for (int j = 0; j < p.n; ++j) {
        if constexpr (is_z<T>) p.a[j * p.lda + j].im = 0;
        for (int i = j + 1; i < p.n; ++i) {
            T &lo = p.a[j * p.lda + i], &hi = p.a[i * p.lda + j];
            if constexpr (is_z<T>) {
                lo = {0.5 * (lo.re + hi.re), 0.5 * (lo.im - hi.im)};
                hi = {lo.re, -lo.im};
            } else lo = hi = 0.5 * (lo + hi);
        }
    }
}

// LU scales rows by 10^±40, Cholesky scales both sides by 10^±20.
// Balance x in the latter case to exercise both sets of equations.
template<class T>
void alternating_scale(Problem<T> &p, uint64_t &s) {
    p.fill(s, 1, 1, false);
    for (int j = 0; j < p.n; ++j) {
        const double dj = (j & 1) ? 1e-20 : 1e20;
        for (int i = 0; i < p.n; ++i) {
            T &a = p.a[j * p.lda + i];
            if (p.chol && i < j) {
                a = scalar<T>(payload(0x7FF8000000002000ULL + i * 19 + j),
                              payload(0x7FF8000000003000ULL + i * 23 + j));
                continue;
            }
            const double di = (i & 1) ? 1e-20 : 1e20;
            const double scale = p.chol ? di * dj : ((i & 1) ? 1e-40 : 1e40);
            if constexpr (is_z<T>) a = {a.re * scale, a.im * scale};
            else a *= scale;
        }
    }
    for (int i = 0; i < p.n; ++i) {
        const double scale = p.chol ? ((i & 1) ? 1e20 : 1e-20) : 1;
        const double re = scale * (1 + 0.25 * uniform(s));
        if constexpr (is_z<T>) p.x[i] = {re, scale * (0.25 * uniform(s))};
        else p.x[i] = re;
    }
    p.compute_rhs();
}

template<class T>
void test_escalation(Context *ctx, int stress_n = 512) {
    uint64_t s = 0x55AA55AA13572468ULL;
    const int scaled = stress_n > 512 ? 512 : 256;
    const int ill = stress_n > 512 ? 512 : 384;
    for (bool lower : {false, true}) {
        Problem<T> p(stress_n, lower);
        condition(p, 1e2, false, 0xA001 + lower);
        p.random_rhs(s);
        const auto info = p.check(ctx, options<T>(), 1);
        CHECK(info.escalated_1_to_2 == 0 && info.escalated_2_to_3 == 0 && info.escalate_reason == 0,
              "%s unexpected escalation for kappa=1e2", p.op());
    }
    for (double scale : {1e150, 1e-150}) {
        for (bool lower : {false, true}) {
            Problem<T> p(scaled, lower);
            p.fill(s, scale);
            for (T &x : p.x) {
                const double re = 0.5 + 0.5 * uniform(s);
                if constexpr (is_z<T>) x = {re, 0.5 * uniform(s)};
                else x = re;
            }
            p.compute_rhs();
            p.check(ctx, options<T>(), 1);
            CHECK(p.relative_error() < 1e-12, "%s scale=%.0e relative X error %.3e",
                  p.op(), scale, p.relative_error());
        }
    }
    for (bool lower : {false, true}) {
        Problem<T> p(scaled, lower);
        alternating_scale(p, s);
        auto opts = options<T>();
        opts.solver_opts.nb = opts.solver_opts.gpu_min_trailing = 64;
        const auto info = p.check(ctx, opts, 2);
        CHECK(info.escalate_reason == Range && !info.stage1_prec_used && info.stage1_factor_ms == 0 &&
              info.escalated_1_to_2 == 1 && !info.escalated_2_to_3, "%s range preflight", p.op());
        const double even = p.relative_error(0, 2), odd = p.relative_error(1, 2);
        CHECK(even <= 1e-10 && odd <= 1e-10, "%s alternate-scale errors %.3e, %.3e", p.op(), even, odd);
    }
    for (bool bimodal : {false, true}) {
        for (bool lower : {false, true}) {
            Problem<T> p(ill, lower);
            const double kappa = bimodal ? 1e12 : 1e7;
            condition(p, kappa, bimodal, (bimodal ? 0xE001 : 0xD001) + lower);
            for (T &b : p.rhs) b = draw<T>(s);
            auto opts = options<T>(F16, 64);
            opts.solver_opts.nb = opts.solver_opts.gpu_min_trailing = 64;
            // At 1e7 the complex solver may need the third stage.
            const auto info = p.check(ctx, opts, bimodal ? 3 : (is_z<T> ? 0 : 2));
            CHECK(info.escalated_1_to_2 == 1 && info.stage_used >= 2 && info.stage_used <= 3 &&
                  info.escalated_2_to_3 == (info.stage_used == 3), "%s kappa=%.0e escalation", p.op(), kappa);
            if (!bimodal && info.escalate_reason == Nonconverged)
                CHECK(info.krylov_iters <= 12, "%s late Krylov exit after %d", p.op(), info.krylov_iters);
        }
    }
    if constexpr (is_z<T>) {
        for (bool lower : {false, true}) {
            Problem<T> p(512, lower);
            p.fill(s, 1, 1e-6);
            p.random_rhs(s);
            const auto info = p.check(ctx, options<T>(), 1);
            CHECK(info.gpu_4m_calls > 0, "%s imbalance failed to select 4M", p.op());
        }
    }
}

template<class T>
void test_thread_discipline() {
    const int budget = ozaki_cpu_thread_budget();
    double cpu_ms = -1;
    const int width = Api<T>::discipline(&cpu_ms);
    CHECK(width >= 1 && width <= budget, "worker width %d, cap %d", width, budget);
    CHECK(Api<T>::clamped(), "workers reject a late width change before their barriers");
    CHECK(cpu_ms >= 0 && cpu_ms < 50, "barrier CPU %.3f ms during a 100 ms stall", cpu_ms);
}

template<class T>
void test_contracts(Context *ctx) {
    using A = Api<T>;
    typename A::Options opts{};
    A::init(&opts);
    CHECK(opts.stage1_prec == Auto && opts.stage2_s == 10 && opts.stage3_s == (is_z<T> ? 18 : 16),
          "precision defaults");
    CHECK(opts.max_krylov_iters == 24 && opts.target_hpl_err == 0.01, "convergence defaults");
    CHECK(opts.nb == 0 && opts.solver_opts.nb == 0, "adaptive blocking");
    CHECK(!opts.disable_stage1 && !opts.disable_stage2, "both stages enabled by default");

    T a[] = {scalar<T>(2), T{}, T{}, scalar<T>(2)};
    T b[] = {scalar<T>(1, 0.5), scalar<T>(2, -1), scalar<T>(3), scalar<T>(4, 1)};
    typename A::Info info{};
    CHECK(A::lu(nullptr, 2, 1, a, 2, b, 2, &opts, &info) == -1, "null LU context");
    CHECK(A::chol(nullptr, 2, 1, a, 2, b, 2, &opts, &info) == -1, "null Cholesky context");
    CHECK(A::lu(ctx, -1, 1, a, 2, b, 2, &opts, &info) == -1, "negative n");
    CHECK(A::lu(ctx, 2, -1, a, 2, b, 2, &opts, &info) == -1, "negative nrhs");
    CHECK(A::lu(ctx, 2, 1, a, 1, b, 2, &opts, &info) == -1, "short lda");
    CHECK(A::lu(ctx, 2, 1, a, 2, b, 1, &opts, &info) == -1, "short ldb");
    CHECK(A::lu(ctx, 2, 1, a, 2, a, 2, &opts, &info) == -1, "alias A==B");

    auto bad = opts;
    bad.stage1_prec = 99;
    CHECK(A::lu(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "invalid stage1_prec");
    bad = opts;
    bad.stage2_s = 7;
    CHECK(A::lu(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "invalid stage2_s");
    if constexpr (is_z<T>) {
        CHECK(opts.zgemm_mode == OZAKI_ZMXP_GEMM_AUTO, "default complex mode");
        bad = opts;
        bad.zgemm_mode = 7;
        CHECK(A::lu(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "invalid zgemm_mode");
    }
    bad = opts;
    bad.target_hpl_err = NAN;
    CHECK(A::chol(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "NaN target_hpl_err");
    CHECK(A::lu(ctx, 0, 1, nullptr, 1, nullptr, 1, &opts, &info) == 0, "n=0 LU");
    CHECK(A::chol(ctx, 2, 0, a, 2, nullptr, 2, &opts, &info) == 0, "nrhs=0 Cholesky");

    T zero[2]{};
    CHECK(A::lu(ctx, 2, 1, a, 2, zero, 2, &opts, &info) == 0, "zero RHS LU");
    CHECK(magnitude(zero[0]) == 0 && magnitude(zero[1]) == 0 && info.final_hpl_err == 0,
          "zero RHS exact result");
    if constexpr (is_z<T>) {
        ozaki_zmxp_trim_workspace(ctx);
        ozaki_zmxp_trim_workspace(nullptr);
    }
}

template<class T>
void test_sweep(Context *ctx, uint64_t &s) {
    const int bf16 = Api<T>::bf16(ctx);
    const int sizes[] = {1, 7, is_z<T> ? 33 : 63, 64, is_z<T> ? 127 : 128, 256, 512, 1024};
    for (int n : sizes) {
        const double tol = n < 100 ? std::max(0.01, 1.5 / n) : 0.01;
        for (int nrhs : {1, is_z<T> ? 2 : 3, is_z<T> ? 4 : 5}) {
            if (n >= 512 && nrhs == 4) continue;
            if (n == 1024 && (nrhs == 5 || nrhs == 2)) continue;
            for (bool chol : {false, true}) {
                Problem<T> p(n, chol, nrhs, true);
                p.fill(s);
                p.random_rhs(s);
                for (int c = 0; c < nrhs; ++c) {
                    for (int i = n; i < p.ldb; ++i)
                        p.rhs[c * p.ldb + i] = scalar<T>(payload(0x7FF80000DEAD0000ULL + c * 31 + i),
                                                        payload(0x7FF80000BEEF0000ULL + c * 17 + i));
                }
                for (int prec : {Auto, F16, BF16, F32}) {
                    if ((n == 1024 && prec == Auto) || (prec == BF16 && !bf16 && n > 128)) continue;
                    auto opts = options<T>(prec);
                    const auto info = p.check(ctx, opts, 1, tol);
                    CHECK(info.final_hpl_err <= tol, "%s n=%d prec=%d reported HPL %.3e",
                          p.op(), n, prec, info.final_hpl_err);
                    if constexpr (is_z<T>) {
                        if (n >= 256 && prec == F16) {
                            opts.zgemm_mode = OZAKI_ZMXP_GEMM_4M;
                            CHECK(p.check(ctx, opts, 1, tol).final_hpl_err <= tol, "%s n=%d 4M HPL", p.op(), n);
                        }
                    }
                }
            }
        }
    }
}

template<class T>
void test_trtri(Context *ctx, uint64_t &s) {
    const int bf16 = Api<T>::bf16(ctx);
    for (bool chol : {false, true}) {
        Problem<T> p(1536, chol);
        p.fill(s);
        p.random_rhs(s);
        const char *real_key = chol ? "OZAKI_MXP_CHOL_TRTRI" : "OZAKI_MXP_TRTRI";
        ScopedEnv trtri(is_z<T> ? "OZAKI_ZMXP_TRTRI" : real_key);
        for (int on = is_z<T> ? 0 : 1; on <= 1; ++on) {
            trtri.set(on ? "1" : "0");
            for (int prec : {F16, BF16, F32}) {
                if (prec == BF16 && !bf16) continue;
                p.check(ctx, options<T>(prec, 256), 1);
            }
        }
    }
}

template<class T>
void test_krylov_workspace(Context *ctx) {
    constexpr int n = 1024, nrhs = 16;
    const int bf16 = Api<T>::bf16(ctx);
    CHECK(bf16 >= 0, "BF16 capability probe");
    ScopedEnv resident(Api<T>::resident);
    uint64_t s = is_z<T> ? 0xb649e8ca79aad06dULL : 0x54e561d49082cb35ULL;
    uint64_t extra = 0x4611512347a0cdceULL;
    Problem<T> p(n, false, nrhs, true);
    const T canary = scalar<T>(payload(0x7ff80000dead0001ULL), payload(0x7ff80000beef0002ULL));

    auto prepare_x = [&] {
        for (int c = 0; c < nrhs; ++c) {
            // Leave gaps in groups of four, with active counts 4, 3, 2, 1.
            const double scale = (c == 6 || c == 9 || c == 11 || c == 12 || c >= 14)
                ? 0 : std::ldexp(1.0, c < 5 ? 0 : c - 8);
            for (int i = 0; i < n; ++i) p.x[c * n + i] = draw<T>(c < 5 ? s : extra, scale);
            for (int i = n; i < p.ldb; ++i) {
                const int at = c * p.ldb + i;
                if constexpr (is_z<T>) p.rhs[at] = canary;
                else p.rhs[at] = payload(0x7ff8000030000000ULL + at);
            }
        }
    };
    struct Mode { int prec, width, stage; const char *storage; };
    const Mode modes[] = {{F16, 5, 1, "f16"}, {BF16, 5, 1, "bf16"},
                          {F16, nrhs, 1, "f16"}, {BF16, nrhs, 1, "bf16"}, {F32, nrhs, 1, "f32"},
                          {Stage2, nrhs, 2, "auto"}, {Stage3, nrhs, 3, "auto"}};
    // Reuse the same real X for both factorizations. The complex fixtures
    // have independent X samples after each matrix, preserving the seeds.
    if constexpr (!is_z<T>) prepare_x();
    for (bool chol : {false, true}) {
        p.chol = chol;
        p.fill(s);
        for (int j = 0; j < n; ++j) {
            auto *col = p.a.data() + j * p.lda;
            if constexpr (is_z<T>) {
                if (!chol) std::swap(col[0], col[n - 1]);
                else if (j & 1) col[j].im = -0.0;
            }
            for (int i = n; i < p.lda; ++i) {
                if constexpr (is_z<T>) col[i] = canary;
                else col[i] = payload(0x7ff8000040000000ULL + j * p.lda + i);
            }
        }
        if constexpr (is_z<T>) prepare_x();
        p.compute_rhs();
        for (const auto &mode : modes) {
            if (mode.prec == BF16 && bf16 != 1) continue;
            resident.set(mode.storage);
            auto opts = options<T>(mode.prec);
            const bool first = mode.stage == 1;
            if (first) opts.target_hpl_err = 0.003;
            const auto info = p.check(ctx, opts, mode.stage, opts.target_hpl_err, mode.width);
            CHECK(info.total_ms > 0 && info.stage1_prec_used == (first ? mode.prec : 0) &&
                  info.final_hpl_err <= opts.target_hpl_err, "%s prec=%d stage=%d HPL=%.3e",
                  p.op(), mode.prec, info.stage_used, info.final_hpl_err);
            int waves = -1;
            if constexpr (is_z<T>) {
                waves = ozaki_zmxp_accepted_krylov_waves_for_test();
            } else {
                const int budget = ozaki_cpu_thread_budget();
                const int minimum = !ozaki_cpu_sme_neon_available() && budget > 1 ? 2 : 1;
                int workers = -1, tail = -1;
                ozaki_mxp_batch_stats_for_test(&workers, &waves, &tail);
                CHECK((!first || (workers >= minimum && workers <= budget)) &&
                      tail == (first ? mode.width % 4 : 0),
                      "%s prec=%d workers=%d tail=%d", p.op(), mode.prec, workers, tail);
            }
            CHECK(waves == (first ? mode.width / 4 : 0), "%s prec=%d groups of four=%d", p.op(), mode.prec, waves);
        }
    }
}

template<class T>
void test_failures(Context *ctx, uint64_t &s) {
    enum Fault { ZeroColumn, Negative, Nonreal, NaN, Infinite };
    struct Case { Fault fault; int expected; };
    constexpr Case cases[] = {{ZeroColumn, 18}, {Negative, 20}, {Nonreal, 10}, {NaN, 6}, {Infinite, -1}};
    for (auto [fault, expected] : cases) {
        if (!is_z<T> && (fault == Nonreal || fault == Infinite)) continue;
        Problem<T> p(128, fault != ZeroColumn && fault != Infinite);
        p.fill(s);
        for (int i = 0; i < p.n; ++i)
            p.rhs[i] = fault == Infinite ? scalar<T>(1 + i, -0.5) : scalar<T>(1, p.chol ? 0 : 0.5);
        switch (fault) {
        case ZeroColumn: std::fill_n(p.a.data() + 17 * p.lda, p.n, T{}); break;
        case Negative: p.a[19 * p.lda + 19] = scalar<T>(-5); break;
        case NaN: p.a[5 * p.lda + 5] = scalar<T>(NAN); break;
        case Nonreal:
            if constexpr (is_z<T>) p.a[9 * p.lda + 9].im = 0.25;
            break;
        case Infinite:
            if constexpr (is_z<T>) p.a[3 * p.lda + 7].im = INFINITY;
            break;
        }
        typename Api<T>::Info info{};
        const int rc = p.call(ctx, nullptr, info, 1);
        CHECK(rc == expected, "%s fault=%d expected info=%d got %d", p.op(), int(fault), expected, rc);
        if (fault == Infinite)
            CHECK(!memcmp(p.rhs.data(), p.out.data(), p.n * sizeof(T)), "nonfinite LU changed B");
    }
}

template<class T>
void test_modes(Context *ctx, uint64_t &s) {
    Problem<T> p(128, false);
    p.fill(s);
    p.random_rhs(s);
    for (int prec : {Stage2, Stage3}) {
        const auto info = p.check(ctx, options<T>(prec), prec == Stage2 ? 2 : 3);
        CHECK(!info.stage1_prec_used && info.escalate_reason == Forced && info.final_hpl_err <= 0.01,
              "forced prec=%d reason=%d HPL=%.3e", prec, info.escalate_reason, info.final_hpl_err);
    }
    ScopedEnv precision(Api<T>::prec);
    if constexpr (is_z<T>) {
        {
            ScopedEnv three("OZAKI_ZMXP_3M");
            three.set("0");
            precision.set("fp32");
            const auto info = p.check(ctx, options<T>(), 1);
            CHECK(info.stage1_prec_used == F32 && !info.gpu_3m_calls && info.final_hpl_err <= 0.01,
                  "FP32 with 3M disabled");
        }
        const int fp8 = Api<T>::fp8(ctx);
        CHECK(fp8 == 0 || fp8 == 1, "FP8 capability probe");
        precision.set(fp8 ? "fp8" : nullptr);
        const auto opts = options<T>(fp8 ? Auto : F8);
        const auto lu = p.check(ctx, opts, 1);
        CHECK(lu.stage1_prec_used == (fp8 ? F8 : F16) && lu.final_hpl_err <= 0.01,
              "FP8 request LU precision=%d supported=%d", lu.stage1_prec_used, fp8);
        p.chol = true;
        p.fill(s, 1, 1, false);
        const auto hp = p.check(ctx, opts, 1);
        CHECK(hp.stage1_prec_used == (fp8 ? F8 : F16) && hp.final_hpl_err <= 0.01,
              "FP8 request HPD precision=%d supported=%d", hp.stage1_prec_used, fp8);
    } else {
        auto opts = options<T>();
        opts.disable_stage1 = opts.disable_stage2 = 1;
        CHECK(p.check(ctx, opts, 3).final_hpl_err <= 0.01, "disable stage 1 and stage 2");
        for (int prec : {F32, F16}) {
            precision.set(prec == F32 ? "fp32" : "fp16");
            const auto info = p.check(ctx, options<T>(), 1);
            CHECK(info.stage1_prec_used == prec && info.final_hpl_err <= 0.01, "set precision %d", prec);
        }
    }
}

inline int finish(const char *name) {
    printf("%s checks completed with %d failures\n", name, failures);
    return failures != 0;
}

} // namespace mxp_test
#endif
