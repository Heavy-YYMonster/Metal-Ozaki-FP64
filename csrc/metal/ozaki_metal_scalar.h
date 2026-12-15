#ifndef OZAKI_METAL_SCALAR_H
#define OZAKI_METAL_SCALAR_H

#include "../ozaki_complex_div.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <strings.h>
#include <type_traits>
#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace __attribute__((visibility("hidden"))) ozaki {

// Preserve each scalar type's accumulation order, conjugations and rotations.
template<class T> struct ScalarTraits;

template<> struct ScalarTraits<double> {
    using Scalar = double;
    static constexpr double inner_tolerance = 0.55;

    static double dot(int N, const double *a, const double *b) {
        int i = 0;
        double sum = 0.0;
#if defined(__APPLE__) && defined(__aarch64__)
        float64x2_t d0 = vdupq_n_f64(0.0);
        float64x2_t d1 = vdupq_n_f64(0.0);
        float64x2_t d2 = vdupq_n_f64(0.0);
        float64x2_t d3 = vdupq_n_f64(0.0);
        for (; i + 7 < N; i += 8) {
            d0 = vfmaq_f64(d0, vld1q_f64(a + i),     vld1q_f64(b + i));
            d1 = vfmaq_f64(d1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
            d2 = vfmaq_f64(d2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
            d3 = vfmaq_f64(d3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
        }
        for (; i + 1 < N; i += 2) {
            d0 = vfmaq_f64(d0, vld1q_f64(a + i), vld1q_f64(b + i));
        }
        const float64x2_t s01 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
        sum = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
#endif
        for (; i < N; ++i) {
            sum = std::fma(a[i], b[i], sum);
        }
        return sum;
    }

    static void axpy(int N, double alpha, const double *x, double *y) {
        if (alpha == 0.0) return;
        int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float64x2_t va = vdupq_n_f64(alpha);
        for (; i + 3 < N; i += 4) {
            vst1q_f64(y + i,     vfmaq_f64(vld1q_f64(y + i),     vld1q_f64(x + i),     va));
            vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), vld1q_f64(x + i + 2), va));
        }
        for (; i + 1 < N; i += 2) {
            vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), vld1q_f64(x + i), va));
        }
#endif
        for (; i < N; ++i) {
            y[i] = std::fma(alpha, x[i], y[i]);
        }
    }

    static double real_dot(int n, const double *a, const double *b) { return dot(n, a, b); }
    static void real_axpy(int n, double alpha, const double *x, double *y) { axpy(n, alpha, x, y); }

    static double scale(double x, double a) { return x * a; }
    static double add(double x, double y) { return x + y; }
    static double negate(double x) { return -x; }
    static double abs(double x) { return std::fabs(x); }
    static bool finite(double x) { return std::isfinite(x); }
    static bool zero(double x) { return x == 0.0; }
    static double from_real(double x) { return x; }
    static double divide(double x, double y) { return x / y; }
    static double subtract_product(double x, double a, double b) { return x - a * b; }
    static double accumulate(double a, double b, double sum) { return std::fma(a, b, sum); }

    static void rotate(double c, double s, double &x, double &y) {
        const double first = c * x + s * y;
        y = -s * x + c * y;
        x = first;
    }

    static void inverse(double c, double s, double &x, double &y) {
        const double first = c * x - s * y;
        y = s * x + c * y;
        x = first;
    }

    static bool eliminate(double &x, double &y, double &c, double &s, double &g, double &next) {
        const double norm = std::hypot(x, y);
        if (norm == 0.0 || !std::isfinite(norm)) return false;
        c = x / norm;
        s = y / norm;
        x = c * x + s * y;
        y = 0.0;
        next = -s * g;
        g = c * g;
        return true;
    }
};

template<> struct ScalarTraits<ozaki_complex64_t> {
    using Scalar = ozaki_complex64_t;
    static constexpr double inner_tolerance = 0.65;

    static Scalar add(Scalar a, Scalar b) {
        return {a.re + b.re, a.im + b.im};
    }

    static Scalar sub(Scalar a, Scalar b) {
        return {a.re - b.re, a.im - b.im};
    }

    static Scalar mul(Scalar a, Scalar b) {
        return {
            a.re * b.re - a.im * b.im,
            a.re * b.im + a.im * b.re
        };
    }

    static Scalar conj(Scalar a) {
        return {a.re, -a.im};
    }

    static Scalar divide(Scalar a, Scalar b) {
        return ozaki_z_div(a, b);
    }

    /* Hermitian inner product <u, v> = sum_i conj(u_i) * v_i. */
    static Scalar dot(
        int N, const Scalar *u, const Scalar *v) {
        int i = 0;
        double sr = 0.0, si = 0.0;
#if defined(__APPLE__) && defined(__aarch64__)
        float64x2_t dr0 = vdupq_n_f64(0.0), di0 = vdupq_n_f64(0.0);
        float64x2_t dr1 = vdupq_n_f64(0.0), di1 = vdupq_n_f64(0.0);
        for (; i + 3 < N; i += 4) {
            const float64x2x2_t u0 = vld2q_f64(reinterpret_cast<const double *>(u + i));
            const float64x2x2_t v0 = vld2q_f64(reinterpret_cast<const double *>(v + i));
            const float64x2x2_t u1 = vld2q_f64(reinterpret_cast<const double *>(u + i + 2));
            const float64x2x2_t v1 = vld2q_f64(reinterpret_cast<const double *>(v + i + 2));
            dr0 = vfmaq_f64(vfmaq_f64(dr0, u0.val[0], v0.val[0]), u0.val[1], v0.val[1]);
            di0 = vfmsq_f64(vfmaq_f64(di0, u0.val[0], v0.val[1]), u0.val[1], v0.val[0]);
            dr1 = vfmaq_f64(vfmaq_f64(dr1, u1.val[0], v1.val[0]), u1.val[1], v1.val[1]);
            di1 = vfmsq_f64(vfmaq_f64(di1, u1.val[0], v1.val[1]), u1.val[1], v1.val[0]);
        }
        for (; i + 1 < N; i += 2) {
            const float64x2x2_t u0 = vld2q_f64(reinterpret_cast<const double *>(u + i));
            const float64x2x2_t v0 = vld2q_f64(reinterpret_cast<const double *>(v + i));
            dr0 = vfmaq_f64(vfmaq_f64(dr0, u0.val[0], v0.val[0]), u0.val[1], v0.val[1]);
            di0 = vfmsq_f64(vfmaq_f64(di0, u0.val[0], v0.val[1]), u0.val[1], v0.val[0]);
        }
        sr = vaddvq_f64(vaddq_f64(dr0, dr1));
        si = vaddvq_f64(vaddq_f64(di0, di1));
#endif
        for (; i < N; ++i) {
            const double ur = u[i].re, ui = u[i].im;
            const double vr = v[i].re, vi = v[i].im;
            sr += ur * vr + ui * vi;
            si += ur * vi - ui * vr;
        }
        return {sr, si};
    }

    static void axpy(
        int N, Scalar alpha, const Scalar *x, Scalar *y) {
        if (alpha.re == 0.0 && alpha.im == 0.0) return;
        int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float64x2_t av = vld1q_f64(reinterpret_cast<const double *>(&alpha));
        for (; i + 1 < N; i += 2) {
            const float64x2x2_t xv = vld2q_f64(reinterpret_cast<const double *>(x + i));
            float64x2x2_t yv = vld2q_f64(reinterpret_cast<const double *>(y + i));
            yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], xv.val[0], av, 0), xv.val[1], av, 1);
            yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], xv.val[0], av, 1), xv.val[1], av, 0);
            vst2q_f64(reinterpret_cast<double *>(y + i), yv);
        }
#endif
        for (; i < N; ++i) {
            const double xr = x[i].re, xi = x[i].im;
            y[i].re += (alpha.re * xr - alpha.im * xi);
            y[i].im += (alpha.re * xi + alpha.im * xr);
        }
    }

    static void real_axpy(
        int N, double alpha, const Scalar *x, Scalar *y) {
        if (alpha == 0.0) return;
        double *yd = reinterpret_cast<double *>(y);
        const double *xd = reinterpret_cast<const double *>(x);
        const size_t dN = static_cast<size_t>(N) * 2;
        size_t i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float64x2_t va = vdupq_n_f64(alpha);
        for (; i + 3 < dN; i += 4) {
            vst1q_f64(yd + i,     vfmaq_f64(vld1q_f64(yd + i),     vld1q_f64(xd + i),     va));
            vst1q_f64(yd + i + 2, vfmaq_f64(vld1q_f64(yd + i + 2), vld1q_f64(xd + i + 2), va));
        }
#endif
        for (; i < dN; ++i) {
            yd[i] = std::fma(alpha, xd[i], yd[i]);
        }
    }

    static Scalar scale(Scalar x, double a) { return {x.re * a, x.im * a}; }
    static Scalar negate(Scalar x) { return {-x.re, -x.im}; }
    static double abs(Scalar x) { return std::hypot(x.re, x.im); }
    static bool finite(Scalar x) { return std::isfinite(x.re) && std::isfinite(x.im); }
    static bool zero(Scalar x) { return x.re == 0.0 && x.im == 0.0; }
    static Scalar from_real(double x) { return {x, 0.0}; }
    static Scalar subtract_product(Scalar x, Scalar a, Scalar b) { return sub(x, mul(a, b)); }
    static Scalar accumulate(Scalar a, Scalar b, Scalar sum) { return add(sum, mul(a, b)); }

    static double real_dot(int n, const Scalar *a, const Scalar *b) {
        const Scalar value = dot(n, a, b);
        return std::isfinite(value.im) ? value.re : NAN;
    }

    // Unitary Givens rotation and its adjoint.
    static void rotate(double c, Scalar s, Scalar &x, Scalar &y) {
        const Scalar first = add(scale(x, c), mul(s, y));
        y = subtract_product(scale(y, c), conj(s), x);
        x = first;
    }

    static void inverse(double c, Scalar s, Scalar &x, Scalar &y) {
        const Scalar first = subtract_product(scale(x, c), s, y);
        y = add(mul(conj(s), x), scale(y, c));
        x = first;
    }

    static bool eliminate(Scalar &x, Scalar &y, double &c, Scalar &s, Scalar &g, Scalar &next) {
        const double magnitude = abs(x);
        const double norm = std::hypot(magnitude, y.re);
        if (norm == 0.0 || !std::isfinite(norm)) return false;
        if (magnitude > 0.0) {
            c = magnitude / norm;
            s = scale(x, y.re / (norm * magnitude));
            x = scale(x, norm / magnitude);
        } else {
            c = 0.0;
            s = {1.0, 0.0};
            x = from_real(y.re);
        }
        y = {};
        next = negate(mul(conj(s), g));
        g = scale(g, c);
        return true;
    }
};

// ||r|| / (n eps (||A|| ||x|| + ||b||)). Preserve the normal FP64
// evaluation order. At the range limits, scale the sum and residual by
// powers of two so that overflow or underflow cannot imply convergence.
inline double hpl_error(int n, double a, double x, double b, double r) {
    if (!std::isfinite(a) || !std::isfinite(x) || !std::isfinite(b) || !std::isfinite(r))
        return INFINITY;
    const double eps = n * DBL_EPSILON;
    const double denom = eps * (a * x + b);
    if (std::isnormal(denom)) return r / denom;
    if (r == 0.0) return 0.0;
    if (b == 0.0 && (a == 0.0 || x == 0.0)) return INFINITY;
    int ea, ex, eb, er;
    const double ax = std::frexp(a, &ea) * std::frexp(x, &ex);
    const double mb = std::frexp(b, &eb);
    const double mr = std::frexp(r, &er);
    const int e = ax == 0.0 ? eb : (b == 0.0 ? ea + ex : std::max(ea + ex, eb));
    const double sum = std::scalbn(ax, ea + ex - e) + std::scalbn(mb, eb - e);
    return std::scalbn(mr / (eps * sum), er - e);
}

template<class T>
struct KrylovOps : ScalarTraits<T> {
    using Ops = ScalarTraits<T>;

    static double max_abs(int n, const T *v, bool &finite) {
        finite = true;
        double best = 0.0;
        for (int i = 0; i < n; ++i) {
            const double a = Ops::abs(v[i]);
            if (!std::isfinite(a)) {
                finite = false;
                return INFINITY;
            }
            best = std::max(best, a);
        }
        return best;
    }

    static double norm(int n, const T *v) {
        bool finite;
        const double mx = max_abs(n, v, finite);
        if (!finite || mx == 0.0) return mx;
        const double inv = 1.0 / mx;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const T t = Ops::scale(v[i], inv);
            if constexpr (std::is_same_v<T, double>) {
                sum = std::fma(t, t, sum);
            } else {
                sum = std::fma(t.re, t.re, sum);
                sum = std::fma(t.im, t.im, sum);
            }
        }
        return mx * std::sqrt(sum);
    }

    static double error(int n, int nrhs, double norm_a, const T *x, const T *b, const T *r) {
        if (n <= 0 || nrhs <= 0) return 0.0;
        double worst = 0.0;
        for (int c = 0; c < nrhs; ++c) {
            double nr = 0.0, nx = 0.0, nb = 0.0;
            for (int i = 0; i < n; ++i) {
                const size_t j = static_cast<size_t>(c) * n + i;
                if (!Ops::finite(r[j]) || !Ops::finite(x[j]) || !Ops::finite(b[j])) return INFINITY;
                nr = std::max(nr, Ops::abs(r[j]));
                nx = std::max(nx, Ops::abs(x[j]));
                nb = std::max(nb, Ops::abs(b[j]));
            }
            const double hpl = hpl_error(n, norm_a, nx, nb, nr);
            if (!std::isfinite(hpl)) return INFINITY;
            worst = std::max(worst, hpl);
        }
        return worst;
    }
};

inline int krylov_mode() {
    const char *env = std::getenv("OZAKI_IR_KRYLOV");
    if (!env || env[0] == '\0') return 1; /* auto smart-hybrid default */
    if (strcasecmp(env, "0") == 0 || strcasecmp(env, "off") == 0 ||
        strcasecmp(env, "false") == 0 || strcasecmp(env, "classic") == 0) {
        return 0;
    }
    if (strcasecmp(env, "2") == 0 || strcasecmp(env, "hybrid") == 0) return 2;
    if (strcasecmp(env, "3") == 0 || strcasecmp(env, "pure") == 0) return 3;
    return 1;
}

} // namespace ozaki
#endif
