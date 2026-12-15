#ifndef OZAKI_METAL_KRYLOV_H
#define OZAKI_METAL_KRYLOV_H

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace __attribute__((visibility("hidden"))) ozaki {
namespace krylov {

// A cycle either produces an update, keeps the last verified solution, or
// returns control to classical refinement. PCG may also lose definiteness
// after one or more useful steps. Verify those steps before falling back.
enum class Step { Solve, Product, Update, Stalled, LostDefiniteness, Stop, Fallback };

struct Scales {
    double a_up, a_down, r_up, r_down, dx;
};

struct Stagnation {
    double initial, previous;
    int slow = 0;

    bool observe(int iteration, double norm, double fraction) {
        slow = norm > 0.75 * previous ? slow + 1 : 0;
        previous = norm;
        return (iteration >= 4 && norm > fraction * initial) || (iteration >= 5 && slow >= 3);
    }
};

template<class Ops>
struct Column {
    using T = typename Ops::Scalar;
    int n;
    double norm_a, max_b, target;
    T *x, *r;
    int max_iters;
    int &used;

    double denominator(bool &finite) const {
        const double max_x = Ops::max_abs(n, x, finite);
        return n * DBL_EPSILON * (norm_a * max_x + max_b);
    }

    bool estimated_convergence(double residual, double denominator) const {
        const double estimate = denominator > 0.0 ? residual / denominator : residual;
        return estimate <= Ops::inner_tolerance * target;
    }
};

// Columns move independently through solve, product and verification. Only
// columns at the same step share a call. Indices always refer to the original
// group so a compacted residual still subtracts the correct right-hand side.
inline constexpr int group_width = 4;

template<class T>
class ActiveColumns {
    int rows, width;
    std::vector<T> input, output;

    template<class Select>
    int gather(Select select, int *indices) const {
        int count = 0;
        for (int i = 0; i < width; ++i)
            if (select(i)) indices[count++] = i;
        return count;
    }

public:
    ActiveColumns(int n, int count) : rows(n), width(count) {
        if (n <= 0 || count <= 0 || count > group_width)
            throw std::invalid_argument("invalid Krylov group dimensions");
        if (count > 1) {
            input.resize(size_t(n) * count);
            output.resize(size_t(n) * count);
        }
    }

    template<class Select, class Source, class Destination, class Apply>
    int apply(Select select, Source source, Destination destination, Apply op) {
        int indices[group_width];
        const int count = gather(select, indices);
        if (!count) return 0;
        if (count == 1) return op(1, indices, source(indices[0]), destination(indices[0]));
        for (int k = 0; k < count; ++k)
            std::copy_n(source(indices[k]), rows, input.data() + size_t(k) * rows);
        int rc = op(count, indices, input.data(), output.data());
        if (!rc) for (int k = 0; k < count; ++k)
            std::copy_n(output.data() + size_t(k) * rows, rows, destination(indices[k]));
        return rc;
    }

    template<class Select, class Source, class Solve>
    int solve(Select select, Source source, Solve op) {
        int indices[group_width];
        const int count = gather(select, indices);
        if (!count) return 0;
        if (count == 1) return op(1, source(indices[0]));
        for (int k = 0; k < count; ++k)
            std::copy_n(source(indices[k]), rows, input.data() + size_t(k) * rows);
        int rc = op(count, input.data());
        if (!rc) for (int k = 0; k < count; ++k)
            std::copy_n(input.data() + size_t(k) * rows, rows, source(indices[k]));
        return rc;
    }
};

template<class Ops>
struct Pcg {
    using T = typename Ops::Scalar;
    std::vector<T> r, z, p, q, update, trial;

    void allocate(int n, int) {
        r.resize(n);
        z.resize(n);
        p.resize(n);
        q.resize(n);
        update.resize(n);
        trial.resize(n);
    }

    T *residual_buffer() { return q.data(); }

    int iteration;
    double rho, denom;
    Stagnation stall;

    T *solve_input() { return z.data(); }
    T *direction() { return p.data(); }

    Step begin(const Column<Ops> &col, Scales s) {
        iteration = 0;
        for (int i = 0; i < col.n; ++i) {
            r[i] = Ops::scale(col.r[i], s.r_down);
            update[i] = {};
            z[i] = Ops::scale(r[i], s.a_up);
        }
        return Step::Solve;
    }

    Step after_solve(const Column<Ops> &col) {
        const int n = col.n;
        const double next = Ops::real_dot(n, r.data(), z.data());
        if (!std::isfinite(next) || next <= 0.0)
            return iteration ? Step::LostDefiniteness : Step::Fallback;
        if (!iteration) {
            std::copy_n(z.data(), n, p.data());
            bool finite = true;
            denom = col.denominator(finite);
            if (!finite) return Step::Fallback;
            const double norm = Ops::norm(n, r.data());
            stall = {norm, norm};
        } else {
            const double beta = next / rho;
            if (!std::isfinite(beta)) return Step::Update;
            for (int i = 0; i < n; ++i) p[i] = Ops::add(z[i], Ops::scale(p[i], beta));
        }
        rho = next;
        return Step::Product;
    }

    Step after_product(const Column<Ops> &col, Scales s) {
        const int n = col.n;
        for (int i = 0; i < n; ++i) q[i] = Ops::scale(q[i], s.a_down);
        const double pq = Ops::real_dot(n, p.data(), q.data());
        const Step breakdown = iteration ? Step::LostDefiniteness : Step::Fallback;
        if (!std::isfinite(pq) || pq <= 0.0) return breakdown;
        const double alpha = rho / pq;
        if (!std::isfinite(alpha)) return breakdown;
        Ops::real_axpy(n, alpha, p.data(), update.data());
        Ops::real_axpy(n, -alpha, q.data(), r.data());
        ++col.used;
        bool finite = true;
        const double maximum = Ops::max_abs(n, r.data(), finite);
        if (!finite) return Step::Fallback;
        if (col.estimated_convergence(maximum * s.r_up, denom) || !maximum || col.used == col.max_iters)
            return Step::Update;
        if (iteration >= 3 && stall.observe(iteration, Ops::norm(n, r.data()), 0.30)) return Step::Stalled;
        ++iteration;
        for (int i = 0; i < n; ++i) z[i] = Ops::scale(r[i], s.a_up);
        return Step::Solve;
    }
};

template<class Ops>
struct Fgmres {
    using T = typename Ops::Scalar;
    static constexpr int restart = 10, max_restart = 64;
    size_t n, ld;
    int m;
    std::vector<T> V, Z, update, trial, H, sn, g, y;
    std::vector<double> cs;

    void allocate(int rows, int budget, int cap = restart) {
        n = rows;
        m = std::min({std::clamp(cap, 1, max_restart), rows, budget});
        ld = m + 1;
        V.resize(ld * n);
        Z.resize(m * n);
        update.resize(n);
        trial.resize(n);
        H.resize(ld * m);
        cs.resize(m);
        sn.resize(m);
        g.resize(ld);
        y.resize(m);
    }

    T *residual_buffer() { return update.data(); }

    // Undo Givens rotations to estimate the infinity norm in the original basis.
    double estimate(int j) const {
        T coeff[max_restart + 1];
        std::fill_n(coeff, j + 1, T{});
        coeff[j + 1] = g[j + 1];
        for (int i = j; i >= 0; --i)
            Ops::inverse(cs[i], sn[i], coeff[i], coeff[i + 1]);
        double maximum = 0;
        for (size_t row = 0; row < n; ++row) {
            T sum{};
            for (int i = 0; i <= j + 1; ++i)
                sum = Ops::accumulate(coeff[i], V[i * n + row], sum);
            maximum = std::max(maximum, Ops::abs(sum));
        }
        return maximum;
    }

    bool back_substitute(int k) {
        for (int i = k - 1; i >= 0; --i) {
            T value = g[i];
            for (int j = i + 1; j < k; ++j)
                value = Ops::subtract_product(value, H[j * ld + i], y[j]);
            const T diag = H[i * ld + i];
            if (!Ops::finite(diag) || Ops::zero(diag)) return false;
            y[i] = Ops::divide(value, diag);
            if (!Ops::finite(y[i])) return false;
        }
        std::fill(update.begin(), update.end(), T{});
        for (int j = 0; j < k; ++j)
            Ops::axpy(n, y[j], Z.data() + j * n, update.data());
        return true;
    }

    int k;
    double beta, denom;
    Stagnation stall;

    T *solve_input() { return Z.data() + k * n; }
    T *direction() { return solve_input(); }

    Step prepare(Scales s) {
        T *z = solve_input();
        for (size_t i = 0; i < n; ++i) z[i] = Ops::scale(V[k*n + i], s.a_up);
        return Step::Solve;
    }

    Step begin(const Column<Ops> &col, Scales s) {
        for (size_t i = 0; i < n; ++i) V[i] = Ops::scale(col.r[i], s.r_down);
        beta = Ops::norm(n, V.data());
        if (!std::isfinite(beta) || beta == 0.0) return Step::Stop;
        const double inv_beta = 1.0 / beta;
        for (size_t i = 0; i < n; ++i) V[i] = Ops::scale(V[i], inv_beta);
        bool finite = true;
        denom = col.denominator(finite);
        if (!finite) return Step::Fallback;
        std::fill(H.begin(), H.end(), T{});
        std::fill(g.begin(), g.end(), T{});
        g[0] = Ops::from_real(beta);
        k = 0;
        stall = {beta, beta};
        return prepare(s);
    }

    Step after_solve(const Column<Ops> &) {
        bool finite = true;
        Ops::max_abs(n, solve_input(), finite);
        return finite ? Step::Product : Step::Fallback;
    }

    Step finish(Step result) {
        return k && back_substitute(k) ? result : Step::Stop;
    }

    bool arnoldi(int j, double &next) {
        T *h = H.data() + j * ld;
        T *w = update.data();

        // Two modified Gram-Schmidt passes. The first assigns h directly
        // so the second adds to the original signed zero.
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i <= j; ++i) {
                const T *v = V.data() + i * n;
                const T value = Ops::dot(n, v, w);
                h[i] = pass ? Ops::add(h[i], value) : value;
                Ops::axpy(n, Ops::negate(value), v, w);
            }
        }
        next = Ops::norm(n, w);
        if (!std::isfinite(next)) return false;
        h[j + 1] = Ops::from_real(next);
        if (next > 0.0) {
            const double inv = 1.0 / next;
            T *v = V.data() + (j + 1) * n;
            for (size_t i = 0; i < n; ++i) v[i] = Ops::scale(w[i], inv);
        }
        for (int i = 0; i < j; ++i) Ops::rotate(cs[i], sn[i], h[i], h[i + 1]);
        return Ops::eliminate(h[j], h[j + 1], cs[j], sn[j], g[j], g[j + 1]);
    }

    Step after_product(const Column<Ops> &col, Scales s) {
        const int j = k;
        for (T &v : update) v = Ops::scale(v, s.a_down);
        double next;
        if (!arnoldi(j, next)) return std::isfinite(next) ? finish(Step::Update) : Step::Fallback;
        ++k;
        ++col.used;
        const double norm = Ops::abs(g[j + 1]);
        if (!std::isfinite(norm)) return Step::Fallback;
        const double inf = norm != 0.0 && next > 0.0 ? estimate(j) : norm;
        if (col.estimated_convergence(inf * s.r_up, denom) || next <= 1e-14 * beta)
            return finish(Step::Update);
        if (stall.observe(j, norm, 0.25)) return finish(Step::Stalled);
        if (k == m || col.used == col.max_iters) return finish(Step::Update);
        return prepare(s);
    }
};

template<class Ops, template<class> class Method, class Solve, class Matvec, class Residual,
         class UnitRecord = std::nullptr_t>
static bool refine_group(
    int n, int width, double norm_a, const typename Ops::Scalar *b,
    typename Ops::Scalar *x, typename Ops::Scalar *r, double *hpl,
    int max_iters, double target, int *used, Solve &solve, Matvec &matvec, Residual &residual,
    bool *accepted = nullptr, UnitRecord record_unit = nullptr) {
    using T = typename Ops::Scalar;
    if (width < 1 || width > group_width) return false;
    if (accepted) std::fill_n(accepted, width, false);
    if (n <= 0 || !std::isfinite(norm_a) || norm_a <= 0.0) return false;
    const size_t bytes = n * sizeof(T);
    const size_t rows = n;
    int exp_a;
    std::frexp(norm_a, &exp_a);
    struct Lane {
        Method<Ops> work;
        Scales scales;
        Step step = Step::Stop;
        double max_b;
        bool pending = false, verify = false, ok = true;
    } lanes[group_width];
    auto column = [&](int i) -> Column<Ops> {
        return {n, norm_a, lanes[i].max_b, target, x + i*rows, r + i*rows, max_iters, used[i]};
    };
    try {
        ActiveColumns<T> batch(n, width);
        for (int i = 0; i < width; ++i) {
            auto &lane = lanes[i];
            bool finite = true;
            lane.max_b = Ops::max_abs(n, b + i*rows, finite);
            if (!finite || !std::isfinite(hpl[i])) lane.ok = false;
            else if (!lane.max_b) {
                std::memset(x + i*rows, 0, bytes);
                std::memset(r + i*rows, 0, bytes);
                hpl[i] = 0;
            } else if (exp_a > 900 || exp_a < -900) lane.ok = false;
            else if (used[i] < max_iters && hpl[i] > target) {
                lane.work.allocate(n, max_iters - used[i]);
                lane.pending = true;
            }
        }

        auto solving = [&](int i) { return lanes[i].step == Step::Solve; };
        auto multiplying = [&](int i) { return lanes[i].step == Step::Product; };
        auto direction = [&](int i) { return lanes[i].work.direction(); };
        auto trial = [&](int i) { return lanes[i].work.trial.data(); };
        auto buffer = [&](int i) { return lanes[i].work.residual_buffer(); };
        auto product = [&](int count, const int *, const T *src, T *dst) { return matvec(count, src, dst); };
        for (int outer = 0; outer < 3; ++outer) {
            bool active = false;
            for (int i = 0; i < width; ++i) {
                auto &lane = lanes[i];
                lane.step = Step::Stop;
                lane.verify = false;
                if (!lane.pending) continue;
                lane.pending = false;
                auto col = column(i);
                bool finite = true;
                double maximum = Ops::max_abs(n, col.r, finite);
                if (!finite || !maximum) continue;
                int exp_r;
                std::frexp(maximum, &exp_r);
                int shift = exp_r - exp_a;
                Scales &s = lane.scales;
                s = {std::ldexp(1., exp_a), std::ldexp(1., -exp_a),
                     std::ldexp(1., exp_r), std::ldexp(1., -exp_r), std::ldexp(1., shift)};
                if (shift > 950 || shift < -950 || !std::isfinite(s.r_down) || !std::isfinite(s.r_up)) {
                    lane.ok = false;
                    continue;
                }
                lane.step = lane.work.begin(col, s);
                active = true;
            }
            if (!active) break;
            while (active) {
                auto rhs = [&](int i) { return lanes[i].work.solve_input(); };
                if (batch.solve(solving, rhs, solve)) return false;
                for (int i = 0; i < width; ++i) {
                    if (solving(i)) lanes[i].step = lanes[i].work.after_solve(column(i));
                }
                if constexpr (std::is_same_v<T, double> && std::is_same_v<Method<Ops>, Fgmres<Ops>> &&
                              !std::is_same_v<UnitRecord, std::nullptr_t>) {
                    if (width == 1 && !used[0] && multiplying(0)) {
                        // beta * dx undoes the normalization of the first preconditioned
                        // direction. A miss leaves Z, V, x, r and the Arnoldi budget intact.
                        const double scale = lanes[0].work.beta * lanes[0].scales.dx;
                        bool finite = std::isfinite(scale);
                        double x_max = 0.0, dx_max = 0.0;
                        for (int j = 0; j < n && finite; ++j) {
                            const double step = scale * direction(0)[j];
                            const double cand = x[j] + step;
                            trial(0)[j] = cand;
                            finite = std::isfinite(step) && std::isfinite(cand);
                            x_max = std::max(x_max, std::abs(x[j]));
                            dx_max = std::max(dx_max, std::abs(step));
                        }
                        // Skip the extra residual read when the unscaled step overshoots
                        // a nonzero iterate (ill-conditioned or weak low-precision factors).
                        const bool bounded_step = (x_max == 0.0) || (dx_max <= 0.5 * x_max);
                        if (finite && bounded_step && std::memcmp(trial(0), x, bytes)) {
                            const int index = 0;
                            if (residual(1, &index, trial(0), buffer(0))) return false;
                            const double next = Ops::error(n, 1, norm_a, trial(0), b, buffer(0));
                            if (std::isfinite(next) && next <= target) {
                                std::memcpy(x, trial(0), bytes);
                                std::memcpy(r, buffer(0), bytes);
                                *hpl = next;
                                ++used[0];
                                if (accepted) *accepted = true;
                                return true;
                            }
                            if (std::isfinite(next) && next < *hpl) record_unit(trial(0), next);
                        }
                    }
                }
                if (batch.apply(multiplying, direction, buffer, product)) return false;
                active = false;
                for (int i = 0; i < width; ++i) {
                    auto &lane = lanes[i];
                    if (multiplying(i)) lane.step = lane.work.after_product(column(i), lane.scales);
                    active |= solving(i);
                }
            }

            // Keep the last verified (x,r,error) together. Loss of definiteness
            // still triggers fallback if rounding erased the entire proposed step.
            for (int i = 0; i < width; ++i) {
                auto &lane = lanes[i];
                if (lane.step == Step::Stop) continue;
                lane.ok = lane.step != Step::Fallback && lane.step != Step::LostDefiniteness;
                if (lane.step == Step::Fallback) continue;
                T *candidate = trial(i);
                auto col = column(i);
                bool finite = true;
                for (int j = 0; j < n; ++j) {
                    candidate[j] = Ops::add(col.x[j], Ops::scale(lane.work.update[j], lane.scales.dx));
                    if (!Ops::finite(candidate[j])) {
                        finite = false;
                        break;
                    }
                }
                lane.verify = finite && std::memcmp(candidate, col.x, bytes);
            }
            auto verifying = [&](int i) { return lanes[i].verify; };
            if (batch.apply(verifying, trial, buffer, residual)) return false;
            for (int i = 0; i < width; ++i) {
                auto &lane = lanes[i];
                if (!lane.verify) continue;
                double next = Ops::error(n, 1, norm_a, trial(i), b + i*rows, buffer(i));
                const double previous = hpl[i];
                if (!std::isfinite(next) || next > previous) continue;
                std::memcpy(x + i*rows, trial(i), bytes);
                std::memcpy(r + i*rows, buffer(i), bytes);
                hpl[i] = next;
                if (next <= target) lane.ok = true;
                else lane.pending = lane.ok && lane.step != Step::Stalled &&
                                    used[i] < max_iters && next <= .5 * previous;
            }
        }
    } catch (const std::bad_alloc &) {
        return false;
    } catch (const std::length_error &) {
        return false;
    }
    bool ok = true;
    for (int i = 0; i < width; ++i) {
        if (accepted) accepted[i] = lanes[i].ok;
        ok &= lanes[i].ok;
    }
    return ok;
}

template<class Ops, template<class> class Method, class Solve, class Matvec, class Residual>
static bool refine(
    int n, double norm_a, const typename Ops::Scalar *b,
    typename Ops::Scalar *x, typename Ops::Scalar *r, double &hpl,
    int max_iters, double target, int &used, Solve &solve, Matvec &matvec, Residual &residual) {
    using T = typename Ops::Scalar;
    auto single_solve = [&](int, T *rhs) { return solve(rhs); };
    auto single_product = [&](int, const T *src, T *dst) { return matvec(src, dst); };
    auto single_check = [&](int, const int *, const T *src, T *dst) { return residual(src, dst); };
    return refine_group<Ops, Method>(n, 1, norm_a, b, x, r, &hpl, max_iters, target, &used,
                                     single_solve, single_product, single_check);
}

} // namespace krylov
} // namespace ozaki

#endif
