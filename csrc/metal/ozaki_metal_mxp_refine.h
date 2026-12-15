#ifndef OZAKI_METAL_MXP_REFINE_H
#define OZAKI_METAL_MXP_REFINE_H

#include "ozaki_metal_mxp_pack.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

// The preconditioner reads the chosen resident format but always divides
// by the original FP32 diagonal. The small problems use FP64 arithmetic.
template<class T, class StorageT>
class Triangular {
    using Ops = ScalarTraits<T>;
    using View = Planes<typename StorageT::Element>;
    static constexpr bool z = planar<T>;
    static constexpr int solve_block = z ? 128 : 72;
    static constexpr int chunk = z ? 2 : 4;
    const int n;
    View a;
    Panel d;
    const int *piv;
    PanelStorage<T> vectors, partial;
    Panel x;

    T entry(int i, int j, bool adjoint = false) const {
        auto p = a.at(i, j);
        const double real = StorageT::decode(*p.r);
        if constexpr (!z) return real;
        else {
            const double imag = StorageT::decode(*p.i);
            return {real, adjoint ? -imag : imag};
        }
    }

    T diagonal(int j) const {
        if constexpr (!StorageT::compact) return entry(j, j);
        else if constexpr (z) return {d.r[j], d.i[j]};
        else return d.r[j];
    }

    int small(T *v) const {
        if (piv) for (int i = 0; i < n; ++i) std::swap(v[i], v[piv[i]]);
        for (int j = 0; j < n; ++j) {
            if (!piv) {
                auto diag = diagonal(j);
                if constexpr (z) {
                    if (!(diag.re > 0) || !std::isfinite(diag.re)) return 1;
                    v[j] = {v[j].re / diag.re, v[j].im / diag.re};
                } else {
                    if (!(diag > 0) || !std::isfinite(diag)) return 1;
                    v[j] /= diag;
                }
                if (!Ops::finite(v[j])) return 1;
            } else if (Ops::zero(v[j])) continue;
            for (int i = j + 1; i < n; ++i)
                v[i] = Ops::subtract_product(v[i], entry(i, j), v[j]);
        }
        for (int j = n - 1; j >= 0; --j) {
            auto diag = diagonal(j);
            if (piv) {
                if (!Ops::finite(diag) || Ops::zero(diag)) return 1;
                v[j] = Ops::divide(v[j], diag);
                for (int i = 0; i < j; ++i)
                    v[i] = Ops::subtract_product(v[i], entry(i, j), v[j]);
            } else {
                for (int i = j + 1; i < n; ++i)
                    v[j] = Ops::subtract_product(v[j], entry(i, j, true), v[i]);
                if constexpr (z) v[j] = {v[j].re / diag.re, v[j].im / diag.re};
                else v[j] /= diag;
            }
            if (!Ops::finite(v[j])) return 1;
        }
        return 0;
    }

    // Stream four real columns or two planar columns. The same loaded values
    // update all RHS, with no rounding between columns and no FP16 products.
    template<int Width, int Cols, bool Add>
    void update(int begin, int end, int c, const Panel &output) const {
        // Keep the destination view local while the kernel writes its planes.
        const Panel y = output;
        float wr[Cols][Width], wi[Cols][Width];
        View col[Cols];
        for (int j = 0; j < Cols; ++j) {
            col[j] = a.at(0, c + j);
            for (int lane = 0; lane < Width; ++lane) {
                const auto v = x.at(c + j, lane);
                wr[j][lane] = *v.r;
                if constexpr (z) wi[j][lane] = *v.i;
            }
        }
        int r = begin;
#if defined(__aarch64__)
        auto four = [&](int row) {
            float32x4_t ar[Cols], ai[Cols];
            for (int j = 0; j < Cols; ++j) {
                ar[j] = StorageT::load(col[j].r + row);
                if constexpr (z) ai[j] = StorageT::load(col[j].i + row);
            }
            for (int lane = 0; lane < Width; ++lane) {
                auto p = y.at(row, lane);
                auto re = vld1q_f32(p.r);
                float32x4_t im;
                if constexpr (z) im = vld1q_f32(p.i);
                for (int j = 0; j < Cols; ++j) {
                    const float u = wr[j][lane];
                    re = Add ? vfmaq_n_f32(re, ar[j], u) : vfmsq_n_f32(re, ar[j], u);
                    if constexpr (z) {
                        const float v = wi[j][lane];
                        re = Add ? vfmsq_n_f32(re, ai[j], v) : vfmaq_n_f32(re, ai[j], v);
                        im = Add ? vfmaq_n_f32(im, ar[j], v) : vfmsq_n_f32(im, ar[j], v);
                        im = Add ? vfmaq_n_f32(im, ai[j], u) : vfmsq_n_f32(im, ai[j], u);
                    }
                }
                vst1q_f32(p.r, re);
                if constexpr (z) vst1q_f32(p.i, im);
            }
        };
        if constexpr (Width == 1 && Cols > 1) {
            for (; r + 15 < end; r += 16) {
                four(r);
                four(r + 4);
                four(r + 8);
                four(r + 12);
            }
        }
        for (; r + 7 < end; r += 8) {
            four(r);
            four(r + 4);
        }
        if constexpr (!StorageT::compact || (!z && Cols == 1)) {
            if (r + 3 < end) {
                four(r);
                r += 4;
            }
        }
#endif
        for (; r < end; ++r) {
            for (int lane = 0; lane < Width; ++lane) {
                auto p = y.at(r, lane);
                float re = 0, im = 0;
                for (int j = 0; j < Cols; ++j) {
                    const float ar = StorageT::decode(col[j].r[r]), u = wr[j][lane];
                    if constexpr (z) {
                        const float ai = StorageT::decode(col[j].i[r]), v = wi[j][lane];
                        // Preserve the sequential FP32 subtraction on an odd
                        // row. Compact and private-sum kernels combine pairs.
                        if constexpr (!StorageT::compact && !Add) {
                            *p.r -= ar * u - ai * v;
                            *p.i -= ar * v + ai * u;
                        } else {
                            re += ar * u - ai * v;
                            im += ar * v + ai * u;
                        }
                    } else {
                        if constexpr (Add) *p.r += ar * u;
                        else *p.r -= ar * u;
                    }
                }
                if constexpr (z && (StorageT::compact || Add)) {
                    *p.r += Add ? re : -re;
                    *p.i += Add ? im : -im;
                }
            }
        }
    }

    template<int Width, bool Add>
    void columns(int r0, int r1, int c0, int c1, Panel y) const {
        for (int r = r0; r < r1;) {
            const int end = z && Add && StorageT::compact ? r1 : std::min(r1, r + 2048);
            int c = c0;
            if constexpr (!z)
                for (; c + 3 < c1; c += 4) update<Width, 4, Add>(r, end, c, y);
            for (; c + 1 < c1; c += 2) update<Width, 2, Add>(r, end, c, y);
            if (c < c1) update<Width, 1, Add>(r, end, c, y);
            r = end;
        }
    }

    template<int Width, int Cols, bool Diagonal>
    void subtract_dot(int c, int begin, int end) const {
        View col[Cols];
        for (int j = 0; j < Cols; ++j) col[j] = a.at(0, c + j);
        float sr[Cols][Width] = {}, si[Cols][Width] = {};
        int r = begin;
#if defined(__aarch64__)
        float32x4_t re[Cols][Width][2] = {}, im[Cols][Width][2] = {};
        auto four = [&](int row, int h) {
            float32x4_t ar[Cols], ai[Cols];
            for (int j = 0; j < Cols; ++j) {
                ar[j] = StorageT::load(col[j].r + row);
                if constexpr (z) ai[j] = StorageT::load(col[j].i + row);
            }
            for (int lane = 0; lane < Width; ++lane) {
                const auto p = x.at(row, lane);
                auto u = vld1q_f32(p.r);
                float32x4_t v;
                if constexpr (z) v = vld1q_f32(p.i);
                for (int j = 0; j < Cols; ++j) {
                    auto &real = re[j][lane][h];
                    real = vfmaq_f32(real, ar[j], u);
                    if constexpr (z) {
                        auto &imag = im[j][lane][h];
                        real = vfmaq_f32(real, ai[j], v);
                        imag = vfmsq_f32(vfmaq_f32(imag, ar[j], v), ai[j], u);
                    }
                }
            }
        };
        if constexpr (Cols == 1 && z && !StorageT::compact) {
            for (; r + 3 < end; r += 4) four(r, 0);
        } else {
            for (; r + 7 < end; r += 8) {
                four(r, 0);
                four(r + 4, 1);
            }
            if constexpr (Diagonal && !z) {
                if (r + 3 < end) {
                    four(r, 0);
                    r += 4;
                }
            }
        }
        for (int j = 0; j < Cols; ++j) {
            for (int lane = 0; lane < Width; ++lane) {
                sr[j][lane] = vaddvq_f32(vaddq_f32(re[j][lane][0], re[j][lane][1]));
                if constexpr (z)
                    si[j][lane] = vaddvq_f32(vaddq_f32(im[j][lane][0], im[j][lane][1]));
            }
        }
#endif
        for (; r < end; ++r) {
            for (int j = 0; j < Cols; ++j) {
                const float real = StorageT::decode(col[j].r[r]);
                for (int lane = 0; lane < Width; ++lane) {
                    const auto u = x.at(r, lane);
                    if constexpr (z) {
                        const float imag = StorageT::decode(col[j].i[r]);
                        sr[j][lane] += real * *u.r + imag * *u.i;
                        si[j][lane] += real * *u.i - imag * *u.r;
                    } else sr[j][lane] = std::fma(real, *u.r, sr[j][lane]);
                }
            }
        }
        for (int j = 0; j < Cols; ++j) {
            for (int lane = 0; lane < Width; ++lane) {
                auto v = x.at(c + j, lane);
                *v.r -= sr[j][lane];
                if constexpr (z) *v.i -= si[j][lane];
            }
        }
    }

    template<int Width>
    void adjoint(int c, int end, int begin) const {
        if constexpr (Width == 1 || (z && !StorageT::compact)) {
            for (; c + chunk <= end; c += chunk) subtract_dot<Width, chunk, false>(c, begin, n);
        }
        for (; c < end; ++c) subtract_dot<Width, 1, false>(c, begin, n);
    }

    template<int Width>
    bool diagonal_solve(int start, int end, bool forward) const {
        for (int k = start; k < end; ++k) {
            const int j = forward ? k : end - 1 - (k - start);
            if (!forward && !piv) subtract_dot<Width, 1, true>(j, j + 1, end);
            if (!piv || !forward) {
                const auto col = a.at(j, j);
                const float real = d.r ? d.r[j] : StorageT::decode(*col.r);
                if (!std::isfinite(real) || (!piv && !(real > 0))) return false;
                for (int lane = 0; lane < Width; ++lane) {
                    auto v = x.at(j, lane);
                    if constexpr (z) {
                        if (piv) {
                            const float imag = d.i ? d.i[j] : StorageT::decode(*col.i);
                            if (!std::isfinite(imag) || (real == 0 && imag == 0)) return false;
                            const auto q = Ops::divide({*v.r, *v.i}, {real, imag});
                            *v.r = float(q.re);
                            *v.i = float(q.im);
                        } else {
                            *v.r /= real;
                            *v.i /= real;
                        }
                        if (!std::isfinite(*v.i)) return false;
                    } else {
                        if (real == 0) return false;
                        *v.r /= real;
                    }
                    if (!std::isfinite(*v.r)) return false;
                }
            }
            if (forward) update<Width, 1, false>(j + 1, end, j, x);
            else if (piv) update<Width, 1, false>(start, j, j, x);
        }
        return true;
    }

    // Persistent teams accumulate whole columns in private buffers. Only
    // the rows of the next diagonal block are reduced at each barrier.
    template<int Width>
    bool run() {
        const int workers = team_size(max_workers);
        const bool stream = workers > 1 && n >= 1024;
        int stride = padded(n);
        if (n >= 1024 && !(stride & 255)) stride += 32;
        const Panel parts = stream ? partial.grow(stride, workers * Width) : Panel{};
        bool failed = false;
        alignas(128) std::atomic<int> next{0};
        auto worker = [&](int tid, int nt, TeamBarrier &bar) {
            const bool lazy = stream && nt > 1;
            Panel y = x;
            if (lazy) {
                y = parts.at(0, tid);
                y.ld *= nt;
            }
            int sense = 0;
            auto distribute = [&](int r0, int r1, int c0, int c1, bool trans) {
                if (lazy) {
                    const int step = z && !StorageT::compact && (!trans || c1 - c0 > 128)
                        ? 4 : chunk;
                    for (;;) {
                        const int c = next.fetch_add(step, std::memory_order_relaxed);
                        if (c >= c1) break;
                        const int stop = std::min(c1, c + step);
                        if (trans) adjoint<Width>(c, stop, r0);
                        else columns<Width, true>(r0, r1, c, stop, y);
                    }
                } else {
                    auto direct = [&](int t, int count) {
                        if (trans) {
                            const int lo = c0 + (c1 - c0) * t / count;
                            const int hi = c0 + (c1 - c0) * (t + 1) / count;
                            adjoint<Width>(lo, hi, r0);
                        } else {
                            const int lo = boundary(t, count, r0, r1, z ? 32 : 64);
                            const int hi = boundary(t + 1, count, r0, r1, z ? 32 : 64);
                            columns<Width, false>(lo, hi, c0, c1, x);
                        }
                    };
                    if (nt > 1) direct(tid, nt);
                    else {
                        const bool wide = (trans ? c1 - c0 >= 16 : r1 - r0 >= 256) &&
                            uint64_t(r1 - r0) * (c1 - c0) >= (z ? 16384u : 32768u);
                        parallel<T>(wide ? max_workers : 1, direct);
                    }
                }
                bar.wait_n(sense, nt);
            };
            for (bool fwd : {true, false}) {
                const bool trans = !fwd && !piv;
                const int block = trans && lazy && z && !StorageT::compact && n >= 2048
                    ? 256 : solve_block;
                if (!trans && lazy) {
                    for (int lane = 0; lane < Width; ++lane) {
                        auto p = y.at(0, lane);
                        std::fill_n(p.r, n, 0.f);
                        if constexpr (z) std::fill_n(p.i, n, 0.f);
                    }
                }
                for (int step = 0; step < n; step += block) {
                    const int k = fwd ? step : std::max(0, n - step - block);
                    const int end = fwd ? std::min(n, k + block) : n - step;
                    if (trans && step) distribute(end, n, k, end, true);
                    if (!tid) {
                        if (step && lazy && !trans) {
                            for (int lane = 0; lane < Width; ++lane) {
                                auto v = x.at(0, lane);
                                for (int t = 0; t < nt; ++t) {
                                    auto p = parts.at(0, lane * nt + t);
                                    for (int i = k; i < end; ++i) {
                                        v.r[i] -= p.r[i];
                                        if constexpr (z) v.i[i] -= p.i[i];
                                    }
                                }
                            }
                        }
                        failed = !diagonal_solve<Width>(k, end, fwd);
                        next.store(trans ? std::max(0, k - block) : k, std::memory_order_relaxed);
                    }
                    bar.wait_n(sense, nt);
                    if (failed) return;
                    if (fwd && end < n) distribute(end, n, k, end, false);
                    else if (!fwd && piv && k) distribute(0, k, k, end, false);
                }
                // Complete all reads of the last forward status before the
                // first backward result is published.
                if (fwd) bar.wait_n(sense, nt);
            }
        };
        if (!fixed_team(workers, worker)) {
            TeamBarrier serial;
            worker(0, 1, serial);
        }
        return !failed;
    }

    template<int Width>
    int solve(T *rhs) {
        double up[Width];
        x = vectors.grow(n, Width);
        for (int lane = 0; lane < Width; ++lane) {
            auto p = x.at(0, lane);
            T *b = rhs + size_t(lane) * n;
            double peak = 0;
            for (int i = 0; i < n; ++i) {
                if (!Ops::finite(b[i])) return 1;
                if constexpr (z) peak = std::max({peak, std::abs(b[i].re), std::abs(b[i].im)});
                else peak = std::max(peak, std::abs(b[i]));
            }
            int exp = 0;
            std::frexp(peak, &exp);
            const double down = std::ldexp(1.0, -exp);
            up[lane] = std::ldexp(1.0, exp);
            if (!std::isfinite(down) || !std::isfinite(up[lane])) return 1;
            for (int i = 0; i < n; ++i) {
                if constexpr (z) {
                    p.r[i] = float(b[i].re * down);
                    p.i[i] = float(b[i].im * down);
                } else p.r[i] = float(b[i] * down);
            }
            if (piv) {
                for (int i = 0; i < n; ++i) {
                    std::swap(p.r[i], p.r[piv[i]]);
                    if constexpr (z) std::swap(p.i[i], p.i[piv[i]]);
                }
            }
        }
        if (!run<Width>()) return 1;
        for (int lane = 0; lane < Width; ++lane) {
            const auto p = x.at(0, lane);
            T *b = rhs + size_t(lane) * n;
            for (int i = 0; i < n; ++i) {
                if constexpr (z) b[i] = {p.r[i] * up[lane], p.i[i] * up[lane]};
                else b[i] = p.r[i] * up[lane];
                if (!Ops::finite(b[i])) return 1;
            }
        }
        return 0;
    }

public:
    Triangular(int rows, View factor, Panel diag, const int *ipiv)
        : n(rows), a(factor), d(diag), piv(ipiv) {}

    int operator()(int count, T *rhs) {
        if (n < (z ? (StorageT::compact ? 0 : 256) : 512)) {
            for (int i = 0; i < count; ++i) if (small(rhs + size_t(i) * n)) return 1;
            return 0;
        }
        // An active group shrinks as columns converge. Only solve its live lanes.
        switch (count) {
        case 1: return solve<1>(rhs);
        case 2: return solve<2>(rhs);
        case 3: return solve<3>(rhs);
        case 4: return solve<4>(rhs);
        default: return 1;
        }
    }
};

#if defined(__aarch64__)
// Each strip shares the columns of A across the active right-hand sides.
// Symmetric and Hermitian products visit only the supplied lower triangle.
struct RealStrip {
    int N;
    size_t ld;
    const double *A, *x;
};

template<int Cols, int Width>
static inline void symmetric_strip(
    const RealStrip &ctx, int j, int rb, int re,
    double *const (&y)[Width], double (*dots)[Width]) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const double *cols[Cols];
    float64x2_t weights[Cols][Width];
    float64x2_t d0[Cols][Width]{}, d1[Width]{};
    for (int c = 0; c < Cols; ++c) {
        cols[c] = ctx.A + static_cast<size_t>(j + c) * ctx.ld;
        for (int rhs = 0; rhs < Width; ++rhs) weights[c][rhs] = vdupq_n_f64(ctx.x[rhs * xs + j + c]);
    }
    int i = rb;
    for (; i + 3 < re; i += 4) {
        float64x2_t a0[Cols], a1[Cols];
        for (int c = 0; c < Cols; ++c) {
            a0[c] = vld1q_f64(cols[c] + i);
            a1[c] = vld1q_f64(cols[c] + i + 2);
        }
        for (int rhs = 0; rhs < Width; ++rhs) {
            const double *const x = ctx.x + rhs * xs + i;
            const float64x2_t x0 = vld1q_f64(x), x1 = vld1q_f64(x + 2);
            double *const yr = y[rhs] + i;
            float64x2_t y0 = vld1q_f64(yr), y1 = vld1q_f64(yr + 2);
            for (int c = 0; c < Cols; ++c) {
                y0 = vfmaq_f64(y0, a0[c], weights[c][rhs]);
                y1 = vfmaq_f64(y1, a1[c], weights[c][rhs]);
                d0[c][rhs] = vfmaq_f64(d0[c][rhs], a0[c], x0);
                if (Cols == 1) {
                    d1[rhs] = vfmaq_f64(d1[rhs], a1[c], x1);
                } else {
                    d0[c][rhs] = vfmaq_f64(d0[c][rhs], a1[c], x1);
                }
            }
            vst1q_f64(yr, y0);
            vst1q_f64(yr + 2, y1);
        }
    }
    if (Cols == 4 && i + 1 < re) {
        float64x2_t a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = vld1q_f64(cols[c] + i);
        for (int rhs = 0; rhs < Width; ++rhs) {
            const float64x2_t xv = vld1q_f64(ctx.x + rhs * xs + i);
            float64x2_t yv = vld1q_f64(y[rhs] + i);
            for (int c = 0; c < Cols; ++c) {
                yv = vfmaq_f64(yv, a[c], weights[c][rhs]);
                d0[c][rhs] = vfmaq_f64(d0[c][rhs], a[c], xv);
            }
            vst1q_f64(y[rhs] + i, yv);
        }
        i += 2;
    }
    for (int c = 0; c < Cols; ++c) {
        for (int rhs = 0; rhs < Width; ++rhs) {
            const float64x2_t v = (Cols == 1) ? vaddq_f64(d0[c][rhs], d1[rhs]) : d0[c][rhs];
            dots[c][rhs] += vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
        }
    }
    for (; i < re; ++i) {
        double a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = cols[c][i];
        for (int rhs = 0; rhs < Width; ++rhs) {
            const double xi = ctx.x[rhs * xs + i];
            double value = y[rhs][i];
            for (int c = 0; c < Cols; ++c) {
                value = std::fma(a[c], ctx.x[rhs * xs + j + c], value);
                dots[c][rhs] = std::fma(a[c], xi, dots[c][rhs]);
            }
            y[rhs][i] = value;
        }
    }
}

template<int Cols, int Width>
static inline void general_strip(
    const RealStrip &ctx, int j, int rb, int re, double *const (&y)[Width]) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const double *cols[Cols];
    double weights[Cols][Width];
    for (int c = 0; c < Cols; ++c) {
        cols[c] = ctx.A + static_cast<size_t>(j + c) * ctx.ld;
        for (int rhs = 0; rhs < Width; ++rhs) weights[c][rhs] = ctx.x[rhs * xs + j + c];
    }
    int i = rb;
    for (; i + 3 < re; i += 4) {
        float64x2_t a0[Cols], a1[Cols];
        for (int c = 0; c < Cols; ++c) {
            a0[c] = vld1q_f64(cols[c] + i);
            a1[c] = vld1q_f64(cols[c] + i + 2);
        }
        for (int rhs = 0; rhs < Width; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0) continue;
            double *const dest = y[rhs] + i;
            float64x2_t y0 = vld1q_f64(dest), y1 = vld1q_f64(dest + 2);
            for (int c = 0; c < Cols; ++c) {
                y0 = vfmaq_n_f64(y0, a0[c], weights[c][rhs]);
                y1 = vfmaq_n_f64(y1, a1[c], weights[c][rhs]);
            }
            vst1q_f64(dest, y0);
            vst1q_f64(dest + 2, y1);
        }
    }
    if (i + 1 < re) {
        float64x2_t a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = vld1q_f64(cols[c] + i);
        for (int rhs = 0; rhs < Width; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0) continue;
            double *const dest = y[rhs] + i;
            float64x2_t value = vld1q_f64(dest);
            for (int c = 0; c < Cols; ++c) value = vfmaq_n_f64(value, a[c], weights[c][rhs]);
            vst1q_f64(dest, value);
        }
        i += 2;
    }
    if (i < re) {
        double a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = cols[c][i];
        for (int rhs = 0; rhs < Width; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0) continue;
            double value = y[rhs][i];
            for (int c = 0; c < Cols; ++c) value = std::fma(a[c], weights[c][rhs], value);
            y[rhs][i] = value;
        }
    }
}

template<int Width>
static void real_columns(const RealStrip &ctx, int j0, int j1, double *output,
                         size_t stride, bool lower) {
    const size_t xs = ctx.N;
    double *y[Width];
    for (int rhs = 0; rhs < Width; ++rhs) y[rhs] = output + rhs * stride;
    if (!lower) {
        for (int rb = 0; rb < ctx.N; rb += 2048) {
            const int re = std::min(rb + 2048, ctx.N);
            int j = j0;
            for (; j + 3 < j1; j += 4) general_strip<4, Width>(ctx, j, rb, re, y);
            for (; j < j1; ++j) general_strip<1, Width>(ctx, j, rb, re, y);
        }
        return;
    }
    double dots[16][Width]{};
    for (int j = j0; j < j1; ++j) {
        const double *const col = ctx.A + static_cast<size_t>(j) * ctx.ld;
        for (int i = j + 1; i < j1; ++i) {
            const double a = col[i];
            for (int rhs = 0; rhs < Width; ++rhs) {
                const double *const x = ctx.x + rhs * xs;
                y[rhs][i] = std::fma(a, x[j], y[rhs][i]);
                dots[j - j0][rhs] = std::fma(a, x[i], dots[j - j0][rhs]);
            }
        }
    }
    for (int rb = j1; rb < ctx.N; rb += 2048) {
        const int re = std::min(rb + 2048, ctx.N);
        int j = j0;
        for (; j + 3 < j1; j += 4) symmetric_strip<4, Width>(ctx, j, rb, re, y, dots + (j - j0));
        for (; j < j1; ++j) symmetric_strip<1, Width>(ctx, j, rb, re, y, dots + (j - j0));
    }
    for (int j = j0; j < j1; ++j) {
        const double diag = ctx.A[static_cast<size_t>(j) * ctx.ld + j];
        for (int rhs = 0; rhs < Width; ++rhs) {
            y[rhs][j] = std::fma(diag, ctx.x[rhs * xs + j], y[rhs][j] + dots[j - j0][rhs]);
        }
    }
}

struct ComplexStrip {
    int n, count;
    const Complex *A, *x;
    int lda;
};

static inline void complex_apply(
    float64x2x2_t &y, const float64x2x2_t &a, float64x2_t x) {
    y.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y.val[0], a.val[0], x, 0), a.val[1], x, 1);
    y.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y.val[1], a.val[0], x, 1), a.val[1], x, 0);
}

static void complex_herm_cols(
    const ComplexStrip &ctx, int begin, int end, Complex *y) {
    const size_t n = static_cast<size_t>(ctx.n);
    for (int j = begin; j < end; ++j) {
        const auto *aj = ctx.A + static_cast<size_t>(j) * ctx.lda;
        const double diag = aj[j].re;
        float64x2_t xj[krylov::group_width];
        float64x2_t dr[krylov::group_width][2] = {}, di[krylov::group_width][2] = {};
        for (int c = 0; c < ctx.count; ++c) {
            const size_t k = static_cast<size_t>(c) * n + j;
            y[k].re += diag * ctx.x[k].re;
            y[k].im += diag * ctx.x[k].im;
            xj[c] = vld1q_f64(reinterpret_cast<const double *>(ctx.x + k));
        }
        if (j + 1 == ctx.n) continue;
        const auto update_pair = [&](int i, int h) {
            const auto av = vld2q_f64(reinterpret_cast<const double *>(aj + i));
            for (int c = 0; c < ctx.count; ++c) {
                const size_t k = static_cast<size_t>(c) * n + i;
                const auto xv = vld2q_f64(reinterpret_cast<const double *>(ctx.x + k));
                auto yv = vld2q_f64(reinterpret_cast<const double *>(y + k));
                complex_apply(yv, av, xj[c]);
                vst2q_f64(reinterpret_cast<double *>(y + k), yv);
                dr[c][h] = vfmaq_f64(vfmaq_f64(dr[c][h], av.val[0], xv.val[0]), av.val[1], xv.val[1]);
                di[c][h] = vfmsq_f64(vfmaq_f64(di[c][h], av.val[0], xv.val[1]), av.val[1], xv.val[0]);
            }
        };
        // The scalar Hermitian kernel keeps independent accumulators for the
        // two row pairs. Merge them before the final pair and scalar odd row.
        int i = j + 1;
        for (; i + 3 < ctx.n; i += 4) {
            update_pair(i, 0);
            update_pair(i + 2, 1);
        }
        for (int c = 0; c < ctx.count; ++c) {
            dr[c][0] = vaddq_f64(dr[c][0], dr[c][1]);
            di[c][0] = vaddq_f64(di[c][0], di[c][1]);
        }
        if (i + 1 < ctx.n) {
            update_pair(i, 0);
            i += 2;
        }
        for (int c = 0; c < ctx.count; ++c) {
            double sr = vaddvq_f64(dr[c][0]), si = vaddvq_f64(di[c][0]);
            const size_t offset = static_cast<size_t>(c) * n;
            if (i < ctx.n) {
                const double ar = aj[i].re, ai = aj[i].im;
                const double xr = vgetq_lane_f64(xj[c], 0), xi = vgetq_lane_f64(xj[c], 1);
                const auto xv = ctx.x[offset + i];
                y[offset + i].re += (ar * xr - ai * xi);
                y[offset + i].im += (ar * xi + ai * xr);
                sr += (ar * xv.re + ai * xv.im);
                si += (ar * xv.im - ai * xv.re);
            }
            y[offset + j].re += sr;
            y[offset + j].im += si;
        }
    }
}

template <bool Pair>
static void complex_gen_col(
    const ComplexStrip &ctx, int j, Complex *y) {
    const size_t n = static_cast<size_t>(ctx.n);
    const auto *a = ctx.A + static_cast<size_t>(j) * ctx.lda;
    float64x2_t x0[krylov::group_width], x1[krylov::group_width];
    bool active[krylov::group_width];
    bool any_active = false;
    for (int c = 0; c < ctx.count; ++c) {
        const auto *x = ctx.x + static_cast<size_t>(c) * n + j;
        x0[c] = vld1q_f64(reinterpret_cast<const double *>(x));
        if constexpr (Pair) x1[c] = vld1q_f64(reinterpret_cast<const double *>(x + 1));
        active[c] = Pair || x->re != 0.0 || x->im != 0.0;
        any_active |= active[c];
    }
    if (!any_active) return;
    int i = 0;
    for (; i + 1 < ctx.n; i += 2) {
        const auto a0 = vld2q_f64(reinterpret_cast<const double *>(a + i));
        float64x2x2_t a1;
        if constexpr (Pair) a1 = vld2q_f64(reinterpret_cast<const double *>(a + ctx.lda + i));
        for (int c = 0; c < ctx.count; ++c) {
            if (!active[c]) continue;
            double *p = reinterpret_cast<double *>(y + static_cast<size_t>(c) * n + i);
            auto v = vld2q_f64(p);
            complex_apply(v, a0, x0[c]);
            if constexpr (Pair) complex_apply(v, a1, x1[c]);
            vst2q_f64(p, v);
        }
    }
    if (i < ctx.n) {
        for (int c = 0; c < ctx.count; ++c) {
            if (!active[c]) continue;
            const size_t off = static_cast<size_t>(c) * n;
            const auto x = ctx.x[off + j];
            double r = a[i].re * x.re - a[i].im * x.im;
            double s = a[i].re * x.im + a[i].im * x.re;
            if constexpr (Pair) {
                const auto v = ctx.x[off + j + 1];
                const auto b = a[ctx.lda + i];
                r += (b.re * v.re - b.im * v.im);
                s += (b.re * v.im + b.im * v.re);
            }
            y[off + i].re += r;
            y[off + i].im += s;
        }
    }
}

// A fixed RHS count lets the compiler hoist the weights for each column pair.
// The Hermitian and single-column residual paths keep their own traversal.
template<int Width>
static void complex_columns(ComplexStrip ctx, int j, int end, Complex *y) {
    ctx.count = Width;
    for (; j + 1 < end; j += 2) complex_gen_col<true>(ctx, j, y);
    if (j < end) complex_gen_col<false>(ctx, j, y);
}
#endif

// Krylov products use the scaled matrix, while verification always forms
// B - A*X in FP64 with the original matrix and original column indices.
template<class T>
class Matrix {
    using Ops = ScalarTraits<T>;
    int n;
    const T *a;
    int lda;
    bool lower;
    int exponent;
    std::vector<T> partials, scaled, zeros;

    void columns(int count, int j0, int j1, const T *x, T *y, size_t stride) const {
#if defined(__aarch64__)
        if constexpr (planar<T>) {
            const ComplexStrip ctx{n, count, a, x, lda};
            if (lower) return complex_herm_cols(ctx, j0, j1, y);
            switch (count) {
            case 1: complex_columns<1>(ctx, j0, j1, y); break;
            case 2: complex_columns<2>(ctx, j0, j1, y); break;
            case 3: complex_columns<3>(ctx, j0, j1, y); break;
            case 4: complex_columns<4>(ctx, j0, j1, y); break;
            }
        } else {
            const RealStrip ctx{n, size_t(lda), a, x};
            switch (count) {
            case 1: real_columns<1>(ctx, j0, j1, y, stride, lower); break;
            case 2: real_columns<2>(ctx, j0, j1, y, stride, lower); break;
            case 3: real_columns<3>(ctx, j0, j1, y, stride, lower); break;
            case 4: real_columns<4>(ctx, j0, j1, y, stride, lower); break;
            }
        }
#else
        for (int c = 0; c < count; ++c, y += stride, x += n) {
            for (int j = j0; j < j1; ++j) {
                const T *col = a + size_t(j) * lda;
                for (int i = lower ? j : 0; i < n; ++i) {
                    T elem = col[i];
                    if constexpr (planar<T>) if (lower && i == j) elem.im = 0;
                    y[i] = Ops::accumulate(elem, x[j], y[i]);
                    if (lower && i != j) {
                        if constexpr (planar<T>) elem = Ops::conj(elem);
                        y[j] = Ops::accumulate(elem, x[i], y[j]);
                    }
                }
            }
        }
#endif
    }

public:
    Matrix(int rows, const T *data, int ld, bool chol, int exp)
        : n(rows), a(data), lda(ld), lower(chol), exponent(exp) {}

    int apply(int count, const int *indices, const T *x, T *dst,
              const T *b = nullptr, int ldb = 0) {
        const size_t length = size_t(n) * count;
        const double down = !b ? std::ldexp(1.0, -exponent) : 1.0;
        if (!b && exponent > 0) {
            scaled.resize(length);
            for (size_t i = 0; i < length; ++i) scaled[i] = Ops::scale(x[i], down);
            x = scaled.data();
        }
        const double post = exponent < 0 ? down : 1.0;
        if constexpr (planar<T>) {
            if (count == 1) {
                if (!b) zeros.resize(n);
                auto residual = lower ? ozaki_sme_neon_zresidual_herm_lower
                                      : ozaki_sme_neon_zresidual_general;
                const T *rhs = b ? b + size_t(indices[0]) * ldb : zeros.data();
                int rc = residual(n, 1, a, lda, x, n, rhs, n, dst, n);
                if (!rc && !b)
                    for (int i = 0; i < n; ++i) dst[i] = Ops::scale(dst[i], -post);
                return rc;
            }
        }

        int ld = planar<T> ? n : padded(n, 16);
        if (!planar<T> && n >= 1024 && (ld & 127) == 0) ld += 16;
        const size_t stride = (size_t(ld) * count + 7u) & ~size_t{7};
        const int cap = planar<T> ? (n < 128 ? 1 : max_workers)
                                  : (n < 256 ? 1 : std::min(max_workers, mixed::cpu_count()));
        const int team = team_size(cap);
        const int fallback = ozaki_cpu_limit_threads(planar<T> ? std::min({cap, 8, (n + 63) / 64}) : cap);
        partials.resize(stride * std::max(team, fallback));
        alignas(128) std::atomic<int> next{0};
        auto accumulate = [&](int tid, int nt, bool persistent) {
            T *y = partials.data() + stride * tid;
            std::fill_n(y, size_t(ld) * count, T{});
            if (planar<T> && !persistent && !lower) {
                columns(count, int(size_t(n) * tid / nt), int(size_t(n) * (tid + 1) / nt), x, y, ld);
                return;
            }
            const int chunk = planar<T> ? (persistent ? 16 : 32) : (n >= 2048 ? 16 : 8);
            const bool claim = persistent || count == 1;
            for (int j = tid * chunk;; j += nt * chunk) {
                const int first = claim ? next.fetch_add(chunk, std::memory_order_relaxed) : j;
                if (first >= n) break;
                columns(count, first, first + std::min(n - first, chunk), x, y, ld);
            }
        };
        auto reduce = [&](int tid, int nt, int used) {
            const int start = boundary(tid, nt, 0, n, 16);
            const int end = boundary(tid + 1, nt, 0, n, 16);
            for (int c = 0; c < count; ++c) {
                T *out = dst + size_t(c) * n;
                const T *rhs = b ? b + size_t(indices[c]) * ldb : nullptr;
                const T *y = partials.data() + size_t(c) * ld;
                for (int i = start; i < end; ++i) {
                    T sum = y[i];
                    for (int t = 1; t < used; ++t) sum = Ops::add(sum, y[t * stride + i]);
                    out[i] = rhs ? Ops::add(rhs[i], Ops::negate(sum)) : Ops::scale(sum, post);
                }
            }
        };
        if (fixed_team(team, [&](int tid, int nt, TeamBarrier &bar) {
            accumulate(tid, nt, true);
            int sense = 0;
            bar.wait(sense);
            reduce(tid, nt, nt);
        })) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (count > 1) diagnostics<T>.workers = team;
#endif
            return 0;
        }
        next.store(0, std::memory_order_relaxed);
        const int used = parallel<T>(fallback, [&](int i, int nt) { accumulate(i, nt, false); });
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (count > 1) diagnostics<T>.workers = used;
#endif
        parallel<T>(n < 512 ? 1 : used, [&](int i, int nt) { reduce(i, nt, used); });
        return 0;
    }
};

// Stage 1 uses a different reduction tree from the full-precision solver.
// Retain it in both single-column and grouped Arnoldi and PCG iterations.
template<class T> struct StageOps;

template<> struct StageOps<double> : KrylovOps<double> {
    static double dot(int N, const double *a, const double *b) {
        double sum = 0.0;
        int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        for (; i + 3 < N; i += 4) {
            s0 = vfmaq_f64(s0, vld1q_f64(a + i),     vld1q_f64(b + i));
            s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        }
        const float64x2_t s = vaddq_f64(s0, s1);
        sum += vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
#endif
        for (; i < N; ++i) sum = std::fma(a[i], b[i], sum);
        return sum;
    }

    static double real_dot(int n, const double *a, const double *b) { return dot(n, a, b); }
};

template<> struct StageOps<Complex> : KrylovOps<Complex> {
    static double norm(int N, const Complex *v) {
        double m = 0.0;
        for (int i = 0; i < N; ++i) {
            const double re = v[i].re, im = v[i].im;
            if (!std::isfinite(re) || !std::isfinite(im)) return INFINITY;
            const double cm = std::fmax(std::fabs(re), std::fabs(im));
            if (cm > m) m = cm;
        }
        if (m == 0.0) return 0.0;
        const double inv = 1.0 / m;
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
            const double tr = v[i].re * inv, ti = v[i].im * inv;
            ss = std::fma(tr, tr, std::fma(ti, ti, ss));
        }
        return m * std::sqrt(ss);
    }

    static Complex dot(int N, const Complex *a, const Complex *b) {
        double sr = 0.0, si = 0.0;
        int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        float64x2_t vr0 = vdupq_n_f64(0.0), vi0 = vdupq_n_f64(0.0);
        for (; i + 1 < N; i += 2) {
            const float64x2x2_t za = vld2q_f64(reinterpret_cast<const double *>(a + i));
            const float64x2x2_t zb = vld2q_f64(reinterpret_cast<const double *>(b + i));
            vr0 = vfmaq_f64(vfmaq_f64(vr0, za.val[0], zb.val[0]), za.val[1], zb.val[1]);
            vi0 = vfmsq_f64(vfmaq_f64(vi0, za.val[0], zb.val[1]), za.val[1], zb.val[0]);
        }
        sr = vgetq_lane_f64(vr0, 0) + vgetq_lane_f64(vr0, 1);
        si = vgetq_lane_f64(vi0, 0) + vgetq_lane_f64(vi0, 1);
#endif
        for (; i < N; ++i) {
            sr = std::fma(a[i].re, b[i].re, std::fma(a[i].im, b[i].im, sr));
            si = std::fma(a[i].re, b[i].im, std::fma(-a[i].im, b[i].re, si));
        }
        return {sr, si};
    }

    static double real_dot(int n, const Complex *a, const Complex *b) { return dot(n, a, b).re; }

    static void axpy(int n, Complex a, const Complex *x, Complex *y) {
        if (zero(a)) return;
        int i = 0;
#if defined(__aarch64__)
        i = n & ~1;
        ScalarTraits<Complex>::axpy(i, a, x, y);
#endif
        for (; i < n; ++i) {
            y[i].re = std::fma(a.re, x[i].re, std::fma(-a.im, x[i].im, y[i].re));
            y[i].im = std::fma(a.re, x[i].im, std::fma(a.im, x[i].re, y[i].im));
        }
    }
};

struct Refinement {
    int n, exponent, budget;
    double norm_a, target;
};

enum class Request { Initial, Solve, Product, Verify, Done, Failed };

constexpr int unconverged = OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
constexpr int indefinite = OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
static_assert(unconverged == OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED &&
              indefinite == OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY);

// Apply the last row of the accumulated rotations to the Arnoldi basis.
// This cheaper stopping estimate is always followed by an explicit residual.
inline double projected_maximum(const krylov::Fgmres<StageOps<double>> &w,
                                const double *last, double scale) {
    const double g = w.g[w.k] * scale;
    size_t row = 0;
    double maximum = 0;
#if defined(__aarch64__)
    auto peak = vdupq_n_f64(0);
    for (; row + 1 < w.n; row += 2) {
        auto sum = vmulq_n_f64(vld1q_f64(w.V.data() + row), g * last[0]);
        for (int i = 1; i <= w.k; ++i)
            sum = vfmaq_n_f64(sum, vld1q_f64(w.V.data() + i * w.n + row), g * last[i]);
        peak = vmaxnmq_f64(peak, vabsq_f64(sum));
    }
    maximum = vmaxnmvq_f64(peak);
#endif
    for (; row < w.n; ++row) {
        double sum = 0;
        for (int i = 0; i <= w.k; ++i)
            sum = std::fma(g * last[i], w.V[i * w.n + row], sum);
        maximum = std::max(maximum, std::abs(sum));
    }
    return maximum;
}

template<class T, bool Chol>
class Lane {
    using Ops = StageOps<T>;
    using Method = std::conditional_t<Chol, krylov::Pcg<Ops>, krylov::Fgmres<Ops>>;
    using Step = krylov::Step;
    Method work;
    krylov::Scales scales;
    const T *b;
    T *x;
    std::vector<T> r;
    std::vector<double> last;
    int outer = 0;
    double max_b, initial_scale;

    krylov::Column<Ops> column(Refinement cfg) {
        return {cfg.n, cfg.norm_a, max_b, cfg.target, x, r.data(), cfg.budget, used};
    }

    void verify(Refinement cfg) {
        const double previous = hpl;
        hpl = Ops::error(cfg.n, 1, cfg.norm_a, x, b, r.data());
        if (hpl <= cfg.target) {
            state = Request::Done;
            return;
        }
        if (!std::isfinite(hpl) || hpl > previous * 0.5 || used >= cfg.budget || outer == 3) return;
        bool finite;
        const double peak = Ops::max_abs(cfg.n, r.data(), finite);
        if (!finite || peak == 0.0) return;
        int e;
        std::frexp(peak, &e);
        if (std::abs(e - cfg.exponent) > 1020) return;
        scales = {1, 1, std::ldexp(1.0, e), std::ldexp(1.0, -e), std::ldexp(1.0, e - cfg.exponent)};
        if constexpr (Chol) {
            if (!outer) work.allocate(cfg.n, cfg.budget);
        } else {
            if (!outer) work.allocate(cfg.n, cfg.budget, cfg.budget);
            if constexpr (!planar<T>) {
                last.resize(work.ld);
                last[0] = 1.0;
            }
        }
        ++outer;
        if (work.begin(column(cfg), scales) == Step::Solve) state = Request::Solve;
    }

    void update(int n) {
        if constexpr (!Chol) if (!work.k || !work.back_substitute(work.k)) return;
        for (int i = 0; i < n; ++i) {
            x[i] = Ops::add(x[i], Ops::scale(work.update[i], scales.dx));
            if (!Ops::finite(x[i])) return;
        }
        state = Request::Verify;
    }

    double estimate(double magnitude) const {
        const double value = magnitude * scales.r_up;
        return work.denom > 0 ? value / work.denom : value;
    }

    void pcg(Refinement cfg) {
        const int n = cfg.n;
        const double pq = Ops::real_dot(n, work.p.data(), work.q.data());
        if (!(pq > 0) || !std::isfinite(pq)) {
            reason = indefinite;
            return;
        }
        const double alpha = work.rho / pq;
        if (!std::isfinite(alpha)) return;
        Ops::real_axpy(n, alpha, work.p.data(), work.update.data());
        Ops::real_axpy(n, -alpha, work.q.data(), work.r.data());
        ++used;
        bool finite;
        const double max_r = Ops::max_abs(n, work.r.data(), finite);
        if (!finite) return;
        const double tolerance = planar<T> ? 0.05 : 0.50;
        if (estimate(max_r) <= tolerance * cfg.target || !max_r || used == cfg.budget)
            return update(n);
        const int it = work.iteration++;
        // Stage 1 PCG and FGMRES start the shared stall test one step later.
        if (it >= 4 && work.stall.observe(it - 1, Ops::norm(n, work.r.data()), 0.35)) return;
        std::copy_n(work.r.data(), n, work.z.data());
        state = Request::Solve;
    }

    void gmres(Refinement cfg) {
        const int j = work.k;
        double next;
        if (!work.arnoldi(j, next)) {
            if (std::isfinite(next)) update(cfg.n);
            return;
        }
        ++work.k;
        ++used;
        const bool full = used == cfg.budget || work.k == work.m;
        const double norm = Ops::abs(work.g[work.k]);
        if (!std::isfinite(norm)) return;
        const double est = estimate(norm);
        const double root = std::sqrt(double(cfg.n));
        if (next <= 1e-15 * work.beta) return update(cfg.n);
        if constexpr (planar<T>) {
            if (est <= 0.25 * cfg.target || est / root <= 0.05 * cfg.target)
                return update(cfg.n);
        } else {
            if (est <= 0.65 * cfg.target) return update(cfg.n);
            for (int i = 0; i <= j; ++i) last[i] *= -work.sn[j];
            last[work.k] = work.cs[j];
            if (!full && est <= (root + 1.0) * cfg.target) {
                double value = projected_maximum(work, last.data(), scales.r_up);
                if (work.denom > 0) value /= work.denom;
                if (std::isfinite(value) && value <= 0.65 * cfg.target) return update(cfg.n);
            }
        }
        if (work.stall.observe(j - 1, norm, 0.25)) return;
        if (full) return update(cfg.n);
        work.prepare(scales);
        state = Request::Solve;
    }

public:
    Request state = Request::Failed;
    int used = 0, reason = unconverged;
    double hpl = INFINITY;

    void begin(Refinement cfg, const T *rhs, T *solution) {
        b = rhs;
        x = solution;
        bool finite;
        max_b = Ops::max_abs(cfg.n, b, finite);
        if (!finite) return;
        if (max_b == 0.0) {
            std::fill_n(x, cfg.n, T{});
            hpl = 0;
            state = Request::Done;
            return;
        }
        int e;
        std::frexp(max_b, &e);
        if (std::abs(e - cfg.exponent) > 1020) return;
        initial_scale = std::ldexp(1.0, e - cfg.exponent);
        const double down = std::ldexp(1.0, -e);
        for (int i = 0; i < cfg.n; ++i) x[i] = Ops::scale(b[i], down);
        r.resize(cfg.n);
        state = Request::Initial;
    }

    T *solve_input() { return state == Request::Initial ? x : work.solve_input(); }
    const T *source() { return state == Request::Verify ? x : work.direction(); }
    T *destination() { return state == Request::Verify ? r.data() : work.residual_buffer(); }

    void advance(Refinement cfg) {
        const auto op = state;
        state = Request::Failed;
        if (op == Request::Initial) {
            for (int i = 0; i < cfg.n; ++i) {
                x[i] = Ops::scale(x[i], initial_scale);
                if (!Ops::finite(x[i])) return;
            }
            state = Request::Verify;
        } else if (op == Request::Verify) {
            verify(cfg);
        } else if (op == Request::Solve) {
            const Step next = work.after_solve(column(cfg));
            if (next == Step::Product) state = Request::Product;
            else if (Chol && next != Step::Update) reason = indefinite;
        } else if constexpr (Chol) {
            pcg(cfg);
        } else {
            gmres(cfg);
        }
    }
};

// All lanes have independent budgets, updates and stopping decisions. Only
// equal requests are coalesced. No result reaches the caller before all
// columns have passed their true FP64 residual tests.
template<class T, bool Chol, class Solve>
int refine_group(Refinement cfg, Matrix<T> &matrix, Solve &solve, int width,
                 const T *b, int ldb, T *x, int &iterations, double &worst) {
    Lane<T, Chol> lanes[krylov::group_width];
    krylov::ActiveColumns<T> batch(cfg.n, width);
    for (int c = 0; c < width; ++c)
        lanes[c].begin(cfg, b + size_t(c) * ldb, x + size_t(c) * cfg.n);
    for (;;) {
        int done = 0;
        for (int c = 0; c < width; ++c) {
            if (lanes[c].state == Request::Failed) {
                if (width == 1) iterations = std::max(iterations, lanes[c].used);
                return lanes[c].reason;
            }
            if (lanes[c].state == Request::Done) ++done;
        }
        if (done == width) break;
        for (Request op : {Request::Initial, Request::Verify, Request::Solve, Request::Product}) {
            auto take = [&](int c) { return lanes[c].state == op; };
            if (op == Request::Initial || op == Request::Solve) {
                const int rc = batch.solve(take, [&](int c) { return lanes[c].solve_input(); },
                                          std::ref(solve));
                if (rc) return Chol ? indefinite : unconverged;
            } else {
                const int rc = batch.apply(take, [&](int c) { return lanes[c].source(); },
                    [&](int c) { return lanes[c].destination(); },
                    [&](int count, const int *indices, const T *src, T *dst) {
                        return matrix.apply(count, indices, src, dst, op == Request::Verify ? b : nullptr, ldb);
                    });
                if (rc) return rc;
            }
            for (int c = 0; c < width; ++c) if (take(c)) lanes[c].advance(cfg);
        }
    }
    for (int c = 0; c < width; ++c) {
        iterations = std::max(iterations, lanes[c].used);
        worst = std::max(worst, lanes[c].hpl);
    }
    return 0;
}

template<class T, bool Chol, class Solve>
int refine(Refinement cfg, bool grouped, Solve &solve, const T *a, int lda,
           int nrhs, T *b, int ldb, int &iterations, double &worst) {
    constexpr int width = krylov::group_width;
    Matrix<T> matrix(cfg.n, a, lda, Chol, cfg.exponent);
    std::vector<T> solution(size_t(cfg.n) * nrhs);
    if (cfg.n < 100) cfg.target = std::max(cfg.target, 1.0 / cfg.n);
    iterations = 0;
    worst = 0;
    auto run = [&](int c, int count) {
        return refine_group<T, Chol>(cfg, matrix, solve, count, b + size_t(c) * ldb, ldb,
                                     solution.data() + size_t(c) * cfg.n, iterations, worst);
    };
    int first = 0;
    while (first < nrhs) {
        const bool group = grouped && cfg.n >= 1024 && nrhs - first >= width;
        const int end = first + (group ? width : 1);
        if (group) {
            try {
                if (!run(first, width)) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
                    ++diagnostics<T>.groups;
#endif
                    first = end;
                    continue;
                }
            } catch (const std::bad_alloc &) {
                // The per-column fallback needs fewer Krylov vectors.
            } catch (const std::length_error &) {
                // A contiguous batch can exceed vector capacity first.
            }
        }
        for (; first < end; ++first) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
            ++diagnostics<T>.scalar;
#endif
            const int rc = run(first, 1);
            if (rc) return rc;
        }
    }
    for (int c = 0; c < nrhs; ++c)
        std::copy_n(solution.data() + size_t(c) * cfg.n, cfg.n, b + size_t(c) * ldb);
    return 0;
}

} // namespace mxp
} // namespace ozaki
#endif
