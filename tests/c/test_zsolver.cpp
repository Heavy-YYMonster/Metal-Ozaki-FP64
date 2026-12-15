#include "ozaki_solver_test.h"

extern "C" int ozaki_sme_neon_ztrtri_lower_fp32_guarded(
    int n, int unit_diag, const Z *l, int ldl, Z *w, int ldw, double limit, double *condition);

using ComplexSystem = System<Z>;

static void direct(Context ctx, bool chol, int m, int n, int ld, int rhs, int s = 18,
                   bool lookahead = true, int threshold = 64, bool imbalance = false, int nb = 0) {
    ComplexSystem sys(chol, n, rhs, ld, n, m);
    const uint64_t seed = chol ? 0x123456789abcdef0ULL ^ n ^ (uint64_t(s) << 16)
                               : 0xabcdef0123456789ULL ^ (uint64_t(m) << 10) ^ n ^ (uint64_t(s) << 24);
    sys.fill(seed, seed ^ (chol ? 0x55aa55aa : 0x33cc33cc), imbalance ? 1e-6 : 1);
    auto &o = sys.options;
    o.s = s;
    o.nb = nb ? nb : chol && n >= 1024 ? 256 : min(m, n) >= 512 ? 128 : 64;
    o.her_leaf = chol && n >= 1024 ? 256 : 64;
    o.lookahead = lookahead;
    o.gpu_min_trailing = threshold;
    double ferr = chol && n >= 64 ? (n >= 512 ? .01 : .05) : .25;
    double hpl = n == 1 ? 1 : n < 256 ? .1 : chol && n < 512 ? .02 : .01;
    sys.direct(ctx, hpl, max(m, n) > 513 ? 0 : ferr, imbalance);
}

static void test_direct(Context ctx) {
    for (bool chol : {false, true}) {
        auto run = [&](int n, int ld, int rhs, int s = 18, bool ahead = true, bool imbalance = false) {
            direct(ctx, chol, n, n, ld, rhs, s, ahead, n >= 1024 ? 128 : 64, imbalance);
        };
        run(1, 1, 1);
        run(17, 23, 3);
        run(64, 64, 4);
        run(129, 140, 5);
        run(256, 256, chol ? 7 : 5);
        run(256, chol ? 271 : 273, 3, 18, false);
        for (int s : {15, 20}) run(256, 256, 2, s);
        run(256, 256, 2, 18, false, true);
        run(513, chol ? 532 : 530, chol ? 4 : 3);
        run(513, 513, 2, 16);
        run(512, 512, 2, 18, true, true);
        run(1024, 1024, chol ? 3 : 2);
        run(1024, 1024, 1, 16);
    }
    direct(ctx, true, 2048, 2048, 2048, 2, 18, true, 256);
    direct(ctx, false, 2304, 2304, 2304, 2, 18, true, 128);
    direct(ctx, false, 1024, 1024, 1024, 2, 18, true, 128, true);
    direct(ctx, false, 1536, 1536, 1536, 2, 18, true, 128, false, 512);
    direct(ctx, false, 37, 13, 41, 0);
    direct(ctx, false, 13, 37, 17, 0);
    direct(ctx, false, 513, 257, 528, 0);
    direct(ctx, false, 257, 513, 272, 0);

    PanelSettings settings;
    {
        SolverLimits limits(0, 256);
        settings.inverse = false;
        for (bool imbalanced : {false, true})
            direct(ctx, true, 1024, 1024, 1024, 2, 18, true, 128, imbalanced);
        CHECK(ozaki_solver_split_count_for_test(), "split HPD TRSM");
    }
    SolverLimits limits(256, 0);
    settings.inverse = true;
    settings.condition = 1e6;
    direct(ctx, true, 512, 512, 512, 2, 18, true, 128);
    direct(ctx, true, 1024, 1024, 1024, 2, 18, true, 128);
    direct(ctx, false, 1024, 1024, 1024, 2, 18, true, 128);
    // A direct solve must reject poorly conditioned inverses even if the
    // previous IR run accepted a higher condition limit.
    ozaki_solver_trtri_reset_stats_for_test();
    direct(ctx, false, 1024, 1024, 1024, 2, 18, true, 256, false, 256);
    uint64_t accepted = 0, rejected = 0;
    ozaki_solver_trtri_stats_for_test(nullptr, nullptr, &rejected);
    CHECK(rejected > 0, "direct LU must reject ill-conditioned inverses");

    ComplexSystem dominant(false, 1024, 2);
    dominant.fill(0x1111, 0x2222);
    for (int i = 0; i < dominant.n; ++i) dominant.a[i * (dominant.n+1)].re += dominant.n;
    dominant.options.nb = dominant.options.gpu_min_trailing = 256;
    ozaki_solver_trtri_reset_stats_for_test();
    dominant.direct(ctx, .01, 0);
    ozaki_solver_trtri_stats_for_test(nullptr, &accepted, nullptr);
    CHECK(accepted > 0, "well-conditioned inverse should run on the GPU");
    direct(ctx, true, 1024, 1024, 1024, 2, 18, true, 256, false, 256);
    settings.condition = 1.00001;
    direct(ctx, false, 1024, 1024, 1024, 2, 18, true, 256, false, 256);
}

static void solve(Context ctx, ComplexSystem &s, int moduli, double limit = .01,
                  int expect_fallback = -1, int block = 64) {
    s.ir.s_factor = moduli;
    s.ir.solver_opts.nb = block;
    s.ir.solver_opts.gpu_min_trailing = 64;
    int rc = s.refine(ctx);
    auto &info = s.info;
    CHECK(!rc && isfinite(info.final_hpl_err) && info.final_hpl_err <= limit,
          "complex IR chol=%d n=%d s=%d rc=%d HPL=%g",
          s.chol, s.n, moduli, rc, info.final_hpl_err);
    if (expect_fallback >= 0)
        CHECK(info.fell_back_full_s == expect_fallback &&
              info.used_s_factor == (expect_fallback ? 18 : moduli), "fallback for s=%d", moduli);
}

static void test_refinement(Context ctx) {
    for (bool chol : {false, true}) {
        for (int n : {0, 1, 17, 64, 129, 256, 513, 1024}) {
            for (int sf : {8, 9, 10, 11, 12}) {
                if (sf != 9 && n < 512) continue;
                int nrhs = n == 513 ? 4 : n == 256 ? 3 : 1;
                ComplexSystem sys(chol, n, nrhs, n ? n + (n%2)*9 : 1, n+5);
                uint64_t seed = 0x55AA00 + n*31 + sf*7 + chol;
                sys.fill(seed, seed ^ 0x12345678);
                double limit = n >= 256 ? .01 : n >= 64 ? .02 : n == 1 ? 1 : .05;
                solve(ctx, sys, sf, n >= 64 ? .01 : limit, -1, n >= 512 ? 128 : 64);
                CHECK(sys.hpl() <= limit, "complex IR independent HPL n=%d s=%d", n, sf);
            }
        }
        ComplexSystem sys(chol, 256, 2);
        sys.fill(chol ? 0x4444 : 0x5555, 0xD00D11);
        CHECK(!sys.refine(ctx, true) && sys.info.used_s_factor == 8 && sys.info.final_hpl_err <= .01,
              "NULL complex IR options");
        sys.fill(chol ? 0x2222 : 0x1111, 0xD00D11);
        if (chol) sys.a[25 * 257].re = -5;
        else std::fill_n(sys.a.data + 13 * 256, 256, Z{});
        sys.ir.solver_opts.nb = sys.ir.solver_opts.gpu_min_trailing = 64;
        CHECK(sys.refine(ctx) == (chol ? 26 : 14), "complex IR singular pivot");
        if (!chol) {
            sys.fill(0x3333, 0xD00D11);
            sys.a[7*256 + 19].re = NAN;
            CHECK(sys.refine(ctx) == -1, "reject complex NaN before solve");
        }
        for (int seed : {0, 1}) {
            SolverLimits limits(256, 0);
            ComplexSystem job(chol, chol ? 512 : 1024);
            job.ir.target_hpl_err = .005;
            job.fill((chol ? 0x9500 : 0x9600) + seed, (chol ? 0x9510 : 0x9610) + seed);
            solve(ctx, job, 8, .005, -1, chol ? 64 : 256);
            CHECK(job.info.factor_profile.trailing_gpu_calls > 0, "complex lookahead updated on GPU");
        }
    }
    ComplexSystem hp(true, 512);
    hp.fill(0x9401, 0x9402);
    hp.options.nb = hp.options.gpu_min_trailing = 64;
    hp.direct(ctx, .005, 0);
    CHECK(hp.profile.trailing_gpu_calls, "HPD lookahead");
    ComplexSystem imbalanced(false, 256, 6);
    imbalanced.fill(0x909090, 0x909090 ^ 0x5555, 1e-6);
    imbalanced.ir.use_gpu_residual = 1;
    solve(ctx, imbalanced, 11, INFINITY);
    CHECK(imbalanced.hpl() <= .01, "imbalanced GPU residual HPL");
}

// Rotated diagonal spectrum with distinct left and right unitary transforms.
static void unitary(ComplexSystem &sys, double kappa, int variant) {
    const int n = sys.n;
    Buffer<Z> us(n*n), right(n*n);
    double scale = 1 / sqrt(double(n));
    for (int j = 0; j < n; ++j) {
        double u = variant == 1 ? .031*j + .17 : .037*j + (variant == 2 ? .19 : .11);
        double v = variant == 1 ? .047*j + .23 : .053*j + .29;
        double sigma = pow(kappa, -double(j) / (n-1));
        for (int i = 0; i < n; ++i) {
            double phase = (variant == 1 ? .023 : .029)*i;
            double sign = (__builtin_popcount(i & j) & 1) ? -scale : scale;
            Z p{cos(phase), sin(phase)};
            Z a = p * Z{cos(u), sin(u)};
            Z b = z_conj(p) * Z{cos(v), sin(v)};
            Z left{sign * a.re, sign * a.im};
            us[i + j*n] = {left.re * sigma, left.im * sigma};
            right[i + j*n] = sys.chol ? left : Z{sign * b.re, sign * b.im};
        }
    }
    CHECK(!ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
        n, n, n, {1,0}, us, n, right, n, {0,0}, sys.a, n), "unitary spectrum");
    if (sys.chol) for (int j = 0; j < n; ++j) {
        sys.a[j + j*n].im = 0;
        if (variant) std::fill_n(sys.a.data + j*n, j, Z{NAN,NAN});
    }
}


static void stress_scaled(Context ctx, ComplexSystem &sys, uint64_t seed, int moduli, int i) {
    double scale = i ? 1e-150 : 1e150;
    sys.fill(seed + i, seed + 0x10 + i);
    auto scale_by = [scale](Z &v) { v = {v.re * scale, v.im * scale}; };
    for (int j = 0; j < sys.n; ++j)
        for (int k = sys.chol ? j : 0; k < sys.n; ++k) scale_by(sys.a[k + j*sys.lda]);
    for (int j = 0; j < sys.nrhs; ++j)
        for (int k = 0; k < sys.n; ++k) scale_by(sys.b[k + j*sys.ldb]);
    panel_stats<Z>(sys.chol);
    if (sys.n == 2048) {
        CHECK(!sys.refine(ctx) && sys.info.final_hpl_err <= .01, "scaled 2048 IR");
    } else {
        solve(ctx, sys, moduli, .01, sys.nrhs == 2 ? 0 : -1);
        if (sys.nrhs == 2) CHECK(panel_stats<Z>(sys.chol).accepted, "scaled panel accepted");
    }
}

static void test_guarded_ir(Context ctx) {
    PanelSettings settings;
    const int n = 256;
    for (bool chol : {false, true}) {
        ComplexSystem sys(chol, n, 2);
        settings.fp32 = true;
        sys.options.s = 9;
        sys.options.nb = sys.options.gpu_min_trailing = 64;
        sys.fill(0x6001 + chol, 0x6004);
        panel_stats<Z>(chol);
        CHECK(!sys.factor(ctx) && !panel_stats<Z>(chol).attempts, "direct FP64 panel");
        for (auto c : {std::pair<int, std::optional<bool>>{14,true}, {11,true}, {11,{}}, {9,false}, {9,true}}) {
            settings.fp32 = c.second;
            int seed = c.first == 9 ? 0x6401 : (c.first == 11 ? 0x6007 : 0x6003) + 2*chol;
            sys.fill(seed, seed+1);
            solve(ctx, sys, c.first, c.first == 9 ? .01 : INFINITY);
            auto stats = panel_stats<Z>(chol);
            bool on = c.first <= 12 && c.second.value_or(c.first <= 10);
            CHECK(on ? stats.accepted : !stats.attempts, "FP32 panel s=%d expected=%d", c.first, on);
        }
        settings.fp32 = std::nullopt;
        for (int i : {0, 1}) stress_scaled(ctx, sys, chol ? 0x6120 : 0x6100, 9, i);

        // Interleave two blocks, one at each end of the supported dynamic range.
        sys.fill(chol ? 0x6203 : 0x6201, chol ? 0x6204 : 0x6202);
        for (int i = 0; i < n; ++i) {
            double scale = i%2 ? 1e-40 : 1e40;
            for (int j = 0; j < (chol ? i+1 : n); ++j) {
                Z &v = sys.a[i + j*n];
                if (!chol && i == j) v.re += 18;
                v = (i+j)%2 ? Z{} : Z{v.re*scale, v.im*scale};
            }
            for (int j = 0; j < 2; ++j) {
                Z &v = sys.b[i + j*n];
                v = {v.re*scale, v.im*scale};
            }
        }
        panel_stats<Z>(chol);
        solve(ctx, sys, 9);
        CHECK(panel_stats<Z>(chol).rejected, "interleaved scales must reject FP32");

        for (int i : {0, 1}) {
            sys.fill((chol ? 0xCAFE00 : 0xFACE00) + i, 0xBEEF00 + i);
            double d[n];
            for (int j = 0; j < n; ++j) d[j] = pow(i ? 1e12 : 1e8, -.5*(double(j)/(n-1)));
            for (int j = 0; j < n; ++j) for (int k = chol ? j : 0; k < n; ++k) {
                Z &v = sys.a[k + j*n];
                double scale = d[k]*d[j];
                v = {v.re*scale, v.im*scale};
            }
            solve(ctx, sys, 10);
        }
        unitary(sys, 1e12, 0);
        fill_rhs(n, 2, sys.b.data, n, 0xD00D11);
        solve(ctx, sys, 8, .01, 1);
        const double kappas[] = {1e4, 1e8, 1e12};
        for (int i : {0, 1, 2}) {
            unitary(sys, kappas[i], 1);
            fill_rhs(n, 2, sys.b.data, n, 0x6300 + i);
            solve(ctx, sys, 9, .01, i == 2 ? 1 : -1);
            if (!chol && i == 2) {
                sys.ir.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
                solve(ctx, sys, 9, .01, 1);
            }
        }
    }
}

static void test_krylov(Context ctx) {
    Env mode("OZAKI_IR_KRYLOV");
    for (bool chol : {false, true}) {
        for (int i : {0, 1}) {
            int n = i ? 1537 : 1025;
            ComplexSystem fast(chol, n, i ? 3 : 1, n+7, n+7);
            fast.fill((chol ? 0x8030 : 0x8010) + i, 0x8020 + i);
            fast.options.nb = 128;
            fast.options.gpu_min_trailing = 256;
            fast.direct(ctx, .01, 0);
        }
        ComplexSystem sys(chol, 256);
        for (const char *value : {"0", "1", "2", "3"}) {
            mode.set(value);
            int i = *value - '0';
            sys.fill((chol ? 0x8120 : 0x8100) + i, 0x8110 + i);
            solve(ctx, sys, i%2 ? 8 : 9, .01, 0);
            CHECK(sys.hpl() <= .01, "independent HPL mode=%d", i);
        }
        sys.fill(0x8201 + chol, 1);
        std::fill_n(sys.b.data, sys.n, Z{});
        solve(ctx, sys, 9, 0);
        CHECK(!norm_inf(sys.x.data, sys.n), "zero RHS solution");
        for (int i : {0, 1}) stress_scaled(ctx, sys, chol ? 0x8230 : 0x8210, 9, i);
        for (int i : {0, 1}) {
            unitary(sys, i ? 1e12 : 1e6, 2);
            fill_rhs(256, 1, sys.b.data, 256, (chol ? 0x8300 : 0x8310) + i);
            for (const char *value : {"1", "3"}) {
                mode.set(value);
                solve(ctx, sys, 9);
            }
        }
    }
}

static void stress(Context ctx) {
    const int n = 2048;
    for (bool chol : {false, true}) {
        ComplexSystem sys(chol, n);
        for (int i : {0, 1}) {
            sys.fill((chol ? 0x9204811 : 0x9204801) + i, 0x9204805 + i, i ? 1e-6 : 1);
            CHECK(!sys.refine(ctx) && !sys.info.fell_back_full_s && sys.hpl() <= .01, "2048 default IR");
            stress_scaled(ctx, sys, chol ? 0x9204831 : 0x9204821, 8, i);
        }
        int seed = 0x9204840;
        for (double kappa : {1e4, 1e8, 1e12}) {
            std::fill_n(sys.a.data, n*n, Z{});
            for (int j = 0; j < n; ++j) {
                double d = pow(kappa, -double(j)/(n-1));
                sys.a[j + j*n] = {2*d, 0};
                if (j+1 < n) {
                    double off = .2 * sqrt(d*pow(kappa, -double(j+1)/(n-1)));
                    sys.a[j + 1 + j*n] = {off, .5*off};
                    sys.a[j + (j+1)*n] = {off, -.5*off};
                }
                if (chol) std::fill_n(sys.a.data + j*n, j, Z{NAN,NAN});
            }
            fill_rhs(n, 1, sys.b.data, n, seed++);
            CHECK(!sys.refine(ctx) && sys.info.final_hpl_err <= .01, "banded kappa %g", kappa);
        }
    }
}

// A bad component must fail the whole comparison. A plain maximum ignores
// NaN because "NaN > peak" is false even when every result is NaN.
struct Comparison {
    double error = 0;
    double reference = 0;

    void add(double delta, double magnitude) {
        if (!isfinite(delta) || !isfinite(magnitude)) error = INFINITY;
        else {
            error = max(error, delta);
            reference = max(reference, magnitude);
        }
    }
    void compare(Z got, Z expected) { add(z_cabs(got - expected), z_cabs(expected)); }
};

static Comparison compare_matrix(int m, int n, const Z *got, const Z *ref, int ld, bool lower = false) {
    Comparison result;
    for (int j = 0; j < n; ++j)
        for (int i = lower ? j : 0; i < m; ++i)
            result.compare(got[j*ld+i], ref[j*ld+i]);
    return result;
}

static void check_upper(const char *label, int n, const Z *got, const Z *before, int ld) {
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            CHECK(!memcmp(got + j*ld+i, before + j*ld+i, sizeof(Z)),
                  "%s modified strict upper (%d,%d)", label, i, j);
}

static void set_upper(int n, Z *a, int ld, Z value) {
    for (int j = 1; j < n; ++j) std::fill_n(a + j*ld, j, value);
}

static void scale_entry(Z &v, double s) {
    v.re *= s;
    v.im *= s;
}

static void test_sme_neon_zgemm_and_herk() {
    constexpr int m = 97, n = 83, k = 79;
    constexpr Z alpha{.75, -.25}, beta{-.5, .125};
    constexpr int trans[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    Buffer<Z> a(m*k), b(k*n), c(m*n), ref(m*n);
    int seed = 0;
    for (int order : {OZAKI_COL_MAJOR, OZAKI_ROW_MAJOR}) {
        const bool row = order == OZAKI_ROW_MAJOR;
        for (int ia = 0; ia < 3; ++ia) {
            for (int ib = 0; ib < 3; ++ib, ++seed) {
                const int ta = trans[ia], tb = trans[ib];
                const int lda = row == (ta == OZAKI_NO_TRANS) ? k : m;
                const int ldb = row == (tb == OZAKI_NO_TRANS) ? n : k;
                const int ldc = row ? n : m;
                const double im = (ia + ib) % 2 ? 1e-8 : 1;
                fill_general_colmajor(m, k, a, m, 1001 + seed, im);
                fill_general_colmajor(k, n, b, k, 2002 + seed, im);
                fill_general_colmajor(m, n, c, m, 3003 + seed, 1);
                ref.copy(c);
                CHECK(!ozaki_sme_neon_zgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc),
                      "SME ZGEMM order=%d ta=%d tb=%d", order, ta, tb);
                CHECK(!ozaki_cpu_neon_zgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, ref, ldc),
                      "NEON ZGEMM order=%d ta=%d tb=%d", order, ta, tb);
                auto diff = compare_matrix(ldc, row ? m : n, c, ref, ldc);
                double rel = diff.error / (diff.reference * DBL_EPSILON * k);
                CHECK(rel < 10, "ZGEMM order=%d ta=%d tb=%d rel=%g", order, ta, tb, rel);
            }
        }
    }

    // Every active output must ignore the poisoned C when beta is zero.
    constexpr int nh = 131, kh = 73;
    Buffer<Z> ah(nh*kh), ch(nh*nh), before(nh*nh);
    fill_general_colmajor(nh, kh, ah, nh, 4004, 1);
    std::fill_n(ch.data, nh*nh, Z{NAN, -INFINITY});
    before.copy(ch);
    CHECK(!ozaki_sme_neon_zherk_lower(nh, kh, -1.5, ah, nh, 0, ch, nh), "ZHERK beta=0");
    check_upper("ZHERK", nh, ch, before, nh);
    Comparison diff;
    for (int j = 0; j < nh; ++j) {
        CHECK(ch[j*nh+j].im == 0 && isfinite(ch[j*nh+j].re), "ZHERK diagonal %d", j);
        for (int i = j; i < nh; ++i) {
            Z dot{};
            for (int p = 0; p < kh; ++p) dot = dot + ah[p*nh+i] * z_conj(ah[p*nh+j]);
            scale_entry(dot, -1.5);
            diff.compare(ch[j*nh+i], dot);
        }
    }
    CHECK(diff.error <= 10 * kh * DBL_EPSILON * diff.reference, "ZHERK lower err=%g", diff.error);
}

// Check L X = B with an implicit unit diagonal, or X L^H = B with a stored diagonal.
// Both shapes exercise the planar recursion and have nontrivial leading dimensions.
static void planar_trsm(bool right, int variant) {
    constexpr int order = 192, ldl = 205;
    const int m = right ? 200 : order, n = right ? order : 200, ldb = right ? 209 : 207;
    const bool imag_only = variant == 3;
    const double im = variant == 1 ? 1e-6 : variant == 2 ? 0 : 1;
    const double re_scale = imag_only ? 0 : .15 / sqrt(double(order));
    const double im_scale = im * .15 / sqrt(double(order));
    Buffer<Z> l(ldl*order), b(ldb*n), original(ldb*n);
    for (int j = 0; j < order; ++j) {
        std::fill_n(l.data + j*ldl, j+1, Z{NAN, right ? INFINITY : -INFINITY});
        if (right) l[j*ldl+j] = imag_only ? Z{2.5, -1.25} : Z{2.5 + .01*(j%7), 0};
        for (int i = j+1; i < order; ++i) {
            Z v = gen_general_entry(i, j, (right ? 0x303 : 0x101) + variant, 1);
            l[j*ldl+i] = {v.re * re_scale, v.im * im_scale};
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            Z v = gen_general_entry(i, j, (right ? 0x404 : 0x202) + variant, 1);
            if (imag_only) v.re = 0;
            else if (variant == 2) v.im = 0;
            else v.im *= im;
            b[j*ldb+i] = v;
        }
    }
    original.copy(b);
    auto run = right ? ozaki_sme_neon_ztrsm_right_lower_conjtrans : ozaki_sme_neon_ztrsm_left_lower_unit;
    CHECK(!run(m, n, l, ldl, b, ldb), "planar TRSM right=%d variant=%d", right, variant);
    Comparison diff;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            Z sum{};
            if (right) {
                for (int p = 0; p <= j; ++p) sum = sum + b[p*ldb+i] * z_conj(l[p*ldl+j]);
            } else {
                sum = b[j*ldb+i];
                for (int p = 0; p < i; ++p) sum = sum + l[p*ldl+i] * b[j*ldb+p];
            }
            diff.compare(sum, original[j*ldb+i]);
        }
    }
    CHECK(isfinite(diff.error) && diff.error <= 1e-12 * diff.reference * order,
          "planar TRSM right=%d variant=%d residual=%g", right, variant, diff.error);
}

static void test_sme_neon_planar_trsm_and_tall_panel() {
    for (bool right : {false, true})
        for (int variant = 0; variant < 4; ++variant) planar_trsm(right, variant);

    constexpr int m = 1088, n = 96;
    Buffer<Z> a(m*n), before(m*n);
    Buffer<int> pivots(n);
    fill_general_colmajor(m, n, a, m, 0x7777, 1);
    before.copy(a);
    int info = ozaki_sme_neon_zgetrf_panel(m, n, a, m, pivots);
    CHECK(!info, "tall ZGETRF info=%d", info);
    double err = factor_error<Z>(m, n, before, m, a, m, pivots);
    CHECK(isfinite(err) && err < 2, "tall ZGETRF err=%g", err);
    a.copy(before);
    std::fill_n(a.data + 37*m, m, Z{});
    info = ozaki_sme_neon_zgetrf_panel(m, n, a, m, pivots);
    CHECK(info == 38, "tall ZGETRF singular column 37 info=%d", info);
}

static void test_division_rounding_limits() {
    constexpr double prev_max = 0x1.ffffffffffffep+1023;
    constexpr double tiny = 0x1p-1074;
    const struct { Z rhs, diag, want; } cases[] = {
        // The small denominator square moves the quotient below the overflow midpoint.
        {{DBL_MAX, 0x1.ffffffa57d86dp+1023}, {1, 0x1.0000002d413cap-54},
         {DBL_MAX, 0x1.ffffffa57d86cp+1023}},
        // Rounded intermediate quotients can also land on the finite side.
        {{0x1.7ed1662b24808p+1022, 0x1.335c8cebf6c29p+964},
         {0x1.7ba4bb721d7efp-3, 0x1.7ece07911e697p-3}, {INFINITY, -INFINITY}},
        // Check both directions across the midpoint below DBL_MAX.
        {{0x1.0d16ef001a2c8p+1023, -0x1.48f76e0d13989p+971},
         {0x1.0321e06b96823p-1, 0x1.965e770a13a02p-4}, {prev_max, -0x1.9174f81eaaa78p+1021}},
        {{0x1.dc9e5807b99a7p+1021, -0x1.2722d9e5f60a3p+965},
         {0x1.913d714824800p-3, 0x1.5bd2334338b20p-4}, {DBL_MAX, -0x1.bbd5c936f0164p+1022}},
        {{prev_max, -0x1p970}, {0.5, 0.5}, {prev_max, -prev_max}},
        {{0x1.ffffffffffffdp+1023, 0x1.ffffffa57d86dp+1023}, {1, 0x1.0000002d413cap-54},
         {0x1.ffffffffffffdp+1023, 0x1.ffffffa57d86cp+1023}},
        // These exact real quotients lie below, at and above the midpoint.
        {{DBL_MAX, 0x1.fffffffffffffp+969}, {0.5, 0.5}, {DBL_MAX, -DBL_MAX}},
        {{DBL_MAX, 0x1p970}, {0.5, 0.5}, {INFINITY, -prev_max}},
        {{DBL_MAX, 0x1.0000000000001p+970}, {0.5, 0.5}, {INFINITY, -prev_max}},
        {{DBL_MAX, 1}, {0.5, 0}, {INFINITY, 2}},
        // The two components round on opposite sides of the first subnormal midpoint.
        {{tiny, tiny}, {2, 0x1p-100}, {tiny, 0}},
        {{tiny, tiny}, {2, 0x1p-1072}, {tiny, 0}},
        {{tiny, tiny}, {2, 0x1p-1073}, {tiny, 0}},
        {{tiny, tiny}, {2, tiny}, {tiny, 0}},
    };
    for (const auto &test : cases) {
        Z a = test.rhs, want = test.want;
        for (int phase = 0; phase < 4; ++phase) {
            Z rhs = a;
            const int rc = ozaki_sme_neon_ztrsm_left_upper(1, 1, &test.diag, 1, &rhs, 1);
            CHECK(!rc && !std::memcmp(&rhs, &want, sizeof(rhs)),
                  "complex division (%a,%a)/(%a,%a): got (%a,%a), expected (%a,%a), rc=%d",
                  a.re, a.im, test.diag.re, test.diag.im, rhs.re, rhs.im, want.re, want.im, rc);
            a = {-a.im, a.re};
            want = {-want.im, want.re};
        }
    }
}

static void test_zpotrf_edge_cases(Context ctx) {
    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.nb = opt.her_leaf = opt.gpu_min_trailing = 64;
    opt.trailing_backend = OZAKI_BACKEND_METAL;
    int info = -1;
    ozaki_zsolver_profile_t prof;
    CHECK(!ozaki_metal_zpotrf(ctx, 0, nullptr, 1, &opt, &info, &prof) && info == 0, "ZPOTRF N=0");
    CHECK(!ozaki_metal_zpotrs(0, 1, nullptr, 1, nullptr, 1), "ZPOTRS N=0");

    constexpr int n = 192;
    Buffer<Z> a(n*n), before(n*n);
    auto factor = [&] { return ozaki_metal_zpotrf(ctx, n, a, n, &opt, &info, &prof); };
    auto expect = [&](int expected) {
        if (expected < 0) before.copy(a);
        int rc = factor();
        CHECK(rc == expected && (rc < 0 ? before.matches(a) : info == rc),
              "ZPOTRF expected %d got rc=%d info=%d", expected, rc, info);
    };
    fill_hpd_colmajor(n, a, n, 111, 1);
    a[135*n+135] = {-2, 0};
    expect(136);
    fill_hpd_colmajor(n, a, n, 112, 1);
    a[17*n+17] = {};
    expect(18);
    fill_hpd_colmajor(n, a, n, 113, 1);
    a[99*n+99].im = .25;
    expect(100);
    fill_hpd_colmajor(n, a, n, 114, 1);
    a[140*n+140] = {NAN, 0};
    expect(141);
    fill_hpd_colmajor(n, a, n, 115, 1);
    a[10*n+150] = {1, NAN};
    expect(-1);
    fill_hpd_colmajor(n, a, n, 116, 1);
    a[70*n+70] = {INFINITY, 0};
    expect(-1);

    // Duplicate row and column 129. The next pivot must report info = 131.
    fill_hpd_colmajor(n, a, n, 117, 1);
    for (int i = 0; i < n; ++i) {
        a[130*n+i] = a[129*n+i];
        a[i*n+130] = a[i*n+129];
    }
    a[130*n+130] = a[129*n+129];
    expect(131);

    // Finite L21 overflows the trailing ZHERK. Keep every upper bit.
    fill_hpd_colmajor(n, a, n, 118, 1);
    for (int j = 0; j < 64; ++j) std::fill_n(a.data + j*n + 64, n-64, Z{1e160, -1e160});
    set_upper(n, a, n, {NAN, -0.0});
    before.copy(a);
    int rc = factor();
    CHECK(rc > 0 && info == rc, "overflow ZPOTRF rc=%d info=%d", rc, info);
    check_upper("overflow ZPOTRF", n, a, before, n);
}

static void test_zgetrf_edge_cases(Context ctx) {
    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.nb = 64;
    opt.gpu_min_trailing = 64;
    opt.trailing_backend = OZAKI_BACKEND_METAL;

    int info = -1;
    ozaki_zsolver_profile_t prof;
    CHECK(ozaki_metal_zgetrf(ctx, 0, 5, nullptr, 1, nullptr, &opt, &info, &prof) == 0 && info == 0, "M=0 failed");
    CHECK(ozaki_metal_zgetrf(ctx, 5, 0, nullptr, 5, nullptr, &opt, &info, &prof) == 0 && info == 0, "N=0 failed");
    CHECK(ozaki_metal_zgetrs(0, 1, nullptr, 1, nullptr, nullptr, 1) == 0, "zgetrs N=0 failed");

    // The small-RHS solver switches to its blocked path at n = 512.
    for (int size : {1, 512}) {
        std::vector<Z> lu(size * size), b(size * 4);
        std::vector<int> piv(size);
        for (int i = 0; i < size; ++i) {
            piv[i] = i;
            const Z d = i % 2 ? Z{0x1p-1072, 0x1p-1073} : Z{0x1p1023, 0x1p1023};
            lu[i * size + i] = d;
            for (int j = 0; j < 4; ++j) b[j * size + i] = j % 2 ? Z{-d.im, d.re} : Z{d.re / 2, d.im / 2};
        }
        CHECK(!ozaki_metal_zgetrs(size, 4, lu.data(), size, piv.data(), b.data(), size), "zgetrs n=%d", size);
        int wrong = 0;
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < size; ++i) {
                const Z x = b[j * size + i];
                wrong += x.re != (j % 2 ? 0 : 0.5) || x.im != j % 2;
            }
        CHECK(!wrong, "zgetrs n=%d changed %d exact solutions", size, wrong);
    }

    constexpr int n = 192;
    Buffer<Z> a(n*n), before(n*n);
    Buffer<int> pivots(n), original(n);
    auto factor = [&] { return ozaki_metal_zgetrf(ctx, n, n, a, n, pivots, &opt, &info, &prof); };
    auto singular = [&](int seed, int column) {
        fill_general_colmajor(n, n, a, n, seed, 1);
        std::fill_n(a.data + column*n, n, Z{});
        int rc = factor();
        CHECK(rc == column + 1 && info == rc, "ZGETRF zero column %d rc=%d info=%d", column, rc, info);
    };
    singular(701, 135);
    singular(702, 0);

    std::fill_n(pivots.data, n, -77);
    original.copy(pivots);
    auto reject = [&](int seed, int i, int j, Z value) {
        fill_general_colmajor(n, n, a, n, seed, 1);
        a[j*n+i] = value;
        before.copy(a);
        CHECK(factor() == -1 && before.matches(a) && original.matches(pivots),
              "ZGETRF failed to reject (%d,%d) before writing", i, j);
    };
    reject(703, 80, 120, {NAN, 1});
    reject(704, 190, 5, {1, -INFINITY});
}

static void check_inverse(int n, bool unit, const Z *l, int ldl, const Z *w, int ldw) {
    int upper_bad = 0;
    Comparison residual;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            const Z v = w[j*ldw+i];
            if (v.re != 0 || v.im != 0) ++upper_bad;
        }
        for (int i = j; i < n; ++i) {
            Z sum{};
            for (int k = j; k <= i; ++k) {
                Z v = unit && i == k ? Z{1, 0} : l[k*ldl+i];
                sum = sum + v * w[j*ldw+k];
            }
            residual.compare(sum, Z{i == j ? 1. : 0., 0});
        }
    }
    CHECK(!upper_bad, "ZTRTRI upper nonzero (%d entries, n=%d)", upper_bad, n);
    CHECK(residual.error <= 1e-12, "ZTRTRI n=%d unit=%d ||L*W-I||=%g", n, unit, residual.error);
}

static void test_ztrtri_and_guard() {
    constexpr Z poison{NAN, NAN};
    for (int n : {1, 17, 64, 65, 129, 256}) {
        const int ldl = n + 7, ldw = n + 5;
        Buffer<Z> l(ldl*n), before(ldl*n), w(ldw*n);
        for (int unit : {0, 1}) {
            // Poison the implicit diagonal and every inactive/padded entry.
            std::fill_n(l.data, ldl*n, poison);
            for (int j = 0; j < n; ++j) {
                if (!unit) l[j*ldl+j] = {2.5 + .01*(j%13), j%2 ? .3 : 0};
                for (int i = j+1; i < n; ++i) {
                    l[j*ldl+i] = gen_general_entry(i, j, 0x414141 + n, 1);
                    scale_entry(l[j*ldl+i], .25 / sqrt(double(n)));
                }
            }
            before.copy(l);
            std::fill_n(w.data, ldw*n, poison);
            double cond = 0;
            int rc = ozaki_sme_neon_ztrtri_lower_guarded(n, unit, l, ldl, w, ldw, 1e4, &cond);
            CHECK(!rc && isfinite(cond) && cond >= 1 && cond <= 1e4,
                  "ZTRTRI n=%d unit=%d rc=%d cond=%g", n, unit, rc, cond);
            CHECK(before.matches(l), "ZTRTRI modified L n=%d unit=%d", n, unit);
            check_inverse(n, unit, l, ldl, w, ldw);

            if (unit || n != 65) continue;
            Buffer<Z> scaled(ldl*n);
            CHECK(scaled.data != nullptr, "allocate scaled factor");
            for (double scale : {1e80, 1e-80}) {
                scaled.copy(l);
                for (int j = 0; j < n; ++j)
                    for (int i = j; i < n; ++i) scale_entry(scaled[j*ldl+i], scale);
                double estimate = 0;
                rc = ozaki_sme_neon_ztrtri_lower_guarded(n, 0, scaled, ldl, w, ldw, 1e4, &estimate);
                CHECK(!rc && fabs(estimate - cond) / cond < 1e-12,
                      "ZTRTRI scale=%g cond=%g vs %g", scale, estimate, cond);
            }
        }
    }

    // Ill-conditioned unit lower, singular diagonal and off-diagonal NaN.
    constexpr int n = 64;
    Buffer<Z> l(n*n), w(n*n);
    for (int j = 0; j < n; ++j) {
        l[j*n+j] = {1, 0};
        if (j+1 < n) l[j*n+j+1] = {-2, .5};
    }
    double cond = 0;
    auto reject = [&](int unit) { return ozaki_sme_neon_ztrtri_lower_guarded(n, unit, l, n, w, n, 1e4, &cond); };
    CHECK(reject(1) == 1, "ZTRTRI ill-conditioned unit L");
    std::fill_n(l.data, n*n, Z{});
    for (int j = 0; j < n; ++j) l[j*n+j] = {1, 0};
    l[17*n+17] = {};
    CHECK(ozaki_sme_neon_ztrtri_lower_nonunit(n, l, n, w, n) == 18, "ZTRTRI singular info");
    CHECK(reject(0) == 1, "ZTRTRI singular guard");
    l[17*n+17] = {1, 0};
    l[5*n+23] = {NAN, 0};
    CHECK(reject(1) == 1, "ZTRTRI NaN guard");
}

static void residual_pair(int n, int nrhs) {
    const int lda = n+5, ldx = n+3, ldb = n+4, ldr = n+6;
    Buffer<Z> a(lda*n), x(ldx*nrhs), b(ldb*nrhs), r(ldr*nrhs);
    fill_rhs<Z>(n, nrhs, x, ldx, 0x77002 + nrhs);
    fill_rhs<Z>(n, nrhs, b, ldb, 0x77003 + n);
    for (bool lower : {false, true}) {
        if (lower) {
            fill_hpd_colmajor(n, a, lda, 0x88001 + n, 1);
            set_upper(n, a, lda, {NAN, NAN});
        } else fill_general_colmajor(n, n, a, lda, 0x77001 + n, 1);
        auto run = lower ? ozaki_sme_neon_zresidual_herm_lower : ozaki_sme_neon_zresidual_general;
        CHECK(!run(n, nrhs, a, lda, x, ldx, b, ldb, r, ldr),
              "Z residual lower=%d n=%d nrhs=%d", lower, n, nrhs);
        Comparison diff;
        for (int c = 0; c < nrhs; ++c) {
            for (int i = 0; i < n; ++i) {
                Z sum{};
                for (int j = 0; j < n; ++j) {
                    Z v = lower && i < j ? z_conj(a[i*lda+j]) : a[j*lda+i];
                    if (lower && i == j) v.im = 0;
                    sum = sum + v * x[c*ldx+j];
                }
                diff.compare(r[c*ldr+i], b[c*ldb+i] - sum);
            }
        }
        CHECK(diff.error <= 1e-11 * n * (lower ? n : 1),
              "Z residual lower=%d n=%d nrhs=%d err=%g", lower, n, nrhs, diff.error);
    }
}

static void test_residuals() {
    for (int n : {1, 17, 129, 513})
        for (int nrhs : {1, 3, 5}) residual_pair(n, nrhs);
}

// On pre-SME devices a full 12x8 tile preloads C. The tails add C
// after each 256-term reduction. Cancellation distinguishes both choices.
static void test_fp32_rounding() {
    if (ozaki_cpu_sme_neon_available()) return;
    constexpr int m = 13, n = 9, k = 257;
    float a[m*k] = {}, b[k*n] = {}, c[m*n];
    for (int i = 0; i < m; ++i)
        for (int p : {0, 1, 255, 256}) a[p*m + i] = 1;
    for (int j = 0; j < n; ++j) {
        const int start = j*k + (j == 7 ? 255 : 0);
        b[start] = 0x1p24f;
        b[start+1] = -0x1p24f;
        for (int i = 0; i < m; ++i) c[j*m + i] = 1;
    }
    CHECK(ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
              OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k, 1, a, m, b, k, 1, c, m) == 0,
          "FP32 panel cancellation");
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            const float expected = j != 7 && (i == 12 || j == 8) ? 1 : 0;
            CHECK(c[j*m + i] == expected, "FP32 panel rounding (%d,%d)", i, j);
        }
}

static void panel_sgemm(int m, int n, int k, int index, bool trans_a, bool trans_b) {
    constexpr float alphas[] = {1, -1, .75f}, betas[] = {0, 1, -.5f};
    const float alpha = alphas[(index + trans_a) % 3], beta = betas[(index + trans_b) % 3];
    const int ta = trans_a ? OZAKI_TRANS : OZAKI_NO_TRANS, tb = trans_b ? OZAKI_TRANS : OZAKI_NO_TRANS;
    const int ma = trans_a ? k : m, na = trans_a ? m : k;
    const int mb = trans_b ? n : k, nb = trans_b ? k : n;
    const int lda = ma + 3, ldb = mb + 5, ldc = m + 7;
    Buffer<float> a(lda*na), b(ldb*nb), c(ldc*n), before(ldc*n);
    auto fill = [index](float *dst, int rows, int cols, int ld, int seed, bool poison = false) {
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < rows; ++i)
                dst[j*ld+i] = poison ? NAN : float(gen_general_entry(i, j, seed + index, 0).re);
    };
    fill(a, ma, na, lda, 0xA01);
    fill(b, mb, nb, ldb, 0xB02);
    fill(c, m, n, ldc, 0xC03, beta == 0);
    before.copy(c);
    CHECK(!ozaki_sme_neon_zsolver_fp32_sgemm_for_test(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc),
          "panel SGEMM %dx%dx%d ta=%d tb=%d", m, n, k, ta, tb);
    Comparison diff;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double sum = 0;
            for (int p = 0; p < k; ++p) {
                double av = a[trans_a ? i*lda+p : p*lda+i];
                double bv = b[trans_b ? p*ldb+j : j*ldb+p];
                sum += av * bv;
            }
            double ref = beta == 0 ? alpha * sum : beta * double(before[j*ldc+i]) + alpha * sum;
            double got = c[j*ldc+i];
            CHECK(isfinite(got), "panel SGEMM non-finite (%d,%d)", i, j);
            diff.add(fabs(got - ref), fabs(ref));
        }
    }
    double limit = (diff.reference + 1) * FLT_EPSILON * (k + 4) * 4;
    CHECK(diff.error <= limit, "panel SGEMM %dx%dx%d ta=%d tb=%d err=%g > %g",
          m, n, k, ta, tb, diff.error, limit);

    // Larger products must match the shared SME/NEON backend bit for bit.
    if (min({m, n, k}) < 16 || 2ULL*m*n*k < 262144) return;
    Buffer<float> direct(ldc*n);
    direct.copy(before);
    CHECK(!ozaki_cpu_sme_neon_sgemm(OZAKI_COL_MAJOR, ta, tb, m, n, k,
                                     alpha, a, lda, b, ldb, beta, direct, ldc), "direct SGEMM");
    for (int j = 0; j < n; ++j)
        CHECK(!memcmp(c.data + j*ldc, direct.data + j*ldc, m*sizeof(float)), "panel SGEMM column %d", j);
}

static double fp32_factor_error(int m, int n, const Z *before, const Z *a, int ld, const int *pivots) {
    return factor_error(m, n, before, ld, a, ld, pivots) * (DBL_EPSILON / double(FLT_EPSILON));
}

static void panel_lu(int m, int n, int ld, int seed, double scale = 1) {
    Buffer<Z> a(ld*n), before(ld*n);
    Buffer<int> pivots(min(m, n));
    fill_general_colmajor(m, n, a, ld, seed, 1);
    if (scale != 1)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) scale_entry(a[j*ld+i], scale);
    before.copy(a);
    CHECK(!ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, a, ld, pivots),
          "FP32 LU %dx%d scale=%g", m, n, scale);
    // Restore the original magnitude for verification. Only U carries the scale.
    if (scale != 1) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                scale_entry(before[j*ld+i], 1 / scale);
                if (i <= j) scale_entry(a[j*ld+i], 1 / scale);
            }
        }
    }
    double err = fp32_factor_error(m, n, before, a, ld, pivots);
    CHECK(isfinite(err) && err < 10, "FP32 LU %dx%d scale=%g err=%g", m, n, scale, err);
}

static void panel_lu_guards() {
    constexpr int m = 128, n = 64, ld = 133;
    Buffer<Z> a(ld*n), before(ld*n);
    Buffer<int> pivots(n), original(n);
    std::fill_n(pivots.data, n, -99);
    original.copy(pivots);
    auto factor = [&] {
        before.copy(a);
        return ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, a, ld, pivots);
    };
    auto reject = [&](const char *label) {
        CHECK(factor() == 1 && before.matches(a) && original.matches(pivots),
              "FP32 LU %s must preserve A and pivots", label);
    };

    // The spike misses the sample grid. Exact repacking should still succeed.
    fill_general_colmajor(m, n, a, ld, 0x5300, 1);
    a[3*ld+3] = {1e9, -5e8};
    CHECK(!factor(), "FP32 LU spike repack");
    double err = fp32_factor_error(m, n, before, a, ld, pivots);
    CHECK(err <= 2, "FP32 LU spike err=%g", err);
    pivots.copy(original);

    fill_general_colmajor(m, n, a, ld, 0x5301, 1);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) scale_entry(a[j*ld+i], i < 64 ? 1e40 : 1e-40);
    reject("wide range");
    fill_general_colmajor(m, n, a, ld, 0x5302, 1);
    std::fill_n(a.data + 37*ld, m, Z{});
    reject("singular");
    fill_general_colmajor(m, n, a, ld, 0x5303, 1);
    a[12*ld+55].im = NAN;
    reject("NaN");
    a[12*ld+55].im = INFINITY;
    reject("Inf");
}

static void panel_cholesky(int n, int seed, double scale) {
    const int ld = n + 7;
    Buffer<Z> a(ld*n), original(ld*n), before(ld*n);
    fill_hpd_colmajor(n, a, ld, seed, 1);
    original.copy(a);
    set_upper(n, a, ld, {NAN, NAN});
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i) scale_entry(a[j*ld+i], scale);
    before.copy(a);
    CHECK(!ozaki_sme_neon_zpotrf_lower_fp32_guarded(n, a, ld), "FP32 ZPOTRF n=%d scale=%g", n, scale);
    check_upper("FP32 ZPOTRF", n, a, before, ld);
    for (int j = 0; j < n; ++j) {
        Z d = a[j*ld+j];
        CHECK(d.re > 0 && isfinite(d.re) && !d.im, "FP32 ZPOTRF diagonal n=%d j=%d", n, j);
        for (int i = j; i < n; ++i) {
            a[j*ld+i].re /= sqrt(scale);
            a[j*ld+i].im /= sqrt(scale);
        }
    }
    double err = fp32_factor_error(n, n, original, a, ld, nullptr);
    CHECK(isfinite(err) && err < 10, "FP32 ZPOTRF n=%d scale=%g err=%g", n, scale, err);
}

static void panel_updates() {
    constexpr int n = 131, k = 73, m = 197, lda = n+5, ldc = n+7, ldb = m+3;
    Buffer<Z> a(lda*k), c(ldc*n), c64(ldc*n), l(ldc*n), b(ldb*n), b64(ldb*n);
    fill_general_colmajor(n, k, a, lda, 0x5501, 1);
    fill_hpd_colmajor(n, c, ldc, 0x5502, 1);
    set_upper(n, c, ldc, {NAN, NAN});
    c64.copy(c);
    CHECK(!ozaki_sme_neon_zherk_lower_fp32_guarded(n, k, -1, a, lda, 1, c, ldc), "FP32 ZHERK");
    CHECK(!ozaki_sme_neon_zherk_lower(n, k, -1, a, lda, 1, c64, ldc), "FP64 ZHERK");
    check_upper("FP32 ZHERK", n, c, c64, ldc);
    auto update = compare_matrix(n, n, c, c64, ldc, true);
    CHECK(update.error <= update.reference * FLT_EPSILON * k * 4, "FP32 ZHERK err=%g", update.error);

    fill_hpd_colmajor(n, l, ldc, 0x5503, 1);
    CHECK(!ozaki_sme_neon_zpotrf_lower(n, l, ldc), "ZPOTRF setup");
    set_upper(n, l, ldc, {NAN, NAN});
    fill_general_colmajor(m, n, b, ldb, 0x5504, 1);
    b64.copy(b);
    CHECK(!ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, l, ldc, b, ldb), "FP32 TRSM");
    CHECK(!ozaki_sme_neon_ztrsm_right_lower_conjtrans(m, n, l, ldc, b64, ldb), "FP64 TRSM");
    auto solve = compare_matrix(m, n, b, b64, ldb);
    CHECK(solve.error <= solve.reference * FLT_EPSILON * n * 8, "FP32 TRSM err=%g", solve.error);

    fill_hpd_colmajor(n, c, ldc, 0x5505, 1);
    c[20*ldc+20].im = .5;
    c64.copy(c);
    CHECK(ozaki_sme_neon_zpotrf_lower_fp32_guarded(n, c, ldc) == 1 && c64.matches(c),
          "FP32 ZPOTRF must reject non-real diagonal before writing");
    b[0] = {1e40, 0};
    b[1] = {1e-40, 0};
    b64.copy(b);
    CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, l, ldc, b, ldb) == 1 && b64.matches(b),
          "FP32 TRSM must reject wide range before writing");
}

static void test_fp32_panels() {
    test_fp32_rounding();
    constexpr int shapes[][3] = {{1,1,1}, {11,7,13}, {12,8,16}, {97,83,271}, {260,140,180}};
    int index = 0;
    for (auto [m, n, k] : shapes) {
        for (bool ta : {false, true})
            for (bool tb : {false, true}) panel_sgemm(m, n, k, index, ta, tb);
        ++index;
    }
    constexpr int dims[][2] = {{17,13}, {64,64}, {192,96}, {1088,96}, {96,192}};
    int seed = 0x5100;
    for (auto [m, n] : dims) panel_lu(m, n, m+5, seed++);
    panel_lu(256, 96, 263, 0x5200, 1e150);
    panel_lu(256, 96, 263, 0x5201, 1e-150);
    panel_lu_guards();
    panel_cholesky(64, 0x5400, 1);
    panel_cholesky(160, 0x5401, 1e150);
    panel_cholesky(192, 0x5402, 1e-150);
    panel_updates();
}

static void guarded_products() {
    constexpr int m = 384, n = 384, k = 192;
    Buffer<Z> a(m*k), b(n*k), c(m*n), ref(m*n);
    for (int mode : {0, 1}) {
        double im = mode ? 1e-6 : 1;
        for (int conj : {0, 1}) {
            const int ldb = conj ? n : k, seed = mode*4 + conj;
            fill_general_colmajor(m, k, a, m, 0x9100 + seed, im);
            fill_general_colmajor(ldb, conj ? k : n, b, ldb, 0x9200 + seed, im);
            fill_general_colmajor(m, n, ref, m, 0x9300 + seed, im);
            c.copy(ref);
            CHECK(!ozaki_sme_neon_zgemm_sub_fp32_guarded(conj, m, n, k, a, m, b, ldb, c, m),
                  "3M subtract conj=%d im=%g", conj, im);
            CHECK(!ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, conj ? OZAKI_CONJ_TRANS : OZAKI_NO_TRANS,
                                        m, n, k, Z{-1, 0}, a, m, b, ldb, Z{1, 0}, ref, m), "3M reference");
            auto diff = compare_matrix(m, n, c, ref, m);
            double rel = diff.error / (diff.reference > 1e-30 ? diff.reference : 1);
            CHECK(isfinite(rel) && rel < 5e-5, "3M subtract conj=%d im=%g rel=%g", conj, im, rel);
        }
    }
    c.copy(ref);
    a[17].re = NAN;
    CHECK(ozaki_sme_neon_zgemm_sub_fp32_guarded(0, m, n, k, a, m, b, k, c, m) == 1 && ref.matches(c),
          "3M subtract NaN must not modify C");
}

static void guarded_inverse(int n, int unit, int seed, double scale) {
    Buffer<Z> l(n*n), w(n*n), ref(n*n);
    fill_general_colmajor(n, n, l, n, seed, 1);
    set_upper(n, l, n, {});
    const double off = scale * (.2 / sqrt(double(n)));
    for (int j = 0; j < n; ++j) {
        l[j*n+j] = unit ? Z{1, 0} : Z{scale * (2 + .001*(j%13)), scale * .1};
        for (int i = j+1; i < n; ++i) scale_entry(l[j*n+i], off);
    }
    double c32 = 0, c64 = 0;
    auto invert = [&](double limit) {
        return ozaki_sme_neon_ztrtri_lower_fp32_guarded(n, unit, l, n, w, n, limit, &c32);
    };
    int r32 = invert(1e4);
    int r64 = ozaki_sme_neon_ztrtri_lower_guarded(n, unit, l, n, ref, n, 1e4, &c64);
    CHECK(!r32 && !r64 && isfinite(c32) && c32 <= 1e4,
          "FP32 ZTRTRI n=%d unit=%d scale=%g rc=%d/%d cond=%g", n, unit, scale, r32, r64, c32);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            CHECK(!w[j*n+i].re && !w[j*n+i].im, "FP32 ZTRTRI upper nonzero (%d,%d)", i, j);
    auto diff = compare_matrix(n, n, w, ref, n);
    double rel = diff.reference > 0 ? diff.error / diff.reference : diff.error;
    CHECK(isfinite(rel) && rel <= 5e-5, "FP32 ZTRTRI n=%d unit=%d scale=%g rel=%g", n, unit, scale, rel);
    if (!unit && n == 64) {
        l[0] = {NAN, 0};
        CHECK(invert(1e4) > 0, "FP32 ZTRTRI NaN");
        l[0] = {1e-12, 0};
        CHECK(invert(10) > 0, "FP32 ZTRTRI condition");
    }
}

static void test_guarded_3m() {
    guarded_products();
    guarded_inverse(64, 0, 0x9700, 1);
    guarded_inverse(64, 1, 0x9701, 1);
    guarded_inverse(192, 0, 0x9704, 1e150);
    guarded_inverse(320, 0, 0x9708, 1e-150);

    constexpr int m = 384, n = 320;
    Buffer<Z> l(n*n), b(m*n), ref(m*n);
    fill_hpd_colmajor(n, l, n, 0x9801, 1);
    CHECK(!ozaki_sme_neon_zpotrf_lower(n, l, n), "ZPOTRF setup");
    fill_general_colmajor(m, n, ref, m, 0x9802, 1);
    b.copy(ref);
    CHECK(!ozaki_sme_neon_ztrsm_right_lower_conjtrans(m, n, l, n, ref, m), "TRSM reference");
    CHECK(!ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, l, n, b, m), "FP32 recursive TRSM");
    auto diff = compare_matrix(m, n, b, ref, m);
    double rel = diff.error / diff.reference;
    CHECK(rel <= 5e-5, "FP32 recursive TRSM rel=%g", rel);
}

static void test_all(Context ctx) {
    test_sme_neon_zgemm_and_herk();
    test_sme_neon_planar_trsm_and_tall_panel();
    test_ztrtri_and_guard();
    test_residuals();
    test_direct(ctx);
    test_zpotrf_edge_cases(ctx);
    test_zgetrf_edge_cases(ctx);
    test_refinement(ctx);
    test_guarded_ir(ctx);
    test_fp32_panels();
    test_krylov(ctx);
    test_guarded_3m();
}

int main(int argc, char **argv) {
    return run_solver_tests<Z>(argc, argv, test_all, stress, nullptr, test_division_rounding_limits);
}
