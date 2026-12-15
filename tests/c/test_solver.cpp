#include "ozaki_solver_test.h"
#include "../../csrc/ozaki_scaling.h"

using Real = System<double>;
constexpr int automatic = OZAKI_BACKEND_AUTO, neon = OZAKI_BACKEND_CPU_NEON;
constexpr int metal = OZAKI_BACKEND_METAL, accel = OZAKI_BACKEND_ACCELERATE;
constexpr int blas = OZAKI_BACKEND_OPENBLAS, sme = OZAKI_BACKEND_CPU_SME_NEON;
constexpr int fast = OZAKI_SCALE_FAST, accurate = OZAKI_SCALE_ACCU;

static void thread_limits() {
    CHECK(!ozaki_solver_barrier_for_test(), "solver barrier wakes and can be reused");
    const int budget = ozaki_cpu_thread_budget();
    enum { K = 384, N = 11 };
    double b[K * N];
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            b[k * N + j] = j == 0 ? 0.0 : ldexp((k + j) % 13 - 6, 90 * j - 459);
        }
    }
    int32_t shifts[N];
    int workers = 0;
    const double log2_budget = 121.0;
    const int rc = ozaki_metal_scale_cols_rowstrip_for_test(K, N, b, log2_budget, shifts, &workers);
    CHECK(rc == 0 && workers == ozaki_cpu_limit_threads(K / 32),
          "row-strip worker budget: rc=%d workers=%d cap=%d", rc, workers, budget);
    if (rc == 0) {
        for (int j = 0; j < N; ++j) {
            CHECK(shifts[j] == ozaki_fast_shift_vector(K, b + j, N, log2_budget),
                  "row-strip exponent column %d", j);
        }
    }
}

static void test_invalid_chol_mode() {
    const double original[] = {4, 1, 1, 3}, rhs[] = {1, 2};
    for (int mode : {-1, 0, 1, 3, 99}) {
        ozaki_ir_options_t ir;
        ozaki_ir_options_init(&ir);
        auto &opt = ir.solver_opts;
        opt.trailing_backend = neon;
        opt.chol_mode = mode;
        double a[4], b[2];
        int p[] = {-2, -3};
        memcpy(a, original, sizeof(a));
        memcpy(b, rhs, sizeof(b));
        CHECK(ozaki_metal_dpotrf(nullptr, 2, a, 2, &opt, nullptr) == -1 &&
              !memcmp(a, original, sizeof(a)), "DPOTRF mode=%d before write", mode);
        CHECK(ozaki_metal_dgetrf(nullptr, 2, a, 2, p, &opt, nullptr) == -1 &&
              !memcmp(a, original, sizeof(a)) && p[0] == -2 && p[1] == -3, "DGETRF mode=%d before write", mode);
        for (auto run : {ozaki_metal_dposv_ir, ozaki_metal_dgesv_ir})
            CHECK(run(nullptr, 2, 1, a, 2, b, 2, &ir, nullptr) == -1 && !memcmp(b, rhs, sizeof(b)),
                  "%s mode=%d before write", run == ozaki_metal_dposv_ir ? "DPOSV" : "DGESV", mode);
    }
}

static void test_validation(Context ctx) {
    using Options = ozaki_solver_options_t;
    CHECK(sizeof(Options) == 44, "solver options ABI size=%zu", sizeof(Options));
    CHECK(sizeof(ozaki_solver_profile_t) == 80, "solver profile ABI size=%zu", sizeof(ozaki_solver_profile_t));
    CHECK(OZAKI_BACKEND_HYBRID_GPU_CPU == 5 && sme == 6, "frozen hybrid and SME/NEON backend IDs");
    CHECK(OZAKI_CHOL_GPU_DSYRK == 2, "GPU DSYRK ID");

    Options opt;
    ozaki_solver_options_init(&opt);
    CHECK(opt.nb == 256 && opt.s == 16 && opt.scale_mode == fast && opt.crt_mode == OZAKI_CRT_LIMB16 &&
          opt.panel_backend == automatic && opt.trailing_backend == metal && opt.lookahead == 1 &&
          opt.chol_mode == OZAKI_CHOL_GPU_DSYRK && opt.syrk_leaf == 0 &&
          opt.gpu_min_trailing == 128 && opt.tile_swizzle_log2 == 0, "solver defaults");

    // A zero-order problem still resolves the panel backend and resets the profile.
    int panel = ozaki_cpu_resolve_auto_backend(1);
    CHECK(panel == blas || panel == accel || panel == neon, "AUTO panel backend %d", panel);
    ozaki_solver_profile_t prof;
    for (bool chol : {false, true}) {
        memset(&prof, 0xA5, sizeof(prof));
        int rc = chol ? ozaki_metal_dpotrf(ctx, 0, nullptr, 1, nullptr, &prof)
                      : ozaki_metal_dgetrf(ctx, 0, nullptr, 1, nullptr, nullptr, &prof);
        CHECK(!rc, "empty factorization chol=%d rc=%d", chol, rc);
        CHECK(!prof.effective_nb && !prof.trailing_gpu_calls && !prof.nocopy_active &&
              prof.actual_panel_backend == panel && panel, "empty profile chol=%d actual=%d expected=%d",
              chol, prof.actual_panel_backend, panel);
    }
    CHECK(!ozaki_dgetrs(0, 4, nullptr, 1, nullptr, nullptr, 1), "DGETRS N=0");
    CHECK(!ozaki_dgetrs(4, 0, nullptr, 4, nullptr, nullptr, 4), "DGETRS nrhs=0");
    CHECK(!ozaki_dpotrs(0, 4, nullptr, 1, nullptr, 1), "DPOTRS N=0");
    CHECK(!ozaki_dpotrs(4, 0, nullptr, 4, nullptr, 4), "DPOTRS nrhs=0");

    auto cpu = opt;
    cpu.trailing_backend = neon;
    double a = 4;
    int pivot = -1;
    CHECK(!ozaki_metal_dgetrf(nullptr, 1, &a, 1, &pivot, &cpu, &prof) && !pivot, "DGETRF CPU without context");
    a = 4;
    CHECK(!ozaki_metal_dpotrf(nullptr, 1, &a, 1, &cpu, &prof) && fabs(a - 2) < 1e-15,
          "DPOTRF CPU without context");

    double dummy[16] = {1};
    int dipiv[4] = {0, 1, 2, 3};
    auto reject = [&](Context c, int n, double *buf, int ld, int *piv) {
        CHECK(ozaki_metal_dgetrf(c, n, buf, ld, piv, &opt, nullptr) < 0, "DGETRF invalid n=%d ld=%d", n, ld);
        CHECK(ozaki_metal_dpotrf(c, n, buf, ld, &opt, nullptr) < 0, "DPOTRF invalid n=%d ld=%d", n, ld);
    };
    reject(nullptr, 1, dummy, 1, dipiv);
    reject(ctx, -1, dummy, 1, dipiv);
    reject(ctx, 4, dummy, 3, dipiv);
    reject(ctx, 0, nullptr, 0, nullptr);
    reject(ctx, 4, nullptr, 4, dipiv);
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, nullptr, &opt, nullptr) < 0, "DGETRF null pivots");

    auto invalid = [&](int Options::*field, int value) {
        auto bad = opt;
        bad.*field = value;
        CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, nullptr) < 0, "DGETRF invalid option %d", value);
        CHECK(ozaki_metal_dpotrf(ctx, 4, dummy, 4, &bad, nullptr) < 0, "DPOTRF invalid option %d", value);
    };

    invalid(&Options::nb, -1);
    invalid(&Options::s, 25);
    invalid(&Options::s, -1);
    invalid(&Options::scale_mode, 9);
    invalid(&Options::crt_mode, 9);
    invalid(&Options::panel_backend, metal);
    invalid(&Options::panel_backend, 5);
    if (!ozaki_cpu_openblas_has_lapack()) invalid(&Options::panel_backend, blas);
    invalid(&Options::trailing_backend, 5);
    invalid(&Options::trailing_backend, 99);
    invalid(&Options::lookahead, 2);
    invalid(&Options::syrk_leaf, -4);
    invalid(&Options::gpu_min_trailing, -1);
    invalid(&Options::tile_swizzle_log2, 5);
    int bad_ipiv[4] = {0, 1, 4, 3};
    double rhs[4] = {1, 2, 3, 4};
    CHECK(ozaki_dgetrs(4, 1, dummy, 4, bad_ipiv, rhs, 4) < 0, "dgetrs out-of-range ipiv");
    CHECK(ozaki_dgetrs(-1, 1, dummy, 4, dipiv, rhs, 4) < 0, "dgetrs N<0");
    CHECK(ozaki_dgetrs(4, -1, dummy, 4, dipiv, rhs, 4) < 0, "dgetrs nrhs<0");
    CHECK(ozaki_dpotrs(-1, 1, dummy, 4, rhs, 4) < 0, "dpotrs N<0");
    CHECK(ozaki_dpotrs(4, 1, dummy, 3, rhs, 4) < 0, "dpotrs lda<N");
}

static void test_preflight(Context ctx) {
    for (int n : {16, 577}) {
        int lda = n == 16 ? n : n+4;
        for (bool chol : {false, true}) {
            Real sys(chol, n, 1, lda);
            sys.fill(chol ? 0x12C01 : 0x12A01, 0);
            if (n > 16) {
                sys.options.nb = 128;
                sys.options.gpu_min_trailing = 64;
            }
            std::iota(sys.pivots.begin(), sys.pivots.end(), 777);
            auto original = sys.pivots;
            auto check = [&](int i, int j, double value, int expected = -1) {
                auto &entry = sys.a[i + j*lda];
                double saved = entry;
                entry = value;
                int rc = sys.factor(ctx);
                CHECK(rc == expected, "preflight chol=%d (%d,%d) rc=%d want=%d", chol, i, j, rc, expected);
                if (expected < 0) {
                    CHECK(sys.factors.matches(sys.a) && sys.pivots == original, "preflight wrote output");
                } else {
                    CHECK(upper<double>(n, sys.factors, sys.a, lda), "preflight changed upper");
                }
                entry = saved;
            };
            if (chol) {
                check(4, 4, INFINITY);
                check(9, 3, NAN);
                check(n-1, n-1, INFINITY);
                check(n-1, n-1, -INFINITY, n);
                check(n-1, n-1, NAN, n);
            } else check(5, 7, NAN);
            for (double bad : {NAN, INFINITY, -INFINITY}) {
                check(n-1, 0, bad);
                check(n-1, n-1-chol, bad);
            }
        }
    }
}

static void direct(Context ctx, bool chol, int n, int lda, int nb, int nrhs, int policy,
                   int panel, int trailing, int threshold, int scale, int swizzle,
                   bool aligned, uint64_t seed) {
    Real sys(chol, n, nrhs, lda, n+(chol ? 7 : 5), n, aligned);
    sys.fill(seed, seed ^ (chol ? 0x7777 : 0x9999), 1, 1);
    auto &opt = sys.options;
    opt.nb = nb;
    if (chol) opt.syrk_leaf = policy;
    else opt.lookahead = policy;
    opt.panel_backend = panel;
    opt.trailing_backend = trailing;
    opt.gpu_min_trailing = threshold;
    opt.scale_mode = scale;
    opt.tile_swizzle_log2 = swizzle;
    sys.direct(ctx, 16, 1e-13);
}

static void test_direct(Context ctx) {
    for (int n : {1, 17, 65, 193, 385, 512}) {
        for (int nb : {32, 64, 128}) {
            int threshold = n >= 193 ? 64 : 32;
            int seed = n*31 + nb;
            direct(ctx, false, n, n, nb, 1, 0, neon, metal, threshold, fast, 0, false, 0x1000 + seed);
            direct(ctx, false, n, n+13, nb, 4, 1, neon, metal, threshold, fast, 0, false, 0x2000 + seed);
            direct(ctx, true, n, nb == 64 ? n+11 : n, nb, 4, 0, neon, metal, threshold,
                   fast, 0, n == 512 && nb != 64, 0x5800 + n*37 + nb);
        }
    }

    int padded_lda = 256 + get_page_size() / sizeof(double);

    if (ozaki_cpu_accelerate_available()) {
        direct(ctx, false, 256, 256, 64, 4, 1, accel, metal, 64, fast, 0, true, 0xA101);
        direct(ctx, false, 256, 267, 64, 4, 0, accel, accel, 128, fast, 0, false, 0xA102);
    }
    direct(ctx, false, 256, 263, 64, 4, 1, neon, neon, 128, fast, 0, false, 0xA103);
    direct(ctx, false, 256, 256, 64, 2, 1, neon, metal, 64, accurate, 2, true, 0xA104);
    direct(ctx, false, 256, 264, 64, 4, 0, neon, metal, 64, fast, 0, true, 0xA106);
    direct(ctx, false, 256, 264, 64, 4, 1, neon, metal, 64, fast, 0, true, 0xA107);
    direct(ctx, false, 256, padded_lda, 64, 4, 1, neon, metal, 64, fast, 0, true, 0xA116);
    direct(ctx, false, 65, 71, 17, 3, 1, neon, metal, 0, fast, 0, false, 0xA108);
    if (ozaki_cpu_openblas_available()) {
        direct(ctx, false, 193, 200, 64, 4, 0, neon, blas, 128, fast, 0, false, 0xA105);
    }
    direct(ctx, false, 256, 256, 64, 4, 1, automatic, metal, 64, fast, 0, true, 0xA201);
    direct(ctx, false, 193, 201, 64, 3, 0, automatic, metal, 64, fast, 0, false, 0xA202);
    if (ozaki_cpu_openblas_has_lapack()) {
        direct(ctx, false, 256, 256, 64, 4, 1, blas, metal, 64, fast, 0, true, 0xA203);
        direct(ctx, false, 193, 201, 64, 4, 0, blas, metal, 64, fast, 0, false, 0xA204);
        direct(ctx, false, 193, 200, 64, 4, 0, blas, blas, 128, fast, 0, false, 0xA205);
    }

    if (ozaki_cpu_accelerate_available()) {
        direct(ctx, true, 256, 256, 64, 4, 0, accel, metal, 64, fast, 0, true, 0xC112);
        direct(ctx, true, 256, 265, 64, 4, 64, accel, accel, 128, fast, 0, false, 0xC103);
    }
    direct(ctx, true, 256, 261, 64, 4, 0, neon, neon, 128, fast, 0, false, 0xC114);
    direct(ctx, true, 256, 256, 64, 2, 0, neon, metal, 64, accurate, 2, true, 0xC115);
    direct(ctx, true, 256, 256, 64, 2, 0, neon, metal, 64, fast, 0, true, 0xC125);
    direct(ctx, true, 256, 264, 64, 4, 0, neon, metal, 64, fast, 0, true, 0xC129);
    direct(ctx, true, 256, padded_lda, 64, 4, 0, neon, metal, 64, fast, 0, true, 0xC139);
    direct(ctx, true, 131, 137, 17, 3, 0, neon, metal, 0, fast, 0, false, 0xC12A);
    direct(ctx, true, 131, 137, 17, 3, 0, neon, metal, 1, fast, 0, false, 0xC11A);
    if (ozaki_cpu_openblas_available()) {
        direct(ctx, true, 193, 200, 64, 4, 0, neon, blas, 128, fast, 0, false, 0xC117);
    }
    direct(ctx, true, 256, 256, 64, 4, 0, automatic, metal, 64, fast, 0, true, 0xC212);
    if (ozaki_cpu_openblas_has_lapack()) {
        direct(ctx, true, 256, 256, 64, 4, 0, blas, metal, 64, fast, 0, true, 0xC214);
        direct(ctx, true, 193, 200, 64, 4, 0, blas, blas, 128, fast, 0, false, 0xC216);
    }

    Real defaults(false, 65);
    defaults.fill(0xA109, 0xA10A, 1, 1);
    defaults.options = {};
    CHECK(defaults.factor(ctx) == -1 && defaults.factors.matches(defaults.a), "reject zero-initialized options");
    defaults.options.chol_mode = OZAKI_CHOL_GPU_DSYRK;
    CHECK(!defaults.factor(ctx) && !defaults.solve() && defaults.hpl() <= 16, "default LU with nb=0, s=0");
    defaults.factors.copy(defaults.a);
    CHECK(!ozaki_metal_dgetrf(ctx, 65, defaults.factors, 65, defaults.pivots.data(), nullptr, nullptr) &&
          !defaults.solve() && defaults.hpl() <= 16, "NULL LU options");

    Real scaled(false, 192, 2);
    scaled.fill(0xA10B, 0xA10C);
    for (int j = 0; j < 192; ++j) {
        double factor = pow(10.0, -6.0 * j / 191);
        for (int i = 0; i < 192; ++i) scaled.a[i + 192*j] *= factor;
    }
    scaled.options.nb = scaled.options.gpu_min_trailing = 64;
    CHECK(!scaled.factor(ctx) && !scaled.solve() && scaled.hpl() <= 16, "LU condition number near 1e6");
}

static void test_alignment_and_pivots(Context ctx) {
    for (int n : {512, 640}) {
        for (bool chol : {false, true}) {
            if (chol && n == 640) continue;
            Real serial(chol, n, 4), other(chol, n, 4), unaligned(chol, n, 4, n, n, n, false);
            uint64_t seed = chol ? 0x512C001 : (n == 640 ? 0x12B01 : 0x5120001);
            serial.fill(seed, seed+1, 1, n == 512);
            auto &opt = serial.options;
            opt.lookahead = 0;
            opt.nb = chol ? 64 : 128;
            opt.gpu_min_trailing = 64;
            serial.direct(ctx, 16, 1e-13);
            auto &p = serial.profile;
            CHECK(p.trailing_gpu_calls == n / opt.nb - 1 && !p.lookahead_overlap_ms,
                  "serial call count and overlap");
            for (Real *s : {&other, &unaligned}) {
                s->a.copy(serial.a);
                s->b.copy(serial.b);
                s->options = opt;
                s->options.lookahead = !chol;
                CHECK(!s->factor(ctx) && serial.factors.matches(s->factors) && serial.pivots == s->pivots,
                      "unaligned/lookahead bit parity n=%d chol=%d", n, chol);
                auto &q = s->profile;
                CHECK(q.nocopy_active == (s == &other) && q.trailing_gpu_calls == (chol ? 7 : n/64 - 3),
                      "NoCopy and update count %d", q.trailing_gpu_calls);
                CHECK(q.lookahead_overlap_ms >= 0 && q.lookahead_overlap_ms <= q.gpu_trailing_ms + .1 &&
                      q.lookahead_overlap_ms <= q.cpu_panel_ms + q.cpu_swap_ms + .1, "overlap out of range");
            }
            CHECK(!other.solve() && other.hpl() <= 16, "lookahead backsolve");
        }
    }
}

/* Build a dyadic L*U, then apply the inverse of two consecutive pivots
 * through the same row. L has nonzero entries in both [0,k) and [k,k_next)
 * for the second lookahead update, and U has a nonzero right-hand column. */
static void fill_lu_repeat_pivot_matrix(int N, int lda, int nb, double *A) {
    for (int j = 0; j < N; ++j) {
        double *col = A + j * lda;
        for (int i = 0; i < N; ++i) col[i] = (i == j) ? 4.0 : 0.0;
        for (int i = N; i < lda; ++i)
            col[i] = bits_to_f64(UINT64_C(0x7ff8000000000000) | uint64_t(j*lda + i));
    }

    const int last = N - 1;
    for (int i = 0; i < N; ++i) {
        const double l_i0 = (i == 0) ? 1.0 : (i + 1) / 2048.0;
        const double l_i_nb = (i < nb) ? 0.0 : ((i == nb) ? 1.0 : (i + 1) / 4096.0);
        if (i > 0) A[i] = 4.0 * l_i0;
        if (i > nb) A[i + nb * lda] = 4.0 * l_i_nb;
        A[i + last * lda] += 0.25 * l_i0 + 0.5 * l_i_nb;
        A[i + (2 * nb + 2) * lda] += 0.5 * l_i_nb;
    }
    for (int j = 0; j < N; ++j) {
        double *col = A + j * lda;
        std::swap(col[2*nb+1], col[last]);
        std::swap(col[2*nb], col[last]);
    }
}

enum class PivotCase { Regular, EarlySingular, LateSingular, BothSingular, RightOverflow };

static void check_lu_lookahead_pivot_parity(Context ctx, int n, int ld, int nb, bool nocopy,
                                            PivotCase problem = PivotCase::Regular) {
    const bool early_singular = problem == PivotCase::EarlySingular || problem == PivotCase::BothSingular;
    const bool late_singular = problem == PivotCase::LateSingular || problem == PivotCase::BothSingular;
    const bool right_overflow = problem == PivotCase::RightOverflow;
    Buffer<double> input(ld*n), serial(ld*n), overlap(ld*n);
    Buffer<int> p(n), q(n);
    const int late = 2*nb + 2, last = (n-1)*ld;
    fill_lu_repeat_pivot_matrix(n, ld, nb, input);
    if (early_singular) std::fill_n(input.data + 3*ld, n, 0);
    if (late_singular) std::fill_n(input.data + late*ld, n, 0);
    if (right_overflow) {
        // At k=nb only U12_right overflows. The strip can still use Metal.
        input[nb + nb*ld] = input[nb+1 + (nb+1)*ld] = 1;
        input[nb+1 + nb*ld] = -.75;
        input[nb + last] = input[nb+1 + last] = DBL_MAX;
    }
    serial.copy(input);
    overlap.copy(input);
    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = nb;
    opt.s = 16;
    opt.scale_mode = fast;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    opt.panel_backend = neon;
    opt.trailing_backend = metal;
    opt.gpu_min_trailing = 1;

    ozaki_solver_profile_t first{}, second{};
    opt.lookahead = 0;
    int rc = ozaki_metal_dgetrf(ctx, n, serial, ld, p, &opt, &first);
    opt.lookahead = 1;
    int lookahead = ozaki_metal_dgetrf(ctx, n, overlap, ld, q, &opt, &second);
    const int expected = early_singular ? 4 : late_singular ? late+1 : 0;
    CHECK(rc == expected && lookahead == expected, "LU n=%d expected info=%d got %d/%d", n, expected, rc, lookahead);
    if (rc < 0 || lookahead < 0) return;

    CHECK(first.nocopy_active == nocopy && second.nocopy_active == nocopy,
          "LU n=%d NoCopy expected %d got %d/%d", n, nocopy, first.nocopy_active, second.nocopy_active);
    CHECK(q[2*nb] == n-1 && q[2*nb+1] == n-1, "LU n=%d repeated pivot %d/%d", n, q[2*nb], q[2*nb+1]);
    CHECK(p.matches(q), "LU n=%d pivot bit parity", n);
    CHECK(serial.matches(overlap), "LU n=%d factor bit parity", n);
    CHECK(padding<double>(n, n, serial, input, ld) && padding<double>(n, n, overlap, input, ld),
          "LU n=%d NaN padding", n);

    const int updates = (n-1) / nb, cpu = right_overflow ? 2 : 0;
    CHECK((!right_overflow || overlap[nb+1 + last] == INFINITY) &&
          first.trailing_cpu_calls == cpu && second.trailing_cpu_calls == cpu &&
          first.trailing_gpu_calls == (right_overflow ? 1 : updates) &&
          second.trailing_gpu_calls == (right_overflow ? 3 : 2*updates-1),
          "LU n=%d overflow=%d CPU/GPU calls %d/%d vs %d/%d", n, right_overflow,
          first.trailing_cpu_calls, first.trailing_gpu_calls, second.trailing_cpu_calls, second.trailing_gpu_calls);
}

static void test_lu_lookahead_pivots(Context ctx) {
    int page = get_page_size() / sizeof(double);
    check_lu_lookahead_pivot_parity(ctx, 64, 64, 16, true);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, false);
    check_lu_lookahead_pivot_parity(ctx, 512, 512 + page, 128, true);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, false, PivotCase::EarlySingular);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, false, PivotCase::LateSingular);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, false, PivotCase::BothSingular);
    check_lu_lookahead_pivot_parity(ctx, 64, 69, 16, false, PivotCase::RightOverflow);
    // Early LASWP crosses the GCD threshold of 65,536 column-pivot pairs.
    check_lu_lookahead_pivot_parity(ctx, 1024, 1024, 256, true);
}

static void test_singular(Context ctx) {
    auto singular = [&](Real &s, int expected) {
        int rc = s.factor(ctx);
        CHECK(rc == expected, "singular LU rc=%d expected=%d", rc, expected);
        CHECK(factor_error<double>(s.n, s.n, s.a, s.lda, s.factors, s.lda, s.pivots.data()) <= 1e-13,
              "singular LU factor residual");
    };
    if (ozaki_cpu_openblas_has_lapack()) {
        Real s(false, 128);
        s.fill(0xA206, 0);
        std::fill_n(s.a.data + 70*128, 128, 0);
        s.options.panel_backend = blas;
        s.options.nb = s.options.gpu_min_trailing = 32;
        singular(s, 71);
        CHECK(s.profile.actual_panel_backend == blas, "OpenBLAS panel");
    }
    constexpr int n = 256;
    for (int la : {0, 1}) {
        Real lu(false, n);
        lu.options.nb = lu.options.gpu_min_trailing = 64;
        lu.options.lookahead = la;
        for (int col : {0, 17, 150}) {
            lu.fill(0x333000 + col, 0);
            std::fill_n(lu.a.data + col*n, n, 0);
            singular(lu, col + 1);
        }
        lu.fill(0x333555, 0);
        for (int col : {17, 150}) std::fill_n(lu.a.data + col*n, n, 0);
        singular(lu, 18);

        // The trailing update eliminates the dependent column exactly.
        std::fill_n(lu.a.data, n*n, 0);
        for (int j = 0; j < n; ++j) lu.a[j+j*n] = 4;
        lu.a[150*n] = 8;
        lu.a[150 + 150*n] = 0;
        singular(lu, 151);
    }
    direct(ctx, false, 128, 128, 32, 1, 1, neon, metal, 32, fast, 0, true, 0x333999);

    Real spd(true, n);
    spd.options.nb = spd.options.gpu_min_trailing = spd.options.syrk_leaf = 64;
    const struct { int diagonal; double value; } cases[] = {
        {0, 0}, {0, -3}, {17, NAN}, {200, NAN}, {200, 1e-6}, {200, -INFINITY}
    };
    int seed = 0x6001;
    for (auto [j, value] : cases) {
        spd.fill(seed++, 0);
        spd.a[j + j*n] = value;
        if (value > 0) spd.a[j + n] = .5; // Negative Schur complement.
        int info = spd.factor(ctx);
        CHECK(info == j+1 && upper<double>(n, spd.factors, spd.a, n), "non-SPD info=%d, want %d", info, j+1);
    }
    direct(ctx, true, 128, 128, 32, 1, 32, neon, metal, 32, fast, 0, true, 0x6999);
}


static void diagonal(Real &s, double value = 4, bool poison = true) {
    for (int j = 0; j < s.n; ++j) {
        s.a[j + j*s.lda] = value;
        if (!s.chol) continue;
        for (int i = 0; i < j; ++i) {
            int index = i + j*s.lda;
            s.a[index] = poison ? make_nan_canary(index) : -10.0 - index;
        }
    }
}

static void test_cholesky_panel_lookahead(Context ctx) {
    for (int mode : {0, 1, 2}) {
        if (mode == 2 && !ozaki_cpu_openblas_has_lapack()) continue;
        Real s(true, 146, 1, 151);
        s.fill(0x2D001, 0);
        auto &opt = s.options;
        if (mode == 0) opt.lookahead = 0;
        opt.nb = 48;
        opt.gpu_min_trailing = 1;
        opt.panel_backend = mode == 2 ? blas : neon;
        s.direct(ctx, 16, 1e-15);
        auto &p = s.profile;
        CHECK(p.trailing_gpu_calls == (mode ? 7 : 3) && p.trailing_cpu_calls == 0 &&
              (mode || !p.lookahead_overlap_ms), "Cholesky lookahead route mode=%d", mode);

        Real small(true, 8);
        diagonal(small);
        small.options = opt;
        small.options.nb = 2;
        auto &q = small.profile;
        auto run = [&](int expected) {
            int info = small.factor(ctx);
            CHECK(info == expected && upper<double>(8, small.factors, small.a, 8),
                  "lookahead failure mode=%d info=%d want=%d", mode, info, expected);
        };
        small.a[3+3*8] = -1;
        small.a[6] = 1;
        run(4);
        CHECK(small.factors[6+6*8] == 3.75 && q.trailing_gpu_calls == (mode ? 3 : 1),
              "drain disjoint update on next-panel failure");
        small.a[3+3*8] = 4;
        small.a[6] = 0;
        small.a[4] = INFINITY;
        run(-1);
        CHECK(small.factors.matches(small.a), "preflight rejected active infinity before writes");

        small.options.nb = 1;
        small.a[0] = 0x1p-1000;
        small.a[4] = 0x1p700;
        run(5);
        CHECK(q.trailing_cpu_calls > 0, "TRSM overflow in distant rows retried on CPU");
        small.a[1+8] = -1;
        small.a[6] = 0x1p-500;
        run(2);
        CHECK(small.factors[6+6*8] == 3 && q.trailing_gpu_calls == !!mode &&
              q.trailing_cpu_calls == (mode ? 2 : 1), "retry only rejected domains on next-panel failure");
    }
}

static void test_cholesky_auto_lookahead(Context ctx) {
    enum { n = 2048, nb = 512, serial_route = 0, metal_pp_route = 1, cpu_pp_route = 2 };
    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.trailing_backend = OZAKI_BACKEND_AUTO;
    opt.nb = nb;
    opt.s = 14;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == cpu_pp_route,
          "Apple10 AUTO lookahead uses CPU PP with eligible RP/RR");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - 2 * nb) == serial_route,
          "AUTO stays serial when RR is below its Metal floor");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 2624, &opt, 64, 2560) == serial_route,
          "AUTO stays serial when RP is below its Metal floor");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(0, n, &opt, nb, n - nb) == serial_route,
          "Pre-Apple10 AUTO stays on CPU");
    opt.lookahead = 0;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == serial_route,
          "AUTO honors lookahead=False");
    opt.lookahead = 1;
    opt.nb = 0;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 4096, &opt, 256, 3840) == cpu_pp_route,
          "AUTO lookahead supports nb=0 at its resolved width of 256");
    opt.nb = nb;
    opt.trailing_backend = OZAKI_BACKEND_METAL;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == metal_pp_route,
          "Explicit Metal keeps eligible PP on GPU");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - 2 * nb) == serial_route,
          "Default lookahead skips small RR even with explicit Metal");
    opt.scale_mode = OZAKI_SCALE_ACCU;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == serial_route,
          "ACCU stays on the whole-update path");
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.trailing_backend = OZAKI_BACKEND_AUTO;

    if (!ozaki_metal_supports_apple10(ctx)) return;

    Real sys(true, n);
    diagonal(sys);
    auto &orig = sys.a;
    auto &work = sys.factors;
    auto &prof = sys.profile;
    /* Exact dyadic fixture with nonzero first-update products in PP, RP and RR. */
    orig[nb] = 1.0;
    orig[2 * nb] = 0.5;
    orig[nb + nb * n] = 4.25;
    orig[2 * nb + nb * n] = 0.125;
    orig[2 * nb + 2 * nb * n] = 4.0625;
    for (int lookahead = 0; lookahead <= 1; ++lookahead) {
        opt.lookahead = lookahead;
        sys.options = opt;
        int info = sys.factor(ctx);
        CHECK(info == 0 && prof.actual_trailing_backend == OZAKI_BACKEND_METAL &&
              prof.trailing_gpu_calls == 2 + lookahead && prof.trailing_cpu_calls == 1 + lookahead,
              "Apple10 live AUTO lookahead=%d info=%d GPU=%d CPU=%d",
              lookahead, info, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
        CHECK(work[nb] == 0.5 && work[2 * nb] == 0.25 &&
              work[nb + nb * n] == 2.0 && work[2 * nb + nb * n] == 0.0 &&
              work[2 * nb + 2 * nb * n] == 2.0,
              "Apple10 live AUTO lookahead=%d exact PP/RP/RR factor", lookahead);
        CHECK(upper<double>(n, work, orig, n),
              "Apple10 live AUTO lookahead=%d upper bits untouched", lookahead);
    }
}

static void test_nocopy_span(Context ctx) {
    // The active two-column span fits in three pages. Wrapping lda*n would need four.
    size_t ps = get_page_size();
    int lda = 2*ps / sizeof(double);
    Buffer<double> a(3*ps / sizeof(double));
    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = opt.syrk_leaf = opt.gpu_min_trailing = 1;
    ozaki_solver_profile_t p{};
    for (double canary : {-13., make_nan_canary(0x6A000013)}) {
        a[0] = 4;
        a[1] = 1;
        a[lda] = canary;
        a[lda+1] = 3;
        CHECK(!ozaki_metal_dpotrf(ctx, 2, a, lda, &opt, &p) && !p.nocopy_active &&
              p.trailing_gpu_calls == 1, "Cholesky rejects oversized NoCopy view");
        CHECK(a[0] == 2 && a[1] == .5 && f64_to_bits(a[lda]) == f64_to_bits(canary) &&
              fabs(a[lda+1] - sqrt(2.75)) < 1e-14, "Cholesky 2x2 values and upper");
    }
    a[0] = 4;
    a[1] = 2;
    a[lda] = 1;
    a[lda+1] = 5;
    int pivots[2]{};
    opt.lookahead = 0;
    CHECK(!ozaki_metal_dgetrf(ctx, 2, a, lda, pivots, &opt, &p) && !p.nocopy_active &&
          p.trailing_gpu_calls == 1, "LU rejects oversized NoCopy view");
    CHECK(a[0] == 4 && a[1] == .5 && a[lda] == 1 && a[lda+1] == 4.5, "LU 2x2 values");
    const int odd_n = 193;
    const int odd_lda = (int)(ps / sizeof(double));
    if (odd_lda >= odd_n) {
        direct(ctx, false, odd_n, odd_lda, 64, 2, 1, neon, metal, 64, fast, 0, true, 0x6A193);
        direct(ctx, true, odd_n, odd_lda, 64, 2, 64, neon, metal, 64, fast, 0, true, 0x6A194);
    }
    direct(ctx, false, 128, 128, 32, 2, 1, neon, metal, 32, fast, 0, true, 0x6A128);
    direct(ctx, true, 128, 128, 32, 2, 32, neon, metal, 32, fast, 0, true, 0x6A129);
}

static void test_overflow(Context ctx) {
    for (int panel : {automatic, blas}) {
        if (panel == blas && !ozaki_cpu_openblas_has_lapack()) continue;
        for (int trail : {metal, panel == blas ? blas : neon}) {
            for (bool poison : {false, true}) {
                for (int n : {3, 6}) {
                    Real s(true, n);
                    diagonal(s, n == 3 ? 1 : 4, poison);
                    int row = n == 3 ? 1 : 4;
                    s.a[0] = 0x1p-1000;
                    s.a[row] = 0x1p700;
                    auto &opt = s.options;
                    opt.panel_backend = panel;
                    opt.trailing_backend = trail;
                    opt.nb = opt.gpu_min_trailing = opt.syrk_leaf = 1;
                    CHECK(s.factor(ctx) == row+1 && upper<double>(n, s.factors, s.a, n),
                          "Cholesky TRSM overflow panel=%d trail=%d row=%d", panel, trail, row);
                    if (panel == blas) CHECK(s.profile.actual_panel_backend == blas, "OpenBLAS panel");
                }
            }
        }
    }

    for (int la : {0, 1}) {
        // Unit lower TRSM overflows the second row of U12.
        Real small(false, 6);
        diagonal(small, 1);
        small.a[1] = -1;
        for (int j = 2; j < 6; ++j) small.a[j*6] = small.a[1+j*6] = 1e308;
        small.options.nb = 2;
        small.options.gpu_min_trailing = 1;
        small.options.lookahead = la;
        int info = small.factor(ctx);
        small.options.trailing_backend = neon;
        CHECK(info >= 0 && info == small.factor(nullptr), "LU TRSM overflow lookahead=%d", la);

        // The first CRT update produces -Inf on finite input. Later updates must see the failure.
        for (bool chol : {false, true}) {
            Real s(chol, 256);
            diagonal(s);
            s.a[0] = chol ? 1 : 2;
            s.a[192] = chol ? 1e200 : 1;
            if (!chol) {
                s.a[192*256] = 1.5e308;
                s.a[192 + 192*256] = -1.5e308;
            }
            s.options.nb = 64;
            s.options.gpu_min_trailing = 32;
            s.options.lookahead = la;
            int rc = s.factor(ctx);
            CHECK(s.profile.trailing_gpu_calls > 0, "overflow fixture reached Metal");
            if (chol) CHECK(rc == 193 && upper<double>(256, s.factors, s.a, 256), "CRT overflow info=%d", rc);
            else CHECK(rc >= 0 && s.profile.trailing_cpu_calls > 0, "CRT overflow CPU fallback");
        }
    }
    /* Removed CRT modes must fail validation without starting the factorization. */
    for (int mode = 2; mode <= 4; ++mode) {
        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.crt_mode = mode;
        double a = 4;
        int pivot = 42;
        CHECK(ozaki_metal_dpotrf(ctx, 1, &a, 1, &opt, nullptr) == -1 && a == 4,
              "Cholesky rejects retired CRT mode %d", mode);
        CHECK(ozaki_metal_dgetrf(ctx, 1, &a, 1, &pivot, &opt, nullptr) == -1 && a == 4 && pivot == 42,
              "LU rejects retired CRT mode %d", mode);
    }

    /* Confirm context remains healthy & reusable after all regression scenarios */
    direct(ctx, true, 128, 128, 32, 1, 0, neon, metal, 32, fast, 0, true, 0x6FFF);
}


static void test_thresholds(Context ctx) {
    for (bool chol : {false, true}) {
        Real s(chol, 256, 2);
        s.fill(chol ? 0x7002 : 0x7001, 0x7003, 1, 1);
        auto &opt = s.options;
        auto &p = s.profile;
        opt.nb = opt.gpu_min_trailing = 64;
        opt.trailing_backend = automatic;
        for (Context c : {ctx, Context{}}) {
            s.direct(c, 16, 0);
            CHECK(!p.trailing_gpu_calls && p.actual_trailing_backend == p.actual_panel_backend,
                  "AUTO small problem stays on CPU");
        }
        opt.trailing_backend = metal;
        s.direct(ctx, 16, 0);
        opt.lookahead = 0;
        for (int g : {0, 1, 64, 128, 129, 192, 193}) {
            opt.gpu_min_trailing = g;
            int expected = (g <= 192) + (g <= 128) + (g <= 64);
            CHECK(!s.factor(ctx) && p.trailing_gpu_calls == expected, "Metal threshold=%d", g);
        }
    }

    // Exercise both device families even on hosts that only expose one.
    auto route = ozaki_solver_trailing_uses_gpu_for_test;
    CHECK(route(1, 256, 0, nullptr, 192, 192, 64, 0) == 1 &&
          route(1, 256, 0, nullptr, 127, 192, 64, 0) == 0, "NULL threshold is 128");
    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    for (int g = 0; g <= 256; ++g) {
        opt.gpu_min_trailing = g;
        CHECK(route(1, 256, 0, &opt, 192, 192, 64, 0) == (g <= 192), "Metal threshold %d", g);
    }
    opt.gpu_min_trailing = 0;
    CHECK(route(1, 65, 0, &opt, 16, 16, 16, 0) == 1 &&
          route(1, 131, 1, &opt, 16, 16, 16, 1) == 1, "Metal tiny tails");
    opt.trailing_backend = automatic;
    CHECK(route(0, 4096, 0, &opt, 2048, 2048, 256, 0) == 0, "pre-Apple10 AUTO");
    opt.gpu_min_trailing = 128;
    CHECK(route(1, 1024, 0, &opt, 768, 768, 256, 0) == 0 &&
          route(1, 1536, 1, &opt, 1280, 1280, 256, 1) == 0, "AUTO minimum N");
    for (bool chol : {false, true}) {
        for (int width : {256, 512, 768, 1024}) {
            int previous = 1;
            for (int g : {0, 1, 64, 127, 128, 129, 256, 512}) {
                opt.gpu_min_trailing = g;
                int gpu = route(1, 2048, chol, &opt, width, width, 256, chol);
                CHECK(gpu >= 0 && gpu <= previous, "AUTO monotone %d threshold=%d", width, g);
                if (g == 128 && (width == 1024 || width <= (chol ? 512 : 256)))
                    CHECK(gpu == (width == 1024), "AUTO work threshold");
                previous = gpu;
            }
        }
        for (int g : {0, 64}) {
            opt.gpu_min_trailing = g;
            CHECK(route(1, 2048, chol, &opt, 64, 64, 64, chol) == 1 &&
                  route(1, 2048, chol, &opt, 63, 64, 64, chol) == !g, "explicit AUTO threshold %d", g);
        }
    }
}

static void test_sme_routes(Context ctx) {
    constexpr int n = 139, ld = n+4, nrhs = 3;
    bool available = ozaki_cpu_sme_neon_available();
    for (bool chol : {false, true}) {
        Real s(chol, n, nrhs, ld, ld);
        s.fill(chol ? 0x592067 : 0x230801, 0x305012, 1, 1);
        std::iota(s.pivots.begin(), s.pivots.end(), 0);
        auto &opt = s.options;
        opt.nb = 65;
        opt.panel_backend = opt.trailing_backend = sme;
        auto solve = [&](double *b) {
            if (chol) return ozaki_dpotrs_with_backend(n, nrhs, s.factors, ld, b, ld, sme);
            return ozaki_dgetrs_with_backend(n, nrhs, s.factors, ld, s.pivots.data(), b, ld, sme);
        };
        if (!available) {
            if (chol) opt.panel_backend = neon;
            s.x.copy(s.b);
            CHECK(s.factor(nullptr) == -1 && s.factors.matches(s.a), "unsupported SME factor");
            CHECK(solve(s.x) == -1 && s.x.matches(s.b), "unsupported SME backsolve");
            continue;
        }
        for (int trailing : {sme, metal}) {
            opt.trailing_backend = trailing;
            if (trailing == metal) opt.gpu_min_trailing = 0;
            auto &p = s.profile;
            CHECK(!s.factor(trailing == metal ? ctx : nullptr) && p.actual_panel_backend == sme &&
                  p.actual_trailing_backend == trailing && (trailing == sme || p.trailing_gpu_calls),
                  "SME panels with trailing backend %d", trailing);
            if (chol) CHECK(upper<double>(n, s.factors, s.a, ld), "SME upper triangle");
            else CHECK(solve(s.factors) == -1, "SME rejects overlap");
            s.x.copy(s.b);
            CHECK(!solve(s.x) && s.hpl() < 16 && padding<double>(n, nrhs, s.x, s.b, ld),
                  "SME backsolve residual and padding");
        }
    }

    int option_a = ozaki_cpu_resolve_auto_backend(1);
    Env override("OZAKI_AUTO_FALLBACK_CPU");
    override.set("sme_neon");
    ozaki_solver_options_t opts;
    ozaki_solver_options_init(&opts);
    ozaki_solver_profile_t prof{};
    opts.panel_backend = OZAKI_BACKEND_AUTO;
    opts.trailing_backend = OZAKI_BACKEND_AUTO;
    CHECK(ozaki_metal_dgetrf(nullptr, 0, nullptr, 1, nullptr, &opts, &prof) == 0 &&
              prof.actual_panel_backend == (available ? sme : option_a),
          "SME AUTO override selected availability-dependent panel backend");
    CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 4096, 0, &opts, 2048, 2048, 512, 0) == 1 &&
              ozaki_solver_trailing_uses_gpu_for_test(1, 4096, 1, &opts, 2048, 2048, 512, 1) == 1,
          "SME CPU override preserves Apple10 large Metal trailing route");
    opts.panel_backend = OZAKI_BACKEND_CPU_NEON;
    CHECK(ozaki_metal_dgetrf(nullptr, 0, nullptr, 1, nullptr, &opts, &prof) == 0 &&
              prof.actual_panel_backend == OZAKI_BACKEND_CPU_NEON,
          "explicit CPU panel wins over SME AUTO override");
}

static void test_laswp_bits() {
    for (int n : {64, 139, 512, 1600, 4096}) {
        int ld = n+7, last = n-1, gap = n/4;
        size_t count = size_t(ld)*n, bytes = count*sizeof(double);
        Buffer<double> a(count), ref(count);
        Buffer<int> piv(n);
        for (size_t i = 0; i < count; ++i)
            a[i] = i % ld == 1 ? -0.0 : i % ld == 2 ? bits_to_f64(1) : make_nan_canary(i);
        memcpy(ref, a, bytes);
        for (int i = 1; i < last; ++i) piv[i] = i % 3 ? n - 1 - i : 1;
        piv[last - 1] = ld;
        CHECK(ozaki_cpu_neon_laswp(n, a, ld, 1, last, piv) < 0 && !memcmp(a, ref, bytes),
              "LASWP invalid pivot touched N=%d", n);
        piv[last - 1] = 1;
        for (int i = 1; i < last; ++i) {
            for (int j = 3; j < n; ++j) {
                if (j >= n / 5 && j < gap) continue;
                double *col = ref + j * ld;
                const double tmp = col[i];
                col[i] = col[piv[i]];
                col[piv[i]] = tmp;
            }
        }
        CHECK(!ozaki_cpu_neon_laswp(n / 5 - 3, a + 3 * ld, ld, 1, last, piv) &&
              !ozaki_cpu_neon_laswp(n - gap, a + gap * ld, ld, 1, last, piv) &&
              !memcmp(a, ref, bytes), "LASWP raw bits or padding N=%d", n);
    }
}

static void test_swizzle(Context ctx) {
    Env swizzle("OZAKI_TILE_SWIZZLE_LOG2");
    swizzle.set("99");
    for (bool chol : {false, true}) {
        Real s(chol, 512);
        s.fill(4, 5);
        std::fill(s.pivots.begin(), s.pivots.end(), 0x123456);
        auto original = s.pivots;
        CHECK(s.factor(ctx) == -1 && s.factors.matches(s.a) && s.pivots == original,
              "invalid swizzle rejected before NoCopy writes");
    }
}

static void test_overlap(Context ctx) {
    for (bool chol : {false, true}) {
        Real s(chol, chol ? 256 : 1536, 2);
        s.fill(chol ? 0x11C01 : 0x11A01, chol ? 0x11C02 : 0x11A02, 1, 1);
        s.options.nb = chol ? 64 : 256;
        s.options.gpu_min_trailing = 1;
        CHECK(!s.factor(ctx) && s.profile.trailing_gpu_calls > 0 && !s.solve() && s.hpl() <= 16,
              "overlap lookahead chol=%d", chol);
        if (chol) {
            CHECK(upper<double>(256, s.factors, s.a, 256), "overlap upper triangle");
            s.a[96 + 96*256] = -5;
            CHECK(s.factor(ctx) == 97 && upper<double>(256, s.factors, s.a, 256),
                  "late panel non-SPD info");
        }
    }
    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.trailing_backend = OZAKI_BACKEND_AUTO;
    opt.nb = 1024;
    opt.s = 16;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 16384, &opt, 1024, 15360) == 1,
          "Apple10 AUTO Chol 16K nb=1024 routes large PP to MetalPP");
    opt.nb = 512;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 4096, &opt, 512, 3584) == 2,
          "Apple10 AUTO Chol 4K nb=512 keeps small PP on CpuPP behind RP");
}

static void test_compatibility(Context ctx) {
    int en = -1;
    ozaki_hybrid_cpu_mode_t cm = OZAKI_HYBRID_CPU_SME3;
    double rat = 0.0;
    ozaki_solver_get_hybrid_trailing(&en, &cm, &rat);
    CHECK(en == 0 && cm == OZAKI_HYBRID_CPU_AUTO && fabs(rat - 0.15) < 1e-12,
          "default hybrid trailing disabled (en=%d cm=%d rat=%.2f)", en, (int)cm, rat);

    ozaki_solver_set_hybrid_trailing(1, OZAKI_HYBRID_CPU_SME3, 0.25);
    en = -1;
    cm = OZAKI_HYBRID_CPU_SME3;
    rat = 0.0;
    ozaki_solver_get_hybrid_trailing(&en, &cm, &rat);
    CHECK(en == 0 && cm == OZAKI_HYBRID_CPU_AUTO && fabs(rat - 0.15) < 1e-12,
          "enable request leaves the compatibility ABI disabled");
    ozaki_solver_set_hybrid_trailing(-1, OZAKI_HYBRID_CPU_AUTO, 0.15);
    ozaki_solver_get_hybrid_trailing(nullptr, nullptr, nullptr);

    for (bool chol : {false, true}) {
        Real s(chol, 512, 2);
        s.fill(chol ? 0x13C01 : 0x13A01, chol ? 0x13C02 : 0x13A02, 1, 1);
        s.options.nb = s.options.gpu_min_trailing = 64;
        for (int la = !chol; la <= 1; ++la) {
            s.options.lookahead = la;
            s.direct(ctx, 1, 0);
        }
    }
}


using Prepared = std::unique_ptr<ozaki_metal_prepared_b_t, decltype(&ozaki_metal_prepared_b_destroy)>;
static Prepared prepare(Context ctx, ozaki_order_t order, ozaki_transpose_t tb, int k, int n,
                        const double *b, int ld, const ozaki_metal_gemm_options_t &opt, int expected = 0) {
    auto *pb = reinterpret_cast<ozaki_metal_prepared_b_t *>(uintptr_t(1));
    int rc = ozaki_metal_prepare_b_dgemm(ctx, order, tb, k, n, b, ld, &opt, &pb);
    CHECK(rc == expected && !!pb == !rc, "prepare B K=%d N=%d rc=%d", k, n, rc);
    return Prepared(rc ? nullptr : pb, &ozaki_metal_prepared_b_destroy);
}

static constexpr auto row_major = OZAKI_ROW_MAJOR, col_major = OZAKI_COL_MAJOR;
static constexpr auto normal = OZAKI_NO_TRANS, transposed = OZAKI_TRANS;

static void test_prepared_layouts(Context ctx) {
    constexpr int m = 73, n = 67, k = 95;
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = metal;
    for (auto order : {row_major, col_major}) {
        bool row = order == row_major;
        for (auto tb : {normal, transposed}) {
            bool b_rows = row == (tb == normal);
            int ldb = (b_rows ? n : k) + 7;
            int count = (b_rows ? k : n)*ldb;
            Buffer<double> b(count), temp(count);
            g_rng = 0x80000001ULL + 10*!row + (tb == transposed);
            for (int i = 0; i < count; ++i) b[i] = rand_uniform(-1.5, 1.5);
            for (int s : {14, 16}) {
                opt.s = s;
                temp.copy(b);
                auto pb = prepare(ctx, order, tb, k, n, temp, ldb, opt);
                if (!pb) continue;
                std::fill_n(temp.data, count, NAN); // Reuse must not read caller storage.
                for (auto ta : {normal, transposed}) {
                    bool a_rows = row == (ta == normal);
                    int lda = (a_rows ? k : m) + 5, ldc = (row ? n : m) + 9;
                    int ac = (a_rows ? m : k)*lda, cc = (row ? m : n)*ldc;
                    Buffer<double> a1(ac), a2(ac), initial(cc), out(cc), ref(cc);
                    for (int i = 0; i < ac; ++i) {
                        a1[i] = rand_uniform(-2, 2);
                        a2[i] = rand_uniform(-2, 2);
                    }
                    for (int i = 0; i < cc; ++i) initial[i] = rand_uniform(-1, 1);
                    auto compare = [&](double *a, double alpha, double beta) {
                        ref.copy(initial);
                        out.copy(initial);
                        ozaki_metal_gemm_info_t info{};
                        CHECK(!ozaki_metal_dgemm_blas(ctx, order, ta, tb, m, n, k, alpha, a, lda,
                                                     b, ldb, beta, ref, ldc, &opt, nullptr), "DGEMM reference");
                        CHECK(!ozaki_metal_dgemm_prepared_b(ctx, order, ta, m, n, k, alpha, a, lda,
                                                           pb.get(), beta, out, ldc, &opt, &info) &&
                              info.actual_backend == metal && info.actual_s == s && !info.packed_b &&
                              ref.matches(out), "prepared B layout=%d/%d/%d s=%d exact", order, ta, tb, s);
                    };
                    compare(a1, 1, 0);
                    compare(a2, -.37, 1.25);
                }
            }
        }
    }
}

static void test_prepared_contract(Context ctx) {
    constexpr int n = 64, count = n*n;
    Buffer<double> a(count), b(count), initial(count), out(count), ref(count);
    g_rng = 0x81234567;
    for (double *p : {a.data, b.data, initial.data})
        for (int i = 0; i < count; ++i) p[i] = rand_uniform(-1, 1);
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = metal;
    opt.s = 16;
    auto accu = opt;
    accu.scale_mode = accurate;
    prepare(ctx, row_major, normal, n, n, b, n, accu, -1);
    double saved = b[17];
    b[17] = NAN;
    prepare(ctx, row_major, normal, n, n, b, n, opt, -1);
    b[17] = saved;
    auto pb = prepare(ctx, row_major, normal, n, n, b, n, opt);
    if (!pb) return;

    auto run = [&](auto options, double *dst, double beta = 0, int k = n, ozaki_order_t order = row_major,
                   ozaki_metal_gemm_info_t *info = nullptr) {
        return ozaki_metal_dgemm_prepared_b(ctx, order, normal, n, n, k, 1, a, n,
                                            pb.get(), beta, dst, n, &options, info);
    };
    for (int mode : {0, 1, 2, 3}) {
        auto cfg = opt;
        double beta = mode ? .75 : 0;
        if (mode == 1) cfg.crt_mode = OZAKI_CRT_EXACT_INT;
        if (mode == 2) cfg.scale_backend = OZAKI_METAL_CPU;
        if (mode == 3) {
            cfg.schedule = OZAKI_METAL_SERIAL_PANELS;
            cfg.panel_rows = 32;
        }
        ref.copy(initial);
        out.copy(initial);
        CHECK(!ozaki_metal_dgemm_blas(ctx, row_major, normal, normal, n, n, n,
                                     1, a, n, b, n, beta, ref, n, &cfg, nullptr) &&
              !run(cfg, out, beta) && out.matches(ref), "even stride prepared B mode=%d", mode);
    }
    auto other = opt;
    other.s = 14;
    CHECK(run(opt, out, 0, n, col_major) == -1, "wrong order");
    CHECK(run(opt, out, 0, n-1) == -1, "wrong K");
    CHECK(run(other, out) == -1, "wrong s");
    CHECK(run(accu, out) == -1, "wrong scale");
    CHECK(run(opt, a) == -1, "A and C overlap");

    out.copy(initial);
    saved = a[9];
    a[9] = NAN;
    CHECK(run(opt, out) == -1 && out.matches(initial), "NaN in A rejected before write");
    auto cpu = opt;
    cpu.backend = automatic;
    cpu.auto_min_flops = 1;
    ozaki_metal_gemm_info_t info{};
    CHECK(!run(cpu, out, 0, n, row_major, &info) && info.fell_back_nonfinite &&
          info.actual_backend != metal, "AUTO nonfinite fallback");
    a[9] = saved;
    out.copy(initial);
    out[123] = NAN;
    ref.copy(out);
    CHECK(run(opt, out, 1) == -1 && out.matches(ref), "NaN in C with beta=1 rejected before write");

    CHECK(!ozaki_metal_dgemm_prepared_b(ctx, row_major, normal, 0, n, n, 1, nullptr, n,
                                        pb.get(), 1, nullptr, n, &opt, nullptr), "M=0");
    out.copy(initial);
    CHECK(!ozaki_metal_dgemm_prepared_b(ctx, row_major, normal, n, n, n, 0, nullptr, n,
                                        pb.get(), 2, out, n, &opt, nullptr) && out[0] == 2*initial[0], "alpha=0");
    auto empty = prepare(ctx, row_major, normal, 0, n, nullptr, n, opt);
    out.copy(initial);
    CHECK(empty && !ozaki_metal_dgemm_prepared_b(ctx, row_major, normal, n, n, 0, 1, nullptr, 1,
                                                 empty.get(), .5, out, n, &opt, nullptr) &&
          out[0] == .5*initial[0], "K=0");
    ozaki_metal_prepared_b_destroy(nullptr);
}

struct MetalBuffer {
    void *address{};
    std::unique_ptr<void, decltype(&ozaki_metal_release_buffer_for_test)> handle;
    MetalBuffer(Context ctx, size_t size, bool priv = false)
        : handle(ozaki_metal_alloc_buffer_for_test(ctx, size, priv, priv ? nullptr : &address),
                 &ozaki_metal_release_buffer_for_test) {
        CHECK(handle && (priv || address), "Metal buffer allocation");
    }
    double *at(size_t offset) { return static_cast<double *>(address) + offset/sizeof(double); }
    operator void *() const { return handle.get(); }
};

static void test_mtl_buffers(Context ctx) {
    constexpr int m = 65, n = 59, k = 71, count = 80*80;
    constexpr size_t x = 64, y = 128, z = 256, bytes = count*sizeof(double);
    MetalBuffer a(ctx, x+bytes), b(ctx, y+bytes), c(ctx, z+bytes), priv(ctx, z+bytes, true);
    if (!a.address || !b.address || !c.address || !priv) return;
    Buffer<double> initial(count), ref(count);
    g_rng = 0x90000001;
    for (int i = 0; i < count; ++i) {
        a.at(x)[i] = rand_uniform(-1.5, 1.5);
        b.at(y)[i] = rand_uniform(-1.5, 1.5);
        initial[i] = rand_uniform(-1, 1);
    }
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = metal;
    opt.s = 16;
    for (auto order : {row_major, col_major}) {
        bool row = order == row_major;
        for (auto ta : {normal, transposed}) {
            for (auto tb : {normal, transposed}) {
                int lda = (row == (ta == normal) ? k : m) + 3;
                int ldb = (row == (tb == normal) ? n : k) + 5;
                int ldc = (row ? n : m) + 7;
                ref.copy(initial);
                memcpy(c.at(z), initial, bytes);
                ozaki_metal_gemm_info_t info{};
                CHECK(!ozaki_metal_dgemm_blas(ctx, order, ta, tb, m, n, k, -.35, a.at(x), lda,
                                              b.at(y), ldb, 1.25, ref, ldc, &opt, nullptr), "DGEMM reference");
                CHECK(!ozaki_metal_dgemm_mtl_buffers(ctx, order, ta, tb, m, n, k, -.35, a, x, lda, b, y, ldb,
                                                     1.25, c, z, ldc, &opt, &info) &&
                      info.actual_backend == metal && !info.packed_a && !info.packed_b && !info.packed_c &&
                      ref.matches(c.at(z)), "Metal offset views exact including padding");
            }
        }
    }

    constexpr size_t seg = 64*64*sizeof(double);
    MetalBuffer arena(ctx, 3*seg);
    if (arena.address) {
        for (int i = 0; i < 64*64; ++i) {
            arena.at(0)[i] = rand_uniform(-1, 1);
            arena.at(seg)[i] = rand_uniform(-1, 1);
            arena.at(2*seg)[i] = .5;
        }
        memcpy(ref, arena.at(2*seg), seg);
        CHECK(!ozaki_metal_dgemm_blas(ctx, row_major, normal, normal, 64, 64, 64, 1, arena.at(0), 64,
                                     arena.at(seg), 64, .5, ref, 64, &opt, nullptr), "arena reference");
        auto same_buffer = [&](double beta, size_t offset) {
            return ozaki_metal_dgemm_mtl_buffers(ctx, row_major, normal, normal, 64, 64, 64, 1,
                                                 arena, 0, 64, arena, seg, 64, beta, arena, offset, 64, &opt, nullptr);
        };
        CHECK(!same_buffer(.5, 2*seg) && !memcmp(ref, arena.at(2*seg), seg), "disjoint shared arena");
        Buffer<double> saved(3*64*64);
        saved.copy(arena.at(0));
        CHECK(same_buffer(0, 16) == -1 && saved.matches(arena.at(0)), "reject C/A overlap before write");
    }
    memcpy(c.at(z), initial, bytes);
    auto reject = [&](void *aa, size_t xa, void *bb, size_t yb, void *cc, size_t zc) {
        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, row_major, normal, normal, m, n, k, 1,
                                            aa, xa, k, bb, yb, n, 0, cc, zc, n, &opt, nullptr) == -1 &&
              initial.matches(c.at(z)), "invalid storage or offset rejected before writes");
    };
    reject(priv, 0, b, y, c, z);
    reject(a, x, priv, 0, c, z);
    reject(a, x, b, y, priv, 0);
    reject(a, 4, b, y, c, z);
    reject(a, x, b, y, c, bytes);
    CHECK(!ozaki_metal_dgemm_mtl_buffers(ctx, row_major, normal, normal, 0, n, k, 1,
                                         nullptr, 0, k, nullptr, 0, n, 1, nullptr, 0, n, &opt, nullptr), "M=0");
    CHECK(!ozaki_metal_dgemm_mtl_buffers(ctx, row_major, normal, normal, m, n, k, 0,
                                         nullptr, 0, k, nullptr, 0, n, 2, c, z, n, &opt, nullptr) &&
          c.at(z)[0] == 2*initial[0], "zero alpha and NULL inputs");
}


// Six Householder pairs preserve the prescribed singular spectrum.
static void conditioned(Real &s, double kappa, uint64_t seed) {
    int n = s.n;
    Buffer<double> matrix(n*n), v(n);
    for (int i = 0; i < n; ++i) {
        double sign = !s.chol && (i & 1) ? -1 : 1;
        matrix[i + i*n] = sign * pow(kappa, -double(i) / max(1, n-1));
    }
    g_rng = seed;
    auto vector = [&] {
        double norm = 0;
        for (int i = 0; i < n; ++i) {
            v[i] = rand_uniform(-1, 1);
            norm += v[i]*v[i];
        }
        return 2 / norm;
    };
    auto reflect = [&](double beta, int inc, int step) {
        for (int j = 0; j < n; ++j) {
            double *p = matrix + j*step;
            double dot = 0;
            for (int i = 0; i < n; ++i) dot += v[i] * p[i*inc];
            double scale = beta*dot;
            for (int i = 0; i < n; ++i) p[i*inc] -= scale*v[i];
        }
    };
    for (int r = 0; r < 6; ++r) {
        double beta = vector();
        reflect(beta, 1, n);
        reflect(s.chol ? beta : vector(), n, 1);
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < s.lda; ++i) {
            auto &a = s.a[i + j*s.lda];
            if (i >= n || (s.chol && i < j)) a = make_nan_canary(0x14000000 + j*65536 + i);
            else if (s.chol) a = .5*(matrix[i + j*n] + matrix[j + i*n]);
            else a = matrix[i + j*n];
        }
    }
}

static void configure(Real &sys, int s, int block = 64, int threshold = 32, double target = .005) {
    sys.ir.s_factor = s;
    sys.ir.target_hpl_err = target;
    sys.ir.solver_opts.nb = block;
    sys.ir.solver_opts.gpu_min_trailing = threshold;
}

static void solve(Context ctx, Real &sys, double limit, int fallback = -1) {
    int rc = sys.refine(ctx);
    CHECK(!rc, "IR chol=%d n=%d s=%d rc=%d", sys.chol, sys.n, sys.ir.s_factor, rc);
    if (rc) return;
    double error = sys.hpl();
    auto &info = sys.info;
    CHECK(error <= limit, "IR chol=%d n=%d s=%d HPL=%.7g", sys.chol, sys.n, sys.ir.s_factor, error);
    if (fallback >= 0) {
        CHECK(info.fell_back_full_s == fallback && info.used_s_factor == (fallback ? 16 : sys.ir.s_factor),
              "IR chol=%d n=%d s=%d fallback=%d", sys.chol, sys.n, sys.ir.s_factor, info.fell_back_full_s);
    }
}

static void test_refinement(Context ctx) {
    ozaki_ir_options_t defaults;
    ozaki_ir_options_init(&defaults);
    CHECK(defaults.s_factor == 10 && defaults.s_fallback == 16 && defaults.max_iters == 10 &&
          defaults.target_hpl_err == .01 && !defaults.use_gpu_residual, "IR defaults");
    ozaki_ir_info_t info{};
    CHECK(!ozaki_metal_dgesv_ir(ctx, 0, 2, nullptr, 1, nullptr, 1, &defaults, &info), "IR n=0");
    CHECK(!ozaki_metal_dposv_ir(ctx, 4, 0, nullptr, 4, nullptr, 4, &defaults, &info), "IR nrhs=0");
    double a[16] = {1}, b[4]{};
    CHECK(ozaki_metal_dgesv_ir(ctx, 4, 1, a, 4, a, 4, &defaults, nullptr) < 0, "IR A/B overlap");
    defaults.s_factor = 7;
    CHECK(ozaki_metal_dgesv_ir(ctx, 4, 1, a, 4, b, 4, &defaults, nullptr) < 0, "reject s=7");

    for (bool chol : {false, true}) {
        Real regular(chol, 256, 3, 261, 263);
        regular.fill(chol ? 0x14C01 : 0x14A01, 0x14A02, 1, 1);
        for (int s : {9, 10, 11}) {
            configure(regular, s);
            solve(ctx, regular, chol ? .01 : .005, 0);
            if (chol) CHECK(regular.info.final_hpl_err <= .005, "Cholesky reached IR target");
            else CHECK(regular.info.iterations >= 1, "LU used refinement");
        }

        Real ill(chol, 192);
        fill_rhs(192, 1, ill.b.data, 192, 0x14E01);
        int seed = chol ? 0x15F00 : 0x14F00;
        for (double kappa : {1e4, 1e8, 1e12}) {
            conditioned(ill, kappa, seed++);
            configure(ill, kappa >= 1e10 ? 9 : 10);
            solve(ctx, ill, .005, !chol && kappa >= 1e12 ? 1 : -1);
        }
        if (chol) {
            conditioned(ill, 1e13, 0x16F00);
            configure(ill, 8);
            solve(ctx, ill, .005, 1);
        }
        Real bad(chol, 128);
        diagonal(bad, 2);
        bad.a[(chol ? 85 : 70)*129] = chol ? -3 : 0;
        fill_rhs(128, 1, bad.b.data, 128, 0x14999);
        configure(bad, 10, 64, 32, .01);
        CHECK(bad.refine(ctx) == (chol ? 86 : 71), "IR exact factorization info");

        int next = chol ? 0x14C00 : 0x14B00;
        for (int nrhs : {1, 3, 8}) {
            Real odd(chol, 523, nrhs, 531, 539);
            odd.fill(next++, 0x14FA57);
            configure(odd, 10, 128, 64);
            solve(ctx, odd, .01);
            CHECK(odd.info.final_hpl_err <= .005, "padded small-RHS IR target");
        }
    }
}

static void test_split_u12(Context ctx) {
    constexpr int n = 1536;
    Real s(false, n, 2);
    s.fill(0x153601, 0x153602);
    auto run = [&](int minimum) {
        CHECK(!s.factor(ctx) && !s.solve() && s.hpl() <= .01 && s.profile.trailing_gpu_calls >= minimum,
              "overlapping LU and U12, GPU calls=%d", s.profile.trailing_gpu_calls);
    };
    run(2);
    std::fill_n(s.a.data + 600*n, n, 0);
    CHECK(s.factor(ctx) == 601, "singular column during lookahead");
    SolverLimits limits(0, 1024);
    s.fill(0x153601, 0x153602);
    run(3);
    CHECK(ozaki_solver_split_count_for_test() > 0, "split U12 reached GPU solve");
}

static void test_fast_trsm() {
    for (int n : {1024, 1537, 2048}) {
        bool wide = n == 2048;
        uint64_t rng = wide ? 0x2048F00D : 0x17A000 + n;
        int distance = wide ? 503 : 313;
        double inv = 1.0/n;
        Buffer<int> piv(n);
        Buffer<double> lu(n*n), lower(n*n), x(n*3), b(n*3), y(n);
        for (int j = 0; j < n; ++j) {
            piv[j] = j % (wide ? 37 : 41) == 0 && j+distance < n ? j+distance : j;
            for (int i = 0; i < n; ++i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double v = double(int64_t(rng >> 33) - (1LL << 30)) * 0x1p-30 * inv;
                lu[i + j*n] = i == j ? (wide ? 2.5 : 2.75) : v;
                lower[i + j*n] = i < j ? make_nan_canary(j*4096 + i) : lu[i + j*n];
            }
        }
        fill_rhs(n, 3, x.data, n, wide ? 0x2048BEEF : 0x17B000 + n);
        for (int nrhs : {1, 3}) {
            for (bool chol : {false, true}) {
                for (int c = 0; c < nrhs; ++c) {
                    double *xc = x + c*n, *bc = b + c*n;
                    std::fill_n(y.data, n, 0);
                    // Construct b = L L^T x or P^-1 L U x from the supplied factors.
                    for (int j = 0; j < n; ++j) {
                        if (chol) {
                            for (int i = j; i < n; ++i) y[j] += lower[i+j*n] * xc[i];
                        } else {
                            for (int i = 0; i <= j; ++i) y[i] += lu[i+j*n] * xc[j];
                        }
                    }
                    if (chol) std::fill_n(bc, n, 0);
                    else std::copy_n(y.data, n, bc);
                    for (int j = 0; j < n; ++j)
                        for (int i = j+!chol; i < n; ++i) bc[i] += lu[i+j*n] * y[j];
                    if (!chol) for (int i = n-1; i >= 0; --i) std::swap(bc[i], bc[piv[i]]);
                }
                int rc = chol ? ozaki_dpotrs(n, nrhs, lower, n, b, n)
                              : ozaki_dgetrs(n, nrhs, lu, n, piv, b, n);
                bool exact = !rc;
                for (int i = 0; exact && i < n*nrhs; ++i) exact = fabs(b[i] - x[i]) < 1e-12;
                CHECK(exact, "fast TRSM n=%d nrhs=%d chol=%d", n, nrhs, chol);
            }
        }
    }
}


static Counts inverse_stats() {
    Counts count;
    ozaki_solver_trtri_stats_for_test(&count.attempts, &count.accepted, &count.rejected);
    ozaki_solver_trtri_reset_stats_for_test();
    return count;
}

static void test_inverse(Context ctx) {
    SolverLimits limits(128, 0);
    PanelSettings settings;
    for (bool chol : {false, true}) {
        Real s(chol, 512, chol ? 2 : 3, chol ? 519 : 517, chol ? 521 : 523);
        int seed = chol ? 0x15C001 : 0x15A001;
        s.fill(seed, seed+1);
        double limit = chol ? .01 : .005;
        settings.inverse = std::nullopt;
        settings.condition = 1e4;
        for (int moduli : {8, 9, 10}) {
            configure(s, moduli, 64, 32, limit);
            ozaki_solver_trtri_reset_stats_for_test();
            solve(ctx, s, limit, 0);
            Counts count = inverse_stats();
            CHECK(count.attempts && count.accepted == count.attempts && !count.rejected,
                  "TRTRI accepted chol=%d s=%d", chol, moduli);
            if (chol) CHECK(count.attempts < 6, "TRTRI limited to exposed panels");
        }

        Real ill(chol, chol ? 256 : 384);
        int base = chol ? 0x15D000 : 0x15B000;
        fill_rhs(ill.n, 1, ill.b.data, ill.n, base+1);
        int sequence = base + 0x100;
        configure(ill, 8, 64, 32, .01);
        for (double kappa : {1e4, 1e8, 1e12, 1e13}) {
            if (!chol && kappa == 1e13) break;
            conditioned(ill, kappa, sequence++);
            solve(ctx, ill, .01);
        }
        if (chol) conditioned(ill, 1e6, base+0x200);
        else fill_lu_matrix(ill.n, ill.a, ill.n, base+0x200, 1);
        settings.condition = 1.5;
        configure(ill, 9, 64, 32, limit);
        ozaki_solver_trtri_reset_stats_for_test();
        solve(ctx, ill, limit);
        Counts rejected = inverse_stats();
        CHECK(rejected.attempts && rejected.rejected == rejected.attempts && !rejected.accepted,
              "unsafe inverse rejected chol=%d", chol);

        settings.inverse = true;
        settings.condition = 100;
        if (chol) {
            s.options.nb = 64;
            s.options.gpu_min_trailing = 32;
            s.direct(ctx, .01, 0);
            CHECK(inverse_stats().accepted, "direct s=16 Cholesky opt-in");
        } else {
            // Compare primary and full IR counts. The fallback must not invert.
            settings.condition = 1e4;
            conditioned(ill, 1e12, 0x15B300);
            configure(ill, 8);
            ill.options = ill.ir.solver_opts;
            ill.options.s = 8;
            ill.factor(ctx);
            Counts primary = inverse_stats();
            solve(ctx, ill, .005, 1);
            CHECK(primary.attempts && primary.attempts == inverse_stats().attempts,
                  "s=16 fallback had no TRTRI attempts");

            settings.inverse = std::nullopt;
            ill.options.s = 16;
            CHECK(!ill.factor(ctx) && !inverse_stats().attempts, "AUTO direct s=16 skips TRTRI");
            settings.inverse = true;
            for (bool dominant : {true, false}) {
                settings.condition = dominant ? 100 : 1e5;
                fill_lu_matrix(ill.n, ill.a, ill.n, 0x15B400, 0);
                if (dominant) for (int j = 0; j < ill.n; ++j) ill.a[j+j*ill.n] += 64;
                ill.direct(ctx, dominant ? .01 : .005, 0);
                Counts count = inverse_stats();
                CHECK(count.accepted && (!dominant || count.accepted == count.attempts),
                      "direct s=16 LU inverse dominant=%d", dominant);
            }
        }

        settings.inverse = std::nullopt;
        settings.condition = chol ? 1e4 : 1e6;
        Real bump(chol, 384);
        bump.fill(chol ? 0x15E200 : 0x15E100, 0x15E101, 1, 1);
        configure(bump, chol ? 9 : 8, 64, 32, limit);
        solve(ctx, bump, limit, 0);
    }

    Real piv(false, 512);
    piv.fill(0x15E001, 0, 1, 1);
    piv.options.s = 8;
    piv.options.nb = 64;
    piv.options.gpu_min_trailing = 32;
    Buffer<double> first(512*512);
    for (int i : {0, 1, 2}) {
        if (i == 2) std::fill_n(piv.a.data + 75*512, 512, 0);
        settings.condition = i == 1 ? 1.5 : 1e6;
        int info = piv.factor(ctx);
        first.copy(piv.factors);
        auto previous = piv.pivots;
        ozaki_solver_trtri_reset_stats_for_test();
        CHECK(piv.factor(ctx) == info && info == (i == 2 ? 76 : 0) &&
              previous == piv.pivots && first.matches(piv.factors), "split pivots exact repeat case=%d", i);
        Counts count = inverse_stats();
        if (i == 0) CHECK(count.attempts && count.accepted, "accepted inverse");
        if (i == 1) CHECK(count.attempts && count.rejected == count.attempts, "rejected inverses");
    }
}

static void scale_system(Real &s, double multiplier) {
    for (int j = 0; j < s.n; ++j)
        for (int i = s.chol ? j : 0; i < s.n; ++i) s.a[i+j*s.lda] *= multiplier;
    for (int j = 0; j < s.nrhs; ++j)
        for (int i = 0; i < s.n; ++i) s.b[i+j*s.ldb] *= multiplier;
}

static void test_fp32_panels(Context ctx) {
    SolverLimits limits(128, 0);
    PanelSettings settings;
    settings.inverse = std::nullopt;
    settings.condition = 1e6;
    Real s(false, 512, 3, 519, 525);
    s.fill(0x16A001, 0x16A002);
    ozaki_solver_fp32_panel_reset_stats_for_test();
    for (std::optional<bool> mode : {std::optional<bool>{}, {false}, {true}}) {
        settings.fp32 = mode;
        for (int moduli : {8, 9, 10}) {
            configure(s, moduli);
            solve(ctx, s, .005, 0);
            Counts count = panel_stats<double>(false);
            bool expected = mode.value_or(moduli <= 9);
            CHECK(!!count.attempts == expected && count.accepted == count.attempts && !count.rejected,
                  "LU FP32 expected=%d moduli=%d", expected, moduli);
        }
    }

    settings.fp32 = std::nullopt;
    constexpr int n = 384;
    Real scaled(false, n, 2);
    for (int i : {0, 1}) {
        scaled.fill(0x16B001+i, 0x16B101+i);
        scale_system(scaled, i ? 1e-100 : 1e100);
        configure(scaled, 8, 64, 32, .01);
        solve(ctx, scaled, .01);
        Counts count = panel_stats<double>(false);
        CHECK(count.attempts && count.accepted, "uniform extreme scale accepted");
    }

    // Normwise HPL alone can hide loss of the small subspace.
    Real wide(false, n);
    uint64_t state = 0x16C001;
    double truth[n];
    for (int j = 0; j < n; ++j) {
        truth[j] = .5 + .01 * ((j*7) % 31);
        for (int i = j & 1; i < n; i += 2) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            double r = (double(state >> 11) * 0x1p-53 - .5) / 64;
            wide.a[i+j*n] = (i == j ? 2.5 : r) * (j & 1 ? 1e-40 : 1e40);
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) wide.b[i] += wide.a[i+j*n] * truth[j];
    configure(wide, 8, 64, 32, .01);
    solve(ctx, wide, .01);
    Counts count = panel_stats<double>(false);
    CHECK(count.attempts && count.rejected, "wide exponent range rejected");
    for (int i = 0; i < n; ++i)
        CHECK(fabs(wide.x[i] - truth[i]) <= 1e-10, "mixed scale solution row=%d", i);

    settings.fp32 = true;
    Real lu(false, n);
    fill_rhs(n, 1, lu.b.data, n, 0x16D001);
    configure(lu, 8, 64, 32, .01);
    int seed = 0x16D100;
    for (double kappa : {1e4, 1e8, 1e12}) {
        conditioned(lu, kappa, seed++);
        solve(ctx, lu, .01);
    }

    // Wilkinson growth in the first 32 columns.
    fill_lu_matrix(n, lu.a, n, 0x16D150, 0);
    for (int j = 0; j < 32; ++j) {
        for (int i = 0; i < n; ++i) lu.a[i+j*n] *= 1e-4;
        for (int i = 0; i < 32; ++i) lu.a[i+j*n] = i > j ? -1 : (i == j || j == 31);
    }
    solve(ctx, lu, .01);

    auto check_direct = [&](Real &sys, int moduli) {
        sys.options = sys.ir.solver_opts;
        sys.options.s = moduli;
        ozaki_solver_fp32_panel_reset_stats_for_test();
        CHECK(!sys.factor(ctx) && !panel_stats<double>(sys.chol).attempts,
              "direct factorization never uses FP32 panels, chol=%d s=%d", sys.chol, moduli);
    };
    seed = 0x16D200;
    for (int moduli : {16, 14, 8}) {
        fill_lu_matrix(n, lu.a, n, seed++, 0);
        check_direct(lu, moduli);
    }
    fill_lu_matrix(n, lu.a, n, 0x16D300, 0);
    lu.ir.s_factor = 16;
    CHECK(!lu.refine(ctx) && !panel_stats<double>(false).attempts, "s=16 IR skips FP32 panels");
    fill_lu_matrix(n, lu.a, n, 0x16D400, 0);
    std::fill_n(lu.a.data + 25*n, n, 0);
    lu.ir.s_factor = 8;
    CHECK(lu.refine(ctx) == 26, "singular FP32 panel retained first zero pivot");

    Real spd(true, n);
    spd.fill(0x16E001, 0x16E002);
    configure(spd, 9, 64, 32, .01);
    for (bool enabled : {false, true}) {
        settings.fp32 = enabled ? std::optional<bool>(true) : std::nullopt;
        ozaki_solver_fp32_panel_reset_stats_for_test();
        solve(ctx, spd, .01);
        Counts current = panel_stats<double>(true);
        CHECK(enabled ? current.attempts && current.accepted : !current.attempts,
              "Cholesky FP32 opt-in=%d", enabled);
    }
    check_direct(spd, 8);
}

static void test_krylov(Context ctx) {
    Env mode("OZAKI_IR_KRYLOV");
    // At width 5, GEMM and a compact FMA residual can rank the same
    // two candidates in the opposite order. Only the full width counts.
    const double a[] = {.2, 0, 3.2, .2};
    for (const char *value : {"1", "2", "3"}) {
        mode.set(value);
        for (int col : {0, 4}) {
            double b[10]{};
            b[2*col] = 1.4;
            b[2*col+1] = 4.8;
            ozaki_ir_options_t opts;
            ozaki_ir_options_init(&opts);
            opts.s_factor = opts.s_fallback = 16;
            opts.max_iters = 1;
            opts.solver_opts.panel_backend = opts.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
            ozaki_ir_info_t info{};
            int rc = ozaki_metal_dgesv_ir(nullptr, 2, 5, a, 2, b, 2, &opts, &info);
            CHECK(!rc && info.iterations == 1 && info.final_hpl_err > .0101 &&
                  info.final_hpl_err < .0102 && b[2*col] == std::nextafter(-377., 0.),
                  "full-width selection: mode=%s col=%d HPL=%.17g", value, col, info.final_hpl_err);
            for (int j = 0; j < 5; ++j)
                if (col != j) CHECK(!b[2*j] && !b[2*j+1], "untouched RHS j=%d", j);
        }
    }
    mode.set("2");
    {
        // A full-width classical correction can improve the initial solution
        // before Krylov starts. Preserve that improvement too.
        const double matrix[] = {4.8, 0, 4.5, 1.2};
        ozaki_ir_options_t opts;
        ozaki_ir_options_init(&opts);
        opts.s_factor = opts.s_fallback = 16;
        opts.solver_opts.panel_backend = opts.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
        for (int budget : {1, 2}) {
            double b[10] = {2.3, 9.};
            ozaki_ir_info_t info{};
            opts.max_iters = budget;
            int rc = ozaki_metal_dgesv_ir(nullptr, 2, 5, matrix, 2, b, 2, &opts, &info);
            CHECK(!rc && info.iterations == budget && info.final_hpl_err > .0761 &&
                  info.final_hpl_err < .0762, "hybrid budget=%d HPL=%.17g", budget, info.final_hpl_err);
        }
    }

    for (bool chol : {false, true}) {
        Real s(chol, 384, 1, 391, 397);
        s.fill(chol ? 0x17D001 : 0x17C001, 0x17C002, 1, 1);
        configure(s, 8);
        for (const char *value : {"0", "1", "2", "3"}) {
            mode.set(value);
            solve(ctx, s, chol ? .01 : .005, 0);
            if (chol) CHECK(s.info.final_hpl_err <= .005, "Cholesky Krylov target mode=%s", value);
        }

        std::fill_n(s.b.data, s.n, 0);
        s.ir.target_hpl_err = .01;
        CHECK(!s.refine(ctx) && !s.info.final_hpl_err && !norm_inf(s.x.data, s.n), "zero Krylov RHS");

        Real scaled(chol, 384);
        for (int i : {0, 1}) {
            scaled.fill((chol ? 0x17F001 : 0x17E001) + i, 0x17E101 + i, 1, 1);
            scale_system(scaled, i ? 1e-150 : 1e150);
            configure(scaled, 8, 64, 32, .01);
            solve(ctx, scaled, .01, 0);
        }
    }
}

static void stress(Context ctx) {
    constexpr int n = 2048;
    Real sys(false, n);
    sys.ir.s_factor = 8;
    for (int i : {0, 1, 2}) {
        double scale = i == 0 ? 1 : i == 1 ? 1e150 : 1e-150;
        g_rng = i ? 0x8020480FULL + i : 0x80204801ULL;
        for (int j = 0; j < n*n; ++j) sys.a[j] = rand_uniform(-.5, .5);
        fill_rhs(n, 1, sys.b.data, n, i ? 0x8020481FULL + i : 0x80204802ULL);
        scale_system(sys, scale);
        solve(ctx, sys, .01, i ? -1 : 0);
    }
    sys.chol = true;
    sys.fill(0x80204830, 0x80204831);
    for (int moduli : {8, 9}) {
        sys.ir.s_factor = moduli;
        sys.ir.target_hpl_err = moduli == 8 ? .005 : .01;
        solve(ctx, sys, .005, 0);
    }
    sys.ir.s_factor = 8;
    uint64_t seed = 0x80204840;
    for (double kappa : {1e4, 1e8, 1e12}) {
        fill_rhs(n, 1, sys.b.data, n, seed++);
        for (bool chol : {true, false}) {
            sys.chol = chol;
            std::fill_n(sys.a.data, n*n, 0);
            for (int j = 0; j < n; ++j) {
                double d = pow(kappa, -double(j)/(n-1));
                sys.a[j+j*n] = 2*d;
                if (j+1 < n) {
                    double next = pow(kappa, -double(j+1)/(n-1));
                    sys.a[j+1+j*n] = sys.a[j+(j+1)*n] = .25*sqrt(d*next);
                }
                if (chol) std::fill_n(sys.a.data + j*n, j, NAN);
            }
            solve(ctx, sys, .01);
        }
    }
}

static void test_unit_step() {
    using Ops = ozaki::KrylovOps<double>;
    std::vector<double> saved;
    double best_err = INFINITY;
    auto record = [&](const double *cand, double err) {
        if (err < best_err) {
            best_err = err;
            saved.assign(cand, cand + 2);
        }
    };
    // Hit (miss=0): explicit residual passes on first step, skipping Arnoldi matvec.
    // Miss (miss=1): falls through to Arnoldi keeping full budget and exact direction.
    for (int miss : {0, 1}) {
        double b[] = {10, 0}, x[] = {4, 0}, r[] = {2, 0};
        double error = Ops::error(2, 1, 2, x, b, r);
        int used = 0, solves = 0, products = 0, checks = 0;
        auto solve = [&](int, double *z) { ++solves; z[0] *= miss ? .25 : .5; return 0; };
        auto product = [&](int, const double *z, double *y) {
            ++products; y[0] = 2*z[0]; y[1] = 2*z[1]; return 0;
        };
        auto check = [&](int, const int *, const double *v, double *y) {
            ++checks; y[0] = b[0] - 2*v[0]; y[1] = b[1] - 2*v[1]; return 0;
        };
        saved.clear();
        best_err = INFINITY;
        bool ok = ozaki::krylov::refine_group<Ops, ozaki::krylov::Fgmres>(
            2, 1, 2, b, x, r, &error, 1, .005, &used, solve, product, check, nullptr, record);
        CHECK(ok && used == 1 && solves == 1 && products == miss && checks == 1 + miss &&
              x[0] == 5 && !x[1] && !r[0] && !r[1] && !error, "unit step miss=%d", miss);
    }
    // Overshoot guard: a bad preconditioner step (> 0.5 * ||x||_inf) skips the
    // extra residual read and lets one-step FGMRES rescale optimally.
    {
        double b[] = {2, 2}, x[] = {1, 1.5}, r[] = {1, 0.5};
        double error = Ops::error(2, 1, 1, x, b, r);
        int used = 0, solves = 0, products = 0, checks = 0;
        auto solve = [&](int, double *z) { ++solves; z[0] *= 1e4; z[1] *= 1e4; return 0; };
        auto product = [&](int, const double *z, double *y) {
            ++products; y[0] = z[0]; y[1] = z[1]; return 0;
        };
        auto check = [&](int, const int *, const double *v, double *y) {
            ++checks; y[0] = b[0] - v[0]; y[1] = b[1] - v[1]; return 0;
        };
        bool ok = ozaki::krylov::refine_group<Ops, ozaki::krylov::Fgmres>(
            2, 1, 1, b, x, r, &error, 1, .005, &used, solve, product, check, nullptr, record);
        CHECK(ok && used == 1 && solves == 1 && products == 1 && checks == 1 &&
              fabs(x[0] - 2) < 1e-12 && fabs(x[1] - 2) < 1e-12 && error <= .005,
              "unit step overshoot guard");
    }
    // For diag(1.5, .5) from x=0, the unit step beats one-step least squares in
    // infinity norm without reaching target; preserve it unless a better error exists.
    for (int preset_better : {0, 1}) {
        double b[] = {1, 1}, x[2]{}, r[] = {1, 1};
        double error = Ops::error(2, 1, 1.5, x, b, r);
        int used = 0;
        auto solve = [](int, double *) { return 0; };
        auto product = [](int, const double *v, double *y) { y[0] = 1.5*v[0]; y[1] = .5*v[1]; return 0; };
        auto check = [&](int, const int *, const double *v, double *y) {
            product(1, v, y); y[0] = 1-y[0]; y[1] = 1-y[1]; return 0;
        };
        saved = preset_better ? std::vector<double>{0.66, 2.0} : std::vector<double>{};
        best_err = preset_better ? 1e-6 : INFINITY;
        ozaki::krylov::refine_group<Ops, ozaki::krylov::Fgmres>(
            2, 1, 1.5, b, x, r, &error, 1, .005, &used, solve, product, check, nullptr, record);
        if (preset_better) {
            CHECK(used == 1 && best_err == 1e-6 && saved[0] == 0.66 && saved[1] == 2.0,
                  "unit step preserves better best_x");
        } else {
            CHECK(used == 1 && saved.size() == 2 && best_err < error &&
                  fabs(saved[0]-1) < 1e-15 && fabs(saved[1]-1) < 1e-15, "best rejected trial");
        }
    }
    // Exact 0.5 * ||x||_inf boundary: equality attempts the unit step, one ULP above skips it.
    for (int above : {0, 1}) {
        const double step = above ? nextafter(1.0, INFINITY) : 1.0;
        double b[] = {2.0 + step, 0.0}, x[] = {2.0, 0.0}, r[] = {step, 0.0};
        double error = Ops::error(2, 1, 1.0, x, b, r);
        int used = 0, products = 0, checks = 0;
        auto solve = [](int, double *) { return 0; };
        auto product = [&](int, const double *z, double *y) {
            ++products; y[0] = z[0]; y[1] = z[1]; return 0;
        };
        auto check = [&](int, const int *, const double *v, double *y) {
            ++checks; y[0] = b[0] - v[0]; y[1] = b[1] - v[1]; return 0;
        };
        bool ok = ozaki::krylov::refine_group<Ops, ozaki::krylov::Fgmres>(
            2, 1, 1.0, b, x, r, &error, 1, .005, &used, solve, product, check, nullptr, record);
        CHECK(ok && used == 1 && products == above && checks == 1 && fabs(x[0] - b[0]) < 1e-12 && error <= .005,
              "unit step boundary above=%d products=%d checks=%d", above, products, checks);
    }
    // Non-finite preconditioner output and step multiplication overflow skip the unit trial safely.
    for (double bad : {double(NAN), double(INFINITY), 1e308}) {
        const bool finite_z = std::isfinite(bad);
        double b[] = {1e100, 0.0}, x[] = {0.0, 0.0}, r[] = {1e100, 0.0};
        double error = Ops::error(2, 1, 1.0, x, b, r);
        const double init_error = error;
        int used = 0, products = 0, checks = 0;
        auto solve = [&](int, double *z) { z[0] = bad; z[1] = 0.0; return 0; };
        auto product = [&](int, const double *z, double *y) {
            ++products; y[0] = z[0]; y[1] = z[1]; return 0;
        };
        auto check = [&](int, const int *, const double *v, double *y) {
            ++checks; y[0] = b[0] - v[0]; y[1] = b[1] - v[1]; return 0;
        };
        bool ok = ozaki::krylov::refine_group<Ops, ozaki::krylov::Fgmres>(
            2, 1, 1.0, b, x, r, &error, 1, .005, &used, solve, product, check, nullptr, record);
        if (finite_z) {
            CHECK(ok && products == 1 && checks == 1 && fabs(x[0] - b[0]) <= 1e-12 * b[0] && !x[1] && error <= .005,
                  "unit step overflow skips trial and converges ok=%d products=%d checks=%d", ok, products, checks);
        } else {
            CHECK(!ok && products == 0 && checks == 0 && !x[0] && !x[1] && error == init_error,
                  "unit step nonfinite ok=%d products=%d checks=%d", ok, products, checks);
        }
    }
    // Allocation failure inside the unit-trial recorder is caught cleanly and leaves best_x consistent.
    {
        double b[] = {1, 1}, x[2]{}, r[] = {1, 1};
        double error = Ops::error(2, 1, 1.5, x, b, r);
        const double init_error = error;
        int used = 0;
        auto solve = [](int, double *) { return 0; };
        auto product = [](int, const double *v, double *y) { y[0] = 1.5*v[0]; y[1] = .5*v[1]; return 0; };
        auto check = [&](int, const int *, const double *v, double *y) {
            product(1, v, y); y[0] = 1-y[0]; y[1] = 1-y[1]; return 0;
        };
        auto throwing_record = [](const double *, double) { throw std::bad_alloc(); };
        bool ok = ozaki::krylov::refine_group<Ops, ozaki::krylov::Fgmres>(
            2, 1, 1.5, b, x, r, &error, 1, .005, &used, solve, product, check, nullptr, throwing_record);
        CHECK(!ok && !used && !x[0] && !x[1] && error == init_error, "unit step throwing recorder");
    }
    CHECK(ozaki_solver_record_oom_for_test(), "KrylovColumns record_column OOM exception safety");
}

static void test_all(Context ctx) {
    test_unit_step();
    test_validation(ctx);
    test_preflight(ctx);
    test_direct(ctx);
    test_alignment_and_pivots(ctx);
    test_lu_lookahead_pivots(ctx);
    test_singular(ctx);
    test_cholesky_panel_lookahead(ctx);
    test_cholesky_auto_lookahead(ctx);
    test_nocopy_span(ctx);
    test_overflow(ctx);
    test_thresholds(ctx);
    test_prepared_layouts(ctx);
    test_prepared_contract(ctx);
    test_mtl_buffers(ctx);
    test_sme_routes(ctx);
    test_laswp_bits();
    test_swizzle(ctx);
    test_overlap(ctx);
    test_compatibility(ctx);
    test_refinement(ctx);
    test_split_u12(ctx);
    test_fast_trsm();
    test_inverse(ctx);
    test_fp32_panels(ctx);
    test_krylov(ctx);
}

int main(int argc, char **argv) {
    return run_solver_tests<double>(argc, argv, test_all, stress, thread_limits, test_invalid_chol_mode);
}
