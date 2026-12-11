#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ozaki_zmxp.h"
#include "../../csrc/ozaki_cpu_threads.h"

/* Non-ABI direct kernel test hooks defined in csrc/metal/ozaki_metal_zmxp.mm */
extern int ozaki_zmxp_bf16_supported_for_test(ozaki_metal_ctx_t *ctx);
extern int ozaki_zmxp_fp8_supported_for_test(ozaki_metal_ctx_t *ctx);
extern int ozaki_zmxp_clamped_workers_for_test(void);
extern int ozaki_zmxp_thread_discipline_for_test(double *wait_cpu_ms);
extern int ozaki_zmxp_accepted_krylov_waves_for_test(void);
extern int ozaki_zmxp_scratch_limit_for_test(uint64_t bytes, int *retries);
extern int ozaki_zmxp_mapped_workspace_for_test(ozaki_metal_ctx_t *ctx);
extern int ozaki_zmxp_gemm_planar_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int use_3m, int conj_b,
    int M, int N, int K, float sign,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float beta, float *Cr, float *Ci, int ldc,
    int *out_used_3m);
extern int ozaki_zmxp_cherk_lower_planar_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int use_3m,
    int N, int K, float sign,
    const float *Ar, const float *Ai, int lda,
    float beta, float *Cr, float *Ci, int ldc,
    int *out_used_3m);

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

static void test_zmxp_thread_discipline(void) {
    const int budget = ozaki_cpu_thread_budget();
    double cpu_ms = -1.0;
    const int width = ozaki_zmxp_thread_discipline_for_test(&cpu_ms);
    CHECK(width >= 1 && width <= budget, "ZMxP worker width %d, cap %d", width, budget);
    CHECK(ozaki_zmxp_clamped_workers_for_test(), "ZMxP workers reject a late width change before their barriers");
    CHECK(cpu_ms >= 0.0 && cpu_ms < 50.0, "ZMxP barrier CPU %.3f ms during a 100 ms stall", cpu_ms);
    printf("ZMxP thread discipline: width %d cap %d, barrier thread CPU %.3f ms\n", width, budget, cpu_ms);
}

/* Deterministic xorshift64* PRNG */
static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_uniform(uint64_t *st) {
    return ((double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static double u64_to_f64(uint64_t u) {
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

/* Exact double-double (TwoProd + TwoSum) accumulation for true complex residual oracle. */
static inline void dd_add_prod(double *hi, double *lo, double a, double b) {
    const double p = a * b;
    const double e = fma(a, b, -p);
    const double s = *hi + p;
    const double bb = s - *hi;
    const double err = (*hi - (s - bb)) + (p - bb);
    *hi = s;
    *lo += err + e;
}

/* Compute exact reference complex HPL backward error in double-double oracle (ColMajor).
 * For is_herm_lower != 0, reads ONLY lower triangle (i >= j), using conj(A[j, i]) for i < j. */
static double ref_z_hpl_error(
    int N, int nrhs, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *X, int ldx, const ozaki_complex64_t *B_orig, int ldb,
    int is_herm_lower) {
    double norm_a = 0.0;
    for (int i = 0; i < N; ++i) {
        double rs = 0.0;
        for (int j = 0; j < N; ++j) {
            ozaki_complex64_t aij;
            if (is_herm_lower) {
                if (i >= j) {
                    aij = A[(size_t)j * (size_t)lda + (size_t)i];
                    if (i == j) aij.im = 0.0;
                } else {
                    aij = A[(size_t)i * (size_t)lda + (size_t)j];
                    aij.im = -aij.im;
                }
            } else {
                aij = A[(size_t)j * (size_t)lda + (size_t)i];
            }
            rs += hypot(aij.re, aij.im);
        }
        if (rs > norm_a) norm_a = rs;
    }

    double worst = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X + (size_t)c * (size_t)ldx;
        const ozaki_complex64_t *bc = B_orig + (size_t)c * (size_t)ldb;
        double nr = 0.0, nx = 0.0, nb = 0.0;
        for (int i = 0; i < N; ++i) {
            double r_hi = 0.0, r_lo = 0.0;
            double i_hi = 0.0, i_lo = 0.0;
            for (int j = 0; j < N; ++j) {
                ozaki_complex64_t aij;
                if (is_herm_lower) {
                    if (i >= j) {
                        aij = A[(size_t)j * (size_t)lda + (size_t)i];
                        if (i == j) aij.im = 0.0;
                    } else {
                        aij = A[(size_t)i * (size_t)lda + (size_t)j];
                        aij.im = -aij.im;
                    }
                } else {
                    aij = A[(size_t)j * (size_t)lda + (size_t)i];
                }
                const double xr = xc[j].re, xi = xc[j].im;
                dd_add_prod(&r_hi, &r_lo, aij.re, xr);
                dd_add_prod(&r_hi, &r_lo, -aij.im, xi);
                dd_add_prod(&i_hi, &i_lo, aij.re, xi);
                dd_add_prod(&i_hi, &i_lo, aij.im, xr);
            }
            const double rr = (bc[i].re - r_hi) - r_lo;
            const double ri = (bc[i].im - i_hi) - i_lo;
            const double rv = hypot(rr, ri);
            const double xv = hypot(xc[i].re, xc[i].im);
            const double bv = hypot(bc[i].re, bc[i].im);
            if (!isfinite(rv) || !isfinite(xv)) return INFINITY;
            if (rv > nr) nr = rv;
            if (xv > nx) nx = xv;
            if (bv > nb) nb = bv;
        }
        const double denom = (double)N * DBL_EPSILON * (norm_a * nx + nb);
        const double hpl = (denom > 0.0) ? (nr / denom) : nr;
        if (hpl > worst) worst = hpl;
    }
    return worst;
}

static void fill_well_cond_zlu(
    int N, ozaki_complex64_t *A, int lda, double scale, double im_scale, uint64_t *rng) {
    const double diag_boost = sqrt((double)N) + 2.5;
    for (int j = 0; j < N; ++j) {
        ozaki_complex64_t *col = A + (size_t)j * (size_t)lda;
        for (int i = 0; i < N; ++i) {
            col[i].re = rng_uniform(rng) * scale;
            col[i].im = rng_uniform(rng) * scale * im_scale;
        }
        col[j].re += ((j & 1) ? -diag_boost : diag_boost) * scale;
        col[j].im += ((j & 2) ? -0.5 * diag_boost : 0.5 * diag_boost) * scale * im_scale;
    }
}

static void fill_well_cond_hpd(
    int N, ozaki_complex64_t *A, int lda, double scale, double im_scale, uint64_t *rng, int poison_upper) {
    for (int j = 0; j < N; ++j) {
        A[(size_t)j * (size_t)lda + (size_t)j].re =
            ((double)N + 2.5 + 0.5 * fabs(rng_uniform(rng))) * scale;
        A[(size_t)j * (size_t)lda + (size_t)j].im = 0.0;
        for (int i = j + 1; i < N; ++i) {
            const double vr = 0.4 * rng_uniform(rng) * scale;
            const double vi = 0.4 * rng_uniform(rng) * scale * im_scale;
            A[(size_t)j * (size_t)lda + (size_t)i].re = vr;
            A[(size_t)j * (size_t)lda + (size_t)i].im = vi;
            if (poison_upper) {
                A[(size_t)i * (size_t)lda + (size_t)j].re =
                    u64_to_f64(0x7FF8000000001000ULL + (uint64_t)(i * 131 + j));
                A[(size_t)i * (size_t)lda + (size_t)j].im =
                    u64_to_f64(0x7FF8000000008000ULL + (uint64_t)(i * 97 + j));
            } else {
                A[(size_t)i * (size_t)lda + (size_t)j].re = vr;
                A[(size_t)i * (size_t)lda + (size_t)j].im = -vi;
            }
        }
    }
}

static void compute_z_rhs(
    int N, int nrhs, const ozaki_complex64_t *A, int lda, int is_herm_lower,
    const ozaki_complex64_t *X_true, int ldx, ozaki_complex64_t *B, int ldb) {
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X_true + (size_t)c * (size_t)ldx;
        ozaki_complex64_t *bc = B + (size_t)c * (size_t)ldb;
        for (int i = 0; i < N; ++i) {
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < N; ++j) {
                ozaki_complex64_t aij;
                if (is_herm_lower) {
                    if (i >= j) {
                        aij = A[(size_t)j * (size_t)lda + (size_t)i];
                        if (i == j) aij.im = 0.0;
                    } else {
                        aij = A[(size_t)i * (size_t)lda + (size_t)j];
                        aij.im = -aij.im;
                    }
                } else {
                    aij = A[(size_t)j * (size_t)lda + (size_t)i];
                }
                sr = fma(aij.re, xc[j].re, fma(-aij.im, xc[j].im, sr));
                si = fma(aij.re, xc[j].im, fma(aij.im, xc[j].re, si));
            }
            bc[i].re = sr;
            bc[i].im = si;
        }
    }
}

static void test_krylov_workspace(ozaki_metal_ctx_t *ctx) {
    const int N = 1024, nrhs = 5, lda = N + 5, ldb = N + 7;
    const size_t a_bytes = (size_t)lda * N * sizeof(ozaki_complex64_t);
    const size_t b_bytes = (size_t)ldb * nrhs * sizeof(ozaki_complex64_t);
    const ozaki_complex64_t canary = {u64_to_f64(0x7ff80000dead0001ULL),
                                     u64_to_f64(0x7ff80000beef0002ULL)};
    const int precs[] = {OZAKI_ZMXP_PREC_FP16, OZAKI_ZMXP_PREC_BF16};
    const char *const modes[] = {"f16", "bf16"};
    const int bf16_ok = ozaki_zmxp_bf16_supported_for_test(ctx);
    CHECK(bf16_ok >= 0, "BF16 capability probe failed");
    uint64_t rng = 0xb649e8ca79aad06dULL;
    ozaki_complex64_t *A = malloc(a_bytes);
    ozaki_complex64_t *A_orig = malloc(a_bytes);
    ozaki_complex64_t *B = malloc(b_bytes);
    ozaki_complex64_t *B_orig = malloc(b_bytes);
    ozaki_complex64_t *X = malloc((size_t)N * nrhs * sizeof(*X));
    const char *const resident = getenv("OZAKI_ZMXP_RESIDENT");
    char *const saved = resident ? strdup(resident) : NULL;
    const int ready = A && A_orig && B && B_orig && X && (!resident || saved);
    CHECK(ready, "allocate padded ZMxP Krylov test matrices and save resident mode");

    for (int chol = 0; ready && chol <= 1; ++chol) {
        const char *const op = chol ? "zposv" : "zgesv";
        if (chol) {
            fill_well_cond_hpd(N, A, lda, 1.0, 1.0, &rng, 1);
            for (int j = 1; j < N; j += 2) A[(size_t)j * lda + j].im = -0.0;
        } else {
            fill_well_cond_zlu(N, A, lda, 1.0, 1.0, &rng);
            for (int j = 0; j < N; ++j) {
                ozaki_complex64_t *const col = A + (size_t)j * lda;
                const ozaki_complex64_t tmp = col[0];
                col[0] = col[N - 1];
                col[N - 1] = tmp;
            }
        }
        for (int j = 0; j < N; ++j) {
            for (int i = N; i < lda; ++i) A[(size_t)j * lda + i] = canary;
        }
        memcpy(A_orig, A, a_bytes);
        for (int c = 0; c < nrhs; ++c) {
            for (int i = 0; i < N; ++i) {
                const double re = rng_uniform(&rng), im = rng_uniform(&rng);
                X[(size_t)c * N + i] = (ozaki_complex64_t){re, im};
            }
            for (int i = N; i < ldb; ++i) B_orig[(size_t)c * ldb + i] = canary;
        }
        compute_z_rhs(N, nrhs, A, lda, chol, X, N, B_orig, ldb);

        for (int p = 0; p < 2; ++p) {
            if (precs[p] == OZAKI_ZMXP_PREC_BF16 && bf16_ok <= 0) continue;
            const int set_rc = setenv("OZAKI_ZMXP_RESIDENT", modes[p], 1);
            CHECK(set_rc == 0, "set ZMxP resident mode %s", modes[p]);
            if (set_rc != 0) continue;
            ozaki_zmxp_options_t opts;
            ozaki_zmxp_options_init(&opts);
            opts.stage1_prec = precs[p];
            opts.target_hpl_err = 0.003;
            ozaki_zmxp_info_t info = {0};
            memcpy(B, B_orig, b_bytes);
            const int rc = chol
                ? ozaki_metal_zposv_mxp(ctx, N, nrhs, A, lda, B, ldb, &opts, &info)
                : ozaki_metal_zgesv_mxp(ctx, N, nrhs, A, lda, B, ldb, &opts, &info);
            const int waves = ozaki_zmxp_accepted_krylov_waves_for_test();
            CHECK(rc == 0 && info.stage_used == 1 && info.stage1_prec_used == precs[p] &&
                  info.final_hpl_err <= opts.target_hpl_err && waves == 1,
                  "%s %s: rc=%d stage=%d prec=%d hpl=%.3e accepted waves=%d",
                  op, modes[p], rc, info.stage_used, info.stage1_prec_used, info.final_hpl_err, waves);
            CHECK(memcmp(A, A_orig, a_bytes) == 0, "%s %s modified A", op, modes[p]);
            for (int c = 0; c < nrhs; ++c) {
                const size_t pad = (size_t)c * ldb + N;
                CHECK(memcmp(B + pad, B_orig + pad, (size_t)(ldb - N) * sizeof(*B)) == 0,
                      "%s %s modified B padding at RHS %d", op, modes[p], c);
            }
            const double hpl = ref_z_hpl_error(N, nrhs, A_orig, lda, B, ldb, B_orig, ldb, chol);
            CHECK(hpl <= opts.target_hpl_err, "%s %s true HPL %.3e", op, modes[p], hpl);
            printf("  %s %s N=%d RHS=%d: accepted waves=%d, true HPL=%.3e\n",
                   op, modes[p], N, nrhs, waves, hpl);
        }
    }

    if (ready) {
        const int restore_rc = saved ? setenv("OZAKI_ZMXP_RESIDENT", saved, 1)
                                     : unsetenv("OZAKI_ZMXP_RESIDENT");
        CHECK(restore_rc == 0, "restore ZMxP resident mode");
    }
    free(saved);
    free(A); free(A_orig); free(B); free(B_orig); free(X);
    const int mapped_ok = ozaki_zmxp_mapped_workspace_for_test(ctx);
    CHECK(mapped_ok, "ZMxP heap/mmap backing switches evict old buffers and trim unmaps both planes");
    printf("ZMxP heap/mmap backing switches and trim: %s\n", mapped_ok ? "PASS" : "FAIL");
}

static void test_trtri_budget(ozaki_metal_ctx_t *ctx) {
    enum { N = 1536, NB = 256 };
    const char *env = getenv("OZAKI_ZMXP_TRTRI");
    char *saved_trtri = env ? strdup(env) : NULL;
    const int save_ok = !env || saved_trtri;
    env = getenv("OZAKI_ZMXP_RESIDENT");
    char *saved_resident = env ? strdup(env) : NULL;
    ozaki_complex64_t *A = malloc((size_t)N * N * sizeof(*A));
    ozaki_complex64_t *B = malloc(N * sizeof(*B));
    ozaki_complex64_t *original = malloc(N * sizeof(*original));
    ozaki_complex64_t *X = malloc(N * sizeof(*X));
    const int ready = save_ok && (!env || saved_resident) && A && B && original && X;
    CHECK(ready, "allocate ZMxP TRTRI budget test matrices and preserve environment");
    const int enabled = ready && setenv("OZAKI_ZMXP_TRTRI", "1", 1) == 0;
    CHECK(enabled, "enable ZMxP TRTRI");
    uint64_t rng = UINT64_C(0x794d304ebb33a193);
    for (int chol = 0; enabled && chol <= 1; ++chol) {
        const char *name = chol ? "zposv" : "zgesv";
        if (chol) fill_well_cond_hpd(N, A, N, 1.0, 1.0, &rng, 1);
        else      fill_well_cond_zlu(N, A, N, 1.0, 1.0, &rng);
        for (int i = 0; i < N; ++i) {
            X[i].re = rng_uniform(&rng);
            X[i].im = rng_uniform(&rng);
        }
        compute_z_rhs(N, 1, A, N, chol, X, N, original, N);
        for (int resident = 0; resident <= 1; ++resident) {
            const char *mode = resident ? "f16" : "f32";
            const int set_rc = setenv("OZAKI_ZMXP_RESIDENT", mode, 1);
            CHECK(set_rc == 0, "set ZMxP resident mode %s", mode);
            if (set_rc != 0) continue;
            ozaki_zmxp_trim_workspace(ctx);
            // Two 16-bit planes for each classic 4M pack, with dimensions aligned to NB.
            // Cholesky needs L21 only; LU also packs the strip and right-hand U12.
            const uint64_t classic_bytes = 4u * NB * (N - NB) * (chol ? 1u : 2u);
            (void)ozaki_zmxp_scratch_limit_for_test(classic_bytes, NULL);
            memcpy(B, original, N * sizeof(*B));
            ozaki_zmxp_options_t opts;
            ozaki_zmxp_options_init(&opts);
            opts.nb = NB;
            opts.stage1_prec = OZAKI_ZMXP_PREC_FP16;
            opts.zgemm_mode = OZAKI_ZMXP_GEMM_4M;
            opts.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;
            opts.target_hpl_err = 0.003;
            ozaki_zmxp_info_t info = {0};
            const int rc = chol
                ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
                : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
            int retries = 0;
            const int skips = ozaki_zmxp_scratch_limit_for_test(UINT64_MAX, &retries);
            const double hpl = ref_z_hpl_error(N, 1, A, N, B, N, original, N, chol);
            CHECK(rc == 0 && info.stage_used == 1 && info.final_hpl_err <= opts.target_hpl_err &&
                  hpl <= opts.target_hpl_err && skips + retries > 0,
                  "%s %s budget: rc=%d stage=%d HPL=%.3e skips=%d retries=%d",
                  name, mode, rc, info.stage_used, hpl, skips, retries);
            printf("  %s %s TRTRI budget: rc=%d stage=%d HPL=%.3e skips=%d retries=%d\n",
                   name, mode, rc, info.stage_used, hpl, skips, retries);
        }
    }
    if (ready) {
        const int tr = saved_trtri ? setenv("OZAKI_ZMXP_TRTRI", saved_trtri, 1)
                                   : unsetenv("OZAKI_ZMXP_TRTRI");
        const int res = saved_resident ? setenv("OZAKI_ZMXP_RESIDENT", saved_resident, 1)
                                       : unsetenv("OZAKI_ZMXP_RESIDENT");
        CHECK(tr == 0 && res == 0, "restore ZMxP TRTRI and resident mode");
    }
    free(saved_trtri); free(saved_resident);
    free(A); free(B); free(original); free(X);
    ozaki_zmxp_trim_workspace(ctx);
}

/* Dense complex Householder unitary transforms U = I - 2 u u^H / ||u||^2 */
static void apply_unitary_left(int N, ozaki_complex64_t *A, int lda, uint64_t seed) {
    uint64_t rng = seed;
    ozaki_complex64_t *u = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
    for (int pass = 0; pass < 10; ++pass) {
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
            u[i].re = rng_uniform(&rng);
            u[i].im = rng_uniform(&rng);
            ss += u[i].re * u[i].re + u[i].im * u[i].im;
        }
        const double beta = 2.0 / ss;
        for (int col = 0; col < N; ++col) {
            ozaki_complex64_t *p = A + (size_t)col * (size_t)lda;
            double dr = 0.0, di = 0.0;
            for (int r = 0; r < N; ++r) {
                /* conj(u[r]) * p[r] */
                dr += u[r].re * p[r].re + u[r].im * p[r].im;
                di += u[r].re * p[r].im - u[r].im * p[r].re;
            }
            const double sr = beta * dr, si = beta * di;
            for (int r = 0; r < N; ++r) {
                p[r].re -= (u[r].re * sr - u[r].im * si);
                p[r].im -= (u[r].re * si + u[r].im * sr);
            }
        }
    }
    free(u);
}

static void apply_unitary_right(int N, ozaki_complex64_t *A, int lda, uint64_t seed) {
    uint64_t rng = seed;
    ozaki_complex64_t *u = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
    ozaki_complex64_t *w = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
    for (int pass = 0; pass < 10; ++pass) {
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
            u[i].re = rng_uniform(&rng);
            u[i].im = rng_uniform(&rng);
            ss += u[i].re * u[i].re + u[i].im * u[i].im;
        }
        const double beta = 2.0 / ss;
        memset(w, 0, (size_t)N * sizeof(ozaki_complex64_t));
        for (int col = 0; col < N; ++col) {
            const double ur = u[col].re, ui = u[col].im;
            const ozaki_complex64_t *p = A + (size_t)col * (size_t)lda;
            for (int r = 0; r < N; ++r) {
                w[r].re += p[r].re * ur - p[r].im * ui;
                w[r].im += p[r].re * ui + p[r].im * ur;
            }
        }
        for (int col = 0; col < N; ++col) {
            /* A <- A - beta * w * u^H */
            const double sr = beta * u[col].re, si = -beta * u[col].im;
            ozaki_complex64_t *p = A + (size_t)col * (size_t)lda;
            for (int r = 0; r < N; ++r) {
                p[r].re -= (w[r].re * sr - w[r].im * si);
                p[r].im -= (w[r].re * si + w[r].im * sr);
            }
        }
    }
    free(u);
    free(w);
}

static void build_complex_kappa_matrix(
    int N, ozaki_complex64_t *A, int lda, double kappa, int is_hpd, int bimodal, uint64_t seed) {
    memset(A, 0, (size_t)lda * (size_t)N * sizeof(ozaki_complex64_t));
    const double log_k = log(kappa);
    for (int i = 0; i < N; ++i) {
        double sv;
        if (bimodal) {
            sv = (i < N / 2) ? 1.0 : (1.0 / kappa);
        } else {
            const double t = (N > 1) ? ((double)i / (double)(N - 1)) : 0.0;
            sv = exp(-t * log_k);
        }
        A[(size_t)i * (size_t)lda + (size_t)i].re = sv;
        A[(size_t)i * (size_t)lda + (size_t)i].im = 0.0;
    }
    apply_unitary_left(N, A, lda, seed);
    if (is_hpd) {
        apply_unitary_right(N, A, lda, seed);
        for (int j = 0; j < N; ++j) {
            A[(size_t)j * (size_t)lda + (size_t)j].im = 0.0;
            for (int i = j + 1; i < N; ++i) {
                const ozaki_complex64_t aij = A[(size_t)j * (size_t)lda + (size_t)i];
                const ozaki_complex64_t aji = A[(size_t)i * (size_t)lda + (size_t)j];
                const double hr = 0.5 * (aij.re + aji.re);
                const double hi = 0.5 * (aij.im - aji.im);
                A[(size_t)j * (size_t)lda + (size_t)i].re = hr;
                A[(size_t)j * (size_t)lda + (size_t)i].im = hi;
                A[(size_t)i * (size_t)lda + (size_t)j].re = hr;
                A[(size_t)i * (size_t)lda + (size_t)j].im = -hi;
            }
        }
    } else {
        apply_unitary_right(N, A, lda, seed ^ 0x9E3779B97F4A7C15ULL);
    }
}

/* ============================================================================
 * Test 1: API Contracts, Validation, Degenerate & Workspace Trim
 * ============================================================================ */
static void test_api_contracts(ozaki_metal_ctx_t *ctx) {
    printf("[1/6] API contracts, validation & workspace trim checks...\n");

    ozaki_zmxp_options_t opts;
    ozaki_zmxp_options_init(&opts);
    CHECK(opts.stage1_prec == OZAKI_ZMXP_PREC_AUTO, "default stage1_prec");
    CHECK(opts.stage2_s == 10, "default stage2_s");
    CHECK(opts.stage3_s == 18, "default stage3_s");
    CHECK(opts.max_krylov_iters == 24, "default max_krylov_iters");
    CHECK(opts.nb == 0, "default nb");
    CHECK(opts.solver_opts.nb == 0, "default solver_opts.nb");
    CHECK(opts.target_hpl_err == 0.01, "default target_hpl_err");
    CHECK(opts.disable_stage1 == 0 && opts.disable_stage2 == 0, "default disable flags");
    CHECK(opts.zgemm_mode == OZAKI_ZMXP_GEMM_AUTO, "default zgemm_mode");

    ozaki_complex64_t a[4] = {{2.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {2.0, 0.0}};
    ozaki_complex64_t b[4] = {{1.0, 0.5}, {2.0, -1.0}, {3.0, 0.0}, {4.0, 1.0}};
    ozaki_zmxp_info_t info;

    CHECK(ozaki_metal_zgesv_mxp(NULL, 2, 1, a, 2, b, 2, &opts, &info) == -1, "NULL ctx");
    CHECK(ozaki_metal_zposv_mxp(NULL, 2, 1, a, 2, b, 2, &opts, &info) == -1, "NULL ctx chol");
    CHECK(ozaki_metal_zgesv_mxp(ctx, -1, 1, a, 2, b, 2, &opts, &info) == -1, "N < 0");
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, -1, a, 2, b, 2, &opts, &info) == -1, "nrhs < 0");
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 1, b, 2, &opts, &info) == -1, "lda < N");
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 2, b, 1, &opts, &info) == -1, "ldb < N");
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 2, a, 2, &opts, &info) == -1, "alias A==B");

    ozaki_zmxp_options_t bad = opts;
    bad.stage1_prec = 99;
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "bad stage1_prec");
    bad = opts;
    bad.stage2_s = 7;
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "bad stage2_s");
    bad = opts;
    bad.zgemm_mode = 7;
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "bad zgemm_mode");
    bad = opts;
    bad.target_hpl_err = NAN;
    CHECK(ozaki_metal_zposv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "NaN target_hpl_err");

    CHECK(ozaki_metal_zgesv_mxp(ctx, 0, 1, NULL, 1, NULL, 1, &opts, &info) == 0, "N=0 LU");
    CHECK(ozaki_metal_zposv_mxp(ctx, 2, 0, a, 2, NULL, 2, &opts, &info) == 0, "nrhs=0 Chol");

    ozaki_complex64_t bzero[2] = {{0.0, 0.0}, {0.0, 0.0}};
    CHECK(ozaki_metal_zgesv_mxp(ctx, 2, 1, a, 2, bzero, 2, &opts, &info) == 0, "zero RHS LU");
    CHECK(bzero[0].re == 0.0 && bzero[0].im == 0.0 && info.final_hpl_err == 0.0, "zero RHS exact 0");

    ozaki_zmxp_trim_workspace(ctx);
    ozaki_zmxp_trim_workspace(NULL);
}

/* ============================================================================
 * Test 2: Direct Metal 4 Complex 3M/4M GEMM (A*B & A*B^H), Lower CHERK,
 *         FP16 >65504 Overflow Immunity, Re>>Im 4M Guard & Upper NaN Canaries
 * ============================================================================ */
static void test_direct_metal_kernels(ozaki_metal_ctx_t *ctx) {
    const int bf16_ok = ozaki_zmxp_bf16_supported_for_test(ctx);
    printf("[2/6] Direct Metal 4 Complex 3M/4M GEMM & Lower CHERK (BF16 supported=%d)...\n", bf16_ok);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    const int shapes[][3] = {
        {1, 1, 1},
        {7, 13, 5},
        {63, 65, 31},
        {128, 192, 64},
        {257, 131, 97}
    };
    const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int precs[] = {OZAKI_ZMXP_PREC_FP32, OZAKI_ZMXP_PREC_FP16, OZAKI_ZMXP_PREC_BF16};

    for (int pi = 0; pi < 3; ++pi) {
        const int prec = precs[pi];
        if (prec == OZAKI_ZMXP_PREC_BF16 && !bf16_ok) {
            float a1 = 1.0f, b1 = 1.0f, c1 = 0.0f;
            int u3m = 0;
            const int rc = ozaki_zmxp_gemm_planar_for_test(
                ctx, prec, 1, 0, 1, 1, 1, 1.0f, &a1, &a1, 1, &b1, &b1, 1, 0.0f, &c1, &c1, 1, &u3m);
            CHECK(rc == 1, "expected BF16 unsupported rc==1 got %d", rc);
            continue;
        }
        const double tol = (prec == OZAKI_ZMXP_PREC_FP32) ? 2e-5
                         : ((prec == OZAKI_ZMXP_PREC_FP16) ? 5e-3 : 3e-2);

        for (int use_3m = 0; use_3m <= 1; ++use_3m) {
            for (int conj_b = 0; conj_b <= 1; ++conj_b) {
                for (int si = 0; si < nshapes; ++si) {
                    const int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
                    const int lda = M + 3, ldb = (conj_b ? N : K) + 5, ldc = M + 7;
                    const int b_cols = conj_b ? K : N;
                    float *Ar = (float *)calloc((size_t)lda * (size_t)K, sizeof(float));
                    float *Ai = (float *)calloc((size_t)lda * (size_t)K, sizeof(float));
                    float *Br = (float *)calloc((size_t)ldb * (size_t)b_cols, sizeof(float));
                    float *Bi = (float *)calloc((size_t)ldb * (size_t)b_cols, sizeof(float));
                    float *Cr = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *Ci = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *Cr0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *Ci0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    CHECK(Ar && Ai && Br && Bi && Cr && Ci && Cr0 && Ci0, "alloc direct zgemm");

                    for (int k = 0; k < K; ++k)
                        for (int i = 0; i < M; ++i) {
                            Ar[(size_t)k * (size_t)lda + (size_t)i] = (float)rng_uniform(&rng);
                            Ai[(size_t)k * (size_t)lda + (size_t)i] = (float)rng_uniform(&rng);
                        }
                    for (int c = 0; c < b_cols; ++c)
                        for (int r = 0; r < (conj_b ? N : K); ++r) {
                            Br[(size_t)c * (size_t)ldb + (size_t)r] = (float)rng_uniform(&rng);
                            Bi[(size_t)c * (size_t)ldb + (size_t)r] = (float)rng_uniform(&rng);
                        }
                    for (int j = 0; j < N; ++j)
                        for (int i = 0; i < M; ++i) {
                            const float vr = (float)(2.0 * rng_uniform(&rng));
                            const float vi = (float)(2.0 * rng_uniform(&rng));
                            Cr[(size_t)j * (size_t)ldc + (size_t)i] = vr;
                            Ci[(size_t)j * (size_t)ldc + (size_t)i] = vi;
                            Cr0[(size_t)j * (size_t)ldc + (size_t)i] = vr;
                            Ci0[(size_t)j * (size_t)ldc + (size_t)i] = vi;
                        }

                    int used_3m = -1;
                    const int rc = ozaki_zmxp_gemm_planar_for_test(
                        ctx, prec, use_3m, conj_b, M, N, K, -1.0f,
                        Ar, Ai, lda, Br, Bi, ldb, 1.0f, Cr, Ci, ldc, &used_3m);
                    CHECK(rc == 0, "zgemm prec=%d 3m=%d conj=%d (%dx%dx%d) rc=%d",
                          prec, use_3m, conj_b, M, N, K, rc);
                    if (M >= 7 && N >= 7) {
                        CHECK(used_3m == use_3m, "expected used_3m=%d got %d", use_3m, used_3m);
                    }

                    double max_err = 0.0, max_ref = 0.0;
                    for (int j = 0; j < N; ++j) {
                        for (int i = 0; i < M; ++i) {
                            double rr = (double)Cr0[(size_t)j * (size_t)ldc + (size_t)i];
                            double ri = (double)Ci0[(size_t)j * (size_t)ldc + (size_t)i];
                            for (int k = 0; k < K; ++k) {
                                const double ar = (double)Ar[(size_t)k * (size_t)lda + (size_t)i];
                                const double ai = (double)Ai[(size_t)k * (size_t)lda + (size_t)i];
                                double br, bi;
                                if (conj_b) {
                                    br = (double)Br[(size_t)k * (size_t)ldb + (size_t)j];
                                    bi = -(double)Bi[(size_t)k * (size_t)ldb + (size_t)j];
                                } else {
                                    br = (double)Br[(size_t)j * (size_t)ldb + (size_t)k];
                                    bi = (double)Bi[(size_t)j * (size_t)ldb + (size_t)k];
                                }
                                rr -= (ar * br - ai * bi);
                                ri -= (ar * bi + ai * br);
                            }
                            const double er = fabs((double)Cr[(size_t)j * (size_t)ldc + (size_t)i] - rr);
                            const double ei = fabs((double)Ci[(size_t)j * (size_t)ldc + (size_t)i] - ri);
                            const double e = hypot(er, ei);
                            const double rn = hypot(rr, ri);
                            if (e > max_err) max_err = e;
                            if (rn > max_ref) max_ref = rn;
                        }
                    }
                    const double rel = max_err / (max_ref + (double)K);
                    CHECK(rel < tol, "zgemm prec=%d 3m=%d conj=%d (%dx%dx%d) rel=%.3e >= %.3e",
                          prec, use_3m, conj_b, M, N, K, rel, tol);

                    /* Test beta = 0.0 with NaN-poisoned C0 */
                    for (int j = 0; j < N; ++j)
                        for (int i = 0; i < M; ++i) {
                            Cr[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(0x7FC12345u);
                            Ci[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(0x7FC54321u);
                        }
                    const int rc0 = ozaki_zmxp_gemm_planar_for_test(
                        ctx, prec, use_3m, conj_b, M, N, K, 1.0f,
                        Ar, Ai, lda, Br, Bi, ldb, 0.0f, Cr, Ci, ldc, &used_3m);
                    CHECK(rc0 == 0, "zgemm beta=0 rc=%d", rc0);
                    for (int j = 0; j < N; ++j)
                        for (int i = 0; i < M; ++i) {
                            CHECK(isfinite(Cr[(size_t)j * (size_t)ldc + (size_t)i]) &&
                                  isfinite(Ci[(size_t)j * (size_t)ldc + (size_t)i]),
                                  "zgemm beta=0 NaN leak at (%d,%d)", i, j);
                        }

                    free(Ar); free(Ai); free(Br); free(Bi); free(Cr); free(Ci); free(Cr0); free(Ci0);
                }
            }
        }
    }

    /* FP16 >65504 Overflow Immunity + Re>>Im Imbalance Guard (3M -> 4M) */
    {
        const int M = 131, N = 129, K = 65;
        float *Ar = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
        float *Ai = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
        float *Br = (float *)malloc((size_t)K * (size_t)N * sizeof(float));
        float *Bi = (float *)malloc((size_t)K * (size_t)N * sizeof(float));
        float *Cr = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
        float *Ci = (float *)calloc((size_t)M * (size_t)N, sizeof(float));

        /* 1. FP16 >65504 overflow immunity in 3M mode */
        for (int i = 0; i < M * K; ++i) {
            Ar[i] = (float)(5.0e6 * rng_uniform(&rng));
            Ai[i] = (float)(5.0e6 * rng_uniform(&rng));
        }
        for (int i = 0; i < K * N; ++i) {
            Br[i] = (float)(2.0e6 * rng_uniform(&rng));
            Bi[i] = (float)(2.0e6 * rng_uniform(&rng));
        }
        int used_3m = 0;
        const int rc1 = ozaki_zmxp_gemm_planar_for_test(
            ctx, OZAKI_ZMXP_PREC_FP16, 1, 0, M, N, K, 1.0f, Ar, Ai, M, Br, Bi, K, 0.0f, Cr, Ci, M, &used_3m);
        CHECK(rc1 == 0 && used_3m == 1, "FP16 >65504 3M rc=%d used_3m=%d", rc1, used_3m);
        double max_err = 0.0, scale_n = 0.0;
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < M; ++i) {
                double rr = 0.0, ri = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double ar = Ar[(size_t)k * (size_t)M + (size_t)i], ai = Ai[(size_t)k * (size_t)M + (size_t)i];
                    const double br = Br[(size_t)j * (size_t)K + (size_t)k], bi = Bi[(size_t)j * (size_t)K + (size_t)k];
                    rr += ar * br - ai * bi;
                    ri += ar * bi + ai * br;
                }
                const float gr = Cr[(size_t)j * (size_t)M + (size_t)i];
                const float gi = Ci[(size_t)j * (size_t)M + (size_t)i];
                CHECK(isfinite(gr) && isfinite(gi), "FP16 >65504 overflowed!");
                const double e = hypot((double)gr - rr, (double)gi - ri);
                const double rn = hypot(rr, ri);
                if (e > max_err) max_err = e;
                if (rn > scale_n) scale_n = rn;
            }
        CHECK(max_err / (scale_n + 1.0) < 5e-3, "FP16 >65504 3M rel=%.3e", max_err / (scale_n + 1.0));

        /* 2. Re >> Im imbalance (1e0 vs 1e-6 -> 20 bits > 8 bits -> MUST guard to 4M!) */
        for (int i = 0; i < M * K; ++i) {
            Ar[i] = (float)rng_uniform(&rng);
            Ai[i] = (float)(1.0e-6 * rng_uniform(&rng));
        }
        for (int i = 0; i < K * N; ++i) {
            Br[i] = (float)rng_uniform(&rng);
            Bi[i] = (float)(1.0e-6 * rng_uniform(&rng));
        }
        used_3m = 1;
        const int rc2 = ozaki_zmxp_gemm_planar_for_test(
            ctx, OZAKI_ZMXP_PREC_FP16, 1, 0, M, N, K, 1.0f, Ar, Ai, M, Br, Bi, K, 0.0f, Cr, Ci, M, &used_3m);
        CHECK(rc2 == 0 && used_3m == 0, "Re>>Im guard expected 4M (used_3m==0), got rc=%d used_3m=%d", rc2, used_3m);
        double max_im_err = 0.0, max_im_ref = 0.0;
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < M; ++i) {
                double ri = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double ar = Ar[(size_t)k * (size_t)M + (size_t)i], ai = Ai[(size_t)k * (size_t)M + (size_t)i];
                    const double br = Br[(size_t)j * (size_t)K + (size_t)k], bi = Bi[(size_t)j * (size_t)K + (size_t)k];
                    ri += ar * bi + ai * br;
                }
                const double e = fabs((double)Ci[(size_t)j * (size_t)M + (size_t)i] - ri);
                if (e > max_im_err) max_im_err = e;
                if (fabs(ri) > max_im_ref) max_im_ref = fabs(ri);
            }
        CHECK(max_im_err / (max_im_ref + 1e-12) < 5e-3, "Re>>Im 4M imag rel=%.3e", max_im_err / (max_im_ref + 1e-12));
        printf("  FP16 >65504 3M overflow-immunity & Re>>Im 4M guard (imag rel=%.2e) PASS\n",
               max_im_err / (max_im_ref + 1e-12));

        free(Ar); free(Ai); free(Br); free(Bi); free(Cr); free(Ci);
    }

    /* Lower-Triangular 3M & 4M CHERK (strict upper NaN payload canaries + Im(diag)==0) */
    {
        const int ns[] = {1, 7, 63, 64, 65, 130, 256};
        for (int ni = 0; ni < 7; ++ni) {
            const int N = ns[ni], K = 67, ldc = N + 4;
            for (int pi = 0; pi < 2; ++pi) {
                const int prec = (pi == 0) ? OZAKI_ZMXP_PREC_FP32 : OZAKI_ZMXP_PREC_FP16;
                const double sc = (prec == OZAKI_ZMXP_PREC_FP16) ? 5.0e6 : 1.0;
                const double tol = (prec == OZAKI_ZMXP_PREC_FP32) ? 2e-5 : 5e-3;
                for (int use_3m = 0; use_3m <= 1; ++use_3m) {
                    float *Ar = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
                    float *Ai = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
                    float *Cr = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *Ci = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *Cr0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *Ci0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    for (int k = 0; k < K; ++k)
                        for (int i = 0; i < N; ++i) {
                            Ar[(size_t)k * (size_t)N + (size_t)i] = (float)(sc * rng_uniform(&rng));
                            Ai[(size_t)k * (size_t)N + (size_t)i] = (float)(sc * rng_uniform(&rng));
                        }
                    for (int j = 0; j < N; ++j) {
                        for (int i = 0; i < j; ++i) {
                            const uint32_t cr_c = 0x7FC01000u + (uint32_t)(i * 257 + j);
                            const uint32_t ci_c = 0x7FC08000u + (uint32_t)(i * 193 + j);
                            Cr[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(cr_c);
                            Ci[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(ci_c);
                            Cr0[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(cr_c);
                            Ci0[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(ci_c);
                        }
                        Cr[(size_t)j * (size_t)ldc + (size_t)j] = (float)(sc * sc * (double)K * 4.0);
                        Ci[(size_t)j * (size_t)ldc + (size_t)j] = 123.0f; /* must be zeroed to 0.0f! */
                        Cr0[(size_t)j * (size_t)ldc + (size_t)j] = Cr[(size_t)j * (size_t)ldc + (size_t)j];
                        Ci0[(size_t)j * (size_t)ldc + (size_t)j] = 0.0f;
                        for (int i = j + 1; i < N; ++i) {
                            const float vr = (float)(sc * sc * (double)K * 0.25 * rng_uniform(&rng));
                            const float vi = (float)(sc * sc * (double)K * 0.25 * rng_uniform(&rng));
                            Cr[(size_t)j * (size_t)ldc + (size_t)i] = vr;
                            Ci[(size_t)j * (size_t)ldc + (size_t)i] = vi;
                            Cr0[(size_t)j * (size_t)ldc + (size_t)i] = vr;
                            Ci0[(size_t)j * (size_t)ldc + (size_t)i] = vi;
                        }
                    }

                    int used_3m = 0;
                    const int rc = ozaki_zmxp_cherk_lower_planar_for_test(
                        ctx, prec, use_3m, N, K, -1.0f, Ar, Ai, N, 1.0f, Cr, Ci, ldc, &used_3m);
                    CHECK(rc == 0, "cherk prec=%d 3m=%d N=%d rc=%d", prec, use_3m, N, rc);

                    double max_err = 0.0, max_ref = 0.0;
                    int upper_corrupt = 0, diag_im_nonzero = 0;
                    for (int j = 0; j < N; ++j) {
                        for (int i = 0; i < j; ++i) {
                            if (f32_to_u32(Cr[(size_t)j * (size_t)ldc + (size_t)i]) !=
                                f32_to_u32(Cr0[(size_t)j * (size_t)ldc + (size_t)i]) ||
                                f32_to_u32(Ci[(size_t)j * (size_t)ldc + (size_t)i]) !=
                                f32_to_u32(Ci0[(size_t)j * (size_t)ldc + (size_t)i])) {
                                upper_corrupt++;
                            }
                        }
                        if (Ci[(size_t)j * (size_t)ldc + (size_t)j] != 0.0f) diag_im_nonzero++;
                        for (int i = j; i < N; ++i) {
                            double rr = (double)Cr0[(size_t)j * (size_t)ldc + (size_t)i];
                            double ri = (i > j) ? (double)Ci0[(size_t)j * (size_t)ldc + (size_t)i] : 0.0;
                            for (int k = 0; k < K; ++k) {
                                const double air = Ar[(size_t)k * (size_t)N + (size_t)i], aii = Ai[(size_t)k * (size_t)N + (size_t)i];
                                const double ajr = Ar[(size_t)k * (size_t)N + (size_t)j], aji = Ai[(size_t)k * (size_t)N + (size_t)j];
                                rr -= (air * ajr + aii * aji);
                                if (i > j) ri -= (aii * ajr - air * aji);
                            }
                            const double e = hypot((double)Cr[(size_t)j * (size_t)ldc + (size_t)i] - rr,
                                                   (double)Ci[(size_t)j * (size_t)ldc + (size_t)i] - ri);
                            const double rn = hypot(rr, ri);
                            if (e > max_err) max_err = e;
                            if (rn > max_ref) max_ref = rn;
                        }
                    }
                    const double rel = max_err / (max_ref + sc * sc);
                    CHECK(upper_corrupt == 0, "cherk N=%d upper corrupt=%d", N, upper_corrupt);
                    CHECK(diag_im_nonzero == 0, "cherk N=%d diag im nonzero=%d", N, diag_im_nonzero);
                    CHECK(rel < tol, "cherk prec=%d 3m=%d N=%d rel=%.3e >= %.3e", prec, use_3m, N, rel, tol);
                    free(Ar); free(Ai); free(Cr); free(Ci); free(Cr0); free(Ci0);
                }
            }
        }
        printf("  zmxp_cherk_lower 3M & 4M (FP32/FP16 >65504 + upper NaN canaries + Im(diag)==0) PASS\n");
    }
}

/* ============================================================================
 * Test 3: zgesv_mxp & zposv_mxp Size / NRHS / Precision / 3M-4M / TRTRI Sweep
 * ============================================================================ */
static void test_solver_sweep(ozaki_metal_ctx_t *ctx) {
    printf("[3/6] zgesv_mxp & zposv_mxp sweep (N=1..1536, nrhs=1..4, FP16/BF16/FP32, 3M/4M, TRTRI)...\n");

    uint64_t rng = 0xCAFEBABE12345678ULL;
    const int bf16_ok = ozaki_zmxp_bf16_supported_for_test(ctx);
    const int sizes[] = {1, 7, 33, 64, 127, 256, 512, 1024};
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const int nrhs_list[] = {1, 2, 4};
    const int precs[] = {OZAKI_ZMXP_PREC_AUTO, OZAKI_ZMXP_PREC_FP16, OZAKI_ZMXP_PREC_BF16, OZAKI_ZMXP_PREC_FP32};

    for (int si = 0; si < nsizes; ++si) {
        const int N = sizes[si];
        const int lda = N + 5;
        const int ldb = N + 7;
        const double hpl_tol = (N < 100) ? fmax(0.01, 1.5 / (double)N) : 0.01;
        for (int ri = 0; ri < 3; ++ri) {
            const int nrhs = nrhs_list[ri];
            if (N >= 512 && nrhs == 4) continue;
            if (N == 1024 && nrhs == 2) continue;

            for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)lda * (size_t)N, sizeof(ozaki_complex64_t));
                ozaki_complex64_t *A_orig = (ozaki_complex64_t *)calloc((size_t)lda * (size_t)N, sizeof(ozaki_complex64_t));
                ozaki_complex64_t *X_true = (ozaki_complex64_t *)calloc((size_t)N * (size_t)nrhs, sizeof(ozaki_complex64_t));
                ozaki_complex64_t *B_orig = (ozaki_complex64_t *)calloc((size_t)ldb * (size_t)nrhs, sizeof(ozaki_complex64_t));
                ozaki_complex64_t *B_work = (ozaki_complex64_t *)calloc((size_t)ldb * (size_t)nrhs, sizeof(ozaki_complex64_t));
                CHECK(A && A_orig && X_true && B_orig && B_work, "alloc sweep");

                if (is_chol) fill_well_cond_hpd(N, A, lda, 1.0, 1.0, &rng, 1);
                else         fill_well_cond_zlu(N, A, lda, 1.0, 1.0, &rng);
                memcpy(A_orig, A, (size_t)lda * (size_t)N * sizeof(ozaki_complex64_t));

                for (int c = 0; c < nrhs; ++c) {
                    for (int i = 0; i < N; ++i) {
                        X_true[(size_t)c * (size_t)N + (size_t)i].re = rng_uniform(&rng);
                        X_true[(size_t)c * (size_t)N + (size_t)i].im = rng_uniform(&rng);
                    }
                    for (int i = N; i < ldb; ++i) {
                        B_orig[(size_t)c * (size_t)ldb + (size_t)i].re = u64_to_f64(0x7FF80000DEAD0000ULL + (uint64_t)(c * 31 + i));
                        B_orig[(size_t)c * (size_t)ldb + (size_t)i].im = u64_to_f64(0x7FF80000BEEF0000ULL + (uint64_t)(c * 17 + i));
                    }
                }
                compute_z_rhs(N, nrhs, A, lda, is_chol, X_true, N, B_orig, ldb);

                for (int pi = 0; pi < 4; ++pi) {
                    if (N == 1024 && pi == 0) continue;
                    if (precs[pi] == OZAKI_ZMXP_PREC_BF16 && !bf16_ok && N > 128) continue;
                    for (int m34 = 0; m34 < 2; ++m34) {
                        if (m34 == 1 && (N < 256 || pi != 1)) continue; /* also test explicit 4M at N>=256 FP16 */
                        memcpy(B_work, B_orig, (size_t)ldb * (size_t)nrhs * sizeof(ozaki_complex64_t));
                        ozaki_zmxp_options_t opts;
                        ozaki_zmxp_options_init(&opts);
                        opts.stage1_prec = precs[pi];
                        opts.zgemm_mode = (m34 == 0) ? OZAKI_ZMXP_GEMM_AUTO : OZAKI_ZMXP_GEMM_4M;

                        ozaki_zmxp_info_t info;
                        const int rc = is_chol
                            ? ozaki_metal_zposv_mxp(ctx, N, nrhs, A, lda, B_work, ldb, &opts, &info)
                            : ozaki_metal_zgesv_mxp(ctx, N, nrhs, A, lda, B_work, ldb, &opts, &info);

                        CHECK(rc == 0, "%s N=%d nrhs=%d prec=%d m34=%d rc=%d",
                              is_chol ? "zposv" : "zgesv", N, nrhs, precs[pi], m34, rc);
                        CHECK(info.stage_used == 1, "%s N=%d prec=%d expected stage 1 got %d (reason=%d)",
                              is_chol ? "zposv" : "zgesv", N, precs[pi], info.stage_used, info.escalate_reason);
                        CHECK(info.final_hpl_err <= hpl_tol, "%s N=%d prec=%d hpl=%.3e",
                              is_chol ? "zposv" : "zgesv", N, precs[pi], info.final_hpl_err);
                        CHECK(memcmp(A, A_orig, (size_t)lda * (size_t)N * sizeof(ozaki_complex64_t)) == 0,
                              "%s N=%d A modified!", is_chol ? "zposv" : "zgesv", N);
                        for (int c = 0; c < nrhs; ++c) {
                            CHECK(memcmp(B_work + (size_t)c * (size_t)ldb + (size_t)N,
                                         B_orig + (size_t)c * (size_t)ldb + (size_t)N,
                                         (size_t)(ldb - N) * sizeof(ozaki_complex64_t)) == 0,
                                  "%s N=%d B padding modified!", is_chol ? "zposv" : "zgesv", N);
                        }
                        const double true_hpl = ref_z_hpl_error(N, nrhs, A_orig, lda, B_work, ldb, B_orig, ldb, is_chol);
                        CHECK(true_hpl <= hpl_tol, "%s N=%d prec=%d true_hpl=%.3e",
                              is_chol ? "zposv" : "zgesv", N, precs[pi], true_hpl);
                    }
                }

                free(A); free(A_orig); free(X_true); free(B_orig); free(B_work);
            }
        }
    }

    /* Schedule A+ single-CB TRTRI=0 vs TRTRI=1 at N=1536, nb=256 (LU & HPD Cholesky) */
    {
        const int Nt = 1536;
        for (int is_chol = 0; is_chol <= 1; ++is_chol) {
            ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)Nt * (size_t)Nt * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)Nt * (size_t)Nt * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)Nt * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)Nt * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)Nt * sizeof(ozaki_complex64_t));
            if (is_chol) fill_well_cond_hpd(Nt, A, Nt, 1.0, 1.0, &rng, 1);
            else         fill_well_cond_zlu(Nt, A, Nt, 1.0, 1.0, &rng);
            memcpy(A_orig, A, (size_t)Nt * (size_t)Nt * sizeof(ozaki_complex64_t));
            for (int i = 0; i < Nt; ++i) {
                X_true[i].re = rng_uniform(&rng);
                X_true[i].im = rng_uniform(&rng);
            }
            compute_z_rhs(Nt, 1, A, Nt, is_chol, X_true, Nt, B_orig, Nt);

            const int t_precs[] = {OZAKI_ZMXP_PREC_FP16, OZAKI_ZMXP_PREC_BF16, OZAKI_ZMXP_PREC_FP32};
            const char *t_names[] = {"FP16", "BF16", "FP32"};
            for (int tr = 0; tr <= 1; ++tr) {
                setenv("OZAKI_ZMXP_TRTRI", tr ? "1" : "0", 1);
                for (int pi = 0; pi < 3; ++pi) {
                    if (t_precs[pi] == OZAKI_ZMXP_PREC_BF16 && !bf16_ok) continue;
                    memcpy(B, B_orig, (size_t)Nt * sizeof(ozaki_complex64_t));
                    ozaki_zmxp_options_t opts;
                    ozaki_zmxp_options_init(&opts);
                    opts.nb = 256;
                    opts.stage1_prec = t_precs[pi];
                    ozaki_zmxp_info_t info;
                    const int rc = is_chol
                        ? ozaki_metal_zposv_mxp(ctx, Nt, 1, A, Nt, B, Nt, &opts, &info)
                        : ozaki_metal_zgesv_mxp(ctx, Nt, 1, A, Nt, B, Nt, &opts, &info);
                    const double thpl = ref_z_hpl_error(Nt, 1, A_orig, Nt, B, Nt, B_orig, Nt, is_chol);
                    CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                          "N=1536 %s TRTRI=%d %s rc=%d stage=%d hpl=%.3e",
                          is_chol ? "Chol" : "LU", tr, t_names[pi], rc, info.stage_used, thpl);
                    CHECK(memcmp(A, A_orig, (size_t)Nt * (size_t)Nt * sizeof(ozaki_complex64_t)) == 0,
                          "N=1536 %s TRTRI=%d A untouched", is_chol ? "Chol" : "LU", tr);
                    printf("  N=1536 %s TRTRI=%d %s: total=%.2fms (fac=%.2f kry=%.2f 3m=%d 4m=%d) it=%d hpl=%.2e (PASS)\n",
                           is_chol ? "Chol" : "LU  ", tr, t_names[pi], info.total_ms,
                           info.stage1_factor_ms, info.stage1_krylov_ms,
                           info.gpu_3m_calls, info.gpu_4m_calls, info.krylov_iters, thpl);
                }
            }
            unsetenv("OZAKI_ZMXP_TRTRI");
            free(A); free(A_orig); free(X_true); free(B_orig); free(B);
        }
    }

    /* 2-Byte Resident Planar (FP16 & BF16) + Exact FP32 diag_f32 Overlay Tests (N=256, 512, 1536) */
    {
        const int r16_sizes[] = {256, 512, 1536};
        const int r16_precs[] = {OZAKI_ZMXP_PREC_FP16, OZAKI_ZMXP_PREC_BF16};
        const char *r16_envs[] = {"f16", "bf16"};
        const char *r16_names[] = {"r16-FP16", "r16-BF16"};
        for (int si = 0; si < 3; ++si) {
            const int Nr = r16_sizes[si];
            const int nrhs = (Nr == 256) ? 2 : 1;
            for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)Nr * (size_t)Nr * sizeof(ozaki_complex64_t));
                ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)Nr * (size_t)Nr * sizeof(ozaki_complex64_t));
                ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)Nr * (size_t)nrhs * sizeof(ozaki_complex64_t));
                ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)Nr * (size_t)nrhs * sizeof(ozaki_complex64_t));
                ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)Nr * (size_t)nrhs * sizeof(ozaki_complex64_t));
                CHECK(A && A_orig && X_true && B_orig && B, "r16 alloc N=%d", Nr);
                if (is_chol) fill_well_cond_hpd(Nr, A, Nr, 1.0, 1.0, &rng, 1);
                else         fill_well_cond_zlu(Nr, A, Nr, 1.0, 1.0, &rng);
                memcpy(A_orig, A, (size_t)Nr * (size_t)Nr * sizeof(ozaki_complex64_t));
                for (int i = 0; i < Nr * nrhs; ++i) {
                    X_true[i].re = rng_uniform(&rng);
                    X_true[i].im = rng_uniform(&rng);
                }
                compute_z_rhs(Nr, nrhs, A, Nr, is_chol, X_true, Nr, B_orig, Nr);

                for (int pi = 0; pi < 2; ++pi) {
                    if (r16_precs[pi] == OZAKI_ZMXP_PREC_BF16 && !bf16_ok) continue;
                    setenv("OZAKI_ZMXP_RESIDENT", r16_envs[pi], 1);
                    const int max_tr = (Nr == 1536) ? 1 : 0;
                    for (int tr = 0; tr <= max_tr; ++tr) {
                        setenv("OZAKI_ZMXP_TRTRI", tr ? "1" : "0", 1);
                        for (int m34 = 0; m34 < (Nr == 512 ? 2 : 1); ++m34) {
                            memcpy(B, B_orig, (size_t)Nr * (size_t)nrhs * sizeof(ozaki_complex64_t));
                            ozaki_zmxp_options_t opts;
                            ozaki_zmxp_options_init(&opts);
                            opts.stage1_prec = r16_precs[pi];
                            opts.zgemm_mode = (m34 == 0) ? OZAKI_ZMXP_GEMM_AUTO : OZAKI_ZMXP_GEMM_4M;
                            if (Nr == 1536) opts.nb = 256;
                            ozaki_zmxp_info_t info;
                            const int rc = is_chol
                                ? ozaki_metal_zposv_mxp(ctx, Nr, nrhs, A, Nr, B, Nr, &opts, &info)
                                : ozaki_metal_zgesv_mxp(ctx, Nr, nrhs, A, Nr, B, Nr, &opts, &info);
                            const double thpl = ref_z_hpl_error(Nr, nrhs, A_orig, Nr, B, Nr, B_orig, Nr, is_chol);
                            CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                                  "2B %s N=%d %s TRTRI=%d m34=%d rc=%d st=%d hpl=%.3e",
                                  is_chol ? "Chol" : "LU", Nr, r16_names[pi], tr, m34, rc, info.stage_used, thpl);
                            CHECK(memcmp(A, A_orig, (size_t)Nr * (size_t)Nr * sizeof(ozaki_complex64_t)) == 0,
                                  "2B %s N=%d A untouched", is_chol ? "Chol" : "LU", Nr);
                            if (Nr == 1536 && m34 == 0) {
                                printf("  N=1536 %s TRTRI=%d %s: total=%.2fms (fac=%.2f kry=%.2f 3m=%d 4m=%d) it=%d hpl=%.2e (PASS)\n",
                                       is_chol ? "Chol" : "LU  ", tr, r16_names[pi], info.total_ms,
                                       info.stage1_factor_ms, info.stage1_krylov_ms,
                                       info.gpu_3m_calls, info.gpu_4m_calls, info.krylov_iters, thpl);
                            }
                        }
                    }
                    unsetenv("OZAKI_ZMXP_TRTRI");
                    unsetenv("OZAKI_ZMXP_RESIDENT");
                }
                free(A); free(A_orig); free(X_true); free(B_orig); free(B);
            }
        }
        printf("  2-Byte Resident Planar (r16-FP16 & r16-BF16, N=256/512/1536, TRTRI=0/1, 3M/4M, diag_f32) PASS\n");
    }
    printf("  Sweep N=1..1536 (LU + Chol, nrhs=1..4, 3M/4M, TRTRI=0/1, NaN canaries) PASS\n");
}

/* ============================================================================
 * Test 4: Complex Three-Stage Escalation Ladder Stress
 * ============================================================================ */
static void test_complex_escalation_ladder(ozaki_metal_ctx_t *ctx, int stress_n) {
    printf("[4/6] Complex Escalation Ladder Stress (base N=%d)...\n", stress_n);
    uint64_t rng = 0x55AA55AA13572468ULL;

    /* Rung A: Well-conditioned complex unitary (kappa = 1e2) -> Stage 1 */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = stress_n;
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        build_complex_kappa_matrix(N, A, N, 1e2, is_chol, 0, 0xA001ULL + (uint64_t)is_chol);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) { X_true[i].re = rng_uniform(&rng); X_true[i].im = rng_uniform(&rng); }
        compute_z_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));

        ozaki_zmxp_options_t opts;
        ozaki_zmxp_options_init(&opts);
        ozaki_zmxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_z_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);
        CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
              "Rung A (%s kappa=1e2): rc=%d stage=%d hpl=%.3e", is_chol ? "Chol" : "LU", rc, info.stage_used, thpl);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Rung A A untouched");
        printf("  Rung A (%s kappa=1e2):   stage=%d it=%d 3m=%d hpl=%.2e time=%.2fms (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.krylov_iters, info.gpu_3m_calls, thpl, info.total_ms);
        free(A); free(A_orig); free(X_true); free(B); free(B_orig);
    }

    /* Rung B: Uniform Extreme Scale (exp_1e+150 & exp_1e-150) -> Stage 1 pow2 scaling! */
    const double scales[] = {1.0e150, 1.0e-150};
    for (int si = 0; si < 2; ++si) {
        for (int is_chol = 0; is_chol <= 1; ++is_chol) {
            const int N = (stress_n > 512) ? 512 : 256;
            ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
            if (is_chol) fill_well_cond_hpd(N, A, N, scales[si], 1.0, &rng, 1);
            else         fill_well_cond_zlu(N, A, N, scales[si], 1.0, &rng);
            memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
            for (int i = 0; i < N; ++i) {
                X_true[i].re = 0.5 + 0.5 * rng_uniform(&rng);
                X_true[i].im = 0.5 * rng_uniform(&rng);
            }
            compute_z_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
            memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));

            ozaki_zmxp_options_t opts;
            ozaki_zmxp_options_init(&opts);
            ozaki_zmxp_info_t info;
            const int rc = is_chol
                ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
                : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
            const double thpl = ref_z_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);
            double x_err = 0.0, x_norm = 0.0;
            for (int i = 0; i < N; ++i) {
                const double e = hypot(B[i].re - X_true[i].re, B[i].im - X_true[i].im);
                const double xn = hypot(X_true[i].re, X_true[i].im);
                if (e > x_err) x_err = e;
                if (xn > x_norm) x_norm = xn;
            }
            CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01 && (x_err / x_norm) < 1e-12,
                  "Rung B (%s %.0e): rc=%d stage=%d hpl=%.3e x_rel=%.3e",
                  is_chol ? "Chol" : "LU", scales[si], rc, info.stage_used, thpl, x_err / x_norm);
            CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Rung B A untouched");
            printf("  Rung B (%s %.0e):   stage=%d it=%d hpl=%.2e x_rel=%.2e (PASS)\n",
                   is_chol ? "Chol" : "LU  ", scales[si], info.stage_used, info.krylov_iters, thpl, x_err / x_norm);
            free(A); free(A_orig); free(X_true); free(B); free(B_orig);
        }
    }

    /* Rung C: Interleaved Wide Dynamic Range (wide_1e+-40) -> Stage 2! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = (stress_n > 512) ? 512 : 256;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)N * (size_t)N, sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)calloc((size_t)N * (size_t)N, sizeof(ozaki_complex64_t));
        ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));

        if (is_chol) {
            fill_well_cond_hpd(N, A, N, 1.0, 1.0, &rng, 0);
            for (int j = 0; j < N; ++j) {
                const double dj = (j & 1) ? 1.0e-20 : 1.0e+20;
                for (int i = j; i < N; ++i) {
                    const double di = (i & 1) ? 1.0e-20 : 1.0e+20;
                    A[(size_t)j * (size_t)N + (size_t)i].re *= (di * dj);
                    A[(size_t)j * (size_t)N + (size_t)i].im *= (di * dj);
                }
                for (int i = 0; i < j; ++i) {
                    A[(size_t)j * (size_t)N + (size_t)i].re = u64_to_f64(0x7FF8000000002000ULL + (uint64_t)(i * 19 + j));
                    A[(size_t)j * (size_t)N + (size_t)i].im = u64_to_f64(0x7FF8000000003000ULL + (uint64_t)(i * 23 + j));
                }
            }
            for (int i = 0; i < N; ++i) {
                const double s = (i & 1) ? 1.0e+20 : 1.0e-20;
                X_true[i].re = s * (1.0 + 0.25 * rng_uniform(&rng));
                X_true[i].im = s * (0.25 * rng_uniform(&rng));
            }
        } else {
            fill_well_cond_zlu(N, A, N, 1.0, 1.0, &rng);
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i) {
                    const double ri = (i & 1) ? 1.0e-40 : 1.0e+40;
                    A[(size_t)j * (size_t)N + (size_t)i].re *= ri;
                    A[(size_t)j * (size_t)N + (size_t)i].im *= ri;
                }
            for (int i = 0; i < N; ++i) {
                X_true[i].re = 1.0 + 0.25 * rng_uniform(&rng);
                X_true[i].im = 0.25 * rng_uniform(&rng);
            }
        }
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        compute_z_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));

        ozaki_zmxp_options_t opts;
        ozaki_zmxp_options_init(&opts);
        opts.solver_opts.nb = 64;
        opts.solver_opts.gpu_min_trailing = 64;
        ozaki_zmxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_z_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);

        double e_hi = 0.0, n_hi = 0.0, e_lo = 0.0, n_lo = 0.0;
        for (int i = 0; i < N; ++i) {
            const double err = hypot(B[i].re - X_true[i].re, B[i].im - X_true[i].im);
            const double val = hypot(X_true[i].re, X_true[i].im);
            if (i & 1) { if (err > e_lo) e_lo = err; if (val > n_lo) n_lo = val; }
            else       { if (err > e_hi) e_hi = err; if (val > n_hi) n_hi = val; }
        }
        CHECK(rc == 0 && info.stage_used == 2 && info.escalate_reason == OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT &&
              info.stage1_prec_used == 0 && info.escalated_1_to_2 == 1 && info.escalated_2_to_3 == 0,
              "Rung C (%s 1e+-40): rc=%d stage=%d reason=%d 1->2=%d 2->3=%d",
              is_chol ? "Chol" : "LU", rc, info.stage_used, info.escalate_reason,
              info.escalated_1_to_2, info.escalated_2_to_3);
        CHECK(thpl <= 0.01 && (e_hi / n_hi) <= 1e-10 && (e_lo / n_lo) <= 1e-10,
              "Rung C (%s) hpl=%.3e e_hi=%.3e e_lo=%.3e", is_chol ? "Chol" : "LU", thpl, e_hi / n_hi, e_lo / n_lo);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Rung C A untouched");
        printf("  Rung C (%s 1e+-40):  stage=%d reason=%d hpl=%.2e e_hi=%.2e e_lo=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.escalate_reason, thpl, e_hi / n_hi, e_lo / n_lo);
        free(A); free(A_orig); free(X_true); free(B); free(B_orig);
    }

    /* Rung D: Medium Ill-Conditioned (kappa = 1e7, FP16 Stage 1) -> early Krylov abort -> Stage 2! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = (stress_n > 512) ? 512 : 384;
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        build_complex_kappa_matrix(N, A, N, 1.0e7, is_chol, 0, 0xD001ULL + (uint64_t)is_chol);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) { B_orig[i].re = rng_uniform(&rng); B_orig[i].im = rng_uniform(&rng); }
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));

        ozaki_zmxp_options_t opts;
        ozaki_zmxp_options_init(&opts);
        opts.stage1_prec = OZAKI_ZMXP_PREC_FP16;
        opts.nb = 64;
        opts.solver_opts.nb = 64;
        opts.solver_opts.gpu_min_trailing = 64;
        ozaki_zmxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_z_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);

        CHECK(rc == 0 && info.stage_used >= 2 && info.escalated_1_to_2 == 1 && thpl <= 0.01,
              "Rung D (%s kappa=1e7): rc=%d stage=%d 1->2=%d reason=%d hpl=%.3e",
              is_chol ? "Chol" : "LU", rc, info.stage_used, info.escalated_1_to_2, info.escalate_reason, thpl);
        if (info.escalate_reason == OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED) {
            CHECK(info.krylov_iters <= 12, "Rung D (%s) expected early Krylov abort <=12 got %d",
                  is_chol ? "Chol" : "LU", info.krylov_iters);
        }
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Rung D A untouched");
        printf("  Rung D (%s kappa=1e7):  stage=%d 1->2=%d 2->3=%d reason=%d it=%d hpl=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.escalated_1_to_2,
               info.escalated_2_to_3, info.escalate_reason, info.krylov_iters, thpl);
        free(A); free(A_orig); free(B); free(B_orig);
    }

    /* Rung E: Extreme Ill-Conditioned (bimodal kappa = 1e12) -> Stage 1 -> Stage 2 -> Stage 3 (s=18)! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = (stress_n > 512) ? 512 : 384;
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        build_complex_kappa_matrix(N, A, N, 1.0e12, is_chol, 1, 0xE001ULL + (uint64_t)is_chol);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) { B_orig[i].re = rng_uniform(&rng); B_orig[i].im = rng_uniform(&rng); }
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));

        ozaki_zmxp_options_t opts;
        ozaki_zmxp_options_init(&opts);
        opts.stage1_prec = OZAKI_ZMXP_PREC_FP16;
        opts.nb = 64;
        opts.solver_opts.nb = 64;
        opts.solver_opts.gpu_min_trailing = 64;
        ozaki_zmxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_z_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);

        CHECK(rc == 0 && info.stage_used == 3 && info.escalated_1_to_2 == 1 && info.escalated_2_to_3 == 1 && thpl <= 0.01,
              "Rung E (%s kappa=1e12): rc=%d stage=%d 1->2=%d 2->3=%d hpl=%.3e",
              is_chol ? "Chol" : "LU", rc, info.stage_used, info.escalated_1_to_2, info.escalated_2_to_3, thpl);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Rung E A untouched");
        printf("  Rung E (%s kappa=1e12): stage=%d 1->2=%d 2->3=%d reason=%d hpl=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.escalated_1_to_2,
               info.escalated_2_to_3, info.escalate_reason, thpl);
        free(A); free(A_orig); free(B); free(B_orig);
    }

    /* Rung F: Re >> Im Imbalance (im_scale = 1e-6) -> Stage 1 auto-guards to 4M! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = 512;
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        if (is_chol) fill_well_cond_hpd(N, A, N, 1.0, 1.0e-6, &rng, 1);
        else         fill_well_cond_zlu(N, A, N, 1.0, 1.0e-6, &rng);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) { X_true[i].re = rng_uniform(&rng); X_true[i].im = rng_uniform(&rng); }
        compute_z_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));

        ozaki_zmxp_options_t opts;
        ozaki_zmxp_options_init(&opts);
        ozaki_zmxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_z_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);
        CHECK(rc == 0 && info.stage_used == 1 && info.gpu_4m_calls > 0 && thpl <= 0.01,
              "Rung F (%s Re>>Im): rc=%d stage=%d 4m=%d hpl=%.3e",
              is_chol ? "Chol" : "LU", rc, info.stage_used, info.gpu_4m_calls, thpl);
        printf("  Rung F (%s Re>>Im):    stage=%d 3m=%d 4m=%d it=%d hpl=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.gpu_3m_calls, info.gpu_4m_calls, info.krylov_iters, thpl);
        free(A); free(A_orig); free(X_true); free(B); free(B_orig);
    }
}

/* ============================================================================
 * Test 5: Exact LAPACK Singular, Non-HPD, Non-Real Diag, NaN/Inf & Env Knobs
 * ============================================================================ */
static void test_singular_nonhpd_and_modes(ozaki_metal_ctx_t *ctx) {
    printf("[5/6] Singular LU, non-HPD (neg/non-real/NaN diag), NaN/Inf & env knobs...\n");
    uint64_t rng = 0x777788889999AAAAULL;
    const int N = 128;

    /* 1. True singular complex LU (zero col 17 -> info == 18) */
    {
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        fill_well_cond_zlu(N, A, N, 1.0, 1.0, &rng);
        for (int i = 0; i < N; ++i) A[(size_t)17 * (size_t)N + (size_t)i] = (ozaki_complex64_t){0.0, 0.0};
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) B[i] = (ozaki_complex64_t){1.0, 0.5};

        ozaki_zmxp_info_t info;
        const int rc = ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 18, "singular LU expected info==18 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "singular LU A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 2. Non-HPD negative diagonal at index 19 -> info == 20 */
    {
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        fill_well_cond_hpd(N, A, N, 1.0, 1.0, &rng, 1);
        A[(size_t)19 * (size_t)N + (size_t)19] = (ozaki_complex64_t){-5.0, 0.0};
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) B[i] = (ozaki_complex64_t){1.0, 0.0};

        ozaki_zmxp_info_t info;
        const int rc = ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 20, "non-HPD neg diag expected info==20 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "non-HPD A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 3. Non-HPD non-real diagonal Im(A[9,9]) = 0.25 -> info == 10 */
    {
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        fill_well_cond_hpd(N, A, N, 1.0, 1.0, &rng, 1);
        A[(size_t)9 * (size_t)N + (size_t)9].im = 0.25;
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) B[i] = (ozaki_complex64_t){1.0, 0.0};

        ozaki_zmxp_info_t info;
        const int rc = ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 10, "non-real diag HPD expected info==10 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "non-real diag A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 4. NaN diagonal at index 5 in Cholesky -> info == 6 */
    {
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        fill_well_cond_hpd(N, A, N, 1.0, 1.0, &rng, 1);
        A[(size_t)5 * (size_t)N + (size_t)5] = (ozaki_complex64_t){NAN, 0.0};
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) B[i] = (ozaki_complex64_t){1.0, 0.0};

        ozaki_zmxp_info_t info;
        const int rc = ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 6, "NaN-diag Chol expected info==6 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "NaN-diag A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 5. NaN/Inf in LU -> Metal pre-write rejection (rc == -1), A & B untouched! */
    {
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *A_orig = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        fill_well_cond_zlu(N, A, N, 1.0, 1.0, &rng);
        A[(size_t)3 * (size_t)N + (size_t)7].im = INFINITY;
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        for (int i = 0; i < N; ++i) B[i] = (ozaki_complex64_t){1.0 + i, -0.5};
        memcpy(B_orig, B, (size_t)N * sizeof(ozaki_complex64_t));

        ozaki_zmxp_info_t info;
        const int rc = ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == -1, "Inf LU expected rc==-1 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Inf LU A untouched");
        CHECK(memcmp(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t)) == 0, "Inf LU B untouched");
        free(A); free(A_orig); free(B); free(B_orig);
    }

    /* 6. Forced Stage 2/3 & Env Knobs (OZAKI_ZMXP_PREC, OZAKI_ZMXP_3M) */
    {
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *X_true = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
        fill_well_cond_zlu(N, A, N, 1.0, 1.0, &rng);
        for (int i = 0; i < N; ++i) { X_true[i].re = rng_uniform(&rng); X_true[i].im = rng_uniform(&rng); }
        compute_z_rhs(N, 1, A, N, 0, X_true, N, B_orig, N);

        ozaki_zmxp_options_t opts;
        ozaki_zmxp_info_t info;

        ozaki_zmxp_options_init(&opts);
        opts.stage1_prec = OZAKI_ZMXP_PREC_STAGE2_ONLY;
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
        CHECK(ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 2 && info.stage1_prec_used == 0 &&
              info.escalate_reason == OZAKI_ZMXP_ESCALATE_FORCED && info.final_hpl_err <= 0.01,
              "STAGE2_ONLY mode");

        ozaki_zmxp_options_init(&opts);
        opts.stage1_prec = OZAKI_ZMXP_PREC_STAGE3_ONLY;
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
        CHECK(ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 3 && info.stage1_prec_used == 0 &&
              info.escalate_reason == OZAKI_ZMXP_ESCALATE_FORCED && info.final_hpl_err <= 0.01,
              "STAGE3_ONLY mode");

        setenv("OZAKI_ZMXP_PREC", "fp32", 1);
        setenv("OZAKI_ZMXP_3M", "0", 1);
        ozaki_zmxp_options_init(&opts);
        memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
        CHECK(ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 1 && info.stage1_prec_used == OZAKI_ZMXP_PREC_FP32 &&
              info.gpu_3m_calls == 0 && info.final_hpl_err <= 0.01,
              "OZAKI_ZMXP_PREC=fp32 + 3M=0 env override");
        unsetenv("OZAKI_ZMXP_PREC");
        unsetenv("OZAKI_ZMXP_3M");

        /* Opt-in Future-Ready FP8 E4M3 Path (Metal 4.1 / M5+ / future M6/M7) */
        const int fp8_ok = ozaki_zmxp_fp8_supported_for_test(ctx);
        if (fp8_ok == 1) {
            setenv("OZAKI_ZMXP_PREC", "fp8", 1);
            ozaki_zmxp_options_init(&opts);
            memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
            CHECK(ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
                  info.stage_used == 1 && info.stage1_prec_used == OZAKI_ZMXP_PREC_FP8 &&
                  info.final_hpl_err <= 0.01,
                  "OZAKI_ZMXP_PREC=fp8 LU N=%d st=%d prec=%d hpl=%.3e",
                  N, info.stage_used, info.stage1_prec_used, info.final_hpl_err);

            /* Also verify HPD Cholesky under FP8 E4M3 */
            ozaki_complex64_t *Ah = (ozaki_complex64_t *)malloc((size_t)N * (size_t)N * sizeof(ozaki_complex64_t));
            ozaki_complex64_t *Bh = (ozaki_complex64_t *)malloc((size_t)N * sizeof(ozaki_complex64_t));
            CHECK(Ah && Bh, "fp8 hpd alloc");
            fill_well_cond_hpd(N, Ah, N, 1.0, 1.0, &rng, 0);
            memcpy(Bh, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
            CHECK(ozaki_metal_zposv_mxp(ctx, N, 1, Ah, N, Bh, N, &opts, &info) == 0 &&
                  info.stage_used == 1 && info.stage1_prec_used == OZAKI_ZMXP_PREC_FP8 &&
                  info.final_hpl_err <= 0.01,
                  "OZAKI_ZMXP_PREC=fp8 Chol N=%d st=%d prec=%d hpl=%.3e",
                  N, info.stage_used, info.stage1_prec_used, info.final_hpl_err);
            printf("  Opt-in Metal 4.1 FP8 E4M3 LU & HPD Cholesky (N=%d, HPL=%.2e) PASS\n",
                   N, info.final_hpl_err);
            free(Ah); free(Bh);
            unsetenv("OZAKI_ZMXP_PREC");
        } else {
            /* Graceful fallback to FP16 on devices without Metal 4.1 FP8 matmul2d */
            ozaki_zmxp_options_init(&opts);
            opts.stage1_prec = OZAKI_ZMXP_PREC_FP8;
            memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
            CHECK(ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
                  info.stage_used == 1 && info.stage1_prec_used == OZAKI_ZMXP_PREC_FP16 &&
                  info.final_hpl_err <= 0.01,
                  "FP8 unsupported graceful fallback to FP16");
            printf("  Opt-in Metal 4.1 FP8 E4M3 supported=0 (cleanly skipped + graceful FP16 fallback PASS)\n");
        }

        free(A); free(X_true); free(B_orig); free(B);
    }
    printf("  Singular LU, non-HPD, non-real/NaN diag, Inf pre-write & env knobs PASS\n");
}

/* ============================================================================
 * Benchmark Helper (Local M2 N=1024 Sanity & --bench-m5 N=8192/16384 Mode)
 * ============================================================================ */
static void run_complex_bench(ozaki_metal_ctx_t *ctx, int N, int include_stage23,
                              int runs, int op_filter, int mode_filter) {
    const size_t n = (size_t)N;
    if (N <= 0 || n > (SIZE_MAX / sizeof(ozaki_complex64_t)) / n) {
        CHECK(0, "bench matrix size overflows N=%d", N);
        return;
    }
    printf("=== Complex ZMXP Benchmark N = %d (runs=%d) ===\n", N, runs);
    const int bf16_ok = ozaki_zmxp_bf16_supported_for_test(ctx);
    const int fp8_ok = (mode_filter == OZAKI_ZMXP_PREC_FP8) ? ozaki_zmxp_fp8_supported_for_test(ctx) : 0;
    uint64_t rng = 0x20261205FACEB00CULL ^ (uint64_t)N;

    const int modes[] = {
        OZAKI_ZMXP_PREC_AUTO, OZAKI_ZMXP_PREC_BF16, OZAKI_ZMXP_PREC_FP32,
        OZAKI_ZMXP_PREC_STAGE2_ONLY, OZAKI_ZMXP_PREC_STAGE3_ONLY, OZAKI_ZMXP_PREC_FP8
    };
    const char *names[] = {"AUTO/FP16 ", "Stage1-BF16", "Stage1-FP32", "Stage2-s10 ", "Stage3-s18 ", "Stage1-FP8 "};
    const int nmodes = (mode_filter >= 0) ? 6 : (include_stage23 ? 5 : 3);

    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        if (op_filter == 1 && is_chol) continue;
        if (op_filter == 2 && !is_chol) continue;
        ozaki_complex64_t *A = (ozaki_complex64_t *)malloc(n * n * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B_orig = (ozaki_complex64_t *)malloc(n * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *B = (ozaki_complex64_t *)malloc(n * sizeof(ozaki_complex64_t));
        if (!A || !B_orig || !B) {
            CHECK(0, "bench alloc N=%d", N);
            free(A);
            free(B_orig);
            free(B);
            return;
        }

        if (is_chol) {
            fill_well_cond_hpd(N, A, N, 1.0, 1.0, &rng, 0);
        } else {
            fill_well_cond_zlu(N, A, N, 1.0, 1.0, &rng);
        }
        for (int i = 0; i < N; ++i) {
            B_orig[i].re = rng_uniform(&rng);
            B_orig[i].im = rng_uniform(&rng);
        }

        const double flops = is_chol
            ? ((4.0 / 3.0) * (double)N * (double)N * (double)N)
            : ((8.0 / 3.0) * (double)N * (double)N * (double)N);

        for (int mi = 0; mi < nmodes; ++mi) {
            if (mode_filter >= 0 && modes[mi] != mode_filter) continue;
            if (modes[mi] == OZAKI_ZMXP_PREC_BF16 && !bf16_ok) continue;
            if (modes[mi] == OZAKI_ZMXP_PREC_FP8  && !fp8_ok)  continue;

            /* Warmup for large benchmarks */
            if (runs > 1) {
                memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
                ozaki_zmxp_options_t wopt;
                ozaki_zmxp_options_init(&wopt);
                wopt.stage1_prec = modes[mi];
                ozaki_zmxp_info_t winfo;
                if (is_chol) (void)ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &wopt, &winfo);
                else         (void)ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &wopt, &winfo);
            }

            double best_ms = INFINITY;
            ozaki_zmxp_info_t best_info;
            memset(&best_info, 0, sizeof(best_info));

            for (int r = 0; r < runs; ++r) {
                memcpy(B, B_orig, (size_t)N * sizeof(ozaki_complex64_t));
                ozaki_zmxp_options_t opts;
                ozaki_zmxp_options_init(&opts);
                opts.stage1_prec = modes[mi];
                ozaki_zmxp_info_t info;
                const int rc = is_chol
                    ? ozaki_metal_zposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
                    : ozaki_metal_zgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
                const int valid = rc == 0 && isfinite(info.total_ms) && info.total_ms > 0.0 &&
                                  info.final_hpl_err >= 0.0 && info.final_hpl_err <= 0.01;
                CHECK(valid, "bench N=%d %s %s rc=%d hpl=%.3e time=%.3f ms",
                      N, is_chol ? "Chol" : "LU", names[mi], rc, info.final_hpl_err, info.total_ms);
                if (valid && info.total_ms < best_ms) {
                    best_ms = info.total_ms;
                    best_info = info;
                }
            }
            if (!isfinite(best_ms)) continue;
            const double tflops = flops / (best_ms * 1e9);
            printf("  %s N=%5d %s: %7.2f ms (%6.3f TF) | st=%d fac=%6.2f kry=%5.2f(it=%d) "
                   "gpu=%6.2f pan=%5.2f trsm=%5.2f swp=%4.2f ovlp=%5.2f 3m=%d 4m=%d hpl=%.2e\n",
                   is_chol ? "ZPOSV" : "ZGESV", N, names[mi],
                   best_ms, tflops, best_info.stage_used,
                   best_info.stage1_factor_ms, best_info.stage1_krylov_ms, best_info.krylov_iters,
                   best_info.gpu_trailing_ms, best_info.cpu_panel_ms, best_info.cpu_trsm_ms,
                   best_info.cpu_swap_ms, best_info.lookahead_overlap_ms,
                   best_info.gpu_3m_calls, best_info.gpu_4m_calls, best_info.final_hpl_err);
            fflush(stdout);
        }

        ozaki_zmxp_trim_workspace(ctx);
        free(A); free(B_orig); free(B);
    }
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--thread-discipline-only") == 0) {
        test_zmxp_thread_discipline();
        return g_failures != 0;
    }
    int bench_m5 = 0;
    int bench_n = 0;
    int bench_runs = 3;
    int stress_n = 512;
    int bench_only = 0;
    int op_filter = 0;    /* 0=all, 1=lu, 2=chol */
    int mode_filter = -1; /* -1=default list, else ozaki_zmxp_stage1_prec_t */
    const int krylov_workspace_only = argc == 2 && strcmp(argv[1], "--krylov-workspace-only") == 0;
    const int trtri_budget_only = argc == 2 && strcmp(argv[1], "--trtri-budget-only") == 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-m5") == 0) {
            bench_m5 = 1;
            bench_only = 1;
        } else if (strcmp(argv[i], "--stress-2048") == 0) {
            stress_n = 2048;
        } else if (strcmp(argv[i], "--bench-n") == 0 && i + 1 < argc) {
            bench_n = atoi(argv[++i]);
            bench_only = 1;
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            bench_runs = atoi(argv[++i]);
            if (bench_runs < 1) bench_runs = 1;
        } else if (strcmp(argv[i], "--op") == 0 && i + 1 < argc) {
            const char *op = argv[++i];
            if (strcmp(op, "lu") == 0) op_filter = 1;
            else if (strcmp(op, "chol") == 0) op_filter = 2;
            else op_filter = 0;
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "auto") == 0 || strcmp(m, "fp16") == 0) mode_filter = OZAKI_ZMXP_PREC_AUTO;
            else if (strcmp(m, "bf16") == 0) mode_filter = OZAKI_ZMXP_PREC_BF16;
            else if (strcmp(m, "fp32") == 0) mode_filter = OZAKI_ZMXP_PREC_FP32;
            else if (strcmp(m, "fp8") == 0)  mode_filter = OZAKI_ZMXP_PREC_FP8;
            else if (strcmp(m, "s2") == 0) mode_filter = OZAKI_ZMXP_PREC_STAGE2_ONLY;
            else if (strcmp(m, "s3") == 0) mode_filter = OZAKI_ZMXP_PREC_STAGE3_ONLY;
            else mode_filter = -1;
        }
    }

    char err_buf[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err_buf, sizeof(err_buf));
    if (!ctx) {
        fprintf(stderr, "FAIL: ozaki_metal_create() returned NULL: %s\n", err_buf);
        return 1;
    }

    if (krylov_workspace_only) {
        test_krylov_workspace(ctx);
    } else if (trtri_budget_only) {
        test_trtri_budget(ctx);
    } else if (bench_m5) {
        run_complex_bench(ctx, 8192, 0, bench_runs, op_filter, mode_filter);
        run_complex_bench(ctx, 16384, 1, bench_runs, op_filter, mode_filter);
    } else if (bench_n > 0) {
        run_complex_bench(ctx, bench_n, 0, bench_runs, op_filter, mode_filter);
    } else {
        printf("=== Phase 8 Apple Silicon Complex Three-Stage Rocket (ZMXP) Suite ===\n");
        test_zmxp_thread_discipline();
        test_api_contracts(ctx);
        test_direct_metal_kernels(ctx);
        test_solver_sweep(ctx);
        test_krylov_workspace(ctx);
        test_trtri_budget(ctx);
        test_complex_escalation_ladder(ctx, stress_n);
        test_singular_nonhpd_and_modes(ctx);
        printf("[6/6] Local N=1024 timing & lookahead telemetry check...\n");
        run_complex_bench(ctx, 1024, 1, 1, 0, -1);
    }

    ozaki_zmxp_trim_workspace(ctx);
    ozaki_metal_destroy(ctx);

    if (g_failures == 0) {
        const char *const suite = krylov_workspace_only ? "KRYLOV/WORKSPACE CHECKS"
                               : trtri_budget_only ? "TRTRI BUDGET CHECKS"
                               : bench_only ? "BENCHMARKS" : "TESTS";
        printf("=== ALL PHASE 8 ZMXP %s PASSED (0 failures) ===\n", suite);
        return 0;
    }
    fprintf(stderr, "=== PHASE 8 ZMXP FAILED (%d failures) ===\n", g_failures);
    return 1;
}
