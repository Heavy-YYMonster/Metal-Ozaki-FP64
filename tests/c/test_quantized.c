#include "ozaki.h"
#include "oracle/ozaki_oracle.h"
#include "ozaki_metal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int m, n, k, s;
    ozaki_scale_mode_t scale;
    ozaki_dist_kind_t dist;
    double param;
} Case;

/* Check the actual quantized result independently of the error against
 * unquantized MPFR. Exercise both host and device preprocessing. */
static int check(ozaki_metal_ctx_t *ctx, const Case *c, int seed) {
    const int m = c->m, n = c->n, k = c->k;
    const size_t bytes = (size_t)m * n * sizeof(double);
    double *a = malloc((size_t)m * k * sizeof(double));
    double *b = malloc((size_t)k * n * sizeof(double));
    double *got = malloc(bytes), *ref = malloc(bytes), *truth = malloc(bytes);
    const int limit = ozaki_metal_max_safe_k_block(ctx);
    int success = 0;
    if (!a || !b || !got || !ref || !truth || (limit != 1024 && limit != 65536)) goto done;
    if (c->dist == OZAKI_DIST_CANCEL) {
        ozaki_generate_cancel_pair(m, n, k, c->param, 800 + seed, a, b);
    } else {
        ozaki_generate_matrix(m, k, c->dist, c->param, 500 + seed, a);
        ozaki_generate_matrix(k, n, c->dist, c->param, 600 + seed, b);
    }
    if (ozaki_dgemm_ref(m, n, k, a, b, ref, c->s, c->scale, OZAKI_CRT_EXACT_INT,
                        OZAKI_ENCODE_U32_BITOPS, 1024, NULL)) goto done;
    if (ozaki_has_mpfr() && ozaki_dgemm_mpfr(m, n, k, a, b, truth, 512)) goto done;
    for (int gpu = 0; gpu < 2; ++gpu) {
        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.s = c->s;
        opt.scale_mode = c->scale;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.k_block_size = 65536;
        opt.scale_backend = opt.encode_backend = gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        ozaki_metal_gemm_info_t info = {0};
        for (int i = 0; i < m * n; ++i) got[i] = NAN;
        if (ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   m, n, k, 1, a, k, b, n, -0.0, got, n, &opt, &info) ||
            info.actual_backend != OZAKI_BACKEND_METAL || info.actual_s != c->s ||
            info.profile.k_block_count != 1 + (k - 1) / limit || memcmp(ref, got, bytes)) goto done;
        if (ozaki_has_mpfr()) {
            ozaki_metrics_t metrics;
            ozaki_compute_metrics(m, n, k, a, b, got, truth, &metrics);
            if (!(metrics.err_elem <= 1e-15)) goto done;
        }
    }
    success = 1;
done:
    if (!success) fprintf(stderr, "GEMM parity failed at %dx%dx%d s=%d\n", m, n, k, c->s);
    free(a);
    free(b);
    free(got);
    free(ref);
    free(truth);
    return success;
}

int main(void) {
    const Case cases[] = {
        {37, 53, 71, 16, OZAKI_SCALE_FAST, OZAKI_DIST_UNIFORM, 0},
        {37, 53, 71, 16, OZAKI_SCALE_ACCU, OZAKI_DIST_PHI, 0.5},
        {64, 64, 64, 14, OZAKI_SCALE_FAST, OZAKI_DIST_PHI, 0.5},
        {128, 96, 113, 20, OZAKI_SCALE_ACCU, OZAKI_DIST_PHI, 2},
        {64, 64, 64, 24, OZAKI_SCALE_ACCU, OZAKI_DIST_CANCEL, 1e-12},
        {32, 32, 1025, 16, OZAKI_SCALE_FAST, OZAKI_DIST_PHI, 0.5},
        {32, 32, 4096, 16, OZAKI_SCALE_FAST, OZAKI_DIST_PHI, 0.5},
    };
    char error[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, error, sizeof(error));
    if (!ctx) {
        fprintf(stderr, "Metal context failed: %s\n", error);
        return 1;
    }
    int ok = 1;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) ok &= check(ctx, &cases[i], (int)i);
    ozaki_metal_destroy(ctx);
    if (ok) printf("GEMM quantized parity passed (0 bit diffs, mpfr=%d)\n", ozaki_has_mpfr());
    return !ok;
}
