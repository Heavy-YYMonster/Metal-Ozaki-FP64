/*
 * Metal-Ozaki-FP64 C11 + Metal Quickstart Example
 *
 * Demonstrates:
 *   - ozaki_version()
 *   - ozaki_metal_create() / ozaki_metal_device_name() / ozaki_metal_max_safe_k_block()
 *   - ozaki_metal_dgemm_blas() at true-FP64 s=16 (with portable C11 fallback if Metal is absent)
 *   - ozaki_metal_trim_workspace() / ozaki_metal_destroy()
 *
 * Build & run from the repository root (after `make build`):
 *   clang -std=c11 -O3 -I csrc/include examples/quickstart_c.c -L build -lmetal_ozaki -lmetal_ozaki_core -Wl,-rpath,$PWD/build -o build/quickstart_c && ./build/quickstart_c
 */

#include "ozaki.h"
#include "ozaki_metal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *backend_label(int backend) {
    switch (backend) {
        case OZAKI_BACKEND_METAL:        return "metal";
        case OZAKI_BACKEND_CPU_NEON:     return "cpu_neon";
        case OZAKI_BACKEND_ACCELERATE:   return "accelerate";
        case OZAKI_BACKEND_OPENBLAS:     return "openblas";
        case OZAKI_BACKEND_CPU_SME_NEON: return "sme_neon";
        default:                         return "auto";
    }
}

static uint64_t f64_to_bits(double x) {
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

int main(void) {
    const int M = 64;
    const int N = 64;
    const int K = 64;
    const size_t mn = (size_t)M * (size_t)N;
    const size_t mk = (size_t)M * (size_t)K;
    const size_t kn = (size_t)K * (size_t)N;

    printf("Metal-Ozaki-FP64 C11 core version: %s\n", ozaki_version());

    double *A = (double *)malloc(mk * sizeof(double));
    double *B = (double *)malloc(kn * sizeof(double));
    double *C = (double *)malloc(mn * sizeof(double));
    double *C_ref = (double *)malloc(mn * sizeof(double));
    if (!A || !B || !C || !C_ref) {
        fprintf(stderr, "error: host allocation failed\n");
        free(A);
        free(B);
        free(C);
        free(C_ref);
        return 1;
    }

    /* Deterministic exact dyadic inputs in [-7/16, 7/16] so dot products are exact in FP64. */
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            int v = ((i * 13 + k * 7 + 5) % 15) - 7;
            A[(size_t)i * (size_t)K + (size_t)k] = (double)v / 16.0;
        }
    }
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < N; j++) {
            int v = ((k * 11 + j * 5 + 3) % 15) - 7;
            B[(size_t)k * (size_t)N + (size_t)j] = (double)v / 16.0;
        }
    }

    const double alpha = -0.5;
    const double beta = 0.25;
    for (size_t idx = 0; idx < mn; idx++) {
        int v = ((int)(idx * 9 + 1) % 15) - 7;
        double c0 = (double)v / 8.0;
        C[idx] = c0;
        C_ref[idx] = c0;
    }

    /* Reference computation (exact on these dyadic inputs). */
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                acc += A[(size_t)i * (size_t)K + (size_t)k] *
                       B[(size_t)k * (size_t)N + (size_t)j];
            }
            size_t idx = (size_t)i * (size_t)N + (size_t)j;
            C_ref[idx] = alpha * acc + beta * C_ref[idx];
        }
    }

    int rc = 0;
    if (ozaki_metal_is_available()) {
        char err_buf[512] = {0};
        ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err_buf, sizeof(err_buf));
        if (!ctx) {
            fprintf(stderr, "error: ozaki_metal_create failed: %s\n", err_buf);
            free(A);
            free(B);
            free(C);
            free(C_ref);
            return 1;
        }

        char dev_name[256] = {0};
        ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
        int sm = 0, sn = 0, nsg = 0;
        ozaki_metal_active_tile(ctx, &sm, &sn, &nsg);
        printf(
            "Metal device: %s (tile=%dx%d, %d sg, max_safe_k_block=%d)\n",
            dev_name, sm, sn, nsg, ozaki_metal_max_safe_k_block(ctx)
        );

        ozaki_metal_gemm_options_t opts;
        ozaki_metal_gemm_options_init(&opts);
        opts.s = 16; /* True IEEE-754 FP64 operating point */
        opts.backend = OZAKI_BACKEND_METAL;

        ozaki_metal_gemm_info_t info;
        memset(&info, 0, sizeof(info));
        rc = ozaki_metal_dgemm_blas(
            ctx,
            OZAKI_ROW_MAJOR,
            OZAKI_NO_TRANS,
            OZAKI_NO_TRANS,
            M, N, K,
            alpha, A, K,
            B, N,
            beta, C, N,
            &opts,
            &info
        );

        ozaki_metal_trim_workspace(ctx);
        ozaki_metal_destroy(ctx);

        if (rc != 0) {
            fprintf(stderr, "error: ozaki_metal_dgemm_blas failed (rc=%d)\n", rc);
            free(A);
            free(B);
            free(C);
            free(C_ref);
            return 1;
        }
        printf(
            "DGEMM %dx%dx%d completed: backend=%s, s=%d, time=%.3f ms\n",
            M, N, K,
            backend_label(info.actual_backend),
            info.actual_s,
            info.profile.native_total_ms
        );
    } else {
        printf("Metal unavailable; running portable C11 ozaki_dgemm_blas_ref (s=16)...\n");
        rc = ozaki_dgemm_blas_ref(
            OZAKI_ROW_MAJOR,
            OZAKI_NO_TRANS,
            OZAKI_NO_TRANS,
            M, N, K,
            alpha, A, K,
            B, N,
            beta, C, N,
            16,
            OZAKI_SCALE_FAST,
            OZAKI_CRT_LIMB16,
            OZAKI_ENCODE_U32_BITOPS,
            0
        );
        if (rc != 0) {
            fprintf(stderr, "error: ozaki_dgemm_blas_ref failed (rc=%d)\n", rc);
            free(A);
            free(B);
            free(C);
            free(C_ref);
            return 1;
        }
    }

    double max_abs_err = 0.0;
    size_t bit_diffs = 0;
    for (size_t idx = 0; idx < mn; idx++) {
        double diff = fabs(C[idx] - C_ref[idx]);
        if (diff > max_abs_err) max_abs_err = diff;
        if (f64_to_bits(C[idx]) != f64_to_bits(C_ref[idx])) bit_diffs++;
    }

    free(A);
    free(B);
    free(C);
    free(C_ref);

    printf("Verification: max_abs_err=%.3e, bit_diffs=%zu\n", max_abs_err, bit_diffs);
    if (bit_diffs != 0 || max_abs_err != 0.0) {
        fprintf(stderr, "error: expected exact bitwise parity on dyadic DGEMM\n");
        return 1;
    }

    printf("All C11 + Metal quickstart checks passed.\n");
    return 0;
}
