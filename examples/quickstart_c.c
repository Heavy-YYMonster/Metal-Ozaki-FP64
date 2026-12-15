/* From the repository root after make build
 * clang -std=c11 -O3 -ffp-contract=off -I csrc/include examples/quickstart_c.c \
 *     -L build -lmetal_ozaki -lmetal_ozaki_core -Wl,-rpath,$PWD/build -o build/quickstart_c
 * Run ./build/quickstart_c or ./build/quickstart_c --cpu.
 */
#include "ozaki_cpu_blas.h"
#include "ozaki_metal.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--cpu"))) {
        fprintf(stderr, "Usage %s [--cpu]\n", argv[0]);
        return 2;
    }
    const double a[] = {4, 1, 1, 3}, b[] = {1, 2, 2, 1};
    const double expected[] = {6, 9, 7, 5};
    double c[4];
    int rc;
    if (argc == 2 || !ozaki_metal_is_available()) {
        puts("CPU DGEMM");
        rc = ozaki_cpu_neon_dgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1, a, 2, b, 2, 0, c, 2);
    } else {
        char error[512] = {0};
        ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, error, sizeof(error));
        if (!ctx) {
            fprintf(stderr, "Metal initialization failed (%s)\n", error);
            return 1;
        }
        ozaki_metal_gemm_options_t opts;
        ozaki_metal_gemm_options_init(&opts);
        opts.backend = OZAKI_BACKEND_METAL;
        ozaki_metal_gemm_info_t info = {0};
        rc = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    2, 2, 2, 1, a, 2, b, 2, 0, c, 2, &opts, &info);
        if (!rc) printf("Metal DGEMM s=%d\n", info.actual_s);
        /* Reuse ctx for subsequent products, then release it. */
        ozaki_metal_destroy(ctx);
    }
    if (rc || memcmp(c, expected, sizeof(c))) {
        fprintf(stderr, "DGEMM verification failed (rc=%d)\n", rc);
        return 1;
    }
    printf("[[%g, %g], [%g, %g]]\n", c[0], c[1], c[2], c[3]);
    return 0;
}
