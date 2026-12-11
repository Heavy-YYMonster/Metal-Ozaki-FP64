#include "bench_common.h"
#include "ozaki.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    const int full_sizes[] = {1024, 2048, 4096};
    const int quick_sizes[] = {1024, 2048};
    const int *sizes = quick ? quick_sizes : full_sizes;
    int nsizes = quick ? 2 : 3;

    const int s = 14;
    ozaki_moduli_table_t tbl;
    if (ozaki_init_moduli_table(s, &tbl) != 0) {
        fprintf(stderr, "Error: ozaki_init_moduli_table failed for s=%d\n", s);
        printf("{\n  \"benchmark\": \"cpu_encode\",\n  \"s\": %d,\n  \"records\": [],\n"
               "  \"status\": \"error\",\n  \"completed_sizes\": 0,\n"
               "  \"error\": \"failed to initialize moduli table\"\n}\n", s);
        return 1;
    }

    printf("{\n  \"benchmark\": \"cpu_encode\",\n  \"s\": %d,\n  \"records\": [\n", s);
    int first = 1;
    int alloc_failed = 0;
    int failed_n = 0;
    int completed_sizes = 0;

    for (int si = 0; si < nsizes; si++) {
        int n = sizes[si];
        size_t nelems = (size_t)n * (size_t)n;
        double *A = (double *)malloc(nelems * sizeof(double));
        int32_t *shifts = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        int8_t *planes = (int8_t *)malloc((size_t)s * nelems * sizeof(int8_t));
        if (!A || !shifts || !planes) {
            fprintf(stderr, "Error: malloc failed for cpu_encode n=%d\n", n);
            free(A); free(shifts); free(planes);
            alloc_failed = 1;
            failed_n = n;
            break;
        }
        ozaki_generate_matrix(n, n, OZAKI_DIST_PHI, 0.5, 1234ULL + (uint64_t)n, A);
        for (int i = 0; i < n; i++) shifts[i] = 48;

        struct {
            const char *name;
            int u32;
            int omp;
        } modes[] = {
            {"native_f64_gcd", 0, 0},
            {"u32_bitops_gcd", 1, 0},
#ifdef OZAKI_USE_OPENMP
            {"native_f64_omp", 0, 1},
            {"u32_bitops_omp", 1, 1},
#endif
        };
        int nmodes = (int)(sizeof(modes) / sizeof(modes[0]));

        for (int mi = 0; mi < nmodes; mi++) {
            ozaki_encode_matrix_cpu(n, n, A, shifts, s, tbl.m, planes, modes[mi].u32, modes[mi].omp);
            int runs = (n >= 4096) ? 3 : 5;
            double samples[5];
            for (int r = 0; r < runs; r++) {
                uint64_t t0 = bench_now_ns();
                ozaki_encode_matrix_cpu(n, n, A, shifts, s, tbl.m, planes, modes[mi].u32, modes[mi].omp);
                uint64_t t1 = bench_now_ns();
                samples[r] = (double)(t1 - t0) * 1e-6;
            }
            double med, p10, p90;
            bench_stats_ms(samples, runs, &med, &p10, &p90);
            double bytes = (double)nelems * (8.0 + (double)s);
            double gbps = (med > 0.0) ? (bytes / (med * 1e6)) : 0.0;

            printf("%s    {\"n\": %d, \"mode\": \"%s\", \"median_ms\": %.3f, "
                   "\"p10_ms\": %.3f, \"p90_ms\": %.3f, \"eff_gbps\": %.2f, \"checksum\": %d}",
                   (first ? "" : ",\n"), n, modes[mi].name, med, p10, p90, gbps, (int)planes[0]);
            first = 0;
        }

        free(A); free(shifts); free(planes);
        completed_sizes++;
    }

    const char *status = !alloc_failed ? "ok" : (completed_sizes > 0 ? "partial" : "error");
    printf("\n  ],\n  \"status\": \"%s\",\n  \"completed_sizes\": %d", status, completed_sizes);
    if (alloc_failed) {
        printf(",\n  \"failed_n\": %d,\n  \"error\": \"malloc failed for cpu_encode n=%d\"",
               failed_n, failed_n);
    }
    printf("\n}\n");
    return alloc_failed ? 1 : 0;
}
