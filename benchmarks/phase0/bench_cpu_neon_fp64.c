#include "bench_common.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#ifdef OZAKI_USE_OPENMP
#include <omp.h>
#endif

static double run_neon_fma_kernel(uint64_t iters) {
    float64x2_t a0 = vdupq_n_f64(1.0000001), a1 = vdupq_n_f64(1.0000002);
    float64x2_t a2 = vdupq_n_f64(1.0000003), a3 = vdupq_n_f64(1.0000004);
    float64x2_t a4 = vdupq_n_f64(1.0000005), a5 = vdupq_n_f64(1.0000006);
    float64x2_t a6 = vdupq_n_f64(1.0000007), a7 = vdupq_n_f64(1.0000008);
    float64x2_t a8 = vdupq_n_f64(1.0000009), a9 = vdupq_n_f64(1.0000010);
    float64x2_t a10 = vdupq_n_f64(1.0000011), a11 = vdupq_n_f64(1.0000012);
    float64x2_t a12 = vdupq_n_f64(1.0000013), a13 = vdupq_n_f64(1.0000014);
    float64x2_t a14 = vdupq_n_f64(1.0000015), a15 = vdupq_n_f64(1.0000016);

    float64x2_t b0 = vdupq_n_f64(0.9999999);
    float64x2_t c0 = vdupq_n_f64(1e-12);

    /* 16 independent 128-bit FMA chains = 32 double FMAs = 64 FLOPs per iteration */
    for (uint64_t i = 0; i < iters; i++) {
        a0  = vfmaq_f64(a0,  c0, b0);
        a1  = vfmaq_f64(a1,  c0, b0);
        a2  = vfmaq_f64(a2,  c0, b0);
        a3  = vfmaq_f64(a3,  c0, b0);
        a4  = vfmaq_f64(a4,  c0, b0);
        a5  = vfmaq_f64(a5,  c0, b0);
        a6  = vfmaq_f64(a6,  c0, b0);
        a7  = vfmaq_f64(a7,  c0, b0);
        a8  = vfmaq_f64(a8,  c0, b0);
        a9  = vfmaq_f64(a9,  c0, b0);
        a10 = vfmaq_f64(a10, c0, b0);
        a11 = vfmaq_f64(a11, c0, b0);
        a12 = vfmaq_f64(a12, c0, b0);
        a13 = vfmaq_f64(a13, c0, b0);
        a14 = vfmaq_f64(a14, c0, b0);
        a15 = vfmaq_f64(a15, c0, b0);
    }

    float64x2_t s0 = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
    float64x2_t s1 = vaddq_f64(vaddq_f64(a4, a5), vaddq_f64(a6, a7));
    float64x2_t s2 = vaddq_f64(vaddq_f64(a8, a9), vaddq_f64(a10, a11));
    float64x2_t s3 = vaddq_f64(vaddq_f64(a12, a13), vaddq_f64(a14, a15));
    float64x2_t sum = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
    return vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1);
}

typedef struct {
    uint64_t iters;
    double sink;
} thread_arg_t;

static void *single_thread_entry(void *arg) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    thread_arg_t *ta = (thread_arg_t *)arg;
    ta->sink = run_neon_fma_kernel(ta->iters);
    return NULL;
}

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    uint64_t iters = quick ? 20000000ULL : 100000000ULL;

    int ncpu = 1;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) != 0 || ncpu < 1) {
        ncpu = 1;
    }

    /* 1. Single P-core thread */
    double samples_1t[5];
    volatile double sink_total = 0.0;
    for (int r = 0; r < 5; r++) {
        thread_arg_t arg = {iters, 0.0};
        pthread_t th;
        uint64_t t0 = bench_now_ns();
        if (pthread_create(&th, NULL, single_thread_entry, &arg) == 0) {
            pthread_join(th, NULL);
        } else {
            single_thread_entry(&arg);
        }
        uint64_t t1 = bench_now_ns();
        samples_1t[r] = (double)(t1 - t0) * 1e-6;
        sink_total += arg.sink;
    }
    double med1, p10_1, p90_1;
    bench_stats_ms(samples_1t, 5, &med1, &p10_1, &p90_1);
    double gflops_1t = (med1 > 0.0) ? ((64.0 * (double)iters) / (med1 * 1e6)) : 0.0;

    /* 2. All cores via GCD */
    double samples_gcd[5];
    double *sinks = (double *)calloc((size_t)ncpu, sizeof(double));
    if (!sinks) {
        fprintf(stderr, "Error: calloc failed for bench_cpu_neon_fp64\n");
        return 1;
    }
    for (int r = 0; r < 5; r++) {
        memset(sinks, 0, (size_t)ncpu * sizeof(double));
        uint64_t t0 = bench_now_ns();
        dispatch_apply((size_t)ncpu, DISPATCH_APPLY_AUTO, ^(size_t tid) {
            sinks[tid] = run_neon_fma_kernel(iters);
        });
        uint64_t t1 = bench_now_ns();
        samples_gcd[r] = (double)(t1 - t0) * 1e-6;
        for (int i = 0; i < ncpu; i++) sink_total += sinks[i];
    }
    free(sinks);
    double med_gcd, p10_gcd, p90_gcd;
    bench_stats_ms(samples_gcd, 5, &med_gcd, &p10_gcd, &p90_gcd);
    double gflops_gcd = (med_gcd > 0.0) ? ((64.0 * (double)iters * (double)ncpu) / (med_gcd * 1e6)) : 0.0;

    printf("{\n  \"benchmark\": \"cpu_neon_fp64\",\n  \"ncpu\": %d,\n  \"records\": [\n", ncpu);
    printf("    {\"mode\": \"1_thread_pcore\", \"median_ms\": %.3f, \"gflops\": %.2f},\n",
           med1, gflops_1t);
    printf("    {\"mode\": \"all_cores_gcd\", \"median_ms\": %.3f, \"gflops\": %.2f}",
           med_gcd, gflops_gcd);

#ifdef OZAKI_USE_OPENMP
    double samples_omp[5];
    int omp_threads = 1;
    for (int r = 0; r < 5; r++) {
        double acc = 0.0;
        int active_threads = 1;
        uint64_t t0 = bench_now_ns();
        #pragma omp parallel reduction(+:acc)
        {
            if (omp_get_thread_num() == 0) {
                active_threads = omp_get_num_threads();
            }
            acc += run_neon_fma_kernel(iters);
        }
        uint64_t t1 = bench_now_ns();
        samples_omp[r] = (double)(t1 - t0) * 1e-6;
        if (active_threads > 0) {
            omp_threads = active_threads;
        }
        sink_total += acc;
    }
    double med_omp, p10_omp, p90_omp;
    bench_stats_ms(samples_omp, 5, &med_omp, &p10_omp, &p90_omp);
    double gflops_omp = (med_omp > 0.0)
                        ? ((64.0 * (double)iters * (double)omp_threads) / (med_omp * 1e6))
                        : 0.0;
    printf(",\n    {\"mode\": \"all_cores_openmp\", \"threads\": %d, \"median_ms\": %.3f, \"gflops\": %.2f}",
           omp_threads, med_omp, gflops_omp);
#endif

    printf("\n  ],\n  \"sink\": %.3e\n}\n", sink_total);
    return 0;
}
