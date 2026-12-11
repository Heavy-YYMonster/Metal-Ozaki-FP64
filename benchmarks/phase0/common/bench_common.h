#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

uint64_t bench_now_ns(void);
uint64_t bench_proc_cpu_ns(void);
void bench_stats_ms(const double *samples_ms, int n, double *median, double *p10, double *p90);
void bench_print_fingerprint_json(FILE *fp);

/* Metal host helpers (implemented in bench_metal_common.m) */
void bench_metal_fingerprint_json(FILE *fp);
void *bench_metal_create_device(void);
void bench_metal_release(void *obj);

#ifdef __cplusplus
}
#endif

#endif /* BENCH_COMMON_H */
