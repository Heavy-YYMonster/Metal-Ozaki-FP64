#define _DARWIN_C_SOURCE
#include "bench_common.h"

#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

uint64_t bench_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

uint64_t bench_proc_cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

void bench_stats_ms(const double *samples_ms, int n, double *median, double *p10, double *p90) {
    if (n <= 0 || !samples_ms) {
        *median = *p10 = *p90 = 0.0;
        return;
    }
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp) {
        *median = *p10 = *p90 = 0.0;
        return;
    }
    memcpy(tmp, samples_ms, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    *median = tmp[n / 2];
    int i10 = (int)(0.10 * (n - 1));
    int i90 = (int)(0.90 * (n - 1));
    *p10 = tmp[i10];
    *p90 = tmp[i90];
    free(tmp);
}

void bench_fprint_json_string(FILE *fp, const char *s);
void bench_fprint_json_string(FILE *fp, const char *s) {
    fputc('"', fp);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            switch (c) {
                case '"':  fputs("\\\"", fp); break;
                case '\\': fputs("\\\\", fp); break;
                case '\b': fputs("\\b", fp);  break;
                case '\f': fputs("\\f", fp);  break;
                case '\n': fputs("\\n", fp);  break;
                case '\r': fputs("\\r", fp);  break;
                case '\t': fputs("\\t", fp);  break;
                default:
                    if (c < 0x20u) {
                        fprintf(fp, "\\u%04x", (unsigned int)c);
                    } else {
                        fputc((int)c, fp);
                    }
                    break;
            }
        }
    }
    fputc('"', fp);
}

