#include "bench_common.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

extern void bench_fprint_json_string(FILE *fp, const char *s);

typedef enum {
    KERNEL_INIT = 0,
    KERNEL_READ = 1,
    KERNEL_COPY = 2,
    KERNEL_TRIAD = 3
} stream_kernel_t;

static void kernel_init_range(double *restrict a, double *restrict b, double *restrict c,
                              size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
        a[i] = 1.0 + (double)(i & 1023u) * 1e-6;
        b[i] = 2.0 + (double)(i & 511u) * 1e-6;
        c[i] = 3.0 + (double)(i & 255u) * 1e-6;
    }
}

static double kernel_read_range(const double *restrict a, size_t start, size_t end) {
#if defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0);
    float64x2_t s4 = vdupq_n_f64(0.0);
    float64x2_t s5 = vdupq_n_f64(0.0);
    float64x2_t s6 = vdupq_n_f64(0.0);
    float64x2_t s7 = vdupq_n_f64(0.0);
    size_t i = start;
    /* 16 doubles = 128 bytes = 1 Apple Silicon cache line per iteration */
    for (; i + 15 < end; i += 16) {
        s0 = vaddq_f64(s0, vld1q_f64(a + i));
        s1 = vaddq_f64(s1, vld1q_f64(a + i + 2));
        s2 = vaddq_f64(s2, vld1q_f64(a + i + 4));
        s3 = vaddq_f64(s3, vld1q_f64(a + i + 6));
        s4 = vaddq_f64(s4, vld1q_f64(a + i + 8));
        s5 = vaddq_f64(s5, vld1q_f64(a + i + 10));
        s6 = vaddq_f64(s6, vld1q_f64(a + i + 12));
        s7 = vaddq_f64(s7, vld1q_f64(a + i + 14));
    }
    float64x2_t sa = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
    float64x2_t sb = vaddq_f64(vaddq_f64(s4, s5), vaddq_f64(s6, s7));
    float64x2_t s = vaddq_f64(sa, sb);
    double sum = vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
    for (; i < end; i++) {
        sum += a[i];
    }
    return sum;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = start;
    for (; i + 3 < end; i += 4) {
        s0 += a[i];
        s1 += a[i + 1];
        s2 += a[i + 2];
        s3 += a[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < end; i++) {
        sum += a[i];
    }
    return sum;
#endif
}

static void kernel_copy_range(const double *restrict a, double *restrict c,
                              size_t start, size_t end) {
#if defined(__aarch64__)
    size_t i = start;
    for (; i + 7 < end; i += 8) {
        float64x2_t v0 = vld1q_f64(a + i);
        float64x2_t v1 = vld1q_f64(a + i + 2);
        float64x2_t v2 = vld1q_f64(a + i + 4);
        float64x2_t v3 = vld1q_f64(a + i + 6);
        vst1q_f64(c + i, v0);
        vst1q_f64(c + i + 2, v1);
        vst1q_f64(c + i + 4, v2);
        vst1q_f64(c + i + 6, v3);
    }
    for (; i < end; i++) {
        c[i] = a[i];
    }
#else
    for (size_t i = start; i < end; i++) {
        c[i] = a[i];
    }
#endif
}

static void kernel_triad_range(double *restrict a, const double *restrict b,
                               const double *restrict c, double scalar,
                               size_t start, size_t end) {
#if defined(__aarch64__)
    float64x2_t vs = vdupq_n_f64(scalar);
    size_t i = start;
    for (; i + 7 < end; i += 8) {
        float64x2_t b0 = vld1q_f64(b + i);
        float64x2_t c0 = vld1q_f64(c + i);
        float64x2_t b1 = vld1q_f64(b + i + 2);
        float64x2_t c1 = vld1q_f64(c + i + 2);
        float64x2_t b2 = vld1q_f64(b + i + 4);
        float64x2_t c2 = vld1q_f64(c + i + 4);
        float64x2_t b3 = vld1q_f64(b + i + 6);
        float64x2_t c3 = vld1q_f64(c + i + 6);
        vst1q_f64(a + i, vfmaq_f64(b0, vs, c0));
        vst1q_f64(a + i + 2, vfmaq_f64(b1, vs, c1));
        vst1q_f64(a + i + 4, vfmaq_f64(b2, vs, c2));
        vst1q_f64(a + i + 6, vfmaq_f64(b3, vs, c3));
    }
    for (; i < end; i++) {
        a[i] = b[i] + scalar * c[i];
    }
#else
    for (size_t i = start; i < end; i++) {
        a[i] = b[i] + scalar * c[i];
    }
#endif
}

/* Dynamic 1 MiB chunk scheduling eliminates P-vs-M/E straggler tail latency */
#define STREAM_CHUNK_ELEMS (131072u) /* 1 MiB of doubles */

static double run_dynamic_chunks(stream_kernel_t k, double *a, double *b, double *c,
                                 size_t n_elems, double scalar,
                                 atomic_size_t *next_elem) {
    double sink = 0.0;
    for (;;) {
        size_t start = atomic_fetch_add_explicit(next_elem, STREAM_CHUNK_ELEMS,
                                                 memory_order_relaxed);
        if (start >= n_elems) break;
        size_t end = start + STREAM_CHUNK_ELEMS;
        if (end > n_elems) end = n_elems;
        switch (k) {
            case KERNEL_INIT:
                kernel_init_range(a, b, c, start, end);
                break;
            case KERNEL_READ:
                sink += kernel_read_range(a, start, end);
                break;
            case KERNEL_COPY:
                kernel_copy_range(a, c, start, end);
                sink += c[start];
                break;
            case KERNEL_TRIAD:
                kernel_triad_range(a, b, c, scalar, start, end);
                sink += a[start];
                break;
        }
    }
    return sink;
}

typedef struct {
    int nthreads;
    int ui_threads;
    double *a;
    double *b;
    double *c;
    size_t n_elems;
    double scalar;

    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int gen;
    int active;
    int stop;
    stream_kernel_t kernel;
    atomic_size_t next_elem;

    pthread_t *threads;
    double *sinks;
} stream_pool_t;

typedef struct {
    stream_pool_t *pool;
    int tid;
} worker_ctx_t;

static void *pool_worker_main(void *arg) {
    worker_ctx_t *w = (worker_ctx_t *)arg;
    stream_pool_t *p = w->pool;
    int tid = w->tid;
    free(w);

    qos_class_t qos = (tid < p->ui_threads) ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_DEFAULT;
    pthread_set_qos_class_self_np(qos, 0);

    int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        my_gen = p->gen;
        stream_kernel_t k = p->kernel;
        pthread_mutex_unlock(&p->mu);

        p->sinks[tid] = run_dynamic_chunks(k, p->a, p->b, p->c,
                                           p->n_elems, p->scalar, &p->next_elem);

        pthread_mutex_lock(&p->mu);
        p->active--;
        if (p->active == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int pool_init(stream_pool_t *p, int nthreads, int ui_threads,
                     double *a, double *b, double *c, size_t n_elems, double scalar) {
    memset(p, 0, sizeof(*p));
    p->nthreads = nthreads;
    p->ui_threads = ui_threads;
    p->a = a;
    p->b = b;
    p->c = c;
    p->n_elems = n_elems;
    p->scalar = scalar;
    atomic_init(&p->next_elem, 0u);

    if (pthread_mutex_init(&p->mu, NULL) != 0) return -1;
    if (pthread_cond_init(&p->cv_start, NULL) != 0) return -1;
    if (pthread_cond_init(&p->cv_done, NULL) != 0) return -1;

    p->threads = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
    p->sinks = (double *)calloc((size_t)nthreads, sizeof(double));
    if (!p->threads || !p->sinks) return -1;

    for (int i = 0; i < nthreads; i++) {
        worker_ctx_t *w = (worker_ctx_t *)malloc(sizeof(*w));
        if (!w) return -1;
        w->pool = p;
        w->tid = i;
        if (pthread_create(&p->threads[i], NULL, pool_worker_main, w) != 0) {
            free(w);
            return -1;
        }
    }
    return 0;
}

static double pool_run(stream_pool_t *p, stream_kernel_t kernel, double *out_ms) {
    uint64_t t0 = bench_now_ns();
    pthread_mutex_lock(&p->mu);
    p->kernel = kernel;
    atomic_store_explicit(&p->next_elem, 0u, memory_order_relaxed);
    p->active = p->nthreads;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    while (p->active > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
    uint64_t t1 = bench_now_ns();
    if (out_ms) {
        *out_ms = (double)(t1 - t0) * 1e-6;
    }
    double sum = 0.0;
    for (int i = 0; i < p->nthreads; i++) {
        sum += p->sinks[i];
    }
    return sum;
}

static void pool_destroy(stream_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->nthreads; i++) {
        pthread_join(p->threads[i], NULL);
    }
    free(p->threads);
    free(p->sinks);
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
}

static double gcd_run(int nthreads, stream_kernel_t kernel,
                      double *a, double *b, double *c, size_t n_elems, double scalar,
                      double *sinks, double *out_ms) {
    __block atomic_size_t next_elem;
    atomic_init(&next_elem, 0u);
    uint64_t t0 = bench_now_ns();
    dispatch_apply((size_t)nthreads, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        sinks[tid] = run_dynamic_chunks(kernel, a, b, c, n_elems, scalar, &next_elem);
    });
    uint64_t t1 = bench_now_ns();
    if (out_ms) {
        *out_ms = (double)(t1 - t0) * 1e-6;
    }
    double sum = 0.0;
    for (int i = 0; i < nthreads; i++) {
        sum += sinks[i];
    }
    return sum;
}

typedef struct {
    const char *mode;
    const char *kernel;
    int threads;
    int ui_threads;
    size_t bytes_moved;
    double median_ms;
    double min_ms;
    double p10_ms;
    double p90_ms;
    double median_gbps;
    double peak_gbps;
} stream_record_t;

static double bytes_to_gbps(size_t bytes, double ms) {
    return (ms > 0.0) ? ((double)bytes / (ms * 1e6)) : 0.0;
}

static void record_stats(stream_record_t *rec, const double *samples, int n_runs) {
    double med = 0.0, p10 = 0.0, p90 = 0.0;
    bench_stats_ms(samples, n_runs, &med, &p10, &p90);
    double best = samples[0];
    for (int i = 1; i < n_runs; i++) {
        if (samples[i] < best) best = samples[i];
    }
    rec->median_ms = med;
    rec->min_ms = best;
    rec->p10_ms = p10;
    rec->p90_ms = p90;
    rec->median_gbps = bytes_to_gbps(rec->bytes_moved, med);
    rec->peak_gbps = bytes_to_gbps(rec->bytes_moved, best);
}

static int read_sysctl_int(const char *name, int fallback) {
    int val = fallback;
    size_t sz = sizeof(val);
    if (sysctlbyname(name, &val, &sz, NULL, 0) != 0 || val < 1) {
        return fallback;
    }
    return val;
}

int main(int argc, char **argv) {
    size_t array_mib = 256u;
    int warmup = 2;
    int runs = 7;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) {
            array_mib = 128u;
            warmup = 1;
            runs = 5;
        } else if (strcmp(argv[i], "--mb") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v >= 16 && v <= 2048) {
                array_mib = (size_t)v;
            }
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v >= 1 && v <= 50) {
                runs = (int)v;
            }
        }
    }

    int ncpu = read_sysctl_int("hw.ncpu", 1);
    int p0_cpus = read_sysctl_int("hw.perflevel0.physicalcpu", ncpu);
    int p1_cpus = read_sysctl_int("hw.perflevel1.physicalcpu", 0);
    if (p0_cpus > ncpu) p0_cpus = ncpu;
    char cpu_brand[128] = "unknown";
    size_t brand_sz = sizeof(cpu_brand) - 1u;
    if (sysctlbyname("machdep.cpu.brand_string", cpu_brand, &brand_sz, NULL, 0) != 0) {
        snprintf(cpu_brand, sizeof(cpu_brand), "unknown");
    }
    uint64_t mem_bytes = 0;
    size_t mem_sz = sizeof(mem_bytes);
    (void)sysctlbyname("hw.memsize", &mem_bytes, &mem_sz, NULL, 0);

    size_t array_bytes = array_mib * 1024u * 1024u;
    size_t n_elems = array_bytes / sizeof(double);
    /* Align to 16-double cache lines */
    n_elems = (n_elems / 16u) * 16u;
    array_bytes = n_elems * sizeof(double);

    void *raw_a = NULL, *raw_b = NULL, *raw_c = NULL;
    if (posix_memalign(&raw_a, 16384u, array_bytes) != 0 ||
        posix_memalign(&raw_b, 16384u, array_bytes) != 0 ||
        posix_memalign(&raw_c, 16384u, array_bytes) != 0) {
        fprintf(stderr, "Error: posix_memalign failed for %zu MiB x 3\n", array_mib);
        free(raw_a);
        free(raw_b);
        free(raw_c);
        return 1;
    }
    double *a = (double *)raw_a;
    double *b = (double *)raw_b;
    double *c = (double *)raw_c;
    const double scalar = 1.0000001;

    double *samples = (double *)calloc((size_t)runs, sizeof(double));
    double *gcd_sinks = (double *)calloc((size_t)ncpu, sizeof(double));
    if (!samples || !gcd_sinks) {
        fprintf(stderr, "Error: calloc failed\n");
        free(samples);
        free(gcd_sinks);
        free(raw_a);
        free(raw_b);
        free(raw_c);
        return 1;
    }

    /* Fault in all pages across all cores before any timed run */
    gcd_run(ncpu, KERNEL_INIT, a, b, c, n_elems, scalar, gcd_sinks, NULL);

    const stream_kernel_t kernels[3] = {KERNEL_READ, KERNEL_COPY, KERNEL_TRIAD};
    const char *knames[3] = {"read", "copy", "triad"};
    const size_t kmult[3] = {1u, 2u, 3u};

    typedef struct {
        const char *name;
        int threads;
        int ui_threads;
        int use_gcd;
    } mode_cfg_t;

    mode_cfg_t modes[4];
    int n_modes = 0;
    modes[n_modes++] = (mode_cfg_t){"1_thread_pcore", 1, 1, 0};
    if (p0_cpus > 1 && p0_cpus < ncpu) {
        modes[n_modes++] = (mode_cfg_t){"perflevel0_pcores", p0_cpus, p0_cpus, 0};
    }
    modes[n_modes++] = (mode_cfg_t){"all_cores_qos_pthreads", ncpu, p0_cpus, 0};
    modes[n_modes++] = (mode_cfg_t){"all_cores_gcd", ncpu, ncpu, 1};

    stream_record_t records[16];
    int n_records = 0;
    volatile double sink_total = 0.0;

    for (int m = 0; m < n_modes; m++) {
        stream_pool_t pool;
        if (!modes[m].use_gcd) {
            if (pool_init(&pool, modes[m].threads, modes[m].ui_threads,
                          a, b, c, n_elems, scalar) != 0) {
                fprintf(stderr, "Error: pool_init failed for %s\n", modes[m].name);
                return 1;
            }
        }

        for (int ki = 0; ki < 3; ki++) {
            for (int w = 0; w < warmup; w++) {
                if (modes[m].use_gcd) {
                    sink_total += gcd_run(modes[m].threads, kernels[ki],
                                          a, b, c, n_elems, scalar, gcd_sinks, NULL);
                } else {
                    sink_total += pool_run(&pool, kernels[ki], NULL);
                }
            }
            for (int r = 0; r < runs; r++) {
                double ms = 0.0;
                if (modes[m].use_gcd) {
                    sink_total += gcd_run(modes[m].threads, kernels[ki],
                                          a, b, c, n_elems, scalar, gcd_sinks, &ms);
                } else {
                    sink_total += pool_run(&pool, kernels[ki], &ms);
                }
                samples[r] = ms;
            }
            stream_record_t *rec = &records[n_records++];
            rec->mode = modes[m].name;
            rec->kernel = knames[ki];
            rec->threads = modes[m].threads;
            rec->ui_threads = modes[m].ui_threads;
            rec->bytes_moved = array_bytes * kmult[ki];
            record_stats(rec, samples, runs);
        }

        if (!modes[m].use_gcd) {
            pool_destroy(&pool);
        }
    }

    printf("{\n");
    printf("  \"benchmark\": \"cpu_stream\",\n");
    printf("  \"array_mib\": %zu,\n", array_mib);
    printf("  \"array_bytes\": %zu,\n", array_bytes);
    printf("  \"total_working_set_mib\": %zu,\n", array_mib * 3u);
    printf("  \"warmup\": %d,\n", warmup);
    printf("  \"runs\": %d,\n", runs);
    printf("  \"cpu_brand\": ");
    bench_fprint_json_string(stdout, cpu_brand);
    printf(",\n");
    printf("  \"ncpu\": %d,\n", ncpu);
    printf("  \"perflevel0_cpus\": %d,\n", p0_cpus);
    printf("  \"perflevel1_cpus\": %d,\n", p1_cpus);
    printf("  \"mem_bytes\": %llu,\n", (unsigned long long)mem_bytes);
    printf("  \"records\": [\n");
    for (int i = 0; i < n_records; i++) {
        const stream_record_t *r = &records[i];
        printf("    {\"mode\": \"%s\", \"kernel\": \"%s\", \"threads\": %d, \"ui_threads\": %d, "
               "\"bytes_moved\": %zu, \"median_ms\": %.3f, \"min_ms\": %.3f, "
               "\"p10_ms\": %.3f, \"p90_ms\": %.3f, \"median_gbps\": %.2f, \"peak_gbps\": %.2f}%s\n",
               r->mode, r->kernel, r->threads, r->ui_threads, r->bytes_moved,
               r->median_ms, r->min_ms, r->p10_ms, r->p90_ms,
               r->median_gbps, r->peak_gbps,
               (i + 1 < n_records) ? "," : "");
    }
    printf("  ],\n");
    printf("  \"sink\": %.3e\n", sink_total);
    printf("}\n");

    free(samples);
    free(gcd_sinks);
    free(raw_a);
    free(raw_b);
    free(raw_c);
    return 0;
}
