#define _DARWIN_C_SOURCE
#include "bench_common.h"

#include <Accelerate/Accelerate.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>

extern void bench_fprint_json_string(FILE *fp, const char *s);

typedef void (*cblas_dgemm_fn)(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

typedef void (*set_threads_fn)(int num_threads);
typedef int (*get_threads_fn)(void);
typedef char *(*get_config_fn)(void);

static int contains_icase(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') return 0;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; p++) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static const char *path_basename(const char *path) {
    if (!path) return "";
    const char *slash = strrchr(path, '/');
    return slash ? (slash + 1) : path;
}

static int openblas_name_is_ilp64(const char *path) {
    const char *base = path_basename(path);
    return contains_icase(base, "openblas64") || contains_icase(base, "ilp64");
}

static void fill_mat(double *p, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; i++) {
        seed = seed * 6364136223846793005ULL + 1ULL;
        p[i] = ((double)(seed >> 32) / 4294967296.0) - 0.5;
    }
}

static int bench_accelerate_worker(const int *sizes, int nsizes, const char *thread_label) {
    printf("[");
    int emitted = 0;
    for (int si = 0; si < nsizes; si++) {
        int n = sizes[si];
        size_t elems = (size_t)n * (size_t)n;
        double *A = (double *)malloc(elems * sizeof(double));
        double *B = (double *)malloc(elems * sizeof(double));
        double *C = (double *)calloc(elems, sizeof(double));
        if (!A || !B || !C) {
            fprintf(stderr, "Error: malloc failed for Accelerate n=%d\n", n);
            free(A); free(B); free(C);
            printf("]\n");
            return 1;
        }
        fill_mat(A, elems, 11ULL + (uint64_t)n);
        fill_mat(B, elems, 29ULL + (uint64_t)n);

        /* Warmup (also sets adaptive iter count for large n=8192) */
        uint64_t w0 = bench_now_ns();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    n, n, n, 1.0, A, n, B, n, 0.0, C, n);
        uint64_t w1 = bench_now_ns();
        double warmup_ms = (double)(w1 - w0) * 1e-6;

        int iters = (warmup_ms > 4000.0) ? 1 : ((n <= 512) ? 15 : ((n <= 1024) ? 7 : ((n <= 2048) ? 5 : 3)));
        double samples[16];
        double cpu_ratios[16];
        for (int it = 0; it < iters; it++) {
            uint64_t t0 = bench_now_ns();
            uint64_t c0 = bench_proc_cpu_ns();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n, n, n, 1.0, A, n, B, n, 0.0, C, n);
            uint64_t c1 = bench_proc_cpu_ns();
            uint64_t t1 = bench_now_ns();
            double wall_ms = (double)(t1 - t0) * 1e-6;
            double cpu_ms = (double)(c1 - c0) * 1e-6;
            samples[it] = wall_ms;
            cpu_ratios[it] = (wall_ms > 0.0) ? (cpu_ms / wall_ms) : 0.0;
        }
        double med = 0.0, p10 = 0.0, p90 = 0.0;
        double r_med = 0.0, r_p10 = 0.0, r_p90 = 0.0;
        bench_stats_ms(samples, iters, &med, &p10, &p90);
        bench_stats_ms(cpu_ratios, iters, &r_med, &r_p10, &r_p90);

        double gflops = (med > 0.0) ? ((2.0 * (double)n * (double)n * (double)n) / (med * 1e6)) : 0.0;
        printf("%s{\"backend\": \"accelerate\", \"threads_cfg\": ", (emitted > 0 ? ", " : ""));
        bench_fprint_json_string(stdout, thread_label);
        printf(", \"n\": %d, \"median_ms\": %.4f, \"p10_ms\": %.4f, \"p90_ms\": %.4f, "
               "\"gflops\": %.2f, \"cpu_to_wall_ratio\": %.2f, \"checksum\": ",
               n, med, p10, p90, gflops, r_med);
        if (isfinite(C[0])) {
            printf("%.6e}", C[0]);
        } else {
            printf("null}");
        }
        emitted++;
        free(A); free(B); free(C);
    }
    printf("]\n");
    return 0;
}

static int bench_openblas_list(const char *dylib_path, const int *sizes, int nsizes,
                                const int *thread_counts, int nthreads, int *first_entry) {
    if (!dylib_path || dylib_path[0] == '\0') return 0;
    if (openblas_name_is_ilp64(dylib_path)) {
        fprintf(stderr, "Warning: rejecting ILP64 OpenBLAS library by filename: %s\n", dylib_path);
        return 0;
    }
    void *h = dlopen(dylib_path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "Warning: dlopen(%s) failed: %s\n", dylib_path, dlerror());
        return 0;
    }

    get_config_fn ob_get_config = (get_config_fn)dlsym(h, "scipy_openblas_get_config");
    if (!ob_get_config) ob_get_config = (get_config_fn)dlsym(h, "openblas_get_config");
    if (ob_get_config) {
        const char *cfg = ob_get_config();
        if (cfg && contains_icase(cfg, "USE64BITINT")) {
            fprintf(stderr, "Warning: rejecting ILP64 OpenBLAS library (USE64BITINT): %s\n", dylib_path);
            dlclose(h);
            return 0;
        }
    }

    cblas_dgemm_fn ob_dgemm = (cblas_dgemm_fn)dlsym(h, "scipy_cblas_dgemm");
    if (!ob_dgemm) ob_dgemm = (cblas_dgemm_fn)dlsym(h, "cblas_dgemm");

    set_threads_fn ob_set_threads = (set_threads_fn)dlsym(h, "scipy_openblas_set_num_threads");
    if (!ob_set_threads) ob_set_threads = (set_threads_fn)dlsym(h, "openblas_set_num_threads");

    get_threads_fn ob_get_threads = (get_threads_fn)dlsym(h, "scipy_openblas_get_num_threads");
    if (!ob_get_threads) ob_get_threads = (get_threads_fn)dlsym(h, "openblas_get_num_threads");

    if (!ob_dgemm) {
        fprintf(stderr, "Warning: could not resolve cblas_dgemm in %s\n", dylib_path);
        dlclose(h);
        return 0;
    }

    for (int ti = 0; ti < nthreads; ti++) {
        int req_t = thread_counts[ti];
        if (ob_set_threads && req_t > 0) ob_set_threads(req_t);
        int active_t = ob_get_threads ? ob_get_threads() : req_t;
        char label[32];
        snprintf(label, sizeof(label), "%d", active_t);

        for (int si = 0; si < nsizes; si++) {
            int n = sizes[si];
            size_t elems = (size_t)n * (size_t)n;
            double *A = (double *)malloc(elems * sizeof(double));
            double *B = (double *)malloc(elems * sizeof(double));
            double *C = (double *)calloc(elems, sizeof(double));
            if (!A || !B || !C) {
                fprintf(stderr, "Error: malloc failed for OpenBLAS n=%d\n", n);
                free(A); free(B); free(C);
                dlclose(h);
                return 1;
            }
            fill_mat(A, elems, 11ULL + (uint64_t)n);
            fill_mat(B, elems, 29ULL + (uint64_t)n);

            uint64_t w0 = bench_now_ns();
            ob_dgemm(101, 111, 111, n, n, n, 1.0, A, n, B, n, 0.0, C, n);
            uint64_t w1 = bench_now_ns();
            double warmup_ms = (double)(w1 - w0) * 1e-6;

            int iters = (warmup_ms > 4000.0) ? 1 : ((n <= 512) ? 15 : ((n <= 1024) ? 7 : ((n <= 2048) ? 5 : 3)));
            double samples[16], ratios[16];
            for (int it = 0; it < iters; it++) {
                uint64_t t0 = bench_now_ns();
                uint64_t c0 = bench_proc_cpu_ns();
                ob_dgemm(101, 111, 111, n, n, n, 1.0, A, n, B, n, 0.0, C, n);
                uint64_t c1 = bench_proc_cpu_ns();
                uint64_t t1 = bench_now_ns();
                double wall_ms = (double)(t1 - t0) * 1e-6;
                double cpu_ms = (double)(c1 - c0) * 1e-6;
                samples[it] = wall_ms;
                ratios[it] = (wall_ms > 0.0) ? (cpu_ms / wall_ms) : 0.0;
            }
            double med = 0.0, p10 = 0.0, p90 = 0.0, r_med = 0.0, rp10 = 0.0, rp90 = 0.0;
            bench_stats_ms(samples, iters, &med, &p10, &p90);
            bench_stats_ms(ratios, iters, &r_med, &rp10, &rp90);
            double gflops = (med > 0.0) ? ((2.0 * (double)n * (double)n * (double)n) / (med * 1e6)) : 0.0;

            printf("%s    {\"backend\": \"openblas\", \"threads_cfg\": \"%s\", \"n\": %d, "
                   "\"median_ms\": %.4f, \"p10_ms\": %.4f, \"p90_ms\": %.4f, "
                   "\"gflops\": %.2f, \"cpu_to_wall_ratio\": %.2f, \"checksum\": ",
                   (*first_entry ? "" : ",\n"), label, n, med, p10, p90, gflops, r_med);
            if (isfinite(C[0])) {
                printf("%.6e}", C[0]);
            } else {
                printf("null}");
            }
            *first_entry = 0;
            free(A); free(B); free(C);
        }
    }
    dlclose(h);
    return 0;
}

static int run_accelerate_subproc(const char *exec_path, int quick,
                                   const char *cfg_label, const char *veclib_threads,
                                   int *first_entry) {
    int fds[2];
    if (pipe(fds) != 0) {
        fprintf(stderr, "Warning: pipe() failed for Accelerate cfg=%s\n", cfg_label);
        return 1;
    }
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "Warning: fork() failed for Accelerate cfg=%s\n", cfg_label);
        close(fds[0]);
        close(fds[1]);
        return 1;
    }
    if (pid == 0) {
        close(fds[0]);
        if (dup2(fds[1], STDOUT_FILENO) < 0) {
            _exit(126);
        }
        close(fds[1]);
        if (veclib_threads && setenv("VECLIB_MAXIMUM_THREADS", veclib_threads, 1) != 0) {
            _exit(126);
        }
        char *child_argv[5];
        int ai = 0;
        child_argv[ai++] = (char *)exec_path;
        if (quick) child_argv[ai++] = (char *)"--quick";
        child_argv[ai++] = (char *)"--accel-worker";
        child_argv[ai++] = (char *)cfg_label;
        child_argv[ai] = NULL;
        execvp(exec_path, child_argv);
        _exit(127);
    }

    close(fds[1]);
    char line[65536];
    size_t used = 0;
    int read_failed = 0;
    for (;;) {
        ssize_t nread = read(fds[0], line + used, sizeof(line) - 1 - used);
        if (nread < 0) {
            if (errno == EINTR) continue;
            read_failed = 1;
            break;
        }
        if (nread == 0) break;
        used += (size_t)nread;
        if (used >= sizeof(line) - 1) {
            read_failed = 1;
            break;
        }
    }
    close(fds[0]);
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    int failed = waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0;
    if (failed) {
        fprintf(stderr, "Error: Accelerate worker cfg=%s failed\n", cfg_label);
    }
    char *start = line;
    char *end = line + used;
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    if (read_failed || end - start < 2 || *start != '[' || end[-1] != ']') {
        fprintf(stderr, "Error: invalid output from Accelerate worker cfg=%s\n", cfg_label);
        return 1;
    }
    if (end - start == 2) {
        fprintf(stderr, "Error: no records from Accelerate worker cfg=%s\n", cfg_label);
        return 1;
    }
    end[-1] = '\0';
    printf("%s    %s", (*first_entry ? "" : ",\n"), start + 1);
    *first_entry = 0;
    return failed;
}

int main(int argc, char **argv) {
    int quick = 0;
    const char *worker_mode = NULL;
    const char *worker_threads = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) quick = 1;
        else if (strcmp(argv[i], "--accel-worker") == 0 && i + 1 < argc) {
            worker_mode = "accel";
            worker_threads = argv[++i];
        }
    }

    const int full_sizes[] = {256, 512, 1024, 2048, 4096, 8192};
    const int quick_sizes[] = {256, 512, 1024, 2048};
    const int *sizes = quick ? quick_sizes : full_sizes;
    int nsizes = quick ? 4 : 6;

    if (worker_mode) {
        return bench_accelerate_worker(sizes, nsizes, worker_threads);
    }

    char self_path[4096];
    uint32_t self_cap = (uint32_t)sizeof(self_path);
    const char *exec_path = (_NSGetExecutablePath(self_path, &self_cap) == 0) ? self_path : argv[0];

    printf("{\n  \"benchmark\": \"cpu_blas\",\n  \"records\": [\n");
    int first_entry = 1;
    int failed = 0;

    struct {
        const char *label;
        const char *env_val;
    } veclib_cfgs[] = {
        {"default", NULL},
        {"1", "1"},
        {"max", "32"},
    };
    for (int ci = 0; ci < 3; ci++) {
        failed |= run_accelerate_subproc(exec_path, quick, veclib_cfgs[ci].label,
                                        veclib_cfgs[ci].env_val, &first_entry);
    }

    const char *openblas_path = getenv("OPENBLAS_DYLIB");
    int ncpu = 8, pcpu = 4;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) != 0 || ncpu < 1) ncpu = 8;
    sz = sizeof(pcpu);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcpu, &sz, NULL, 0) != 0 || pcpu < 1) pcpu = ncpu / 2;

    int ob_threads[4];
    int n_ob = 0;
    ob_threads[n_ob++] = 1;
    if (pcpu > 1 && pcpu < ncpu) ob_threads[n_ob++] = pcpu;
    if (ncpu > 1) ob_threads[n_ob++] = ncpu;
    failed |= bench_openblas_list(openblas_path, sizes, nsizes, ob_threads, n_ob, &first_entry);

    const char *status = failed ? (first_entry ? "error" : "partial") : "ok";
    printf("\n  ],\n  \"status\": \"%s\"\n}\n", status);
    return failed;
}
