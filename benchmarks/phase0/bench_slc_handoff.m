#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bench_common.h"

extern void bench_fprint_json_string(FILE *fp, const char *s);

static double safe_gbps(size_t bytes, double med_ms) {
    return (med_ms > 0.0) ? ((double)bytes / (med_ms * 1e6)) : 0.0;
}

static const char *kSlcMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void read_reduce(device const uint4 *in [[buffer(0)]],\n"
    "                        device uint *out [[buffer(1)]],\n"
    "                        constant uint &nvec4 [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsize [[threads_per_grid]]) {\n"
    "    uint4 acc = uint4(0);\n"
    "    for (uint i = gid; i < nvec4; i += gsize) {\n"
    "        acc ^= in[i];\n"
    "    }\n"
    "    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) {\n"
    "        out[gid & 63u] = acc.x;\n"
    "    }\n"
    "}\n"
    "kernel void gpu_write(device uint4 *buf [[buffer(0)]],\n"
    "                      constant uint &nvec4 [[buffer(1)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsize [[threads_per_grid]]) {\n"
    "    uint4 val = uint4(gid, gid + 1u, gid + 2u, gid + 3u);\n"
    "    for (uint i = gid; i < nvec4; i += gsize) {\n"
    "        buf[i] = val;\n"
    "    }\n"
    "}\n";

static uint64_t cpu_write_shared(uint8_t *ptr, size_t bytes, uint64_t seed) {
    uint64_t *p = (uint64_t *)ptr;
    size_t n64 = bytes / sizeof(uint64_t);
    for (size_t i = 0; i < n64; i++) {
        p[i] = seed + i;
    }
    return p[n64 - 1];
}

static uint64_t cpu_read_shared(const uint8_t *ptr, size_t bytes) {
    const uint64_t *p = (const uint64_t *)ptr;
    size_t n64 = bytes / sizeof(uint64_t);
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t i = 0;
    for (; i + 3 < n64; i += 4) {
        a0 ^= p[i];
        a1 ^= p[i + 1];
        a2 ^= p[i + 2];
        a3 ^= p[i + 3];
    }
    for (; i < n64; i++) a0 ^= p[i];
    return a0 ^ a1 ^ a2 ^ a3;
}

static int dispatch_read_reduce(id<MTLCommandQueue> q, id<MTLComputePipelineState> psoRead,
                                id<MTLBuffer> buf, id<MTLBuffer> sink, uint32_t nvec4,
                                uint32_t nthreads, uint32_t tg_size,
                                double *out_wall_ms, double *out_gpu_exec_ms,
                                char *err_buf, size_t err_cap) {
    uint64_t t0 = bench_now_ns();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (!cb) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "read_reduce: failed to create command buffer");
        return -1;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "read_reduce: failed to create compute command encoder");
        return -1;
    }
    [enc setComputePipelineState:psoRead];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBuffer:sink offset:0 atIndex:1];
    [enc setBytes:&nvec4 length:sizeof(nvec4) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(nthreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint64_t t1 = bench_now_ns();
    if (cb.status != MTLCommandBufferStatusCompleted) {
        if (err_buf && err_cap) {
            const char *d = ([cb respondsToSelector:@selector(error)] && cb.error && cb.error.localizedDescription)
                                ? cb.error.localizedDescription.UTF8String : "command buffer failed";
            snprintf(err_buf, err_cap, "read_reduce status=%ld: %s", (long)cb.status, d);
        }
        return -1;
    }
    double wall = (double)(t1 - t0) * 1e-6;
    if (out_wall_ms) *out_wall_ms = wall;
    if (out_gpu_exec_ms) {
        double g = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : wall;
        *out_gpu_exec_ms = g;
    }
    return 0;
}

static int dispatch_gpu_write(id<MTLCommandQueue> q, id<MTLComputePipelineState> psoWrite,
                              id<MTLBuffer> buf, uint32_t nvec4,
                              uint32_t nthreads, uint32_t tg_size,
                              char *err_buf, size_t err_cap) {
    id<MTLCommandBuffer> cbw = [q commandBuffer];
    if (!cbw) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "gpu_write: failed to create command buffer");
        return -1;
    }
    id<MTLComputeCommandEncoder> encw = [cbw computeCommandEncoder];
    if (!encw) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "gpu_write: failed to create compute command encoder");
        return -1;
    }
    [encw setComputePipelineState:psoWrite];
    [encw setBuffer:buf offset:0 atIndex:0];
    [encw setBytes:&nvec4 length:sizeof(nvec4) atIndex:1];
    [encw dispatchThreads:MTLSizeMake(nthreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
    [encw endEncoding];
    [cbw commit];
    [cbw waitUntilCompleted];
    if (cbw.status != MTLCommandBufferStatusCompleted) {
        if (err_buf && err_cap) {
            const char *d = ([cbw respondsToSelector:@selector(error)] && cbw.error && cbw.error.localizedDescription)
                                ? cbw.error.localizedDescription.UTF8String : "command buffer failed";
            snprintf(err_buf, err_cap, "gpu_write status=%ld: %s", (long)cbw.status, d);
        }
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("{\"benchmark\": \"slc_handoff\", \"available\": false}\n");
            return 0;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            printf("{\"benchmark\": \"slc_handoff\", \"status\": \"error\", \"error\": \"failed to create command queue\"}\n");
            return 1;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSlcMSL) options:nil error:&err];
        if (!lib) {
            const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown library compile error";
            printf("{\"benchmark\": \"slc_handoff\", \"status\": \"error\", \"error\": ");
            bench_fprint_json_string(stdout, msg);
            printf("}\n");
            return 1;
        }
        id<MTLFunction> fnRead = [lib newFunctionWithName:@"read_reduce"];
        id<MTLFunction> fnWrite = [lib newFunctionWithName:@"gpu_write"];
        if (!fnRead || !fnWrite) {
            printf("{\"benchmark\": \"slc_handoff\", \"status\": \"error\", \"error\": \"missing SLC benchmark kernel functions\"}\n");
            return 1;
        }
        id<MTLComputePipelineState> psoRead = [dev newComputePipelineStateWithFunction:fnRead error:&err];
        if (!psoRead) {
            const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "failed to create read_reduce pipeline";
            printf("{\"benchmark\": \"slc_handoff\", \"status\": \"error\", \"error\": ");
            bench_fprint_json_string(stdout, msg);
            printf("}\n");
            return 1;
        }
        id<MTLComputePipelineState> psoWrite = [dev newComputePipelineStateWithFunction:fnWrite error:&err];
        if (!psoWrite) {
            const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "failed to create gpu_write pipeline";
            printf("{\"benchmark\": \"slc_handoff\", \"status\": \"error\", \"error\": ");
            bench_fprint_json_string(stdout, msg);
            printf("}\n");
            return 1;
        }

        const double full_mb[] = {0.5, 1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128};
        const double quick_mb[] = {0.5, 2, 4, 8, 16, 24, 32, 64};
        const double *mb_list = quick ? quick_mb : full_mb;
        int n_mb = quick ? 8 : 14;

        size_t max_bytes = (size_t)(mb_list[n_mb - 1] * 1024.0 * 1024.0);
        size_t evict_bytes = 64ULL * 1024ULL * 1024ULL;
        uint32_t evict_nvec4 = (uint32_t)(evict_bytes / 16U);
        id<MTLBuffer> buf = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> evict_buf = [dev newBufferWithLength:evict_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sink = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!buf || !evict_buf || !sink) {
            printf("{\"benchmark\": \"slc_handoff\", \"status\": \"error\", \"error\": \"failed to allocate Metal buffers\"}\n");
            return 1;
        }
        memset(evict_buf.contents, 0x5A, evict_bytes);

        uint32_t tg_size = 256;
        uint32_t nthreads = 256 * 256; /* 65536 threads */

        printf("{\n  \"benchmark\": \"slc_handoff\",\n  \"available\": true,\n  \"timing_protocol\": \"warm+cold_64mb_evict_unified_exec_window\",\n  \"records\": [\n");
        volatile uint64_t cpu_sink = 0;
        int any_error = 0;

        for (int i = 0; i < n_mb; i++) {
            double mb = mb_list[i];
            size_t bytes = (size_t)(mb * 1024.0 * 1024.0);
            uint32_t nvec4 = (uint32_t)(bytes / 16U);
            int runs = (mb <= 16.0) ? 7 : 5;
            double cpu2gpu_wall_ms[9], cpu2gpu_exec_ms[9], cpu2gpu_cold_exec_ms[9];
            double gpu2cpu_warm_ms[9], gpu2cpu_cold_ms[9];
            int row_failed = 0;
            char row_err[256] = {0};

            for (int r = 0; r < runs + 2; r++) {
                /* 1. CPU write -> GPU read (warm SLC) */
                cpu_sink ^= cpu_write_shared((uint8_t *)buf.contents, bytes, (uint64_t)r * 131ULL);
                double wms = 0.0, ems = 0.0;
                if (dispatch_read_reduce(q, psoRead, buf, sink, nvec4, nthreads, tg_size, &wms, &ems,
                                         row_err, sizeof(row_err)) != 0) {
                    row_failed = 1;
                    break;
                }
                if (r >= 2) {
                    cpu2gpu_wall_ms[r - 2] = wms;
                    cpu2gpu_exec_ms[r - 2] = ems;
                }

                /* 2. CPU write -> 64 MiB eviction -> GPU read (cold SLC control) */
                cpu_sink ^= cpu_write_shared((uint8_t *)buf.contents, bytes, (uint64_t)r * 257ULL);
                if (dispatch_read_reduce(q, psoRead, evict_buf, sink, evict_nvec4, nthreads, tg_size, NULL, NULL,
                                         row_err, sizeof(row_err)) != 0) {
                    row_failed = 1;
                    break;
                }
                double cold_ems = 0.0;
                if (dispatch_read_reduce(q, psoRead, buf, sink, nvec4, nthreads, tg_size, NULL, &cold_ems,
                                         row_err, sizeof(row_err)) != 0) {
                    row_failed = 1;
                    break;
                }
                if (r >= 2) cpu2gpu_cold_exec_ms[r - 2] = cold_ems;

                /* 3. GPU write -> CPU read (warm SLC) */
                if (dispatch_gpu_write(q, psoWrite, buf, nvec4, nthreads, tg_size,
                                       row_err, sizeof(row_err)) != 0) {
                    row_failed = 1;
                    break;
                }
                uint64_t c0 = bench_now_ns();
                cpu_sink ^= cpu_read_shared((const uint8_t *)buf.contents, bytes);
                uint64_t c1 = bench_now_ns();
                if (r >= 2) gpu2cpu_warm_ms[r - 2] = (double)(c1 - c0) * 1e-6;

                /* 4. GPU write -> 64 MiB eviction -> CPU read (cold SLC control) */
                if (dispatch_gpu_write(q, psoWrite, buf, nvec4, nthreads, tg_size,
                                       row_err, sizeof(row_err)) != 0) {
                    row_failed = 1;
                    break;
                }
                if (dispatch_read_reduce(q, psoRead, evict_buf, sink, evict_nvec4, nthreads, tg_size, NULL, NULL,
                                         row_err, sizeof(row_err)) != 0) {
                    row_failed = 1;
                    break;
                }
                cpu_sink ^= cpu_read_shared((const uint8_t *)evict_buf.contents, evict_bytes);
                uint64_t c2 = bench_now_ns();
                cpu_sink ^= cpu_read_shared((const uint8_t *)buf.contents, bytes);
                uint64_t c3 = bench_now_ns();
                if (r >= 2) gpu2cpu_cold_ms[r - 2] = (double)(c3 - c2) * 1e-6;
            }

            if (row_failed) {
                any_error = 1;
                printf("%s    {\"size_mb\": %.1f, \"status\": \"error\", "
                       "\"gpu_read_after_cpu_write_ms\": null, \"gpu_read_gbps\": null, "
                       "\"gpu_read_exec_ms\": null, \"gpu_read_exec_gbps\": null, "
                       "\"gpu_read_cold_exec_ms\": null, \"gpu_read_cold_gbps\": null, "
                       "\"cpu_read_after_gpu_write_ms\": null, \"cpu_read_gbps\": null, "
                       "\"cpu_read_cold_ms\": null, \"cpu_read_cold_gbps\": null, \"error\": ",
                       (i > 0 ? ",\n" : ""), mb);
                bench_fprint_json_string(stdout, row_err);
                printf("}");
                break;
            }

            double med_c2g_w, med_c2g_e, med_c2g_c, med_g2c_w, med_g2c_c, p10, p90;
            bench_stats_ms(cpu2gpu_wall_ms, runs, &med_c2g_w, &p10, &p90);
            bench_stats_ms(cpu2gpu_exec_ms, runs, &med_c2g_e, &p10, &p90);
            bench_stats_ms(cpu2gpu_cold_exec_ms, runs, &med_c2g_c, &p10, &p90);
            bench_stats_ms(gpu2cpu_warm_ms, runs, &med_g2c_w, &p10, &p90);
            bench_stats_ms(gpu2cpu_cold_ms, runs, &med_g2c_c, &p10, &p90);

            printf("%s    {\"size_mb\": %.1f, \"status\": \"ok\", "
                   "\"gpu_read_after_cpu_write_ms\": %.4f, \"gpu_read_gbps\": %.2f, "
                   "\"gpu_read_exec_ms\": %.4f, \"gpu_read_exec_gbps\": %.2f, "
                   "\"gpu_read_cold_exec_ms\": %.4f, \"gpu_read_cold_gbps\": %.2f, "
                   "\"cpu_read_after_gpu_write_ms\": %.4f, \"cpu_read_gbps\": %.2f, "
                   "\"cpu_read_cold_ms\": %.4f, \"cpu_read_cold_gbps\": %.2f}",
                   (i > 0 ? ",\n" : ""), mb,
                   med_c2g_w, safe_gbps(bytes, med_c2g_w),
                   med_c2g_e, safe_gbps(bytes, med_c2g_e),
                   med_c2g_c, safe_gbps(bytes, med_c2g_c),
                   med_g2c_w, safe_gbps(bytes, med_g2c_w),
                   med_g2c_c, safe_gbps(bytes, med_g2c_c));
        }
        printf("\n  ],\n  \"sink\": %llu,\n  \"status\": \"%s\"",
               (unsigned long long)cpu_sink, any_error ? "error" : "ok");
        if (any_error) {
            printf(",\n  \"error\": \"one or more SLC handoff Metal command buffers failed\"");
        }
        printf("\n}\n");
        return any_error ? 1 : 0;
    }
}
