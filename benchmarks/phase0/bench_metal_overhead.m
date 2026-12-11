#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bench_common.h"
#include <string.h>

extern void bench_fprint_json_string(FILE *fp, const char *s);

static const char *kTrivialMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void noop_kernel(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid == 0) out[0] = out[0] + 1;\n"
    "}\n";

static int emit_cb_error_json(const char *stage, id<MTLCommandBuffer> cb, const char *fallback) {
    char buf[512];
    const char *detail = fallback ? fallback : "command buffer failed";
    if (cb) {
        if ([cb respondsToSelector:@selector(error)] && cb.error && cb.error.localizedDescription) {
            snprintf(buf, sizeof(buf), "%s: %s (status=%ld: %s)",
                     stage ? stage : "metal_overhead",
                     detail,
                     (long)cb.status,
                     cb.error.localizedDescription.UTF8String);
        } else {
            snprintf(buf, sizeof(buf), "%s: %s (status=%ld)",
                     stage ? stage : "metal_overhead",
                     detail,
                     (long)cb.status);
        }
    } else {
        snprintf(buf, sizeof(buf), "%s: %s", stage ? stage : "metal_overhead", detail);
    }
    printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": ");
    bench_fprint_json_string(stdout, buf);
    printf("}\n");
    return 1;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--fingerprint") == 0) {
        bench_print_fingerprint_json(stdout);
        printf("\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("{\"benchmark\": \"metal_overhead\", \"available\": false}\n");
            return 0;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": \"failed to create command queue\"}\n");
            return 1;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kTrivialMSL) options:nil error:&err];
        if (!lib) {
            const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown library compile error";
            printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": ");
            bench_fprint_json_string(stdout, msg);
            printf("}\n");
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"noop_kernel"];
        if (!fn) {
            printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": \"missing noop_kernel function\"}\n");
            return 1;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "failed to create compute pipeline";
            printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": ");
            bench_fprint_json_string(stdout, msg);
            printf("}\n");
            return 1;
        }
        id<MTLBuffer> buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!buf) {
            printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": \"failed to allocate Metal buffer\"}\n");
            return 1;
        }

        /* Warmup */
        for (int i = 0; i < 10; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (!cb) return emit_cb_error_json("warmup", nil, "failed to create command buffer");
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return emit_cb_error_json("warmup", cb, "failed to create compute command encoder");
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                return emit_cb_error_json("warmup", cb, "command buffer failed");
            }
        }

        const int N = 50;
        double submit_ms[50];
        for (int i = 0; i < N; i++) {
            uint64_t t0 = bench_now_ns();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (!cb) return emit_cb_error_json("single_cb", nil, "failed to create command buffer");
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return emit_cb_error_json("single_cb", cb, "failed to create compute command encoder");
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t t1 = bench_now_ns();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                return emit_cb_error_json("single_cb", cb, "command buffer failed");
            }
            submit_ms[i] = (double)(t1 - t0) * 1e-6;
        }
        double sub_med, sub_p10, sub_p90;
        bench_stats_ms(submit_ms, N, &sub_med, &sub_p10, &sub_p90);

        /* Batched pipelined submit (16 command buffers in flight) */
        double pipe_ms[20];
        for (int r = 0; r < 20; r++) {
            uint64_t t0 = bench_now_ns();
            id<MTLCommandBuffer> cbs[16];
            for (int k = 0; k < 16; k++) cbs[k] = nil;
            for (int k = 0; k < 16; k++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (!cb) {
                    if (k > 0) [cbs[k - 1] waitUntilCompleted];
                    return emit_cb_error_json("pipelined_16cb", nil, "failed to create command buffer");
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) {
                    if (k > 0) [cbs[k - 1] waitUntilCompleted];
                    return emit_cb_error_json("pipelined_16cb", cb, "failed to create compute command encoder");
                }
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [cb commit];
                cbs[k] = cb;
            }
            [cbs[15] waitUntilCompleted];
            uint64_t t1 = bench_now_ns();
            for (int k = 0; k < 16; k++) {
                if (cbs[k].status != MTLCommandBufferStatusCompleted &&
                    cbs[k].status != MTLCommandBufferStatusError) {
                    [cbs[k] waitUntilCompleted];
                }
                if (cbs[k].status != MTLCommandBufferStatusCompleted) {
                    return emit_cb_error_json("pipelined_16cb", cbs[k], "command buffer failed");
                }
            }
            pipe_ms[r] = ((double)(t1 - t0) * 1e-6) / 16.0;
        }
        double pipe_med, pipe_p10, pipe_p90;
        bench_stats_ms(pipe_ms, 20, &pipe_med, &pipe_p10, &pipe_p90);

        /* MTLSharedEvent GPU->CPU notify + CPU->GPU wait */
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        MTLSharedEventListener *listener = [[MTLSharedEventListener alloc] init];
        if (!ev || !listener) {
            printf("{\"benchmark\": \"metal_overhead\", \"status\": \"error\", \"error\": \"failed to create MTLSharedEvent\"}\n");
            return 1;
        }
        double ev_ms[30];
        for (int i = 0; i < 30; i++) {
            uint64_t val = (uint64_t)(i + 1);
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [ev notifyListener:listener atValue:val block:^(id<MTLSharedEvent> e, uint64_t v) {
                (void)e; (void)v;
                dispatch_semaphore_signal(sem);
            }];
            uint64_t t0 = bench_now_ns();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (!cb) return emit_cb_error_json("shared_event", nil, "failed to create command buffer");
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return emit_cb_error_json("shared_event", cb, "failed to create compute command encoder");
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb encodeSignalEvent:ev value:val];
            [cb commit];
            dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC);
            long wait_rc = dispatch_semaphore_wait(sem, timeout);
            uint64_t t1 = bench_now_ns();
            [cb waitUntilCompleted];
            if (wait_rc != 0) {
                return emit_cb_error_json("shared_event", cb, "timed out waiting for MTLSharedEvent signal");
            }
            if (cb.status != MTLCommandBufferStatusCompleted) {
                return emit_cb_error_json("shared_event", cb, "command buffer failed");
            }
            ev_ms[i] = (double)(t1 - t0) * 1e-6;
        }
        double ev_med, ev_p10, ev_p90;
        bench_stats_ms(ev_ms, 30, &ev_med, &ev_p10, &ev_p90);

        printf("{\n  \"benchmark\": \"metal_overhead\",\n  \"available\": true,\n  \"status\": \"ok\",\n");
        printf("  \"single_cb_wait_ms\": {\"median\": %.4f, \"p10\": %.4f, \"p90\": %.4f},\n",
               sub_med, sub_p10, sub_p90);
        printf("  \"pipelined_16cb_amortized_ms\": {\"median\": %.4f, \"p10\": %.4f, \"p90\": %.4f},\n",
               pipe_med, pipe_p10, pipe_p90);
        printf("  \"shared_event_gpu_to_cpu_ms\": {\"median\": %.4f, \"p10\": %.4f, \"p90\": %.4f}\n",
               ev_med, ev_p10, ev_p90);
        printf("}\n");
    }
    return 0;
}
