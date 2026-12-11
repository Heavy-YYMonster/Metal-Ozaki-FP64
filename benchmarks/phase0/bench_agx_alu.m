#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bench_common.h"

extern void bench_fprint_json_string(FILE *fp, const char *s);

/* Measure AGX ALU instruction & arithmetic-op throughput with 8 independent chains per thread
 * (each outer iteration runs 64 dependent steps across 8 chains). */
static const char *kAluMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define STEP8_FMA(a,b,c) a=fma(a,b,c); a=fma(a,b,c); a=fma(a,b,c); a=fma(a,b,c); a=fma(a,b,c); a=fma(a,b,c); a=fma(a,b,c); a=fma(a,b,c);\n"
    "#define STEP8_MAD(a,b,c) a=a*b+c; a=a*b+c; a=a*b+c; a=a*b+c; a=a*b+c; a=a*b+c; a=a*b+c; a=a*b+c;\n"
    "#define STEP8_MULHI_U32(a,b) a=mulhi(a,b); a=mulhi(a,b); a=mulhi(a,b); a=mulhi(a,b); a=mulhi(a,b); a=mulhi(a,b); a=mulhi(a,b); a=mulhi(a,b);\n"
    "#define STEP8_MULHI_ADD(a,b,c) a=mulhi(a,b)+c; a=mulhi(a,b)+c; a=mulhi(a,b)+c; a=mulhi(a,b)+c; a=mulhi(a,b)+c; a=mulhi(a,b)+c; a=mulhi(a,b)+c; a=mulhi(a,b)+c;\n"
    "\n"
    "kernel void k_fp32_fma(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
    "    float b = in[gid & 255u], c = in[(gid + 17u) & 255u];\n"
    "    float a0=b+1.0f, a1=b+2.0f, a2=b+3.0f, a3=b+4.0f, a4=b+5.0f, a5=b+6.0f, a6=b+7.0f, a7=b+8.0f;\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        STEP8_FMA(a0,b,c) STEP8_FMA(a1,b,c) STEP8_FMA(a2,b,c) STEP8_FMA(a3,b,c)\n"
    "        STEP8_FMA(a4,b,c) STEP8_FMA(a5,b,c) STEP8_FMA(a6,b,c) STEP8_FMA(a7,b,c)\n"
    "    }\n"
    "    out[gid] = a0+a1+a2+a3+a4+a5+a6+a7;\n"
    "}\n"
    "kernel void k_int16_mad(device const short *in [[buffer(0)]], device int *out [[buffer(1)]], constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
    "    short b = in[gid & 255u] | 1, c = in[(gid + 17u) & 255u];\n"
    "    short a0=b+1, a1=b+2, a2=b+3, a3=b+4, a4=b+5, a5=b+6, a6=b+7, a7=b+8;\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        STEP8_MAD(a0,b,c) STEP8_MAD(a1,b,c) STEP8_MAD(a2,b,c) STEP8_MAD(a3,b,c)\n"
    "        STEP8_MAD(a4,b,c) STEP8_MAD(a5,b,c) STEP8_MAD(a6,b,c) STEP8_MAD(a7,b,c)\n"
    "    }\n"
    "    out[gid] = (int)a0+a1+a2+a3+a4+a5+a6+a7;\n"
    "}\n"
    "kernel void k_int32_mad(device const int *in [[buffer(0)]], device int *out [[buffer(1)]], constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
    "    int b = in[gid & 255u] | 1, c = in[(gid + 17u) & 255u];\n"
    "    int a0=b+1, a1=b+2, a2=b+3, a3=b+4, a4=b+5, a5=b+6, a6=b+7, a7=b+8;\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        STEP8_MAD(a0,b,c) STEP8_MAD(a1,b,c) STEP8_MAD(a2,b,c) STEP8_MAD(a3,b,c)\n"
    "        STEP8_MAD(a4,b,c) STEP8_MAD(a5,b,c) STEP8_MAD(a6,b,c) STEP8_MAD(a7,b,c)\n"
    "    }\n"
    "    out[gid] = a0+a1+a2+a3+a4+a5+a6+a7;\n"
    "}\n"
    "kernel void k_uint32_mulhi(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
    "    uint b = in[gid & 255u];\n"
    "    uint a0=0xF0000000u+(gid&255u), a1=0xF1000000u+(gid&255u), a2=0xF2000000u+(gid&255u), a3=0xF3000000u+(gid&255u);\n"
    "    uint a4=0xF4000000u+(gid&255u), a5=0xF5000000u+(gid&255u), a6=0xF6000000u+(gid&255u), a7=0xF7000000u+(gid&255u);\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        STEP8_MULHI_U32(a0,b) STEP8_MULHI_U32(a1,b) STEP8_MULHI_U32(a2,b) STEP8_MULHI_U32(a3,b)\n"
    "        STEP8_MULHI_U32(a4,b) STEP8_MULHI_U32(a5,b) STEP8_MULHI_U32(a6,b) STEP8_MULHI_U32(a7,b)\n"
    "    }\n"
    "    out[gid] = a0^a1^a2^a3^a4^a5^a6^a7;\n"
    "}\n"
    "kernel void k_int32_mulhi_add(device const int *in [[buffer(0)]], device int *out [[buffer(1)]], constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
    "    int b = in[gid & 255u] | 0x13579bdf, c = in[(gid + 17u) & 255u];\n"
    "    int a0=b+1, a1=b+2, a2=b+3, a3=b+4, a4=b+5, a5=b+6, a6=b+7, a7=b+8;\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        STEP8_MULHI_ADD(a0,b,c) STEP8_MULHI_ADD(a1,b,c) STEP8_MULHI_ADD(a2,b,c) STEP8_MULHI_ADD(a3,b,c)\n"
    "        STEP8_MULHI_ADD(a4,b,c) STEP8_MULHI_ADD(a5,b,c) STEP8_MULHI_ADD(a6,b,c) STEP8_MULHI_ADD(a7,b,c)\n"
    "    }\n"
    "    out[gid] = a0+a1+a2+a3+a4+a5+a6+a7;\n"
    "}\n"
    "kernel void k_i32_f32_cvt(device const int *in [[buffer(0)]], device int *out [[buffer(1)]], constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
    "    int x0=in[gid & 255u], x1=x0+1, x2=x0+2, x3=x0+3, x4=x0+4, x5=x0+5, x6=x0+6, x7=x0+7;\n"
    "    float f0=float(x0), f1=float(x1), f2=float(x2), f3=float(x3), f4=float(x4), f5=float(x5), f6=float(x6), f7=float(x7);\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        for (uint j = 0; j < 8; j++) {\n"
    "            x0 = int(f0) + 1; f0 = float(x0);\n"
    "            x1 = int(f1) + 1; f1 = float(x1);\n"
    "            x2 = int(f2) + 1; f2 = float(x2);\n"
    "            x3 = int(f3) + 1; f3 = float(x3);\n"
    "            x4 = int(f4) + 1; f4 = float(x4);\n"
    "            x5 = int(f5) + 1; f5 = float(x5);\n"
    "            x6 = int(f6) + 1; f6 = float(x6);\n"
    "            x7 = int(f7) + 1; f7 = float(x7);\n"
    "        }\n"
    "    }\n"
    "    out[gid] = x0+x1+x2+x3+x4+x5+x6+x7;\n"
    "}\n";

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("{\"benchmark\": \"agx_alu\", \"available\": false}\n");
            return 0;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            printf("{\"benchmark\": \"agx_alu\", \"status\": \"error\", \"error\": \"failed to create command queue\"}\n");
            return 1;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kAluMSL) options:opts error:&err];
        if (!lib) {
            const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown library compile error";
            printf("{\"benchmark\": \"agx_alu\", \"status\": \"error\", \"error\": ");
            bench_fprint_json_string(stdout, msg);
            printf("}\n");
            return 1;
        }

        const uint32_t nthreads = 131072U;
        const uint32_t iters = quick ? 400U : 1200U;

        id<MTLBuffer> in_f = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> in_i = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> in_u = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_b = [dev newBufferWithLength:(size_t)nthreads * 4U options:MTLResourceStorageModeShared];
        if (!in_f || !in_i || !in_u || !out_b) {
            printf("{\"benchmark\": \"agx_alu\", \"status\": \"error\", \"error\": \"failed to allocate Metal buffers\"}\n");
            return 1;
        }
        float *pf = (float *)in_f.contents;
        int32_t *pi = (int32_t *)in_i.contents;
        uint32_t *pu = (uint32_t *)in_u.contents;
        for (int i = 0; i < 256; i++) {
            pf[i] = 0.9999f + 1e-5f * (float)i;
            pi[i] = 0x1234567 + i * 13;
            pu[i] = 0xFFFFFFFFu - (uint32_t)(i & 3);
        }

        struct {
            const char *name;
            const char *fn;
            id<MTLBuffer> in_buf;
            double insts_per_iter;
            double arith_ops_per_iter;
        } specs[] = {
            {"fp32_fma",        "k_fp32_fma",        in_f,  64.0, 128.0},
            {"int16_mad",       "k_int16_mad",       in_i,  64.0, 128.0},
            {"int32_mad",       "k_int32_mad",       in_i,  64.0, 128.0},
            {"uint32_mulhi",    "k_uint32_mulhi",    in_u,  64.0,  64.0},
            {"int32_mulhi_add", "k_int32_mulhi_add", in_i, 128.0, 128.0},
            {"i32_f32_cvt",     "k_i32_f32_cvt",     in_i, 192.0, 128.0},
        };
        int nspecs = (int)(sizeof(specs) / sizeof(specs[0]));

        printf("{\n  \"benchmark\": \"agx_alu\",\n  \"available\": true,\n  \"records\": [\n");
        double base_ginst = 0.0;
        int have_base_ginst = 0;
        int emitted_count = 0;
        int any_error = 0;
        for (int si = 0; si < nspecs; si++) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(specs[si].fn)];
            if (!fn) {
                fprintf(stderr, "Missing kernel function %s\n", specs[si].fn);
                any_error = 1;
                printf("%s    {\"op\": \"%s\", \"status\": \"error\", \"median_ms\": null, \"p10_ms\": null, \"p90_ms\": null, "
                       "\"ginst_s\": null, \"arith_gops\": null, \"gops\": null, "
                       "\"rel_inst_to_fp32_fma\": null, \"rel_to_fp32_fma\": null, \"error\": \"missing kernel function\"}",
                       (emitted_count > 0 ? ",\n" : ""), specs[si].name);
                emitted_count++;
                continue;
            }
            err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                const char *msg = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown pipeline error";
                fprintf(stderr, "Failed PSO %s: %s\n", specs[si].fn, msg);
                any_error = 1;
                printf("%s    {\"op\": \"%s\", \"status\": \"error\", \"median_ms\": null, \"p10_ms\": null, \"p90_ms\": null, "
                       "\"ginst_s\": null, \"arith_gops\": null, \"gops\": null, "
                       "\"rel_inst_to_fp32_fma\": null, \"rel_to_fp32_fma\": null, \"error\": ",
                       (emitted_count > 0 ? ",\n" : ""), specs[si].name);
                bench_fprint_json_string(stdout, msg);
                printf("}");
                emitted_count++;
                continue;
            }
            int op_failed = 0;
            char op_err[256] = {0};
            /* Warmup */
            for (int w = 0; w < 2; w++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (!cb) {
                    snprintf(op_err, sizeof(op_err), "warmup: failed to create command buffer");
                    op_failed = 1;
                    break;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) {
                    snprintf(op_err, sizeof(op_err), "warmup: failed to create compute command encoder");
                    op_failed = 1;
                    break;
                }
                [enc setComputePipelineState:pso];
                [enc setBuffer:specs[si].in_buf offset:0 atIndex:0];
                [enc setBuffer:out_b offset:0 atIndex:1];
                [enc setBytes:&iters length:sizeof(iters) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nthreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    const char *d = ([cb respondsToSelector:@selector(error)] && cb.error && cb.error.localizedDescription)
                                        ? cb.error.localizedDescription.UTF8String : "command buffer failed";
                    snprintf(op_err, sizeof(op_err), "warmup status=%ld: %s", (long)cb.status, d);
                    op_failed = 1;
                    break;
                }
            }

            double samples[7];
            for (int r = 0; r < 7 && !op_failed; r++) {
                uint64_t t0 = bench_now_ns();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (!cb) {
                    snprintf(op_err, sizeof(op_err), "timed: failed to create command buffer");
                    op_failed = 1;
                    break;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) {
                    snprintf(op_err, sizeof(op_err), "timed: failed to create compute command encoder");
                    op_failed = 1;
                    break;
                }
                [enc setComputePipelineState:pso];
                [enc setBuffer:specs[si].in_buf offset:0 atIndex:0];
                [enc setBuffer:out_b offset:0 atIndex:1];
                [enc setBytes:&iters length:sizeof(iters) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nthreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t t1 = bench_now_ns();
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    const char *d = ([cb respondsToSelector:@selector(error)] && cb.error && cb.error.localizedDescription)
                                        ? cb.error.localizedDescription.UTF8String : "command buffer failed";
                    snprintf(op_err, sizeof(op_err), "timed status=%ld: %s", (long)cb.status, d);
                    op_failed = 1;
                    break;
                }
                samples[r] = (double)(t1 - t0) * 1e-6;
            }
            if (op_failed) {
                any_error = 1;
                printf("%s    {\"op\": \"%s\", \"status\": \"error\", \"median_ms\": null, \"p10_ms\": null, \"p90_ms\": null, "
                       "\"ginst_s\": null, \"arith_gops\": null, \"gops\": null, "
                       "\"rel_inst_to_fp32_fma\": null, \"rel_to_fp32_fma\": null, \"error\": ",
                       (emitted_count > 0 ? ",\n" : ""), specs[si].name);
                bench_fprint_json_string(stdout, op_err);
                printf("}");
                emitted_count++;
                continue;
            }
            double med, p10, p90;
            bench_stats_ms(samples, 7, &med, &p10, &p90);
            double ginst_s = (med > 0.0)
                ? (((double)nthreads * (double)iters * specs[si].insts_per_iter) / (med * 1e6))
                : 0.0;
            double arith_gops = (med > 0.0)
                ? (((double)nthreads * (double)iters * specs[si].arith_ops_per_iter) / (med * 1e6))
                : 0.0;
            if (si == 0 && ginst_s > 0.0) {
                base_ginst = ginst_s;
                have_base_ginst = 1;
            }

            printf("%s    {\"op\": \"%s\", \"status\": \"ok\", \"median_ms\": %.3f, \"p10_ms\": %.3f, \"p90_ms\": %.3f, "
                   "\"ginst_s\": %.2f, \"arith_gops\": %.2f, \"gops\": %.2f, ",
                   (emitted_count > 0 ? ",\n" : ""), specs[si].name, med, p10, p90,
                   ginst_s, arith_gops, ginst_s);
            if (have_base_ginst && base_ginst > 0.0) {
                double rel_inst = ginst_s / base_ginst;
                printf("\"rel_inst_to_fp32_fma\": %.3f, \"rel_to_fp32_fma\": %.3f}", rel_inst, rel_inst);
            } else {
                printf("\"rel_inst_to_fp32_fma\": null, \"rel_to_fp32_fma\": null}");
            }
            emitted_count++;
        }
        printf("\n  ],\n  \"status\": \"%s\"", any_error ? "error" : "ok");
        if (any_error) {
            printf(",\n  \"error\": \"one or more AGX ALU kernel dispatches failed\"");
        }
        printf("\n}\n");
        return any_error ? 1 : 0;
    }
}
