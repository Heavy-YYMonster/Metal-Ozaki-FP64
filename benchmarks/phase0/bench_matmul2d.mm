#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bench_common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" void bench_fprint_json_string(FILE *fp, const char *s);

static std::string make_matmul_shader(const char *lhs_type, const char *rhs_type, const char *dst_type,
                                      int sm, int sn, int nsg, bool trans_r, bool is_packed_fp8) {
    char buf[4096];
    const char *extra_hdr = is_packed_fp8 ? "#include <metal_packed_numeric>\n" : "";
    const char *lhs_ptr = is_packed_fp8 ? "uchar" : lhs_type;
    const char *rhs_ptr = is_packed_fp8 ? "uchar" : rhs_type;
    const char *slice_b = trans_r ? "B.slice(0, (int)(tgid.x * SN))" : "B.slice((int)(tgid.x * SN), 0)";
    const char *b_ext   = trans_r ? "dextents<int32_t, 2>(K, N)" : "dextents<int32_t, 2>(N, K)";

    snprintf(buf, sizeof(buf),
             "#include <metal_stdlib>\n"
             "#include <metal_tensor>\n"
             "%s"
             "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
             "using namespace metal;\n"
             "using namespace mpp::tensor_ops;\n"
             "kernel void run_matmul(\n"
             "    device %s *A_ptr [[buffer(0)]],\n"
             "    device %s *B_ptr [[buffer(1)]],\n"
             "    device %s *C_ptr [[buffer(2)]],\n"
             "    constant int &M [[buffer(3)]],\n"
             "    constant int &N [[buffer(4)]],\n"
             "    constant int &K [[buffer(5)]],\n"
             "    uint2 tgid [[threadgroup_position_in_grid]])\n"
             "{\n"
             "    constexpr int SM = %d;\n"
             "    constexpr int SN = %d;\n"
             "    auto A = tensor<device %s, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));\n"
             "    auto B = tensor<device %s, dextents<int32_t, 2>, tensor_inline>(B_ptr, %s);\n"
             "    auto C = tensor<device %s, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));\n"
             "    constexpr auto desc = matmul2d_descriptor(SM, SN, static_cast<int>(dynamic_extent), false, %s, false);\n"
             "    matmul2d<desc, execution_simdgroups<%d>> op;\n"
             "    auto mA = A.slice(0, (int)(tgid.y * SM));\n"
             "    auto mB = %s;\n"
             "    auto mC = C.slice((int)(tgid.x * SN), (int)(tgid.y * SM));\n"
             "    op.run(mA, mB, mC);\n"
             "}\n",
             extra_hdr, lhs_ptr, rhs_ptr, dst_type,
             sm, sn, lhs_type, rhs_type, b_ext, dst_type,
             trans_r ? "true" : "false", nsg, slice_b);
    return std::string(buf);
}

static id<MTLComputePipelineState> compile_pso(id<MTLDevice> dev, const std::string &src,
                                               MTLLanguageVersion lang_ver, std::string &err_out) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = lang_ver;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
    if (!lib) {
        err_out = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown library compile error";
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"run_matmul"];
    if (!fn) {
        err_out = "missing run_matmul function";
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        err_out = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown pipeline creation error";
        return nil;
    }
    return pso;
}

static std::string format_cb_error(const char *prefix, id<MTLCommandBuffer> cb) {
    std::string msg = prefix ? prefix : "Metal command buffer failed";
    if (cb) {
        msg += " (status=" + std::to_string((long)cb.status) + ")";
        if ([cb respondsToSelector:@selector(error)]) {
            NSError *cb_err = cb.error;
            if (cb_err && cb_err.localizedDescription) {
                msg += ": ";
                msg += cb_err.localizedDescription.UTF8String;
            }
        }
    }
    return msg;
}

static double run_timed_gemm(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                             id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufC,
                             int M, int N, int K, int sm, int sn, int nsg,
                             double *out_p10, double *out_p90, double single_warmup_cap_ms,
                             std::string *out_err = nullptr) {
    if (!q) {
        if (out_err) *out_err = "null Metal command queue";
        if (out_p10) *out_p10 = -1.0;
        if (out_p90) *out_p90 = -1.0;
        return -1.0;
    }
    NSUInteger sgw = pso ? pso.threadExecutionWidth : 0;
    MTLSize tg = MTLSizeMake((NSUInteger)(N + sn - 1) / (NSUInteger)sn,
                             (NSUInteger)(M + sm - 1) / (NSUInteger)sm, 1);
    MTLSize tpg = MTLSizeMake(sgw * (NSUInteger)nsg, 1, 1);

    /* Warmup */
    uint64_t w0 = bench_now_ns();
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) {
            if (out_err) *out_err = "failed to create warmup Metal command buffer";
            if (out_p10) *out_p10 = -1.0;
            if (out_p90) *out_p90 = -1.0;
            return -1.0;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            if (out_err) *out_err = "failed to create warmup Metal compute command encoder";
            if (out_p10) *out_p10 = -1.0;
            if (out_p90) *out_p90 = -1.0;
            return -1.0;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBuffer:bufC offset:0 atIndex:2];
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&N length:sizeof(N) atIndex:4];
        [enc setBytes:&K length:sizeof(K) atIndex:5];
        [enc dispatchThreadgroups:tg threadsPerThreadgroup:tpg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (out_err) *out_err = format_cb_error("warmup command buffer failed", cb);
            if (out_p10) *out_p10 = -1.0;
            if (out_p90) *out_p90 = -1.0;
            return -1.0;
        }
    }
    uint64_t w1 = bench_now_ns();
    double warmup_ms = (double)(w1 - w0) * 1e-6;

    int runs = (warmup_ms > single_warmup_cap_ms) ? 2 : ((warmup_ms > 15.0) ? 4 : 7);
    double samples[8];
    for (int r = 0; r < runs; r++) {
        uint64_t t0 = bench_now_ns();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) {
            if (out_err) *out_err = "failed to create timed Metal command buffer";
            if (out_p10) *out_p10 = -1.0;
            if (out_p90) *out_p90 = -1.0;
            return -1.0;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            if (out_err) *out_err = "failed to create timed Metal compute command encoder";
            if (out_p10) *out_p10 = -1.0;
            if (out_p90) *out_p90 = -1.0;
            return -1.0;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBuffer:bufC offset:0 atIndex:2];
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&N length:sizeof(N) atIndex:4];
        [enc setBytes:&K length:sizeof(K) atIndex:5];
        [enc dispatchThreadgroups:tg threadsPerThreadgroup:tpg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = bench_now_ns();
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (out_err) *out_err = format_cb_error("timed command buffer failed", cb);
            if (out_p10) *out_p10 = -1.0;
            if (out_p90) *out_p90 = -1.0;
            return -1.0;
        }
        samples[r] = (double)(t1 - t0) * 1e-6;
    }
    double med = 0.0;
    bench_stats_ms(samples, runs, &med, out_p10, out_p90);
    return med;
}

static inline uint16_t i8_to_fp16_bits(int v) {
    if (v == 0) return 0u;
    float fv = (float)v;
    uint32_t u32 = 0;
    memcpy(&u32, &fv, sizeof(u32));
    uint16_t sign = (uint16_t)((u32 >> 16) & 0x8000u);
    int exp = (int)((u32 >> 23) & 0xFFu) - 127 + 15;
    uint16_t mant = (uint16_t)((u32 >> 13) & 0x3FFu);
    return (uint16_t)(sign | ((uint16_t)exp << 10) | mant);
}

static inline uint16_t i8_to_bf16_bits(int v) {
    float fv = (float)v;
    uint32_t u32 = 0;
    memcpy(&u32, &fv, sizeof(u32));
    return (uint16_t)(u32 >> 16);
}

static inline uint8_t i8_to_fp8_e4m3_bits(int v) {
    switch (v) {
        case -2: return 0xC0u;
        case -1: return 0xB8u;
        case  0: return 0x00u;
        case  1: return 0x38u;
        case  2: return 0x40u;
        default: return 0x00u;
    }
}

struct LowbitProbeResult {
    const char *name;
    int K;
    int64_t expected_i64;
    int32_t observed_i32_0;
    int64_t max_abs_err;
    int mismatch_count;
    bool all_exact;
    bool gpu_ok;
    std::string error;
};

static LowbitProbeResult run_int8_lowbit_case(
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufC,
    int M, int N, int K, int sm, int sn, int nsg,
    const char *name) {
    int8_t *pA = (int8_t *)bufA.contents;
    int8_t *pB = (int8_t *)bufB.contents;
    int32_t *pC = (int32_t *)bufC.contents;
    memset(pC, 0, (size_t)M * (size_t)N * sizeof(int32_t));

    for (int i = 0; i < M; i++) {
        int8_t *arow = &pA[(size_t)i * (size_t)K];
        if (strcmp(name, "k1024_boundary_exact") == 0) {
            for (int k = 0; k < 1023; k++) arow[k] = (int8_t)-128;
            arow[1023] = (int8_t)1;
        } else if (strcmp(name, "k1025_pow2_24_plus_1") == 0) {
            for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
            arow[1024] = (int8_t)1;
        } else if (strcmp(name, "k4096_zpad_pow2_24_plus_1") == 0) {
            for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
            arow[1024] = (int8_t)1;
            for (int k = 1025; k < K; k++) arow[k] = (int8_t)0;
        } else if (strcmp(name, "k2048_mixed_sign_cancel") == 0) {
            for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
            arow[1024] = (int8_t)1;
            for (int k = 1025; k < K; k++) arow[k] = (int8_t)-128;
        } else if (strcmp(name, "k4096_mixed_sign_varying") == 0) {
            for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
            arow[1024] = (int8_t)((i % 7) + 1);
            for (int k = 1025; k < 2048; k++) arow[k] = (int8_t)-128;
            for (int k = 2048; k < 3072; k++) arow[k] = (int8_t)127;
            for (int k = 3072; k < K; k++) arow[k] = (int8_t)127;
        } else {
            for (int k = 0; k < K; k++) arow[k] = (int8_t)-127;
        }
    }

    for (int j = 0; j < N; j++) {
        int8_t *bcol = &pB[(size_t)j * (size_t)K];
        if (strcmp(name, "k1024_boundary_exact") == 0) {
            for (int k = 0; k < 1023; k++) bcol[k] = (int8_t)-128;
            bcol[1023] = (int8_t)1;
        } else if (strcmp(name, "k1025_pow2_24_plus_1") == 0) {
            for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
            bcol[1024] = (int8_t)1;
        } else if (strcmp(name, "k4096_zpad_pow2_24_plus_1") == 0) {
            for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
            bcol[1024] = (int8_t)1;
            for (int k = 1025; k < K; k++) bcol[k] = (int8_t)0;
        } else if (strcmp(name, "k2048_mixed_sign_cancel") == 0) {
            for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
            bcol[1024] = (int8_t)1;
            for (int k = 1025; k < K; k++) bcol[k] = (int8_t)127;
        } else if (strcmp(name, "k4096_mixed_sign_varying") == 0) {
            for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
            bcol[1024] = (int8_t)1;
            for (int k = 1025; k < 2048; k++) bcol[k] = (int8_t)127;
            for (int k = 2048; k < 3072; k++) bcol[k] = (int8_t)-127;
            for (int k = 3072; k < K; k++) bcol[k] = (int8_t)127;
        } else {
            for (int k = 0; k < K; k++) bcol[k] = (int8_t)127;
        }
    }

    double p10 = 0.0, p90 = 0.0;
    std::string probe_err;
    double pms = run_timed_gemm(q, pso, bufA, bufB, bufC, M, N, K, sm, sn, nsg, &p10, &p90, 500.0, &probe_err);
    if (pms < 0.0) {
        int64_t expected_0 = 0;
        for (int k = 0; k < K; k++) {
            expected_0 += (int64_t)pA[k] * (int64_t)pB[k];
        }
        return LowbitProbeResult{name, K, expected_0, 0, 0, M * N, false, false, probe_err};
    }

    int64_t expected_0 = 0;
    int64_t max_err = 0;
    int mismatches = 0;
    for (int i = 0; i < M; i++) {
        const int8_t *arow = &pA[(size_t)i * (size_t)K];
        for (int j = 0; j < N; j++) {
            const int8_t *bcol = &pB[(size_t)j * (size_t)K];
            int64_t ex = 0;
            for (int k = 0; k < K; k++) {
                ex += (int64_t)arow[k] * (int64_t)bcol[k];
            }
            if (i == 0 && j == 0) expected_0 = ex;
            int64_t got = (int64_t)pC[(size_t)i * (size_t)N + (size_t)j];
            int64_t err = (got >= ex) ? (got - ex) : (ex - got);
            if (err != 0) {
                mismatches++;
                if (err > max_err) max_err = err;
            }
        }
    }
    return LowbitProbeResult{name, K, expected_0, pC[0], max_err, mismatches, mismatches == 0, true, ""};
}

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("{\"benchmark\": \"matmul2d\", \"available\": false}\n");
            return 0;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            printf("{\"benchmark\": \"matmul2d\", \"available\": false, \"status\": \"error\", \"error\": \"failed to create command queue\"}\n");
            return 1;
        }

        struct KernelSpec {
            const char *name;
            const char *lhs;
            const char *rhs;
            const char *dst;
            int elem_bytes_in;
            int elem_bytes_out;
            int sm, sn, nsg;
            bool trans_r;
            bool is_fp8;
            MTLLanguageVersion lang;
        };

        MTLLanguageVersion kLang40 = MTLLanguageVersion4_0;
        MTLLanguageVersion kLang41 = MTLLanguageVersion4_0;
#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
        if (@available(macOS 27.0, *)) {
            kLang41 = MTLLanguageVersion4_1;
        }
#endif

        KernelSpec specs[] = {
            {"int8_nt_32x32_1sg",   "int8_t", "int8_t", "int32_t", 1, 4,  32, 32, 1, true,  false, kLang40},
            {"int8_nt_32x64_4sg",   "int8_t", "int8_t", "int32_t", 1, 4,  32, 64, 4, true,  false, kLang40},
            {"int8_nt_128x64_4sg",  "int8_t", "int8_t", "int32_t", 1, 4, 128, 64, 4, true,  false, kLang40},
            {"int8_nn_128x64_4sg",  "int8_t", "int8_t", "int32_t", 1, 4, 128, 64, 4, false, false, kLang40},
            {"fp16_nt_128x64_4sg",  "half",   "half",   "float",   2, 4, 128, 64, 4, true,  false, kLang40},
            {"bf16_nt_128x64_4sg",  "bfloat", "bfloat", "float",   2, 4, 128, 64, 4, true,  false, kLang40},
            {"fp8e4m3_nt_64x64_4sg","metal_fp8_e4m3_format", "metal_fp8_e4m3_format", "float", 1, 4, 64, 64, 4, true, true, kLang41},
        };
        int nspecs = (int)(sizeof(specs) / sizeof(specs[0]));

        /* Allocate reusable buffers up to 4096 x 4096 */
        const int maxN = quick ? 2048 : 4096;
        id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)maxN * maxN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)maxN * maxN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)maxN * maxN * 4 options:MTLResourceStorageModeShared];
        if (!bufA || !bufB || !bufC) {
            printf("{\"benchmark\": \"matmul2d\", \"available\": false, \"status\": \"error\", \"error\": \"failed to allocate Metal buffers\"}\n");
            return 1;
        }

        const char *dev_name = dev.name ? dev.name.UTF8String : "unknown";
        printf("{\n  \"benchmark\": \"matmul2d\",\n  \"available\": true,\n  \"device\": ");
        bench_fprint_json_string(stdout, dev_name);
        printf(",\n");

        /* 1. Probe compile + correctness + timing sweeps */
        printf("  \"kernels\": [\n");
        id<MTLComputePipelineState> best_int8_pso = nil;
        int best_int8_sm = 32, best_int8_sn = 32, best_int8_nsg = 1;
        bool any_gpu_failure = false;
        int compiled_kernel_count = 0;
        int compiled_int8_count = 0;
        int verified_int8_count = 0;

        for (int ki = 0; ki < nspecs; ki++) {
            const auto &sp = specs[ki];
            std::string src = make_matmul_shader(sp.lhs, sp.rhs, sp.dst, sp.sm, sp.sn, sp.nsg, sp.trans_r, sp.is_fp8);
            std::string err_str;
            id<MTLComputePipelineState> pso = compile_pso(dev, src, sp.lang, err_str);

            printf("%s    {\"name\": \"%s\", \"compiled\": %s",
                   (ki > 0 ? ",\n" : ""), sp.name, pso ? "true" : "false");
            if (!pso) {
                printf(", \"status\": \"unsupported_on_device\", \"error\": ");
                bench_fprint_json_string(stdout, err_str.c_str());
                printf("}");
                continue;
            }
            compiled_kernel_count++;

            /* Full-tile correctness test (128x64x64) for all dtypes */
            bool verified = false;
            std::string verify_err;
            const int Tm = 128, Tn = 64, Tk = 64;
            if (strcmp(sp.lhs, "int8_t") == 0) {
                compiled_int8_count++;
                int8_t *pA = (int8_t *)bufA.contents;
                int8_t *pB = (int8_t *)bufB.contents;
                int32_t *pC = (int32_t *)bufC.contents;
                for (int i = 0; i < Tm * Tk; i++) pA[i] = (int8_t)((i % 7) - 3);
                for (int i = 0; i < Tk * Tn; i++) pB[i] = (int8_t)((i % 5) - 2);
                memset(pC, 0, (size_t)Tm * Tn * sizeof(int32_t));
                double p10 = 0.0, p90 = 0.0;
                double vms = run_timed_gemm(q, pso, bufA, bufB, bufC, Tm, Tn, Tk, sp.sm, sp.sn, sp.nsg, &p10, &p90, 500.0, &verify_err);
                if (vms < 0.0) {
                    verified = false;
                    any_gpu_failure = true;
                } else {
                    verified = true;
                    for (int i = 0; i < Tm && verified; i++) {
                        for (int j = 0; j < Tn; j++) {
                            int32_t acc = 0;
                            for (int k = 0; k < Tk; k++) {
                                int8_t bv = sp.trans_r ? pB[j * Tk + k] : pB[k * Tn + j];
                                acc += (int32_t)pA[i * Tk + k] * (int32_t)bv;
                            }
                            if (pC[i * Tn + j] != acc) {
                                verified = false;
                                break;
                            }
                        }
                    }
                }
                if (verified) {
                    verified_int8_count++;
                }
                if (verified && !best_int8_pso && sp.trans_r) {
                    best_int8_pso = pso;
                    best_int8_sm = sp.sm;
                    best_int8_sn = sp.sn;
                    best_int8_nsg = sp.nsg;
                }
                if (verified && strcmp(sp.name, "int8_nt_128x64_4sg") == 0) {
                    best_int8_pso = pso;
                    best_int8_sm = sp.sm;
                    best_int8_sn = sp.sn;
                    best_int8_nsg = sp.nsg;
                }
            } else if (strcmp(sp.lhs, "half") == 0 || strcmp(sp.lhs, "bfloat") == 0) {
                bool is_bf16 = (strcmp(sp.lhs, "bfloat") == 0);
                uint16_t *pA = (uint16_t *)bufA.contents;
                uint16_t *pB = (uint16_t *)bufB.contents;
                float *pC = (float *)bufC.contents;
                for (int i = 0; i < Tm * Tk; i++) {
                    int v = (i % 7) - 3;
                    pA[i] = is_bf16 ? i8_to_bf16_bits(v) : i8_to_fp16_bits(v);
                }
                for (int i = 0; i < Tk * Tn; i++) {
                    int v = (i % 5) - 2;
                    pB[i] = is_bf16 ? i8_to_bf16_bits(v) : i8_to_fp16_bits(v);
                }
                memset(pC, 0, (size_t)Tm * Tn * sizeof(float));
                double p10 = 0.0, p90 = 0.0;
                double vms = run_timed_gemm(q, pso, bufA, bufB, bufC, Tm, Tn, Tk, sp.sm, sp.sn, sp.nsg, &p10, &p90, 500.0, &verify_err);
                if (vms < 0.0) {
                    verified = false;
                    any_gpu_failure = true;
                } else {
                    verified = true;
                    for (int i = 0; i < Tm && verified; i++) {
                        for (int j = 0; j < Tn; j++) {
                            int32_t acc = 0;
                            for (int k = 0; k < Tk; k++) {
                                int av = ((i * Tk + k) % 7) - 3;
                                int bidx = sp.trans_r ? (j * Tk + k) : (k * Tn + j);
                                int bv = (bidx % 5) - 2;
                                acc += av * bv;
                            }
                            if (pC[i * Tn + j] != (float)acc) {
                                verified = false;
                                break;
                            }
                        }
                    }
                }
            } else if (sp.is_fp8) {
                uint8_t *pA = (uint8_t *)bufA.contents;
                uint8_t *pB = (uint8_t *)bufB.contents;
                float *pC = (float *)bufC.contents;
                for (int i = 0; i < Tm * Tk; i++) {
                    pA[i] = i8_to_fp8_e4m3_bits((i % 5) - 2);
                }
                for (int i = 0; i < Tk * Tn; i++) {
                    pB[i] = i8_to_fp8_e4m3_bits((i % 3) - 1);
                }
                memset(pC, 0, (size_t)Tm * Tn * sizeof(float));
                double p10 = 0.0, p90 = 0.0;
                double vms = run_timed_gemm(q, pso, bufA, bufB, bufC, Tm, Tn, Tk, sp.sm, sp.sn, sp.nsg, &p10, &p90, 500.0, &verify_err);
                if (vms < 0.0) {
                    verified = false;
                    any_gpu_failure = true;
                } else {
                    verified = true;
                    for (int i = 0; i < Tm && verified; i++) {
                        for (int j = 0; j < Tn; j++) {
                            int32_t acc = 0;
                            for (int k = 0; k < Tk; k++) {
                                int av = ((i * Tk + k) % 5) - 2;
                                int bidx = sp.trans_r ? (j * Tk + k) : (k * Tn + j);
                                int bv = (bidx % 3) - 1;
                                acc += av * bv;
                            }
                            if (pC[i * Tn + j] != (float)acc) {
                                verified = false;
                                break;
                            }
                        }
                    }
                }
            }

            /* Size sweep with adaptive cap so M2 fallback never stalls */
            int sq_sizes[] = {512, 1024, 2048, 4096};
            int nsq = quick ? 2 : 4;
            printf(", \"verified\": %s", verified ? "true" : "false");
            if (!verify_err.empty()) {
                printf(", \"verify_error\": ");
                bench_fprint_json_string(stdout, verify_err.c_str());
            }
            printf(", \"sweeps\": [");
            int sw_cnt = 0;
            bool skip_larger = false;
            for (int si = 0; si < nsq && !skip_larger; si++) {
                int N = sq_sizes[si];
                if (N > maxN) break;
                double p10 = 0.0, p90 = 0.0;
                std::string sw_err;
                double med = run_timed_gemm(q, pso, bufA, bufB, bufC, N, N, N, sp.sm, sp.sn, sp.nsg, &p10, &p90, 200.0, &sw_err);
                if (med < 0.0) {
                    any_gpu_failure = true;
                    printf("%s{\"M\": %d, \"N\": %d, \"K\": %d, \"status\": \"error\", \"median_ms\": null, \"tops\": null, \"error\": ",
                           (sw_cnt > 0 ? ", " : ""), N, N, N);
                    bench_fprint_json_string(stdout, sw_err.c_str());
                    printf("}");
                    sw_cnt++;
                    skip_larger = true;
                } else {
                    double tops = (med > 0.0) ? ((2.0 * (double)N * (double)N * (double)N) / (med * 1e9)) : 0.0;
                    printf("%s{\"M\": %d, \"N\": %d, \"K\": %d, \"status\": \"ok\", \"median_ms\": %.3f, \"tops\": %.3f}",
                           (sw_cnt > 0 ? ", " : ""), N, N, N, med, tops);
                    sw_cnt++;
                    if (med > 120.0) {
                        skip_larger = true;
                    }
                }
            }
            /* Skinny-K Rank-nb sweep */
            int rk_n = (skip_larger || quick) ? 1024 : 4096;
            int k_list[] = {128, 256, 512};
            for (int rki = 0; rki < 3; rki++) {
                int K = k_list[rki];
                double p10 = 0.0, p90 = 0.0;
                std::string sw_err;
                double med = run_timed_gemm(q, pso, bufA, bufB, bufC, rk_n, rk_n, K, sp.sm, sp.sn, sp.nsg, &p10, &p90, 200.0, &sw_err);
                if (med < 0.0) {
                    any_gpu_failure = true;
                    printf("%s{\"M\": %d, \"N\": %d, \"K\": %d, \"status\": \"error\", \"median_ms\": null, \"tops\": null, \"error\": ",
                           (sw_cnt > 0 ? ", " : ""), rk_n, rk_n, K);
                    bench_fprint_json_string(stdout, sw_err.c_str());
                    printf("}");
                } else {
                    double tops = (med > 0.0) ? ((2.0 * (double)rk_n * (double)rk_n * (double)K) / (med * 1e9)) : 0.0;
                    printf("%s{\"M\": %d, \"N\": %d, \"K\": %d, \"status\": \"ok\", \"median_ms\": %.3f, \"tops\": %.3f}",
                           (sw_cnt > 0 ? ", " : ""), rk_n, rk_n, K, med, tops);
                }
                sw_cnt++;
            }
            printf("]}");
        }
        printf("\n  ],\n");

        /* 2. INT8 exactness, overflow boundary & low-bit precision probes */
        printf("  \"int8_overflow_probe\": ");
        if (!best_int8_pso) {
            printf("{\"available\": false},\n  \"int8_lowbit_probe\": []");
        } else {
            int M = best_int8_sm, N = best_int8_sn;
            int k_tests[] = {131071, 131072, 131073};
            id<MTLBuffer> pA_buf = [dev newBufferWithLength:(size_t)M * 131073 options:MTLResourceStorageModeShared];
            id<MTLBuffer> pB_buf = [dev newBufferWithLength:(size_t)N * 131073 options:MTLResourceStorageModeShared];
            id<MTLBuffer> pC_buf = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
            if (!pA_buf || !pB_buf || !pC_buf) {
                printf("{\"available\": false, \"error\": \"failed to allocate probe Metal buffers\"},\n"
                       "  \"int8_lowbit_probe\": [],\n"
                       "  \"status\": \"error\",\n"
                       "  \"error\": \"failed to allocate probe Metal buffers\"\n}\n");
                return 1;
            }
            memset(pA_buf.contents, (uint8_t)(int8_t)(-128), (size_t)M * 131073);
            memset(pB_buf.contents, (uint8_t)(int8_t)(-128), (size_t)N * 131073);
            printf("[");
            for (int ti = 0; ti < 3; ti++) {
                int K = k_tests[ti];
                memset(pC_buf.contents, 0, (size_t)M * N * 4);
                double p10 = 0.0, p90 = 0.0;
                std::string probe_err;
                double pms = run_timed_gemm(q, best_int8_pso, pA_buf, pB_buf, pC_buf,
                                            M, N, K, best_int8_sm, best_int8_sn, best_int8_nsg, &p10, &p90, 500.0, &probe_err);
                int64_t exact = (int64_t)K * 16384LL;
                int32_t expected_wrap = (int32_t)(uint32_t)(uint64_t)exact;
                if (pms < 0.0) {
                    any_gpu_failure = true;
                    printf("%s{\"K\": %d, \"status\": \"error\", \"expected_i64\": %lld, \"expected_wrap_i32\": %d, "
                           "\"observed_i32\": null, \"all_exact\": false, \"behavior\": \"command_buffer_error\", \"error\": ",
                           (ti > 0 ? ", " : ""), K, (long long)exact, expected_wrap);
                    bench_fprint_json_string(stdout, probe_err.c_str());
                    printf("}");
                    continue;
                }
                int32_t *outC = (int32_t *)pC_buf.contents;
                int32_t got0 = outC[0];
                int32_t expected_sat = (exact > (int64_t)INT32_MAX) ? INT32_MAX :
                                       ((exact < (int64_t)INT32_MIN) ? INT32_MIN : (int32_t)exact);
                int total = M * N;
                int mismatches = 0;
                int exact_cnt = 0, wrap_cnt = 0, sat_cnt = 0, other_cnt = 0;
                for (int idx = 0; idx < total; idx++) {
                    int32_t v = outC[idx];
                    if ((int64_t)v == exact) {
                        exact_cnt++;
                    } else {
                        mismatches++;
                        if (v == expected_wrap) wrap_cnt++;
                        else if (v == expected_sat) sat_cnt++;
                        else other_cnt++;
                    }
                }
                const char *behavior = (exact_cnt == total) ? "exact" :
                                       (wrap_cnt == total) ? "twos_complement_wrap" :
                                       (sat_cnt == total) ? "saturated" :
                                       ((exact_cnt + wrap_cnt + sat_cnt) == total) ? "mixed" : "other";
                printf("%s{\"K\": %d, \"status\": \"ok\", \"expected_i64\": %lld, \"expected_wrap_i32\": %d, "
                       "\"observed_i32\": %d, \"mismatch_count\": %d, \"wrap_count\": %d, "
                       "\"sat_count\": %d, \"other_count\": %d, \"all_exact\": %s, \"behavior\": \"%s\"}",
                       (ti > 0 ? ", " : ""), K, (long long)exact, expected_wrap, got0,
                       mismatches, wrap_cnt, sat_cnt, other_cnt,
                       (mismatches == 0) ? "true" : "false", behavior);
            }
            printf("],\n");

            const char *lowbit_cases[] = {
                "k1024_boundary_exact",
                "k1025_pow2_24_plus_1",
                "k4096_zpad_pow2_24_plus_1",
                "k2048_mixed_sign_cancel",
                "k4096_mixed_sign_varying",
                "k1024_neg127x127",
                "k4096_neg127x127",
                "k131071_neg127x127",
            };
            const int lowbit_K[] = {1024, 1025, 4096, 2048, 4096, 1024, 4096, 131071};
            int n_lb = (int)(sizeof(lowbit_cases) / sizeof(lowbit_cases[0]));
            printf("  \"int8_lowbit_probe\": [\n");
            for (int ci = 0; ci < n_lb; ci++) {
                LowbitProbeResult r = run_int8_lowbit_case(
                    q, best_int8_pso, pA_buf, pB_buf, pC_buf,
                    M, N, lowbit_K[ci], best_int8_sm, best_int8_sn, best_int8_nsg, lowbit_cases[ci]);
                if (!r.gpu_ok) {
                    any_gpu_failure = true;
                    printf("%s    {\"case\": \"%s\", \"K\": %d, \"status\": \"error\", \"expected_i64\": %lld, "
                           "\"observed_i32_0\": null, \"max_abs_err\": null, \"mismatch_count\": %d, \"all_exact\": false, \"error\": ",
                           (ci > 0 ? ",\n" : ""), r.name, r.K, (long long)r.expected_i64, r.mismatch_count);
                    bench_fprint_json_string(stdout, r.error.c_str());
                    printf("}");
                } else {
                    printf("%s    {\"case\": \"%s\", \"K\": %d, \"status\": \"ok\", \"expected_i64\": %lld, "
                           "\"observed_i32_0\": %d, \"max_abs_err\": %lld, \"mismatch_count\": %d, \"all_exact\": %s}",
                           (ci > 0 ? ",\n" : ""), r.name, r.K, (long long)r.expected_i64,
                           r.observed_i32_0, (long long)r.max_abs_err, r.mismatch_count,
                           r.all_exact ? "true" : "false");
                }
            }
            printf("\n  ]");
        }
        const char *final_status = "ok";
        const char *final_error = nullptr;
        if (any_gpu_failure) {
            final_status = "error";
            final_error = "one or more Metal command buffers failed";
        } else if (compiled_kernel_count == 0) {
            final_status = "error";
            final_error = "all matmul2d Metal compute pipelines failed to compile";
        } else if (compiled_int8_count == 0) {
            final_status = "error";
            final_error = "no INT8 matmul2d Metal compute pipeline compiled on device";
        } else if (verified_int8_count == 0) {
            final_status = "error";
            final_error = "no INT8 matmul2d kernel passed correctness verification";
        } else if (!best_int8_pso) {
            final_status = "error";
            final_error = "no verified INT8 NT matmul2d kernel available for probes";
        }
        bool failed = (final_error != nullptr);
        printf(",\n  \"status\": \"%s\"", final_status);
        if (final_error) {
            printf(",\n  \"error\": ");
            bench_fprint_json_string(stdout, final_error);
        }
        printf("\n}\n");
        return failed ? 1 : 0;
    }
}
