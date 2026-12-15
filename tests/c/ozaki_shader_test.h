#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki.h"
#include "ozaki_metal_compile.h"
#include "ozaki_metal_shared.h"
#include "ozaki_crt_probes.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <vector>

namespace shader_test {

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

// Compile the sources directly to catch diagnostics even when a library
// would be returned from the runtime cache.
inline id<MTLLibrary> compile_shader(id<MTLDevice> dev, const std::string &dir, const char *file,
                                     NSDictionary<NSString *, NSObject *> *macros = nil,
                                     const char *probes = nullptr) {
    std::string text, error;
    if (!ozaki_mtl::load_source(dir, file, text, &error)) {
        fprintf(stderr, "Cannot read %s: %s\n", file, error.c_str());
        return nil;
    }
    if (probes) text += probes;
    auto src = [[NSString alloc] initWithBytes:text.data() length:text.size() encoding:NSUTF8StringEncoding];
    if (!src) {
        fprintf(stderr, "Invalid UTF-8 in %s\n", file);
        return nil;
    }
    auto opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    opts.mathMode = MTLMathModeSafe;
    if (macros) opts.preprocessorMacros = macros;
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib || err) {
        fprintf(stderr, "%s %s (%s): %s\n", file, lib ? "compile warnings" : "compile failure",
                macros.description.UTF8String ?: "production", err.localizedDescription.UTF8String ?: "unknown");
        return nil;
    }
    return lib;
}

inline id<MTLLibrary> crt_library(id<MTLDevice> dev, bool probe) {
    const char *dir = std::getenv("OZAKI_SHADER_DIR");
    if (!dir) dir = "csrc/metal/shaders";
    return compile_shader(dev, *dir ? dir : ".", "ozaki_crt.metal",
                          nil, probe ? crt_probes : nullptr);
}

inline Pipeline make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    auto fn = [lib newFunctionWithName:@(name)];
    if (!fn) {
        fprintf(stderr, "Missing Metal function: %s\n", name);
        return nil;
    }
    NSError *err = nil;
    auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) fprintf(stderr, "Failed to build PSO %s: %s\n", name, err.localizedDescription.UTF8String ?: "unknown");
    return pso;
}

template<class T>
Buffer allocate(id<MTLDevice> dev, size_t count, MTLResourceOptions opts = MTLResourceStorageModeShared) {
    auto buf = [dev newBufferWithLength:count * sizeof(T) options:opts];
    if (!buf) fprintf(stderr, "Cannot allocate Metal buffer (%zu bytes)\n", count * sizeof(T));
    return buf;
}

template<class T>
Buffer upload(id<MTLDevice> dev, const std::vector<T> &data) {
    static_assert(std::is_trivially_copyable_v<T>);
    const size_t bytes = data.size() * sizeof(T);
    auto buf = [dev newBufferWithBytes:data.data() length:bytes options:MTLResourceStorageModeShared];
    if (!buf) fprintf(stderr, "Cannot upload Metal buffer (%zu bytes)\n", bytes);
    return buf;
}

// The probes bind consecutive buffers, then a POD descriptor. Additional
// arguments (epilogue, status) stay explicit at the call site.
template<class T>
void bind_probe(id<MTLComputeCommandEncoder> enc, Pipeline pso, std::initializer_list<Buffer> buffers,
                const T &params, size_t first_offset = 0) {
    static_assert(std::is_trivially_copyable_v<T>);
    [enc setComputePipelineState:pso];
    NSUInteger index = 0;
    for (Buffer buf : buffers) {
        [enc setBuffer:buf offset:index == 0 ? first_offset : 0 atIndex:index];
        ++index;
    }
    [enc setBytes:&params length:sizeof(params) atIndex:index];
}

inline bool submit(id<MTLCommandBuffer> cb, const char *label) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb && cb.status == MTLCommandBufferStatusCompleted) return true;
    fprintf(stderr, "%s dispatch failed: %s\n", label, cb.error.localizedDescription.UTF8String ?: "unknown");
    return false;
}

inline uint64_t f64_to_u64(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

inline double u64_to_f64(uint64_t bits) {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

using magnitude = std::array<uint16_t, OZAKI_MTL_MAX_LIMBS>;

inline bool inside_signed_range(const magnitude &value, const ozaki_moduli_table_t &table) {
    for (size_t k = value.size(); k > 0; --k) {
        if (value[k - 1] != table.M_half_limbs[k - 1]) return value[k - 1] < table.M_half_limbs[k - 1];
    }
    // floor(P/2) satisfies 2*abs(Z) < P when P is odd.
    return (table.M_limbs[0] & 1U) != 0;
}

inline magnitude signed_endpoint(const ozaki_moduli_table_t &table) {
    // The largest legal magnitude is floor((P-1)/2).
    magnitude near_half = {};
    std::copy_n(table.M_half_limbs, table.M_half_nlimbs, near_half.begin());
    if ((table.M_limbs[0] & 1U) == 0) {
        for (auto &limb : near_half) {
            if (limb-- != 0) break;
        }
    }
    return near_half;
}

inline magnitude limbs_from_u128(unsigned __int128 value) {
    magnitude limbs = {};
    for (size_t i = 0; value != 0 && i < limbs.size(); ++i) {
        limbs[i] = (uint16_t)value;
        value >>= 16;
    }
    return limbs;
}

inline uint8_t residue_for(const magnitude &mag, int sign, uint16_t m) {
    uint32_t value = 0;
    for (auto limb = mag.rbegin(); limb != mag.rend(); ++limb) {
        value = ((value << 16) + *limb) % m;
    }
    return (uint8_t)(sign != 0 && value != 0 ? m - value : value);
}

inline ozaki_mtl_crt_params_t build_crt_params(const ozaki_moduli_table_t &table, int M, int N) {
    ozaki_mtl_crt_params_t params = {};
    params.s = table.s;
    params.M = M;
    params.N = N;
    params.M_nlimbs = table.M_nlimbs;
    params.M_half_nlimbs = table.M_half_nlimbs;
    std::copy_n(table.M_limbs, table.M_nlimbs, params.M_limbs);
    std::copy_n(table.M_half_limbs, table.M_half_nlimbs, params.M_half_limbs);
    for (int t = 0; t < table.s; ++t) {
        params.Mi_yi_nlimbs[t] = table.Mi_yi_nlimbs[t];
        std::copy_n(table.Mi_yi_limbs[t], table.Mi_yi_nlimbs[t], params.Mi_yi_limbs[t]);
        params.q_weight_f32[t] = table.q_weight_f32[t];
    }
    return params;
}

// Both CRT probes use a single row of scaled integers, with each
// modulus occupying one contiguous plane of residues.
struct CrtProbe {
    ozaki_mtl_crt_params_t params;
    Buffer rem, scale;

    template<class Case>
    CrtProbe(id<MTLDevice> dev, const ozaki_moduli_table_t &table, const std::vector<Case> &tests)
        : params(build_crt_params(table, 1, (int)tests.size())) {
        std::vector<uint8_t> residues(table.s * tests.size());
        std::vector<int32_t> scales(tests.size());
        for (size_t i = 0; i < tests.size(); ++i) {
            scales[i] = tests[i].scale;
            for (int t = 0; t < table.s; ++t) {
                residues[t * tests.size() + i] = residue_for(tests[i].mag, tests[i].sign, table.m[t]);
            }
        }
        rem = upload(dev, residues);
        scale = upload(dev, scales);
    }

    bool run(id<MTLCommandQueue> queue, Pipeline pso, Buffer out,
             const ozaki_mtl_crt_epilogue_t *ep = nullptr) const {
        if (!rem || !scale || !out) return false;
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        bind_probe(enc, pso, {rem, scale, out}, params);
        if (ep) [enc setBytes:ep length:sizeof(*ep) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(params.N, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
        [enc endEncoding];
        return submit(cb, ep ? "crt_probe_epilogue" : "crt_probe_integer");
    }
};

template<class Check>
bool for_each_crt_table(Check check) {
    for (int s = 2; s <= OZAKI_MTL_MAX_MODULI; ++s) {
        @autoreleasepool {
            ozaki_moduli_table_t table = {};
            if (ozaki_init_moduli_table(s, &table) != 0 || !check(table, false)) {
                fprintf(stderr, "Standard CRT table failed at s=%d\n", s);
                return false;
            }
        }
    }

    ozaki_moduli_table_t standard = {};
    if (ozaki_init_moduli_table(16, &standard) != 0) return false;
    const struct {
        int s;
        uint16_t first, second, last;
        int width;
    } custom_cases[] = {
        {14, 2, 3, 101, 6}, // Narrow product uses the general CRT.
        {14, 2, 3, 197, 7}, // Short CRT with zero-padded weights.
        {14, 3, 5, 197, 7}, // Odd product on the short CRT.
        {16, 2, 3, 191, 7},
        {16, 2, 5, 191, 8},
        {16, 3, 5, 191, 8},
    };
    for (const auto &test : custom_cases) {
        uint16_t moduli[16];
        std::copy_n(standard.m, test.s, moduli);
        moduli[0] = test.first;
        moduli[1] = test.second;
        moduli[test.s - 1] = test.last;
        ozaki_moduli_table_t table = {};
        if (ozaki_init_custom_moduli_table(test.s, moduli, &table) != 0
                || table.M_nlimbs != test.width
                || !check(table, true)) {
            fprintf(stderr, "custom s=%d moduli=(%u,%u,...,%u) limbs=%d, expected %d\n",
                    test.s, test.first, test.second, test.last, table.M_nlimbs, test.width);
            return false;
        }
    }
    return true;
}

} // namespace shader_test
