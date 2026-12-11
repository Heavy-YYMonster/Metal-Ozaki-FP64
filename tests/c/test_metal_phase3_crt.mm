#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki.h"
#include "ozaki_metal_shared.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using magnitude = std::array<uint16_t, OZAKI_MTL_MAX_LIMBS>;

struct probe_case {
    std::string name;
    magnitude mag;
    int sign;
    int scale;
    std::optional<uint64_t> want_bits;
};

struct crt_probe_result {
    magnitude mag;
    int32_t sign;
    int32_t nmag;
    uint32_t bits_lo;
    uint32_t bits_hi;
};

static_assert(sizeof(crt_probe_result) == 64);

static bool inside_signed_range(const magnitude &value, const ozaki_moduli_table_t &table) {
    for (size_t k = value.size(); k > 0; --k) {
        if (value[k - 1] != table.M_half_limbs[k - 1]) return value[k - 1] < table.M_half_limbs[k - 1];
    }
    // floor(P/2) satisfies 2*abs(Z) < P when P is odd.
    return (table.M_limbs[0] & 1U) != 0;
}

static magnitude limbs_from_u128(unsigned __int128 value) {
    magnitude limbs = {};
    for (size_t i = 0; value != 0; ++i) {
        limbs[i] = (uint16_t)value;
        value >>= 16;
    }
    return limbs;
}

static uint64_t expected_f64_bits(int sign, const magnitude &mag, int scale) {
    int nmag = (int)mag.size();
    while (nmag > 0 && mag[(size_t)nmag - 1] == 0) --nmag;
    const ozaki_u32pair_t packed = ozaki_limbs_to_f64_rne(sign, mag.data(), nmag, scale);
    return ((uint64_t)packed.hi << 32) | (uint64_t)packed.lo;
}

static void append_rounding_windows(std::vector<probe_case> &cases) {
    for (bool subnormal : {false, true}) {
        // The 53-bit window first reaches five limbs at offset 12. The
        // 52-bit subnormal window crosses the same boundary at offset 13.
        const int first_drop = subnormal ? 28 : 16;
        const uint64_t top = 1ULL << (subnormal ? 51 : 52);
        const uint64_t base_bits = subnormal ? top : 0x3FF0000000000000ULL;
        for (int drop = first_drop; drop < 32; ++drop) {
            int scale = (subnormal ? -1074 : -52) - drop;
            for (int odd = 0; odd <= 1; ++odd) {
                __int128 halfway = ((__int128)(top + odd) << drop) | (1ULL << (drop - 1));
                for (int delta : {-1, 0, 1}) {
                    auto mag = limbs_from_u128((unsigned __int128)(halfway + delta));
                    bool round_up = delta > 0 || (delta == 0 && odd != 0);
                    std::string name = subnormal ? "subnormal window" : "normal window";
                    name += " drop=" + std::to_string(drop) + " odd=" + std::to_string(odd)
                        + " delta=" + std::to_string(delta);
                    cases.push_back({name, mag, 0, scale, base_bits + odd + round_up});
                }
            }
        }
    }

    // Dense-bit patterns across both signs, full drop=16..31 (incl. 5-limb drop=28),
    // varied subnormal widths, and multi-limb rshift<=0 (msb_bit=16..52).
    constexpr uint64_t kDense48 = 0xA55A3C965A3CULL;
    for (int drop = 16; drop < 32; ++drop) {
        const int scale = -52 - drop;
        for (int sign : {0, 1}) {
            for (int odd : {0, 1}) {
                const uint64_t sig = (1ULL << 52) | (kDense48 & ~1ULL) | (uint64_t)odd;
                const unsigned __int128 halfway =
                    ((unsigned __int128)sig << drop) | ((unsigned __int128)1 << (drop - 1));
                for (int delta : {-1, 0, 1}) {
                    const auto mag = limbs_from_u128(
                        (unsigned __int128)((__int128)halfway + delta));
                    const std::string name = "dense normal sign=" + std::to_string(sign)
                        + " drop=" + std::to_string(drop) + " odd=" + std::to_string(odd)
                        + " delta=" + std::to_string(delta);
                    cases.push_back({name, mag, sign, scale, expected_f64_bits(sign, mag, scale)});
                }
            }
        }
    }

    constexpr int kSubnormalWidths[] = {1, 15, 16, 17, 31, 32, 47, 51, 52};
    for (int width : kSubnormalWidths) {
        const uint64_t top = 1ULL << (width - 1);
        const uint64_t base_sig = top | (kDense48 & (top - 1ULL));
        for (int drop = 16; drop < 32; ++drop) {
            const int scale = -1074 - drop;
            for (int sign : {0, 1}) {
                for (int delta : {-1, 0, 1}) {
                    const uint64_t sig = (width == 52) ? (base_sig | (uint64_t)(sign & 1)) : base_sig;
                    const unsigned __int128 halfway =
                        ((unsigned __int128)sig << drop) | ((unsigned __int128)1 << (drop - 1));
                    const auto mag = limbs_from_u128(
                        (unsigned __int128)((__int128)halfway + delta));
                    const std::string name = "dense subnormal w=" + std::to_string(width)
                        + " sign=" + std::to_string(sign) + " drop=" + std::to_string(drop)
                        + " delta=" + std::to_string(delta);
                    cases.push_back({name, mag, sign, scale, expected_f64_bits(sign, mag, scale)});
                }
            }
        }
    }

    for (int msb = 16; msb <= 52; ++msb) {
        const uint64_t mask = (1ULL << msb) - 1ULL;
        const uint64_t val = (1ULL << msb) | (kDense48 & mask);
        const auto mag = limbs_from_u128(val);
        for (int sign : {0, 1}) {
            const std::string nname = "rshift<=0 normal msb=" + std::to_string(msb)
                + " sign=" + std::to_string(sign);
            cases.push_back({nname, mag, sign, 0, expected_f64_bits(sign, mag, 0)});
            if (msb <= 51) {
                const std::string sname0 = "rshift=0 subnormal msb=" + std::to_string(msb)
                    + " sign=" + std::to_string(sign);
                cases.push_back({sname0, mag, sign, -1074, expected_f64_bits(sign, mag, -1074)});
            }
            if (msb <= 50) {
                const std::string sname1 = "rshift=-1 subnormal msb=" + std::to_string(msb)
                    + " sign=" + std::to_string(sign);
                cases.push_back({sname1, mag, sign, -1073, expected_f64_bits(sign, mag, -1073)});
            }
        }
    }
}

static std::vector<probe_case> boundary_cases(const ozaki_moduli_table_t &table) {
    std::vector<probe_case> all = {
        {"zero", {}, 0, 0, 0},
        {"one", {1}, 0, 0, 0x3FF0000000000000ULL},
        {"minus one", {1}, 1, 0, 0xBFF0000000000000ULL},
        {"normal halfway even lower", {1, 0, 0, 0x0020}, 0, 0, 0x4340000000000000ULL},
        {"normal halfway even upper", {3, 0, 0, 0x0020}, 0, 0, 0x4340000000000002ULL},
        {"normal halfway", {2, 0, 0, 0x0040}, 0, 0, 0x4350000000000000ULL},
        {"normal halfway + sticky", {3, 0, 0, 0x0040}, 0, 0, 0x4350000000000001ULL},
        {"minimum subnormal", {1}, 0, -1074, 1},
        {"half minimum subnormal", {1}, 0, -1075, 0},
        {"negative half minimum subnormal", {1}, 1, -1075, 0x8000000000000000ULL},
        {"subnormal-normal tie", {0xFFFF, 0xFFFF, 0xFFFF, 0x001F}, 0, -1075, 0x0010000000000000ULL},
        {"subnormal-normal tie - sticky", {0xFFFF, 0xFFFF, 0xFFFF, 0xFFEF, 0xFFFF, 0xFFFF, 0x01FF},
            0, -1127, 0x000FFFFFFFFFFFFFULL},
        {"overflow tie", {0xFFFF, 0xFFFF, 0xFFFF, 0x003F}, 0, 970, 0x7FF0000000000000ULL},
        {"overflow tie - sticky", {0xFFFF, 0xFFFF, 0xFFFF, 0xFFEF, 0xFFFF, 0xFFFF, 0x03FF},
            0, 918, 0x7FEFFFFFFFFFFFFFULL},
    };

    // The largest legal magnitude is floor((P-1)/2).
    magnitude near_half = {};
    std::copy_n(table.M_half_limbs, table.M_half_nlimbs, near_half.begin());
    if ((table.M_limbs[0] & 1U) == 0) {
        for (auto &limb : near_half) {
            if (limb-- != 0) break;
        }
    }
    all.push_back({"positive signed CRT endpoint", near_half, 0, 0, expected_f64_bits(0, near_half, 0)});
    all.push_back({"negative signed CRT endpoint", near_half, 1, 0, expected_f64_bits(1, near_half, 0)});
    append_rounding_windows(all);

    all.erase(std::remove_if(all.begin(), all.end(), [&](const probe_case &test) {
        return !inside_signed_range(test.mag, table);
    }), all.end());
    return all;
}

static uint8_t residue_for(const probe_case &test, uint16_t m) {
    uint32_t value = 0;
    for (auto limb = test.mag.rbegin(); limb != test.mag.rend(); ++limb) {
        value = ((value << 16) + *limb) % m;
    }
    return (uint8_t)(test.sign != 0 && value != 0 ? m - value : value);
}

static bool check_integers(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
                           const ozaki_moduli_table_t &table, int words, size_t *tested) {
    auto tests = boundary_cases(table);
    std::vector<uint8_t> residues((size_t)table.s * tests.size());
    std::vector<int32_t> scales(tests.size());
    for (size_t i = 0; i < tests.size(); ++i) {
        scales[i] = tests[i].scale;
        for (int t = 0; t < table.s; ++t) {
            residues[(size_t)t * tests.size() + i] = residue_for(tests[i], table.m[t]);
        }
    }
    ozaki_mtl_crt_params_t params = {};
    params.s = table.s;
    params.M = 1;
    params.N = (int32_t)tests.size();
    params.M_nlimbs = table.M_nlimbs;
    params.M_half_nlimbs = table.M_half_nlimbs;
    std::copy_n(table.M_limbs, table.M_nlimbs, params.M_limbs);
    std::copy_n(table.M_half_limbs, table.M_half_nlimbs, params.M_half_limbs);
    for (int t = 0; t < table.s; ++t) {
        params.Mi_yi_nlimbs[t] = table.Mi_yi_nlimbs[t];
        std::copy_n(table.Mi_yi_limbs[t], table.Mi_yi_nlimbs[t], params.Mi_yi_limbs[t]);
        params.q_weight_f32[t] = table.q_weight_f32[t];
        std::copy_n(table.fixed96_w[t], 3, params.fixed96_w[t]);
        std::copy_n(table.fixed128_w[t], 4, params.fixed128_w[t]);
    }

    auto options = MTLResourceStorageModeShared;
    id<MTLBuffer> rem = [dev newBufferWithBytes:residues.data() length:residues.size() options:options];
    id<MTLBuffer> scale = [dev newBufferWithBytes:scales.data()
        length:scales.size() * sizeof(scales[0]) options:options];
    id<MTLBuffer> out = [dev newBufferWithLength:tests.size() * sizeof(crt_probe_result) options:options];
    if (!rem || !scale || !out) return false;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:rem offset:0 atIndex:0];
    [enc setBuffer:scale offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc setBytes:&words length:sizeof(words) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(tests.size(), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "CRT probe dispatch failed: %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }

    const auto *actual = (const crt_probe_result *)out.contents;
    bool ok = true;
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto &want = tests[i];
        int nmag = (int)want.mag.size();
        while (nmag > 0 && want.mag[(size_t)nmag - 1] == 0) --nmag;
        if (actual[i].nmag != nmag || actual[i].sign != want.sign || actual[i].mag != want.mag) {
            fprintf(stderr, "s=%d words=%d %s: signed CRT integer mismatch\n", table.s, words, want.name.c_str());
            ok = false;
        }
        uint64_t bits = ((uint64_t)actual[i].bits_hi << 32) | actual[i].bits_lo;
        if (want.want_bits && bits != *want.want_bits) {
            fprintf(stderr, "s=%d words=%d %s: got %016llx, expected %016llx\n", table.s, words,
                    want.name.c_str(), (unsigned long long)bits, (unsigned long long)*want.want_bits);
            ok = false;
        }
    }
    *tested += tests.size();
    return ok;
}

static bool check_modes(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
                        const ozaki_moduli_table_t &table, size_t *tested) {
    if (!check_integers(dev, queue, pso, table, 0, tested)) return false;
    for (int words : {3, 4}) {
        if (ozaki_fixed_mod1_is_exact_safe(&table, words)
                && !check_integers(dev, queue, pso, table, words, tested)) return false;
    }
    return true;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device for Phase 3 CRT verification\n");
            return 77;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const char *configured = std::getenv("OZAKI_SHADER_DIR");
        NSString *dir = configured ? @(configured) : @"csrc/metal/shaders";
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"ozaki_crt.metal"]
            encoding:NSUTF8StringEncoding error:&error];
        NSString *header = [NSString stringWithContentsOfFile:
            [dir stringByAppendingPathComponent:@"../ozaki_metal_shared.h"]
            encoding:NSUTF8StringEncoding error:&error];
        if (!queue || !source || !header) {
            fprintf(stderr, "Cannot read CRT probe sources or create command queue\n");
            return 1;
        }
        source = [source stringByReplacingOccurrencesOfString:@"#include \"ozaki_metal_shared.h\"" withString:header];
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion4_0;
        options.mathMode = MTLMathModeSafe;
        options.preprocessorMacros = @{@"OZAKI_CRT_INTEGER_PROBE": @1};
        id<MTLLibrary> lib = [dev newLibraryWithSource:source options:options error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"crt_probe_integer"];
        id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!pso) {
            fprintf(stderr, "Cannot compile CRT integer probe: %s\n",
                    error ? error.localizedDescription.UTF8String : "entry point unavailable");
            return 1;
        }
        size_t tested = 0;
        for (int s = 2; s <= OZAKI_MTL_MAX_MODULI; ++s) {
            @autoreleasepool {
                ozaki_moduli_table_t table;
                if (ozaki_init_moduli_table(s, &table) != 0
                        || !check_modes(dev, queue, pso, table, &tested)) return 1;
            }
        }

        ozaki_moduli_table_t standard;
        if (ozaki_init_moduli_table(16, &standard) != 0) return 1;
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
                    || !check_modes(dev, queue, pso, table, &tested)) {
                fprintf(stderr, "custom s=%d moduli=(%u,%u,...,%u) limbs=%d, expected %d\n",
                        test.s, test.first, test.second, test.last, table.M_nlimbs, test.width);
                return 1;
            }
        }
        printf("GPU CRT integer and binary64 RNE verification passed (%zu cases)\n", tested);
    }
    return 0;
}
