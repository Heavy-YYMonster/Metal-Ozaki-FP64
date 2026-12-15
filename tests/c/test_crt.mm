#include "ozaki_shader_test.h"
#include "oracle/ozaki_oracle.h"

using namespace shader_test;

struct probe_case {
    std::string name;
    magnitude mag;
    int sign;
    int scale;
    uint64_t want_bits;
};

struct crt_probe_result {
    magnitude mag;
    int32_t sign;
    int32_t nmag;
    uint32_t bits_lo;
    uint32_t bits_hi;
};

static_assert(sizeof(crt_probe_result) == 64);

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

    const magnitude near_half = signed_endpoint(table);
    all.push_back({"positive signed CRT endpoint", near_half, 0, 0, expected_f64_bits(0, near_half, 0)});
    all.push_back({"negative signed CRT endpoint", near_half, 1, 0, expected_f64_bits(1, near_half, 0)});
    append_rounding_windows(all);

    all.erase(std::remove_if(all.begin(), all.end(), [&](const probe_case &test) {
        return !inside_signed_range(test.mag, table);
    }), all.end());
    return all;
}

static bool check_integers(id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline pso,
                           const ozaki_moduli_table_t &table, size_t *tested) {
    auto tests = boundary_cases(table);
    CrtProbe probe(dev, table, tests);
    auto out = allocate<crt_probe_result>(dev, tests.size());
    if (!out) return false;
    // A missing store must fail even for the all-zero probe.
    std::memset(out.contents, 0xA5, out.length);
    if (!probe.run(queue, pso, out)) return false;

    const auto *actual = (const crt_probe_result *)out.contents;
    bool ok = true;
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto &want = tests[i];
        int nmag = (int)want.mag.size();
        while (nmag > 0 && want.mag[(size_t)nmag - 1] == 0) --nmag;
        if (actual[i].nmag != nmag || actual[i].sign != want.sign || actual[i].mag != want.mag) {
            fprintf(stderr, "s=%d %s: signed CRT integer mismatch\n", table.s, want.name.c_str());
            ok = false;
        }
        uint64_t bits = ((uint64_t)actual[i].bits_hi << 32) | actual[i].bits_lo;
        if (bits != want.want_bits) {
            fprintf(stderr, "s=%d %s: got %016llx, expected %016llx\n", table.s,
                    want.name.c_str(), (unsigned long long)bits, (unsigned long long)want.want_bits);
            ok = false;
        }
    }
    *tested += tests.size();
    return ok;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device for CRT verification\n");
            return 77;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        auto lib = crt_library(dev, true);
        if (!queue || !lib) return 1;
        auto pso = make_pso(dev, lib, "crt_probe_integer");
        if (!pso) return 1;
        size_t tested = 0;
        if (!for_each_crt_table([&](const auto &table, bool) {
            return check_integers(dev, queue, pso, table, &tested);
        })) return 1;
        printf("GPU CRT integer and binary64 RNE verification passed (%zu cases)\n", tested);
    }
    return 0;
}
