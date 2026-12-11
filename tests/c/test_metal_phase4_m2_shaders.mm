#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki.h"
#include "ozaki_metal_scaling.h"
#include "ozaki_metal_shared.h"
#include "../../csrc/ozaki_scaling.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

/* ============================================================================
 * Host-side ABI Layout Invariants (must match MSL and future m42-host)
 * ============================================================================ */
static_assert(sizeof(ozaki_mtl_gemm_params_t) == 40, "ozaki_mtl_gemm_params_t size mismatch");
static_assert(offsetof(ozaki_mtl_gemm_params_t, M) == 0);
static_assert(offsetof(ozaki_mtl_gemm_params_t, N) == 4);
static_assert(offsetof(ozaki_mtl_gemm_params_t, M_pad) == 8);
static_assert(offsetof(ozaki_mtl_gemm_params_t, N_pad) == 12);
static_assert(offsetof(ozaki_mtl_gemm_params_t, K_pad) == 16);
static_assert(offsetof(ozaki_mtl_gemm_params_t, k_offset) == 20);
static_assert(offsetof(ozaki_mtl_gemm_params_t, k_len) == 24);
static_assert(offsetof(ozaki_mtl_gemm_params_t, accumulate_rem) == 28);
static_assert(offsetof(ozaki_mtl_gemm_params_t, swizzle_log2) == 32);
static_assert(offsetof(ozaki_mtl_gemm_params_t, pad_swizzle) == 36);
static_assert(std::is_standard_layout_v<ozaki_mtl_gemm_params_t>);
static_assert(std::is_trivially_copyable_v<ozaki_mtl_gemm_params_t>);

static_assert(sizeof(ozaki_mtl_encode_params_t) == 24, "ozaki_mtl_encode_params_t size mismatch");

static_assert(sizeof(ozaki_mtl_encode_strided_params_t) == 32,
              "ozaki_mtl_encode_strided_params_t size mismatch");
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, rows) == 0);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, cols) == 4);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, rows_pad) == 8);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, cols_pad) == 12);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, s) == 16);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, pad0) == 20);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, vec_stride) == 24);
static_assert(offsetof(ozaki_mtl_encode_strided_params_t, elem_stride) == 28);
static_assert(std::is_standard_layout_v<ozaki_mtl_encode_strided_params_t>);
static_assert(std::is_trivially_copyable_v<ozaki_mtl_encode_strided_params_t>);

static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "ozaki_mtl_crt_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_crt_epilogue_t) == 48, "ozaki_mtl_crt_epilogue_t size mismatch");

static constexpr uint64_t kCanaryQNaN = 0x7FF80000DEADBEEFULL;
static constexpr uint64_t kCanarySNaN = 0x7FF00000CAFEBABEULL;

static inline uint64_t f64_to_u64(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static inline double u64_to_f64(uint64_t bits) {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

static uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int round_up_i(int v, int align) {
    return ((v + align - 1) / align) * align;
}

static std::string find_shader_dir() {
    const char *env_dir = std::getenv("OZAKI_SHADER_DIR");
    const char *candidates[] = {
        env_dir,
        "csrc/metal/shaders",
        "../csrc/metal/shaders",
        "../../csrc/metal/shaders",
    };
    for (const char *c : candidates) {
        if (!c || c[0] == '\0') continue;
        std::string probe = std::string(c) + "/ozaki_gemm_mpp.metal";
        FILE *f = std::fopen(probe.c_str(), "rb");
        if (f) {
            std::fclose(f);
            return std::string(c);
        }
    }
    return "csrc/metal/shaders";
}

static id<MTLLibrary> compile_shader(
    id<MTLDevice> dev,
    const std::string &shader_dir,
    const char *filename,
    NSDictionary<NSString *, NSObject *> *macros)
{
    NSError *err = nil;
    NSString *dir = @(shader_dir.c_str());
    NSString *shared_hdr = [NSString stringWithContentsOfFile:
        [dir stringByAppendingPathComponent:@"../ozaki_metal_shared.h"]
        encoding:NSUTF8StringEncoding error:&err];
    if (!shared_hdr) {
        std::fprintf(stderr, "Cannot read ozaki_metal_shared.h: %s\n",
                     err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    NSString *src = [NSString stringWithContentsOfFile:
        [dir stringByAppendingPathComponent:@(filename)]
        encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        std::fprintf(stderr, "Cannot read %s: %s\n", filename,
                     err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    src = [src stringByReplacingOccurrencesOfString:@"#include \"ozaki_metal_shared.h\""
                                         withString:shared_hdr];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    opts.mathMode = MTLMathModeSafe;
    if (macros) {
        opts.preprocessorMacros = macros;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        std::fprintf(stderr, "Failed to compile %s: %s\n", filename,
                     err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (!fn) {
        std::fprintf(stderr, "Missing Metal function: %s\n", name);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "Failed to build PSO %s: %s\n", name,
                     err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    return pso;
}

/* ============================================================================
 * Suite 1: Exhaustive swizzle_tile_xy Bijection + Live GPU GEMM Parity
 * ============================================================================ */
struct u2_host {
    uint32_t x;
    uint32_t y;
};

static inline u2_host swizzle_tile_xy_host(u2_host tgid_xy, int tiles_n, int tiles_m, int swizzle_log2) {
    if (swizzle_log2 <= 0 || tiles_n <= 0 || tiles_m <= 0) {
        return tgid_xy;
    }
    const uint32_t sw = (uint32_t)(swizzle_log2 > 4 ? 4 : swizzle_log2);
    const uint32_t group_n = 1u << sw;
    const uint32_t tn = (uint32_t)tiles_n;
    const uint32_t tm = (uint32_t)tiles_m;

    const uint32_t idx = tgid_xy.y * tn + tgid_xy.x;
    const uint32_t band_tiles = tm * group_n;
    const uint32_t band = idx / band_tiles;
    const uint32_t band_x0 = band << sw;
    const uint32_t in_band = idx - band * band_tiles;
    const uint32_t band_w = (tn - band_x0 < group_n) ? (tn - band_x0) : group_n;

    const uint32_t out_y = in_band / band_w;
    const uint32_t out_x = band_x0 + (in_band - out_y * band_w);
    return {out_x, out_y};
}

static bool test_swizzle_bijection_host() {
    std::vector<std::pair<int, int>> grids;
    for (int tn = 1; tn <= 33; ++tn) {
        for (int tm = 1; tm <= 33; ++tm) {
            grids.push_back({tn, tm});
        }
    }
    grids.push_back({1, 100});
    grids.push_back({100, 1});
    grids.push_back({37, 53});
    grids.push_back({127, 65});
    grids.push_back({65, 129});

    size_t checks = 0;
    const int swizzles[] = {-2, -1, 0, 1, 2, 3, 4, 5, 16};
    for (const auto &[tn, tm] : grids) {
        const size_t total = (size_t)tn * (size_t)tm;
        std::vector<uint8_t> seen(total, 0u);
        for (int sw : swizzles) {
            std::fill(seen.begin(), seen.end(), 0u);
            for (int y = 0; y < tm; ++y) {
                for (int x = 0; x < tn; ++x) {
                    u2_host out = swizzle_tile_xy_host({(uint32_t)x, (uint32_t)y}, tn, tm, sw);
                    if (sw <= 0 && (out.x != (uint32_t)x || out.y != (uint32_t)y)) {
                        std::fprintf(stderr, "swizzle identity failed for sw=%d (%d,%d)\n", sw, x, y);
                        return false;
                    }
                    if (sw > 4) {
                        u2_host c4 = swizzle_tile_xy_host({(uint32_t)x, (uint32_t)y}, tn, tm, 4);
                        if (out.x != c4.x || out.y != c4.y) {
                            std::fprintf(stderr, "swizzle clamp failed for sw=%d (%d,%d)\n", sw, x, y);
                            return false;
                        }
                    }
                    if (out.x >= (uint32_t)tn || out.y >= (uint32_t)tm) {
                        std::fprintf(stderr, "swizzle OOB: grid=(%d,%d) sw=%d (%d,%d)->(%u,%u)\n",
                                     tn, tm, sw, x, y, out.x, out.y);
                        return false;
                    }
                    size_t pos = (size_t)out.y * (size_t)tn + (size_t)out.x;
                    if (seen[pos] != 0u) {
                        std::fprintf(stderr, "swizzle collision: grid=(%d,%d) sw=%d (%d,%d)->(%u,%u)\n",
                                     tn, tm, sw, x, y, out.x, out.y);
                        return false;
                    }
                    seen[pos] = 1u;
                }
            }
            for (size_t i = 0; i < total; ++i) {
                if (seen[i] != 1u) {
                    std::fprintf(stderr, "swizzle missed tile %zu on grid=(%d,%d) sw=%d\n",
                                 i, tn, tm, sw);
                    return false;
                }
            }
            ++checks;
        }
    }
    std::printf("  [PASS] swizzle_tile_xy exhaustive host bijection: %zu (grid, swizzle_log2) configs\n",
                checks);
    return true;
}

static bool test_gpu_gemm_swizzle(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                  const std::string &shader_dir) {
    struct TileCfg { int sm; int sn; int nsg; const char *name; };
    const TileCfg tile_cfgs[] = {
        {32, 32, 1, "32x32_1SG"},
        {128, 64, 4, "128x64_4SG"},
        {64, 64, 2, "64x64_2SG"},
    };
    struct Shape { int M; int N; int K; int kb; };
    const Shape shapes[] = {
        {1, 1, 33, 1024},
        {1, 193, 65, 1024},
        {193, 1, 65, 1024},
        {37, 53, 1025, 512},
        {131, 257, 1025, 1024},
        {199, 299, 1025, 1024},
        {67, 581, 65, 64}, /* tiles_n=19 on 32x32 => full 16-col band + 3-col partial tail for sw=4 */
    };

    ozaki_moduli_table_t tbl = {};
    if (ozaki_init_moduli_table(14, &tbl) != 0) {
        std::fprintf(stderr, "Failed to init s=14 moduli table\n");
        return false;
    }
    const int s = tbl.s;
    std::vector<uint32_t> mods_u32(OZAKI_MTL_MAX_MODULI, 0u);
    for (int t = 0; t < s; ++t) mods_u32[(size_t)t] = tbl.m[t];
    id<MTLBuffer> buf_mod = [dev newBufferWithBytes:mods_u32.data()
                                             length:mods_u32.size() * sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
    if (!buf_mod) return false;

    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t cases_checked = 0;

    for (const auto &tc : tile_cfgs) {
        NSDictionary *macros = @{
            @"OZAKI_TILE_SM": @(tc.sm),
            @"OZAKI_TILE_SN": @(tc.sn),
            @"OZAKI_TILE_NSG": @(tc.nsg),
        };
        id<MTLLibrary> lib = compile_shader(dev, shader_dir, "ozaki_gemm_mpp.metal", macros);
        if (!lib) return false;
        id<MTLComputePipelineState> pso_raw = make_pso(dev, lib, "mpp_int8_gemm_raw_block");
        id<MTLComputePipelineState> pso_mod = make_pso(dev, lib, "mpp_int8_gemm_mod_u8");
        if (!pso_raw || !pso_mod) return false;

        for (const auto &sh : shapes) {
            const int M = sh.M;
            const int N = sh.N;
            const int K = sh.K;
            const int M_pad = round_up_i(M, tc.sm);
            const int N_pad = round_up_i(N, tc.sn);
            const int K_pad = round_up_i(K, 32);

            const size_t a_plane = (size_t)M_pad * (size_t)K_pad;
            const size_t b_plane = (size_t)N_pad * (size_t)K_pad;
            const size_t c_plane = (size_t)M * (size_t)N;

            id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)s * a_plane
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)s * b_plane
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufRaw = [dev newBufferWithLength:c_plane * sizeof(int32_t)
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufRem = [dev newBufferWithLength:(size_t)s * c_plane
                                                    options:MTLResourceStorageModeShared];
            if (!bufA || !bufB || !bufRaw || !bufRem) return false;

            auto *pA = static_cast<int8_t *>(bufA.contents);
            auto *pB = static_cast<int8_t *>(bufB.contents);
            std::memset(pA, 0, (size_t)s * a_plane);
            std::memset(pB, 0, (size_t)s * b_plane);

            for (int t = 0; t < s; ++t) {
                int8_t *At = pA + (size_t)t * a_plane;
                int8_t *Bt = pB + (size_t)t * b_plane;
                const int m = tbl.m[t];
                for (int i = 0; i < M; ++i) {
                    for (int k = 0; k < K; ++k) {
                        uint8_t r = (uint8_t)(splitmix64(rng) % (uint64_t)m);
                        At[(size_t)i * (size_t)K_pad + (size_t)k] = ozaki_center_mod_u8(r, (uint16_t)m);
                    }
                }
                for (int j = 0; j < N; ++j) {
                    for (int k = 0; k < K; ++k) {
                        uint8_t r = (uint8_t)(splitmix64(rng) % (uint64_t)m);
                        Bt[(size_t)j * (size_t)K_pad + (size_t)k] = ozaki_center_mod_u8(r, (uint16_t)m);
                    }
                }
            }

            /* CPU reference for raw_block (first K-block <= 1024 on slice 0) and full mod_u8 across s=14. */
            const int raw_klen = std::min(sh.kb, K_pad);
            std::vector<int32_t> ref_raw(c_plane, 0);
            for (int i = 0; i < M; ++i) {
                const int8_t *arow = pA + (size_t)i * (size_t)K_pad;
                for (int j = 0; j < N; ++j) {
                    const int8_t *bcol = pB + (size_t)j * (size_t)K_pad;
                    int32_t acc = 0;
                    for (int k = 0; k < raw_klen; ++k) {
                        acc += (int32_t)arow[k] * (int32_t)bcol[k];
                    }
                    ref_raw[(size_t)i * (size_t)N + (size_t)j] = acc;
                }
            }

            std::vector<uint8_t> ref_rem((size_t)s * c_plane, 0u);
            /* Compute exact CPU reference on all elements for smaller shapes and sampled+corners for largest. */
            const bool full_cpu_mod = ((size_t)M * (size_t)N <= 10000);
            if (full_cpu_mod) {
                for (int t = 0; t < s; ++t) {
                    const int8_t *At = pA + (size_t)t * a_plane;
                    const int8_t *Bt = pB + (size_t)t * b_plane;
                    const int64_t m = tbl.m[t];
                    for (int i = 0; i < M; ++i) {
                        const int8_t *arow = At + (size_t)i * (size_t)K_pad;
                        for (int j = 0; j < N; ++j) {
                            const int8_t *bcol = Bt + (size_t)j * (size_t)K_pad;
                            int64_t acc = 0;
                            for (int k = 0; k < K; ++k) {
                                acc += (int64_t)arow[k] * (int64_t)bcol[k];
                            }
                            int64_t rem = acc % m;
                            if (rem < 0) rem += m;
                            ref_rem[(size_t)t * c_plane + (size_t)i * (size_t)N + (size_t)j] = (uint8_t)rem;
                        }
                    }
                }
            }

            std::vector<int32_t> base_raw;
            std::vector<uint8_t> base_rem;
            const int swizzles[] = {-1, 0, 1, 2, 3, 4, 5};
            for (int sw : swizzles) {
                /* 1. Test mpp_int8_gemm_raw_block */
                std::memset(bufRaw.contents, 0xCC, c_plane * sizeof(int32_t));
                ozaki_mtl_gemm_params_t gp_raw = {};
                gp_raw.M = M;
                gp_raw.N = N;
                gp_raw.M_pad = M_pad;
                gp_raw.N_pad = N_pad;
                gp_raw.K_pad = K_pad;
                gp_raw.k_offset = 0;
                gp_raw.k_len = raw_klen;
                gp_raw.accumulate_rem = 0;
                gp_raw.swizzle_log2 = sw;
                gp_raw.pad_swizzle = 0;

                id<MTLCommandBuffer> cb1 = [queue commandBuffer];
                if (!cb1 || !ozaki_metal_encode_raw_k_block(
                        cb1, pso_raw, tc.sm, tc.sn, tc.nsg, 1, bufA, bufB, bufRaw, gp_raw)) {
                    std::fprintf(stderr, "Failed encoding raw_block sw=%d\n", sw);
                    return false;
                }
                [cb1 commit];
                [cb1 waitUntilCompleted];
                if (cb1.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "raw_block command buffer failed sw=%d\n", sw);
                    return false;
                }

                const auto *got_raw = static_cast<const int32_t *>(bufRaw.contents);
                if (std::memcmp(got_raw, ref_raw.data(), c_plane * sizeof(int32_t)) != 0) {
                    std::fprintf(stderr,
                                 "raw_block MISMATCH tile=%s shape=(%d,%d,%d) sw=%d\n",
                                 tc.name, M, N, K, sw);
                    return false;
                }
                if (sw == 0) {
                    base_raw.assign(got_raw, got_raw + c_plane);
                } else if (!base_raw.empty() &&
                           std::memcmp(got_raw, base_raw.data(), c_plane * sizeof(int32_t)) != 0) {
                    std::fprintf(stderr, "raw_block sw=%d diverged from sw=0\n", sw);
                    return false;
                }

                /* 2. Test mpp_int8_gemm_mod_u8 across all s=14 moduli and K-blocks */
                std::memset(bufRem.contents, 0xEE, (size_t)s * c_plane);
                id<MTLCommandBuffer> cb2 = [queue commandBuffer];
                if (!cb2) return false;
                for (int k0 = 0; k0 < K_pad; k0 += sh.kb) {
                    ozaki_mtl_gemm_params_t gp = {};
                    gp.M = M;
                    gp.N = N;
                    gp.M_pad = M_pad;
                    gp.N_pad = N_pad;
                    gp.K_pad = K_pad;
                    gp.k_offset = k0;
                    gp.k_len = std::min(sh.kb, K_pad - k0);
                    gp.accumulate_rem = (k0 != 0) ? 1 : 0;
                    gp.swizzle_log2 = sw;
                    gp.pad_swizzle = 0;

                    id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                    if (!enc) return false;
                    NSUInteger sgw = pso_mod.threadExecutionWidth;
                    [enc setComputePipelineState:pso_mod];
                    [enc setBuffer:bufA offset:0 atIndex:0];
                    [enc setBuffer:bufB offset:0 atIndex:1];
                    [enc setBuffer:bufRem offset:0 atIndex:2];
                    [enc setBuffer:buf_mod offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N_pad / tc.sn),
                                                          (NSUInteger)(M_pad / tc.sm),
                                                          (NSUInteger)s)
                        threadsPerThreadgroup:MTLSizeMake(sgw * (NSUInteger)tc.nsg, 1, 1)];
                    [enc endEncoding];
                }
                [cb2 commit];
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "mod_u8 command buffer failed sw=%d\n", sw);
                    return false;
                }

                const auto *got_rem = static_cast<const uint8_t *>(bufRem.contents);
                if (full_cpu_mod) {
                    if (std::memcmp(got_rem, ref_rem.data(), (size_t)s * c_plane) != 0) {
                        std::fprintf(stderr,
                                     "mod_u8 CPU ref MISMATCH tile=%s shape=(%d,%d,%d) sw=%d\n",
                                     tc.name, M, N, K, sw);
                        return false;
                    }
                } else {
                    /* Verify corners + deterministic interior samples against exact CPU dot product. */
                    const int sample_rows[] = {0, 1, M / 2, M - 2, M - 1};
                    const int sample_cols[] = {0, 1, N / 2, N - 2, N - 1};
                    for (int r : sample_rows) {
                        if (r < 0 || r >= M) continue;
                        for (int c : sample_cols) {
                            if (c < 0 || c >= N) continue;
                            for (int t = 0; t < s; ++t) {
                                const int8_t *arow = pA + (size_t)t * a_plane + (size_t)r * (size_t)K_pad;
                                const int8_t *bcol = pB + (size_t)t * b_plane + (size_t)c * (size_t)K_pad;
                                int64_t acc = 0;
                                for (int k = 0; k < K; ++k) acc += (int64_t)arow[k] * (int64_t)bcol[k];
                                int64_t m = tbl.m[t];
                                int64_t rem = acc % m;
                                if (rem < 0) rem += m;
                                uint8_t got = got_rem[(size_t)t * c_plane + (size_t)r * (size_t)N + (size_t)c];
                                if (got != (uint8_t)rem) {
                                    std::fprintf(stderr,
                                                 "mod_u8 sample MISMATCH tile=%s shape=(%d,%d,%d) sw=%d (%d,%d,t=%d): got=%u want=%lld\n",
                                                 tc.name, M, N, K, sw, r, c, t, got, (long long)rem);
                                    return false;
                                }
                            }
                        }
                    }
                }
                if (sw == 0) {
                    base_rem.assign(got_rem, got_rem + (size_t)s * c_plane);
                } else if (!base_rem.empty() &&
                           std::memcmp(got_rem, base_rem.data(), (size_t)s * c_plane) != 0) {
                    std::fprintf(stderr,
                                 "mod_u8 sw=%d diverged from sw=0 tile=%s shape=(%d,%d,%d)\n",
                                 sw, tc.name, M, N, K);
                    return false;
                }
                ++cases_checked;
            }
        }
    }

    std::printf("  [PASS] GPU mpp_int8_gemm_raw_block & mpp_int8_gemm_mod_u8 swizzle parity: %zu dispatches (0 bit mismatches)\n",
                cases_checked);
    return true;
}

/* ============================================================================
 * Suite 2: encode_direct_strided_u2 & encode_trans_strided_u2 Parity
 * ============================================================================ */
struct BlasLayoutSpec {
    const char *name;
    ozaki_order_t order;
    ozaki_transpose_t trans_a;
    ozaki_transpose_t trans_b;
};

static constexpr BlasLayoutSpec kAll8Layouts[8] = {
    {"RowMajor_NN", OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS},
    {"RowMajor_NT", OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS},
    {"RowMajor_TN", OZAKI_ROW_MAJOR, OZAKI_TRANS,    OZAKI_NO_TRANS},
    {"RowMajor_TT", OZAKI_ROW_MAJOR, OZAKI_TRANS,    OZAKI_TRANS},
    {"ColMajor_NN", OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS},
    {"ColMajor_NT", OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS},
    {"ColMajor_TN", OZAKI_COL_MAJOR, OZAKI_TRANS,    OZAKI_NO_TRANS},
    {"ColMajor_TT", OZAKI_COL_MAJOR, OZAKI_TRANS,    OZAKI_TRANS},
};

struct StridedOperandMeta {
    uint32_t vec_stride;   /* stride between logical vectors (rows of op(A) or cols of op(B)) */
    uint32_t elem_stride;  /* stride along K */
    int phys_outer;        /* physical outer count */
    int phys_inner;        /* physical inner count (<= ld) */
    int ld;
    bool is_direct;        /* true => elem_stride == 1 (direct), false => vec_stride == 1 (trans) */
};

static StridedOperandMeta make_a_meta(const BlasLayoutSpec &lay, int M, int K, int pad_ld) {
    /* RowMajor NoTrans or ColMajor Trans => A[i, k] = A[i * ld + k], direct along K (ld >= K) */
    bool direct = (lay.order == OZAKI_ROW_MAJOR && lay.trans_a == OZAKI_NO_TRANS) ||
                  (lay.order == OZAKI_COL_MAJOR && lay.trans_a == OZAKI_TRANS);
    if (direct) {
        int ld = K + pad_ld;
        return {(uint32_t)ld, 1u, M, K, ld, true};
    }
    int ld = M + pad_ld;
    return {1u, (uint32_t)ld, K, M, ld, false};
}

static StridedOperandMeta make_b_meta(const BlasLayoutSpec &lay, int K, int N, int pad_ld) {
    /* Logical vectors of B are its N columns, each of length K.
     * RowMajor Trans or ColMajor NoTrans => B[k, j] = B[j * ld + k], direct along K (ld >= K) */
    bool direct = (lay.order == OZAKI_ROW_MAJOR && lay.trans_b == OZAKI_TRANS) ||
                  (lay.order == OZAKI_COL_MAJOR && lay.trans_b == OZAKI_NO_TRANS);
    if (direct) {
        int ld = K + pad_ld;
        return {(uint32_t)ld, 1u, N, K, ld, true};
    }
    int ld = N + pad_ld;
    return {1u, (uint32_t)ld, K, N, ld, false};
}

static double make_adversarial_f64(uint64_t &rng, size_t idx) {
    switch (idx % 23) {
        case 0: return 0.0;
        case 1: return -0.0;
        case 2: return u64_to_f64(0x0000000000000001ULL); /* +min subnormal */
        case 3: return u64_to_f64(0x8000000000000001ULL); /* -min subnormal */
        case 4: return u64_to_f64(0x000FFFFFFFFFFFFFULL); /* +max subnormal */
        case 5: return u64_to_f64(0x800FFFFFFFFFFFFFULL); /* -max subnormal */
        case 6: return u64_to_f64(0x0010000000000000ULL); /* +DBL_MIN */
        case 7: return u64_to_f64(0x8010000000000000ULL); /* -DBL_MIN */
        case 8: return 1.0;
        case 9: return -1.0;
        case 10: return std::ldexp(1.75, -60);
        case 11: return std::ldexp(-1.125, -35);
        case 12: return std::ldexp(1.999999999999, 40);
        case 13: return std::ldexp(-1.333333333333, -1050);
        case 14: return std::ldexp(1.5, 300);
        case 15: return std::ldexp(-1.25, -300);
        case 16: return DBL_MAX * 0.25;
        case 17: return -DBL_MAX * 0.25;
        default: {
            uint64_t r = splitmix64(rng);
            int exp_unb = (int)(r % 401ULL) - 200; /* [-200, 200] */
            uint64_t frac = splitmix64(rng) & 0x000FFFFFFFFFFFFFULL;
            uint64_t sign = (r >> 63) & 1ULL;
            uint64_t bits = (sign << 63) | ((uint64_t)(exp_unb + 1023) << 52) | frac;
            return u64_to_f64(bits);
        }
    }
}

static bool test_gpu_encode_strided(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                    const std::string &shader_dir) {
    id<MTLLibrary> lib = compile_shader(dev, shader_dir, "ozaki_encode.metal", nil);
    if (!lib) return false;
    id<MTLComputePipelineState> pso_a = make_pso(dev, lib, "encode_a_u2");
    id<MTLComputePipelineState> pso_b = make_pso(dev, lib, "encode_b_nt_u2");
    id<MTLComputePipelineState> pso_dir = make_pso(dev, lib, "encode_direct_strided_u2");
    id<MTLComputePipelineState> pso_tr = make_pso(dev, lib, "encode_trans_strided_u2");
    id<MTLComputePipelineState> pso_dir_v4 = make_pso(dev, lib, "encode_direct_strided_vec4_u2");
    id<MTLComputePipelineState> pso_tr_v4 = make_pso(dev, lib, "encode_trans_strided_vec4_u2");
    id<MTLComputePipelineState> pso_tr_v4_128 = make_pso(dev, lib, "encode_trans_strided_vec4_128_u2");
    if (!pso_a || !pso_b || !pso_dir || !pso_tr || !pso_dir_v4 || !pso_tr_v4 || !pso_tr_v4_128) return false;

    ozaki_moduli_table_t tbl14 = {}, tbl24 = {}, tbl_custom = {};
    if (ozaki_init_moduli_table(14, &tbl14) != 0 || ozaki_init_moduli_table(24, &tbl24) != 0) {
        return false;
    }
    const uint16_t custom_mods[5] = {256u, 255u, 253u, 251u, 191u};
    if (ozaki_init_custom_moduli_table(5, custom_mods, &tbl_custom) != 0) return false;
    const ozaki_moduli_table_t *tables[] = {&tbl14, &tbl24, &tbl_custom};

    struct Shape { int M; int N; int K; int pad_ld; size_t prefix_elems; };
    const Shape shapes[] = {
        {1,  1,  1,  0, 0},
        {1,  1,  1,  5, 1},   /* byte_offset = 8 */
        {1, 37, 53,  7, 3},   /* byte_offset = 24 */
        {37, 1, 53, 11, 9},   /* byte_offset = 72 */
        {37, 53, 1,  4, 17},  /* byte_offset = 136 */
        {17, 19, 33, 9, 513}, /* byte_offset = 4104 */
        {65, 97, 131, 19, 7}, /* byte_offset = 56 */
    };

    uint64_t rng = 0xCAFE0042DEADBEEFULL;
    size_t total_dispatches = 0;

    auto verify_operand = [&](const ozaki_moduli_table_t &tbl,
                              int rows, int cols,
                              const StridedOperandMeta &meta,
                              size_t prefix_elems,
                              const char *tag) -> bool {
        const int rows_pad = round_up_i(rows, 32);
        const int cols_pad = round_up_i(cols, 32);
        const size_t suffix_elems = 13;
        const size_t active_span = (size_t)(meta.phys_outer - 1) * (size_t)meta.ld + (size_t)meta.phys_inner;
        const size_t total_elems = prefix_elems + active_span + suffix_elems;
        const size_t byte_offset = prefix_elems * sizeof(double);

        id<MTLBuffer> val_buf = [dev newBufferWithLength:total_elems * sizeof(double)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_buf = [dev newBufferWithLength:(size_t)rows * sizeof(int32_t)
                                                options:MTLResourceStorageModeShared];
        const size_t plane_stride = (size_t)rows_pad * (size_t)cols_pad;
        id<MTLBuffer> out_buf = [dev newBufferWithLength:(size_t)tbl.s * plane_stride
                                                 options:MTLResourceStorageModeShared];
        std::vector<uint32_t> mods_u32(OZAKI_MTL_MAX_MODULI, 0u);
        for (int t = 0; t < tbl.s; ++t) mods_u32[(size_t)t] = tbl.m[t];
        id<MTLBuffer> mod_buf = [dev newBufferWithBytes:mods_u32.data()
                                                 length:mods_u32.size() * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
        if (!val_buf || !sh_buf || !out_buf || !mod_buf) return false;

        /* Poison ENTIRE input buffer with alternating qNaN/sNaN canaries! */
        auto *raw_u64 = static_cast<uint64_t *>(val_buf.contents);
        for (size_t idx = 0; idx < total_elems; ++idx) {
            raw_u64[idx] = (idx & 1u) ? kCanarySNaN : kCanaryQNaN;
        }
        auto *vals = reinterpret_cast<double *>(static_cast<uint8_t *>(val_buf.contents) + byte_offset);
        auto *shifts = static_cast<int32_t *>(sh_buf.contents);

        /* Choose diverse shifts hitting total_shift <= -53, [-52,-1], 0, [1,11]
         * (64-bit fast pre-shift, including s=16 shift=58 and exact upper boundary 63),
         * [12,24] (slow post-shift boundary 64), and > 24 (pow2_mod_u32). */
        for (int r = 0; r < rows; ++r) {
            static const int32_t shift_choices[] = {
                -200, -40, 0, 12, 30, 52, 58, 63, 64, 80, 150, 1080
            };
            shifts[r] = shift_choices[(size_t)(r + cols) % 12];
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                size_t idx = (size_t)r * (size_t)meta.vec_stride + (size_t)c * (size_t)meta.elem_stride;
                vals[idx] = make_adversarial_f64(rng, (size_t)r * 31u + (size_t)c);
            }
        }

        /* Poison output planes with 0x5A to prove zero-padding is written everywhere. */
        std::memset(out_buf.contents, 0x5A, (size_t)tbl.s * plane_stride);

        ozaki_mtl_encode_strided_params_t ep = {};
        ep.rows = rows;
        ep.cols = cols;
        ep.rows_pad = rows_pad;
        ep.cols_pad = cols_pad;
        ep.s = tbl.s;
        ep.pad0 = 0;
        ep.vec_stride = meta.vec_stride;
        ep.elem_stride = meta.elem_stride;

        id<MTLComputePipelineState> pso = meta.is_direct ? pso_dir : pso_tr;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:val_buf offset:byte_offset atIndex:0];
        [enc setBuffer:sh_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBuffer:mod_buf offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((cols_pad + 15) / 16),
                                              (NSUInteger)((rows_pad + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "encode strided dispatch failed (%s)\n", tag);
            return false;
        }

        const auto *got = static_cast<const int8_t *>(out_buf.contents);
        int8_t ref_res[OZAKI_MAX_MODULI] = {};
        for (int r = 0; r < rows_pad; ++r) {
            for (int c = 0; c < cols_pad; ++c) {
                const size_t dst_off = (size_t)r * (size_t)cols_pad + (size_t)c;
                if (r >= rows || c >= cols) {
                    for (int t = 0; t < tbl.s; ++t) {
                        if (got[(size_t)t * plane_stride + dst_off] != 0) {
                            std::fprintf(stderr,
                                         "encode padding non-zero (%s) at (%d,%d,t=%d): got=%d\n",
                                         tag, r, c, t, (int)got[(size_t)t * plane_stride + dst_off]);
                            return false;
                        }
                    }
                    continue;
                }
                const double x = vals[(size_t)r * (size_t)meta.vec_stride + (size_t)c * (size_t)meta.elem_stride];
                if (ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(x), shifts[r],
                                              tbl.s, tbl.m, ref_res, nullptr, nullptr, nullptr) != 0) {
                    std::fprintf(stderr, "C11 encode failed on finite value (%s)\n", tag);
                    return false;
                }
                for (int t = 0; t < tbl.s; ++t) {
                    int8_t g = got[(size_t)t * plane_stride + dst_off];
                    if (g != ref_res[t]) {
                        std::fprintf(stderr,
                                     "encode MISMATCH (%s) s=%d (%d,%d,t=%d m=%u) x=%016llx sh=%d: got=%d want=%d\n",
                                     tag, tbl.s, r, c, t, tbl.m[t],
                                     (unsigned long long)f64_to_u64(x), shifts[r],
                                     (int)g, (int)ref_res[t]);
                        return false;
                    }
                }
            }
        }
        ++total_dispatches;

        /* Also verify vectorized char4 1-mulhi encoders match bit-for-bit on every strided layout & offset. */
        {
            std::vector<int8_t> strided_copy(got, got + (size_t)tbl.s * plane_stride);
            std::memset(out_buf.contents, 0x5A, (size_t)tbl.s * plane_stride);
            id<MTLComputePipelineState> pso_v4 = meta.is_direct ? pso_dir_v4 : pso_tr_v4;
            id<MTLCommandBuffer> cb_v4 = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc_v4 = [cb_v4 computeCommandEncoder];
            if (!cb_v4 || !enc_v4) return false;
            [enc_v4 setComputePipelineState:pso_v4];
            [enc_v4 setBuffer:val_buf offset:byte_offset atIndex:0];
            [enc_v4 setBuffer:sh_buf offset:0 atIndex:1];
            [enc_v4 setBuffer:out_buf offset:0 atIndex:2];
            [enc_v4 setBuffer:mod_buf offset:0 atIndex:3];
            [enc_v4 setBytes:&ep length:sizeof(ep) atIndex:4];
            if (meta.is_direct) {
                const NSUInteger cols_c4 = (NSUInteger)(cols_pad >> 2);
                [enc_v4 dispatchThreadgroups:MTLSizeMake((cols_c4 + 31) / 32,
                                                         ((NSUInteger)rows_pad + 3) / 4, 1)
                       threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                [enc_v4 dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 63) / 64,
                                                         ((NSUInteger)rows_pad + 15) / 16, 1)
                       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
            [enc_v4 endEncoding];
            [cb_v4 commit];
            [cb_v4 waitUntilCompleted];
            if (cb_v4.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "encode vec4 dispatch failed (%s)\n", tag);
                return false;
            }
            if (std::memcmp(out_buf.contents, strided_copy.data(), (size_t)tbl.s * plane_stride) != 0) {
                std::fprintf(stderr, "Vectorized vec4 encode diverged from strided encode (%s)\n", tag);
                return false;
            }
            ++total_dispatches;

            if (!meta.is_direct) {
                std::memset(out_buf.contents, 0x5A, (size_t)tbl.s * plane_stride);
                id<MTLCommandBuffer> cb_128 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc_128 = [cb_128 computeCommandEncoder];
                if (!cb_128 || !enc_128) return false;
                [enc_128 setComputePipelineState:pso_tr_v4_128];
                [enc_128 setBuffer:val_buf offset:byte_offset atIndex:0];
                [enc_128 setBuffer:sh_buf offset:0 atIndex:1];
                [enc_128 setBuffer:out_buf offset:0 atIndex:2];
                [enc_128 setBuffer:mod_buf offset:0 atIndex:3];
                [enc_128 setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc_128 dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 127) / 128,
                                                          ((NSUInteger)rows_pad + 15) / 16, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc_128 endEncoding];
                [cb_128 commit];
                [cb_128 waitUntilCompleted];
                if (cb_128.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "encode vec4_128 dispatch failed (%s)\n", tag);
                    return false;
                }
                if (std::memcmp(out_buf.contents, strided_copy.data(), (size_t)tbl.s * plane_stride) != 0) {
                    std::fprintf(stderr, "Vectorized vec4_128 trans encode diverged (%s)\n", tag);
                    return false;
                }
                ++total_dispatches;
            }
        }

        /* On contiguous zero-offset inputs, also verify legacy encode_a_u2 / encode_b_nt_u2 match bit-for-bit. */
        if (prefix_elems == 0 && meta.ld == meta.phys_inner) {
            std::vector<int8_t> strided_copy(got, got + (size_t)tbl.s * plane_stride);
            std::memset(out_buf.contents, 0x5A, (size_t)tbl.s * plane_stride);
            ozaki_mtl_encode_params_t leg = {rows, cols, rows_pad, cols_pad, tbl.s, 0};
            id<MTLComputePipelineState> pso_leg = meta.is_direct ? pso_a : pso_b;
            id<MTLCommandBuffer> cb_leg = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc_leg = [cb_leg computeCommandEncoder];
            if (!cb_leg || !enc_leg) return false;
            [enc_leg setComputePipelineState:pso_leg];
            [enc_leg setBuffer:val_buf offset:0 atIndex:0];
            [enc_leg setBuffer:sh_buf offset:0 atIndex:1];
            [enc_leg setBuffer:out_buf offset:0 atIndex:2];
            [enc_leg setBuffer:mod_buf offset:0 atIndex:3];
            [enc_leg setBytes:&leg length:sizeof(leg) atIndex:4];
            [enc_leg dispatchThreadgroups:MTLSizeMake((NSUInteger)((cols_pad + 15) / 16),
                                                      (NSUInteger)((rows_pad + 15) / 16), 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc_leg endEncoding];
            [cb_leg commit];
            [cb_leg waitUntilCompleted];
            if (cb_leg.status != MTLCommandBufferStatusCompleted) return false;
            if (std::memcmp(out_buf.contents, strided_copy.data(), (size_t)tbl.s * plane_stride) != 0) {
                std::fprintf(stderr, "Legacy encode diverged from strided encode (%s)\n", tag);
                return false;
            }
        }
        return true;
    };

    for (const ozaki_moduli_table_t *tbl : tables) {
        for (const auto &sh : shapes) {
            for (const auto &lay : kAll8Layouts) {
                StridedOperandMeta ma = make_a_meta(lay, sh.M, sh.K, sh.pad_ld);
                StridedOperandMeta mb = make_b_meta(lay, sh.K, sh.N, sh.pad_ld);
                std::string tag_a = std::string(lay.name) + "_A";
                std::string tag_b = std::string(lay.name) + "_B";
                if (!verify_operand(*tbl, sh.M, sh.K, ma, sh.prefix_elems, tag_a.c_str())) return false;
                if (!verify_operand(*tbl, sh.N, sh.K, mb, sh.prefix_elems, tag_b.c_str())) return false;
            }
        }
    }

    std::printf("  [PASS] encode_direct_strided_u2 & encode_trans_strided_u2: %zu dispatches across all 8 layouts + NaN padding canaries (0 bit mismatches)\n",
                total_dispatches);
    return true;
}

/* ============================================================================
 * Suite 3: ozaki_metal_gpu_shifts_strided (FAST & ACCU) + C0 Pre-Write NaN Scan
 * ============================================================================ */
static bool test_gpu_scaling_strided(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                     const std::string &shader_dir) {
    id<MTLLibrary> lib_scale = compile_shader(dev, shader_dir, "ozaki_scaling.metal", nil);
    if (!lib_scale) return false;
    NSDictionary *gemm_macros = @{
        @"OZAKI_TILE_SM": @(32),
        @"OZAKI_TILE_SN": @(32),
        @"OZAKI_TILE_NSG": @(1),
    };
    id<MTLLibrary> lib_gemm = compile_shader(dev, shader_dir, "ozaki_gemm_mpp.metal", gemm_macros);
    if (!lib_gemm) return false;
    id<MTLComputePipelineState> pso_raw = make_pso(dev, lib_gemm, "mpp_int8_gemm_raw_block");
    if (!pso_raw) return false;

    ozaki_metal_scaling *scaling = ozaki_metal_scaling_create(dev, lib_scale);
    if (!scaling) {
        std::fprintf(stderr, "ozaki_metal_scaling_create failed\n");
        return false;
    }

    auto cleanup = [&]() { ozaki_metal_scaling_destroy(scaling); };

    ozaki_moduli_table_t tbl = {};
    if (ozaki_init_moduli_table(14, &tbl) != 0) {
        cleanup();
        return false;
    }
    const double log2_budget = ozaki_scaling_log2_budget(&tbl);
    const double half_budget = 0.5 * log2_budget;
    const double frac_part = half_budget - std::floor(half_budget);
    const double exact_floor_norm = std::pow(2.0, frac_part); /* 0.5*log2_budget - log2(exact_floor_norm) = exact integer! */

    struct ScaleShape { int M; int N; int K; int pad_a; int pad_b; int pad_c; size_t off_a; size_t off_b; size_t off_c; };
    const ScaleShape shapes[] = {
        {1,  1,  1,  0,  0,  0,   0,   0,   0},
        {1, 35, 67,  5,  7,  9,   3,   5,   7},
        {35, 1, 67,  7,  3,  5,   9,   1,  11},
        {35, 67, 1,  3,  5,  7,  17,  13,   3},
        {37, 53, 71, 11, 13, 17,  9,  21,  33},
        {65, 97, 1025, 9, 11, 13, 2049, 513, 1025}, /* cross-K-block ACCU + >16KB offset! */
    };

    uint64_t rng = 0x55AA33CC11EE7799ULL;
    size_t layout_checks = 0;
    size_t host_fallback_hits = 0;
    size_t nonfinite_checks = 0;

    for (const auto &sh : shapes) {
        const int M = sh.M, N = sh.N, K = sh.K;
        for (const auto &lay : kAll8Layouts) {
            const StridedOperandMeta ma = make_a_meta(lay, M, K, sh.pad_a);
            const StridedOperandMeta mb = make_b_meta(lay, K, N, sh.pad_b);
            const bool c_row_major = (lay.order == OZAKI_ROW_MAJOR);
            const int ldc = (c_row_major ? N : M) + sh.pad_c;
            const uint32_t c_row_stride = c_row_major ? (uint32_t)ldc : 1u;
            const uint32_t c_col_stride = c_row_major ? 1u : (uint32_t)ldc;
            const int c_phys_outer = c_row_major ? M : N;
            const int c_phys_inner = c_row_major ? N : M;

            const size_t suffix = 11;
            const size_t a_total = sh.off_a + (size_t)(ma.phys_outer - 1) * (size_t)ma.ld + (size_t)ma.phys_inner + suffix;
            const size_t b_total = sh.off_b + (size_t)(mb.phys_outer - 1) * (size_t)mb.ld + (size_t)mb.phys_inner + suffix;
            const size_t c_total = sh.off_c + (size_t)(c_phys_outer - 1) * (size_t)ldc + (size_t)c_phys_inner + suffix;

            id<MTLBuffer> bufA = [dev newBufferWithLength:a_total * sizeof(double)
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [dev newBufferWithLength:b_total * sizeof(double)
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [dev newBufferWithLength:c_total * sizeof(double)
                                                  options:MTLResourceStorageModeShared];
            if (!bufA || !bufB || !bufC) {
                cleanup();
                return false;
            }

            /* Poison ALL buffers with qNaN/sNaN padding canaries! */
            auto poison_all = [](id<MTLBuffer> buf, size_t n) {
                auto *p = static_cast<uint64_t *>(buf.contents);
                for (size_t i = 0; i < n; ++i) p[i] = (i & 1u) ? kCanarySNaN : kCanaryQNaN;
            };
            poison_all(bufA, a_total);
            poison_all(bufB, b_total);
            poison_all(bufC, c_total);

            const size_t a_boff = sh.off_a * sizeof(double);
            const size_t b_boff = sh.off_b * sizeof(double);
            const size_t c_boff = sh.off_c * sizeof(double);

            auto *a_ptr = reinterpret_cast<double *>(static_cast<uint8_t *>(bufA.contents) + a_boff);
            auto *b_ptr = reinterpret_cast<double *>(static_cast<uint8_t *>(bufB.contents) + b_boff);
            auto *c_ptr = reinterpret_cast<double *>(static_cast<uint8_t *>(bufC.contents) + c_boff);

            /* Populate active A with diverse regimes including all-zero, subnormals, huge, wide, and floor-boundary! */
            for (int i = 0; i < M; ++i) {
                for (int k = 0; k < K; ++k) {
                    size_t idx = (size_t)i * (size_t)ma.vec_stride + (size_t)k * (size_t)ma.elem_stride;
                    double v = 0.0;
                    if (i == 0 && M >= 5) {
                        v = (k & 1) ? -0.0 : 0.0; /* all-zero row */
                    } else if (i == 1 && M >= 5) {
                        /* Subnormal-only row */
                        v = u64_to_f64((uint64_t)((k % 7) + 1) | ((k & 1) ? (1ULL << 63) : 0ULL));
                    } else if (i == 2 && M >= 5) {
                        /* Exact floor-boundary vector (forces finish_fast_scaling host fallback!) */
                        v = exact_floor_norm / std::sqrt((double)K);
                        if (k & 1) v = -v;
                    } else if (i == 3 && M >= 5) {
                        /* Wide dynamic range: 1e200 mixed with 1e-200 */
                        v = (k == 0) ? 1e200 : ((k & 1) ? 1e-200 : -1e195);
                    } else if (i == 4 && M >= 5) {
                        /* Huge magnitude near DBL_MAX / K */
                        v = (k & 1) ? 1e300 : -5e299;
                    } else if (i == 5 && M >= 7 && K >= 64) {
                        /* Adversarial single-pass running-max ramp: starts at 2^-1074 subnormal,
                         * ramps >50 binades, and ends right at a floor boundary. */
                        v = (k + 1 < K)
                            ? std::ldexp(1.5, -1074 + (k % 64))
                            : (exact_floor_norm * std::ldexp(1.0, -900));
                    } else if (i == 6 && M >= 7 && K >= 64) {
                        /* Repeated >50-binade jumps across the full binary64 exponent span */
                        int step = (k * 38) / K;
                        v = std::ldexp((k & 1) ? -1.75 : 1.75, -1050 + step * 52);
                    } else {
                        /* Exact floor-boundary on row 0 when M < 5 (e.g. M == 1), else random normal */
                        if (i == 0 && K > 1) {
                            v = (k == 0) ? exact_floor_norm : 0.0;
                        } else {
                            uint64_t r = splitmix64(rng);
                            int exp_u = (int)(r % 60ULL) - 30;
                            double mant = 1.0 + (double)(splitmix64(rng) & 0xFFFFFULL) * 0x1p-20;
                            v = std::ldexp((r & 1ULL) ? -mant : mant, exp_u);
                        }
                    }
                    a_ptr[idx] = v;
                }
            }

            /* Populate active B with diverse regimes + floor-boundary vector. */
            for (int j = 0; j < N; ++j) {
                for (int k = 0; k < K; ++k) {
                    size_t idx = (size_t)j * (size_t)mb.vec_stride + (size_t)k * (size_t)mb.elem_stride;
                    double v = 0.0;
                    if (j == 0 && N >= 4) {
                        v = (k & 1) ? 0.0 : -0.0; /* all-zero col */
                    } else if (j == 1 && N >= 4) {
                        v = exact_floor_norm / std::sqrt((double)K);
                    } else if (j == 2 && N >= 4) {
                        v = u64_to_f64(0x000FFFFFFFFFFFFFULL - (uint64_t)(k % 13)); /* subnormals */
                    } else if (j == 3 && N >= 5 && K >= 64) {
                        /* Adversarial >50-binade subnormal ramp ending near floor boundary (span=16 path) */
                        v = (k + 1 < K)
                            ? std::ldexp(1.5, -1074 + (k % 64))
                            : (exact_floor_norm * std::ldexp(1.0, -900));
                    } else {
                        uint64_t r = splitmix64(rng);
                        int exp_u = (int)(r % 60ULL) - 30;
                        double mant = 1.0 + (double)(splitmix64(rng) & 0xFFFFFULL) * 0x1p-20;
                        v = std::ldexp((r & 1ULL) ? -mant : mant, exp_u);
                    }
                    b_ptr[idx] = v;
                }
            }

            /* Populate active C0 with finite values while leaving ALL padding NaN-poisoned! */
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    size_t idx = (size_t)i * (size_t)c_row_stride + (size_t)j * (size_t)c_col_stride;
                    c_ptr[idx] = (double)((i + 1) * 7 - (j + 1) * 3) * 0x1p-4;
                }
            }
            std::vector<uint8_t> c_snapshot(
                static_cast<const uint8_t *>(bufC.contents),
                static_cast<const uint8_t *>(bufC.contents) + c_total * sizeof(double));

            const ozaki_metal_strided_view va = {bufA, a_boff, ma.vec_stride, ma.elem_stride};
            const ozaki_metal_strided_view vb = {bufB, b_boff, mb.vec_stride, mb.elem_stride};
            const ozaki_metal_strided_view vc = {bufC, c_boff, c_row_stride, c_col_stride};

            for (ozaki_scale_mode_t mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
                std::vector<int32_t> ref_mu((size_t)M, 0), ref_nu((size_t)N, 0);
                /* C11 strided ref expects: A[i, k] = A[i*a_row + k*a_col], B[k, j] = B[k*b_row + j*b_col]. */
                int ref_rc = ozaki_compute_shifts_strided_finite(
                    M, N, K,
                    a_ptr, (size_t)ma.vec_stride, (size_t)ma.elem_stride,
                    b_ptr, (size_t)mb.elem_stride, (size_t)mb.vec_stride,
                    &tbl, mode, ref_mu.data(), ref_nu.data());
                if (ref_rc != 0) {
                    std::fprintf(stderr, "CPU ref scaling failed (%s)\n", lay.name);
                    cleanup();
                    return false;
                }

                std::vector<int32_t> got_mu((size_t)M, -999999), got_nu((size_t)N, -999999);
                ozaki_metal_scaling_stats stats = {};
                int gpu_rc = ozaki_metal_gpu_shifts_strided(
                    scaling, queue, pso_raw, 32, 32, 1, 1024,
                    M, N, K, va, vb, &vc, &tbl, mode, got_mu.data(), got_nu.data(), &stats);
                if (gpu_rc != OZAKI_METAL_SCALING_OK) {
                    std::fprintf(stderr,
                                 "GPU scaling strided FAILED (rc=%d, expected OK) mode=%d lay=%s shape=(%d,%d,%d)\n",
                                 gpu_rc, (int)mode, lay.name, M, N, K);
                    cleanup();
                    return false;
                }
                if (got_mu != ref_mu || got_nu != ref_nu) {
                    std::fprintf(stderr,
                                 "GPU scaling strided MISMATCH mode=%d lay=%s shape=(%d,%d,%d)\n",
                                 (int)mode, lay.name, M, N, K);
                    for (int i = 0; i < M; ++i) {
                        if (got_mu[(size_t)i] != ref_mu[(size_t)i]) {
                            std::fprintf(stderr, "  mu[%d]: got=%d want=%d\n",
                                         i, got_mu[(size_t)i], ref_mu[(size_t)i]);
                            break;
                        }
                    }
                    for (int j = 0; j < N; ++j) {
                        if (got_nu[(size_t)j] != ref_nu[(size_t)j]) {
                            std::fprintf(stderr, "  nu[%d]: got=%d want=%d\n",
                                         j, got_nu[(size_t)j], ref_nu[(size_t)j]);
                            break;
                        }
                    }
                    cleanup();
                    return false;
                }
                if (std::memcmp(bufC.contents, c_snapshot.data(), c_snapshot.size()) != 0) {
                    std::fprintf(stderr, "GPU scaling mutated C buffer!\n");
                    cleanup();
                    return false;
                }
                if (mode == OZAKI_SCALE_FAST && stats.fast_host_vectors > 0) {
                    host_fallback_hits += stats.fast_host_vectors;
                }
                ++layout_checks;
            }

            /* Active non-finite injection tests on corners + interior for representative shapes. */
            if (sh.M == 37 && sh.N == 53 && sh.K == 71) {
                const uint64_t bad_vals[] = {
                    0x7FF8000000000000ULL, /* +qNaN */
                    0xFFF8000012345678ULL, /* -qNaN */
                    0x7FF0000000000001ULL, /* +sNaN */
                    0xFFF0000000000002ULL, /* -sNaN */
                    0x7FF0000000000000ULL, /* +Inf */
                    0xFFF0000000000000ULL, /* -Inf */
                };
                std::vector<int32_t> mu((size_t)M, 0), nu((size_t)N, 0);

                auto check_nonfinite_at = [&](double *ptr, size_t elem_idx, const char *which,
                                              bool pass_c) -> bool {
                    double saved = ptr[elem_idx];
                    for (uint64_t bv : bad_vals) {
                        ptr[elem_idx] = u64_to_f64(bv);
                        std::vector<uint8_t> c_before(
                            static_cast<const uint8_t *>(bufC.contents),
                            static_cast<const uint8_t *>(bufC.contents) + c_total * sizeof(double));
                        for (ozaki_scale_mode_t mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
                            int rc = ozaki_metal_gpu_shifts_strided(
                                scaling, queue, pso_raw, 32, 32, 1, 1024,
                                M, N, K, va, vb, pass_c ? &vc : nullptr, &tbl, mode,
                                mu.data(), nu.data(), nullptr);
                            if (rc != OZAKI_METAL_SCALING_NONFINITE) {
                                std::fprintf(stderr,
                                             "Missed non-finite %016llx in %s lay=%s mode=%d (rc=%d)\n",
                                             (unsigned long long)bv, which, lay.name, (int)mode, rc);
                                ptr[elem_idx] = saved;
                                return false;
                            }
                            if (std::memcmp(bufC.contents, c_before.data(), c_before.size()) != 0) {
                                std::fprintf(stderr, "C mutated on NONFINITE in %s!\n", which);
                                ptr[elem_idx] = saved;
                                return false;
                            }
                            ++nonfinite_checks;
                        }
                    }
                    ptr[elem_idx] = saved;
                    return true;
                };

                /* Test corners & interior in A, B, and C0 */
                const std::pair<int, int> a_pts[] = {{0, 0}, {0, K - 1}, {M - 1, 0}, {M - 1, K - 1}, {M / 2, K / 2}};
                for (auto [r, c] : a_pts) {
                    if (!check_nonfinite_at(a_ptr, (size_t)r * ma.vec_stride + (size_t)c * ma.elem_stride, "A", true)) {
                        cleanup();
                        return false;
                    }
                }
                const std::pair<int, int> b_pts[] = {{0, 0}, {0, K - 1}, {N - 1, 0}, {N - 1, K - 1}, {N / 2, K / 2}};
                for (auto [j, k] : b_pts) {
                    if (!check_nonfinite_at(b_ptr, (size_t)j * mb.vec_stride + (size_t)k * mb.elem_stride, "B", true)) {
                        cleanup();
                        return false;
                    }
                }
                const std::pair<int, int> c_pts[] = {{0, 0}, {0, N - 1}, {M - 1, 0}, {M - 1, N - 1}, {M / 2, N / 2}};
                for (auto [r, c] : c_pts) {
                    size_t c_idx = (size_t)r * c_row_stride + (size_t)c * c_col_stride;
                    if (!check_nonfinite_at(c_ptr, c_idx, "C0", true)) {
                        cleanup();
                        return false;
                    }
                    /* Verify opt_c_finite_view == nullptr ignores NaN in C0 (beta == 0 semantics)! */
                    double saved = c_ptr[c_idx];
                    c_ptr[c_idx] = u64_to_f64(bad_vals[0]);
                    int rc = ozaki_metal_gpu_shifts_strided(
                        scaling, queue, pso_raw, 32, 32, 1, 1024,
                        M, N, K, va, vb, nullptr, &tbl, OZAKI_SCALE_FAST,
                        mu.data(), nu.data(), nullptr);
                    c_ptr[c_idx] = saved;
                    if (rc != OZAKI_METAL_SCALING_OK) {
                        std::fprintf(stderr, "opt_c_finite_view==nullptr unexpectedly failed (rc=%d)\n", rc);
                        cleanup();
                        return false;
                    }
                }
            }
        }
    }

    if (host_fallback_hits == 0) {
        std::fprintf(stderr, "Expected finish_fast_scaling host fallback to exercise byte_offset, but got 0 hits!\n");
        cleanup();
        return false;
    }

    /* Verify memory accounting (ozaki_metal_scaling_bytes / trim), legacy wrapper, and bounds errors. */
    ozaki_metal_scaling_trim(scaling);
    if (ozaki_metal_scaling_bytes(scaling) != 0) {
        std::fprintf(stderr, "ozaki_metal_scaling_bytes non-zero after trim: %zu\n",
                     ozaki_metal_scaling_bytes(scaling));
        cleanup();
        return false;
    }

    const int M = 16, N = 16, K = 32;
    id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)M * K * sizeof(double)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)K * N * sizeof(double)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M * N * sizeof(double)
                                          options:MTLResourceStorageModeShared];
    for (int i = 0; i < M * K; ++i) static_cast<double *>(bufA.contents)[i] = (double)(i % 13 - 6) * 0.25;
    for (int i = 0; i < K * N; ++i) static_cast<double *>(bufB.contents)[i] = (double)(i % 17 - 8) * 0.25;
    for (int i = 0; i < M * N; ++i) static_cast<double *>(bufC.contents)[i] = 1.0;

    std::vector<int32_t> mu((size_t)M), nu((size_t)N), ref_mu((size_t)M), ref_nu((size_t)N);
    for (ozaki_scale_mode_t mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
        ozaki_compute_shifts_finite(M, N, K,
                                    static_cast<const double *>(bufA.contents),
                                    static_cast<const double *>(bufB.contents),
                                    &tbl, mode, ref_mu.data(), ref_nu.data());
        int rc = ozaki_metal_gpu_shifts(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                        M, N, K, bufA, bufB, &tbl, mode, mu.data(), nu.data());
        if (rc != OZAKI_METAL_SCALING_OK || mu != ref_mu || nu != ref_nu) {
            std::fprintf(stderr, "Legacy ozaki_metal_gpu_shifts regression (mode=%d rc=%d)\n",
                         (int)mode, rc);
            cleanup();
            return false;
        }
    }

    /* Check nonfinite_flag buffer accounting in ozaki_metal_scaling_bytes & trim. */
    ozaki_metal_scaling_trim(scaling);
    ozaki_metal_scaling_stats st_no_c = {}, st_with_c = {};
    const ozaki_metal_strided_view va_ok = {bufA, 0, (uint32_t)K, 1u};
    const ozaki_metal_strided_view vb_ok = {bufB, 0, 1u, (uint32_t)N};
    const ozaki_metal_strided_view vc_ok = {bufC, 0, (uint32_t)N, 1u};
    if (ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                       M, N, K, va_ok, vb_ok, nullptr, &tbl, OZAKI_SCALE_FAST,
                                       mu.data(), nu.data(), &st_no_c) != OZAKI_METAL_SCALING_OK) {
        cleanup();
        return false;
    }
    const size_t bytes_no_c = ozaki_metal_scaling_bytes(scaling);
    if (ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                       M, N, K, va_ok, vb_ok, &vc_ok, &tbl, OZAKI_SCALE_FAST,
                                       mu.data(), nu.data(), &st_with_c) != OZAKI_METAL_SCALING_OK) {
        cleanup();
        return false;
    }
    const size_t bytes_with_c = ozaki_metal_scaling_bytes(scaling);
    if (bytes_with_c <= bytes_no_c || st_with_c.active_bytes != st_no_c.active_bytes + sizeof(uint32_t)) {
        std::fprintf(stderr,
                     "nonfinite_flag accounting mismatch: bytes_no_c=%zu bytes_with_c=%zu active_no_c=%zu active_with_c=%zu\n",
                     bytes_no_c, bytes_with_c, st_no_c.active_bytes, st_with_c.active_bytes);
        cleanup();
        return false;
    }
    ozaki_metal_scaling_trim(scaling);
    if (ozaki_metal_scaling_bytes(scaling) != 0) {
        std::fprintf(stderr, "ozaki_metal_scaling_trim did not free nonfinite_flag (remaining=%zu)\n",
                     ozaki_metal_scaling_bytes(scaling));
        cleanup();
        return false;
    }

    /* Check misaligned & OOB byte_offset rejection. */
    const ozaki_metal_strided_view va_misaligned = {bufA, 4, (uint32_t)K, 1u};
    if (ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                       M, N, K, va_misaligned, vb_ok, nullptr, &tbl, OZAKI_SCALE_FAST,
                                       mu.data(), nu.data()) != OZAKI_METAL_SCALING_ERROR) {
        std::fprintf(stderr, "Misaligned byte_offset was not rejected\n");
        cleanup();
        return false;
    }
    const ozaki_metal_strided_view va_oob = {bufA, sizeof(double), (uint32_t)K, 1u};
    if (ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                       M, N, K, va_oob, vb_ok, nullptr, &tbl, OZAKI_SCALE_FAST,
                                       mu.data(), nu.data()) != OZAKI_METAL_SCALING_ERROR) {
        std::fprintf(stderr, "Out-of-bounds byte_offset was not rejected\n");
        cleanup();
        return false;
    }
    const ozaki_metal_strided_view vc_oob = {bufC, sizeof(double), (uint32_t)N, 1u};
    if (ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                       M, N, K, va_ok, vb_ok, &vc_oob, &tbl, OZAKI_SCALE_FAST,
                                       mu.data(), nu.data()) != OZAKI_METAL_SCALING_ERROR) {
        std::fprintf(stderr, "Out-of-bounds C view was not rejected\n");
        cleanup();
        return false;
    }

    /* Check Private storage-mode rejection uniformly across A, B, C0, and shift outputs. */
    {
        id<MTLBuffer> privA = [dev newBufferWithLength:(size_t)M * K * sizeof(double)
                                               options:MTLResourceStorageModePrivate];
        id<MTLBuffer> privB = [dev newBufferWithLength:(size_t)K * N * sizeof(double)
                                               options:MTLResourceStorageModePrivate];
        id<MTLBuffer> privC = [dev newBufferWithLength:(size_t)M * N * sizeof(double)
                                               options:MTLResourceStorageModePrivate];
        id<MTLBuffer> privMu = [dev newBufferWithLength:(size_t)M * sizeof(int32_t)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> sharedMu = [dev newBufferWithLength:(size_t)M * sizeof(int32_t)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> sharedNu = [dev newBufferWithLength:(size_t)N * sizeof(int32_t)
                                                  options:MTLResourceStorageModeShared];
        if (!privA || !privB || !privC || !privMu || !sharedMu || !sharedNu) {
            cleanup();
            return false;
        }
        const ozaki_metal_strided_view va_priv = {privA, 0, (uint32_t)K, 1u};
        const ozaki_metal_strided_view vb_priv = {privB, 0, 1u, (uint32_t)N};
        const ozaki_metal_strided_view vc_priv = {privC, 0, (uint32_t)N, 1u};
        for (ozaki_scale_mode_t mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
            if (ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                               M, N, K, va_priv, vb_ok, &vc_ok, &tbl, mode,
                                               mu.data(), nu.data()) != OZAKI_METAL_SCALING_ERROR ||
                ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                               M, N, K, va_ok, vb_priv, &vc_ok, &tbl, mode,
                                               mu.data(), nu.data()) != OZAKI_METAL_SCALING_ERROR ||
                ozaki_metal_gpu_shifts_strided(scaling, queue, pso_raw, 32, 32, 1, 1024,
                                               M, N, K, va_ok, vb_ok, &vc_priv, &tbl, mode,
                                               mu.data(), nu.data()) != OZAKI_METAL_SCALING_ERROR) {
                std::fprintf(stderr, "ozaki_metal_gpu_shifts_strided failed to reject Private view (mode=%d)\n",
                             (int)mode);
                cleanup();
                return false;
            }
        }
        id<MTLCommandBuffer> cb_priv = [queue commandBuffer];
        ozaki_metal_fast_scale_plan plan_priv = {};
        if (!cb_priv ||
            ozaki_metal_encode_fast_shifts_cb(scaling, cb_priv, M, N, K, va_priv, vb_ok, &vc_ok,
                                              &tbl, sharedMu, sharedNu, &plan_priv) != OZAKI_METAL_SCALING_ERROR ||
            plan_priv.valid ||
            ozaki_metal_encode_fast_shifts_cb(scaling, cb_priv, M, N, K, va_ok, vb_priv, &vc_ok,
                                              &tbl, sharedMu, sharedNu, &plan_priv) != OZAKI_METAL_SCALING_ERROR ||
            plan_priv.valid ||
            ozaki_metal_encode_fast_shifts_cb(scaling, cb_priv, M, N, K, va_ok, vb_ok, &vc_priv,
                                              &tbl, sharedMu, sharedNu, &plan_priv) != OZAKI_METAL_SCALING_ERROR ||
            plan_priv.valid ||
            ozaki_metal_encode_fast_shifts_cb(scaling, cb_priv, M, N, K, va_ok, vb_ok, &vc_ok,
                                              &tbl, privMu, sharedNu, &plan_priv) != OZAKI_METAL_SCALING_ERROR ||
            plan_priv.valid) {
            std::fprintf(stderr, "ozaki_metal_encode_fast_shifts_cb failed to reject Private buffer\n");
            cleanup();
            return false;
        }
        ozaki_metal_fast_scale_plan fplan = {};
        ozaki_mtl_fused_se_params_t fa = {};
        ozaki_mtl_fused_se_params_t fb = {};
        id<MTLBuffer> a_scan = nil;
        id<MTLBuffer> b_scan = nil;
        if (ozaki_metal_prepare_fused_plan(
                scaling, M, N, K, 32, 32, 32, tbl.s, (uint32_t)K, (uint32_t)K, 1u, 0,
                false, true, &tbl, &fplan, &fa, nullptr, &a_scan, &b_scan) != OZAKI_METAL_SCALING_FALLBACK ||
            ozaki_metal_prepare_fused_plan(
                scaling, M, N, K, 32, 32, 32, tbl.s, (uint32_t)K, (uint32_t)K, 1u, 0,
                false, true, &tbl, &fplan, &fa, &fb, &a_scan, nullptr) != OZAKI_METAL_SCALING_FALLBACK ||
            ozaki_metal_prepare_fused_plan(
                scaling, M, N, K, 32, 32, 32, tbl.s, (uint32_t)K, 1u, (uint32_t)N, 0,
                false, false, &tbl, &fplan, &fa, nullptr, &a_scan, nullptr) != OZAKI_METAL_SCALING_OK ||
            ozaki_metal_encode_fast_b_only_cb(scaling, cb_priv, fplan, vb_priv, sharedNu) != OZAKI_METAL_SCALING_ERROR ||
            ozaki_metal_encode_fast_b_only_cb(scaling, cb_priv, fplan, vb_ok, privMu) != OZAKI_METAL_SCALING_ERROR) {
            std::fprintf(stderr, "ozaki_metal_prepare_fused_plan/encode_fast_b_only_cb validation failed\n");
            cleanup();
            return false;
        }
    }

    /* Verify single-CB fast scale finalize (OK, AMBIGUOUS replay, and NONFINITE) on
     * chunked col + row_u4 shapes (M=72, N=96, K=1024 -> exercises both row_u4 and col_chunked!). */
    {
        const int SM = 72, SN = 96, SK = 1024;
        id<MTLBuffer> sA = [dev newBufferWithLength:(size_t)SM * SK * sizeof(double)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> sB = [dev newBufferWithLength:(size_t)SK * SN * sizeof(double)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> sC = [dev newBufferWithLength:(size_t)SM * SN * sizeof(double)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> sMu = [dev newBufferWithLength:(size_t)SM * sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> sNu = [dev newBufferWithLength:(size_t)SN * sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];
        if (!sA || !sB || !sC || !sMu || !sNu) {
            cleanup();
            return false;
        }
        auto *pa = static_cast<double *>(sA.contents);
        auto *pb = static_cast<double *>(sB.contents);
        auto *pc = static_cast<double *>(sC.contents);
        for (int i = 0; i < SM * SK; ++i) pa[i] = 1.0 + (double)(i % 19 - 9) * 0.03;
        for (int i = 0; i < SK * SN; ++i) pb[i] = -0.75 + (double)(i % 23 - 11) * 0.02;
        for (int i = 0; i < SM * SN; ++i) pc[i] = 0.5;
        const ozaki_metal_strided_view sva = {sA, 0, (uint32_t)SK, 1u};
        const ozaki_metal_strided_view svb = {sB, 0, 1u, (uint32_t)SN};
        const ozaki_metal_strided_view svc = {sC, 0, (uint32_t)SN, 1u};

        std::vector<int32_t> ref_smu((size_t)SM), ref_snu((size_t)SN);
        ozaki_compute_shifts_finite(SM, SN, SK, pa, pb, &tbl, OZAKI_SCALE_FAST,
                                    ref_smu.data(), ref_snu.data());

        auto run_single_cb_scale = [&](const ozaki_metal_strided_view *opt_c,
                                       ozaki_metal_scaling_stats *st_out) -> int {
            ozaki_metal_fast_scale_plan plan = {};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) return OZAKI_METAL_SCALING_ERROR;
            int erc = ozaki_metal_encode_fast_shifts_cb(
                scaling, cb, SM, SN, SK, sva, svb, opt_c, &tbl, sMu, sNu, &plan);
            if (erc != OZAKI_METAL_SCALING_OK) return erc;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return OZAKI_METAL_SCALING_ERROR;
            return ozaki_metal_resolve_fast_shifts_cb(
                scaling, plan, sva, svb,
                static_cast<int32_t *>(sMu.contents), static_cast<int32_t *>(sNu.contents), st_out);
        };

        /* 1. Unambiguous finite case -> OZAKI_METAL_SCALING_OK (0 host vectors) */
        ozaki_metal_scaling_stats st_ok = {};
        int rc_ok = run_single_cb_scale(&svc, &st_ok);
        if (rc_ok != OZAKI_METAL_SCALING_OK || st_ok.fast_host_vectors != 0 ||
            std::memcmp(sMu.contents, ref_smu.data(), (size_t)SM * sizeof(int32_t)) != 0 ||
            std::memcmp(sNu.contents, ref_snu.data(), (size_t)SN * sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "Single-CB fast scale OK case failed (rc=%d host=%u)\n",
                         rc_ok, st_ok.fast_host_vectors);
            cleanup();
            return false;
        }

        /* 2. Exact floor-boundary row -> OZAKI_METAL_SCALING_AMBIGUOUS with exact resolved shifts */
        for (int k = 0; k < SK; ++k) pa[k] = exact_floor_norm / std::sqrt((double)SK);
        ozaki_compute_shifts_finite(SM, SN, SK, pa, pb, &tbl, OZAKI_SCALE_FAST,
                                    ref_smu.data(), ref_snu.data());
        ozaki_metal_scaling_stats st_amb = {};
        int rc_amb = run_single_cb_scale(&svc, &st_amb);
        if (rc_amb != OZAKI_METAL_SCALING_AMBIGUOUS || st_amb.fast_host_vectors == 0 ||
            std::memcmp(sMu.contents, ref_smu.data(), (size_t)SM * sizeof(int32_t)) != 0 ||
            std::memcmp(sNu.contents, ref_snu.data(), (size_t)SN * sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "Single-CB fast scale AMBIGUOUS case failed (rc=%d host=%u)\n",
                         rc_amb, st_amb.fast_host_vectors);
            cleanup();
            return false;
        }

        /* 3. Non-finite in B (chunked col path) and in C0 -> OZAKI_METAL_SCALING_NONFINITE */
        double saved_b = pb[(size_t)(SK - 1) * (size_t)SN + (size_t)(SN - 1)];
        pb[(size_t)(SK - 1) * (size_t)SN + (size_t)(SN - 1)] = u64_to_f64(0x7FF8000000000000ULL);
        int rc_nfb = run_single_cb_scale(&svc, nullptr);
        pb[(size_t)(SK - 1) * (size_t)SN + (size_t)(SN - 1)] = saved_b;
        if (rc_nfb != OZAKI_METAL_SCALING_NONFINITE) {
            std::fprintf(stderr, "Single-CB fast scale missed NaN in chunked B (rc=%d)\n", rc_nfb);
            cleanup();
            return false;
        }
        double saved_c = pc[(size_t)(SM - 1) * (size_t)SN + (size_t)(SN - 1)];
        pc[(size_t)(SM - 1) * (size_t)SN + (size_t)(SN - 1)] = u64_to_f64(0xFFF0000000000000ULL);
        int rc_nfc = run_single_cb_scale(&svc, nullptr);
        pc[(size_t)(SM - 1) * (size_t)SN + (size_t)(SN - 1)] = saved_c;
        if (rc_nfc != OZAKI_METAL_SCALING_NONFINITE) {
            std::fprintf(stderr, "Single-CB fast scale missed -Inf in C0 (rc=%d)\n", rc_nfc);
            cleanup();
            return false;
        }
        ozaki_metal_scaling_trim(scaling);
        if (ozaki_metal_scaling_bytes(scaling) != 0) {
            std::fprintf(stderr, "ozaki_metal_scaling_trim did not free partials/flag (rem=%zu)\n",
                         ozaki_metal_scaling_bytes(scaling));
            cleanup();
            return false;
        }
    }

    /* Verify single-CB ACCU GPU scaling: int32 fast path, multi-K-block u64 path,
     * deterministic k0-ambiguity full-blit replay, col-only O(N) ambiguity replay,
     * NONFINITE in A/B/C0, Private buffer rejection, and clean trim. */
    {
        const int AM = 72, AN = 96, AK_I32 = 256, AK_U64 = 1280;
        id<MTLBuffer> aI32 = [dev newBufferWithLength:(size_t)AM * AK_I32 * sizeof(double)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bI32 = [dev newBufferWithLength:(size_t)AK_I32 * AN * sizeof(double)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> aU64 = [dev newBufferWithLength:(size_t)AM * AK_U64 * sizeof(double)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU64 = [dev newBufferWithLength:(size_t)AK_U64 * AN * sizeof(double)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> aC = [dev newBufferWithLength:(size_t)AM * AN * sizeof(double)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> aMu = [dev newBufferWithLength:(size_t)AM * sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> aNu = [dev newBufferWithLength:(size_t)AN * sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> privBuf = [dev newBufferWithLength:(size_t)AM * sizeof(int32_t)
                                                 options:MTLResourceStorageModePrivate];
        if (!aI32 || !bI32 || !aU64 || !bU64 || !aC || !aMu || !aNu || !privBuf) {
            cleanup();
            return false;
        }
        auto *pa32 = static_cast<double *>(aI32.contents);
        auto *pb32 = static_cast<double *>(bI32.contents);
        auto *pa64 = static_cast<double *>(aU64.contents);
        auto *pb64 = static_cast<double *>(bU64.contents);
        auto *pc = static_cast<double *>(aC.contents);
        for (int i = 0; i < AM * AK_I32; ++i) pa32[i] = 1.0 + (double)(i % 19 - 9) * 0.04;
        for (int i = 0; i < AK_I32 * AN; ++i) pb32[i] = -0.8 + (double)(i % 23 - 11) * 0.03;
        for (int i = 0; i < AM * AK_U64; ++i) pa64[i] = 0.75 + (double)(i % 17 - 8) * 0.05;
        for (int i = 0; i < AK_U64 * AN; ++i) pb64[i] = -0.5 + (double)(i % 29 - 14) * 0.02;
        for (int i = 0; i < AM * AN; ++i) pc[i] = 0.25;

        auto run_single_cb_accu = [&](int M_, int N_, int K_,
                                      const ozaki_metal_strided_view &va_,
                                      const ozaki_metal_strided_view &vb_,
                                      const ozaki_metal_strided_view *opt_c_,
                                      ozaki_metal_accu_scale_plan *plan_out,
                                      uint32_t *flag_out) -> int {
            ozaki_metal_accu_scale_plan plan = {};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) return OZAKI_METAL_SCALING_ERROR;
            int erc = ozaki_metal_encode_accu_scale_single_cb(
                scaling, cb, pso_raw, 32, 32, 1, 1024,
                M_, N_, K_, va_, vb_, opt_c_, &tbl, aMu, aNu, &plan);
            if (erc != OZAKI_METAL_SCALING_OK) return erc;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return OZAKI_METAL_SCALING_ERROR;
            if (flag_out && plan.status_flag && plan.status_flag.contents) {
                *flag_out = *static_cast<const uint32_t *>(plan.status_flag.contents);
            }
            if (plan_out) *plan_out = plan;
            return ozaki_metal_resolve_accu_shifts_cb(
                scaling, queue, plan,
                static_cast<int32_t *>(aMu.contents), static_cast<int32_t *>(aNu.contents), nullptr);
        };

        const ozaki_metal_strided_view va32 = {aI32, 0, (uint32_t)AK_I32, 1u};
        const ozaki_metal_strided_view vb32 = {bI32, 0, 1u, (uint32_t)AN};
        const ozaki_metal_strided_view va64 = {aU64, 0, (uint32_t)AK_U64, 1u};
        const ozaki_metal_strided_view vb64 = {bU64, 0, 1u, (uint32_t)AN};
        const ozaki_metal_strided_view vc_a = {aC, 0, (uint32_t)AN, 1u};

        /* 1. Single-CB ACCU int32 fast path (K = 256 <= 1024) -> is_u64 == false, exact parity */
        std::vector<int32_t> ref_mu32((size_t)AM), ref_nu32((size_t)AN);
        ozaki_compute_shifts_finite(AM, AN, AK_I32, pa32, pb32, &tbl, OZAKI_SCALE_ACCU,
                                    ref_mu32.data(), ref_nu32.data());
        ozaki_metal_accu_scale_plan pl32 = {};
        uint32_t fl32 = 99u;
        int rc32 = run_single_cb_accu(AM, AN, AK_I32, va32, vb32, &vc_a, &pl32, &fl32);
        if ((rc32 != OZAKI_METAL_SCALING_OK && rc32 != OZAKI_METAL_SCALING_AMBIGUOUS) ||
            pl32.is_u64 ||
            std::memcmp(aMu.contents, ref_mu32.data(), (size_t)AM * sizeof(int32_t)) != 0 ||
            std::memcmp(aNu.contents, ref_nu32.data(), (size_t)AN * sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "Single-CB ACCU i32 path failed (rc=%d is_u64=%d flag=%u)\n",
                         rc32, (int)pl32.is_u64, fl32);
            cleanup();
            return false;
        }

        /* 2. Single-CB ACCU multi-K-block u64 path (K = 1280 > 1024) -> is_u64 == true, exact parity */
        std::vector<int32_t> ref_mu64((size_t)AM), ref_nu64((size_t)AN);
        ozaki_compute_shifts_finite(AM, AN, AK_U64, pa64, pb64, &tbl, OZAKI_SCALE_ACCU,
                                    ref_mu64.data(), ref_nu64.data());
        ozaki_metal_accu_scale_plan pl64 = {};
        uint32_t fl64 = 99u;
        int rc64 = run_single_cb_accu(AM, AN, AK_U64, va64, vb64, &vc_a, &pl64, &fl64);
        if ((rc64 != OZAKI_METAL_SCALING_OK && rc64 != OZAKI_METAL_SCALING_AMBIGUOUS) ||
            !pl64.is_u64 ||
            std::memcmp(aMu.contents, ref_mu64.data(), (size_t)AM * sizeof(int32_t)) != 0 ||
            std::memcmp(aNu.contents, ref_nu64.data(), (size_t)AN * sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "Single-CB ACCU u64 multi-K-block path failed (rc=%d is_u64=%d flag=%u)\n",
                         rc64, (int)pl64.is_u64, fl64);
            cleanup();
            return false;
        }

        /* 3. Deterministic k0 floor-boundary ambiguity (flag & 6u == 6u -> full-blit exact replay)
         *    AND deterministic col-only floor-boundary ambiguity (flag == 2u -> O(N) exact resolve). */
        {
            const int BM = 4, BN = 4, BK = 1024;
            id<MTLBuffer> bA = [dev newBufferWithLength:(size_t)BM * BK * sizeof(double)
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [dev newBufferWithLength:(size_t)BK * BN * sizeof(double)
                                                options:MTLResourceStorageModeShared];
            if (!bA || !bB) { cleanup(); return false; }
            auto *ba = static_cast<double *>(bA.contents);
            auto *bb = static_cast<double *>(bB.contents);
            const double two_m = std::nextafter(2.0, 0.0); /* coarse q = 128 when row/col max = two_m */
            const double one_q = std::ldexp(1.0, -7);      /* coarse q = 1 when row/col max = two_m */

            auto fill_exact_u = [&](double *row_a, double *col_b_base, size_t col_stride, uint32_t target) {
                for (int k = 0; k < BK; ++k) {
                    row_a[k] = 0.0;
                    col_b_base[(size_t)k * col_stride] = 0.0;
                }
                /* k=0 fixes both row/col binade at two_m -> alpha=beta=6, contributing 128*128=16384 */
                row_a[0] = two_m;
                col_b_base[0] = two_m;
                uint32_t rem = (target > 16384u) ? (target - 16384u) : 0u;
                /* k=1 uses q_b=1 so q_a[1] contributes exact remainder mod 128 */
                uint32_t r_mod = rem % 128u;
                row_a[1] = (r_mod > 0u) ? ((double)r_mod / 64.0) : 0.0;
                col_b_base[col_stride] = one_q;
                uint32_t blocks = rem / 128u;
                for (int k = 2; k < BK && blocks > 0u; ++k) {
                    uint32_t qa = std::min<uint32_t>(128u, blocks);
                    row_a[k] = (qa == 128u) ? two_m : ((double)qa / 64.0);
                    col_b_base[(size_t)k * col_stride] = two_m;
                    blocks -= qa;
                }
            };

            const double l2b = ozaki_scaling_log2_budget(&tbl);
            /* Pick even 2*m near l2b - 22.5 so target = round(2^(l2b - 2*m)) is in [2^21, 2^23]. */
            int two_m_even = ((int)std::floor(l2b - 21.5)) & ~1;
            uint32_t target_k0 = (uint32_t)std::llround(std::exp2(l2b - (double)two_m_even));

            std::memset(ba, 0, (size_t)BM * BK * sizeof(double));
            std::memset(bb, 0, (size_t)BK * BN * sizeof(double));
            fill_exact_u(ba, bb, (size_t)BN, target_k0);
            const ozaki_metal_strided_view bva = {bA, 0, (uint32_t)BK, 1u};
            const ozaki_metal_strided_view bvb = {bB, 0, 1u, (uint32_t)BN};

            std::vector<int32_t> ref_bmu((size_t)BM), ref_bnu((size_t)BN);
            ozaki_compute_shifts_finite(BM, BN, BK, ba, bb, &tbl, OZAKI_SCALE_ACCU,
                                        ref_bmu.data(), ref_bnu.data());
            uint32_t fl_k0 = 0u;
            int rc_k0 = run_single_cb_accu(BM, BN, BK, bva, bvb, nullptr, nullptr, &fl_k0);
            if (rc_k0 != OZAKI_METAL_SCALING_AMBIGUOUS || (fl_k0 & 6u) != 6u ||
                std::memcmp(aMu.contents, ref_bmu.data(), (size_t)BM * sizeof(int32_t)) != 0 ||
                std::memcmp(aNu.contents, ref_bnu.data(), (size_t)BN * sizeof(int32_t)) != 0) {
                std::fprintf(stderr, "Single-CB ACCU k0-ambiguous blit replay failed (rc=%d flag=%u target=%u)\n",
                             rc_k0, fl_k0, target_k0);
                cleanup();
                return false;
            }

            /* Now trigger col-only ambiguity (flag == 2u, (flag & 4u) == 0u):
             * Row 0 x Col 0 has max_U away from any boundary -> k0 & mu_tmp[0] certified;
             * Row 1 x Col 0 has non-boundary row_max -> mu_tmp[1] certified;
             * Row 1 x Col 1 has U[1,1] = target_col so log2_budget - (log2(U[1,1]) + mu_tmp[1] + k0) ~ 1.0! */
            std::memset(ba, 0, (size_t)BM * BK * sizeof(double));
            std::memset(bb, 0, (size_t)BK * BN * sizeof(double));
            uint32_t safe_max = (uint32_t)std::llround(std::exp2(l2b - (double)two_m_even + 0.7));
            fill_exact_u(ba, bb, (size_t)BN, safe_max);
            int32_t k0_safe = (int32_t)std::floor(0.5 * (l2b - std::log2((double)safe_max)));
            int32_t boost_row0 = (int32_t)std::floor(l2b - (std::log2((double)safe_max) + 2.0 * k0_safe));
            int32_t mu0_tmp = k0_safe + std::max<int32_t>(0, boost_row0);
            /* We want log2(U[0,1]) + (mu0_tmp + k0_safe) == l2b - 1.0 (so col 1 boost is on 0/1 boundary),
             * while U[0,1] < U[0,0] = safe_max so row_max[0] stays safe_max! */
            uint32_t target_col = (uint32_t)std::llround(std::exp2(l2b - 1.0 - (double)(mu0_tmp + k0_safe)));
            /* Construct col 1 so dot(row0, col1) == target_col using entries where row0[k] == two_m (q_a=128).
             * Since safe_max ~ 2^22.2 > 2 * target_col, row0 has > 200 positions with q_a=128 (k=0, 2..200+). */
            bb[0 * BN + 1] = two_m; /* contributes 128*128 = 16384 */
            uint32_t crem = (target_col > 16384u) ? (target_col - 16384u) : 0u;
            /* Ensure row0[1] has q_a=1? Wait: reuse a dedicated k=BK-1 with q_a=1, q_b0=0, q_b1=crem%128! */
            ba[BK - 1] = one_q;
            bb[(size_t)(BK - 1) * BN + 0] = 0.0;
            uint32_t c_mod = crem % 128u;
            bb[(size_t)(BK - 1) * BN + 1] = (c_mod > 0u) ? ((double)c_mod / 64.0) : 0.0;
            uint32_t c_blk = crem / 128u;
            for (int k = 2; k < BK - 1 && c_blk > 0u; ++k) {
                if (ba[k] == two_m) {
                    uint32_t qb = std::min<uint32_t>(128u, c_blk);
                    bb[(size_t)k * BN + 1] = (qb == 128u) ? two_m : ((double)qb / 64.0);
                    c_blk -= qb;
                }
            }
            ozaki_compute_shifts_finite(BM, BN, BK, ba, bb, &tbl, OZAKI_SCALE_ACCU,
                                        ref_bmu.data(), ref_bnu.data());
            uint32_t fl_col = 0u;
            int rc_col = run_single_cb_accu(BM, BN, BK, bva, bvb, nullptr, nullptr, &fl_col);
            if (rc_col != OZAKI_METAL_SCALING_AMBIGUOUS || fl_col != 2u ||
                std::memcmp(aMu.contents, ref_bmu.data(), (size_t)BM * sizeof(int32_t)) != 0 ||
                std::memcmp(aNu.contents, ref_bnu.data(), (size_t)BN * sizeof(int32_t)) != 0) {
                std::fprintf(stderr, "Single-CB ACCU col-only O(N) ambiguity failed (rc=%d flag=%u target_col=%u)\n",
                             rc_col, fl_col, target_col);
                cleanup();
                return false;
            }
        }

        /* 4. Single-CB ACCU NONFINITE in A, B, and C0 -> OZAKI_METAL_SCALING_NONFINITE */
        double saved_a = pa32[AM * AK_I32 - 1];
        pa32[AM * AK_I32 - 1] = u64_to_f64(0x7FF8000000000000ULL);
        int rc_nfa = run_single_cb_accu(AM, AN, AK_I32, va32, vb32, &vc_a, nullptr, nullptr);
        pa32[AM * AK_I32 - 1] = saved_a;
        if (rc_nfa != OZAKI_METAL_SCALING_NONFINITE) {
            std::fprintf(stderr, "Single-CB ACCU missed NaN in A (rc=%d)\n", rc_nfa);
            cleanup();
            return false;
        }
        double saved_b = pb64[AK_U64 * AN - 1];
        pb64[AK_U64 * AN - 1] = u64_to_f64(0x7FF0000000000000ULL);
        int rc_nfb = run_single_cb_accu(AM, AN, AK_U64, va64, vb64, &vc_a, nullptr, nullptr);
        pb64[AK_U64 * AN - 1] = saved_b;
        if (rc_nfb != OZAKI_METAL_SCALING_NONFINITE) {
            std::fprintf(stderr, "Single-CB ACCU missed +Inf in u64 B (rc=%d)\n", rc_nfb);
            cleanup();
            return false;
        }
        double saved_c = pc[AM * AN - 1];
        pc[AM * AN - 1] = u64_to_f64(0xFFF0000000000000ULL);
        int rc_nfc = run_single_cb_accu(AM, AN, AK_I32, va32, vb32, &vc_a, nullptr, nullptr);
        pc[AM * AN - 1] = saved_c;
        if (rc_nfc != OZAKI_METAL_SCALING_NONFINITE) {
            std::fprintf(stderr, "Single-CB ACCU missed -Inf in C0 (rc=%d)\n", rc_nfc);
            cleanup();
            return false;
        }

        /* 5. Single-CB ACCU Private shift buffer rejection */
        id<MTLCommandBuffer> cb_priv = [queue commandBuffer];
        ozaki_metal_accu_scale_plan pl_priv = {};
        if (!cb_priv ||
            ozaki_metal_encode_accu_scale_single_cb(
                scaling, cb_priv, pso_raw, 32, 32, 1, 1024,
                AM, AN, AK_I32, va32, vb32, &vc_a, &tbl, privBuf, aNu, &pl_priv) != OZAKI_METAL_SCALING_ERROR ||
            pl_priv.valid) {
            std::fprintf(stderr, "Single-CB ACCU failed to reject Private shift buffer\n");
            cleanup();
            return false;
        }

        ozaki_metal_scaling_trim(scaling);
        if (ozaki_metal_scaling_bytes(scaling) != 0) {
            std::fprintf(stderr, "ozaki_metal_scaling_trim did not free ACCU buffers (rem=%zu)\n",
                         ozaki_metal_scaling_bytes(scaling));
            cleanup();
            return false;
        }
    }

    cleanup();
    std::printf("  [PASS] ozaki_metal_gpu_shifts_strided (FAST & ACCU + single-CB finalize): %zu layout checks, %zu host-fallback hits, %zu non-finite A/B/C0 checks (0 mismatches)\n",
                layout_checks, host_fallback_hits, nonfinite_checks);
    return true;
}

/* ============================================================================
 * Suite 4: Multi-K-Block Per-Block Raw INT32, Distinct Epilogue Sentinels,
 *          Guarded PSO (status 0 vs 1/2/3), Tail (M,N), & Multi-Tile Swizzle
 * ============================================================================ */
static bool test_gpu_kblock_and_guarded_probe(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string &shader_dir)
{
    static constexpr int kTileM = 32;
    static constexpr int kTileN = 32;
    static constexpr int kNsg = 1;
    static constexpr int kBatch = 4;
    static constexpr int kBlock = 1024;
    static constexpr size_t kCanaryCount = 128;
    static constexpr int32_t kRawPoison = INT32_MIN;
    static constexpr uint8_t kRemCanary = 0xd7u;
    const uint32_t mods[kBatch] = {256u, 255u, 253u, 191u};

    NSDictionary *macros = @{
        @"OZAKI_TILE_SM": @(kTileM),
        @"OZAKI_TILE_SN": @(kTileN),
        @"OZAKI_TILE_NSG": @(kNsg),
    };
    id<MTLLibrary> lib = compile_shader(dev, shader_dir, "ozaki_gemm_mpp.metal", macros);
    if (!lib) return false;

    auto make_pso = [&](NSString *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) return nil;
        NSError *err = nil;
        return [dev newComputePipelineStateWithFunction:fn error:&err];
    };
    id<MTLComputePipelineState> pso_raw = make_pso(@"mpp_int8_gemm_raw_block");
    id<MTLComputePipelineState> pso_raw_a = make_pso(@"mpp_int8_gemm_raw_block_aligned");
    id<MTLComputePipelineState> pso_mod = make_pso(@"mpp_int8_gemm_mod_u8");
    id<MTLComputePipelineState> pso_mod_a = make_pso(@"mpp_int8_gemm_mod_u8_aligned");
    id<MTLComputePipelineState> pso_grd = make_pso(@"mpp_int8_gemm_mod_u8_guarded");
    id<MTLComputePipelineState> pso_grd_a = make_pso(@"mpp_int8_gemm_mod_u8_aligned_guarded");
    id<MTLComputePipelineState> pso_red = make_pso(@"reduce_i32_to_mod_u8");
    if (!pso_raw || !pso_raw_a || !pso_mod || !pso_mod_a || !pso_grd || !pso_grd_a || !pso_red) {
        std::fprintf(stderr, "Missing GEMM/reduce PSO in test_gpu_kblock_and_guarded_probe\n");
        return false;
    }

    struct Case { int m; int n; int k; int swizzle; };
    const Case cases[4] = {
        {kTileM, kTileN, kBlock, 0},
        {2 * kTileM, 5 * kTileN, 64, 2},
        {kTileM + 3, 4 * kTileN + 5, 65, 2},
        {kTileM + 3, kTileN + 5, kBlock + 1, 2},
    };

    id<MTLBuffer> bufM = [dev newBufferWithLength:OZAKI_MTL_MAX_MODULI * sizeof(uint32_t)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufStatus = [dev newBufferWithLength:sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    if (!bufM || !bufStatus) return false;
    std::memset(bufM.contents, 0, OZAKI_MTL_MAX_MODULI * sizeof(uint32_t));
    for (int b = 0; b < kBatch; ++b) static_cast<uint32_t *>(bufM.contents)[b] = mods[b];

    auto dispatch_gemm = [&](id<MTLComputePipelineState> pso, const ozaki_mtl_gemm_params_t &gp,
                             id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c,
                             id<MTLBuffer> m_buf, id<MTLBuffer> s_buf) -> bool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        if (m_buf) [enc setBuffer:m_buf offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:m_buf ? 4 : 3];
        if (s_buf && m_buf) [enc setBuffer:s_buf offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(gp.N_pad / kTileN),
                                              (NSUInteger)(gp.M_pad / kTileM),
                                              (NSUInteger)kBatch)
            threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth * kNsg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    };

    size_t cases_checked = 0;
    for (const auto &c : cases) {
        const int M = c.m, N = c.n, K = c.k, swizzle = c.swizzle;
        const int M_pad = round_up_i(M, kTileM);
        const int N_pad = round_up_i(N, kTileN);
        const int K_pad = round_up_i(K, 32);
        const size_t outputs = (size_t)kBatch * (size_t)M * (size_t)N;
        const size_t capacity = outputs + kCanaryCount;
        const int blocks = 1 + (K_pad - 1) / kBlock;
        const bool aligned_single_k = (M == M_pad) && (N == N_pad) && (K_pad <= kBlock);

        id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)kBatch * (size_t)M_pad * (size_t)K_pad
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)kBatch * (size_t)N_pad * (size_t)K_pad
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRaw = [dev newBufferWithLength:capacity * sizeof(int32_t)
                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:capacity
                                              options:MTLResourceStorageModeShared];
        if (!bufA || !bufB || !bufRaw || !bufC) return false;

        auto *pA = static_cast<int8_t *>(bufA.contents);
        auto *pB = static_cast<int8_t *>(bufB.contents);
        auto *pRaw = static_cast<int32_t *>(bufRaw.contents);
        auto *pC = static_cast<uint8_t *>(bufC.contents);
        auto *pStatus = static_cast<uint32_t *>(bufStatus.contents);

        std::memset(pA, 0, bufA.length);
        std::memset(pB, 0, bufB.length);
        uint64_t rng = 0x2026112700010000ULL ^ (uint64_t)(M * 31 + N * 17 + K * 7);
        for (int pl = 0; pl < kBatch; ++pl) {
            for (int i = 0; i < M; ++i) {
                int8_t *row = pA + ((size_t)pl * (size_t)M_pad + (size_t)i) * (size_t)K_pad;
                for (int k = 0; k < K; ++k) {
                    row[k] = (i == 0 && k < kBlock - 1) ? (int8_t)-128
                        : (int8_t)((int)(splitmix64(rng) & 255ULL) - 128);
                }
            }
            for (int j = 0; j < N; ++j) {
                int8_t *col = pB + ((size_t)pl * (size_t)N_pad + (size_t)j) * (size_t)K_pad;
                for (int k = 0; k < K; ++k) {
                    col[k] = (j == 0 && k < kBlock - 1) ? (int8_t)-128
                        : (int8_t)((int)(splitmix64(rng) & 255ULL) - 128);
                }
            }
        }

        std::vector<std::vector<int32_t>> want_raw((size_t)blocks, std::vector<int32_t>(capacity, kRawPoison));
        std::vector<std::vector<uint8_t>> want_rem((size_t)blocks, std::vector<uint8_t>(capacity, kRemCanary));
        for (int blk = 0; blk < blocks; ++blk) {
            const int start = blk * kBlock;
            const int len = std::min(kBlock, K_pad - start);
            const int valid = std::max(0, std::min(K - start, len));
            for (int pl = 0; pl < kBatch; ++pl) {
                const int64_t mod = (int64_t)mods[pl];
                for (int i = 0; i < M; ++i) {
                    const int8_t *arow = pA + ((size_t)pl * (size_t)M_pad + (size_t)i) * (size_t)K_pad + start;
                    for (int j = 0; j < N; ++j) {
                        const int8_t *bcol = pB + ((size_t)pl * (size_t)N_pad + (size_t)j) * (size_t)K_pad + start;
                        int64_t dot = 0;
                        for (int k = 0; k < valid; ++k) dot += (int64_t)arow[k] * (int64_t)bcol[k];
                        const size_t idx = ((size_t)pl * (size_t)M + (size_t)i) * (size_t)N + (size_t)j;
                        want_raw[(size_t)blk][idx] = (int32_t)dot;
                        const int64_t prev = (blk > 0) ? (int64_t)want_rem[(size_t)(blk - 1)][idx] : 0;
                        int64_t rem = (dot + prev) % mod;
                        if (rem < 0) rem += mod;
                        want_rem[(size_t)blk][idx] = (uint8_t)rem;
                    }
                }
            }
        }

        auto fill_c = [&](const std::vector<uint8_t> &ref, uint8_t mask, std::vector<uint8_t> *save) {
            if (save) save->assign(capacity, kRemCanary);
            for (size_t i = 0; i < outputs; ++i) {
                const uint8_t v = (uint8_t)(ref[i] ^ mask);
                pC[i] = v;
                if (save) (*save)[i] = v;
            }
            std::memset(pC + outputs, kRemCanary, kCanaryCount);
        };

        /* 1. Per-block raw INT32 before overwrite + reduce_i32_to_mod_u8 */
        fill_c(want_rem[0], 0xffu, nullptr);
        for (int blk = 0; blk < blocks; ++blk) {
            const int start = blk * kBlock;
            const int len = std::min(kBlock, K_pad - start);
            const ozaki_mtl_gemm_params_t gp = {
                M, N, M_pad, N_pad, K_pad, start, len, blk != 0 ? 1 : 0, swizzle, 0
            };
            std::fill_n(pRaw, capacity, kRawPoison);
            if (!dispatch_gemm(aligned_single_k ? pso_raw_a : pso_raw, gp, bufA, bufB, bufRaw, nil, nil) ||
                std::memcmp(pRaw, want_raw[(size_t)blk].data(), capacity * sizeof(int32_t)) != 0) {
                std::fprintf(stderr, "Per-block raw mismatch %dx%dx%d blk=%d\n", M, N, K, blk);
                return false;
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!enc) return false;
            [enc setComputePipelineState:pso_red];
            [enc setBuffer:bufRaw offset:0 atIndex:0];
            [enc setBuffer:bufC offset:0 atIndex:1];
            [enc setBuffer:bufM offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, (NSUInteger)kBatch)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                std::memcmp(pC, want_rem[(size_t)blk].data(), capacity) != 0) {
                std::fprintf(stderr, "Per-block reduce mismatch %dx%dx%d blk=%d\n", M, N, K, blk);
                return false;
            }
        }

        /* 2. Fused unguarded & guarded (status=0) with distinct sentinels */
        for (bool guarded : {false, true}) {
            *pStatus = 0u;
            fill_c(want_rem[(size_t)(blocks - 1)], guarded ? 0xc3u : 0xa5u, nullptr);
            id<MTLComputePipelineState> pso = guarded
                ? (aligned_single_k ? pso_grd_a : pso_grd)
                : (aligned_single_k ? pso_mod_a : pso_mod);
            for (int blk = 0; blk < blocks; ++blk) {
                const int start = blk * kBlock;
                const int len = std::min(kBlock, K_pad - start);
                const ozaki_mtl_gemm_params_t gp = {
                    M, N, M_pad, N_pad, K_pad, start, len, blk != 0 ? 1 : 0, swizzle, 0
                };
                if (!dispatch_gemm(pso, gp, bufA, bufB, bufC, bufM, guarded ? bufStatus : nil) ||
                    std::memcmp(pC, want_rem[(size_t)blk].data(), capacity) != 0) {
                    std::fprintf(stderr, "Fused/guarded=0 mismatch %dx%dx%d guarded=%d blk=%d\n",
                                 M, N, K, guarded ? 1 : 0, blk);
                    return false;
                }
            }
        }

        /* 3. Guarded non-zero status (1, 2, 3) leaves sentinel 100% untouched */
        std::vector<uint8_t> sentinel;
        for (uint32_t flag : {1u, 2u, 3u}) {
            *pStatus = flag;
            fill_c(want_rem[(size_t)(blocks - 1)], (uint8_t)(0x30u + flag), &sentinel);
            for (int blk = 0; blk < blocks; ++blk) {
                const int start = blk * kBlock;
                const int len = std::min(kBlock, K_pad - start);
                const ozaki_mtl_gemm_params_t gp = {
                    M, N, M_pad, N_pad, K_pad, start, len, blk != 0 ? 1 : 0, swizzle, 0
                };
                if (!dispatch_gemm(aligned_single_k ? pso_grd_a : pso_grd,
                                   gp, bufA, bufB, bufC, bufM, bufStatus) ||
                    std::memcmp(pC, sentinel.data(), capacity) != 0) {
                    std::fprintf(stderr, "Guarded nonzero flag=%u mutated C (%dx%dx%d)\n", flag, M, N, K);
                    return false;
                }
            }
        }
        ++cases_checked;
    }

    std::printf("  [PASS] Multi-K-block per-block raw INT32, sentinels, guarded(0/1/2/3), tail & swizzle: %zu shapes (0 mismatches)\n",
                cases_checked);
    return true;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "No Metal device available\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            std::fprintf(stderr, "Failed to create MTLCommandQueue\n");
            return 1;
        }
        const std::string shader_dir = find_shader_dir();
        std::printf("=== Phase 4 Milestone 4.2 Metal Shaders Verification (%s) ===\n",
                    dev.name.UTF8String);

        if (!test_swizzle_bijection_host()) return 1;
        if (!test_gpu_gemm_swizzle(dev, queue, shader_dir)) return 1;
        if (!test_gpu_encode_strided(dev, queue, shader_dir)) return 1;
        if (!test_gpu_scaling_strided(dev, queue, shader_dir)) return 1;
        if (!test_gpu_kblock_and_guarded_probe(dev, queue, shader_dir)) return 1;

        std::printf("ALL Phase 4 Milestone 4.2 shader tests PASSED!\n");
    }
    return 0;
}
