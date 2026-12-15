#include "ozaki_shader_test.h"
#include "ozaki_metal_scaling.h"
#include "../../csrc/ozaki_scaling.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>

using namespace shader_test;

// Keep these assertions independent of the production layout checks.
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

struct Tile {
    int sm, sn, nsg;
    const char *name;

    id<MTLLibrary> library(id<MTLDevice> dev, const std::string &dir) const {
        return compile_shader(dev, dir, "ozaki_gemm_mpp.metal", @{
            @"OZAKI_TILE_SM": @(sm), @"OZAKI_TILE_SN": @(sn), @"OZAKI_TILE_NSG": @(nsg),
        });
    }
};

static Buffer moduli_buffer(id<MTLDevice> dev, const ozaki_moduli_table_t &table) {
    std::vector<uint32_t> moduli(OZAKI_MTL_MAX_MODULI);
    std::copy_n(table.m, table.s, moduli.begin());
    return upload(dev, moduli);
}

static uint8_t residue(int64_t x, int64_t modulus) {
    const int64_t rem = x % modulus;
    return (uint8_t)(rem < 0 ? rem + modulus : rem);
}

// A's rows and B's columns are padded in the same order within each plane.
struct GemmInputs {
    Tile tile;
    int M, N, K, M_pad, N_pad, K_pad, planes;
    Buffer a, b;
    int8_t *pa, *pb;

    GemmInputs(id<MTLDevice> dev, Tile tile, int m, int n, int k, int planes)
        : tile(tile), M(m), N(n), K(k), M_pad(round_up_i(M, tile.sm)),
          N_pad(round_up_i(N, tile.sn)), K_pad(round_up_i(K, 32)), planes(planes),
          a(allocate<int8_t>(dev, (size_t)planes * M_pad * K_pad)),
          b(allocate<int8_t>(dev, (size_t)planes * N_pad * K_pad)),
          pa(static_cast<int8_t *>(a.contents)), pb(static_cast<int8_t *>(b.contents)) {}

    template<class Generate>
    bool fill(Generate value) const {
        if (!pa || !pb) return false;
        std::memset(pa, 0, a.length);
        std::memset(pb, 0, b.length);
        for (int t = 0; t < planes; ++t) {
            for (int i = 0; i < M; ++i) {
                for (int k = 0; k < K; ++k) row(t, i)[k] = value(t, i, k);
            }
            for (int j = 0; j < N; ++j) {
                for (int k = 0; k < K; ++k) col(t, j)[k] = value(t, j, k);
            }
        }
        return true;
    }

    int8_t *row(int t, int i) const { return pa + ((size_t)t * M_pad + i) * K_pad; }
    int8_t *col(int t, int j) const { return pb + ((size_t)t * N_pad + j) * K_pad; }

    int64_t dot(int t, int i, int j, int offset, int count) const {
        const int8_t *x = row(t, i) + offset;
        const int8_t *y = col(t, j) + offset;
        int64_t sum = 0;
        for (int k = 0; k < count; ++k) sum += (int64_t)x[k] * y[k];
        return sum;
    }

    ozaki_mtl_gemm_params_t block(int start, int size, int swizzle) const {
        return {M, N, M_pad, N_pad, K_pad, start, std::min(size, K_pad - start), start != 0, swizzle, 0};
    }

    bool encode(id<MTLCommandBuffer> cb, Pipeline pso, const ozaki_mtl_gemm_params_t &gp,
                Buffer out, Buffer moduli = nil, Buffer status = nil) const {
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        if (moduli) bind_probe(enc, pso, {a, b, out, moduli}, gp);
        else bind_probe(enc, pso, {a, b, out}, gp);
        if (status) [enc setBuffer:status offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N_pad / tile.sn, M_pad / tile.sm, planes)
            threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth * tile.nsg, 1, 1)];
        [enc endEncoding];
        return true;
    }
};

static bool test_gpu_gemm_swizzle(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                  const std::string &shader_dir) {
    const Tile tile_cfgs[] = {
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
    auto moduli = moduli_buffer(dev, tbl);
    if (!moduli) return false;
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t cases_checked = 0;
    for (const auto &tc : tile_cfgs) {
        auto lib = tc.library(dev, shader_dir);
        if (!lib) return false;
        auto pso_raw = make_pso(dev, lib, "mpp_int8_gemm_raw_block");
        auto pso_mod = make_pso(dev, lib, "mpp_int8_gemm_mod_u8");
        if (!pso_raw || !pso_mod) return false;

        for (const auto &shape : shapes) {
            const int M = shape.M, N = shape.N, K = shape.K, kb = shape.kb;
            GemmInputs inputs(dev, tc, M, N, K, s);
            if (!inputs.fill([&](int t, int, int) {
                return ozaki_center_mod_u8((uint8_t)(splitmix64(rng) % tbl.m[t]), tbl.m[t]);
            })) return false;

            const size_t plane = (size_t)M * N;
            auto raw = allocate<int32_t>(dev, plane);
            auto rem = allocate<uint8_t>(dev, s * plane);
            if (!raw || !rem) return false;

            // Check the first raw K-block exhaustively. For residues use the
            // entire matrix or a deterministic grid of boundary/interior points.
            std::vector<int32_t> ref_raw(plane);
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    ref_raw[i * N + j] = (int32_t)inputs.dot(0, i, j, 0, std::min(kb, inputs.K_pad));
                }
            }
            std::vector<std::pair<int, int>> points;
            if (plane <= 10000) {
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < N; ++j) points.emplace_back(i, j);
                }
            } else {
                for (int i : {0, 1, M / 2, M - 2, M - 1}) {
                    for (int j : {0, 1, N / 2, N - 2, N - 1}) {
                        if (i >= 0 && i < M && j >= 0 && j < N) points.emplace_back(i, j);
                    }
                }
            }
            std::vector<uint8_t> ref_rem(s * plane);
            for (int t = 0; t < s; ++t) {
                for (auto [i, j] : points) {
                    ref_rem[t * plane + i * N + j] = residue(inputs.dot(t, i, j, 0, K), tbl.m[t]);
                }
            }

            std::vector<int32_t> base_raw;
            std::vector<uint8_t> base_rem;
            for (int sw : {-1, 0, 1, 2, 3, 4, 5}) {
                auto fail = [&](const char *what) {
                    fprintf(stderr, "%s tile=%s shape=(%d,%d,%d) sw=%d\n", what, tc.name, M, N, K, sw);
                    return false;
                };
                // -1 and 0 both request the identity. Compare them before
                // using sw=0 as the full-plane reference for positive values.
                auto agrees = [&](const auto *got, size_t n, auto &base) {
                    if (!base.empty() && std::memcmp(got, base.data(), n * sizeof(*got))) return false;
                    if (sw <= 0) base.assign(got, got + n);
                    return true;
                };

                std::memset(raw.contents, 0xCC, raw.length);
                auto cb = [queue commandBuffer];
                if (!cb || !ozaki_metal_encode_raw_k_block(
                        cb, pso_raw, tc.sm, tc.sn, tc.nsg, 1, inputs.a, inputs.b, raw, inputs.block(0, kb, sw))
                        || !submit(cb, "raw_block")) return fail("raw_block dispatch");
                const auto *got_raw = static_cast<const int32_t *>(raw.contents);
                if (std::memcmp(got_raw, ref_raw.data(), plane * sizeof(*got_raw))) return fail("raw_block CPU mismatch");
                if (!agrees(got_raw, plane, base_raw))
                    return fail(sw == 0 ? "raw_block sw=-1 mismatch" : "raw_block sw=0 mismatch");

                std::memset(rem.contents, 0xEE, rem.length);
                auto cb_mod = [queue commandBuffer];
                for (int k = 0; k < inputs.K_pad; k += kb) {
                    if (!inputs.encode(cb_mod, pso_mod, inputs.block(k, kb, sw), rem, moduli))
                        return fail("mod_u8 encode");
                }
                if (!submit(cb_mod, "mod_u8")) return fail("mod_u8 dispatch");
                const auto *got_rem = static_cast<const uint8_t *>(rem.contents);
                for (auto [i, j] : points) {
                    for (int t = 0; t < s; ++t) {
                        const size_t idx = t * plane + i * N + j;
                        if (got_rem[idx] != ref_rem[idx]) {
                            fprintf(stderr, "mod_u8 (%d,%d,t=%d): got=%u want=%u\n",
                                    i, j, t, got_rem[idx], ref_rem[idx]);
                            return fail("mod_u8 CPU mismatch");
                        }
                    }
                }
                if (!agrees(got_rem, s * plane, base_rem))
                    return fail(sw == 0 ? "mod_u8 sw=-1 mismatch" : "mod_u8 sw=0 mismatch");
                ++cases_checked;
            }
        }
    }

    std::printf("  [PASS] GPU mpp_int8_gemm_raw_block & mpp_int8_gemm_mod_u8 swizzle parity: %zu dispatches (0 bit mismatches)\n",
                cases_checked);
    return true;
}

struct BlasLayoutSpec {
    const char *name;
    ozaki_order_t order;
    ozaki_transpose_t trans_a;
    ozaki_transpose_t trans_b;

    // A vectors are rows, B vectors are columns. A direct vector has unit stride along K.
    bool direct_a() const { return (order == OZAKI_ROW_MAJOR) == (trans_a == OZAKI_NO_TRANS); }
    bool direct_b() const { return (order == OZAKI_ROW_MAJOR) == (trans_b == OZAKI_TRANS); }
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

// Allocate exactly the active span plus explicit canaries. The final vector
// ends before its leading-dimension padding, even with a nonzero byte offset.
struct Strided {
    ozaki_metal_strided_view view;

    Strided(id<MTLDevice> dev, int rows, int cols, bool direct, int pad, size_t prefix, size_t suffix) {
        const uint32_t ld = (direct ? cols : rows) + pad;
        const size_t span = (direct ? rows - 1 : cols - 1) * ld + (direct ? cols : rows);
        const size_t count = prefix + span + suffix;
        view = {allocate<double>(dev, count), prefix * sizeof(double), direct ? ld : 1u, direct ? 1u : ld};
        if (!view.buf) return;
        auto *bits = static_cast<uint64_t *>(view.buf.contents);
        for (size_t i = 0; i < count; ++i) bits[i] = (i & 1) ? kCanarySNaN : kCanaryQNaN;
    }

    double *data() const {
        return static_cast<double *>(view.buf.contents) + view.byte_offset / sizeof(double);
    }
    double &operator()(int r, int c) const {
        return data()[r * view.vec_stride + c * view.elem_stride];
    }
    std::vector<uint8_t> snapshot() const {
        const auto *bytes = static_cast<const uint8_t *>(view.buf.contents);
        return {bytes, bytes + view.buf.length};
    }
    bool unchanged(const std::vector<uint8_t> &before) const {
        return std::memcmp(view.buf.contents, before.data(), before.size()) == 0;
    }
};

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
    Pipeline pso_dir = make_pso(dev, lib, "encode_direct_strided_u2");
    Pipeline pso_tr = make_pso(dev, lib, "encode_trans_strided_u2");
    Pipeline pso_dir_v4 = make_pso(dev, lib, "encode_direct_strided_vec4_u2");
    Pipeline pso_tr_v4 = make_pso(dev, lib, "encode_trans_strided_vec4_u2");
    Pipeline pso_tr_v4_128 = make_pso(dev, lib, "encode_trans_strided_vec4_128_u2");
    if (!pso_dir || !pso_tr || !pso_dir_v4 || !pso_tr_v4 || !pso_tr_v4_128) return false;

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

    auto verify_operand = [&](const ozaki_moduli_table_t &tbl, const Shape &shape, int rows,
                              bool direct, const std::string &tag) {
        const int cols = shape.K;
        const int rows_pad = round_up_i(rows, 32);
        const int cols_pad = round_up_i(cols, 32);
        const size_t plane = (size_t)rows_pad * cols_pad;
        Strided x(dev, rows, cols, direct, shape.pad_ld, shape.prefix_elems, 13);
        auto shifts_buf = allocate<int32_t>(dev, rows);
        auto out = allocate<int8_t>(dev, tbl.s * plane);
        auto moduli = moduli_buffer(dev, tbl);
        if (!x.view.buf || !shifts_buf || !out || !moduli) return false;

        // Include the 63/64 fast pre-shift boundary, underflow and large shifts.
        static constexpr int32_t choices[] = {-200, -40, 0, 12, 30, 52, 58, 63, 64, 80, 150, 1080};
        auto *shifts = static_cast<int32_t *>(shifts_buf.contents);
        for (int r = 0; r < rows; ++r) {
            shifts[r] = choices[(r + cols) % std::size(choices)];
            for (int c = 0; c < cols; ++c) x(r, c) = make_adversarial_f64(rng, r * 31u + c);
        }

        const ozaki_mtl_encode_strided_params_t params = {
            rows, cols, rows_pad, cols_pad, tbl.s, 0, x.view.vec_stride, x.view.elem_stride
        };
        auto dispatch = [&](Pipeline pso, int tile_cols, int tile_rows, MTLSize threads, const char *name) {
            std::memset(out.contents, 0x5A, out.length);
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            if (!enc) return false;
            bind_probe(enc, pso, {x.view.buf, shifts_buf, out, moduli}, params, x.view.byte_offset);
            [enc dispatchThreadgroups:MTLSizeMake((cols_pad + tile_cols - 1) / tile_cols,
                                                  (rows_pad + tile_rows - 1) / tile_rows, 1)
                threadsPerThreadgroup:threads];
            [enc endEncoding];
            if (!submit(cb, name)) {
                fprintf(stderr, "encode %s %dx%d s=%d\n", tag.c_str(), rows, cols, tbl.s);
                return false;
            }
            ++total_dispatches;
            return true;
        };

        if (!dispatch(direct ? pso_dir : pso_tr, 16, 16, MTLSizeMake(16, 16, 1), "strided")) return false;
        const auto *got = static_cast<const int8_t *>(out.contents);
        for (int r = 0; r < rows_pad; ++r) {
            for (int c = 0; c < cols_pad; ++c) {
                const bool active = r < rows && c < cols;
                int8_t ref[OZAKI_MAX_MODULI] = {};
                double value = active ? x(r, c) : 0;
                int shift = active ? shifts[r] : 0;
                if (active && ozaki_u32pair_encode_elem(
                        ozaki_f64_to_u32pair(value), shift, tbl.s, tbl.m, ref, nullptr, nullptr, nullptr)) {
                    fprintf(stderr, "C11 encode failed on finite value (%s)\n", tag.c_str());
                    return false;
                }
                for (int t = 0; t < tbl.s; ++t) {
                    int8_t g = got[t * plane + r * cols_pad + c];
                    if (g != ref[t]) {
                        fprintf(stderr, "encode %s mismatch (%s) s=%d (%d,%d,t=%d m=%u) "
                                "x=%016llx sh=%d: got=%d want=%d\n", active ? "value" : "padding",
                                tag.c_str(), tbl.s, r, c, t, tbl.m[t], (unsigned long long)f64_to_u64(value),
                                shift, g, ref[t]);
                        return false;
                    }
                }
            }
        }

        const std::vector<int8_t> scalar(got, got + tbl.s * plane);
        auto compare = [&](Pipeline pso, int tile_cols, int tile_rows, MTLSize threads, const char *name) {
            if (!dispatch(pso, tile_cols, tile_rows, threads, name)) return false;
            if (!std::memcmp(got, scalar.data(), scalar.size())) return true;
            fprintf(stderr, "%s diverged from scalar (%s) %dx%d s=%d\n", name, tag.c_str(), rows, cols, tbl.s);
            return false;
        };
        if (direct) return compare(pso_dir_v4, 128, 4, MTLSizeMake(32, 4, 1), "direct vec4");
        return compare(pso_tr_v4, 64, 16, MTLSizeMake(16, 16, 1), "trans vec4")
            && compare(pso_tr_v4_128, 128, 16, MTLSizeMake(32, 8, 1), "trans vec4_128");
    };

    for (const auto *tbl : tables) {
        for (const auto &sh : shapes) {
            for (const auto &lay : kAll8Layouts) {
                const std::string name = lay.name;
                if (!verify_operand(*tbl, sh, sh.M, lay.direct_a(), name + "_A")) return false;
                if (!verify_operand(*tbl, sh, sh.N, lay.direct_b(), name + "_B")) return false;
            }
        }
    }

    std::printf("  [PASS] encode_direct_strided_u2 & encode_trans_strided_u2: %zu dispatches across all 8 layouts + NaN padding canaries (0 bit mismatches)\n",
                total_dispatches);
    return true;
}

using View = ozaki_metal_strided_view;
using Stats = ozaki_metal_scaling_stats;
constexpr int kScaleKBlock = 1024;

struct ScalingTests {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    Pipeline raw;
    ozaki_metal_scaling *scaling;
    const ozaki_moduli_table_t &tbl;
    double floor_norm;
    size_t layout_checks = 0, host_fallback_hits = 0, nonfinite_checks = 0;

    int shifts(int m, int n, int k, const View &a, const View &b, const View *c, ozaki_scale_mode_t mode,
               int32_t *mu, int32_t *nu, Stats *stats = nullptr) const {
        return ozaki_metal_gpu_shifts_strided(scaling, queue, raw, 32, 32, 1, kScaleKBlock,
                                             m, n, k, a, b, c, &tbl, mode, mu, nu, stats);
    }

    bool trim() const {
        ozaki_metal_scaling_trim(scaling);
        size_t remaining = ozaki_metal_scaling_bytes(scaling);
        if (remaining) fprintf(stderr, "Scaling buffers retained after trim: %zu bytes\n", remaining);
        return remaining == 0;
    }

    bool layouts();
    bool bounds_and_storage() const;
    bool fast_single_cb() const;
    bool accu_single_cb() const;
};

static bool expect_status(const char *label, int rc, int expected) {
    if (rc == expected) return true;
    fprintf(stderr, "%s: rc=%d expected=%d\n", label, rc, expected);
    return false;
}

static void fill_strided(const Strided &a, const Strided &b, const Strided &c,
                         int M, int N, int K, double floor_norm, uint64_t &rng) {
    auto random_value = [&]() {
        uint64_t r = splitmix64(rng);
        double mant = 1.0 + (double)(splitmix64(rng) & 0xFFFFFULL) * 0x1p-20;
        return std::ldexp((r & 1) ? -mant : mant, (int)(r % 60) - 30);
    };
    auto ramp = [&](int k) {
        // Jump more than 50 binades and finish on a shift boundary.
        return k + 1 < K ? std::ldexp(1.5, -1074 + (k % 64)) : std::ldexp(floor_norm, -900);
    };
    const double at_floor = floor_norm / std::sqrt((double)K);
    auto a_value = [&](int i, int k) {
        if (M >= 5) {
            if (i == 0) return (k & 1) ? -0.0 : 0.0;
            if (i == 1) return u64_to_f64((k % 7 + 1) | ((uint64_t)(k & 1) << 63));
            if (i == 2) return (k & 1) ? -at_floor : at_floor;
            if (i == 3) return (k == 0) ? 1e200 : ((k & 1) ? 1e-200 : -1e195);
            if (i == 4) return (k & 1) ? 1e300 : -5e299;
        }
        if (M >= 7 && K >= 64) {
            if (i == 5) return ramp(k);
            if (i == 6) return std::ldexp((k & 1) ? -1.75 : 1.75, -1050 + (k * 38 / K) * 52);
        }
        if (i == 0 && K > 1) return k == 0 ? floor_norm : 0.0;
        return random_value();
    };
    auto b_value = [&](int j, int k) {
        if (N >= 4) {
            if (j == 0) return (k & 1) ? 0.0 : -0.0;
            if (j == 1) return at_floor;
            if (j == 2) return u64_to_f64(0x000FFFFFFFFFFFFFULL - k % 13);
        }
        if (j == 3 && N >= 5 && K >= 64) return ramp(k);
        return random_value();
    };
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) a(i, k) = a_value(i, k);
    }
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) b(j, k) = b_value(j, k);
    }
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) c(i, j) = ((i + 1) * 7 - (j + 1) * 3) * 0x1p-4;
    }
}

static bool match_shifts(const char *label, const int32_t *got, const std::vector<int32_t> &want) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (got[i] == want[i]) continue;
        fprintf(stderr, "%s[%zu]: got=%d want=%d\n", label, i, got[i], want[i]);
        return false;
    }
    return true;
}

bool ScalingTests::layouts() {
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
    for (const auto &sh : shapes) {
        const int M = sh.M, N = sh.N, K = sh.K;
        for (const auto &lay : kAll8Layouts) {
            Strided a(dev, M, K, lay.direct_a(), sh.pad_a, sh.off_a, 11);
            Strided b(dev, N, K, lay.direct_b(), sh.pad_b, sh.off_b, 11);
            Strided c(dev, M, N, lay.order == OZAKI_ROW_MAJOR, sh.pad_c, sh.off_c, 11);
            if (!a.view.buf || !b.view.buf || !c.view.buf) return false;
            fill_strided(a, b, c, M, N, K, floor_norm, rng);
            const auto snapshot = c.snapshot();
            for (auto mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
                std::vector<int32_t> ref_mu(M), ref_nu(N), mu(M, -999999), nu(N, -999999);
                // View B stores columns as vectors. The C11 interface takes row stride first.
                if (ozaki_compute_shifts_strided_finite(
                        M, N, K, a.data(), a.view.vec_stride, a.view.elem_stride,
                        b.data(), b.view.elem_stride, b.view.vec_stride, &tbl, mode, ref_mu.data(), ref_nu.data())) {
                    fprintf(stderr, "CPU reference scaling failed (%s)\n", lay.name);
                    return false;
                }
                Stats stats{};
                int rc = shifts(M, N, K, a.view, b.view, &c.view, mode, mu.data(), nu.data(), &stats);
                bool mu_ok = match_shifts("mu", mu.data(), ref_mu);
                bool nu_ok = match_shifts("nu", nu.data(), ref_nu);
                if (rc != OZAKI_METAL_SCALING_OK || !mu_ok || !nu_ok || !c.unchanged(snapshot)) {
                    fprintf(stderr, "GPU scaling failed mode=%d lay=%s shape=(%d,%d,%d) rc=%d C_mutated=%d\n",
                            mode, lay.name, M, N, K, rc, !c.unchanged(snapshot));
                    return false;
                }
                if (mode == OZAKI_SCALE_FAST) host_fallback_hits += stats.fast_host_vectors;
                ++layout_checks;
            }

            if (M != 37 || N != 53 || K != 71) continue;
            // +/- quiet NaN, signaling NaN and infinity, at four corners and the center.
            constexpr uint64_t bad[] = {
                0x7FF8000000000000ULL, 0xFFF8000012345678ULL, 0x7FF0000000000001ULL,
                0xFFF0000000000002ULL, 0x7FF0000000000000ULL, 0xFFF0000000000000ULL,
            };
            std::vector<int32_t> mu(M), nu(N);
            auto inject = [&](const Strided &matrix, const char *label, int rows, int cols) {
                const std::pair<int, int> points[] = {
                    {0, 0}, {0, cols - 1}, {rows - 1, 0}, {rows - 1, cols - 1}, {rows / 2, cols / 2}
                };
                for (auto [r, col] : points) {
                    auto &value = matrix(r, col);
                    const double saved = value;
                    for (uint64_t bits : bad) {
                        value = u64_to_f64(bits);
                        auto before = c.snapshot();
                        for (auto mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
                            int rc = shifts(M, N, K, a.view, b.view, &c.view, mode, mu.data(), nu.data());
                            if (rc != OZAKI_METAL_SCALING_NONFINITE || !c.unchanged(before)) {
                                fprintf(stderr, "Nonfinite %016llx in %s[%d,%d] lay=%s mode=%d rc=%d C_mutated=%d\n",
                                        (unsigned long long)bits, label, r, col, lay.name, mode, rc, !c.unchanged(before));
                                value = saved;
                                return false;
                            }
                            ++nonfinite_checks;
                        }
                    }
                    if (&matrix == &c) {
                        // beta == 0 suppresses the C scan.
                        value = u64_to_f64(bad[0]);
                        auto before = c.snapshot();
                        int rc = shifts(M, N, K, a.view, b.view, nullptr, OZAKI_SCALE_FAST, mu.data(), nu.data());
                        if (rc != OZAKI_METAL_SCALING_OK || !c.unchanged(before)) {
                            fprintf(stderr, "beta=0 C scan failed lay=%s C[%d,%d] rc=%d C_mutated=%d\n",
                                    lay.name, r, col, rc, !c.unchanged(before));
                            value = saved;
                            return false;
                        }
                    }
                    value = saved;
                }
                return true;
            };
            if (!inject(a, "A", M, K) || !inject(b, "B", N, K) || !inject(c, "C0", M, N)) return false;
        }
    }
    if (!host_fallback_hits) {
        fprintf(stderr, "FAST scaling did not exercise host fallback at nonzero offsets\n");
        return false;
    }
    return true;
}

struct DensePair {
    int M, N, K;
    View a, b;
    double *pa, *pb;
    std::vector<int32_t> ref_mu, ref_nu;

    DensePair(id<MTLDevice> dev, int m, int n, int k)
        : M(m), N(n), K(k), a{allocate<double>(dev, M * K), 0, (uint32_t)K, 1},
          b{allocate<double>(dev, K * N), 0, 1, (uint32_t)N},
          pa(static_cast<double *>(a.buf.contents)), pb(static_cast<double *>(b.buf.contents)),
          ref_mu(M), ref_nu(N) {}

    bool reference(const ozaki_moduli_table_t &table, ozaki_scale_mode_t mode) {
        return expect_status("CPU reference", ozaki_compute_shifts_finite(
            M, N, K, pa, pb, &table, mode, ref_mu.data(), ref_nu.data()), 0);
    }

    bool match(Buffer mu, Buffer nu) const {
        return match_shifts("mu", static_cast<const int32_t *>(mu.contents), ref_mu)
            && match_shifts("nu", static_cast<const int32_t *>(nu.contents), ref_nu);
    }
};

bool ScalingTests::bounds_and_storage() const {
    // At this odd K the public blocked GEMM cannot borrow the input via page-aligned NoCopy.
    constexpr int wide = (1 << 18) + 1;
    ozaki_moduli_table_t two{};
    auto data = allocate<double>(dev, wide);
    if (!data || ozaki_init_moduli_table(2, &two)) return false;
    auto *x = static_cast<double *>(data.contents);
    std::fill_n(x, wide - 1, std::nextafter(2., 0.));
    x[wide - 1] = 0x1p-8;
    const View input{data, 0, wide, 1};
    int32_t m = 0, n = 0;
    Stats stats{};
    int rc = ozaki_metal_gpu_shifts_strided(scaling, queue, raw, 32, 32, 1, kScaleKBlock,
                                            1, 1, wide, input, input, nullptr, &two, OZAKI_SCALE_ACCU, &m, &n, &stats);
    if (rc != OZAKI_METAL_SCALING_OK || m != -3 || n != -3) {
        fprintf(stderr, "ACCU bound 2^32+1 failed rc=%d shifts=%d,%d\n", rc, m, n);
        return false;
    }
    if (!trim()) return false;

    constexpr int M = 16, N = 16, K = 32;
    DensePair d(dev, M, N, K);
    const View c{allocate<double>(dev, M * N), 0, N, 1};
    if (!d.pa || !d.pb || !c.buf) return false;
    for (int i = 0; i < M * K; ++i) d.pa[i] = (i % 13 - 6) * 0.25;
    for (int i = 0; i < K * N; ++i) d.pb[i] = (i % 17 - 8) * 0.25;
    std::fill_n(static_cast<double *>(c.buf.contents), M * N, 1.0);

    std::vector<int32_t> mu(M), nu(N);
    for (auto mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
        if (!d.reference(tbl, mode)) return false;
        int result = shifts(M, N, K, d.a, d.b, nullptr, mode, mu.data(), nu.data(), nullptr);
        if (result != OZAKI_METAL_SCALING_OK || mu != d.ref_mu || nu != d.ref_nu) {
            fprintf(stderr, "Contiguous GPU shifts failed (mode=%d rc=%d)\n", mode, result);
            return false;
        }
    }

    auto run = [&](const View &a, const View &b, const View *out, ozaki_scale_mode_t mode, Stats *st = nullptr) {
        return shifts(M, N, K, a, b, out, mode, mu.data(), nu.data(), st);
    };
    ozaki_metal_scaling_trim(scaling);
    Stats st_no_c{}, st_with_c{};
    if (run(d.a, d.b, nullptr, OZAKI_SCALE_FAST, &st_no_c) != OZAKI_METAL_SCALING_OK) return false;
    const size_t bytes_no_c = ozaki_metal_scaling_bytes(scaling);
    if (run(d.a, d.b, &c, OZAKI_SCALE_FAST, &st_with_c) != OZAKI_METAL_SCALING_OK) return false;
    const size_t bytes_with_c = ozaki_metal_scaling_bytes(scaling);
    if (bytes_with_c <= bytes_no_c || st_with_c.active_bytes != st_no_c.active_bytes + sizeof(uint32_t)) {
        fprintf(stderr, "Nonfinite flag accounting: without/with C bytes=%zu/%zu active=%zu/%zu\n",
                bytes_no_c, bytes_with_c, st_no_c.active_bytes, st_with_c.active_bytes);
        return false;
    }
    if (!trim()) return false;

    constexpr int error = OZAKI_METAL_SCALING_ERROR;
    const View misaligned{d.a.buf, 4, K, 1};
    const View past_a{d.a.buf, sizeof(double), K, 1};
    const View past_c{c.buf, sizeof(double), N, 1};
    if (!expect_status("misaligned A", run(misaligned, d.b, nullptr, OZAKI_SCALE_FAST), error) ||
        !expect_status("overrun A", run(past_a, d.b, nullptr, OZAKI_SCALE_FAST), error) ||
        !expect_status("overrun C", run(d.a, d.b, &past_c, OZAKI_SCALE_FAST), error)) return false;

    constexpr auto priv = MTLResourceStorageModePrivate;
    const View priv_a{allocate<double>(dev, M * K, priv), 0, K, 1};
    const View priv_b{allocate<double>(dev, K * N, priv), 0, 1, N};
    const View priv_c{allocate<double>(dev, M * N, priv), 0, N, 1};
    auto priv_mu = allocate<int32_t>(dev, M, priv);
    auto shared_mu = allocate<int32_t>(dev, M);
    auto shared_nu = allocate<int32_t>(dev, N);
    if (!priv_a.buf || !priv_b.buf || !priv_c.buf || !priv_mu || !shared_mu || !shared_nu) return false;
    for (auto mode : {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU}) {
        if (!expect_status("Private A", run(priv_a, d.b, &c, mode), error) ||
            !expect_status("Private B", run(d.a, priv_b, &c, mode), error) ||
            !expect_status("Private C", run(d.a, d.b, &priv_c, mode), error)) return false;
    }

    auto cb = [queue commandBuffer];
    ozaki_metal_fast_scale_plan plan{};
    auto reject = [&](const char *what, const View &a, const View &b, const View &out, Buffer buf_mu) {
        int result = ozaki_metal_encode_fast_shifts_cb(
            scaling, cb, M, N, K, a, b, &out, &tbl, buf_mu, shared_nu, &plan);
        if (plan.valid) fprintf(stderr, "%s unexpectedly yielded a valid plan\n", what);
        return expect_status(what, result, error) && !plan.valid;
    };
    if (!cb || !reject("Private FAST A", priv_a, d.b, c, shared_mu) ||
        !reject("Private FAST B", d.a, priv_b, c, shared_mu) ||
        !reject("Private FAST C", d.a, d.b, priv_c, shared_mu) ||
        !reject("Private FAST mu", d.a, d.b, c, priv_mu)) return false;

    // Replay must validate the strides used by the saved plan, not just
    // that the replacement view itself fits its buffer.
    if (ozaki_metal_encode_fast_shifts_cb(scaling, cb, M, N, K, d.a, d.b, nullptr, &tbl,
                                          shared_mu, shared_nu, &plan) != OZAKI_METAL_SCALING_OK
            || !submit(cb, "FAST replay guard")) return false;
    *static_cast<uint32_t *>(plan.status_flag.contents) = 2u;
    auto replay = [&](const View &a, const View &b) {
        return ozaki_metal_resolve_fast_shifts_cb(scaling, plan, a, b, mu.data(), nu.data());
    };
    const View compact_a{d.a.buf, 0, K - 1, 1}, compact_b{d.b.buf, 0, 1, N - 1};
    if (!expect_status("Replay A stride", replay(compact_a, d.b), error)
            || !expect_status("Replay B stride", replay(d.a, compact_b), error)
            || !expect_status("Replay valid", replay(d.a, d.b), OZAKI_METAL_SCALING_AMBIGUOUS))
        return false;
    cb = [queue commandBuffer];
    if (!cb) return false;

    ozaki_metal_fast_scale_plan fused{};
    ozaki_mtl_fused_se_params_t fa{}, fb{};
    Buffer a_scan = nil, b_scan = nil;
    auto prepare = [&](bool direct, ozaki_mtl_fused_se_params_t *b, Buffer __strong *scan, bool cpu = false) {
        return ozaki_metal_prepare_fused_plan(
            scaling, M, N, K, 32, 32, 32, tbl.s, K, direct ? K : 1, direct ? 1 : N, 0,
            cpu, direct, &tbl, &fused, &fa, b, &a_scan, scan);
    };
    constexpr int fallback = OZAKI_METAL_SCALING_FALLBACK;
    if (!expect_status("Missing fused B params", prepare(true, nullptr, &b_scan), fallback)
            || !expect_status("Missing fused B scan", prepare(true, &fb, nullptr), fallback)
            || !expect_status("Conflicting B modes", prepare(true, &fb, &b_scan, true), fallback)
            || !expect_status("Split B scan", prepare(false, nullptr, nullptr), OZAKI_METAL_SCALING_OK))
        return false;
    auto reject_b = [&](const char *what, const View &v, Buffer shifts) {
        return expect_status(what, ozaki_metal_encode_fast_b_only_cb(scaling, cb, fused, v, shifts), error);
    };
    if (!reject_b("Private B scan", priv_b, shared_nu) || !reject_b("Private nu", d.b, priv_mu)) return false;
    ++fused.b_lane_terms;
    return reject_b("Stale B lane count", d.b, shared_nu);
}

template<class Run>
static bool reject_nonfinite(const char *label, double &element, uint64_t bits, Run run) {
    const double saved = element;
    element = u64_to_f64(bits);
    const int rc = run();
    element = saved;
    return expect_status(label, rc, OZAKI_METAL_SCALING_NONFINITE);
}

bool ScalingTests::fast_single_cb() const {
    // Row-u4 and chunked column scans in the same command buffer.
    constexpr int M = 72, N = 96, K = 1024;
    DensePair d(dev, M, N, K);
    Strided c(dev, M, N, true, 0, 0, 0);
    auto mu = allocate<int32_t>(dev, M);
    auto nu = allocate<int32_t>(dev, N);
    if (!d.pa || !d.pb || !c.view.buf || !mu || !nu) return false;
    auto *pc = c.data();
    for (int i = 0; i < M * K; ++i) d.pa[i] = 1.0 + (i % 19 - 9) * 0.03;
    for (int i = 0; i < K * N; ++i) d.pb[i] = -0.75 + (i % 23 - 11) * 0.02;
    std::fill_n(pc, M * N, 0.5);

    auto run = [&](Stats *stats = nullptr) -> int {
        ozaki_metal_fast_scale_plan plan{};
        auto cb = [queue commandBuffer];
        if (!cb) return OZAKI_METAL_SCALING_ERROR;
        const auto before = c.snapshot();
        int rc = ozaki_metal_encode_fast_shifts_cb(scaling, cb, M, N, K, d.a, d.b, &c.view, &tbl, mu, nu, &plan);
        if (rc != OZAKI_METAL_SCALING_OK) return rc;
        if (!submit(cb, "FAST single-CB") || !c.unchanged(before)) return OZAKI_METAL_SCALING_ERROR;
        return ozaki_metal_resolve_fast_shifts_cb(scaling, plan, d.a, d.b,
            static_cast<int32_t *>(mu.contents), static_cast<int32_t *>(nu.contents), stats);
    };
    auto check = [&](int expected) {
        if (!d.reference(tbl, OZAKI_SCALE_FAST)) return false;
        Stats stats{};
        int rc = run(&stats);
        const bool replay = expected == OZAKI_METAL_SCALING_AMBIGUOUS;
        if (rc == expected && (stats.fast_host_vectors > 0) == replay && d.match(mu, nu)) return true;
        fprintf(stderr, "FAST single-CB failed rc=%d expected=%d host=%u\n", rc, expected, stats.fast_host_vectors);
        return false;
    };
    if (!check(OZAKI_METAL_SCALING_OK)) return false;
    std::fill_n(d.pa, K, floor_norm / std::sqrt((double)K));
    if (!check(OZAKI_METAL_SCALING_AMBIGUOUS)) return false;

    return reject_nonfinite("FAST chunked B", d.pb[K * N - 1], 0x7FF8000000000000ULL, run)
        && reject_nonfinite("FAST C", pc[M * N - 1], 0xFFF0000000000000ULL, run)
        && trim();
}

// Build a coarse dot U[0,0] exactly at a k0 boundary, or keep that maximum
// safely away and place U[0,1] on a column-only boundary instead.
static uint32_t ambiguity_inputs(DensePair &d, double budget, bool column_only) {
    auto *a = d.pa;
    auto *b = d.pb;
    const int N = d.N, K = d.K;
    std::fill_n(a, d.M * K, 0.0);
    std::fill_n(b, K * N, 0.0);
    const double two_m = std::nextafter(2.0, 0.0); // coarse q = 128
    constexpr double one_q = 0x1p-7;               // coarse q = 1
    const int even = ((int)std::floor(budget - 21.5)) & ~1;
    uint32_t peak = (uint32_t)std::llround(std::exp2(budget - even + (column_only ? 0.7 : 0.0)));

    // k=0 fixes the binade. k=1 contributes the remainder modulo 128.
    a[0] = b[0] = two_m;
    uint32_t remaining = peak > 16384u ? peak - 16384u : 0u;
    a[1] = (remaining % 128u) / 64.0;
    b[N] = one_q;
    uint32_t blocks = remaining / 128u;
    for (int k = 2; k < K && blocks; ++k) {
        const uint32_t q = std::min(128u, blocks);
        a[k] = q == 128u ? two_m : q / 64.0;
        b[k * N] = two_m;
        blocks -= q;
    }
    if (!column_only) return peak;

    const int k0 = (int)std::floor(0.5 * (budget - std::log2((double)peak)));
    const int boost = (int)std::floor(budget - (std::log2((double)peak) + 2.0 * k0));
    const int mu = k0 + std::max(0, boost);
    uint32_t target = (uint32_t)std::llround(std::exp2(budget - 1.0 - (mu + k0)));

    // A dedicated last pair supplies the remainder without changing U[0,0].
    b[1] = two_m;
    remaining = target > 16384u ? target - 16384u : 0u;
    a[K - 1] = one_q;
    b[(K - 1) * N] = 0.0;
    b[(K - 1) * N + 1] = (remaining % 128u) / 64.0;
    blocks = remaining / 128u;
    for (int k = 2; k < K - 1 && blocks; ++k) {
        if (a[k] != two_m) continue;
        const uint32_t q = std::min(128u, blocks);
        b[k * N + 1] = q == 128u ? two_m : q / 64.0;
        blocks -= q;
    }
    return target;
}

bool ScalingTests::accu_single_cb() const {
    constexpr int M = 72, N = 96;
    DensePair small(dev, M, N, 256), large(dev, M, N, 1280);
    Strided c(dev, M, N, true, 0, 0, 0);
    auto mu = allocate<int32_t>(dev, M);
    auto nu = allocate<int32_t>(dev, N);
    auto priv = allocate<int32_t>(dev, M, MTLResourceStorageModePrivate);
    if (!small.pa || !small.pb || !large.pa || !large.pb || !c.view.buf || !mu || !nu || !priv) return false;
    auto *pc = c.data();
    for (int i = 0; i < M * small.K; ++i) small.pa[i] = 1.0 + (i % 19 - 9) * 0.04;
    for (int i = 0; i < small.K * N; ++i) small.pb[i] = -0.8 + (i % 23 - 11) * 0.03;
    for (int i = 0; i < M * large.K; ++i) large.pa[i] = 0.75 + (i % 17 - 8) * 0.05;
    for (int i = 0; i < large.K * N; ++i) large.pb[i] = -0.5 + (i % 29 - 14) * 0.02;
    std::fill_n(pc, M * N, 0.25);

    auto encode = [&](id<MTLCommandBuffer> cb, const DensePair &d, const View *out, Buffer shifts,
                      ozaki_metal_accu_scale_plan &plan, uint64_t budget = UINT64_MAX) {
        return ozaki_metal_encode_accu_scale_single_cb(scaling, cb, raw, 32, 32, 1, kScaleKBlock,
                                                       d.M, d.N, d.K, d.a, d.b, out, &tbl, shifts, nu, &plan, budget);
    };
    ozaki_metal_accu_scale_plan tight{};
    if (encode([queue commandBuffer], large, nullptr, mu, tight, 1) != OZAKI_METAL_SCALING_FALLBACK)
        return false;
    struct Result { int rc; bool is_u64; uint32_t flag; bool blit = false; };
    auto run = [&](const DensePair &d, const View *out) -> Result {
        ozaki_metal_accu_scale_plan plan{};
        auto cb = [queue commandBuffer];
        if (!cb) return {OZAKI_METAL_SCALING_ERROR, false, 0};
        const auto before = c.snapshot();
        int rc = encode(cb, d, out, mu, plan);
        if (rc != OZAKI_METAL_SCALING_OK) return {rc, false, 0};
        if (!submit(cb, "ACCU single-CB") || !plan.status_flag.contents || !c.unchanged(before))
            return {OZAKI_METAL_SCALING_ERROR, false, 0};
        // The resolver can clear this during replay. Inspect it first.
        uint32_t flag = *static_cast<const uint32_t *>(plan.status_flag.contents);
        Stats stats{};
        rc = ozaki_metal_resolve_accu_shifts_cb(scaling, queue, plan,
            static_cast<int32_t *>(mu.contents), static_cast<int32_t *>(nu.contents), &stats);
        // Only a full replay allocates a staging copy of the coarse matrix.
        return {rc, plan.is_u64, flag, stats.active_bytes > plan.active_bytes};
    };

    for (DensePair *d : {&small, &large}) {
        if (!d->reference(tbl, OZAKI_SCALE_ACCU)) return false;
        // Both dense fixtures are deliberately far from any floor boundary.
        auto result = run(*d, &c.view);
        if (result.rc != OZAKI_METAL_SCALING_OK || result.flag || result.blit ||
            result.is_u64 != (d == &large) || !d->match(mu, nu)) {
            fprintf(stderr, "ACCU K=%d failed (rc=%d is_u64=%d flag=%u)\n",
                    d->K, result.rc, result.is_u64, result.flag);
            return false;
        }
    }

    DensePair boundary(dev, 4, 4, 1024);
    if (!boundary.pa || !boundary.pb) return false;
    for (bool column_only : {false, true}) {
        auto target = ambiguity_inputs(boundary, ozaki_scaling_log2_budget(&tbl), column_only);
        if (!boundary.reference(tbl, OZAKI_SCALE_ACCU)) return false;
        auto result = run(boundary, nullptr);
        bool correct_flag = column_only ? result.flag == 2u : (result.flag & 6u) == 6u;
        const bool expect_blit = !column_only;
        if (result.rc != OZAKI_METAL_SCALING_AMBIGUOUS || !correct_flag || result.is_u64 ||
                result.blit != expect_blit || !boundary.match(mu, nu)) {
            fprintf(stderr, "ACCU %s replay failed (rc=%d flag=%u blit=%d target=%u)\n",
                    column_only ? "column-only" : "full blit", result.rc, result.flag, result.blit, target);
            return false;
        }
    }

    auto run_small = [&] { return run(small, &c.view).rc; };
    auto run_large = [&] { return run(large, &c.view).rc; };
    if (!reject_nonfinite("ACCU A", small.pa[M * small.K - 1], 0x7FF8000000000000ULL, run_small) ||
        !reject_nonfinite("ACCU u64 B", large.pb[N * large.K - 1], 0x7FF0000000000000ULL, run_large) ||
        !reject_nonfinite("ACCU C", pc[M * N - 1], 0xFFF0000000000000ULL, run_small)) return false;

    auto cb = [queue commandBuffer];
    ozaki_metal_accu_scale_plan plan{};
    if (!cb || !expect_status("Private ACCU mu", encode(cb, small, &c.view, priv, plan), OZAKI_METAL_SCALING_ERROR))
        return false;
    if (plan.valid) fprintf(stderr, "Private ACCU mu unexpectedly yielded a valid plan\n");
    return !plan.valid && trim();
}

static bool test_gpu_scaling_strided(id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string &dir) {
    auto scale_lib = compile_shader(dev, dir, "ozaki_scaling.metal");
    auto gemm_lib = Tile{32, 32, 1, "32x32_1SG"}.library(dev, dir);
    if (!scale_lib || !gemm_lib) return false;
    auto raw = make_pso(dev, gemm_lib, "mpp_int8_gemm_raw_block");
    if (!raw) return false;

    std::unique_ptr<ozaki_metal_scaling, decltype(&ozaki_metal_scaling_destroy)> scaling(
        ozaki_metal_scaling_create(dev, scale_lib), ozaki_metal_scaling_destroy);
    if (!scaling) {
        fprintf(stderr, "ozaki_metal_scaling_create failed\n");
        return false;
    }
    ozaki_moduli_table_t tbl{};
    if (ozaki_init_moduli_table(14, &tbl)) return false;
    const double half = 0.5 * ozaki_scaling_log2_budget(&tbl);
    // half - log2(floor_norm) lies on an exact integer boundary.
    ScalingTests tests{dev, queue, raw, scaling.get(), tbl, std::pow(2.0, half - std::floor(half))};
    if (!tests.layouts() || !tests.bounds_and_storage() || !tests.fast_single_cb() || !tests.accu_single_cb())
        return false;
    printf("  [PASS] ozaki_metal_gpu_shifts_strided (FAST & ACCU + single-CB finalize): "
           "%zu layout checks, %zu host-fallback hits, %zu non-finite A/B/C0 checks (0 mismatches)\n",
           tests.layout_checks, tests.host_fallback_hits, tests.nonfinite_checks);
    return true;
}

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

    constexpr Tile tile{kTileM, kTileN, kNsg, "32x32_1SG"};
    auto lib = tile.library(dev, shader_dir);
    if (!lib) return false;
    auto pso_raw = make_pso(dev, lib, "mpp_int8_gemm_raw_block");
    auto pso_raw_a = make_pso(dev, lib, "mpp_int8_gemm_raw_block_aligned");
    auto pso_mod = make_pso(dev, lib, "mpp_int8_gemm_mod_u8");
    auto pso_mod_a = make_pso(dev, lib, "mpp_int8_gemm_mod_u8_aligned");
    auto pso_grd = make_pso(dev, lib, "mpp_int8_gemm_mod_u8_guarded");
    auto pso_grd_a = make_pso(dev, lib, "mpp_int8_gemm_mod_u8_aligned_guarded");
    auto pso_red = make_pso(dev, lib, "reduce_i32_to_mod_u8");
    if (!pso_raw || !pso_raw_a || !pso_mod || !pso_mod_a || !pso_grd || !pso_grd_a || !pso_red) {
        std::fprintf(stderr, "Missing GEMM/reduce PSO in test_gpu_kblock_and_guarded_probe\n");
        return false;
    }

    struct Case { int m; int n; int k; int swizzle; };
    const Case cases[] = {
        {kTileM, kTileN, kBlock, 0},
        {2 * kTileM, 5 * kTileN, 64, 2},
        {kTileM + 3, 4 * kTileN + 5, 65, 2},
        {kTileM + 3, kTileN + 5, kBlock + 1, 2},
        {kTileM, kTileN, kBlock + 1, 0},
        {kTileM, kTileN, 4 * kBlock, 0},
    };

    auto bufM = allocate<uint32_t>(dev, OZAKI_MTL_MAX_MODULI);
    auto bufStatus = allocate<uint32_t>(dev, 1);
    if (!bufM || !bufStatus) return false;
    std::memset(bufM.contents, 0, bufM.length);
    std::copy_n(mods, kBatch, static_cast<uint32_t *>(bufM.contents));

    size_t cases_checked = 0;
    for (const auto &shape : cases) {
        const int M = shape.m, N = shape.n, K = shape.k;
        GemmInputs inputs(dev, tile, M, N, K, kBatch);
        const size_t outputs = (size_t)kBatch * M * N;
        const size_t capacity = outputs + kCanaryCount;
        const int blocks = 1 + (inputs.K_pad - 1) / kBlock;
        const bool aligned = (M == inputs.M_pad && N == inputs.N_pad && blocks == 1);
        auto bufRaw = allocate<int32_t>(dev, capacity);
        auto bufC = allocate<uint8_t>(dev, capacity);
        if (!bufRaw || !bufC) return false;
        auto *pRaw = static_cast<int32_t *>(bufRaw.contents);
        auto *pC = static_cast<uint8_t *>(bufC.contents);
        auto *pStatus = static_cast<uint32_t *>(bufStatus.contents);

        uint64_t rng = 0x2026112700010000ULL ^ (uint64_t)(M * 31 + N * 17 + K * 7);
        if (!inputs.fill([&](int, int i, int k) {
            return i == 0 && k < kBlock - 1 ? -128 : (int)(splitmix64(rng) & 255ULL) - 128;
        })) return false;

        // The first block reaches 2^24. Preserve the low bit from the
        // next block, then test cancellation and a negative dot product.
        if (K > kBlock && M == kTileM && N == kTileN) {
            for (int pl = 0; pl < kBatch; ++pl) {
                for (int row = 0; row < kTileM; ++row) {
                    int8_t *a = inputs.row(pl, row);
                    int8_t *b = inputs.col(pl, row);
                    for (int k = 0; k < K; ++k) {
                        if (pl == 3) { a[k] = -127; b[k] = 127; }
                        else if (k < kBlock) { a[k] = b[k] = -128; }
                        else if (k == kBlock) { a[k] = pl ? 1 + row % 7 : 1; b[k] = 1; }
                        else if (pl == 2) {
                            a[k] = k < 2 * kBlock ? -128 : 127;
                            b[k] = k / kBlock == 2 ? -127 : 127;
                        } else { a[k] = b[k] = 0; }
                    }
                }
            }
        }

        std::vector<std::vector<int32_t>> want_raw(blocks, std::vector<int32_t>(capacity, kRawPoison));
        std::vector<std::vector<uint8_t>> want_rem(blocks, std::vector<uint8_t>(capacity, kRemCanary));
        std::vector<ozaki_mtl_gemm_params_t> params;
        for (int blk = 0; blk < blocks; ++blk) {
            const int start = blk * kBlock;
            const int valid = std::min(kBlock, K - start);
            params.push_back(inputs.block(start, kBlock, shape.swizzle));
            for (int pl = 0; pl < kBatch; ++pl) {
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < N; ++j) {
                        const size_t idx = ((size_t)pl * M + i) * N + j;
                        const int64_t dot = inputs.dot(pl, i, j, start, valid);
                        const int prev = blk ? want_rem[blk - 1][idx] : 0;
                        want_raw[blk][idx] = (int32_t)dot;
                        want_rem[blk][idx] = residue(dot + prev, mods[pl]);
                    }
                }
            }
        }

        auto fill_c = [&](const std::vector<uint8_t> &ref, uint8_t mask) {
            for (size_t i = 0; i < outputs; ++i) pC[i] = ref[i] ^ mask;
            std::memset(pC + outputs, kRemCanary, kCanaryCount);
        };

        // Compare every raw INT32 block before reduction overwrites C.
        fill_c(want_rem.front(), 0xffu);
        for (int blk = 0; blk < blocks; ++blk) {
            std::fill_n(pRaw, capacity, kRawPoison);
            auto raw = [queue commandBuffer];
            if (!inputs.encode(raw, aligned ? pso_raw_a : pso_raw, params[blk], bufRaw)
                    || !submit(raw, "raw block")
                    || std::memcmp(pRaw, want_raw[blk].data(), capacity * sizeof(*pRaw))) {
                fprintf(stderr, "Per-block raw mismatch %dx%dx%d blk=%d\n", M, N, K, blk);
                return false;
            }
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            if (!enc) return false;
            bind_probe(enc, pso_red, {bufRaw, bufC, bufM}, params[blk]);
            [enc dispatchThreads:MTLSizeMake(N, M, kBatch) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            if (!submit(cb, "reduce_i32_to_mod_u8") || std::memcmp(pC, want_rem[blk].data(), capacity)) {
                fprintf(stderr, "Per-block reduce mismatch %dx%dx%d blk=%d\n", M, N, K, blk);
                return false;
            }
        }

        // Successful dispatches update every active output. With a nonzero
        // guard the entire buffer must retain the distinct sentinel.
        struct GuardCase { bool guarded; uint32_t flag; uint8_t mask; };
        constexpr GuardCase guards[] = {
            {false, 0, 0xa5}, {true, 0, 0xc3}, {true, 1, 0x31}, {true, 2, 0x32}, {true, 3, 0x33},
        };
        for (const auto &[guarded, flag, mask] : guards) {
            *pStatus = flag;
            fill_c(want_rem.back(), mask);
            const std::vector<uint8_t> sentinel(pC, pC + capacity);
            Pipeline pso = guarded ? (aligned ? pso_grd_a : pso_grd) : (aligned ? pso_mod_a : pso_mod);
            for (int blk = 0; blk < blocks; ++blk) {
                const auto &want = flag ? sentinel : want_rem[blk];
                auto cb = [queue commandBuffer];
                if (!inputs.encode(cb, pso, params[blk], bufC, bufM, guarded ? bufStatus : nil)
                        || !submit(cb, "fused reduction") || std::memcmp(pC, want.data(), capacity)) {
                    fprintf(stderr, "Fused mismatch %dx%dx%d guarded=%d flag=%u blk=%d\n",
                            M, N, K, guarded, flag, blk);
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
        std::printf("=== Metal Shaders Verification (%s) ===\n",
                    dev.name.UTF8String);

        if (!test_swizzle_bijection_host()) return 1;
        if (!test_gpu_gemm_swizzle(dev, queue, shader_dir)) return 1;
        if (!test_gpu_encode_strided(dev, queue, shader_dir)) return 1;
        if (!test_gpu_scaling_strided(dev, queue, shader_dir)) return 1;
        if (!test_gpu_kblock_and_guarded_probe(dev, queue, shader_dir)) return 1;

        std::printf("ALL shader tests PASSED!\n");
    }
    return 0;
}
