#include "ozaki_metal_fastmm_plan.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_zgemm_encode.h"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <strings.h>

namespace ozaki_fastmm_host {
namespace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t GiB = 1ULL << 30;

uint64_t positive_setting(const char *name) {
    const char *raw = getenv(name);
    if (!raw || !*raw) return 0;
    char *end = nullptr;
    errno = 0;
    const auto value = strtoll(raw, &end, 10);
    return errno || *end || value <= 0 ? 0 : uint64_t(value);
}

int block_alignment(int tm, int tn) {
    return std::max(128, 2 * std::max(tm, tn));
}

ozaki_fastmm_algo_t resolve(ozaki_fastmm_algo_t requested, Shape d, int odd,
                            bool complex, const Limits &l) {
    if (requested != OZAKI_FASTMM_ALGO_AUTO) return requested;
    if (const char *env = getenv("OZAKI_FASTMM_ALGO")) {
        if (!strcasecmp(env, "winograd") || !strcasecmp(env, "wino") || !strcmp(env, "7"))
            return OZAKI_FASTMM_ALGO_WINOGRAD;
        if (!strcasecmp(env, "smirnov") || !strcmp(env, "40"))
            return OZAKI_FASTMM_ALGO_SMIRNOV;
    }
    const int n = std::min({d.m, d.n, d.k});
    // Choose by physical memory. Test the selected footprint against the
    // profile afterwards, so balanced and performance agree when both fit.
    const bool large_real = !complex && n >= 14336 && l.safe_k >= 8192 &&
                            l.recommended >= 48 * GiB && l.max_buffer >= 4 * GiB;
    if (odd == 0 || (l.apple10 && (large_real || (n >= 4096 && n < 10240))))
        return OZAKI_FASTMM_ALGO_WINOGRAD;
    return OZAKI_FASTMM_ALGO_SMIRNOV;
}

Shape subblocks(Shape d, int rows, int cols, const Limits &l) {
    auto part = [](int n, int parts, int align) {
        const int sub = ozaki_mtl_round_up_i(1 + (n - 1) / parts, align);
        return sub <= INT_MAX / parts ? sub : 0;
    };
    return {part(d.m, rows, l.tm), part(d.n, cols, l.tn), part(d.k, rows, 32)};
}

bool geometry(FastMMPlan &p, Shape d, const Limits &l) {
    p.tile = d;
    const int r = p.winograd() ? 2 : 3;
    const int c = p.winograd() ? 2 : 6;
    p.sub = subblocks(d, r, c, l);
    p.padded = {r * p.sub.m, c * p.sub.n, r * p.sub.k};
    // Keep every signed shader index and each padded plane representable
    // before multiplying by a batch count. Larger jobs can use outer tiles.
    const Shape a = p.padded;
    return a.m && a.n && a.k && int64_t(a.m) * a.k <= INT32_MAX &&
           int64_t(a.n) * a.k <= INT32_MAX && p.p_stride() <= INT32_MAX;
}

int slices_for(uint64_t target, uint64_t each, int count) {
    return int(std::clamp<uint64_t>(target / each, 1, count));
}

void banks(FastMMPlan &p, int products) {
    p.bytes[U0] = p.wave * p.group * p.u_stride();
    p.bytes[V0] = p.wave * p.group * p.v_stride();
    p.bytes[P0] = (p.fused_crt ? p.planes : p.wave) * products * p.p_stride();
    if (p.dual) {
        p.bytes[U1] = p.bytes[U0];
        p.bytes[V1] = p.bytes[V0];
        if (!p.fused_crt) p.bytes[P1] = p.bytes[P0];
    }
}

void winograd(FastMMPlan &p, const Limits &l, int sliced_limit) {
    const uint64_t uv = 7 * (p.u_stride() + p.v_stride());
    const uint64_t each = uv + 7 * p.p_stride();
    const auto q_limit = std::min({4200 * MiB, l.max_buffer, l.recommended / 3});
    p.group = 7;
    p.fused_crt = 7 * p.planes * p.p_stride() <= q_limit;
    p.wave = slices_for(260 * MiB, each, p.planes);
    if (p.sliced) p.wave = std::min(p.wave, sliced_limit);
    p.dual = p.planes > p.wave &&
             (p.fused_crt ? 2 * p.wave * uv <= std::min(1600 * MiB, l.recommended / 4)
                          : 2 * p.wave * each <= 700 * MiB);
    banks(p, 7);
}

void smirnov(FastMMPlan &p, int odd, bool complex, const Limits &l, bool lean) {
    if (!odd) return;
    const uint64_t uv = p.u_stride() + p.v_stride();
    const uint64_t products = 40 * p.p_stride();
    // Keep the Apple10 U/V and product banks disjoint. A sliced command
    // uses four products per group but retains the same two-bank decision.
    p.group = (p.sliced || lean) ? 4 : 8;
    p.dual = !lean && l.apple10 && odd > 1 &&
             2 * (8 * uv + products) <= std::min(2400 * MiB, l.recommended / 4);
    const uint64_t each = (p.dual ? 2 : 1) * (p.group * uv + products);
    p.wave = lean ? 1 : slices_for(64 * MiB, each, odd);
    if (p.sliced) p.wave = std::min(p.wave, complex ? 2 : 1);
    banks(p, 40);

    // The even residue cannot use division by eight. Reuse the odd-slice
    // buffers for a single Winograd product sequence when the quadrants fit.
    const Shape d = p.tile;
    if (lean || complex || std::min({d.m, d.n, d.k}) < 512) return;
    const auto e = subblocks(d, 2, 2, l);
    if (!e.m || !e.n || !e.k || 2 * e.m > p.padded.m ||
        2 * e.n > p.padded.n || 2 * e.k > p.padded.k) return;
    p.even = e;
    const uint64_t s = uint64_t(e.m) * e.k;
    const uint64_t t = uint64_t(e.n) * e.k;
    const uint64_t tmp = uint64_t(e.m) * e.n;
    if (p.dual) {
        p.bytes[U0] = p.bytes[U1] = std::max(p.bytes[U0], s);
        p.bytes[V0] = std::max(p.bytes[V0], t);
        const auto both = 2 * (p.bytes[U0] + p.bytes[V0]) +
                          p.bytes[P1] + std::max(p.bytes[P0], tmp);
        p.single_t = both >= 300 * MiB;
        if (!p.single_t) p.bytes[V1] = p.bytes[V0];
    } else {
        p.single_t = true;
        p.even_s1_offset = s; // 32-aligned dimensions guarantee 256-byte alignment.
        p.bytes[U0] = std::max(p.bytes[U0], 2 * s);
        p.bytes[V0] = std::max(p.bytes[V0], t);
    }
    p.bytes[P0] = std::max(p.bytes[P0], tmp);
    if (e.k > l.safe_k) p.bytes[EvenAccum] = tmp;
}

bool fits(FastMMPlan &p, Shape full, bool complex, const Limits &l, bool scan) {
    const uint64_t limit = l.budget();
    if (limit < l.counters) return false;
    const uint64_t available = limit - l.counters;
    const auto d = p.tile;
    const uint64_t elem = complex ? sizeof(ozaki_complex64_t) : sizeof(double);
    auto &b = p.bytes;
    if (l.stage_a) b[StageA] = elem * d.m * d.k;
    if (l.stage_b) b[StageB] = elem * d.k * d.n;
    if (l.stage_c) b[StageC] = elem * d.m * d.n;
    b[Mu] = sizeof(int32_t) * full.m;
    b[Nu] = sizeof(int32_t) * full.n;
    b[Moduli] = sizeof(uint32_t) * (complex ? p.planes : OZAKI_MTL_MAX_MODULI);
    const int repeat = p.planes - int(!complex && !p.winograd());
    b[Repeated] = sizeof(uint32_t) * repeat * p.group;
    if (complex) b[ZModuli] = sizeof(ozaki_mtl_z2m_moduli_buf_t);
    const uint64_t layers = p.stream ? (complex ? 0 : p.wave) : p.planes;
    b[AMod] = layers * p.padded.m * p.padded.k;
    b[BMod] = layers * p.padded.n * p.padded.k;
    if (!p.fused_crt) b[Rem] = uint64_t(p.planes) * d.m * d.n;
    if (scan) {
        uint32_t length, chunks, terms;
        ozaki_zgemm_host::z_choose_col_chunks(full.k, length, chunks, terms);
        b[Status] = 4 * sizeof(uint32_t);
        b[ScanA] = full.m * sizeof(ozaki_mtl_z2m_scale_stats_t);
        b[ScanB] = full.n * sizeof(ozaki_mtl_z2m_scale_stats_t);
        b[Partials] = full.n * sizeof(ozaki_mtl_z2m_col_partial_t) * chunks;
    }
    for (size_t i = 0; i < b.size(); ++i) {
        if (!b[i]) continue;
        b[i] = std::max<uint64_t>(b[i], 256);
        if (b[i] > l.max_buffer || b[i] > available - p.total) return false;
        p.total += b[i];
        if (i >= U0) p.scratch += b[i];
    }
    return true;
}

} // namespace

void FastMMPlan::shrink_to(Shape d, const Limits &l) {
    // A tail tile never needs more storage than the selected outer tile.
    // Keep all buffer reservations and wave counts fixed across K.
    geometry(*this, d, l);
}

uint64_t Limits::budget() const {
    const uint64_t limit = cap ? cap : UINT64_MAX;
    if (recommended && profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE)
        return std::min(limit, (recommended / 100) * 85 + (recommended % 100) * 85 / 100);
    return ozaki_mtl_profile_working_set_limit(recommended, profile, limit);
}

Limits limits_for(const ozaki_metal_ctx_t *ctx, const Runtime &rt, uint64_t counters,
                  bool stage_a, bool stage_b, bool stage_c) {
    const auto cap = std::min(positive_setting("OZAKI_FASTMM_MEM_CAP_MB"), UINT64_MAX / MiB);
    const int block = int(std::min<uint64_t>(32768, positive_setting("OZAKI_FASTMM_BLOCK_DIM")));
    return {std::max(32, rt.tile_m), std::max(32, rt.tile_n),
            std::max(32, rt.max_safe_k_block / 32 * 32), rt.supports_apple10 != 0,
            ozaki_metal_resource_profile(ctx), rt.dev.recommendedMaxWorkingSetSize,
            rt.dev.maxBufferLength, cap * MiB,
            ozaki_mtl_round_up_i(block, block_alignment(rt.tile_m, rt.tile_n)),
            counters, stage_a, stage_b, stage_c};
}

FastMMPlan select_plan(ozaki_fastmm_algo_t requested, Shape dims, int s, bool complex,
                       const Limits &l) {
    FastMMPlan result;
    if (std::min({dims.m, dims.n, dims.k}) <= 0 || s <= 0 ||
        s > (complex ? OZAKI_Z2M_MAX_MODULI : OZAKI_MAX_MODULI) ||
        l.tm <= 0 || l.tn <= 0 || l.tm > INT_MAX / 2 || l.tn > INT_MAX / 2 ||
        requested < OZAKI_FASTMM_ALGO_AUTO || requested > OZAKI_FASTMM_ALGO_SMIRNOV)
        return result;
    const int planes = complex ? 2 * s : s;
    const int odd = planes - int(!complex);
    const int override = ozaki_metal_panel_tiled_override();
    const int largest = std::max({dims.m, dims.n, dims.k});
    const bool sliced = override >= 0 ? override != 0 :
        l.profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE && largest >= 8192;
    const bool can_stream = requested != OZAKI_FASTMM_ALGO_SMIRNOV;
    auto accept = [&](FastMMPlan candidate, Execution kind, bool scan) {
        if (!fits(candidate, dims, complex, l, scan)) return false;
        candidate.kind = kind;
        result = candidate;
        return true;
    };
    auto streamed = [&](int block) {
        const bool tiled = block > 0;
        if (tiled && (block >= largest || block % block_alignment(l.tm, l.tn))) return false;
        const Shape d = tiled ? Shape{std::min(dims.m, block), std::min(dims.n, block),
                                       std::min(dims.k, block)} : dims;
        FastMMPlan base;
        base.algo = OZAKI_FASTMM_ALGO_WINOGRAD;
        if (!geometry(base, d, l)) return false;
        base.stream = true;
        base.planes = planes;
        base.group = 7;
        base.sliced = sliced;
        const int max_moduli = sliced ? 1 : std::min(s, complex ? 3 : 4);
        const auto kind = tiled ? Execution::Blocked : Execution::Full;
        // Streaming retains C residues across K blocks for one final CRT.
        // Prefer GPU scanning even when that requires a smaller wave.
        const bool gpu_scan = complex && (!tiled || (!l.stage_a && !l.stage_b));
        for (int scan = gpu_scan; scan >= 0; --scan) {
            for (int n = max_moduli; n >= 1; --n) {
                for (bool dual : {true, false}) {
                    FastMMPlan p = base;
                    p.wave = complex ? 2 * n : n;
                    if (dual && p.wave == planes) continue;
                    p.dual = dual;
                    banks(p, 7);
                    if (dual && !tiled && (p.bytes[U0] + p.bytes[V0] > 1600 * MiB ||
                                            p.bytes[P0] > 512 * MiB)) continue;
                    if (accept(p, kind, scan != 0)) return true;
                }
            }
        }
        return false;
    };

    if (can_stream && l.block > 0 && streamed(l.block)) return result;
    FastMMPlan p;
    p.algo = resolve(requested, dims, odd, complex, l);
    p.planes = planes;
    p.sliced = sliced;
    if (geometry(p, dims, l)) {
        const auto base = p;
        if (p.winograd()) winograd(p, l, complex ? 2 : 1);
        else smirnov(p, odd, complex, l, false);
        if ((complex && accept(p, Execution::Full, true)) ||
            accept(p, Execution::Full, false)) return result;
        if (!can_stream) {
            p = base;
            smirnov(p, odd, complex, l, true);
            if ((complex && accept(p, Execution::Full, true)) ||
                accept(p, Execution::Full, false)) return result;
        }
    }
    if (can_stream) {
        if (streamed(0)) return result;
        for (int dim : {8192, 6144, 4096, 2048, 1024, 512, 256}) {
            if (dim < 1024 && !l.cap) break;
            if (dim != l.block && streamed(dim)) return result;
        }
    }
    if (requested == OZAKI_FASTMM_ALGO_AUTO) result.kind = Execution::DelegateStandard;
    return result;
}

} // namespace ozaki_fastmm_host
