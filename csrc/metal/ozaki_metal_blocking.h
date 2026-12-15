#ifndef OZAKI_METAL_BLOCKING_H
#define OZAKI_METAL_BLOCKING_H

#include "ozaki_metal.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_shared.h"
#include "../ozaki_scaling.h"
#include <cerrno>

namespace __attribute__((visibility("hidden"))) ozaki {

struct BlockShape { int bm, bn, bk; };

// At a row turn keep the same column, and at every output tile keep the last
// K endpoint. Consecutive products can reuse one encoded A or B plane.
struct BlockOrder {
    bool by_column;
    int outer, inner;

    BlockOrder(int m, int n, int k) : by_column(k == 1 && m >= n),
        outer(by_column ? n : m), inner(by_column ? m : n) {}

    struct Position { int i, j; bool reverse_k; };
    Position at(int row, int step, int index) const {
        const int col = (row & 1) ? inner - 1 - step : step;
        return {by_column ? col : row, by_column ? row : col, (index & 1) != 0};
    }
};

inline int block_size_override(const char *key) {
    const char *raw = getenv(key);
    if (!raw || raw[0] < '0' || raw[0] > '9') return 0;
    errno = 0;
    char *end = nullptr;
    const long val = strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val < 64 || val > 16384 || (val % 64) != 0) {
        return 0;
    }
    return (int)val;
}

inline int large_3d_blocking_dim_threshold(ozaki_resource_profile_t profile) {
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) return 2048;
    if (profile == OZAKI_RESOURCE_PROFILE_BALANCED) return 4096;
    return 8192;
}

inline int balanced_tile_size(int dim, int b_max, int align) {
    if (dim <= b_max) return dim;
    const int min_div = std::max(align, b_max / 2);
    for (int cand = (b_max / align) * align; cand >= min_div; cand -= align) {
        if ((dim % cand) == 0) return cand;
    }
    const int tiles = 1 + (dim - 1) / b_max;
    const int raw = 1 + (dim - 1) / tiles;
    const int aligned = ozaki_mtl_round_up_i(raw, align);
    return std::min(b_max, aligned);
}

inline bool budget_add_buf(
    uint64_t &total, size_t max_buf_len, size_t elem, std::initializer_list<int> dims) {
    size_t sz = 0;
    if (!ozaki_mtl_checked_size(max_buf_len, elem, dims, sz)) return false;
    const uint64_t req = std::max<uint64_t>((uint64_t)sz, 256ULL);
    if (req > max_buf_len || total > UINT64_MAX - req) return false;
    total += req;
    return true;
}

inline uint64_t plane_budget(uint64_t recommended, ozaki_resource_profile_t profile) {
    return ozaki_mtl_profile_working_set_limit(
        recommended, profile, recommended ? recommended / 4 * 3 : UINT64_MAX);
}

// 2M keeps B resident while replacing panels of A and C. Reserve packing
// and scale buffers first. Only the performance heuristic allows a last tile.
inline int z2m_panel_rows(int m, int n, int k, int batch, int tm, int tn,
                          size_t max_buffer, uint64_t recommended, ozaki_resource_profile_t profile,
                          uint64_t fixed = 0) {
    if (m <= 0 || tm <= 0 || tn <= 0) return m;
    const int np = ozaki_mtl_round_up_i(n, tn), kp = ozaki_mtl_round_up_i(k, 32);
    const uint64_t budget = plane_budget(recommended, profile);
    auto fits = [&](int rows) {
        const int mp = ozaki_mtl_round_up_i(rows, tm);
        uint64_t bytes = fixed;
        return mp > 0 && int64_t(mp) * kp <= INT32_MAX &&
               budget_add_buf(bytes, max_buffer, 1, {batch, mp, kp}) &&
               budget_add_buf(bytes, max_buffer, 1, {batch, np, kp}) &&
               budget_add_buf(bytes, max_buffer, 1, {batch, rows, n}) &&
               bytes <= budget;
    };
    if (fits(m)) return m;
    int rows = ozaki_mtl_round_up_i(std::max(2048, tm * 8), tm);
    while (rows > tm && !fits(rows))
        rows = std::max(tm, ozaki_mtl_round_up_i(rows / 2, tm));
    rows = std::min(m, rows);
    return profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE || fits(rows) ? rows : 0;
}

inline bool add_encoded_plane(uint64_t &bytes, size_t limit, int s, int rows, int padded, int kp) {
    return budget_add_buf(bytes, limit, 1, {s, padded, kp}) &&
           budget_add_buf(bytes, limit, sizeof(int32_t), {rows});
}

// 4M must pick B's layout before deinterleaving reveals which products are
// zero. Budget for all four, including T and one concurrent DGEMM remainder.
inline bool z4m_preencode_fits(int m, int n, int s, int mp, int np, int kp,
                               bool prepared, uint64_t outer, size_t limit, uint64_t budget) {
    if (mp <= 0 || np <= 0 || kp <= 0 || int64_t(std::max(mp, np)) * kp > INT32_MAX)
        return false;
    for (int part = 0; part < 2; ++part) {
        if (!add_encoded_plane(outer, limit, s, m, mp, kp) ||
            (!prepared && !add_encoded_plane(outer, limit, s, n, np, kp))) return false;
    }
    return budget_add_buf(outer, limit, sizeof(double), {m, n}) &&
           budget_add_buf(outer, limit, 1, {s, m, n}) &&
           budget_add_buf(outer, limit, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}) &&
           outer <= budget;
}

// Keep the same candidate order for both scalar types. Each estimator
// accounts for its own scaling passes, encoded planes and input copies.
template<class Fits>
bool budgeted_blocks(int m, int n, int k, BlockShape &out, Fits fits) {
    constexpr int sizes[] = {
        8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 32
    };
    int previous = 0;
    for (int cap : sizes) {
        const int size = std::min(std::max({m, n, k}), cap);
        if (size == previous) continue;
        previous = size;
        BlockShape b{std::min(m, cap), std::min(n, cap), std::min(k, cap)};
        if (fits(b.bm, b.bn, b.bk)) {
            out = b;
            return true;
        }
    }
    return false;
}

inline bool choose_blocks(int m, int n, int k, int batch, int override_size,
                          ozaki_resource_profile_t profile, bool apple10,
                          uint64_t recommended, uint64_t max_buffer,
                          ozaki_scale_mode_t scale, bool gpu_partials, BlockShape &out) {
    const int limit = override_size ? override_size : large_3d_blocking_dim_threshold(profile);
    if (m <= limit && n <= limit && k <= limit) return false;
    if (override_size) {
        out = {std::min(m, limit), std::min(n, limit), std::min(k, limit)};
        return true;
    }
    int edge = 4096;
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) edge = 2048;
    else if (profile != OZAKI_RESOURCE_PROFILE_BALANCED && apple10 &&
             recommended >= (16ULL << 30)) edge = 8192;

    // Global ACCU scratch is live while A, B and the modular output coexist.
    uint64_t cap = recommended ? recommended / 4 : (4ULL << 30);
    if (scale == OZAKI_SCALE_ACCU) {
        __uint128_t scratch = ozaki_compute_shifts_workspace_bytes(m, n, k, scale);
        if (gpu_partials) scratch += (__uint128_t)m * n * sizeof(int32_t);
        cap = scratch >= cap ? 0 : cap - (uint64_t)scratch;
    }
    cap = std::min<uint64_t>(cap, max_buffer ? max_buffer / 2 : (4ULL << 30));
    while (edge > 1024) {
        const uint64_t plane = (uint64_t)batch * edge * edge;
        if (3 * plane <= cap && plane <= max_buffer / 2) break;
        edge -= 128;
    }
    const int align = edge >= 2048 ? 1024 : 128;
    out = {balanced_tile_size(m, edge, align), balanced_tile_size(n, edge, align),
           balanced_tile_size(k, edge, align)};
    return true;
}

struct BudgetedPrewrappedNoCopy {
    bool active = false;
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b = nil;
    id<MTLBuffer> buf_c = nil;

    void reset() noexcept {
        @autoreleasepool {
            buf_a = nil;
            buf_b = nil;
            buf_c = nil;
        }
        active = false;
    }

    ~BudgetedPrewrappedNoCopy() { reset(); }
};

} // namespace ozaki

#endif
