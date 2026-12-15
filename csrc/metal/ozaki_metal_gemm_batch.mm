#include "ozaki_metal_gemm_encode.h"

using namespace ozaki::gemm;

namespace {

// One description for a pointer list, a strided host allocation, or shared
// Metal storage. Offsets are bytes. BLAS strides count elements and may be
// negative. Snapshot all caller pointers before writing any output.
template<class T>
struct BatchMatrices {
    int ld;
    T *const *array = nullptr;
    T *base = nullptr;
    int64_t stride = 0;
    void *raw = nullptr;
    size_t offset = 0;
    id<MTLBuffer> buffer = nil;
    int outer = 0, inner = 0;
    size_t span = 0;
    std::vector<T *> items;
    std::vector<uintptr_t> sorted;

    BatchMatrices(int ld, T *const *array) : ld(ld), array(array) {}
    BatchMatrices(int ld, T *base, int64_t stride) : ld(ld), base(base), stride(stride) {}
    BatchMatrices(int ld, void *raw, size_t offset, int64_t stride)
        : ld(ld), stride(stride), raw(raw), offset(offset) {}

    bool resolve(id<MTLDevice> dev, int count, int rows, int cols) {
        outer = rows;
        inner = cols;
        if (raw) {
            if (!dev || !bridge_mtl_buffer(raw, buffer) ||
                !ozaki::valid_buffer<double>(dev, {buffer, offset, ld}, rows, cols, &span)) return false;
            base = static_cast<T *>(buffer.contents);
        } else if ((!base && !array) || !BlasLayout::span(rows, cols, ld, &span)) {
            return false;
        }

        const uintptr_t origin = reinterpret_cast<uintptr_t>(base);
        const size_t length = buffer.length;
        items.reserve(count);
        for (int i = 0; i < count; ++i) {
            if (array) {
                T *ptr = array[i];
                if (!ptr || span > UINTPTR_MAX - reinterpret_cast<uintptr_t>(ptr)) return false;
                items.push_back(ptr);
            } else {
                const __int128 off = offset + (__int128)i * stride * sizeof(double);
                if (buffer && (off < 0 || off + span > length)) return false;
                const __int128 addr = origin + off;
                if (addr <= 0 || addr + span > UINTPTR_MAX) return false;
                items.push_back(reinterpret_cast<T *>(uintptr_t(addr)));
            }
        }
        return true;
    }

    void index() {
        sorted.reserve(items.size());
        for (auto ptr : items) sorted.push_back(reinterpret_cast<uintptr_t>(ptr));
        std::sort(sorted.begin(), sorted.end());
        // Repeated input slices are legal broadcasts. Never collapse outputs.
        if constexpr (std::is_const_v<T>)
            sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    }

    bool finite(T *ptr) const {
        return ozaki::all_finite_strided(outer, inner, ptr, size_t(ld), 1);
    }
    bool finite() const {
        for (auto addr : sorted) if (!finite(reinterpret_cast<T *>(addr))) return false;
        return true;
    }
    bool broadcast() const { return !array && stride == 0; }

    id<MTLBuffer> direct(id<MTLDevice> dev) const {
        if (array || stride < 0 || !dev) return nil;
        if (buffer) return buffer;
        const __int128 bytes = (__int128)(items.size() - 1) * stride * sizeof(double) + span;
        if (bytes > dev.maxBufferLength) return nil;
        return ozaki_mtl_wrap_nocopy_buffer(dev, base, size_t(bytes));
    }

    void stage(int first, int count, id<MTLBuffer> dst) const {
        auto *ptr = static_cast<double *>(dst.contents);
        for (int i = 0; i < count; ++i)
            ozaki::copy_vectors(items[first + i], ld, ptr + size_t(i) * outer * inner, inner, outer, inner);
    }
};

using ReadBatch = BatchMatrices<const double>;
using WriteBatch = BatchMatrices<double>;

// Sorted bounding intervals prune candidates. A padded gap does not count
// as an overlap. For C against itself, inspect each distinct pair once.
template<class T>
bool output_overlaps(const WriteBatch &c, const BatchMatrices<T> &other) {
    size_t first = 0;
    for (size_t i = 0; i < c.sorted.size(); ++i) {
        const uintptr_t start = c.sorted[i];
        if constexpr (std::is_const_v<T>) {
            while (first < other.sorted.size() && other.sorted[first] + other.span <= start) ++first;
        } else {
            first = i + 1;
        }
        for (size_t j = first; j < other.sorted.size() && other.sorted[j] < start + c.span; ++j) {
            if (BlasLayout::overlaps(reinterpret_cast<const void *>(start), c.outer, c.inner, c.ld, c.span,
                                     reinterpret_cast<const void *>(other.sorted[j]), other.outer,
                                     other.inner, other.ld, other.span)) return true;
        }
    }
    return false;
}

} // namespace

static inline size_t pad_plane_stride_bytes(size_t raw_bytes) {
    size_t s = (raw_bytes + 15u) & ~size_t{15u};
    if ((s & 2047u) == 0u) {
        s += 256u; /* Avoid 14..18-way power-of-2 L1/L2 cache-set aliasing across modulus planes */
    }
    return s;
}

static bool ensure_batched_prod_lib(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev) return false;
    auto &bs = ctx->batched;
    if (bs.lib) return true;

    const ActiveTile &tile = ctx->tile;
    bs.tile_sm = tile.sm;
    bs.tile_sn = tile.sn;
    bs.tile_nsg = tile.nsg;

    std::string src;
    if (!ozaki_mtl::load_source(ctx->shader_dir, "ozaki_batched.metal", src)) {
        return false;
    }
    NSDictionary<NSString *, NSObject *> *macros = @{
        @"OZAKI_TILE_SM": @(bs.tile_sm),
        @"OZAKI_TILE_SN": @(bs.tile_sn),
        @"OZAKI_TILE_NSG": @(bs.tile_nsg)
    };
    id<MTLLibrary> lib = ozaki_mtl::compile(ctx->dev, src, macros);
    if (!lib) return false;

    auto mk = [&](const char *name) -> id<MTLComputePipelineState> {
        return ozaki_mtl::pipeline(ctx->dev, lib, name);
    };
    bs.pso_scale_direct         = mk("batched_prod_scale_direct_u2");
    bs.pso_scale_direct_simd    = mk("batched_prod_scale_direct_simd_u2");
    bs.pso_scale_trans          = mk("batched_prod_scale_trans_u2");
    bs.pso_scale_trans_128      = mk("batched_prod_scale_trans_128_u2");
    bs.pso_check_finite         = mk("batched_prod_check_finite_u2");
    bs.pso_fused_se_direct_simd = mk("batched_prod_fused_se_direct_simd_u2");
    bs.pso_fused_se_trans_128   = mk("batched_prod_fused_se_trans_128_u2");
    bs.pso_fused_se_trans_multi = mk("batched_prod_fused_se_trans_multi_u2");
    bs.pso_encode_direct        = mk("batched_prod_encode_direct");
    bs.pso_encode_trans         = mk("batched_prod_encode_trans_128");
    bs.pso_encode_trans_64      = mk("batched_prod_encode_trans_64");
    bs.pso_gemm_aligned         = mk("batched_prod_gemm_mod_u8_aligned");
    bs.pso_gemm_general         = mk("batched_prod_gemm_mod_u8_general");
    if (bs.tile_sm == 32 && bs.tile_sn == 32 && bs.tile_nsg == 1) {
        bs.pso_gemm_aligned_32 = bs.pso_gemm_aligned;
        bs.pso_gemm_general_32 = bs.pso_gemm_general;
    } else {
        bs.pso_gemm_aligned_32 = mk("batched_prod_gemm_mod_u8_aligned_32x32");
        bs.pso_gemm_general_32 = mk("batched_prod_gemm_mod_u8_general_32x32");
    }
    if (!bs.pso_scale_direct || !bs.pso_scale_direct_simd ||
        !bs.pso_scale_trans || !bs.pso_scale_trans_128 ||
        !bs.pso_check_finite || !bs.pso_fused_se_direct_simd ||
        !bs.pso_fused_se_trans_128 || !bs.pso_fused_se_trans_multi ||
        !bs.pso_encode_direct || !bs.pso_encode_trans ||
        !bs.pso_encode_trans_64 || !bs.pso_gemm_aligned ||
        !bs.pso_gemm_general || !bs.pso_gemm_aligned_32 || !bs.pso_gemm_general_32) {
        return false;
    }
    bs.lib = lib;
    return true;
}

static id<MTLComputePipelineState> get_batched_crt_pso(
    ozaki_metal_ctx_t *ctx, int s_idx, bool fast_vec4) {
    constexpr int kBatchedSlots = ozaki_metal_ctx::BatchedProdState::kBatchedCrtSlots;
    if (!ctx || !ctx->batched.lib || s_idx < 0 || s_idx >= kBatchedSlots) {
        return nil;
    }
    static const char *kVec4Names[kBatchedSlots] = {
        "batched_prod_crt_const_vec4_s8",  "batched_prod_crt_const_vec4_s9",
        "batched_prod_crt_const_vec4_s10", "batched_prod_crt_const_vec4_s11",
        "batched_prod_crt_const_vec4_s12", "batched_prod_crt_const_vec4_s14",
        "batched_prod_crt_const_vec4_s15", "batched_prod_crt_const_vec4_s16",
        "batched_prod_crt_const_vec4_s17", "batched_prod_crt_const_vec4_s18"
    };
    static const char *kEpNames[kBatchedSlots] = {
        "batched_prod_crt_epilogue_s8",  "batched_prod_crt_epilogue_s9",
        "batched_prod_crt_epilogue_s10", "batched_prod_crt_epilogue_s11",
        "batched_prod_crt_epilogue_s12", "batched_prod_crt_epilogue_s14",
        "batched_prod_crt_epilogue_s15", "batched_prod_crt_epilogue_s16",
        "batched_prod_crt_epilogue_s17", "batched_prod_crt_epilogue_s18"
    };
    auto &bs = ctx->batched;
    auto &slot = fast_vec4 ? bs.pso_crt_vec4[s_idx] : bs.pso_crt_ep[s_idx];
    if (!slot) {
        const char *name = fast_vec4 ? kVec4Names[s_idx] : kEpNames[s_idx];
        slot = ozaki_mtl::pipeline(ctx->dev, bs.lib, name);
    }
    return slot;
}

namespace {

using BatchParams = ozaki_batched_prod_params_t;
using BatchState = ozaki_metal_ctx::BatchedProdState;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;

// Concurrent sub-batches write distinct cache lines. A whole-batch precheck
// shares word zero, which is read-only once the precheck barrier completes.
constexpr size_t kStatusStrideBytes = 128;
constexpr size_t kStatusStrideU32 = kStatusStrideBytes / sizeof(uint32_t);

struct BatchWorkspace {
    size_t mu, nu, planes_a, planes_b, residues, status, stage_a, stage_b, stage_c;

    size_t bytes() const {
        size_t total = 0;
        for (size_t n : {mu, nu, planes_a, planes_b, residues, status, stage_a, stage_b, stage_c})
            if (n) total += std::max(n, size_t{256});
        return total;
    }

    bool allocate(id<MTLDevice> dev, BatchState &ws) const {
        return ozaki_mtl_ensure_shared_buf(dev, ws.ws_mu, mu) &&
               ozaki_mtl_ensure_shared_buf(dev, ws.ws_nu, nu) &&
               ozaki_mtl_ensure_shared_buf(dev, ws.ws_a_planes, planes_a) &&
               ozaki_mtl_ensure_shared_buf(dev, ws.ws_b_planes, planes_b) &&
               ozaki_mtl_ensure_shared_buf(dev, ws.ws_c_rem, residues) &&
               ozaki_mtl_ensure_shared_buf(dev, ws.ws_status, status) &&
               (!stage_a || ensure_stage_shared_buf(dev, ws.ws_stage_a, stage_a)) &&
               (!stage_b || ensure_stage_shared_buf(dev, ws.ws_stage_b, stage_b)) &&
               (!stage_c || ensure_stage_shared_buf(dev, ws.ws_stage_c, stage_c));
    }
};

struct BatchPlan {
    int chunk = 0, slice = 0;
    BatchWorkspace workspace{};

    // A chunk shares one set of staged matrices and shifts. Slices reuse
    // the same modular planes. Broadcast operands occupy one full matrix.
    static BatchPlan choose(const ozaki_metal_ctx_t *ctx, int count, int m, int n, int k, int s,
                            size_t a_plane, size_t b_plane, size_t c_plane,
                            size_t a_stage, size_t b_stage, size_t c_stage,
                            bool broadcast_a, bool broadcast_b) {
        const size_t recommended = ctx->dev.recommendedMaxWorkingSetSize;
        const size_t normal = size_t(double(recommended) * 0.40);
        size_t limit = std::min({size_t{4} << 30, normal, size_t(ozaki_mtl_profile_working_set_limit(
            recommended, ctx->resource_profile, normal))});
        bool explicit_limit = false;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (batch_test.workspace_mb > 0) {
            limit = size_t(batch_test.workspace_mb) << 20;
            explicit_limit = true;
        }
#endif
        const size_t mu = size_t(m) * sizeof(int32_t), nu = size_t(n) * sizeof(int32_t);
        auto request = [&](size_t chunk, size_t slice) -> BatchWorkspace {
            return {chunk * mu, chunk * nu, slice * a_plane, slice * b_plane, slice * c_plane,
                    ((chunk + slice - 1) / slice) * kStatusStrideBytes,
                    (broadcast_a ? 1 : chunk) * a_stage, (broadcast_b ? 1 : chunk) * b_stage, chunk * c_stage};
        };
        const size_t max_buf = ctx->dev.maxBufferLength;
        const size_t max_planes = std::max({a_plane, b_plane, c_plane});
        const size_t max_stage = std::max({a_stage, b_stage, c_stage, mu, nu});
        const size_t plane_bytes = a_plane + b_plane + c_plane;
        const size_t plane_cap = std::min({size_t(count), size_t(65535) / s,
                                            max_buf / max_planes, limit / plane_bytes});
        const size_t stage_cap = std::min({size_t(count), size_t(65535), max_buf / max_stage});
        const size_t whole_cap = std::min(plane_cap, stage_cap);
        if (!plane_cap || stage_cap < 2) return {};

        // Apple10 fuses small one-chunk batches. Other shapes overlap CRT
        // and encode using the calibrated 48 MiB cache budget.
        const bool small = m <= 512 && n <= 512 && k <= 512 && size_t(count) <= whole_cap &&
                           request(count, count).bytes() <= limit;
        size_t cache = ctx->supports_apple10 && !small ? size_t{48} << 20 : 0;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (batch_test.cache_mb >= 0) cache = size_t(batch_test.cache_mb) << 20;
#endif
        const size_t slice_cap = cache ? std::min(plane_cap, std::max(size_t{1}, cache / plane_bytes)) : whole_cap;
        size_t cap = !cache || explicit_limit ? whole_cap : stage_cap;
        if (cap < 2) return {};

        // The request is monotone in chunk size. The common case fits on
        // the first attempt. Shrink only if actual allocations exceed budget.
        auto fits = [&](size_t items) { return request(items, std::min(items, slice_cap)).bytes() <= limit; };
        if (!fits(cap)) {
            size_t low = 1;
            while (cap - low > 1) {
                const size_t mid = low + (cap - low) / 2;
                if (fits(mid)) low = mid;
                else cap = mid;
            }
            cap = low;
        }
        if (cap < 2) return {};
        const size_t slice = std::min(cap, slice_cap);
        return {int(cap), int(slice), request(cap, slice)};
    }
};

struct BatchView {
    id<MTLBuffer> buffer;
    size_t base;
    uint32_t ld;
    uint64_t stride; // in elements, zero for broadcast

    size_t offset(int first) const { return base + first * stride * sizeof(double); }
    double *host(int first) const {
        return reinterpret_cast<double *>(static_cast<char *>(buffer.contents) + offset(first));
    }
    uint32_t aligned() const { return !(base % 16 || ld % 2 || stride % 2); }
};

struct BatchInput {
    BatchView view;
    id<MTLBuffer> shifts, planes;
    bool contiguous;
    ozaki_batched_op_desc_t desc;

    BatchInput(BatchView x, id<MTLBuffer> scales, id<MTLBuffer> encoded,
               bool direct, int vectors, int k, int padded, int k_pad, uint32_t plane_stride)
        : view(x), shifts(scales), planes(encoded), contiguous(direct),
          desc{vectors, k, padded, k_pad, x.ld, direct ? x.aligned() : 0u, x.stride, plane_stride, 0} {}

    size_t shift_offset(int first) const { return size_t(first) * desc.vecs * sizeof(int32_t); }

    bool can_fuse(int count) const {
        const int k = desc.k_len;
        if (contiguous) return k <= 2048;
        if (k <= 128) return true;
        const size_t groups = ((size_t(desc.vecs_pad) + 15) / 16) * count;
        if (k <= 256) return groups >= 64;
        return k <= 512 && groups >= 128;
    }

    uint64_t repair(int first, int count, double log2_budget) const {
        const size_t vec_stride = contiguous ? view.ld : 1;
        const size_t elem_stride = contiguous ? 1 : view.ld;
        uint64_t repaired = 0;
        auto *values = static_cast<int32_t *>(shifts.contents);
        for (int i = first; i < first + count; ++i) {
            const double *matrix = view.host(i);
            auto *row = values + size_t(i) * desc.vecs;
            for (int v = 0; v < desc.vecs; ++v) {
                if (row[v] != INT32_MIN) continue;
                row[v] = ozaki_fast_shift_vector(desc.k_len, matrix + v * vec_stride, elem_stride, log2_budget);
                ++repaired;
            }
        }
        return repaired;
    }
};

struct BatchSlice {
    int first; // relative to this chunk, including for a replay
    size_t status;
    BatchParams p;
};

struct Fusion {
    bool a, b;
    bool enabled() const { return a || b; }
};

struct BatchDispatch {
    BatchState &ws;
    Pipeline gemm, crt;
    int sm, sn, nsg;
    bool vec4;
    const ozaki_mtl_crt_epilogue_t &ep;
    const BatchInput &a, &b;
    BatchView c;
    const BatchParams &params;

    BatchSlice slice(int first, int count, size_t status = 0) const {
        BatchSlice part{first, status, params};
        part.p.batch_count = count;
        return part;
    }

    void finite(Encoder e, const BatchView &view, uint32_t rows, uint32_t cols,
                int first, uint32_t count, size_t status) const {
        const ozaki_batched_finite_desc_t d{rows, cols, view.ld, count, view.stride};
        [e setComputePipelineState:ws.pso_check_finite];
        [e setBuffer:view.buffer offset:view.offset(first) atIndex:0];
        [e setBuffer:ws.ws_status offset:status atIndex:1];
        [e setBytes:&d length:sizeof(d) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((cols + 127) / 128, (rows + 3) / 4, count)
          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }

    // Scale alone has no plane binding. Fused and encode-only kernels
    // have identical layouts and take the encoded planes at index two.
    void bind(Encoder e, Pipeline pso, const BatchInput &x, const BatchSlice &part,
              bool with_planes) const {
        [e setComputePipelineState:pso];
        [e setBuffer:x.view.buffer offset:x.view.offset(part.first) atIndex:0];
        [e setBuffer:x.shifts offset:x.shift_offset(part.first) atIndex:1];
        if (with_planes) [e setBuffer:x.planes offset:0 atIndex:2];
        const NSUInteger flag = with_planes ? 3 : 2;
        [e setBuffer:ws.ws_status offset:part.status atIndex:flag];
        [e setBytes:&part.p length:sizeof(part.p) atIndex:flag + 1];
        [e setBytes:&x.desc length:sizeof(x.desc) atIndex:flag + 2];
    }

    void scale(Encoder e, const BatchInput &x, const BatchSlice &part, bool fused) const {
        const int k = part.p.K;
        const int vectors = fused ? x.desc.vecs_pad : x.desc.vecs;
        const int count = part.p.batch_count;
        if (x.contiguous && k <= 2048) {
            bind(e, fused ? ws.pso_fused_se_direct_simd : ws.pso_scale_direct_simd, x, part, fused);
            [e dispatchThreadgroups:MTLSizeMake((vectors + 3) / 4, count, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (x.contiguous) {
            bind(e, ws.pso_scale_direct, x, part, false);
            [e dispatchThreadgroups:MTLSizeMake(vectors, count, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (fused) {
            bind(e, k <= 128 ? ws.pso_fused_se_trans_128 : ws.pso_fused_se_trans_multi, x, part, true);
            [e dispatchThreadgroups:MTLSizeMake(1, (vectors + 15) / 16, count)
              threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else {
            bind(e, k <= 256 ? ws.pso_scale_trans_128 : ws.pso_scale_trans, x, part, false);
            [e dispatchThreadgroups:MTLSizeMake((vectors + 15) / 16, count, 1)
              threadsPerThreadgroup:MTLSizeMake(k <= 256 ? 128 : 256, 1, 1)];
        }
    }

    void encode(Encoder e, const BatchInput &x, const BatchSlice &part) const {
        const NSUInteger k = part.p.K_pad, vectors = x.desc.vecs_pad, count = part.p.batch_count;
        if (x.contiguous) {
            const NSUInteger cols = k / 4;
            const NSUInteger tx = cols >= 32 ? 32 : std::min<NSUInteger>(cols, 16);
            bind(e, ws.pso_encode_direct, x, part, true);
            [e dispatchThreads:MTLSizeMake(cols, vectors, count)
               threadsPerThreadgroup:MTLSizeMake(tx, std::min<NSUInteger>(vectors, tx == 32 ? 4 : 8), 1)];
        } else {
            const NSUInteger width = k <= 64 ? 64 : 128;
            bind(e, k <= 64 ? ws.pso_encode_trans_64 : ws.pso_encode_trans, x, part, true);
            [e dispatchThreadgroups:MTLSizeMake((k + width - 1) / width, (vectors + 15) / 16, count)
              threadsPerThreadgroup:MTLSizeMake(width / 4, 1024 / width, 1)];
        }
    }

    void product(Encoder e, const BatchSlice &part) const {
        const auto &p = part.p;
        [e setComputePipelineState:gemm];
        [e setBuffer:a.planes offset:0 atIndex:0];
        [e setBuffer:b.planes offset:0 atIndex:1];
        [e setBuffer:ws.ws_c_rem offset:0 atIndex:2];
        [e setBuffer:ws.ws_status offset:part.status atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(p.N_pad / sn, p.M_pad / sm, p.batch_count * p.s)
          threadsPerThreadgroup:MTLSizeMake(gemm.threadExecutionWidth * nsg, 1, 1)];
    }

    void reconstruct(Encoder e, const BatchSlice &part) const {
        const auto &p = part.p;
        [e setComputePipelineState:crt];
        [e setBuffer:ws.ws_c_rem offset:0 atIndex:0];
        [e setBuffer:a.shifts offset:a.shift_offset(part.first) atIndex:1];
        [e setBuffer:b.shifts offset:b.shift_offset(part.first) atIndex:2];
        [e setBuffer:c.buffer offset:c.offset(part.first) atIndex:3];
        [e setBuffer:ws.ws_status offset:part.status atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        if (!vec4) [e setBytes:&ep length:sizeof(ep) atIndex:6];
        const int cols = vec4 ? p.N / 4 : p.N;
        const int tx = std::min(cols, 32), ty = std::min(p.M, vec4 && tx < 32 ? 8 : 4);
        [e dispatchThreads:MTLSizeMake(cols, p.M, p.batch_count)
          threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
    }

    // Tail inputs are directly bound. A broadcast was checked at index zero.
    void precheck(Encoder e, int tail) const {
        const auto whole = slice(0, params.batch_count);
        scale(e, a, whole, false);
        scale(e, b, whole, false);
        const int count = params.batch_count;
        if (ep.beta_kind) finite(e, c, params.M, params.N, 0, count, 0);
        if (tail) {
            for (const auto *x : {&a, &b}) {
                if (x->view.stride == 0) continue;
                const auto &d = x->desc;
                finite(e, x->view, x->contiguous ? d.vecs : d.k_len,
                       x->contiguous ? d.k_len : d.vecs, count, tail, 0);
            }
            if (ep.beta_kind) finite(e, c, params.M, params.N, count, tail, 0);
        }
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    // Encode A and B in parallel with the preceding CRT. Only the product
    // reuses the previous residue buffer. A replay already has exact shifts.
    void pipeline(Encoder e, int first, int count, int step, Fusion fuse) const {
        BatchSlice prev{};
        const int end = first + count;
        size_t status = 0;
        for (int i = first; i < end; i += step) {
            const auto part = slice(i, std::min(step, end - i), status);
            if (i != first) reconstruct(e, prev);
            if (fuse.enabled()) {
                scale(e, a, part, fuse.a);
                scale(e, b, part, fuse.b);
                if (ep.beta_kind) finite(e, c, params.M, params.N, i, part.p.batch_count, status);
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                status += kStatusStrideBytes;
            }
            if (!fuse.a || !fuse.b) {
                if (!fuse.a) encode(e, a, part);
                if (!fuse.b) encode(e, b, part);
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            product(e, part);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            prev = part;
        }
        reconstruct(e, prev);
    }
};

struct BatchTiming {
    double total_ms = 0;
    bool valid = true;

    template<class Encode>
    bool submit(id<MTLCommandQueue> queue, Encode encode) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        Encoder enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return false;
        encode(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        const double start = cb.GPUStartTime, end = cb.GPUEndTime;
        if (start > 0 && end > start) total_ms += (end - start) * 1000;
        else valid = false;
        return true;
    }
};

} // namespace

static constexpr int kBatchedFallback = 2;

static int try_run_gpu_batched_dgemm_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const ReadBatch &A, const ReadBatch &B, double beta, const WriteBatch &C,
    const BlasLayout &layout, const ResolvedGemmOptions &ro,
    bool reject_nonfinite_prebatch,
    uint64_t batch_start,
    ozaki_metal_gemm_info_t *out_info) {
    const int batch_count = (int)C.items.size();
    if (batch_count < 2 || M <= 0 || N <= 0 || K <= 0 || alpha == 0.0) {
        return kBatchedFallback;
    }
    if (K > ctx->max_safe_k_block ||
        ro.scale_mode != OZAKI_SCALE_FAST ||
        ro.crt_mode != OZAKI_CRT_LIMB16 ||
        ro.prof_opt.schedule != OZAKI_METAL_FULL_MATRIX ||
        ro.prof_opt.scale_backend != OZAKI_METAL_GPU ||
        ro.prof_opt.encode_backend != OZAKI_METAL_GPU ||
        ro.prof_opt.collect_timeline != OZAKI_METAL_TIMELINE_OFF) {
        return kBatchedFallback;
    }
    const int s = ro.s;
    const int s_idx = const_crt_slot_index(s);
    if (s_idx < 0 || s_idx >= ozaki_metal_ctx::BatchedProdState::kBatchedCrtSlots) {
        return kBatchedFallback;
    }

    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);
    if (ro.requested_backend != OZAKI_BACKEND_METAL) {
        if (!is_auto) return kBatchedFallback;
        if (!std::isfinite(alpha) || !std::isfinite(beta)) return kBatchedFallback;
        if (!ro.auto_metal(ctx->supports_apple10, M, N, K, batch_count)) return kBatchedFallback;
    } else {
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return -1;
        }
    }

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return is_auto ? kBatchedFallback : -1;
    }

    /* ColMajor -> RowMajor bit-identical C^T = B^T * A^T swap */
    const bool swapped = (order == OZAKI_COL_MAJOR);
    const int M_eff = swapped ? N : M;
    const int N_eff = swapped ? M : N;
    const auto &left = swapped ? B : A;
    const auto &right = swapped ? A : B;
    BlasLayout rlayout = layout;
    if (swapped) {
        if (!rlayout.init(OZAKI_ROW_MAJOR, trans_b, trans_a,
                                 M_eff, N_eff, K, left.ld, right.ld, C.ld)) {
            return kBatchedFallback;
        }
    }

    @autoreleasepool {
        if (!ensure_batched_prod_lib(ctx)) return kBatchedFallback;
        auto &bs = ctx->batched;
        const bool use_fast_vec4 = (alpha_dec.kind == 1 && beta == 0.0 && (N_eff & 3) == 0);
        id<MTLComputePipelineState> pso_crt = get_batched_crt_pso(ctx, s_idx, use_fast_vec4);
        if (!pso_crt) return kBatchedFallback;

        bool use_tile_32 = false;
        if (bs.tile_sm == 32 && bs.tile_sn == 32 && bs.tile_nsg == 1) {
            use_tile_32 = true;
        } else if (bs.pso_gemm_aligned_32 && bs.pso_gemm_general_32) {
            if (M_eff < 128 || N_eff < 128) {
                use_tile_32 = true;
            } else if (M_eff <= 256 && N_eff <= 256) {
                const int64_t tiles = (int64_t)((M_eff + 63) / 64) *
                                      ((N_eff + 63) / 64) * batch_count * s;
                use_tile_32 = (M_eff % 64) || (N_eff % 64) || tiles < 160;
            }
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (batch_test.tile) use_tile_32 = batch_test.tile == 32;
#endif
        }
        const int sm = use_tile_32 ? 32 : bs.tile_sm;
        const int sn = use_tile_32 ? 32 : bs.tile_sn;
        const int nsg = use_tile_32 ? 1 : bs.tile_nsg;
        const int m_pad = ozaki_mtl_round_up_i(M_eff, sm);
        const int n_pad = ozaki_mtl_round_up_i(N_eff, sn);
        const int k_pad = ozaki_mtl_round_up_i(K, 32);
        if (m_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
            (int64_t)m_pad * (int64_t)k_pad > INT32_MAX - 512 ||
            (int64_t)n_pad * (int64_t)k_pad > INT32_MAX - 512 ||
            (int64_t)M_eff * (int64_t)N_eff > INT32_MAX - 512) {
            return kBatchedFallback;
        }

        const size_t a_plane_stride = pad_plane_stride_bytes((size_t)m_pad * (size_t)k_pad);
        const size_t b_plane_stride = pad_plane_stride_bytes((size_t)n_pad * (size_t)k_pad);
        const size_t c_plane_stride = pad_plane_stride_bytes((size_t)M_eff * (size_t)N_eff);

        id<MTLBuffer> bufA_nc = left.direct(ctx->dev);
        id<MTLBuffer> bufB_nc = right.direct(ctx->dev);
        id<MTLBuffer> bufC_nc = C.direct(ctx->dev);
        const bool nocopy_a = (bufA_nc != nil);
        const bool nocopy_b = (bufB_nc != nil);
        const bool nocopy_c = (bufC_nc != nil);
        const bool a_broadcast_stage = !nocopy_a && left.broadcast();
        const bool b_broadcast_stage = !nocopy_b && right.broadcast();

        const BatchPlan plan = BatchPlan::choose(
            ctx, batch_count, M_eff, N_eff, K, s,
            s * a_plane_stride, s * b_plane_stride, s * c_plane_stride,
            nocopy_a ? 0 : size_t(M_eff) * K * sizeof(double),
            nocopy_b ? 0 : size_t(N_eff) * K * sizeof(double),
            nocopy_c ? 0 : size_t(M_eff) * N_eff * sizeof(double),
            a_broadcast_stage, b_broadcast_stage);
        if (!plan.chunk) return kBatchedFallback;
        const int chunk_b = plan.chunk, sub_b = plan.slice;
        const bool multi_chunk = (chunk_b < batch_count);
        const bool fused_tail_gpu_precheck = multi_chunk && reject_nonfinite_prebatch &&
                                             nocopy_a && nocopy_b && (beta == 0.0 || nocopy_c) &&
                                             (batch_count - chunk_b) <= 65535;

        /* Pre-write non-finite contract for multi-chunk explicit METAL (or AUTO without CPU fallback):
         * when zero-copy GPU buffers are available, tail chunks [chunk_b..batch_count-1] are checked
         * INSIDE chunk 0's CB before Stage 4 CRT (zero extra CB & zero redundant chunk-0 scan).
         * When staged, validate all items on CPU before chunk 0 touches C. */
        if (multi_chunk && reject_nonfinite_prebatch && !fused_tail_gpu_precheck) {
            for (int b = 0; b < batch_count; ++b) {
                if (!left.finite(left.items[b]) || !right.finite(right.items[b]) ||
                    (beta != 0.0 && !C.finite(C.items[b]))) return -1;
            }
        }

        if (!plan.workspace.allocate(ctx->dev, bs)) return kBatchedFallback;
        ozaki_moduli_table_t tbl;
        if (ozaki_init_moduli_table(s, &tbl) != 0) return kBatchedFallback;
        const double log2_budget = ozaki_scaling_log2_budget(&tbl);
        const double half_budget = 0.5 * log2_budget;
        const int32_t half_int = (int32_t)std::floor(half_budget);
        const float half_frac = (float)(half_budget - (double)half_int);

        const bool use_direct_simd = (K <= 2048);
        const uint32_t direct_terms = use_direct_simd
            ? (((uint32_t)K + 31u) / 32u + 8u)
            : (((uint32_t)K + 255u) / 256u + 8u);
        const uint32_t trans_terms  = ((uint32_t)K + 15u) / 16u + 16u;
        const double gpu_margin_dir = 0x1p-21 * ((double)direct_terms + 16.0);
        const double gpu_margin_trn = 0x1p-21 * ((double)trans_terms + 16.0);
        const double host_margin = 0x1p-46 * (double)K + 0x1p-32;
        const bool allow_gpu = (gpu_margin_dir < 0.25) && (gpu_margin_trn < 0.25);
        float inv_m_dir = 1.0f, inv_p_dir = 1.0f, inv_m_trn = 1.0f, inv_p_trn = 1.0f;
        if (allow_gpu) {
            inv_m_dir = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 - gpu_margin_dir)), INFINITY), INFINITY);
            inv_p_dir = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 + gpu_margin_dir)), 0.0f), 0.0f);
            inv_m_trn = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 - gpu_margin_trn)), INFINITY), INFINITY);
            inv_p_trn = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 + gpu_margin_trn)), 0.0f), 0.0f);
        }
        const double max_ns_d = 4.0 * (double)K;
        float max_ns_f = (float)max_ns_d;
        if ((double)max_ns_f > max_ns_d) max_ns_f = std::nextafterf(max_ns_f, 0.0f);
        const float fp32_margin = (float)(host_margin + 0x1p-20);

        const bool aligned_gemm = (M_eff == m_pad && N_eff == n_pad);
        id<MTLComputePipelineState> pso_gemm = use_tile_32
            ? (aligned_gemm ? bs.pso_gemm_aligned_32 : bs.pso_gemm_general_32)
            : (aligned_gemm ? bs.pso_gemm_aligned : bs.pso_gemm_general);
        const int swiz = ro.has_explicit_swizzle
            ? ro.tile_swizzle_log2
            : ((ctx->supports_apple10 && (n_pad / sn > 4) && (m_pad / sm >= 4)) ? 2 : 0);

        ozaki_mtl_crt_epilogue_t ep = {};
        ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, (uint32_t)(nocopy_c ? C.ld : N_eff), 1u, ep);

        const uint32_t a_ld_eff = nocopy_a ? (uint32_t)left.ld : (uint32_t)rlayout.a_phys_inner;
        const uint32_t b_ld_eff = nocopy_b ? (uint32_t)right.ld : (uint32_t)rlayout.b_phys_inner;
        const uint32_t c_ld_eff = nocopy_c ? (uint32_t)C.ld : (uint32_t)N_eff;
        const uint64_t a_bs_eff = nocopy_a ? (uint64_t)left.stride
            : (a_broadcast_stage ? 0ULL : (uint64_t)rlayout.a_phys_outer * (uint64_t)rlayout.a_phys_inner);
        const uint64_t b_bs_eff = nocopy_b ? (uint64_t)right.stride
            : (b_broadcast_stage ? 0ULL : (uint64_t)rlayout.b_phys_outer * (uint64_t)rlayout.b_phys_inner);
        const uint64_t c_bs_eff = nocopy_c ? (uint64_t)C.stride : (uint64_t)M_eff * (uint64_t)N_eff;

        bool any_metal = false, any_fell_back_nf = false;
        BatchTiming timing;
        uint64_t host_vectors = 0;
        auto *status = static_cast<uint32_t *>(bs.ws_status.contents);
        auto error = [&](int rc) {
            ctx->last_gemm_pso_name.clear();
            return rc;
        };

        for (int b0 = 0; b0 < batch_count; ) {
            const int count = std::min(chunk_b, batch_count - b0);
            if (!nocopy_a && (!a_broadcast_stage || !b0))
                left.stage(b0, a_broadcast_stage ? 1 : count, bs.ws_stage_a);
            if (!nocopy_b && (!b_broadcast_stage || !b0))
                right.stage(b0, b_broadcast_stage ? 1 : count, bs.ws_stage_b);
            if (!nocopy_c && beta != 0.0)
                C.stage(b0, count, bs.ws_stage_c);

            auto view = [b0](id<MTLBuffer> direct, id<MTLBuffer> staged, size_t offset,
                             uint32_t ld, uint64_t stride) -> BatchView {
                return {direct ? direct : staged, direct ? offset + b0 * stride * sizeof(double) : 0, ld, stride};
            };
            const BatchInput a{
                view(bufA_nc, bs.ws_stage_a, (nocopy_a ? left.offset : 0), a_ld_eff, a_bs_eff),
                bs.ws_mu, bs.ws_a_planes, rlayout.a_k_contig, M_eff, K, m_pad, k_pad, uint32_t(a_plane_stride)};
            const BatchInput b{
                view(bufB_nc, bs.ws_stage_b, (nocopy_b ? right.offset : 0), b_ld_eff, b_bs_eff),
                bs.ws_nu, bs.ws_b_planes, rlayout.b_k_contig, N_eff, K, n_pad, k_pad, uint32_t(b_plane_stride)};
            const auto c = view(bufC_nc, bs.ws_stage_c, (nocopy_c ? C.offset : 0), c_ld_eff, c_bs_eff);
            const BatchParams params{
                M_eff, N_eff, K, m_pad, n_pad, k_pad, count, s, swiz,
                a_ld_eff, b_ld_eff, c_ld_eff, a_bs_eff, b_bs_eff, c_bs_eff, c.aligned(),
                half_int, half_frac, inv_m_dir, inv_p_dir, inv_m_trn, inv_p_trn,
                fp32_margin, max_ns_f, allow_gpu ? 1u : 0u,
                uint32_t(a_plane_stride), uint32_t(b_plane_stride), uint32_t(c_plane_stride), 0
            };
            const BatchDispatch run{bs, pso_gemm, pso_crt, sm, sn, nsg, use_fast_vec4, ep, a, b, c, params};

            // With strict pre-write rejection, fusion requires one slice for the entire batch.
            const int slices = (count + sub_b - 1) / sub_b;
            const int step = (count + slices - 1) / slices;
            Fusion fuse{};
            if (!reject_nonfinite_prebatch || (slices == 1 && !multi_chunk))
                fuse = {a.can_fuse(step), b.can_fuse(step)};
            memset(status, 0, size_t(slices) * kStatusStrideBytes);
            if (!timing.submit(ctx->queue, [&](Encoder e) {
                if (!fuse.enabled())
                    run.precheck(e, b0 == 0 && fused_tail_gpu_precheck ? batch_count - count : 0);
                run.pipeline(e, 0, count, step, fuse);
            })) return error(-3);

            // Fused slices can recover independently. Otherwise a single
            // status word protects the entire chunk, including staged C.
            const int span = fuse.enabled() ? step : count;
            for (int first = 0; first < count; first += span) {
                const int n = std::min(span, count - first);
                const uint32_t flag = status[(first / span) * kStatusStrideU32];
                if (flag & 1u) {
                    if (!is_auto || !ro.available(ro.cpu_fallback_backend)) return error(-1);
                    any_fell_back_nf = true;
                    for (int i = b0 + first; i < b0 + first + n; ++i) {
                        const int rc = ro.call_cpu(ro.cpu_fallback_backend, order, trans_a, trans_b,
                            M, N, K, alpha, A.items[i], A.ld, B.items[i], B.ld, beta, C.items[i], C.ld);
                        if (rc) return error(rc);
                    }
                    continue;
                }
                if (flag & 2u) {
                    host_vectors += a.repair(first, n, log2_budget);
                    host_vectors += b.repair(first, n, log2_budget);
                    status[0] = 0; // Replay uses word zero. Later slice flags must survive.
                    if (!timing.submit(ctx->queue, [&](Encoder e) {
                        run.pipeline(e, first, n, step, {});
                    })) return error(-3);
                }
                any_metal = true;
                if (!nocopy_c) {
                    for (int i = first; i < first + n; ++i)
                        ozaki::copy_vectors(c.host(i), N_eff, C.items[b0 + i], C.ld, M_eff, N_eff);
                }
            }
            b0 += count;
        }

        if (any_metal) {
            ctx->last_gemm_pso_name = aligned_gemm
                ? "batched_prod_gemm_mod_u8_aligned" : "batched_prod_gemm_mod_u8_general";
        } else {
            ctx->last_gemm_pso_name.clear();
        }

        if (out_info) {
            ozaki_metal_gemm_info_t agg = {};
            agg.profile.native_total_ms = (double)(ozaki_mtl_now_ns() - batch_start) * 1e-6;
            agg.profile.workspace_bytes = plan.workspace.bytes();
            agg.profile.workspace_reserved_bytes = reserved_workspace(ctx);
            agg.fell_back_nonfinite = any_fell_back_nf ? 1 : 0;
            agg.packed_a = (swapped ? !nocopy_b : !nocopy_a) ? 1 : 0;
            agg.packed_b = (swapped ? !nocopy_a : !nocopy_b) ? 1 : 0;
            agg.packed_c = (!nocopy_c) ? 1 : 0;
            if (any_metal) {
                agg.profile.fast_host_vectors = uint32_t(std::min<uint64_t>(host_vectors, UINT32_MAX));
                agg.profile.gpu_timestamps_available = timing.valid ? 1 : 0;
                agg.profile.gemm_gpu_ms = timing.valid ? timing.total_ms : 0.0;
                agg.profile.gemm_gpu_sum_ms = agg.profile.gemm_gpu_ms;
                agg.profile.effective_k_block = ctx->max_safe_k_block;
                agg.profile.k_block_count = 1;
                agg.profile.actual_scale_backend = OZAKI_METAL_GPU;
                agg.profile.actual_encode_backend = OZAKI_METAL_GPU;
                agg.profile.actual_crt_backend = OZAKI_METAL_GPU;
                agg.profile.actual_crt_mode = OZAKI_CRT_LIMB16;
                agg.profile.panel_rows = M;
                agg.profile.panel_count = 1 + (batch_count - 1) / chunk_b;
                agg.profile.slot_count = 1;
                agg.profile.tile_m = sm;
                agg.profile.tile_n = sn;
                agg.profile.tile_simdgroups = nsg;
                agg.actual_backend = OZAKI_BACKEND_METAL;
                agg.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
                agg.actual_s = s;
            } else {
                agg.actual_backend = ro.cpu_fallback_backend;
                agg.precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
                agg.actual_s = 0;
            }
            copy_gemm_info_preserve_events(out_info, agg);
        }
        return 0;
    }
}

static int run_batch(
    ozaki_metal_ctx_t *ctx, ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K, double alpha, ReadBatch A, ReadBatch B, double beta, WriteBatch C,
    int batch_count, const ozaki_metal_gemm_options_t *options, ozaki_metal_gemm_info_t *out_info) {
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    init_gemm_info(out_info);
    if (!ctx || batch_count < 0) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!layout.init(order, trans_a, trans_b, M, N, K, A.ld, B.ld, C.ld) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx);

    if (!ro.available(ro.requested_backend)) return -1;
    if (batch_count == 0 || M == 0 || N == 0) {
        ctx->last_gemm_pso_name.clear();
        if (out_info) {
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    const bool ab_active = alpha != 0.0 && K > 0;
    uint64_t batch_start;
    try {
        if (!C.resolve(ctx->dev, batch_count, layout.c_phys_outer, layout.c_phys_inner) ||
            (ab_active && (!A.resolve(ctx->dev, batch_count, layout.a_phys_outer, layout.a_phys_inner) ||
                           !B.resolve(ctx->dev, batch_count, layout.b_phys_outer, layout.b_phys_inner)))) return -1;

        batch_start = ozaki_mtl_now_ns();
        ctx->last_gemm_pso_name.clear();
        C.index();
        if (output_overlaps(C, C)) return -1;
        if (ab_active) {
            A.index();
            B.index();
            if (output_overlaps(C, A) || output_overlaps(C, B)) return -1;
        }
    } catch (const std::bad_alloc &) {
        return -2;
    }

    // For rejecting backends, validate all active slices before the first
    // write. The batched GPU path performs its own equivalent preflight.
    const bool reject_nonfinite_prebatch =
        (batch_count > 1) &&
        (ro.requested_backend == OZAKI_BACKEND_METAL ||
         (ro.requested_backend == OZAKI_BACKEND_AUTO &&
          !ro.available(ro.cpu_fallback_backend)));

    if (ab_active) {
        int rc = try_run_gpu_batched_dgemm_locked(ctx, order, trans_a, trans_b, M, N, K,
            alpha, A, B, beta, C, layout, ro, reject_nonfinite_prebatch, batch_start, out_info);
        if (rc != kBatchedFallback) return rc;
    }
    if (reject_nonfinite_prebatch &&
        (!std::isfinite(alpha) || !std::isfinite(beta) ||
         (ab_active && (!A.finite() || !B.finite())) || (beta != 0.0 && !C.finite()))) return -1;

    ozaki_metal_stage_event_t *caller_events = out_info ? out_info->profile.events : nullptr;
    const size_t caller_cap = out_info ? out_info->profile.event_capacity : 0;
    size_t event_total = 0;

    ozaki_metal_gemm_info_t agg = {};
    agg.profile.actual_scale_backend = -1;
    agg.profile.actual_encode_backend = -1;
    agg.profile.actual_crt_backend = -1;
    agg.profile.actual_crt_mode = -1;
    bool any_metal = false;
    bool all_gpu_ts = true;
    bool all_gpu_comp = true;
    int last_backend = OZAKI_BACKEND_CPU_NEON;
    int last_prec = OZAKI_PRECISION_NONE;
    int last_s = 0;

    for (int b = 0; b < batch_count; ++b) {
        const uint64_t item_start = ozaki_mtl_now_ns();
        ozaki_metal_gemm_info_t item = {};
        const size_t avail = (caller_events && event_total < caller_cap) ? (caller_cap - event_total) : 0;
        item.profile.events = (avail > 0) ? (caller_events + event_total) : nullptr;
        item.profile.event_capacity = avail;

        const int rc = run_dgemm_blas_single_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, ab_active ? A.items[(size_t)b] : nullptr, A.ld,
            ab_active ? B.items[(size_t)b] : nullptr, B.ld,
            beta, C.items[(size_t)b], C.ld,
            layout, ro, nullptr, true, out_info ? &item : nullptr);
        if (rc != 0) {
            return rc;
        }

        if (out_info) {
            const double item_off_ms = (double)(item_start - batch_start) * 1e-6;
            const size_t written = std::min(item.profile.event_count, avail);
            for (size_t e = 0; e < written; ++e) {
                caller_events[event_total + e].start_ms += item_off_ms;
                caller_events[event_total + e].end_ms += item_off_ms;
            }
            event_total += item.profile.event_count;

            agg.fell_back_nonfinite |= item.fell_back_nonfinite;
            agg.packed_a |= item.packed_a;
            agg.packed_b |= item.packed_b;
            agg.packed_c |= item.packed_c;
            last_backend = item.actual_backend;
            last_prec = item.precision_semantics;

            if (item.actual_backend == OZAKI_BACKEND_METAL) {
                any_metal = true;
                last_s = item.actual_s;
                agg.profile.gemm_gpu_ms += item.profile.gemm_gpu_ms;
                agg.profile.gemm_gpu_sum_ms += item.profile.gemm_gpu_sum_ms;
                agg.profile.gemm_wall_ms += item.profile.gemm_wall_ms;
                all_gpu_ts &= (item.profile.gpu_timestamps_available != 0);
                all_gpu_comp &= (item.profile.gpu_timeline_comparable != 0);
                agg.profile.stage_counters_available = item.profile.stage_counters_available;
                agg.profile.effective_k_block = item.profile.effective_k_block;
                agg.profile.k_block_count = item.profile.k_block_count;
                agg.profile.actual_scale_backend = item.profile.actual_scale_backend;
                agg.profile.actual_encode_backend = item.profile.actual_encode_backend;
                agg.profile.actual_crt_backend = item.profile.actual_crt_backend;
                agg.profile.actual_crt_mode = item.profile.actual_crt_mode;
                agg.profile.panel_rows = item.profile.panel_rows;
                agg.profile.panel_count += item.profile.panel_count;
                agg.profile.slot_count = item.profile.slot_count;
                agg.profile.tile_m = item.profile.tile_m;
                agg.profile.tile_n = item.profile.tile_n;
                agg.profile.tile_simdgroups = item.profile.tile_simdgroups;
                if (item.profile.workspace_bytes > agg.profile.workspace_bytes) {
                    agg.profile.workspace_bytes = item.profile.workspace_bytes;
                }
                if (item.profile.b_read_bytes_estimate > UINT64_MAX - agg.profile.b_read_bytes_estimate) {
                    agg.profile.b_read_bytes_estimate = UINT64_MAX;
                } else {
                    agg.profile.b_read_bytes_estimate += item.profile.b_read_bytes_estimate;
                }
                if (item.profile.fast_host_vectors > UINT32_MAX - agg.profile.fast_host_vectors) {
                    agg.profile.fast_host_vectors = UINT32_MAX;
                } else {
                    agg.profile.fast_host_vectors += item.profile.fast_host_vectors;
                }
            }
        }
    }

    if (out_info) {
        agg.profile.event_count = event_total;
        agg.profile.native_total_ms = (double)(ozaki_mtl_now_ns() - batch_start) * 1e-6;
        agg.profile.workspace_reserved_bytes = reserved_workspace(ctx);
        if (any_metal) {
            agg.profile.gpu_timestamps_available = all_gpu_ts ? 1 : 0;
            agg.profile.gpu_timeline_comparable = all_gpu_comp ? 1 : 0;
            if (!all_gpu_ts) {
                agg.profile.gemm_gpu_ms = 0.0;
                agg.profile.gemm_gpu_sum_ms = 0.0;
            }
            agg.actual_backend = OZAKI_BACKEND_METAL;
            agg.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            agg.actual_s = last_s;
        } else {
            agg.actual_backend = last_backend;
            agg.precision_semantics = last_prec;
            agg.actual_s = 0;
        }
        copy_gemm_info_preserve_events(out_info, agg);
    }
    return 0;
}

int ozaki_metal_dgemm_strided_batched(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda, int64_t stride_a,
    const double *B, int ldb, int64_t stride_b,
    double beta, double *C, int ldc, int64_t stride_c,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    return run_batch(ctx, order, trans_a, trans_b, M, N, K, alpha,
                     {lda, A, stride_a}, {ldb, B, stride_b}, beta, {ldc, C, stride_c},
                     batch_count, options, out_info);
}

int ozaki_metal_dgemm_batch(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *const *A_array, int lda,
    const double *const *B_array, int ldb,
    double beta, double *const *C_array, int ldc,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    return run_batch(ctx, order, trans_a, trans_b, M, N, K, alpha,
                     {lda, A_array}, {ldb, B_array}, beta, {ldc, C_array},
                     batch_count, options, out_info);
}

int ozaki_metal_dgemm_strided_batched_mtl_buffers(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha,
    void *mtl_buf_a, size_t off_a, int lda, int64_t stride_a,
    void *mtl_buf_b, size_t off_b, int ldb, int64_t stride_b,
    double beta,
    void *mtl_buf_c, size_t off_c, int ldc, int64_t stride_c,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    @autoreleasepool {
        return run_batch(ctx, order, trans_a, trans_b, M, N, K, alpha,
                         {lda, mtl_buf_a, off_a, stride_a}, {ldb, mtl_buf_b, off_b, stride_b},
                         beta, {ldc, mtl_buf_c, off_c, stride_c}, batch_count, options, out_info);
    }
}
