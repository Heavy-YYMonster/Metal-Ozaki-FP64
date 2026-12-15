#ifndef OZAKI_METAL_GEMM_INTERNAL_H
#define OZAKI_METAL_GEMM_INTERNAL_H

#include "ozaki_metal_blocking.h"
#include "ozaki_metal_layout.h"
#include "ozaki_metal_state.h"
#include "ozaki_metal_transfer.h"
#include <atomic>
#include <cmath>

struct ozaki_metal_prepared_b {
    ozaki_metal_ctx_t *ctx = nullptr;
    ozaki_order_t order = OZAKI_ROW_MAJOR;
    ozaki_transpose_t trans_b = OZAKI_NO_TRANS;
    int K = 0;
    int N = 0;
    int s = 0;
    int tile_m = 0;
    int tile_n = 0;
    int tile_nsg = 0;
    int n_pad = 0;
    int k_pad = 0;
    int b_phys_outer = 0;
    int b_phys_inner = 0;
    bool b_k_contig = false;
    ozaki_moduli_table_t table = {};
    id<MTLBuffer> buf_B_mod = nil;
    id<MTLBuffer> buf_nu = nil;
    std::vector<double> b_f64_tight;
};

namespace __attribute__((visibility("hidden"))) ozaki {
namespace gemm {

inline bool all_finite(const double *ptr, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

inline void trim_large_standard_workspace_locked(ozaki_metal_ctx_t *ctx, size_t limit) {
    if (ctx->async_in_flight) return;
    visit_standard_workspace(ctx, [limit](id<MTLBuffer> __strong &buffer) {
        if (buffer.length >= limit) buffer = nil;
    });
    ozaki_metal_scaling_trim_oversize(ctx->scaling, limit);
    for (auto *scratch : {&ctx->cpu_scale_sum_scratch, &ctx->cpu_scale_max_scratch}) {
        if (scratch->capacity() >= limit / sizeof(double)) std::vector<double>().swap(*scratch);
    }
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
inline void test_record_live_real_workspace(ozaki_metal_ctx_t *ctx, uint64_t bytes) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    ctx->test_live_real_ws_bytes = bytes;
    const uint64_t sum = ctx->test_live_real_ws_bytes + ctx->test_live_z_ws_bytes;
    if (sum > ctx->test_peak_combined_ws_bytes) ctx->test_peak_combined_ws_bytes = sum;
}
#endif

/* Declare after the context lock. GPU helpers drain their submissions before
 * returning, so this guard releases the now-idle slots even on early returns. */
class StandardWorkspaceIdleGuard {
public:
    explicit StandardWorkspaceIdleGuard(ozaki_metal_ctx_t *ctx, bool force_trim_all = false)
        : ctx_(ctx), force_trim_all_(force_trim_all) {}

    ~StandardWorkspaceIdleGuard() {
        if (force_trim_all_) {
            @autoreleasepool {
                trim_large_standard_workspace_locked(ctx_, 0);
            }
#ifdef OZAKI_ENABLE_TEST_HOOKS
            test_record_live_real_workspace(ctx_, reserved_workspace(ctx_));
#endif
            return;
        }
        if (ctx_->resource_profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) return;
        trim_large_standard_workspace_locked(ctx_,
            (size_t)ozaki_mtl_profile_idle_plane_limit(ctx_->resource_profile));
    }

private:
    ozaki_metal_ctx_t *ctx_;
    bool force_trim_all_;
};

struct PanelSlice {
    int index;
    int slot;
    int row_begin;
    int rows;
    int rows_pad;
};

struct GemmExecution {
    int schedule, panel_rows;
    int scale_backend, encode_backend;
    int k_block_size, collect_timeline;
};

struct GemmShape {
    int m;
    int n;
    int k;
    int batch;
    int tile_m;
    int tile_n;
    int tile_nsg;
    int n_pad;
    int k_pad;
    int k_block;
    int panel_rows;
    int panel_rows_pad;
    int panel_count;
    int slot_count;
    ActiveTile tile;

    PanelSlice panel(int index) const {
        const int row = index * panel_rows;
        const int rows = std::min(panel_rows, m - row);
        return {index, index % slot_count, row, rows, ozaki_mtl_round_up_i(rows, tile_m)};
    }

    ozaki_mtl_gemm_params_t params(const PanelSlice &p) const {
        return {p.rows, n, p.rows_pad, n_pad, k_pad, 0, 0, 0};
    }
};

inline constexpr uint32_t kStdModuli24[24] = {
    256u, 255u, 253u, 251u, 247u, 239u, 233u, 229u,
    227u, 223u, 217u, 211u, 199u, 197u, 193u, 191u,
    181u, 179u, 173u, 167u, 163u, 157u, 151u, 149u
};

inline int const_crt_slot_index(int s) {
    if (s >= 8 && s <= 12) return s - 8;         /* 0..4:  s=8..12 (Ozaki-II IR) */
    if (s >= 14 && s <= 24) return (s - 14) + 5; /* 5..15: s=14..24 (HPL/FP64/high-s) */
    return -1;
}

template<class T>
inline uint32_t standard_moduli_tag(int s, const T *moduli) {
    if (!moduli || const_crt_slot_index(s) < 0) return 0;
    return std::equal(moduli, moduli + s, kStdModuli24) ? static_cast<uint32_t>(s) : 0;
}

inline bool is_std_const_crt_limbs(int s, int limbs) {
    return const_crt_slot_index(s) >= 0 && limbs == (s + 1) / 2;
}

/* Internal K-chunk descriptor matching ozaki_mtl_encode_kchunk_params_t in ozaki_encode.metal. */
struct ozaki_mtl_encode_kchunk_params_t {
    int32_t  rows;
    int32_t  cols;
    int32_t  rows_pad;
    int32_t  cols_pad;
    int32_t  s;
    uint32_t std_mod_tag;
    uint32_t vec_stride;
    uint32_t elem_stride;
    uint32_t k_offset;
    uint32_t k_chunk_len;
};
static_assert(sizeof(ozaki_mtl_encode_kchunk_params_t) == 40,
              "ozaki_mtl_encode_kchunk_params_t size mismatch");

inline constexpr int kMetalBlasNonFinite = 1;

using BlasLayout = ozaki::GemmLayout<double>;

struct ResolvedGemmOptions : ozaki::GemmDispatch<double> {
    int s;
    GemmExecution prof_opt;
};

/* Pre-bound buffer pointers for zero-copy internal Metal buffer calls.
 * When non-nil, the GPU path uses the buffers directly with zero staging. */
struct PreboundMetalViews {
    id<MTLBuffer> buf_a;
    size_t offset_a;
    id<MTLBuffer> buf_b;
    size_t offset_b;
    id<MTLBuffer> buf_c;
    size_t offset_c;
};

bool init_shape(const ozaki_metal_ctx_t *ctx, int M, int N, int K, int batch,
                       const GemmExecution &opt, GemmShape &g);
void init_gemm_info(ozaki_metal_gemm_info_t *info);
void apply_resource_gemm_schedule(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, ResolvedGemmOptions &options);
bool resolve_gemm_options(
    const ozaki_metal_gemm_options_t *options, ResolvedGemmOptions &out);
inline uint64_t workspace_limit(const ozaki_metal_ctx_t *ctx) {
    if (ctx->resource_profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) return UINT64_MAX;
    return ozaki_mtl_profile_working_set_limit(ctx->dev.recommendedMaxWorkingSetSize,
                                               ctx->resource_profile, UINT64_MAX);
}

bool standard_workspace_fits(
    const ozaki_metal_ctx_t *ctx, const BlasLayout &layout, const GemmShape &g,
    double beta, const ResolvedGemmOptions &ro, bool prepared,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    bool allow_gpu_scale, uint64_t limit);
bool choose_budgeted_3d_block_config(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    const ResolvedGemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t ws_budget_bytes,
    ozaki::BlockShape &out_cfg);
bool choose_large_3d_block_config(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    const OzakiMetalL21Encoding *l21_encoding,
    ozaki::BlockShape &out_cfg);
id<MTLBuffer> wrap_nocopy_for_budget(
    id<MTLDevice> dev, const void *ptr, size_t bytes);
id<MTLBuffer> ensure_stage_shared_buf(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t bytes);
bool alloc_stage_shared_buf(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t elem_bytes,
    std::initializer_list<int> dims, uint64_t &requested);
int run_metal_blas_3d_blocked_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, size_t a_span_bytes,
    const double *B_host, size_t b_span_bytes,
    double beta, double *C_host, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    const ozaki::BlockShape &cfg,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t ws_budget_bytes = UINT64_MAX,
    const ozaki::BudgetedPrewrappedNoCopy *prewrapped = nullptr);
int run_metal_blas_gpu_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, int lda, size_t a_span_bytes,
    const double *B_host, int ldb, size_t b_span_bytes,
    double beta, double *C_host, int ldc, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding = nullptr,
    bool l21_is_b = false,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr,
    uint64_t ws_budget_bytes = UINT64_MAX,
    const ozaki_metal_prepared_b_t *pb = nullptr);
int run_dgemm_blas_single_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const BlasLayout &layout,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    bool skip_overlap_check,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding = nullptr,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr,
    uint64_t ws_budget_bytes = UINT64_MAX);
bool bridge_mtl_buffer(void *raw, id<MTLBuffer> __strong &out_buf);

inline void copy_gemm_info_preserve_events(
    ozaki_metal_gemm_info_t *dst, const ozaki_metal_gemm_info_t &src) {
    if (!dst) return;
    ozaki_metal_stage_event_t *events = dst->profile.events;
    const size_t capacity = dst->profile.event_capacity;
    *dst = src;
    dst->profile.events = events;
    dst->profile.event_capacity = capacity;
}

inline bool will_trigger_large_3d_blocking_dims(const ozaki_metal_ctx_t *ctx, int M, int N, int K) {
    const int env_block = ozaki::block_size_override("OZAKI_METAL_LARGE_BLOCK_DIM");
    if (env_block > 0) {
        return M > env_block || N > env_block || K > env_block;
    }
    const int threshold = ozaki::large_3d_blocking_dim_threshold(ozaki_metal_resource_profile(ctx));
    return M > threshold || N > threshold || K > threshold;
}

inline bool validate_buf_view(
    const ozaki_metal_ctx_t *ctx, const ozaki_metal_buf_view &v,
    int phys_outer, int phys_inner, size_t &out_span_bytes, void *&out_host_ptr) {
    return ozaki::valid_buffer<double>(ctx->dev, v, phys_outer, phys_inner, &out_span_bytes, &out_host_ptr);
}

} // namespace gemm
} // namespace ozaki

#endif
