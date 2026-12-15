#ifndef OZAKI_ENABLE_TEST_HOOKS
#error "GEMM hooks require the test runtime"
#endif
#include "ozaki_metal_gemm_internal.h"
#include "oracle/ozaki_oracle.h"
#include "ozaki_metal_common.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

extern "C" int ozaki_test_dgemm_arena_sync(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    ozaki::gemm::init_gemm_info(out_info);
    if (!ctx || !arena_ptr || arena_bytes == 0) return -1;
    @autoreleasepool {
        id<MTLBuffer> arena_buf = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, arena_ptr, arena_bytes);
        if (!arena_buf) return -1;
        const ozaki_metal_buf_view A = {arena_buf, a_byte_offset, lda};
        const ozaki_metal_buf_view B = {arena_buf, b_byte_offset, ldb};
        const ozaki_metal_buf_view C = {arena_buf, c_byte_offset, ldc};
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx, order, trans_a, trans_b, M, N, K, alpha, A, B, beta, C, options, out_info);
    }
}

extern "C" int ozaki_test_dgemm_arena_submit(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job) {
    if (!out_job) return -1;
    *out_job = nullptr;
    if (!ctx || !arena_ptr || arena_bytes == 0) return -1;
    @autoreleasepool {
        id<MTLBuffer> arena_buf = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, arena_ptr, arena_bytes);
        if (!arena_buf) return -1;
        const ozaki_metal_buf_view A = {arena_buf, a_byte_offset, lda};
        const ozaki_metal_buf_view B = {arena_buf, b_byte_offset, ldb};
        const ozaki_metal_buf_view C = {arena_buf, c_byte_offset, ldc};
        return ozaki_metal_async_gemm_submit(
            ctx, order, trans_a, trans_b, M, N, K, alpha, A, B, beta, C, options, out_job);
    }
}

thread_local BatchTestLimits batch_test{0, 0, -1};

extern "C" void ozaki_test_batch_limits(int tile, int workspace_mb, int cache_mb) {
    batch_test = {tile, workspace_mb, cache_mb};
}

static std::atomic<int> g_test_fail_blocked_cb_countdown{0};

extern "C" void ozaki_metal_set_fail_blocked_cb_after_for_test(int n) {
    g_test_fail_blocked_cb_countdown.store(n, std::memory_order_release);
}

bool test_should_fail_blocked_cb(void) {
    int cur = g_test_fail_blocked_cb_countdown.load(std::memory_order_acquire);
    while (cur > 0) {
        if (g_test_fail_blocked_cb_countdown.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel)) {
            return cur == 1;
        }
    }
    return false;
}

/* 0 = disabled; 1 = fail this and all subsequent staging buffer allocations;
 * k > 1 = allow (k - 1) staging allocations, then fail from the k-th onward. */
static std::atomic<int> g_test_fail_stage_alloc_countdown{0};

extern "C" void ozaki_metal_set_fail_stage_alloc_after_for_test(int n) {
    g_test_fail_stage_alloc_countdown.store(n < 0 ? 0 : n, std::memory_order_release);
}

bool test_should_fail_stage_alloc(void) {
    int cur = g_test_fail_stage_alloc_countdown.load(std::memory_order_acquire);
    while (cur > 1) {
        if (g_test_fail_stage_alloc_countdown.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel)) {
            return false;
        }
    }
    return cur == 1;
}

static std::atomic<int> g_test_fail_nocopy_wrap{0};

extern "C" void ozaki_metal_set_fail_nocopy_wrap_for_test(int fail) {
    g_test_fail_nocopy_wrap.store(fail ? 1 : 0, std::memory_order_release);
}

bool test_should_fail_nocopy_wrap(void) {
    return g_test_fail_nocopy_wrap.load(std::memory_order_acquire) != 0;
}

extern "C" uint64_t ozaki_metal_standard_workspace_bytes_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return 0;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return reserved_workspace(ctx);
}

extern "C" void ozaki_metal_record_live_z_workspace_for_test(
    ozaki_metal_ctx_t *ctx, uint64_t bytes) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    ctx->test_live_z_ws_bytes = bytes;
    const uint64_t sum = ctx->test_live_real_ws_bytes + ctx->test_live_z_ws_bytes;
    if (sum > ctx->test_peak_combined_ws_bytes) ctx->test_peak_combined_ws_bytes = sum;
}

extern "C" void ozaki_metal_reset_live_workspace_peak_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    ctx->test_live_real_ws_bytes = 0;
    ctx->test_live_z_ws_bytes = 0;
    ctx->test_peak_combined_ws_bytes = 0;
}

extern "C" void ozaki_metal_live_workspace_snapshot_for_test(
    ozaki_metal_ctx_t *ctx,
    uint64_t *out_real_bytes,
    uint64_t *out_z_bytes,
    uint64_t *out_peak_combined_bytes) {
    if (!ctx) {
        if (out_real_bytes) *out_real_bytes = 0;
        if (out_z_bytes) *out_z_bytes = 0;
        if (out_peak_combined_bytes) *out_peak_combined_bytes = 0;
        return;
    }
    std::lock_guard<std::mutex> lk(ctx->test_live_ws_mutex);
    if (out_real_bytes) *out_real_bytes = ctx->test_live_real_ws_bytes;
    if (out_z_bytes) *out_z_bytes = ctx->test_live_z_ws_bytes;
    if (out_peak_combined_bytes) *out_peak_combined_bytes = ctx->test_peak_combined_ws_bytes;
}

int ozaki_metal_dgemm_crt_finiteness_for_test(
    ozaki_metal_ctx_t *ctx, int overflow, int *out_nonfinite, double *out_value) {
    const double lhs = overflow ? 0x1p1023 : 2.0;
    const double rhs = overflow ? 1.0 : 3.0;
    const double c0 = overflow ? 0x1p1023 : 1.0;
    const double cells[] = {lhs, rhs, rhs, rhs, rhs, c0, c0, c0, c0};
    id<MTLBuffer> storage = [ctx->dev newBufferWithBytes:cells
        length:sizeof(cells) options:MTLResourceStorageModeShared];
    if (!storage) return -2;

    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    opts.backend = OZAKI_BACKEND_METAL;
    opts.s = 16;

    bool nonfinite = false;
    const size_t c_offset = 5 * sizeof(double);
    const int rc = ozaki_metal_dgemm_blas_buffers_sync(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 1, 4, 1,
        1.0, {storage, 0, 1}, {storage, sizeof(double), 4},
        1.0, {storage, c_offset, 4}, &opts, nullptr, true, &nonfinite);
    *out_nonfinite = nonfinite;
    *out_value = static_cast<double *>(storage.contents)[5];
    return rc;
}

void *ozaki_metal_alloc_buffer_for_test(
    ozaki_metal_ctx_t *ctx, size_t bytes, int is_private, void **out_contents) {
    if (out_contents) *out_contents = nullptr;
    if (!ctx || !ctx->dev || bytes == 0 || bytes > ctx->dev.maxBufferLength) return nullptr;
    @autoreleasepool {
        const MTLResourceOptions opts = is_private
            ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [ctx->dev newBufferWithLength:bytes options:opts];
        if (!buf) return nullptr;
        if (out_contents && !is_private) {
            *out_contents = buf.contents;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void ozaki_metal_release_buffer_for_test(void *mtl_buf) {
    if (!mtl_buf) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (id<MTLBuffer>)CFBridgingRelease(mtl_buf);
        (void)buf;
    }
}

namespace {

using Context = ozaki_metal_ctx_t *;
using Options = ozaki_metal_gemm_options_t;
using Buffer = id<MTLBuffer>;

int failed(const char *name, int code) {
    std::fprintf(stderr, "GEMM buffer check failed: %s (%d)\n", name, code);
    return code;
}

Options options(int s) {
    Options opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.s = s;
    return opt;
}

Options fast_options(int s) {
    auto opt = options(s);
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    return opt;
}

struct Matrix {
    size_t bytes, offset;
    Buffer buf;
    double *data;

    Matrix(Context ctx, size_t count, size_t offset = 0)
        : bytes(count * sizeof(double)), offset(offset),
          buf([ctx->dev newBufferWithLength:offset + bytes options:MTLResourceStorageModeShared]),
          data(static_cast<double *>(buf.contents)) {
        if (data) data += offset / sizeof(double);
    }

    explicit operator bool() const { return data != nullptr; }
    double &operator[](size_t i) { return data[i]; }
    ozaki_metal_buf_view view(int ld) const { return {buf, offset, ld}; }
    bool same(const Matrix &other) const {
        return bytes == other.bytes && !memcmp(data, other.data, bytes);
    }

    template<class Value>
    void fill_columns(int rows, int cols, int ld, Value value) {
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r)
                data[c * ld + r] = r < rows ? value(r, c) : NAN;
    }
};

int check_crt(Context ctx) {
    std::lock_guard<std::mutex> lock(ctx->mutex);
    for (int i = 0; i < ozaki_metal_ctx::kConstCrtSlots; ++i) {
        const bool high = i >= ozaki_metal_ctx::kLowSConstCrtSlots;
        for (int k = 0; k < static_cast<int>(CrtKernel::Count); ++k) {
            const auto kernel = static_cast<CrtKernel>(k);
            if (!high && kernel == CrtKernel::Vec2) continue;
            if (!ctx->crt(kernel, i, false) || !ctx->crt(kernel, i, true)) return -260 - 10 * i - k;
        }
        if (high != (ctx->lib_crt_high_s != nil)) return -259;
    }
    return 0;
}

struct Encoded {
    Buffer mod = nil, shifts = nil;
    int padded = 0, k = 0;
};

// The same bytes represent A and B^T in row-major GEMM and A and B
// in the later column-major asynchronous check.
struct GemmBuffers {
    static constexpr int m = 68, n = 132, k = 72;
    Context ctx;
    Matrix a{ctx, m * k}, bt{ctx, n * k}, c{ctx, m * n}, ref{ctx, m * n};
    Encoded left, right;

    explicit GemmBuffers(Context context) : ctx(context) {}

    int encode(bool is_b, int s, uint32_t *host = nullptr) {
        Encoded &e = is_b ? right : left;
        return ozaki_metal_encode_operand_buf(ctx, is_b ? n : m, k, (is_b ? bt : a).view(k),
            s, OZAKI_SCALE_FAST, is_b, &e.mod, &e.shifts, &e.padded, &e.k, host);
    }

    int product(const Options &opt, const Encoded &b, double alpha, double beta) {
        return ozaki_metal_dgemm_preencoded_sync(ctx, m, n, k, left.padded, b.padded, b.k, opt.s,
            alpha, left.mod, left.shifts, b.mod, b.shifts, beta, c.view(n), &opt, nullptr);
    }

    int reuse() {
        if (!a || !bt || !c || !ref) return -3;
        for (int i = 0; i < m * k; ++i) a[i] = std::sin(i * 7 + 3) * 0.75;
        for (int i = 0; i < n * k; ++i) bt[i] = std::cos(i * 11 + 5) * 0.75;
        int index = 0;
        for (int s : {8, 9, 10, 11, 12, 14, 15, 16, 17, 18}) {
            uint32_t host = 0;
            if (encode(false, s, &host)) return -10 - index;
            if (encode(true, s, &host)) return -20 - index;
            if (left.k != right.k) return -30 - index;
            const auto opt = fast_options(s);
            auto compare = [&](double alpha, double beta, int error) {
                if (product(opt, right, alpha, beta)) return error;
                if (ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                        m, n, k, alpha, a.view(k), bt.view(k), beta, ref.view(n), &opt, nullptr))
                    return error - 10;
                return c.same(ref) ? 0 : error - 20;
            };
            memset(c.data, 0xA5, c.bytes);
            memset(ref.data, 0x5A, ref.bytes);
            if (int rc = compare(1, 0, -40 - index)) return rc;
            for (int i = 0; i < m * n; ++i) c[i] = ref[i] = std::sin(i * 3 + 1) * 0.25;
            if (int rc = compare(0.1, -0.3, -70 - index)) return rc;
            ++index;
        }
        return 0;
    }

    int nonfinite() {
        const auto opt = options(18);
        if (encode(false, 18)) return -100;
        if (encode(true, 18)) return -101;
        for (int i = 0; i < m * n; ++i) c[i] = i + 1;
        c[m * n - 3] = NAN;
        memcpy(ref.data, c.data, c.bytes);
        if (product(opt, right, -1, 1) != 1) return -102;
        if (!c.same(ref)) return -103;
        const double saved = a[17];
        a[17] = INFINITY;
        const int rc = encode(false, 16);
        a[17] = saved;
        return rc == 1 ? 0 : -104;
    }

    int prepared() {
        const auto opt = options(16);
        ozaki_metal_prepared_b_t *pb = nullptr;
        if (ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_TRANS,
                k, n, bt.data, k, &opt, &pb) || !pb) return -110;
        std::unique_ptr<ozaki_metal_prepared_b_t, decltype(&ozaki_metal_prepared_b_destroy)>
            owner(pb, ozaki_metal_prepared_b_destroy);
        int s = 0;
        Encoded b;
        if (ozaki_metal_prepared_b_get_encoded(pb, &b.mod, &b.shifts, &b.padded, &b.k, &s) ||
            s != 16 || !b.mod || !b.shifts) return -111;
        if (encode(false, 16)) return -112;
        memset(c.data, 0xCC, c.bytes);
        memset(ref.data, 0x33, ref.bytes);
        const int r1 = product(opt, b, 1, 0);
        const int r2 = ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
            m, n, k, 1, a.data, k, pb, 0, ref.data, n, &opt, nullptr);
        owner.reset();
        return r1 || r2 || !c.same(ref) ? -113 : 0;
    }

    int deferred() {
        const auto opt = fast_options(16);
        auto run = [&](int expected, int error) {
            ozaki_metal_async_job *job = nullptr;
            if (ozaki_metal_async_gemm_submit(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS,
                    OZAKI_NO_TRANS, m, n, k, -1, a.view(m), bt.view(k), 1, c.view(m),
                    &opt, &job, false, AsyncScale::Defer) || !job)
                return error;
            return ozaki_metal_async_gemm_wait(job, nullptr) == expected ? 0 : error - 1;
        };
        for (int i = 0; i < m * n; ++i) c[i] = ref[i] = std::cos(i * 5 + 2) * 0.4;
        if (int rc = run(0, -210)) return rc;
        if (ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                m, n, k, -1, a.view(m), bt.view(k), 1, ref.view(m), &opt, nullptr)) return -212;
        if (!c.same(ref)) return -213;
        for (int i = 0; i < m * n; ++i) c[i] = i + 7;
        c[m * n / 2] = NAN;
        memcpy(ref.data, c.data, c.bytes);
        if (int rc = run(OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE, -214)) return rc;
        return c.same(ref) ? 0 : -216;
    }
};

// GEMM may read the whole output. Give it a finite upper triangle and
// require SYRK to preserve a different NaN payload at each inactive cell.
struct Triangle {
    int n, ld;
    Matrix out, ref;

    Triangle(Context ctx, int n, int ld) : n(n), ld(ld), out(ctx, ld * n), ref(ctx, ld * n) {}

    static bool upper(ozaki_order_t order, int inner, int outer) {
        return order == OZAKI_COL_MAJOR ? inner < outer : inner > outer;
    }

    template<class Value>
    void fill(ozaki_order_t order, Value value) {
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < ld; ++r) {
                const int i = c * ld + r;
                if (r >= n || upper(order, r, c)) {
                    const uint64_t bits = 0x7FF8000000000001ULL + i;
                    memcpy(&out[i], &bits, sizeof(bits));
                    ref[i] = r >= n ? NAN : 0;
                } else out[i] = ref[i] = value(r, c);
            }
        }
    }

    int check(ozaki_order_t order, int upper_error, int lower_error) {
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < ld; ++r) {
                const int i = c * ld + r;
                if (r >= n || upper(order, r, c)) {
                    const uint64_t bits = 0x7FF8000000000001ULL + i;
                    if (memcmp(&out[i], &bits, sizeof(bits))) return r >= n ? -249 : upper_error;
                } else if (memcmp(&out[i], &ref[i], sizeof(double))) return lower_error;
            }
        }
        return 0;
    }
};

int check_syrk(Context ctx, ozaki_order_t order) {
    // The transposed row-major view reuses the same A bytes.
    const bool col = order == OZAKI_COL_MAJOR;
    const auto ta = col ? OZAKI_NO_TRANS : OZAKI_TRANS;
    const auto tb = col ? OZAKI_TRANS : OZAKI_NO_TRANS;
    int index = 0;
    for (int n : {128, 132, 131}) {
        const int k = 72, ld = n + 5;
        Matrix a(ctx, ld * k);
        Triangle c(ctx, n, ld);
        if (!a || !c.out || !c.ref) return -120;
        a.fill_columns(n, k, ld, [](int r, int c) { return std::sin(r * 5 + c * 7) * 0.5; });
        for (int s : {9, 10, 11, 12, 15, 16, 18}) {
            const auto opt = fast_options(s);
            c.fill(order, [](int r, int c) { return std::cos(r * 3 + c * 11) * 0.3; });
            if (ozaki_metal_dsyrk_buffers_sync(ctx, order, ta, n, k, -1, a.view(ld),
                    1, c.out.view(ld), &opt, nullptr)) return -130 - index;
            if (ozaki_metal_dgemm_blas_buffers_sync(ctx, order, ta, tb, n, n, k, -1,
                    a.view(ld), a.view(ld), 1, c.ref.view(ld), &opt, nullptr)) return -160 - index;
            if (int rc = c.check(order, -190 - index, -212 - index)) return rc;
            ++index;
        }
    }
    return 0;
}

// m > 2*n keeps the column-major epilogue unswapped. Compare the
// transposed row-major FAST path, including the odd leading dimension.
// Return the final s=10 setup for the matching triangular overflow check.
int check_column_epilogue(Context ctx, Options &s10) {
    constexpr int m = 195, n = 68, k = 40, ld = 199;
    Matrix a(ctx, ld * k), b(ctx, k * n), c(ctx, ld * n), ref(ctx, ld * n);
    if (!a || !b || !c || !ref) return -242;
    a.fill_columns(m, k, ld, [](int r, int c) { return std::sin(r * 5 + c * 3 + 1) * 0.4; });
    for (int i = 0; i < k * n; ++i) b[i] = std::cos(i * 7 + 2) * 0.35;
    auto run = [&](const Options &opt, double beta, bool &nonfinite) {
        return ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            m, n, k, -1, a.view(ld), b.view(k), beta, c.view(ld), &opt, nullptr, false, &nonfinite);
    };
    for (int s : {9, 10, 11, 12, 14, 15, 16, 17, 18}) {
        for (double beta : {0., 1., -1.}) {
            c.fill_columns(m, n, ld, [beta](int r, int c) {
                return beta == 0 ? NAN : std::sin(r * 3 + c * 11) * 0.2;
            });
            memcpy(ref.data, c.data, c.bytes);
            const auto opt = fast_options(s);
            bool nonfinite = true;
            if (run(opt, beta, nonfinite) || nonfinite) return -243;
            if (ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    n, m, k, -1, b.view(k), a.view(ld), beta, ref.view(ld), &opt, nullptr)) return -244;
            for (int j = 0; j < n; ++j) {
                if (memcmp(&c[j * ld], &ref[j * ld], m * sizeof(double))) return -245;
                for (int r = m; r < ld; ++r) if (!std::isnan(c[j * ld + r])) return -246;
            }
        }
    }
    s10 = fast_options(10);
    a[0] = b[0] = 1.0e155;
    c[0] = 0;
    bool nonfinite = false;
    return run(s10, 1, nonfinite) || !nonfinite ? -247 : 0;
}

struct Panel {
    static constexpr int m = 192, strip = 64, width = 128, k = 64, ld = 196;
    Context ctx;
    Matrix l{ctx, ld * k}, us{ctx, k * strip}, ur{ctx, k * width};
    Matrix cs{ctx, ld * strip}, cs_ref{ctx, ld * strip}, cr{ctx, ld * width}, cr_ref{ctx, ld * width};
    Triangle rr{ctx, m, ld};
    Options opt;

    explicit Panel(Context context) : ctx(context) {}

    bool init() {
        if (!l || !us || !ur || !cs || !cs_ref || !cr || !cr_ref || !rr.out || !rr.ref) return false;
        l.fill_columns(m, k, ld, [](int r, int c) { return std::sin(r * 3 + c * 7 + 1) * 0.4; });
        for (int i = 0; i < k * strip; ++i) us[i] = std::cos(i * 5 + 3) * 0.35;
        for (int i = 0; i < k * width; ++i) ur[i] = std::sin(i * 11 + 2) * 0.35;
        cs.fill_columns(m, strip, ld, [](int r, int c) { return std::cos(r + c * 13) * 0.2; });
        cr.fill_columns(m, width, ld, [](int r, int c) { return std::sin(r * 2 + c * 9) * 0.25; });
        memcpy(cs_ref.data, cs.data, cs.bytes);
        memcpy(cr_ref.data, cr.data, cr.bytes);
        opt = fast_options(16);
        return true;
    }

    int reference(int n, ozaki_metal_buf_view u, const Matrix &dst, ozaki_transpose_t trans = OZAKI_NO_TRANS) {
        return ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans,
            m, n, k, -1, l.view(ld), u, 1, dst.view(ld), &opt, nullptr);
    }

    // The tall strip produces L21 in slot A. The wider update consumes it
    // from that slot after swapping GEMM operands. Each pair owns one lease.
    enum class Update { Regular, SingleCB, Overflow };
    int lu(Update update) {
        const bool single_cb = update == Update::SingleCB, overflow = update == Update::Overflow;
        const int error = overflow ? -237 : single_cb ? -227 : -221;
        bool strip_nf = !overflow, right_nf = !overflow;
        OzakiMetalL21Lease lease(ctx);
        if (lease.update_strip(OZAKI_NO_TRANS, m, strip, k, l.view(ld), us.view(k), cs.view(ld),
                &opt, true, true, &strip_nf) || strip_nf != overflow) return error;
        ozaki_metal_async_job *job = nullptr;
        const auto scale = single_cb ? AsyncScale::Defer : AsyncScale::Default;
        if (lease.submit_right(m, width, k, l.view(ld), ur.view(k), cr.view(ld), &opt, &job, true, scale) || !job)
            return error - 1;
        if (ozaki_metal_async_gemm_wait_ex(job, nullptr, &right_nf) || right_nf != overflow)
            return error - 2;
        if (overflow) return syrk_overflow(opt) ? 0 : -240;
        if (reference(strip, us.view(k), cs_ref) || reference(width, ur.view(k), cr_ref)) return error - 3;
        if (!cs.same(cs_ref)) return single_cb ? -250 : -225;
        return cr.same(cr_ref) ? 0 : (single_cb ? -231 : -226);
    }

    int cholesky() {
        rr.fill(OZAKI_COL_MAJOR, [](int r, int c) { return std::sin(r * 7 + c * 5) * 0.3; });
        bool strip_nf = true, rr_nf = true;
        OzakiMetalL21Lease lease(ctx);
        if (lease.update_strip(OZAKI_TRANS, m, strip, k, l.view(ld), l.view(ld), cs.view(ld),
                &opt, true, true, &strip_nf) || strip_nf) return -232;
        if (lease.update_rr(m, k, l.view(ld), rr.out.view(ld), &opt, true, &rr_nf) || rr_nf) return -233;
        if (reference(strip, l.view(ld), cs_ref, OZAKI_TRANS) ||
            reference(m, l.view(ld), rr.ref, OZAKI_TRANS)) return -234;
        if (!cs.same(cs_ref)) return -251;
        return rr.check(OZAKI_COL_MAJOR, -235, -236);
    }

    bool syrk_overflow(const Options &options) {
        bool nonfinite = false;
        return !ozaki_metal_dsyrk_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, m, k,
            -1, l.view(ld), 1, rr.out.view(ld), &options, nullptr, true, &nonfinite) && nonfinite;
    }

    int overflow() {
        l[0] = us[0] = ur[0] = 1.0e155;
        cs[0] = cr[0] = rr.out[0] = 0;
        return lu(Update::Overflow);
    }

    int timeline() {
        l[0] = us[0] = ur[0] = 0.25;
        cs[0] = cr[0] = 0.1;
        auto stages = opt;
        stages.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
        bool nonfinite = true;
        if (ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                m, width, k, -1, l.view(ld), ur.view(k), 1, cr.view(ld), &stages, nullptr, true, &nonfinite)
            || nonfinite) return -241;
        Options s10;
        if (int rc = check_column_epilogue(ctx, s10)) return rc;
        l[0] = 1.0e155;
        rr.out[0] = 0;
        return syrk_overflow(s10) ? 0 : -248;
    }
};

struct BatchCase {
    int n, count, s;
    ozaki_order_t order;
    ozaki_transpose_t ta, tb;
    bool automatic, limit_cache;
};

struct Batch {
    Context ctx;
    BatchCase test;
    int64_t stride = test.n * test.n;
    size_t size = test.count * stride;
    size_t offset;
    Matrix a{ctx, size, offset}, b{ctx, size, offset}, c{ctx, size, offset};
    ozaki_metal_gemm_info_t info{};

    Batch(Context ctx, BatchCase test, size_t offset) : ctx(ctx), test(test), offset(offset) {}

    int run(const Options &opt, Buffer input, int64_t stride_c, double beta) {
        const int n = test.n;
        return ozaki_metal_dgemm_strided_batched_mtl_buffers(ctx, test.order, test.ta, test.tb, n, n, n, 1,
            (__bridge void *)input, offset, n, stride, (__bridge void *)b.buf, offset, n, stride,
            beta, (__bridge void *)c.buf, offset, n, stride_c, test.count, &opt, &info);
    }

    bool packed() const { return info.packed_a || info.packed_b || info.packed_c; }

    template<class Reference>
    int compare(Reference reference, int ref_error, int mismatch) {
        std::vector<double> ref(stride);
        for (int i = 0; i < test.count; ++i) {
            const size_t start = i * stride;
            if (reference(a.data + start, b.data + start, ref.data())) return ref_error;
            if (memcmp(c.data + start, ref.data(), stride * sizeof(double))) return mismatch;
        }
        return 0;
    }

    int oracle_and_guards() {
        const int n = test.n;
        Buffer priv = [ctx->dev newBufferWithLength:offset + a.bytes options:MTLResourceStorageModePrivate];
        if (!a || !b || !c || !priv) return -320;
        for (size_t i = 0; i < size; ++i) {
            a[i] = std::sin(i * 7 + 1) * 0.75;
            b[i] = std::cos(i * 11 + 3) * 0.75;
        }
        const auto opt = options(test.s);
        if (run(opt, a.buf, stride, 0)) return -321;
        if (packed()) return -322;
        if (info.actual_backend != OZAKI_BACKEND_METAL) return -328;
        auto oracle = [&](const double *x, const double *y, double *dst) {
            return ozaki_dgemm_blas_ref(test.order, test.ta, test.tb, n, n, n, 1, x, n, y, n, 0, dst, n,
                test.s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0);
        };
        if (int rc = compare(oracle, -323, -324)) return rc;

        // Private input, overlapping output slices and a NaN in the last
        // workspace chunk must each reject the entire batch before writing C.
        const std::vector<double> saved(c.data, c.data + size);
        if (run(opt, priv, stride, 0) != -1 || memcmp(c.data, saved.data(), c.bytes)) return -325;
        if (run(opt, a.buf, 0, 0) != -1 || memcmp(c.data, saved.data(), c.bytes)) return -326;
        ozaki_test_batch_limits(0, 2, -1);
        a[size - stride + 5] = NAN;
        const int status = run(opt, a.buf, stride, 0.5);
        ozaki_test_batch_limits(0, 0, -1);
        return status == -1 && !memcmp(c.data, saved.data(), c.bytes) ? 0 : -327;
    }

    int layout(int index) {
        if (!a || !b || !c) return -330 - index;
        for (size_t i = 0; i < size; ++i) {
            a[i] = std::sin((i + index * 13) * 5 + 1) * 0.75;
            b[i] = std::cos((i + index * 17) * 7 + 3) * 0.75;
        }
        memset(c.data, 0xCC, c.bytes);
        if (test.limit_cache) ozaki_test_batch_limits(0, 0, 4);
        auto opt = options(test.s);
        if (test.automatic) {
            opt.backend = OZAKI_BACKEND_AUTO;
            opt.auto_min_flops = 1;
        }
        const int rc = run(opt, a.buf, stride, 0);
        if (test.limit_cache) ozaki_test_batch_limits(0, 0, -1);
        if (rc || info.actual_backend != OZAKI_BACKEND_METAL || (test.count >= 2 && packed()))
            return -350 - index;
        const auto single = options(test.s);
        return compare([&](const double *x, const double *y, double *dst) {
            const int n = test.n;
            return ozaki_metal_dgemm_blas(ctx, test.order, test.ta, test.tb, n, n, n, 1,
                x, n, y, n, 0, dst, n, &single, nullptr);
        }, -370 - index, -390 - index);
    }
};

int check_batches(Context ctx) {
    constexpr auto row = OZAKI_ROW_MAJOR, col = OZAKI_COL_MAJOR;
    constexpr auto no = OZAKI_NO_TRANS, tr = OZAKI_TRANS;
    Batch direct(ctx, {64, 12, 16, row, no, no, false, false}, 64);
    if (int rc = direct.oracle_and_guards()) return rc;
    // All eight layouts, Metal and AUTO, with and without a cache limit.
    constexpr BatchCase cases[] = {
        { 17,  1,  8, row, no, no, false, false}, { 17, 64, 14, col, tr, no, true,  false},
        { 32, 16, 10, row, no, tr, true,  false}, { 64,  3, 16, col, tr, tr, false, false},
        { 96, 16, 14, row, tr, no, true,  true }, {128, 64, 16, col, no, no, true,  true },
        {192, 16, 14, row, tr, tr, false, true }, {256, 16, 14, col, no, tr, true,  true },
        {320,  3, 10, row, no, no, true,  false}, {512,  3, 16, row, no, no, true,  false},
    };
    int index = 0;
    for (const auto &test : cases) {
        if (int rc = Batch(ctx, test, 128).layout(index++)) return rc;
    }
    return 0;
}

} // namespace

int ozaki_metal_check_buffer_paths_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        if (!ctx->dev) return -2;
        if (int rc = check_crt(ctx)) return failed("CRT pipelines", rc);
        GemmBuffers gemm(ctx);
        if (int rc = gemm.reuse()) return failed("pre-encoded parity", rc);
        if (int rc = gemm.nonfinite()) return failed("pre-encoded nonfinite", rc);
        if (int rc = gemm.prepared()) return failed("prepared B", rc);
        if (int rc = check_syrk(ctx, OZAKI_COL_MAJOR)) return failed("column-major DSYRK", rc);
        if (int rc = gemm.deferred()) return failed("single-CB deferred GEMM", rc);
        {
            Panel panel(ctx);
            if (!panel.init()) return failed("panel buffers", -220);
            if (int rc = panel.lu(Panel::Update::Regular)) return failed("cross-slot LU", rc);
            if (int rc = panel.lu(Panel::Update::SingleCB)) return failed("single-CB cross-slot LU", rc);
            if (int rc = panel.cholesky()) return failed("Cholesky L21 reuse", rc);
            if (int rc = panel.overflow()) return failed("L21 overflow", rc);
            if (int rc = panel.timeline()) return failed("timeline and column epilogue", rc);
        }
        if (int rc = check_batches(ctx)) return failed("direct MTLBuffer batches", rc);
        if (int rc = check_syrk(ctx, OZAKI_ROW_MAJOR)) return failed("row-major DSYRK", rc);
    }
    return 0;
}
