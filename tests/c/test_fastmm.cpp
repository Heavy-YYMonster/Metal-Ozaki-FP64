#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "ozaki_metal.h"
#include "ozaki_smirnov.h"
#include "ozaki_zgemm.h"
#include "ozaki_zsolver.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_fastmm_test.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <pthread.h>
#include <string>
#include <type_traits>
#include <unistd.h>

using Context = ozaki_metal_ctx_t *;
using Z = ozaki_complex64_t;
using Info = ozaki_smirnov_info_t;
using Algo = ozaki_fastmm_algo_t;
constexpr Algo Auto = OZAKI_FASTMM_ALGO_AUTO;
constexpr Algo Winograd = OZAKI_FASTMM_ALGO_WINOGRAD;
constexpr Algo Smirnov = OZAKI_FASTMM_ALGO_SMIRNOV;
constexpr Z z_one{1, 0}, z_zero{0, 0}, z_alpha{0.3, -0.7}, z_beta{-0.4, 0.2};
constexpr uint64_t MiB = 1ULL << 20;
constexpr size_t page = 16384;
constexpr auto cap_key = "OZAKI_FASTMM_MEM_CAP_MB";
constexpr auto block_key = "OZAKI_FASTMM_BLOCK_DIM";

// Stop on the first failed contract. Owned buffers, contexts and overrides
// unwind before the next suite can observe a partially completed test.
struct Failure {};

__attribute__((format(printf, 2, 3)))
static void require(bool ok, const char *fmt, ...) {
    if (ok) return;
    fputs("FAIL ", stderr);
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
    throw Failure{};
}

static auto make_context(const char *profile = nullptr) {
    char err[256]{};
    Context ctx = profile
        ? ozaki_metal_create_with_resource_profile(OZAKI_METAL_TILE_AUTO, profile, err, sizeof(err))
        : ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    require(ctx, "create %s context: %s", profile ? profile : "default", err);
    return std::unique_ptr<ozaki_metal_ctx_t, decltype(&ozaki_metal_destroy)>(ctx, ozaki_metal_destroy);
}

struct TrimFastmmOnExit {
    Context ctx;
    ~TrimFastmmOnExit() { ozaki_smirnov_trim_workspace(ctx); }
};

struct Override {
    const char *key;
    bool present;
    std::string saved;

    explicit Override(const char *key) : key(key), present(getenv(key)), saved(present ? getenv(key) : "") {}
    Override(const char *key, int value) : Override(key) { set(value); }
    Override(const Override &) = delete;
    Override &operator=(const Override &) = delete;
    void set(int value) const {
        char text[16];
        snprintf(text, sizeof(text), "%d", value);
        require(!setenv(key, text, 1), "set %s=%d", key, value);
    }
    ~Override() {
        if (present) setenv(key, saved.c_str(), 1);
        else unsetenv(key);
    }
};

struct Shape {
    int m, n, k, lda, ldb, ldc;
};

static constexpr Shape dense(int m, int n, int k) { return {m, n, k, k, n, n}; }
static constexpr Shape square(int n) { return dense(n, n, n); }

template<class T> struct Api;
template<> struct Api<double> {
    static constexpr auto name = "DGEMM";
    static constexpr int moduli = 16;
    static constexpr double one = 1;
    static constexpr double padding = 12345.6789;
    static constexpr auto blas = ozaki_metal_dgemm_blas;
    static constexpr auto budgeted = ozaki_metal_dgemm_blas_budgeted;
    static constexpr auto fastmm = ozaki_metal_dgemm_fastmm;
    static constexpr auto automatic = ozaki_metal_dgemm_smirnov;
    using BlasInfo = ozaki_metal_gemm_info_t;
    static auto options(int s = moduli) {
        ozaki_metal_gemm_options_t opts;
        ozaki_metal_gemm_options_init(&opts);
        opts.s = s ? s : moduli;
        opts.backend = OZAKI_BACKEND_METAL;
        opts.scale_mode = OZAKI_SCALE_FAST;
        opts.crt_mode = OZAKI_CRT_LIMB16;
        return opts;
    }
};

template<> struct Api<Z> {
    static constexpr auto name = "Z2M";
    static constexpr int moduli = 18;
    static constexpr Z one = z_one;
    static constexpr Z padding{9876.5, -4321.25};
    static constexpr auto blas = ozaki_metal_zgemm_blas;
    static constexpr auto budgeted = ozaki_metal_zgemm_blas_budgeted;
    static constexpr auto fastmm = ozaki_metal_zgemm_2m_fastmm;
    static constexpr auto automatic = ozaki_metal_zgemm_2m_smirnov;
    using BlasInfo = ozaki_metal_zgemm_info_t;
    static auto options(int s = moduli) {
        ozaki_metal_zgemm_options_t opts;
        ozaki_zgemm_options_init(&opts);
        opts.s = s ? s : moduli;
        opts.backend = OZAKI_BACKEND_METAL;
        opts.scale_mode = OZAKI_SCALE_FAST;
        opts.crt_mode = OZAKI_CRT_LIMB16;
        opts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        opts.imbalance_delta_bits = 0;
        return opts;
    }
};

static bool operator==(Z x, Z y) { return x.re == y.re && x.im == y.im; }

static bool finite_result(double x) { return std::isfinite(x); }
static bool finite_result(Z x) { return std::isfinite(x.re) && std::isfinite(x.im); }

// Keep malloc distinct from forced staging. Large malloc blocks on Darwin
// may already be page aligned, so only Offset deliberately skips one element.
enum class Storage { Heap, Aligned, Offset, Zeroed };
template<class T>
class Buffer {
    std::unique_ptr<void, decltype(&free)> owner{nullptr, free};
    size_t count;
    T *ptr;

public:
    explicit Buffer(size_t n, Storage storage = Storage::Heap) : count(n) {
        const bool offset = storage == Storage::Offset;
        void *p = nullptr;
        if (storage == Storage::Aligned) {
            if (posix_memalign(&p, page, n * sizeof(T))) p = nullptr;
        } else if (storage == Storage::Zeroed) {
            p = calloc(n, sizeof(T));
        } else {
            p = malloc((n + offset) * sizeof(T));
        }
        require(p, "allocate %zu elements for %s", n, Api<T>::name);
        owner.reset(p);
        ptr = static_cast<T *>(p) + offset;
    }

    operator T *() const { return ptr; }
    void copy(const T *source) { memcpy(ptr, source, count * sizeof(T)); }
    bool matches(const T *source) const { return !memcmp(ptr, source, count * sizeof(T)); }
    // Constant fixtures also initialize the leading guard in Offset mode.
    void fill(T value) {
        std::fill(static_cast<T *>(owner.get()), ptr + count, value);
    }
    size_t mismatches(T expected) const {
        return count - std::count(ptr, ptr + count, expected);
    }
};

static uint64_t g_rng_state = 0x9E3779B97F4A7C15ULL;

static double rand_uniform() {
    uint64_t x = g_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng_state = x;
    const uint64_t bits = x * 0x2545F4914F6CDD1DULL;
    return (double(bits >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

template<class T>
static void random_matrix(Buffer<T> &data, int rows, int cols, int ld) {
    for (int i = 0; i < rows; ++i) {
        T *row = data + size_t(i) * ld;
        for (int j = 0; j < ld; ++j) {
            if (j >= cols) row[j] = Api<T>::padding;
            else if constexpr (std::is_same_v<T, Z>) row[j] = Z{rand_uniform(), rand_uniform()};
            else row[j] = rand_uniform();
        }
    }
}

static uint64_t bits(double x) {
    uint64_t value;
    memcpy(&value, &x, sizeof(value));
    return value;
}

template<class T>
static size_t bit_differences(const Buffer<T> &ref, const Buffer<T> &got, Shape d) {
    size_t diffs = 0;
    for (int i = 0; i < d.m; ++i) {
        for (int j = 0; j < d.ldc; ++j) {
            const size_t idx = size_t(i) * d.ldc + j;
            const T &x = ref[idx], &y = got[idx];
            const bool valid = j < d.n ? finite_result(x) : x == Api<T>::padding;
            if (valid && !memcmp(&x, &y, sizeof(T))) continue;
            ++diffs;
            if (diffs > 5) continue;
            fprintf(stderr, "  %s at (%d,%d): ", j < d.n ? "DIFF" : "SENTINEL", i, j);
            if constexpr (std::is_same_v<T, Z>)
                fprintf(stderr, "ref=(%.17g,%.17g) got=(%.17g,%.17g)\n", x.re, x.im, y.re, y.im);
            else
                fprintf(stderr, "ref=%.17g (0x%016llx) got=%.17g (0x%016llx)\n", x, bits(x), y, bits(y));
        }
    }
    return diffs;
}

// Include leading-dimension padding in both initialization and comparison.
// AUTO exercises the public shorthand. Fault tests call the selector directly.
template<class T>
static Info compare(Context ctx, Shape d, T alpha, T beta, int s, bool aligned, Algo algo) {
    const auto storage = aligned ? Storage::Aligned : Storage::Heap;
    const auto [m, n, k, lda, ldb, ldc] = d;
    Buffer<T> a(size_t(m) * lda, storage), b(size_t(k) * ldb, storage);
    Buffer<T> ref(size_t(m) * ldc, storage), got(size_t(m) * ldc, storage);
    random_matrix(a, m, k, lda);
    random_matrix(b, k, n, ldb);
    random_matrix(ref, m, n, ldc);
    got.copy(ref);

    const auto opts = Api<T>::options(s);
    Info info{};
    const int baseline = Api<T>::blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m, n, k, alpha, a, lda, b, ldb, beta, ref, ldc, &opts, nullptr);
    const int rc = algo == Auto
        ? Api<T>::automatic(ctx, m, n, k, alpha, a, lda, b, ldb, beta, got, ldc, s, &info)
        : Api<T>::fastmm(ctx, m, n, k, alpha, a, lda, b, ldb, beta, got, ldc, s, algo, &info);
    const auto diffs = baseline || rc ? 0 : bit_differences(ref, got, d);
    if (baseline || rc || diffs) {
        if constexpr (std::is_same_v<T, Z>)
            fprintf(stderr, "alpha=(%g,%g) beta=(%g,%g) ", alpha.re, alpha.im, beta.re, beta.im);
        else
            fprintf(stderr, "alpha=%g beta=%g ", alpha, beta);
        require(false, "%s %s %dx%dx%d s=%d aligned=%d rc=%d/%d diffs=%zu", Api<T>::name,
                ozaki_fastmm_algo_name(algo), m, n, k, s, aligned, baseline, rc, diffs);
    }
    return info;
}

template<class T>
static void check_product(Context ctx, Shape d, T alpha, T beta, int s, bool aligned, Algo algo) {
    const auto p = compare(ctx, d, alpha, beta, s, aligned, algo);
    if (alpha == T{}) return;
    constexpr bool z = std::is_same_v<T, Z>;
    if (!s) s = Api<T>::moduli;
    const int planes = z ? 2 * s : s;
    const auto estimate = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, d.m, d.n, d.k, s, z, algo);
    require(p.odd_slices_used + p.winograd_slices_used + p.standard_slices_used == planes &&
            (!z || !p.standard_slices_used) && estimate == p.peak_scratch_bytes &&
            (algo == Auto || p.algo_used == algo) &&
            (algo != Winograd || (p.tensor_rank == 7 && p.winograd_slices_used == planes)) &&
            (algo != Smirnov || (p.tensor_rank == 40 && p.odd_slices_used == planes - !z)),
            "%s %s %dx%dx%d s=%d slices=%d/%d/%d scratch=%llu expected=%llu",
            Api<T>::name, ozaki_fastmm_algo_name(algo), d.m, d.n, d.k, s, p.odd_slices_used,
            p.winograd_slices_used, p.standard_slices_used, p.peak_scratch_bytes, estimate);
}

template<class T, int N = 512>
struct Square {
    static constexpr size_t count = size_t(N) * N;
    Buffer<T> a, b, c;

    explicit Square(Storage storage = Storage::Heap)
        : a(count, storage), b(count, storage), c(count, storage) {}

    void randomize(Buffer<T> &initial) {
        random_matrix(a, N, N, N);
        random_matrix(b, N, N, N);
        random_matrix(initial, N, N, N);
    }
    void fill(T a_value, T b_value, T c_value) {
        a.fill(a_value);
        b.fill(b_value);
        c.fill(c_value);
    }
    int fastmm(Context ctx, T alpha, T beta, Algo algo, Info *info = nullptr) const {
        return Api<T>::fastmm(ctx, N, N, N, alpha, a, N, b, N, beta, c, N, Api<T>::moduli, algo, info);
    }
    int reference(Context ctx, T alpha, T beta, T *ref) const {
        auto opts = Api<T>::options();
        return Api<T>::blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, alpha, a, N, b, N, beta, ref, N, &opts, nullptr);
    }
    void reject(Context ctx, T alpha, T beta, Algo algo, const T *snapshot,
                int expected, const char *reason) const {
        const int rc = fastmm(ctx, alpha, beta, algo);
        require(rc == expected, "%s %s %s rc=%d expected=%d",
                Api<T>::name, ozaki_fastmm_algo_name(algo), reason, rc, expected);
        require(c.matches(snapshot), "%s %s %s changed C",
                Api<T>::name, ozaki_fastmm_algo_name(algo), reason);
    }
};

template<class T>
static void test_safety(Context ctx) {
    constexpr int n = 37, s = Api<T>::moduli;
    constexpr T one = Api<T>::one, zero{};
    Square<T, n> x;
    Buffer<T> original(x.count);
    x.randomize(x.c);
    original.copy(x.c);

    for (Algo algo : {Winograd, Smirnov}) {
        x.c.copy(original);
        if constexpr (std::is_same_v<T, Z>) {
            x.reject(ctx, {NAN, 0}, zero, algo, original, -1, "NaN alpha");
            x.a[5].im = INFINITY;
            x.reject(ctx, one, zero, algo, original, -1, "Inf A");
            x.a[5].im = 0.25;
            x.c[7].re = NAN;
        } else {
            x.reject(ctx, NAN, zero, algo, original, -1, "NaN alpha");
            x.reject(ctx, one, INFINITY, algo, original, -1, "Inf beta");
            const double a = x.a[17], b = x.b[19];
            x.a[17] = NAN;
            x.reject(ctx, one, zero, algo, original, -1, "NaN A");
            x.a[17] = a;
            x.b[19] = -INFINITY;
            x.reject(ctx, one, zero, algo, original, -1, "-Inf B");
            x.b[19] = b;
            x.c[23] = NAN;
        }
        {
            Buffer<T> snapshot(x.count);
            snapshot.copy(x.c);
            x.reject(ctx, one, one, algo, snapshot, -1, "NaN C with beta=1");
        }
        Buffer<T> ref(x.count);
        ref.copy(x.c);
        require(!x.reference(ctx, one, zero, ref) && !x.fastmm(ctx, one, zero, algo),
                "%s beta=0 with NaN in C", Api<T>::name);
        require(!bit_differences(ref, x.c, square(n)), "%s beta=0 bitwise mismatch", Api<T>::name);

        ref.copy(x.a);
        Info info{};
        const auto run = Api<T>::fastmm;
        require(run(ctx, n, n, n, one, x.a, n, x.b, n, zero, x.a, n, s, algo, nullptr) == -1,
                "%s overlapping A/C", Api<T>::name);
        require(x.a.matches(ref), "%s overlap rejection changed A/C", Api<T>::name);
        require(!run(ctx, 0, n, n, one, nullptr, 1, nullptr, 1, zero, nullptr, 1, s, algo, &info),
                "%s empty rows", Api<T>::name);
        if constexpr (std::is_same_v<T, double>)
            require(!run(ctx, n, 0, n, one, nullptr, 1, nullptr, 1, zero, nullptr, 1, s, algo, &info),
                    "DGEMM empty columns");
        require(!run(ctx, n, n, 0, one, nullptr, 1, nullptr, 1, zero, x.c, n, s, algo, &info),
                "%s empty contraction", Api<T>::name);
        ref.fill(zero);
        require(x.c.matches(ref), "%s zero contraction must write positive zero", Api<T>::name);
    }
}

static void test_view_contract(Context ctx) {
    const Algo retired = static_cast<Algo>(3);
    double rows[] = {1, 2, NAN, NAN, 3, 4, NAN, NAN};
    const double eye[] = {1, 0, 0, 1};
    Z zrows[] = {{1,2}, {3,4}, {NAN,NAN}, {NAN,NAN}, {5,6}, {7,8}, {NAN,NAN}, {NAN,NAN}};
    const Z zeye[] = {{1,0}, {0,0}, {0,0}, {1,0}};
    const Z negative_zero{-0.0, 0};
    double before[8];
    Z zbefore[8];
    memcpy(before, rows, sizeof(rows));
    memcpy(zbefore, zrows, sizeof(zrows));
    require(ozaki_metal_dgemm_fastmm(ctx, 2, 2, 2, 1, rows, 4, eye, 2, 0,
                                       rows + 2, 4, 16, retired, nullptr) == -1 &&
            ozaki_metal_zgemm_2m_fastmm(ctx, 2, 2, 2, z_one, zrows, 4, zeye, 2, negative_zero,
                                          zrows + 2, 4, 18, retired, nullptr) == -1,
            "retired FastMM algorithm must be rejected");

    // Offset one aliases active input. Offset two writes only into row padding.
    auto real = [&](int offset, double beta) {
        return ozaki_metal_dgemm_smirnov(ctx, 2, 2, 2, 1, rows, 4, eye, 2, beta, rows + offset, 4, 16, nullptr);
    };
    auto complex = [&](int offset) {
        return ozaki_metal_zgemm_2m_smirnov(ctx, 2, 2, 2, z_one, zrows, 4, zeye, 2, negative_zero,
                                             zrows + offset, 4, 18, nullptr);
    };
    require(real(1, 0) == -1 && complex(1) == -1, "active overlap must be rejected");
    require(!memcmp(before, rows, sizeof(rows)) && !memcmp(zbefore, zrows, sizeof(zrows)),
            "rejected algorithm or overlap changed inputs");
    require(!real(2, -0.0) && !complex(2), "padding-only overlap should work");
    for (int j = 0; j < 8; ++j) {
        const int src = j % 4 < 2 ? j : j - 2;
        require(rows[j] == before[src] && zrows[j] == zbefore[src], "padding-only overlap index %d", j);
    }
}

static void test_parity(Context ctx) {
    const Shape shapes[] = {
        square(1), {7, 13, 5, 7, 13, 13}, {19, 37, 23, 25, 41, 43},
        {65, 131, 97, 100, 140, 145}, {195, 389, 257, 260, 400, 400},
        {97, 131, 3139, 3141, 139, 141}
    };
    const double coefficients[][2] = {
        {1.0, 0.0}, {-1.0, 1.0}, {0.1, 0.0}, {2.5, -0.75},
        {0.0, 0.0}, {0.0, 1.0}, {0.0, -2.5}, {-0.5, 0.25}
    };
    for (Algo algo : {Winograd, Smirnov}) {
        for (Shape d : shapes) {
            check_product<double>(ctx, d, 1, 0, 16, false, algo);
            check_product<double>(ctx, d, -0.75, 0.35, 14, false, algo);
        }
        check_product<double>(ctx, square(192), 1, 0, 1, false, algo);
        check_product<double>(ctx, square(192), 0.1, 0, 0, true, algo);
        for (auto [alpha, beta] : coefficients) {
            check_product(ctx, dense(192, 384, 192), alpha, beta, 16, false, algo);
            check_product(ctx, dense(195, 387, 193), alpha, beta, 14, false, algo);
        }
        for (int n : {192, 384, 576, 768, 1024, 1152, 2048, 2304}) {
            check_product<double>(ctx, square(n), 1, 0, 14, n >= 1024, algo);
            check_product<double>(ctx, square(n), -1, 1, 16, n >= 1024, algo);
        }
        check_product(ctx, dense(7, 1, 37), z_one, z_zero, 16, false, algo);
        const Shape padded{19, 37, 23, 25, 41, 43};
        check_product(ctx, padded, z_one, z_zero, 15, false, algo);
        check_product(ctx, padded, z_alpha, z_beta, 18, false, algo);
        check_product(ctx, padded, z_zero, z_alpha, 18, false, algo);
        check_product(ctx, dense(192, 384, 192), z_one, z_zero, 18, false, algo);
        check_product(ctx, square(384), z_alpha, z_beta, 15, false, algo);
        check_product(ctx, square(768), z_one, z_zero, 18, false, algo);
    }
    // High-limb Q7 reconstruction on the resident path, including odd tails.
    const Shape tail{195, 389, 257, 260, 400, 400};
    check_product(ctx, tail, -0.75, 0.35, 18, false, Winograd);
    check_product<double>(ctx, square(576), 1, 0, 20, false, Winograd);
    check_product(ctx, tail, z_alpha, z_beta, 20, false, Winograd);
    puts("[PASS] FastMM DGEMM and ZGEMM bitwise parity");
}

static void test_profile_slices() {
    auto owner = make_context("balanced");
    Context ctx = owner.get();
    Override panels("OZAKI_METAL_PANEL_TILED");
    constexpr int n = 48, ld = n + 2, count = n * ld;
    double a[count], b[count], initial[count], full[count], split[count];
    Z za[count], zb[count], zinitial[count], zfull[count], zsplit[count];
    for (int i = 0; i < count; ++i) {
        a[i] = rand_uniform();
        b[i] = rand_uniform();
        initial[i] = rand_uniform();
        za[i] = {a[i], rand_uniform()};
        zb[i] = {b[i], rand_uniform()};
        zinitial[i] = {initial[i], rand_uniform()};
    }
    const Z alpha{-0.5, 0.125}, beta{-0.25, 0.0625};
    for (Algo algo : {Winograd, Smirnov}) {
        memcpy(full, initial, sizeof(full));
        memcpy(split, initial, sizeof(split));
        memcpy(zfull, zinitial, sizeof(zfull));
        memcpy(zsplit, zinitial, sizeof(zsplit));
        for (bool tiled : {false, true}) {
            panels.set(tiled);
            auto count_ok = [tiled] {
                unsigned buffers = ozaki_smirnov_command_buffers_for_test();
                return tiled ? buffers > 1 : buffers == 1;
            };
            require(!ozaki_metal_dgemm_fastmm(ctx, n, n, n, -0.5, a, ld, b, ld, -0.25,
                                               tiled ? split : full, ld, 16, algo, nullptr) && count_ok(),
                    "DGEMM panel dispatch algo=%d tiled=%d", int(algo), tiled);
            require(!ozaki_metal_zgemm_2m_fastmm(ctx, n, n, n, alpha, za, ld, zb, ld, beta,
                                                  tiled ? zsplit : zfull, ld, 18, algo, nullptr) && count_ok(),
                    "Z2M panel dispatch algo=%d tiled=%d", int(algo), tiled);
        }
        require(!memcmp(full, split, sizeof(full)) && !memcmp(zfull, zsplit, sizeof(zfull)),
                "split/full output mismatch for algorithm %d", int(algo));
    }
    // With panels still enabled, exercise four products plus a scalar tail.
    const Shape tail{195, 389, 257, 260, 400, 400};
    check_product(ctx, tail, -0.75, 0.35, 16, false, Smirnov);
    check_product(ctx, tail, alpha, beta, 18, false, Smirnov);
    puts("[PASS] FastMM resource profile split/full real and complex 0 bit diffs");
}

static int test_plans(void) {
    // Device-only planning uses the 64 GiB M5 Pro recommendation and per-buffer limit.
    const uint64_t rec = 55662788608ULL, maxbuf = 41747091456ULL;
    const uint64_t mib = 1ULL << 20;
    const int dims[] = {4096, 6144, 8192, 10240, 12288, 14080, 14336, 15360, 16384, 18432};
    const ozaki_resource_profile_t perf = OZAKI_RESOURCE_PROFILE_PERFORMANCE;
    const ozaki_resource_profile_t balanced = OZAKI_RESOURCE_PROFILE_BALANCED;
    const ozaki_resource_profile_t profiles[] = {perf, balanced, OZAKI_RESOURCE_PROFILE_BACKGROUND};
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); ++i) {
        const int n = dims[i];
        for (int s = 14; s <= 18; s += 2) {
            const int z = s == 18;
            const ozaki_fastmm_algo_t expected = n < 10240 || (!z && n >= 14336)
                ? OZAKI_FASTMM_ALGO_WINOGRAD : OZAKI_FASTMM_ALGO_SMIRNOV;
            const ozaki_test_fastmm_plan a = ozaki_fastmm_exec_plan_for_test(
                OZAKI_FASTMM_ALGO_AUTO, n, s, z, 64, perf, rec, maxbuf, 0, 0, 1);
            const ozaki_test_fastmm_plan b = ozaki_fastmm_exec_plan_for_test(
                expected, n, s, z, 64, perf, rec, maxbuf, 0, 0, 1);
            if (a.algo != (int)expected || a.blocked || a.stream || !a.scratch ||
                a.scratch != b.scratch || a.total != b.total || a.total + 32768 > a.limit) {
                fprintf(stderr, "FAIL plan n=%d s=%d algo=%d total=%llu\n", n, s, a.algo, a.total);
                return -1;
            }
        }
    }
    for (size_t i = 0; i < 3; ++i) {
        for (int z = 0; z <= 1; ++z) {
            for (int n = 4096; n <= 16384; n += 4096) {
                const ozaki_test_fastmm_plan p = ozaki_fastmm_exec_plan_for_test(
                    OZAKI_FASTMM_ALGO_AUTO, n, z ? 18 : 16, z, 64, profiles[i], rec, maxbuf, 0, 0, 1);
                const int stream = z && ((n == 12288 && i == 2) || (n == 16384 && i != 0));
                const int smirnov = (n == 12288 || (n == 16384 && z)) && !stream;
                const int group = smirnov ? (i ? 4 : 8) : 7;
                const int wave = n == 4096 ? 3 : (stream ? 2 : 1);
                const int dual = n != 16384 || (z && !i);
                if (p.blocked || p.delegated || p.oom || p.total + 32768 > p.limit ||
                    p.stream != stream || p.group != group || p.wave != wave || p.dual != dual ||
                    p.fused_crt != (n <= 8192) || !p.scratch || p.scratch >= p.total) {
                    fprintf(stderr, "FAIL M5 plan n=%d z=%d profile=%d group=%d wave=%d dual=%d\n",
                            n, z, profiles[i], p.group, p.wave, p.dual);
                    return -1;
                }
            }
        }
    }

    // Tight budgets must narrow waves or use tiles before delegating to standard GEMM.
    const int caps[] = {16384, 13312, 1024, 256, 8, 1};
    for (size_t i = 0; i < sizeof(caps) / sizeof(caps[0]); ++i) {
        for (int z = 0; z <= 1; ++z) {
            const int cap = caps[i];
            const ozaki_test_fastmm_plan p = ozaki_fastmm_exec_plan_for_test(
                OZAKI_FASTMM_ALGO_AUTO, 16384, z ? 18 : 16, z, 64, perf, rec, maxbuf, cap * mib, 0, 1);
            if (p.oom || p.delegated != (cap == 1) || p.blocked != (cap <= 1024 && cap > 1) ||
                (p.delegated ? p.scratch != 0 : (!p.scratch || p.total + 32768 > cap * mib)) ||
                (z && cap >= 13312 && (!p.stream || p.dual || p.wave != (cap == 16384 ? 4 : 2)))) {
                fprintf(stderr, "FAIL M5 plan cap=%d MiB z=%d total=%llu\n", cap, z, p.total);
                return -1;
            }
        }
    }
    for (int z = 0; z <= 1; ++z) {
        for (int i = 0; i < 2; ++i) {
            const ozaki_test_fastmm_plan p = ozaki_fastmm_exec_plan_for_test(
                OZAKI_FASTMM_ALGO_AUTO, 16384, z ? 18 : 16, z, 64, profiles[i],
                24ULL << 30, 16ULL << 30, 0, 0, 1);
            if (!p.scratch || p.blocked || p.stream != (i || z) || p.total + 32768 > p.limit) {
                fprintf(stderr, "FAIL 24 GiB plan profile=%d z=%d\n", profiles[i], z);
                return -1;
            }
        }
    }
    for (int tile = 32; tile <= 64; tile *= 2) {
        const ozaki_test_fastmm_plan cold = ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_WINOGRAD, 200, 16, 0, tile, balanced, rec, maxbuf, 2 * mib, 1, 0);
        const ozaki_test_fastmm_plan profiled = ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_WINOGRAD, 200, 16, 0, tile, balanced, rec, maxbuf, 2 * mib, 1, 1);
        if (cold.total > 2 * mib || cold.total + 32768 <= 2 * mib || !profiled.oom) {
            fprintf(stderr, "FAIL counter headroom tile=%d total=%llu\n", tile, cold.total);
            return -1;
        }
    }
    if (ozaki_smirnov_estimate_extra_scratch_bytes(INT_MAX, INT_MAX, INT_MAX, 16, 64, 64, 0) ||
        ozaki_smirnov_estimate_extra_scratch_bytes(128, 128, 128, INT_MAX, 64, 64, 1)) {
        fprintf(stderr, "FAIL overflow in FastMM shape/plane checks\n");
        return -1;
    }
    puts("[PASS] FastMM routing, resource profiles, memory caps and timestamp reserve");
    return 0;
}

template<class T>
static void test_narrow_waves(Context ctx, int s, int cap_mb, T alpha, T beta) {
    const Info base = compare(ctx, square(768), Api<T>::one, T{}, s, true, Auto);
    Override limit(cap_key, cap_mb);
    const Info info = compare(ctx, square(768), alpha, beta, s, true, Auto);
    const int planes = std::is_same_v<T, Z> ? 2 * s : s;
    require(info.algo_used == Winograd && info.tensor_rank == 7 && info.winograd_slices_used == planes &&
            info.total_workspace_bytes <= cap_mb * MiB && info.total_workspace_bytes < base.total_workspace_bytes,
            "%s narrow waves s=%d algo=%d rank=%d slices=%d ws=%llu cap=%d MiB base=%llu",
            Api<T>::name, s, info.algo_used, info.tensor_rank, info.winograd_slices_used,
            info.total_workspace_bytes, cap_mb, base.total_workspace_bytes);
}

static void test_forced_blocks(Context ctx) {
    Override block(block_key, 256);
    // Two and three K tiles, including m_0=256. Check both allocation paths.
    const double pairs[][2] = {{1, 0}, {-1, 1}, {0.1, 0.3}};
    for (bool aligned : {false, true}) {
        for (auto [alpha, beta] : pairs) {
            const Info p = compare(ctx, square(512), alpha, beta, 16, aligned, Auto);
            require(p.algo_used == Winograd && p.tensor_rank == 7,
                    "blocked DGEMM alpha=%g beta=%g aligned=%d", alpha, beta, aligned);
        }
    }
    for (int s : {14, 16, 18, 20, 24}) {
        const Info p = compare(ctx, square(768), 0.1, 0.3, s, true, Auto);
        require(p.algo_used == Winograd, "three-tile DGEMM s=%d", s);
    }
    const Shape tail{257, 257, 257, 261, 263, 265};
    const Shape odd{579, 613, 541, 555, 627, 631};
    const Shape rect{1024, 384, 640, 653, 397, 401};
    for (Shape d : {tail, odd, rect}) {
        for (bool aligned : {false, true}) {
            check_product<double>(ctx, d, 1, 0, 14, aligned, Auto);
            check_product(ctx, d, 0.1, 0.3, 16, aligned, Winograd);
        }
    }
    const struct { int s; bool aligned; } cases[] = {{15, false}, {18, true}, {20, false}, {22, true}};
    for (auto [s, aligned] : cases) {
        const Info p = compare(ctx, square(512), z_alpha, z_beta, s, aligned, Auto);
        require(p.algo_used == Winograd && p.tensor_rank == 7, "blocked Z2M s=%d aligned=%d", s, aligned);
    }
    check_product(ctx, square(768), z_one, z_zero, 18, true, Auto);
    check_product(ctx, tail, z_alpha, z_beta, 18, false, Auto);
    check_product(ctx, odd, z_alpha, z_beta, 18, false, Auto);
    check_product(ctx, rect, z_one, z_zero, 15, true, Winograd);
}

static void test_automatic_blocks(Context ctx) {
    // The full residue output alone would cost 9 MiB real or 20.25 MiB complex.
    Override limit(cap_key, 6);
    const Info d = compare<double>(ctx, square(768), -1, 1, 16, true, Auto);
    require(d.algo_used == Winograd && d.total_workspace_bytes <= 6 * MiB,
            "automatic blocked DGEMM algo=%d ws=%llu", d.algo_used, d.total_workspace_bytes);
    limit.set(10);
    const Info z = compare(ctx, square(768), z_alpha, z_beta, 18, true, Auto);
    require(z.algo_used == Winograd && z.total_workspace_bytes <= 10 * MiB,
            "automatic blocked Z2M algo=%d ws=%llu", z.algo_used, z.total_workspace_bytes);
}

template<class T>
struct SnapshotCase {
    Square<T> x;
    Buffer<T> initial, ref;

    explicit SnapshotCase(Storage storage)
        : x(storage), initial(x.count, storage), ref(x.count, storage) {}

    void check_late_tile(Context ctx, T beta, T zero_beta) {
        constexpr T one = Api<T>::one;
        constexpr size_t late = 510 * 512 + 510;
        const T a = x.a[late], b = x.b[late];
        x.c.copy(initial);
        if constexpr (std::is_same_v<T, Z>) x.a[late].im = NAN;
        else x.a[late] = NAN;
        x.reject(ctx, one, T{}, Auto, initial, -1, "late-tile NaN A");
        x.a[late] = a;

        x.c.copy(initial);
        if constexpr (std::is_same_v<T, Z>) x.b[late].re = -INFINITY;
        else x.b[late] = INFINITY;
        x.reject(ctx, one, T{}, Auto, initial, -1, "late-tile Inf B");
        x.b[late] = b;

        x.c.copy(initial);
        if constexpr (std::is_same_v<T, Z>) x.c[late].re = NAN;
        else x.c[late] = NAN;
        ref.copy(x.c);
        x.reject(ctx, one, beta, Auto, ref, -1, "late-tile NaN C");

        // A zero beta (including -0.0) must ignore both early and late NaNs.
        ref.copy(initial);
        require(!x.reference(ctx, one, T{}, ref), "%s late-tile reference", Api<T>::name);
        x.c.copy(initial);
        if constexpr (std::is_same_v<T, Z>) {
            x.c[0].re = NAN;
            x.c[late].im = NAN;
        } else {
            x.c[0] = x.c[late] = NAN;
        }
        require(!x.fastmm(ctx, one, zero_beta, Auto), "%s blocked beta=0 NaN C", Api<T>::name);
        const auto diffs = bit_differences(ref, x.c, square(512));
        require(!diffs, "%s blocked beta=0 NaN C diffs=%zu", Api<T>::name, diffs);
    }
};

static void test_late_tiles(Context ctx, Storage storage) {
    SnapshotCase<double> d(storage);
    SnapshotCase<Z> z(storage);
    d.x.randomize(d.initial);
    z.x.randomize(z.initial);
    Override block(block_key, 256);
    d.check_late_tile(ctx, 1, -0.0);
    z.check_late_tile(ctx, {0.5, -0.25}, z_zero);
}

template<class T>
static void check_delegation(Context ctx, T alpha, T beta) {
    const Info info = compare(ctx, square(512), alpha, beta, Api<T>::moduli, true, Auto);
    const int planes = std::is_same_v<T, Z> ? 36 : 16;
    require(info.algo_used == Auto && info.tensor_rank == 0 && info.standard_slices_used == planes &&
            info.total_workspace_bytes <= MiB,
            "%s standard fallback algo=%d rank=%d slices=%d ws=%llu", Api<T>::name,
            info.algo_used, info.tensor_rank, info.standard_slices_used, info.total_workspace_bytes);
}

static void test_standard_fallback(Context ctx) {
    Override limit(cap_key, 1);
    check_delegation<double>(ctx, -1, 1);
    check_delegation(ctx, z_alpha, z_beta);

    Square<double> d;
    Buffer<double> initial(d.count);
    Square<Z> z;
    Buffer<Z> zinitial(z.count);
    d.randomize(initial);
    z.randomize(zinitial);
    for (Algo algo : {Winograd, Smirnov}) {
        d.c.copy(initial);
        d.reject(ctx, 1, 0, algo, initial, -2, "explicit under 1 MiB");
        z.c.copy(zinitial);
        z.reject(ctx, z_one, z_zero, algo, zinitial, -2, "explicit under 1 MiB");
    }
    d.c.copy(initial);
    d.a[d.count - 1] = NAN;
    d.reject(ctx, 1, 0, Auto, initial, -1, "nonfinite input under 1 MiB");
}

static void test_performance_profile() {
    auto ctx = make_context("performance");
    TrimFastmmOnExit trim{ctx.get()};
    for (Algo algo : {Auto, Winograd, Smirnov}) {
        check_product<double>(ctx.get(), square(512), 1, 0, 16, true, algo);
        check_product(ctx.get(), square(512), z_one, z_zero, 18, true, algo);
    }
}

struct CacheStep { int m, n, k, cap_mb; };

template<class T>
static void test_cached_slots(Context ctx, std::initializer_list<CacheStep> steps) {
    // Reuse one context across the sequence. An oversized cache slot must
    // yield to the current budget instead of causing a false allocation failure.
    Override limit(cap_key);
    int index = 0;
    for (auto [m, n, k, cap_mb] : steps) {
        limit.set(cap_mb);
        const auto info = compare(ctx, dense(m, n, k), Api<T>::one, T{}, Api<T>::moduli, true, Winograd);
        require(info.total_workspace_bytes <= cap_mb * MiB, "%s cache step=%d %dx%dx%d cap=%d MiB ws=%llu",
                Api<T>::name, index, m, n, k, cap_mb, info.total_workspace_bytes);
        ++index;
    }
}

static void test_live_budget(const char *profile) {
    auto owner = make_context(profile);
    Context ctx = owner.get();
    ozaki_smirnov_trim_workspace(ctx);
    TrimFastmmOnExit trim{ctx};
    Override limit(cap_key, 5);
    check_product<double>(ctx, dense(256, 64, 64), 1, 0, 16, true, Winograd);
    limit.set(3);
    const Info info = compare<double>(ctx, dense(64, 608, 128), 1, 1, 16, true, Winograd);
    const auto cached = ozaki_smirnov_cached_workspace_bytes_for_test();
    require(info.total_workspace_bytes <= 3 * MiB && cached <= 3 * MiB,
            "%s including scaling and counters peak=%llu cached=%llu cap=3 MiB",
            profile, info.total_workspace_bytes, cached);
}

template<class T>
struct BudgetCase {
    Square<T> x;
    Buffer<T> got, initial;

    explicit BudgetCase(Storage storage)
        : x(storage), got(x.count, storage), initial(x.count, storage) {}

    void check(Context ctx, T alpha, T beta) {
        constexpr int n = 512;
        x.randomize(initial);
        x.c.copy(initial);
        got.copy(initial);
        const auto opts = Api<T>::options();
        typename Api<T>::BlasInfo info{};
        const int baseline = Api<T>::blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            n, n, n, alpha, x.a, n, x.b, n, beta, x.c, n, &opts, nullptr);
        const int rc = Api<T>::budgeted(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            n, n, n, alpha, x.a, n, x.b, n, beta, got, n, &opts, MiB, &info);
        const auto peak = std::max(info.profile.workspace_bytes, info.profile.workspace_reserved_bytes);
        require(!baseline && !rc && peak <= MiB, "%s direct 1 MiB rc=%d/%d peak=%llu",
                Api<T>::name, baseline, rc, peak);
        const auto diffs = bit_differences(x.c, got, square(n));
        require(!diffs, "%s direct 1 MiB diffs=%zu", Api<T>::name, diffs);

        got.copy(initial);
        const int oom = Api<T>::budgeted(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            n, n, n, alpha, x.a, n, x.b, n, beta, got, n, &opts, 32ULL << 10, nullptr);
        require(oom == -2, "%s 32 KiB rc=%d expected=-2", Api<T>::name, oom);
        require(got.matches(initial), "%s 32 KiB changed C", Api<T>::name);
    }
};

static void test_direct_budget(Context ctx, Storage storage) {
    BudgetCase<double> d(storage);
    BudgetCase<Z> z(storage);
    d.check(ctx, -1, 1);
    z.check(ctx, z_alpha, z_beta);
}

static void test_infeasible_fallback(Context ctx) {
    // The row exponent buffer alone consumes the entire 1 MiB budget.
    constexpr int m = 262144, n = 4, k = 4;
    Buffer<double> a(m*k), b(k*n), c(m*n), initial(m*n);
    Buffer<Z> za(m*k), zb(k*n), zc(m*n), zinitial(m*n);
    a.fill(0.25);
    b.fill(-0.5);
    c.fill(1.75);
    initial.copy(c);
    za.fill({0.25, -0.125});
    zb.fill({-0.5, 0.25});
    zc.fill({1.75, -0.5});
    zinitial.copy(zc);

    Override limit(cap_key, 1);
    const int rc = ozaki_metal_dgemm_fastmm(ctx, m, n, k, 1, a, k, b, n, 1, c, n, 16, Auto, nullptr);
    const int zrc = ozaki_metal_zgemm_2m_fastmm(ctx, m, n, k, z_one, za, k, zb, n, z_one,
                                                 zc, n, 18, Auto, nullptr);
    require(rc == -2 && zrc == -2, "infeasible standard fallback rc=%d/%d expected=-2", rc, zrc);
    require(c.matches(initial) && zc.matches(zinitial), "infeasible standard fallback changed C");
}

static void test_cross_pool_retention(Context ctx) {
    Square<double> d(Storage::Offset);
    Square<Z> z(Storage::Offset);
    d.fill(1, 1, 1);
    z.fill(z_one, z_one, z_one);

    // Warm both pools with smaller, unbudgeted products before alternating
    // between real and complex fallback on this same context.
    auto opts = Api<double>::options();
    auto zopts = Api<Z>::options();
    constexpr int n = 128;
    require(!ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    n, n, n, 1, d.a, n, d.b, n, 0, d.c, n, &opts, nullptr) &&
            !ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    n, n, n, z_one, z.a, n, z.b, n, z_zero, z.c, n, &zopts, nullptr) &&
            ozaki_metal_standard_workspace_bytes_for_test(ctx) && ozaki_metal_zgemm_workspace_bytes_for_test(ctx),
            "both unbudgeted pools must be warm");

    Override limit(cap_key, 1);
    for (int step = 0; step < 3; ++step) {
        Info info{};
        const int rc = step == 1 ? z.fastmm(ctx, z_one, z_zero, Auto, &info)
                                 : d.fastmm(ctx, 1, 0, Auto, &info);
        const auto real = ozaki_metal_standard_workspace_bytes_for_test(ctx);
        const auto complex = ozaki_metal_zgemm_workspace_bytes_for_test(ctx);
        const auto cached = ozaki_smirnov_cached_workspace_bytes_for_test();
        const auto errors = step == 1 ? z.c.mismatches({512, 0}) : d.c.mismatches(512);
        require(!rc && !errors && !info.tensor_rank && info.total_workspace_bytes > 0 &&
                info.total_workspace_bytes <= MiB && !real && !complex && real + complex + cached <= MiB,
                "cross-pool step=%d rc=%d errors=%zu rank=%d report=%llu real=%llu z=%llu cached=%llu",
                step, rc, errors, info.tensor_rank, info.total_workspace_bytes, real, complex, cached);
    }
}

template<class T>
struct Worker {
    Context ctx;
    Square<T> &x;
    T expected;
    int last_rc = 0;
    bool failed = false;
    uint64_t max_reported = 0;

    static void *run(void *opaque) {
        auto &job = *static_cast<Worker *>(opaque);
        for (int trial = 0; trial < 6; ++trial) {
            Info info{};
            job.last_rc = job.x.fastmm(job.ctx, Api<T>::one, T{}, Auto, &info);
            job.max_reported = std::max(job.max_reported, info.total_workspace_bytes);
            const auto errors = job.x.c.mismatches(job.expected);
            if (job.last_rc || errors || info.tensor_rank || !info.total_workspace_bytes ||
                info.total_workspace_bytes > MiB) {
                job.failed = true;
                break;
            }
        }
        return nullptr;
    }
};

struct Sampler {
    Context ctx;
    std::atomic<bool> stop{false};
    uint64_t max_sum = 0, samples = 0, nonzero = 0, overflows = 0, both = 0;

    static void *run(void *opaque) {
        auto &s = *static_cast<Sampler *>(opaque);
        while (!s.stop.load(std::memory_order_acquire)) {
            uint64_t real = 0, complex = 0, peak = 0;
            ozaki_metal_live_workspace_snapshot_for_test(s.ctx, &real, &complex, &peak);
            const auto sum = real + complex;
            s.max_sum = std::max(s.max_sum, sum);
            ++s.samples;
            s.nonzero += sum > 0;
            s.overflows += sum > MiB;
            s.both += real > 0 && complex > 0;
            usleep(50);
        }
        return nullptr;
    }
};

static void test_concurrent_fallback(Context ctx) {
    Square<double> d(Storage::Offset);
    Square<Z> z(Storage::Offset);
    d.fill(1, 1, 0);
    z.fill(z_one, z_one, z_zero);
    ozaki_metal_trim_workspace(ctx);
    ozaki_metal_reset_live_workspace_peak_for_test(ctx);

    Worker<double> real{ctx, d, 512};
    Worker<Z> complex{ctx, z, {512, 0}};
    Sampler sampler{ctx};
    {
        Override limit(cap_key, 1);
        pthread_t ts, td, tz;
        const int cs = pthread_create(&ts, nullptr, Sampler::run, &sampler);
        const int cd = pthread_create(&td, nullptr, Worker<double>::run, &real);
        const int cz = pthread_create(&tz, nullptr, Worker<Z>::run, &complex);
        if (!cd) pthread_join(td, nullptr);
        if (!cz) pthread_join(tz, nullptr);
        sampler.stop.store(true, std::memory_order_release);
        if (!cs) pthread_join(ts, nullptr);
        require(!cs && !cd && !cz, "create sampler and workers rc=%d/%d/%d", cs, cd, cz);
    }
    uint64_t live_d = 0, live_z = 0, peak = 0;
    ozaki_metal_live_workspace_snapshot_for_test(ctx, &live_d, &live_z, &peak);
    const auto retained_d = ozaki_metal_standard_workspace_bytes_for_test(ctx);
    const auto retained_z = ozaki_metal_zgemm_workspace_bytes_for_test(ctx);
    require(!real.failed && !complex.failed && !sampler.overflows && !sampler.both && sampler.max_sum <= MiB &&
            peak > 0 && peak <= MiB && !live_d && !live_z && !retained_d && !retained_z,
            "concurrent real=%d(rc=%d max=%llu) z=%d(rc=%d max=%llu) sampler=%llu/%llu max=%llu "
            "overflows=%llu both=%llu peak=%llu live=(%llu,%llu) retained=(%llu,%llu)",
            real.failed, real.last_rc, real.max_reported, complex.failed, complex.last_rc, complex.max_reported,
            sampler.nonzero, sampler.samples, sampler.max_sum, sampler.overflows, sampler.both,
            peak, live_d, live_z, retained_d, retained_z);
}

static void test_context_isolation() {
    struct TrimSolverOnExit {
        ~TrimSolverOnExit() { ozaki_zsolver_trim_workspace(); }
    } trim;
    auto source = make_context("performance");
    auto other = make_context("balanced");
    constexpr int sn = 1024, n = 512;
    Buffer<Z> identity(sn * sn, Storage::Zeroed), rhs(sn, Storage::Zeroed);
    Square<Z> z(Storage::Offset);
    for (int i = 0; i < sn; ++i) identity[i * sn + i] = rhs[i] = z_one;
    z.fill(z_one, z_one, z_zero);
    ozaki_zir_options_t solve;
    ozaki_zir_options_init(&solve);
    solve.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
    const int solver_rc = ozaki_metal_zposv_ir(source.get(), sn, 1, identity, sn, rhs, sn, &solve, nullptr);
    const auto before = ozaki_zsolver_cached_workspace_bytes_for_test();

    // Warm FastMM on the source, then restrict only the other context.
    Square<double> d(Storage::Offset);
    d.fill(1, 1, 0);
    require(!ozaki_metal_dgemm_fastmm(source.get(), 256, 256, 256, 1, d.a, 256, d.b, 256, 0,
                                      d.c, 256, 16, Auto, nullptr), "warm FastMM cache");
    const auto fast_before = ozaki_smirnov_cached_workspace_bytes_for_test();
    const auto opts = Api<double>::options();
    const int rc = ozaki_metal_dgemm_blas_budgeted(other.get(), OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n, n, n, 1, d.a, n, d.b, n, 0, d.c, n, &opts, MiB, nullptr);
    const auto fast_after = ozaki_smirnov_cached_workspace_bytes_for_test();
    const auto after_d = ozaki_zsolver_cached_workspace_bytes_for_test();
    Info info{};
    int zrc;
    {
        Override limit(cap_key, 1);
        zrc = z.fastmm(other.get(), z_one, z_zero, Auto, &info);
    }
    const auto after_z = ozaki_zsolver_cached_workspace_bytes_for_test();
    const auto errors = z.c.mismatches({n, 0}) + d.c.mismatches(n);
    require(!solver_rc && !rc && !zrc && !errors && !info.tensor_rank && info.total_workspace_bytes <= MiB &&
            before > 0 && after_d == before && after_z == before && fast_before > 0 && fast_after == fast_before,
            "context isolation rc=%d/%d/%d errors=%zu rank=%d ws=%llu solver=%llu/%llu/%llu fastmm=%llu/%llu",
            solver_rc, rc, zrc, errors, info.tensor_rank, info.total_workspace_bytes,
            before, after_d, after_z, fast_before, fast_after);
}

// A failed NoCopy wrap must either fit a staged plan within budget or
// return -2 before touching C. The two APIs report workspace differently.
static void test_nocopy(Context ctx) {
    constexpr int n = 512;
    constexpr double expected = n * 0.125 + 0.125;
    Square<double> d(Storage::Aligned);
    Square<Z> z(Storage::Aligned);
    d.a.fill(0.25);
    d.b.fill(0.5);
    z.a.fill({0.25, 0});
    z.b.fill({0.5, 0});
    {
        Override limit(cap_key, 1);
        for (int fail : {0, 1}) {
            ozaki_metal_trim_workspace(ctx);
            ozaki_metal_set_fail_nocopy_wrap_for_test(fail);
            d.c.fill(0.125);
            Info info{};
            const int rc = d.fastmm(ctx, 1, 1, Auto, &info);
            ozaki_metal_set_fail_nocopy_wrap_for_test(0);
            const auto retained = ozaki_metal_standard_workspace_bytes_for_test(ctx);
            const auto errors = d.c.mismatches(rc ? 0.125 : expected);
            require(!rc && !errors && info.total_workspace_bytes > 0 &&
                    info.total_workspace_bytes <= MiB && !retained,
                    "DGEMM NoCopy fail=%d rc=%d errors=%zu report=%llu retained=%llu",
                    fail, rc, errors, info.total_workspace_bytes, retained);
        }
    }
    auto opts = Api<double>::options();
    d.c.fill(0.125);
    ozaki_metal_set_fail_nocopy_wrap_for_test(1);
    const int oom = ozaki_metal_dgemm_blas_budgeted(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n, n, n, 1, d.a, n, d.b, n, 1, d.c, n, &opts, 64ULL << 10, nullptr);
    ozaki_metal_set_fail_nocopy_wrap_for_test(0);
    const auto errors = d.c.mismatches(0.125);
    require(oom == -2 && !errors && !ozaki_metal_standard_workspace_bytes_for_test(ctx),
            "DGEMM NoCopy failure 64 KiB rc=%d errors=%zu", oom, errors);

    auto zopts = Api<Z>::options();
    auto budgeted = [&](uint64_t cap, ozaki_metal_zgemm_info_t *info) {
        return ozaki_metal_zgemm_blas_budgeted(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            n, n, n, z_one, z.a, n, z.b, n, z_one, z.c, n, &zopts, cap, info);
    };
    for (uint64_t cap : {MiB, 2 * MiB, 3 * MiB}) {
        for (int fail : {0, 1}) {
            ozaki_metal_trim_workspace(ctx);
            ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(fail);
            z.c.fill({0.125, 0});
            ozaki_metal_zgemm_info_t info{};
            const int rc = budgeted(cap, &info);
            ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(0);
            const auto retained = ozaki_metal_zgemm_workspace_bytes_for_test(ctx);
            const auto wrong = z.c.mismatches({rc ? 0.125 : expected, 0});
            const auto &p = info.profile;
            require(!rc && !wrong && p.workspace_bytes > 0 && p.workspace_bytes <= cap &&
                    !p.workspace_reserved_bytes && !retained,
                    "Z2M NoCopy cap=%llu fail=%d rc=%d errors=%zu report=%llu reserved=%llu retained=%llu",
                    cap, fail, rc, wrong, p.workspace_bytes, p.workspace_reserved_bytes, retained);
        }
    }
    z.c.fill({0.125, -0.25});
    ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(1);
    const int zoom = budgeted(128ULL << 10, nullptr);
    ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(0);
    const auto zerrors = z.c.mismatches({0.125, -0.25});
    require(zoom == -2 && !zerrors && !ozaki_metal_zgemm_workspace_bytes_for_test(ctx),
            "Z2M NoCopy failure 128 KiB rc=%d errors=%zu", zoom, zerrors);
}

static void test_timestamp_headroom(Context ctx) {
    // Only the allocation is padded. Each 200x200 active span needs staging,
    // leaving less than 32 KiB for counters on both 32 and 64 tiles.
    constexpr int n = 200;
    constexpr size_t rounded = ((n * n * sizeof(double) + page - 1) / page) * page / sizeof(double);
    Buffer<double> a(rounded, Storage::Aligned), b(rounded, Storage::Aligned);
    Buffer<double> ref(rounded, Storage::Aligned), got(rounded, Storage::Aligned);
    random_matrix(a, n, n, n);
    random_matrix(b, n, n, n);
    ref.fill(0);
    got.fill(0);
    const auto opts = Api<double>::options();
    require(!ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    n, n, n, 1, a, n, b, n, 0, ref, n, &opts, nullptr),
            "timestamp headroom reference");
    ozaki_smirnov_trim_workspace(ctx);
    Override limit(cap_key, 2);
    auto run = [&](Info *info) {
        return ozaki_metal_dgemm_fastmm(ctx, n, n, n, 1, a, n, b, n, 0, got, n, 16, Winograd, info);
    };
    auto unprofiled = [&](const char *state) {
        const int rc = run(nullptr);
        const auto diffs = rc ? 0 : bit_differences(ref, got, square(n));
        require(!rc && !diffs, "%s unprofiled 2 MiB rc=%d diffs=%zu", state, rc, diffs);
    };
    unprofiled("cold");
    limit.set(4);
    Info profiled{};
    require(!run(&profiled), "allocate counters under 4 MiB");
    got.fill(0);
    limit.set(2);
    unprofiled("warm");
}

template<class T>
static void test_estimator(Context ctx) {
    constexpr int n = 512, s = Api<T>::moduli;
    constexpr bool z = std::is_same_v<T, Z>;
    auto estimate = [&](Algo algo) {
        return ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, n, n, n, s, z, algo);
    };
    auto check = [&](const char *plan, bool delegated = false) {
        const auto bytes = estimate(Auto);
        const Info p = compare(ctx, square(n), Api<T>::one, T{}, s, true, Auto);
        require(bytes == p.peak_scratch_bytes && (delegated ? !bytes : bytes > 0),
                "%s scratch %s estimate=%llu actual=%llu", Api<T>::name, plan, bytes, p.peak_scratch_bytes);
    };
    check("unblocked");
    {
        Override limit(cap_key, z ? 18 : 8);
        check("narrow waves");
    }
    if constexpr (!z) {
        Override block(block_key, 256);
        check("blocked");
    }
    Override limit(cap_key, 1);
    check("standard fallback", true);
    require(!estimate(Winograd), "%s infeasible Winograd must estimate zero", Api<T>::name);
}

static void test_workspace_contracts(Context ctx) {
    test_narrow_waves<double>(ctx, 14, 14, -1, 1);
    test_narrow_waves<double>(ctx, 16, 15, -1, 1);
    test_narrow_waves(ctx, 15, 28, z_alpha, z_beta);
    test_narrow_waves(ctx, 18, 34, z_alpha, z_beta);
    puts("[PASS] FastMM narrow Winograd waves within cap");

    test_forced_blocks(ctx);
    test_automatic_blocks(ctx);
    test_late_tiles(ctx, Storage::Heap);
    test_late_tiles(ctx, Storage::Aligned);
    puts("[PASS] FastMM blocked products, odd tails and pre-write finite checks");
    test_standard_fallback(ctx);
    test_performance_profile();
    puts("[PASS] FastMM standard delegation, explicit rejection and performance profile");

    // Keep this context alive through all cache, budget and estimator checks.
    auto balanced = make_context("balanced");
    Context shared = balanced.get();
    TrimFastmmOnExit trim{shared};
    test_cached_slots<double>(shared, {
        {256, 64, 64, 5}, {128, 512, 128, 3}, {192, 512, 64, 3}, {256, 64, 64, 5},
        {128, 512, 128, 3}, {256, 64, 512, 1}, {64, 256, 64, 1}
    });
    test_cached_slots<Z>(shared, {
        {256, 64, 64, 6}, {64, 256, 128, 4}, {256, 64, 64, 6}, {64, 256, 128, 4}
    });
    test_live_budget("balanced");
    test_live_budget("background");
    // Direct BLAS uses the original context, unlike the FastMM fallback checks.
    test_direct_budget(ctx, Storage::Offset);
    test_direct_budget(ctx, Storage::Aligned);
    test_infeasible_fallback(shared);
    test_cross_pool_retention(shared);
    test_concurrent_fallback(shared);
    test_context_isolation();
    test_nocopy(shared);
    test_timestamp_headroom(shared);
    test_estimator<double>(shared);
    test_estimator<Z>(shared);
    puts("[PASS] FastMM cache, concurrent pools, NoCopy, counters and scratch estimates");
}

int main(int argc, char **argv) {
    const bool plans = argc == 2 && !strcmp(argv[1], "--plan-only");
    const bool profiles = argc == 2 && !strcmp(argv[1], "--resource-profile-only");
    const bool caps = argc == 2 && !strcmp(argv[1], "--memcap-only");
    if (argc > 1 && !plans && !profiles && !caps) {
        fprintf(stderr, "Usage: %s [--plan-only|--resource-profile-only|--memcap-only]\n", argv[0]);
        return 2;
    }
    unsetenv("OZAKI_FASTMM_ALGO");
    unsetenv(cap_key);
    unsetenv(block_key);
    unsetenv("OZAKI_METAL_PANEL_TILED");
    if (test_plans()) return 1;
    if (plans) return 0;
    if (!ozaki_metal_is_available()) {
        puts("SKIP: No Metal device available");
        return 0;
    }
    try {
        if (profiles) {
            test_profile_slices();
            return 0;
        }
        auto ctx = make_context();
        TrimFastmmOnExit trim{ctx.get()};
        if (!caps) {
            test_safety<double>(ctx.get());
            test_safety<Z>(ctx.get());
            test_view_contract(ctx.get());
            test_parity(ctx.get());
        }
        test_workspace_contracts(ctx.get());
        if (!caps) test_profile_slices();
        return 0;
    } catch (const Failure &) {
        return 1;
    }
}
