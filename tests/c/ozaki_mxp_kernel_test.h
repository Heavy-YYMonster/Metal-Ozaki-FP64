#ifndef OZAKI_MXP_KERNEL_TEST_H
#define OZAKI_MXP_KERNEL_TEST_H

#include "ozaki_mxp_test.h"

extern "C" {
int ozaki_mxp_gemm_f32_for_test(ozaki_metal_ctx_t *, int prec, int m, int n, int k, float alpha,
    const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc);
int ozaki_mxp_syrk_lower_f32_for_test(ozaki_metal_ctx_t *, int prec, int n, int k, float alpha,
    const float *a, int lda, float beta, float *c, int ldc);
int ozaki_zmxp_gemm_planar_for_test(ozaki_metal_ctx_t *, int prec, int use_3m, int conj_b,
    int m, int n, int k, float alpha, const float *ar, const float *ai, int lda,
    const float *br, const float *bi, int ldb, float beta, float *cr, float *ci, int ldc, int *used_3m);
int ozaki_zmxp_cherk_lower_planar_for_test(ozaki_metal_ctx_t *, int prec, int use_3m, int n, int k,
    float alpha, const float *ar, const float *ai, int lda, float beta, float *cr, float *ci, int ldc,
    int *used_3m);
}

namespace mxp_test {

inline float nan32(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

struct Planes {
    int rows, cols, ld;
    std::vector<float> re, im;

    Planes(bool z, int m, int n, int pad = 0)
        : rows(m), cols(n), ld(m + pad), re(ld * n), im(z ? ld * n : 0) {}

    double imag(int i) const { return im.empty() ? 0 : im[i]; }

    void fill(uint64_t &s, double scale = 1, double imag_scale = 1) {
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < rows; ++i) {
                re[j * ld + i] = float(scale * uniform(s));
                if (!im.empty()) im[j * ld + i] = float(scale * imag_scale * uniform(s));
            }
        }
    }

    void poison() {
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < rows; ++i) {
                re[j * ld + i] = nan32(0x7FC12345u);
                if (!im.empty()) im[j * ld + i] = nan32(0x7FC54321u);
            }
        }
    }
};

// All cases call one of AB, C-AB or lower(C-AA^H). For complex matrices
// B may be stored conjugate-transposed. Compute the reference independently.
enum class Product { AB, SubtractAB, Lower };

inline double product_error(const Planes &a, const Planes &b, const Planes &c, const Planes &initial,
                            Product op, bool conj_b, double floor, bool imag_only = false) {
    double peak = 0, error = 0;
    const bool lower = op == Product::Lower;
    for (int j = 0; j < c.cols; ++j) {
        if (lower) {
            const int start = j * c.ld;
            const size_t bytes = j * sizeof(float);
            CHECK(!memcmp(c.re.data() + start, initial.re.data() + start, bytes),
                  "real upper triangle changed in column %d", j);
            if (!c.im.empty()) {
                CHECK(!memcmp(c.im.data() + start, initial.im.data() + start, bytes),
                      "imaginary upper triangle changed in column %d", j);
                CHECK(c.im[start + j] == 0, "nonzero imaginary diagonal at %d", j);
            }
        }
        for (int i = lower ? j : 0; i < c.rows; ++i) {
            const int at = j * c.ld + i;
            double rr = op == Product::AB ? 0 : initial.re[at];
            double ri = (op == Product::AB || (lower && i == j)) ? 0 : initial.imag(at);
            for (int k = 0; k < a.cols; ++k) {
                const int x = k * a.ld + i, y = conj_b ? k * b.ld + j : j * b.ld + k;
                const double ar = a.re[x], ai = a.imag(x);
                const double br = b.re[y], bi = conj_b ? -b.imag(y) : b.imag(y);
                const double dr = ar * br - ai * bi, di = ar * bi + ai * br;
                rr += op == Product::AB ? dr : -dr;
                if (!lower || i != j) ri += op == Product::AB ? di : -di;
            }
            const double gr = c.re[at], gi = c.imag(at);
            // NaN would otherwise disappear in the maximum reduction.
            if (!std::isfinite(gr) || !std::isfinite(gi) || !std::isfinite(rr) || !std::isfinite(ri))
                return INFINITY;
            const double e = imag_only ? std::abs(gi - ri) : std::hypot(gr - rr, gi - ri);
            const double ref = imag_only ? std::abs(ri) : std::hypot(rr, ri);
            error = std::max(error, e);
            peak = std::max(peak, ref);
        }
    }
    return error / (peak + floor);
}

inline int gemm(Context *ctx, int prec, bool three, bool conj_b, const Planes &a, const Planes &b,
                Planes &c, bool subtract, int &used) {
    const float alpha = subtract ? -1 : 1, beta = subtract ? 1 : 0;
    if (c.im.empty())
        return ozaki_mxp_gemm_f32_for_test(ctx, prec, c.rows, c.cols, a.cols, alpha, a.re.data(),
                                          a.ld, b.re.data(), b.ld, beta, c.re.data(), c.ld);
    return ozaki_zmxp_gemm_planar_for_test(ctx, prec, three, conj_b, c.rows, c.cols, a.cols, alpha,
        a.re.data(), a.im.data(), a.ld, b.re.data(), b.im.data(), b.ld, beta,
        c.re.data(), c.im.data(), c.ld, &used);
}

inline void test_products(Context *ctx, bool z, int prec, bool three, bool conj_b, double tol, uint64_t &s) {
    constexpr int shapes[][3] = {{1,1,1}, {7,13,5}, {63,65,31}, {128,192,64}, {257,131,97}};
    for (auto [m, n, k] : shapes) {
        Planes a(z, m, k, 3), b(z, conj_b ? n : k, conj_b ? k : n, 5), c(z, m, n, 7);
        a.fill(s);
        b.fill(s);
        c.fill(s, 2);
        const auto initial = c;
        int used = -1;
        const int rc = gemm(ctx, prec, three, conj_b, a, b, c, true, used);
        CHECK(rc == 0, "GEMM prec=%d 3M=%d conj=%d %dx%dx%d rc=%d", prec, three, conj_b, m, n, k, rc);
        if (z && m >= 7 && n >= 7) CHECK(used == three, "requested 3M=%d, got %d", three, used);
        const double error = product_error(a, b, c, initial, Product::SubtractAB, conj_b, k);
        CHECK(error < tol, "GEMM prec=%d 3M=%d conj=%d %dx%dx%d error %.3e",
              prec, three, conj_b, m, n, k, error);
        c.poison();
        CHECK(gemm(ctx, prec, three, conj_b, a, b, c, false, used) == 0, "beta=0 GEMM prec=%d", prec);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i)
                CHECK(std::isfinite(c.re[j * c.ld + i]) && std::isfinite(c.imag(j * c.ld + i)),
                      "beta=0 NaN leak at (%d,%d)", i, j);
        }
    }
}

inline void test_overflow(Context *ctx, bool z, uint64_t &s) {
    Planes a(z, 131, 65), b(z, 65, 129), c(z, 131, 129);
    a.fill(s, 5e6);
    b.fill(s, 2e6);
    if (!z) c.fill(s, 1e14);
    const auto initial = c;
    int used = -1;
    const int rc = gemm(ctx, F16, z, false, a, b, c, !z, used);
    CHECK(!rc && (!z || used == 1), "FP16 overflow rc=%d used_3m=%d", rc, used);
    const auto op = z ? Product::AB : Product::SubtractAB;
    const double error = product_error(a, b, c, initial, op, false, 1);
    CHECK(error < (z ? 5e-3 : 3e-3), "inputs beyond FP16 range, error %.3e", error);
    if (!z) return;

    // The imaginary component is 20 bits smaller. Check its own error
    // against 4M so the real component cannot hide a 3M cancellation.
    a.fill(s, 1, 1e-6);
    b.fill(s, 1, 1e-6);
    used = -1;
    CHECK(!gemm(ctx, F16, true, false, a, b, c, false, used) && used == 0, "expected guarded 4M");
    const double imag = product_error(a, b, c, initial, Product::AB, false, 1e-12, true);
    CHECK(imag < 5e-3, "4M imaginary error %.3e", imag);
}

inline void test_rank_k(Context *ctx, bool z, int n, int prec, bool three, double tol, uint64_t &s) {
    const int k = 67;
    const double scale = prec == F16 ? 5e6 : 1;
    const double base = scale * scale * k;
    Planes a(z, n, k), c(z, n, n, 4);
    a.fill(s, scale);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int at = j * c.ld + i;
            if (i < j) {
                c.re[at] = nan32(0x7FC01000u + i * 257 + j);
                if (z) c.im[at] = nan32(0x7FC08000u + i * 193 + j);
            } else if (!z) {
                c.re[at] = float(base * (i == j ? 2 : 0.25) * (0.5 + 0.5 * uniform(s)));
            } else if (i == j) {
                c.re[at] = float(base * 4);
                c.im[at] = 123; // CHERK must write zero here.
            } else {
                c.re[at] = float(base * 0.25 * uniform(s));
                c.im[at] = float(base * 0.25 * uniform(s));
            }
        }
    }
    const auto initial = c;
    int used = -1;
    const int rc = z
        ? ozaki_zmxp_cherk_lower_planar_for_test(ctx, prec, three, n, k, -1, a.re.data(), a.im.data(),
                                               n, 1, c.re.data(), c.im.data(), c.ld, &used)
        : ozaki_mxp_syrk_lower_f32_for_test(ctx, prec, n, k, -1, a.re.data(), n, 1, c.re.data(), c.ld);
    CHECK(!rc, "rank-k prec=%d n=%d 3M=%d rc=%d", prec, n, three, rc);
    const double error = product_error(a, a, c, initial, Product::Lower, true, scale * scale);
    CHECK(error < tol, "rank-k prec=%d n=%d 3M=%d error %.3e", prec, n, three, error);
}

template<class T>
void test_direct_kernels(Context *ctx) {
    constexpr bool z = is_z<T>;
    uint64_t s = 0x123456789ABCDEF0ULL;
    const int bf16 = Api<T>::bf16(ctx), fp8 = z ? 0 : Api<T>::fp8(ctx);
    CHECK(bf16 >= 0 && fp8 >= 0, "kernel capability probes");
    struct Format { int prec; double tol; };
    const Format formats[] = {{F32, z ? 2e-5 : 1e-5}, {F16, z ? 5e-3 : 3e-3},
                              {BF16, z ? 3e-2 : 2e-2}, {F8, 9e-2}};
    for (auto [prec, tol] : formats) {
        if (z && prec == F8) continue; // Complex FP8 is exercised by both solvers.
        if ((prec == BF16 && !bf16) || (prec == F8 && !fp8)) {
            float a = 1, b = 1, c = 0;
            int used = -1;
            const int rc = z
                ? ozaki_zmxp_gemm_planar_for_test(ctx, prec, 1, 0, 1, 1, 1, 1, &a, &a, 1, &b, &b, 1,
                                                  0, &c, &c, 1, &used)
                : ozaki_mxp_gemm_f32_for_test(ctx, prec, 1, 1, 1, 1, &a, 1, &b, 1, 0, &c, 1);
            CHECK(rc == 1 && c == 0, "unsupported precision %d rc=%d", prec, rc);
            continue;
        }
        for (int three = 0; three <= int(z); ++three)
            for (int conj = 0; conj <= int(z); ++conj)
                test_products(ctx, z, prec, three, conj, tol, s);
    }
    test_overflow(ctx, z, s);
    for (int n : {1, 7, 63, 64, 65, 130, 256}) {
        for (auto [prec, tol] : formats) {
            if (prec != F32 && prec != F16) continue;
            for (int three = 0; three <= int(z); ++three)
                test_rank_k(ctx, z, n, prec, three, tol, s);
        }
    }
}

} // namespace mxp_test
#endif
