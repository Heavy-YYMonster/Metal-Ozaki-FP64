/* The BLAS provider may retry on a partly updated output after a GPU error.
 * Inject a failed first tile without a device. Check the original input to
 * the retry, including strided views with nontrivial padding. */
#include "../../csrc/interpose/ozaki_interpose_common.h"

typedef ozaki_complex64_t Z;
static int calls, result;

static void gemm_init(ozaki_metal_gemm_options_t *opts) {
    *opts = (ozaki_metal_gemm_options_t){0};
}

static int write_tile(ozaki_metal_ctx_t *ctx, ozaki_order_t order, ozaki_transpose_t ta,
                      ozaki_transpose_t tb, int m, int n, int k, double alpha, const double *a,
                      int lda, const double *b, int ldb, double beta, double *c, int ldc,
                      const ozaki_metal_gemm_options_t *opts, ozaki_metal_gemm_info_t *info) {
    (void)ctx; (void)order; (void)ta; (void)tb; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)opts; (void)info;
    ++calls;
    c[0] = c[ldc + 1] = -1.0;
    return result;
}

static int write_ztile(ozaki_metal_ctx_t *ctx, int order, int ta, int tb, int m, int n, int k,
                       Z alpha, const Z *a, int lda, const Z *b, int ldb, Z beta, Z *c, int ldc,
                       const ozaki_metal_zgemm_options_t *opts, ozaki_metal_zgemm_info_t *info) {
    (void)ctx; (void)order; (void)ta; (void)tb; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)opts; (void)info;
    ++calls;
    c[0] = c[ldc + 1] = (Z){-1.0, -2.0};
    return result;
}

static int check(int z, int order, int padding, Z beta, int status) {
    const Z one = {1, 0};
    Z a[16] = {0}, b[16] = {0}, complex_c[16], complex_expected[16];
    double real_c[16], real_expected[16];
    void *c = z ? (void *)complex_c : (void *)real_c;
    const int m = 2, n = 3, k = 2, ldc = (order == OZAKI_ROW_MAJOR ? n : m) + padding;
    for (int i = 0; i < 16; ++i) {
        complex_expected[i] = complex_c[i] = (Z){i + 1, i + 2};
        real_expected[i] = real_c[i] = i + 1;
    }
    /* A successful call keeps its writes. With beta=0 a retry overwrites
     * every element, so neither saving nor restoring C is needed. */
    if (!status || (beta.re == 0 && beta.im == 0)) {
        if (z) complex_expected[0] = complex_expected[ldc + 1] = (Z){-1.0, -2.0};
        else real_expected[0] = real_expected[ldc + 1] = -1;
    }
    result = status;
    calls = 0;
    const int trans = oz_ip_trans('N');
    const int ok = oz_ip_try_gemm("retry", z, order, trans, trans, m, n, k,
                                  &one, a, 4, b, 4, &beta, c, ldc);
    return ok == !status && calls == 1 &&
           !memcmp(real_c, real_expected, sizeof(real_c)) &&
           !memcmp(complex_c, complex_expected, sizeof(complex_c));
}

int main(void) {
    setenv("OZAKI_EMULATE_FP64", "1", 1);
    setenv("OZAKI_MIN_FLOPS", "1", 1);
    g_ozaki_ip_rt.gemm_options_init = gemm_init;
    g_ozaki_ip_rt.dgemm_blas = write_tile;
    g_ozaki_ip_rt.zgemm_blas = write_ztile;
    atomic_store(&g_ozaki_ip_state, 1);
    const Z betas[] = {{-0., 0}, {1., 0}, {-0.25, 0}, {0, 0.5}};
    for (int z = 0; z < 2; ++z)
        for (int layout = 0; layout < 2; ++layout)
            for (int pad = 0; pad <= 2; pad += 2)
                for (int i = 0; i < 3 + z; ++i)
                    for (int rc = -3; rc <= 0; rc += 3) {
                        const int order = layout ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR;
                        if (!check(z, order, pad, betas[i], rc)) {
                            fprintf(stderr, "retry z=%d order=%d pad=%d beta=%d rc=%d\n", z, order, pad, i, rc);
                            return 1;
                        }
                    }
    puts("BLAS retry input preserved (56 cases)");
    return 0;
}
