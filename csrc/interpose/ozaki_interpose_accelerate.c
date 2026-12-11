/*
 * Optional Apple Accelerate DYLD_INTERPOSE drop-in library.
 *
 * Linked against -framework Accelerate ONLY in this standalone optional dylib
 * (libmetal_ozaki_interpose_accelerate.dylib). Core libmetal_ozaki_core.dylib and
 * libmetal_ozaki.dylib NEVER link Accelerate.framework.
 *
 * Covers macOS Accelerate vecLib/libBLAS symbols verified against macOS SDK
 * (Accelerate/vecLib cblas_new.h, cblas.h, blas_new.h, fortran_blas.h,
 * and libBLAS.tbd):
 *   - cblas_dgemm$NEWLAPACK, cblas_dgemm$NEWLAPACK$ILP64, cblas_dgemm
 *   - cblas_zgemm$NEWLAPACK, cblas_zgemm$NEWLAPACK$ILP64, cblas_zgemm
 *   - dgemm$NEWLAPACK,       dgemm$NEWLAPACK$ILP64,       dgemm_
 *   - zgemm$NEWLAPACK,       zgemm$NEWLAPACK$ILP64,       zgemm_
 */

#include "ozaki_interpose_common.h"

_Static_assert(sizeof(int) == 4, "LP64 int must be 32-bit");
_Static_assert(sizeof(long) == 8, "ILP64 long must be 64-bit on macOS arm64/x86_64");

#define OZAKI_DYLD_INTERPOSE(_replacement, _replacee)                       \
    __attribute__((used)) static struct {                                   \
        const void *replacement;                                            \
        const void *replacee;                                               \
    } _ozaki_interpose_##_replacement                                       \
        __attribute__((section("__DATA,__interpose"))) = {                  \
            (const void *)(unsigned long)&_replacement,                     \
            (const void *)(unsigned long)&_replacee                         \
        }

/* ============================================================================
 * Exact Apple Accelerate libBLAS Symbol Declarations
 * ============================================================================ */

/* CBLAS DGEMM: NEWLAPACK (LP64), NEWLAPACK$ILP64 (ILP64), legacy */
extern void oz_real_cblas_dgemm_newlapack(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
    __asm("_cblas_dgemm$NEWLAPACK");

extern void oz_real_cblas_dgemm_ilp64(
    int Order, int TransA, int TransB,
    long M, long N, long K,
    double alpha, const double *A, long lda,
    const double *B, long ldb,
    double beta, double *C, long ldc)
    __asm("_cblas_dgemm$NEWLAPACK$ILP64");

extern void oz_real_cblas_dgemm_legacy(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
    __asm("_cblas_dgemm");

/* CBLAS ZGEMM: NEWLAPACK (LP64), NEWLAPACK$ILP64 (ILP64), legacy */
extern void oz_real_cblas_zgemm_newlapack(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
    __asm("_cblas_zgemm$NEWLAPACK");

extern void oz_real_cblas_zgemm_ilp64(
    int Order, int TransA, int TransB,
    long M, long N, long K,
    const void *alpha, const void *A, long lda,
    const void *B, long ldb,
    const void *beta, void *C, long ldc)
    __asm("_cblas_zgemm$NEWLAPACK$ILP64");

extern void oz_real_cblas_zgemm_legacy(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
    __asm("_cblas_zgemm");

/*
 * Fortran BLAS DGEMM / ZGEMM:
 * - blas_new.h declares void dgemm_(...) __LAPACK_ALIAS(dgemm) which resolves
 *   to _dgemm$NEWLAPACK (LP64) and _dgemm$NEWLAPACK$ILP64 (ILP64).
 * - fortran_blas.h declares legacy int dgemm_(...) / int zgemm_(...).
 */
extern void oz_real_dgemm_newlapack(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc)
    __asm("_dgemm$NEWLAPACK");

extern void oz_real_dgemm_ilp64(
    const char *transa, const char *transb,
    const long *m, const long *n, const long *k,
    const double *alpha, const double *a, const long *lda,
    const double *b, const long *ldb,
    const double *beta, double *c, const long *ldc)
    __asm("_dgemm$NEWLAPACK$ILP64");

extern int oz_real_dgemm_legacy(
    char *transa, char *transb,
    int *m, int *n, int *k,
    double *alpha, double *a, int *lda,
    double *b, int *ldb,
    double *beta, double *c, int *ldc)
    __asm("_dgemm_");

extern void oz_real_zgemm_newlapack(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc)
    __asm("_zgemm$NEWLAPACK");

extern void oz_real_zgemm_ilp64(
    const char *transa, const char *transb,
    const long *m, const long *n, const long *k,
    const void *alpha, const void *a, const long *lda,
    const void *b, const long *ldb,
    const void *beta, void *c, const long *ldc)
    __asm("_zgemm$NEWLAPACK$ILP64");

extern int oz_real_zgemm_legacy(
    char *transa, char *transb,
    int *m, int *n, int *k,
    void *alpha, void *a, int *lda,
    void *b, int *ldb,
    void *beta, void *c, int *ldc)
    __asm("_zgemm_");

/* ============================================================================
 * Interposed CBLAS Wrappers
 * ============================================================================ */

static void oz_cblas_dgemm_newlapack(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_real_cblas_dgemm_newlapack(Order, TransA, TransB, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_dgemm("cblas_dgemm$NEWLAPACK", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_real_cblas_dgemm_newlapack(Order, TransA, TransB, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_cblas_dgemm_ilp64(
    int Order, int TransA, int TransB,
    long M, long N, long K,
    double alpha, const double *A, long lda,
    const double *B, long ldb,
    double beta, double *C, long ldc)
{
    if (g_ozaki_in_interpose) {
        oz_real_cblas_dgemm_ilp64(Order, TransA, TransB, M, N, K,
                                  alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_dgemm("cblas_dgemm$NEWLAPACK$ILP64", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_real_cblas_dgemm_ilp64(Order, TransA, TransB, M, N, K,
                                  alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_cblas_dgemm_legacy(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_real_cblas_dgemm_legacy(Order, TransA, TransB, M, N, K,
                                   alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_dgemm("cblas_dgemm", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_real_cblas_dgemm_legacy(Order, TransA, TransB, M, N, K,
                                   alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_cblas_zgemm_newlapack(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_real_cblas_zgemm_newlapack(Order, TransA, TransB, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_zgemm("cblas_zgemm$NEWLAPACK", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_real_cblas_zgemm_newlapack(Order, TransA, TransB, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_cblas_zgemm_ilp64(
    int Order, int TransA, int TransB,
    long M, long N, long K,
    const void *alpha, const void *A, long lda,
    const void *B, long ldb,
    const void *beta, void *C, long ldc)
{
    if (g_ozaki_in_interpose) {
        oz_real_cblas_zgemm_ilp64(Order, TransA, TransB, M, N, K,
                                  alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_zgemm("cblas_zgemm$NEWLAPACK$ILP64", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_real_cblas_zgemm_ilp64(Order, TransA, TransB, M, N, K,
                                  alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_cblas_zgemm_legacy(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_real_cblas_zgemm_legacy(Order, TransA, TransB, M, N, K,
                                   alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_zgemm("cblas_zgemm", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_real_cblas_zgemm_legacy(Order, TransA, TransB, M, N, K,
                                   alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

/* ============================================================================
 * Interposed Fortran BLAS Wrappers (ColMajor)
 * ============================================================================ */

static void oz_dgemm_newlapack(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_real_dgemm_newlapack(transa, transb, m, n, k,
                                alpha, a, lda, b, ldb, beta, c, ldc);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 0);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 0);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_dgemm("dgemm$NEWLAPACK", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         *alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         *beta, c, (int64_t)(*ldc))) {
        oz_real_dgemm_newlapack(transa, transb, m, n, k,
                                alpha, a, lda, b, ldb, beta, c, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_dgemm_ilp64(
    const char *transa, const char *transb,
    const long *m, const long *n, const long *k,
    const double *alpha, const double *a, const long *lda,
    const double *b, const long *ldb,
    const double *beta, double *c, const long *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_real_dgemm_ilp64(transa, transb, m, n, k,
                            alpha, a, lda, b, ldb, beta, c, ldc);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 0);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 0);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_dgemm("dgemm$NEWLAPACK$ILP64", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         *alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         *beta, c, (int64_t)(*ldc))) {
        oz_real_dgemm_ilp64(transa, transb, m, n, k,
                            alpha, a, lda, b, ldb, beta, c, ldc);
    }
    g_ozaki_in_interpose--;
}

static int oz_dgemm_legacy(
    char *transa, char *transb,
    int *m, int *n, int *k,
    double *alpha, double *a, int *lda,
    double *b, int *ldb,
    double *beta, double *c, int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        int ret = oz_real_dgemm_legacy(transa, transb, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc);
        g_ozaki_in_interpose--;
        return ret;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 0);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 0);
    int ret = 0;
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_dgemm("dgemm_", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         *alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         *beta, c, (int64_t)(*ldc))) {
        ret = oz_real_dgemm_legacy(transa, transb, m, n, k,
                                   alpha, a, lda, b, ldb, beta, c, ldc);
    }
    g_ozaki_in_interpose--;
    return ret;
}

static void oz_zgemm_newlapack(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_real_zgemm_newlapack(transa, transb, m, n, k,
                                alpha, a, lda, b, ldb, beta, c, ldc);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 1);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 1);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_zgemm("zgemm$NEWLAPACK", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         beta, c, (int64_t)(*ldc))) {
        oz_real_zgemm_newlapack(transa, transb, m, n, k,
                                alpha, a, lda, b, ldb, beta, c, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_zgemm_ilp64(
    const char *transa, const char *transb,
    const long *m, const long *n, const long *k,
    const void *alpha, const void *a, const long *lda,
    const void *b, const long *ldb,
    const void *beta, void *c, const long *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_real_zgemm_ilp64(transa, transb, m, n, k,
                            alpha, a, lda, b, ldb, beta, c, ldc);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 1);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 1);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_zgemm("zgemm$NEWLAPACK$ILP64", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         beta, c, (int64_t)(*ldc))) {
        oz_real_zgemm_ilp64(transa, transb, m, n, k,
                            alpha, a, lda, b, ldb, beta, c, ldc);
    }
    g_ozaki_in_interpose--;
}

static int oz_zgemm_legacy(
    char *transa, char *transb,
    int *m, int *n, int *k,
    void *alpha, void *a, int *lda,
    void *b, int *ldb,
    void *beta, void *c, int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        int ret = oz_real_zgemm_legacy(transa, transb, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc);
        g_ozaki_in_interpose--;
        return ret;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 1);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 1);
    int ret = 0;
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_zgemm("zgemm_", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         beta, c, (int64_t)(*ldc))) {
        ret = oz_real_zgemm_legacy(transa, transb, m, n, k,
                                   alpha, a, lda, b, ldb, beta, c, ldc);
    }
    g_ozaki_in_interpose--;
    return ret;
}

/* ============================================================================
 * Mach-O __DATA,__interpose Table
 * ============================================================================ */

OZAKI_DYLD_INTERPOSE(oz_cblas_dgemm_newlapack, oz_real_cblas_dgemm_newlapack);
OZAKI_DYLD_INTERPOSE(oz_cblas_dgemm_ilp64,     oz_real_cblas_dgemm_ilp64);
OZAKI_DYLD_INTERPOSE(oz_cblas_dgemm_legacy,    oz_real_cblas_dgemm_legacy);
OZAKI_DYLD_INTERPOSE(oz_cblas_zgemm_newlapack, oz_real_cblas_zgemm_newlapack);
OZAKI_DYLD_INTERPOSE(oz_cblas_zgemm_ilp64,     oz_real_cblas_zgemm_ilp64);
OZAKI_DYLD_INTERPOSE(oz_cblas_zgemm_legacy,    oz_real_cblas_zgemm_legacy);
OZAKI_DYLD_INTERPOSE(oz_dgemm_newlapack,       oz_real_dgemm_newlapack);
OZAKI_DYLD_INTERPOSE(oz_dgemm_ilp64,           oz_real_dgemm_ilp64);
OZAKI_DYLD_INTERPOSE(oz_dgemm_legacy,          oz_real_dgemm_legacy);
OZAKI_DYLD_INTERPOSE(oz_zgemm_newlapack,       oz_real_zgemm_newlapack);
OZAKI_DYLD_INTERPOSE(oz_zgemm_ilp64,           oz_real_zgemm_ilp64);
OZAKI_DYLD_INTERPOSE(oz_zgemm_legacy,          oz_real_zgemm_legacy);
