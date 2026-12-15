/* Only this optional library links Accelerate. Each replacement forwards
 * directly to its original symbol so nested dlsym calls cannot recurse. */
#include "ozaki_interpose_common.h"

_Static_assert(sizeof(int) == 4 && sizeof(long) == 8, "Accelerate LP64/ILP64 ABI");

#define ACCEL_CBLAS(name, symbol, I, S, T, z)                                  \
    extern void real_##name(OZ_CBLAS_ARGS(I, S, T)) __asm("_" symbol);          \
    static void wrap_##name(OZ_CBLAS_ARGS(I, S, T)) {                           \
        if (g_ozaki_in_interpose++ || !OZ_TRY_CBLAS(symbol, z))                 \
            real_##name(OZ_CBLAS_PASS);                                         \
        --g_ozaki_in_interpose;                                                 \
    }                                                                           \
    OZ_DYLD_INTERPOSE(wrap_##name, real_##name)

#define ACCEL_FORTRAN(name, symbol, I, T, z)                                   \
    extern void real_##name(OZ_F77_ARGS(const, I, T)) __asm("_" symbol);        \
    static void wrap_##name(OZ_F77_ARGS(const, I, T)) {                         \
        if (g_ozaki_in_interpose++ || !OZ_TRY_F77(symbol, z))                   \
            real_##name(OZ_F77_PASS);                                           \
        --g_ozaki_in_interpose;                                                 \
    }                                                                           \
    OZ_DYLD_INTERPOSE(wrap_##name, real_##name)

ACCEL_CBLAS(cblas_d,    "cblas_dgemm$NEWLAPACK",       int,  double,       double, 0);
ACCEL_CBLAS(cblas_d64,  "cblas_dgemm$NEWLAPACK$ILP64", long, double,       double, 0);
ACCEL_CBLAS(cblas_old_d,"cblas_dgemm",                 int,  double,       double, 0);
ACCEL_CBLAS(cblas_z,    "cblas_zgemm$NEWLAPACK",       int,  const void *, void,   1);
ACCEL_CBLAS(cblas_z64,  "cblas_zgemm$NEWLAPACK$ILP64", long, const void *, void,   1);
ACCEL_CBLAS(cblas_old_z,"cblas_zgemm",                 int,  const void *, void,   1);

ACCEL_FORTRAN(d,   "dgemm$NEWLAPACK",       int,  double, 0);
ACCEL_FORTRAN(d64, "dgemm$NEWLAPACK$ILP64", long, double, 0);
ACCEL_FORTRAN(z,   "zgemm$NEWLAPACK",       int,  void,   1);
ACCEL_FORTRAN(z64, "zgemm$NEWLAPACK$ILP64", long, void,   1);

/* Legacy CLAPACK has mutable parameters and returns int. Preserve the
 * original return value on fallback, even for a nested BLAS call. */
extern int real_dgemm(OZ_F77_ARGS(, int, double)) __asm("_dgemm_");
extern int real_zgemm(OZ_F77_ARGS(, int, void)) __asm("_zgemm_");

static int wrap_dgemm(OZ_F77_ARGS(, int, double)) {
    int rc = 0;
    if (g_ozaki_in_interpose++ || !OZ_TRY_F77("dgemm_", 0)) rc = real_dgemm(OZ_F77_PASS);
    --g_ozaki_in_interpose;
    return rc;
}

static int wrap_zgemm(OZ_F77_ARGS(, int, void)) {
    int rc = 0;
    if (g_ozaki_in_interpose++ || !OZ_TRY_F77("zgemm_", 1)) rc = real_zgemm(OZ_F77_PASS);
    --g_ozaki_in_interpose;
    return rc;
}

OZ_DYLD_INTERPOSE(wrap_dgemm, real_dgemm);
OZ_DYLD_INTERPOSE(wrap_zgemm, real_zgemm);
