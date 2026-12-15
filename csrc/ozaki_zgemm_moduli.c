#pragma STDC FP_CONTRACT OFF

#include "ozaki_blas_layout.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Caday's Gaussian-CRT 2M (arXiv:2609.05419) uses moduli whose prime factors
 * are 1 (mod 4). We use 22 pairwise-coprime odd moduli.
 *   s = 15: log2(M) = 111.09 bits (7 limbs)  — HPL throughput operating point
 *   s = 18: log2(M) = 130.36 bits (9 limbs)  — True IEEE FP64 operating point
 *   s = 22: log2(M) = 152.08 bits (10 limbs) — Maximum 2M dynamic range */
static const uint16_t kZ2mModuli[OZAKI_Z2M_MAX_MODULI] = {
    241, 233, 229, 221, 205, 197, 193, 181,
    173, 157, 149, 137, 113, 109, 101,  97,
     89,  73,  61,  53,  37,  29
};

/* Smallest positive square roots of -1 mod m_t: r_t^2 === -1 (mod m_t) */
static const uint16_t kZ2mRoots[OZAKI_Z2M_MAX_MODULI] = {
     64,  89, 107,  21,  32,  14,  81,  19,
     80,  28,  44,  37,  15,  33,  10,  22,
     34,  27,  11,  23,   6,  12
};

#define OZ_Z_TILE 16
static inline int oz_z_min_int(int a, int b) {
    return (a < b) ? a : b;
}

static inline ozaki_complex64_t oz_z_add(ozaki_complex64_t a, ozaki_complex64_t b) {
    ozaki_complex64_t out;
    out.re = a.re + b.re;
    out.im = a.im + b.im;
    return out;
}

int ozaki_z2m_moduli_init(int s, ozaki_z2m_moduli_table_t *out) {
    if (!out || s < 1 || s > OZAKI_Z2M_MAX_MODULI) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->s = s;

    for (int t = 0; t < s; t++) {
        uint32_t mt = (uint32_t)kZ2mModuli[t];
        uint32_t rt = (uint32_t)kZ2mRoots[t];
        uint32_t inv2 = (mt + 1u) / 2u;
        /* Since r^2 === -1 (mod m), r^(-1) === m - r (mod m),
         * so inv2r === inv2 * (m - r) (mod m) satisfies 2*r*inv2r === 1 (mod m). */
        uint32_t inv2r = (inv2 * (mt - rt)) % mt;

        if (((rt * rt + 1u) % mt) != 0u ||
            ((2u * inv2) % mt) != 1u ||
            ((2u * rt * inv2r) % mt) != 1u) {
            return -2;
        }

        out->m[t]     = (uint16_t)mt;
        out->r[t]     = (uint16_t)rt;
        out->inv2[t]  = (uint16_t)inv2;
        out->inv2r[t] = (uint16_t)inv2r;
    }

    int rc = ozaki_init_custom_moduli_table(s, out->m, &out->crt_table);
    if (rc != 0) {
        return rc;
    }
    return 0;
}

void ozaki_zgemm_options_init(ozaki_metal_zgemm_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->s                    = 18; /* 130.36-bit 2M capacity (true FP64) */
    opts->scale_mode           = OZAKI_SCALE_FAST;
    opts->crt_mode             = OZAKI_CRT_LIMB16;
    opts->backend              = OZAKI_BACKEND_AUTO;
    opts->cpu_fallback_backend = 0;  /* AUTO: OpenBLAS -> Accelerate -> CPU_NEON */
    opts->zgemm_algo           = OZAKI_ZGEMM_ALGO_AUTO;
    opts->imbalance_delta_bits = 12;
    opts->tile_swizzle_log2    = 0;
    opts->collect_timeline     = OZAKI_METAL_TIMELINE_OFF;
    opts->pad0                 = 0;
    opts->auto_min_flops       = 0;
}

int ozaki_cpu_neon_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    if (!oz_blas_shape(order, trans_a, trans_b, M, N, K, true)) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return 0;
    }

    int alpha_zero = (alpha.re == 0.0 && alpha.im == 0.0);
    int need_ab = (!alpha_zero && K > 0);
    oz_blas_layout layout;
    if (!oz_blas_strides(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, need_ab, &layout))
        return -1;
    if (!C) {
        return -1;
    }
    if (!need_ab) {
        oz_z_scale_c(order, M, N, beta, C, ldc);
        return 0;
    }
    if (!A || !B) {
        return -1;
    }

    int conj_a = (trans_a == OZAKI_CONJ_TRANS);
    int conj_b = (trans_b == OZAKI_CONJ_TRANS);
    int beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    int beta_one  = (beta.re == 1.0 && beta.im == 0.0);

    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    for (size_t i0 = 0; i0 < m_sz; i0 += (size_t)OZ_Z_TILE) {
        int mb = oz_z_min_int(OZ_Z_TILE, (int)(m_sz - i0));
        for (size_t j0 = 0; j0 < n_sz; j0 += (size_t)OZ_Z_TILE) {
            int nb = oz_z_min_int(OZ_Z_TILE, (int)(n_sz - j0));
            ozaki_complex64_t acc[OZ_Z_TILE][OZ_Z_TILE];
            for (int ii = 0; ii < mb; ii++) {
                memset(acc[ii], 0, (size_t)nb * sizeof(ozaki_complex64_t));
            }
            for (int k = 0; k < K; k++) {
                ozaki_complex64_t b_vec[OZ_Z_TILE];
                const ozaki_complex64_t *bk = B + (size_t)k * layout.b.row + j0 * layout.b.col;
                for (int jj = 0; jj < nb; jj++) {
                    ozaki_complex64_t bv = bk[(size_t)jj * layout.b.col];
                    if (conj_b) bv.im = -bv.im;
                    b_vec[jj] = bv;
                }
                const ozaki_complex64_t *ak = A + i0 * layout.a.row + (size_t)k * layout.a.col;
                for (int ii = 0; ii < mb; ii++) {
                    ozaki_complex64_t av = ak[(size_t)ii * layout.a.row];
                    if (conj_a) av.im = -av.im;
                    ozaki_complex64_t *acc_row = acc[ii];
                    for (int jj = 0; jj < nb; jj++) {
                        double br = b_vec[jj].re;
                        double bi = b_vec[jj].im;
                        acc_row[jj].re += av.re * br - av.im * bi;
                        acc_row[jj].im += av.re * bi + av.im * br;
                    }
                }
            }
            for (int ii = 0; ii < mb; ii++) {
                ozaki_complex64_t *c_row = C + (i0 + (size_t)ii) * layout.c.row + j0 * layout.c.col;
                if (beta_zero) {
                    for (int jj = 0; jj < nb; jj++) {
                        c_row[(size_t)jj * layout.c.col] = oz_z_mul(alpha, acc[ii][jj]);
                    }
                } else if (beta_one) {
                    for (int jj = 0; jj < nb; jj++) {
                        ozaki_complex64_t *dst = &c_row[(size_t)jj * layout.c.col];
                        *dst = oz_z_add(*dst, oz_z_mul(alpha, acc[ii][jj]));
                    }
                } else {
                    for (int jj = 0; jj < nb; jj++) {
                        ozaki_complex64_t *dst = &c_row[(size_t)jj * layout.c.col];
                        *dst = oz_z_add(oz_z_mul(beta, *dst), oz_z_mul(alpha, acc[ii][jj]));
                    }
                }
            }
        }
    }
    return 0;
}
