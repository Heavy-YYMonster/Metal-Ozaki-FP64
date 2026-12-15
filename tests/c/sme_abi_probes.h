#ifndef OZAKI_SME_ABI_PROBES_H
#define OZAKI_SME_ABI_PROBES_H

#include <stddef.h>

int ozaki_neon_f64_test_5x8_abi(size_t kc, const double *a, const double *b,
                                double *acc, size_t acc_ld, int continuation);
int ozaki_neon_f64_test_6x8_abi(size_t kc, const double *a, const double *b,
                                double *acc, size_t acc_ld, int continuation);
int ozaki_neon_f64_test_4x8_abi(size_t kc, const double *a, const double *b,
                                double *acc, size_t acc_ld, int continuation);
int ozaki_neon_f32_test_5x16_abi(size_t kc, const float *a, const float *b,
                                 float *acc, size_t acc_ld, int continuation);
int ozaki_neon_f32_test_4x16_abi(size_t kc, const float *a, const float *b,
                                 float *acc, size_t acc_ld, int continuation);
int ozaki_neon_f32_test_8x8_abi(size_t kc, const float *a, const float *b,
                                float *acc, size_t acc_ld, int continuation);
int ozaki_sme_f64_test_probe_spin_abi(size_t iters);
int ozaki_sme_f64_test_macro_abi(size_t kc, const double *pack_a, const double *pack_b,
                                 double *accumulator, size_t a_groups, size_t b_groups,
                                 size_t acc_ld, int continuation);
int ozaki_sme_f64_test_colmajor_abi(size_t kc, const double *pack_a, const double *pack_b,
                                    double *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, double alpha, double beta);
int ozaki_sme_f64_test_rowmajor_abi(size_t kc, const double *pack_a, const double *pack_b,
                                    double *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, double alpha, double beta);
int ozaki_sme_f32_test_macro_abi(size_t kc, const float *pack_a, const float *pack_b,
                                 float *accumulator, size_t a_groups, size_t b_groups,
                                 size_t acc_ld, int continuation);
int ozaki_sme_f32_test_colmajor_abi(size_t kc, const float *pack_a, const float *pack_b,
                                    float *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, float alpha, float beta);
int ozaki_sme_f32_test_rowmajor_abi(size_t kc, const float *pack_a, const float *pack_b,
                                    float *c, size_t a_groups, size_t b_groups,
                                    size_t ldc, int beta_mode, float alpha, float beta);

#endif
