# Metal-Ozaki-FP64 Phase 4 Acceptance Report — Apple M2 (Full Suite)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.

## Hardware & Software Fingerprint

- **CPU / SoC**: `Apple M2` (`ncpu=8`, RAM `24.0 GiB`)
- **GPU**: `Apple M2` (`gpu_core_count=10`, `apple10=0`, `active_tile=[32, 32, 1]`, `max_safe_k_block=1024`)
- **OS / Toolchain**: macOS `27.3` (`26C5047e`), SDK `27.2`, `Apple LLVM 21.0.0 (clang-2100.4.1.1)`
- **Power / Thermal**: `power_source=AC Power`, `low_power_mode=False`, `thermal_state=nominal`
- **Source / Binary**: git `phase4-m2-snapshot`, `libozaki_metal.dylib` SHA256 `1f95a624380eee29...`
- **Protocol**: `quick=False`, `batches=2` (ABBA), `samples=3`, `warmups=1`, `seed=523610`, `sections=coeff,layout,breakeven,solver`

## Gate Summary

| Gate | Classification | Status | Measured | Threshold | Meets Target | Notes |
| --- | --- | --- | ---: | --- | --- | --- |
| `numerics_coeff_fraction` | `gate` | `passed` | 0 | 0 ULP quantized parity, 0 range violations | yes |  |
| `numerics_layout_swizzle` | `gate` | `passed` | True | exact SHA256 parity across 8 layouts & swizzle_log2 in {0,2,3} | yes |  |
| `numerics_solver_backward_err` | `gate` | `passed` | 0.003 | info==0, hpl_backward_err <= 16.0 | yes |  |
| `perf_tflops_4096_s14` | `diagnostic` | `diagnostic` | 0.185 | 2.5 | no | pre-Apple10 device (M5 Pro target gate recorded as diagnostic) |
| `perf_overhead_vs_raw_pct` | `diagnostic` | `diagnostic` | 4.375 | 15.0 | yes | pre-Apple10 device (M5 Pro target gate recorded as diagnostic) |
| `perf_breakeven_n` | `diagnostic` | `diagnostic` | none_on_device | 1024 | no | pre-Apple10 device (M5 Pro target gate recorded as diagnostic) |

## Section 1 — M2 Daily Short-Suite & Coefficient Delta (`coeff`)

Shape `4096×4096×4096`, `s=14` (`FAST` / `LIMB16`), page-aligned `A, B, C`, B re-encoded every call.
Matched baselines (`geometry_matched=True`): `raw_int8` = **710.231 ms** (`gemm_gpu_ms`), `mod_u8` = **716.150 ms** (99.17% of raw).
Actual geometry & PSO: production `32×32/1sg`, `k_block=1024` (`4` blocks), `panel_rows=4096`, `swizzle_log2=0`, PSO `mpp_int8_gemm_mod_u8_guarded` (`native_total_ms`); raw baseline `32×32/1sg`, `k_block=1024`, `swizzle_log2=0`, PSO `mpp_int8_gemm_raw_block` (`gemm_gpu_ms`).

| Case | `α` | `β` | Median ms [p10, p90] | TFLOPS | Overhead vs Raw % | Delta vs `α=1` % | Packed (A/B/C) | Backend / Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `alpha_1_beta_0` | 1.0 | 0.0 | 741.303 [739.691, 743.809] | 0.185 | +4.38% | +0.00% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_neg1_beta_0` | -1.0 | 0.0 | 743.049 [740.193, 744.062] | 0.185 | +4.62% | +0.24% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_1p5_beta_0` | 1.5 | 0.0 | 740.392 [738.631, 742.440] | 0.186 | +4.25% | -0.12% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_0p1_beta_0` | 0.1 | 0.0 | 740.774 [738.625, 742.956] | 0.186 | +4.30% | -0.07% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_neg1_beta_1` | -1.0 | 1.0 | 746.066 [745.888, 746.162] | 0.184 | +5.05% | +0.64% | `0/0/0` | `metal` / `emulated_int8` |

### 64-Point Independent `Fraction` Accuracy Audit (`py_oracle.ozaki_blas_exact_python`)

| `s` | Case | `α` | `β` | Status | Quantized Max ULP | Range Violations | Unquantized Exact | Unquantized Max ULP | Normalized `err_elem` |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 14 | `alpha_0p1_beta_0` | 0.1 | 0.0 | `passed` | 0 | 0 | 0/64 | 339 | 1.738e-16 |
| 14 | `alpha_neg1_beta_1` | -1.0 | 1.0 | `passed` | 0 | 0 | 0/64 | 423 | 1.738e-16 |
| 16 | `alpha_0p1_beta_0` | 0.1 | 0.0 | `passed` | 0 | 0 | 64/64 | 0 | 0.000e+00 |
| 16 | `alpha_neg1_beta_1` | -1.0 | 1.0 | `passed` | 0 | 0 | 47/64 | 1 | 6.890e-18 |

## Section 2 — 4-Way Transpose & 2D Tile Swizzle A/B (`layout`)

Shape `2048×2048×2048`, `s=14`, canonical SHA256 `1a4128f92a7c9c86...`, max rel err vs FP64 `5.293e-15`, `all_layouts_bit_exact=True`.

| Layout | Order | Trans | Median ms [p10, p90] | TFLOPS | Delta vs RowMajor NN % | Packed (A/B/C) | Bit-Exact | SHA256 (16) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `RowMajor_NN` | RowMajor | `NN` | 95.977 [95.877, 96.709] | 0.179 | +0.00% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `RowMajor_NT` | RowMajor | `NT` | 95.780 [95.158, 96.002] | 0.179 | -0.21% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `RowMajor_TN` | RowMajor | `TN` | 98.310 [96.281, 100.866] | 0.175 | +2.43% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `RowMajor_TT` | RowMajor | `TT` | 98.012 [97.835, 99.469] | 0.175 | +2.12% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_NN` | ColMajor | `NN` | 98.231 [97.460, 99.509] | 0.175 | +2.35% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_NT` | ColMajor | `NT` | 98.458 [98.310, 98.611] | 0.174 | +2.58% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_TN` | ColMajor | `TN` | 97.804 [96.041, 109.894] | 0.176 | +1.90% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_TT` | ColMajor | `TT` | 96.134 [96.036, 96.204] | 0.179 | +0.16% | `0/0/0` | `True` | `1a4128f92a7c9c86` |

### 2D Tile Swizzle A/B (`all_digests_match=True`)

| `swizzle_log2` | Median ms [p10, p90] | TFLOPS | Speedup vs 0 | Delta vs 0 % | Digest Parity | SHA256 (16) |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 95.703 [95.432, 96.201] | 0.180 | 1.000x | +0.00% | `True` | `1a4128f92a7c9c86` |
| 2 | 96.075 [95.861, 99.727] | 0.179 | 0.996x | +0.39% | `True` | `1a4128f92a7c9c86` |
| 3 | 95.993 [95.577, 96.259] | 0.179 | 0.997x | +0.30% | `True` | `1a4128f92a7c9c86` |

## Section 3 — CPU vs GPU Breakeven Sweep (`breakeven`)

Empirical crossover: vs `accelerate` = **`none_on_device`**, vs `cpu_neon` = **`512`**, vs `openblas` = **`128`**.

| `n` | Metal ms (GFLOPS) | CPU NEON ms (GFLOPS) | Accelerate ms (GFLOPS) | OpenBLAS ms (GFLOPS) | Metal / NEON | Metal / Accel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 12.015 (0.3) | 0.206 (20.3) | 0.042 (100.7) | 12.356 (0.3) | 0.02x | 0.00x |
| 256 | 1.104 (30.4) | 1.031 (32.6) | 0.284 (118.1) | 16.963 (2.0) | 0.93x | 0.26x |
| 512 | 3.667 (73.2) | 5.974 (44.9) | 3.749 (71.6) | 27.293 (9.8) | 1.63x | 1.02x |
| 1024 | 12.585 (170.6) | 64.528 (33.3) | 19.184 (111.9) | 71.276 (30.1) | 5.13x | 1.52x |
| 2048 | 96.774 (177.5) | 292.960 (58.6) | 80.067 (214.6) | 204.747 (83.9) | 3.03x | 0.83x |
| 4096 | 745.240 (184.4) | 2216.842 (62.0) | 585.706 (234.7) | 1046.570 (131.3) | 2.97x | 0.79x |

## Section 4 — Hybrid LU & Cholesky `n_b` Sweep (`solver`)


### Hybrid LU (`dgetrf` + `dgetrs`)

| `N` | Config | `nb` | Total ms | GFLOPS | Panel ms | GPU Trailing ms | Diag SYRK ms | Overlap ms | NoCopy | `rel_res_inf` | HPL Bwd Err | `factor_res` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1024 | `lu_serial_neon_nb64` | 64 | 58.322 | 12.3 | 10.212 | 29.809 | 0.000 | 0.000 | `True` | 4.302e-16 | 0.002 | 4.335e-18 |
| 1024 | `lu_lookahead_neon_nb64` | 64 | 49.987 | 14.3 | 6.563 | 24.933 | 0.000 | 4.439 | `True` | 4.860e-16 | 0.002 | 4.516e-18 |
| 1024 | `lu_lookahead_accel_nb64` | 64 | 47.514 | 15.1 | 5.556 | 24.868 | 0.000 | 3.721 | `True` | 4.195e-16 | 0.002 | 4.495e-18 |
| 1024 | `lu_serial_neon_nb128` | 128 | 35.891 | 19.9 | 8.919 | 14.606 | 0.000 | 0.000 | `True` | 3.986e-16 | 0.002 | 4.494e-18 |
| 1024 | `lu_lookahead_neon_nb128` | 128 | 32.541 | 22.0 | 8.995 | 18.518 | 0.000 | 5.591 | `True` | 3.986e-16 | 0.002 | 4.494e-18 |
| 1024 | `lu_lookahead_accel_nb128` | 128 | 38.694 | 18.5 | 5.520 | 19.128 | 0.000 | 3.836 | `True` | 4.532e-16 | 0.002 | 4.144e-18 |
| 1024 | `lu_serial_neon_nb256` | 256 | 31.209 | 22.9 | 13.859 | 7.871 | 0.000 | 0.000 | `True` | 4.615e-16 | 0.002 | 4.765e-18 |
| 1024 | `lu_lookahead_neon_nb256` | 256 | 30.051 | 23.8 | 13.846 | 13.247 | 0.000 | 3.920 | `True` | 4.615e-16 | 0.002 | 4.765e-18 |
| 1024 | `lu_lookahead_accel_nb256` | 256 | 29.123 | 24.6 | 8.200 | 11.091 | 0.000 | 3.574 | `True` | 4.648e-16 | 0.002 | 4.009e-18 |
| 1024 | `lu_serial_neon_nb512` | 512 | 35.301 | 20.3 | 22.957 | 4.404 | 0.000 | 0.000 | `True` | 4.865e-16 | 0.002 | 5.083e-18 |
| 1024 | `lu_lookahead_neon_nb512` | 512 | 67.634 | 10.6 | 44.137 | 4.090 | 0.000 | 0.000 | `True` | 4.865e-16 | 0.002 | 5.083e-18 |
| 1024 | `lu_lookahead_accel_nb512` | 512 | 19.008 | 37.7 | 9.363 | 4.183 | 0.000 | 0.000 | `True` | 5.137e-16 | 0.002 | 3.880e-18 |
| 1024 | `lu_native_cpu_neon` | 128 | 33.309 | 21.5 | 9.000 | 0.000 | 0.000 | 0.000 | `False` | 6.028e-16 | 0.003 | 5.548e-18 |
| 1024 | `lu_native_accelerate` | 128 | 11.873 | 60.3 | 2.693 | 0.000 | 0.000 | 0.000 | `False` | 5.246e-16 | 0.002 | 3.675e-18 |
| 2048 | `lu_serial_neon_nb64` | 64 | 184.561 | 31.0 | 22.632 | 107.392 | 0.000 | 0.000 | `True` | 4.866e-16 | 0.001 | 4.172e-18 |
| 2048 | `lu_lookahead_neon_nb64` | 64 | 175.506 | 32.6 | 22.783 | 112.670 | 0.000 | 18.153 | `True` | 4.545e-16 | 0.001 | 4.276e-18 |
| 2048 | `lu_lookahead_accel_nb64` | 64 | 220.121 | 26.0 | 19.233 | 114.648 | 0.000 | 14.990 | `True` | 5.575e-16 | 0.001 | 4.255e-18 |
| 2048 | `lu_serial_neon_nb128` | 128 | 139.935 | 40.9 | 28.400 | 70.014 | 0.000 | 0.000 | `True` | 6.112e-16 | 0.001 | 4.235e-18 |
| 2048 | `lu_lookahead_neon_nb128` | 128 | 127.270 | 45.0 | 28.946 | 80.426 | 0.000 | 22.518 | `True` | 6.112e-16 | 0.001 | 4.235e-18 |
| 2048 | `lu_lookahead_accel_nb128` | 128 | 181.554 | 31.5 | 19.803 | 81.460 | 0.000 | 16.026 | `True` | 5.560e-16 | 0.001 | 4.031e-18 |
| 2048 | `lu_serial_neon_nb256` | 256 | 132.201 | 43.3 | 41.961 | 48.311 | 0.000 | 0.000 | `True` | 5.565e-16 | 0.001 | 4.405e-18 |
| 2048 | `lu_lookahead_neon_nb256` | 256 | 108.613 | 52.7 | 40.803 | 57.773 | 0.000 | 24.261 | `True` | 5.565e-16 | 0.001 | 4.405e-18 |
| 2048 | `lu_lookahead_accel_nb256` | 256 | 137.617 | 41.6 | 29.558 | 56.281 | 0.000 | 20.341 | `True` | 6.345e-16 | 0.001 | 3.912e-18 |
| 2048 | `lu_serial_neon_nb512` | 512 | 142.919 | 40.1 | 66.865 | 33.445 | 0.000 | 0.000 | `True` | 6.011e-16 | 0.001 | 4.660e-18 |
| 2048 | `lu_lookahead_neon_nb512` | 512 | 132.204 | 43.3 | 67.082 | 52.409 | 0.000 | 15.000 | `True` | 6.011e-16 | 0.001 | 4.660e-18 |
| 2048 | `lu_lookahead_accel_nb512` | 512 | 102.792 | 55.7 | 45.462 | 44.352 | 0.000 | 15.172 | `True` | 6.061e-16 | 0.001 | 3.739e-18 |
| 2048 | `lu_native_cpu_neon` | 128 | 163.745 | 35.0 | 28.737 | 0.000 | 0.000 | 0.000 | `False` | 6.970e-16 | 0.002 | 5.642e-18 |
| 2048 | `lu_native_accelerate` | 128 | 88.199 | 64.9 | 11.656 | 0.000 | 0.000 | 0.000 | `False` | 5.586e-16 | 0.001 | 3.172e-18 |

### Hybrid Cholesky (`dpotrf` + `dpotrs`)

| `N` | Config | `nb` | Total ms | GFLOPS | Panel ms | GPU Trailing ms | Diag SYRK ms | Overlap ms | NoCopy | `rel_res_inf` | HPL Bwd Err | `factor_res` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1024 | `chol_full_gemm_neon_nb64` | 64 | 48.723 | 7.3 | 0.542 | 31.089 | 0.044 | 0.000 | `True` | 1.289e-16 | 0.001 | 3.122e-19 |
| 1024 | `chol_blocked_syrk_neon_nb64` | 64 | 106.613 | 3.4 | 0.496 | 81.890 | 44.002 | 4.897 | `True` | 1.388e-16 | 0.001 | 3.093e-19 |
| 1024 | `chol_blocked_syrk_accel_nb64` | 64 | 177.750 | 2.0 | 0.096 | 167.595 | 92.811 | 4.901 | `True` | 1.091e-16 | 0.000 | 2.606e-19 |
| 1024 | `chol_full_gemm_neon_nb128` | 128 | 65.473 | 5.5 | 0.889 | 28.286 | 0.000 | 0.000 | `True` | 1.190e-16 | 0.001 | 2.971e-19 |
| 1024 | `chol_blocked_syrk_neon_nb128` | 128 | 133.708 | 2.7 | 0.866 | 95.489 | 56.648 | 3.221 | `True` | 1.091e-16 | 0.000 | 2.952e-19 |
| 1024 | `chol_blocked_syrk_accel_nb128` | 128 | 95.009 | 3.8 | 0.151 | 92.017 | 54.896 | 2.887 | `True` | 1.190e-16 | 0.001 | 2.485e-19 |
| 1024 | `chol_full_gemm_neon_nb256` | 256 | 92.920 | 3.9 | 32.590 | 14.343 | 0.000 | 0.000 | `True` | 1.190e-16 | 0.001 | 2.978e-19 |
| 1024 | `chol_blocked_syrk_neon_nb256` | 256 | 102.264 | 3.5 | 28.666 | 26.504 | 21.552 | 1.808 | `True` | 1.388e-16 | 0.001 | 2.950e-19 |
| 1024 | `chol_blocked_syrk_accel_nb256` | 256 | 30.533 | 11.7 | 0.270 | 23.470 | 18.513 | 1.809 | `True` | 1.190e-16 | 0.001 | 2.576e-19 |
| 1024 | `chol_full_gemm_neon_nb512` | 512 | 21.196 | 16.9 | 6.725 | 3.831 | 0.000 | 0.000 | `True` | 1.388e-16 | 0.001 | 2.968e-19 |
| 1024 | `chol_blocked_syrk_neon_nb512` | 512 | 34.340 | 10.4 | 25.686 | 0.000 | 4.712 | 0.000 | `True` | 1.388e-16 | 0.001 | 2.952e-19 |
| 1024 | `chol_blocked_syrk_accel_nb512` | 512 | 28.655 | 12.5 | 0.623 | 0.000 | 26.726 | 0.000 | `True` | 1.587e-16 | 0.001 | 2.716e-19 |
| 1024 | `chol_native_cpu_neon` | 128 | 53.124 | 6.7 | 0.874 | 0.000 | 33.699 | 0.000 | `False` | 1.091e-16 | 0.000 | 2.963e-19 |
| 1024 | `chol_native_accelerate` | 128 | 2.352 | 152.2 | 0.139 | 0.000 | 1.521 | 0.000 | `False` | 1.388e-16 | 0.001 | 3.050e-19 |
| 2048 | `chol_full_gemm_neon_nb64` | 64 | 118.449 | 24.2 | 1.210 | 98.114 | 0.065 | 0.000 | `True` | 1.489e-16 | 0.000 | 1.744e-19 |
| 2048 | `chol_blocked_syrk_neon_nb64` | 64 | 154.817 | 18.5 | 1.105 | 128.184 | 30.662 | 27.036 | `True` | 1.489e-16 | 0.000 | 1.740e-19 |
| 2048 | `chol_blocked_syrk_accel_nb64` | 64 | 144.667 | 19.8 | 0.443 | 127.041 | 30.242 | 26.620 | `True` | 1.340e-16 | 0.000 | 1.476e-19 |
| 2048 | `chol_full_gemm_neon_nb128` | 128 | 90.648 | 31.6 | 3.306 | 65.234 | 0.000 | 0.000 | `True` | 1.489e-16 | 0.000 | 1.620e-19 |
| 2048 | `chol_blocked_syrk_neon_nb128` | 128 | 107.946 | 26.5 | 3.183 | 77.457 | 26.957 | 21.587 | `True` | 1.191e-16 | 0.000 | 1.614e-19 |
| 2048 | `chol_blocked_syrk_accel_nb128` | 128 | 93.023 | 30.8 | 0.634 | 73.655 | 27.573 | 20.588 | `True` | 1.117e-16 | 0.000 | 1.342e-19 |
| 2048 | `chol_full_gemm_neon_nb256` | 256 | 77.035 | 37.2 | 6.333 | 46.866 | 0.000 | 0.000 | `True` | 1.563e-16 | 0.000 | 1.562e-19 |
| 2048 | `chol_blocked_syrk_neon_nb256` | 256 | 78.213 | 36.6 | 6.146 | 50.590 | 27.310 | 14.185 | `True` | 1.191e-16 | 0.000 | 1.560e-19 |
| 2048 | `chol_blocked_syrk_accel_nb256` | 256 | 64.938 | 44.1 | 1.277 | 51.943 | 27.442 | 16.354 | `True` | 1.191e-16 | 0.000 | 1.351e-19 |
| 2048 | `chol_full_gemm_neon_nb512` | 512 | 75.181 | 38.1 | 13.585 | 32.539 | 0.000 | 0.000 | `True` | 1.191e-16 | 0.000 | 1.560e-19 |
| 2048 | `chol_blocked_syrk_neon_nb512` | 512 | 75.874 | 37.7 | 13.251 | 33.065 | 30.956 | 10.007 | `True` | 1.489e-16 | 0.000 | 1.557e-19 |
| 2048 | `chol_blocked_syrk_accel_nb512` | 512 | 55.794 | 51.3 | 3.396 | 32.969 | 30.477 | 9.586 | `True` | 1.191e-16 | 0.000 | 1.431e-19 |
| 2048 | `chol_native_cpu_neon` | 128 | 83.810 | 34.2 | 3.055 | 0.000 | 64.956 | 0.000 | `False` | 1.340e-16 | 0.000 | 1.616e-19 |
| 2048 | `chol_native_accelerate` | 128 | 17.723 | 161.6 | 0.264 | 0.000 | 14.354 | 0.000 | `False` | 1.117e-16 | 0.000 | 1.878e-19 |
