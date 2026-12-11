# Metal-Ozaki-FP64 Phase 4 Acceptance Report — Apple M5 Pro (Full Suite)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.

## Hardware & Software Fingerprint

- **CPU / SoC**: `Apple M5 Pro` (`ncpu=18`, RAM `64.0 GiB`)
- **GPU**: `Apple M5 Pro` (`gpu_core_count=20`, `apple10=1`, `active_tile=[128, 64, 4]`, `max_safe_k_block=65536`)
- **OS / Toolchain**: macOS `27.3` (`26C5056a`), SDK `27.2`, `Apple LLVM 21.0.0 (clang-2100.4.1.1)`
- **Power / Thermal**: `power_source=AC Power`, `low_power_mode=False`, `thermal_state=nominal`
- **Source / Binary**: git `phase4-m5-snapshot`, `libozaki_metal.dylib` SHA256 `85c8ab5a2b57dee4...`
- **Protocol**: `quick=False`, `batches=2` (ABBA), `samples=3`, `warmups=1`, `seed=523610`, `sections=coeff,layout,breakeven,solver`

## Gate Summary

| Gate | Classification | Status | Measured | Threshold | Meets Target | Notes |
| --- | --- | --- | ---: | --- | --- | --- |
| `numerics_coeff_fraction` | `gate` | `passed` | 0 | 0 ULP quantized parity, 0 range violations | yes |  |
| `numerics_layout_swizzle` | `gate` | `passed` | True | exact SHA256 parity across 8 layouts & swizzle_log2 in {0,2,3} | yes |  |
| `numerics_solver_backward_err` | `gate` | `passed` | 0.003 | info==0, hpl_backward_err <= 16.0 | yes |  |
| `perf_tflops_4096_s14` | `gate` | `passed` | 3.783 | 2.5 | yes |  |
| `perf_overhead_vs_raw_pct` | `gate` | `failed` | 16.814 | 15.0 | no | +16.81% > +15.0% |
| `perf_breakeven_n` | `gate` | `failed` | 2048 | 1024 | no | crossover_vs_accelerate=2048 > 1024 |

## Section 1 — M2 Daily Short-Suite & Coefficient Delta (`coeff`)

Shape `4096×4096×4096`, `s=14` (`FAST` / `LIMB16`), page-aligned `A, B, C`, B re-encoded every call.
Matched baselines (`geometry_matched=True`): `raw_int8` = **31.100 ms** (`gemm_gpu_ms`), `mod_u8` = **30.686 ms** (101.35% of raw).
Actual geometry & PSO: production `64×64/2sg`, `k_block=65536` (`1` blocks), `panel_rows=4096`, `swizzle_log2=2`, PSO `mpp_int8_gemm_mod_u8_aligned_guarded` (`native_total_ms`); raw baseline `64×64/2sg`, `k_block=65536`, `swizzle_log2=2`, PSO `mpp_int8_gemm_raw_block_aligned` (`gemm_gpu_ms`).

| Case | `α` | `β` | Median ms [p10, p90] | TFLOPS | Overhead vs Raw % | Delta vs `α=1` % | Packed (A/B/C) | Backend / Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `alpha_1_beta_0` | 1.0 | 0.0 | 36.329 [35.884, 36.544] | 3.783 | +16.81% | +0.00% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_neg1_beta_0` | -1.0 | 0.0 | 36.095 [35.941, 36.371] | 3.808 | +16.06% | -0.65% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_1p5_beta_0` | 1.5 | 0.0 | 36.202 [36.134, 36.537] | 3.796 | +16.41% | -0.35% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_0p1_beta_0` | 0.1 | 0.0 | 36.368 [36.086, 36.772] | 3.779 | +16.94% | +0.11% | `0/0/0` | `metal` / `emulated_int8` |
| `alpha_neg1_beta_1` | -1.0 | 1.0 | 39.324 [39.101, 39.424] | 3.495 | +26.44% | +8.24% | `0/0/0` | `metal` / `emulated_int8` |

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
| `RowMajor_NN` | RowMajor | `NN` | 5.299 [5.282, 5.839] | 3.242 | +0.00% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `RowMajor_NT` | RowMajor | `NT` | 5.325 [5.314, 5.937] | 3.226 | +0.49% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `RowMajor_TN` | RowMajor | `TN` | 5.859 [5.781, 6.277] | 2.932 | +10.59% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `RowMajor_TT` | RowMajor | `TT` | 5.833 [5.807, 6.496] | 2.945 | +10.08% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_NN` | ColMajor | `NN` | 5.362 [5.280, 5.957] | 3.204 | +1.20% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_NT` | ColMajor | `NT` | 5.850 [5.803, 6.494] | 2.937 | +10.40% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_TN` | ColMajor | `TN` | 5.322 [5.316, 5.865] | 3.228 | +0.44% | `0/0/0` | `True` | `1a4128f92a7c9c86` |
| `ColMajor_TT` | ColMajor | `TT` | 5.854 [5.837, 6.316] | 2.935 | +10.48% | `0/0/0` | `True` | `1a4128f92a7c9c86` |

### 2D Tile Swizzle A/B (`all_digests_match=True`)

| `swizzle_log2` | Median ms [p10, p90] | TFLOPS | Speedup vs 0 | Delta vs 0 % | Digest Parity | SHA256 (16) |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 5.301 [5.292, 5.552] | 3.241 | 1.000x | +0.00% | `True` | `1a4128f92a7c9c86` |
| 2 | 5.374 [5.292, 5.745] | 3.197 | 0.986x | +1.39% | `True` | `1a4128f92a7c9c86` |
| 3 | 5.235 [5.230, 5.703] | 3.282 | 1.013x | -1.24% | `True` | `1a4128f92a7c9c86` |

## Section 3 — CPU vs GPU Breakeven Sweep (`breakeven`)

Empirical crossover: vs `accelerate` = **`2048`**, vs `cpu_neon` = **`256`**, vs `openblas` = **`1024`**.

| `n` | Metal ms (GFLOPS) | CPU NEON ms (GFLOPS) | Accelerate ms (GFLOPS) | OpenBLAS ms (GFLOPS) | Metal / NEON | Metal / Accel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.231 (18.1) | 0.193 (21.7) | 0.012 (357.6) | 0.011 (378.4) | 0.84x | 0.05x |
| 256 | 0.252 (133.2) | 1.608 (20.9) | 0.077 (433.2) | 0.071 (471.8) | 6.38x | 0.31x |
| 512 | 1.123 (239.1) | 13.508 (19.9) | 0.560 (479.0) | 0.505 (531.2) | 12.03x | 0.50x |
| 1024 | 3.869 (555.0) | 110.859 (19.4) | 3.571 (601.3) | 4.166 (515.5) | 28.65x | 0.92x |
| 2048 | 5.516 (3114.6) | 1305.759 (13.2) | 26.480 (648.8) | 35.197 (488.1) | 236.72x | 4.80x |
| 4096 | 36.223 (3794.2) | 13882.067 (9.9) | 255.740 (537.4) | 281.573 (488.1) | 383.24x | 7.06x |

## Section 4 — Hybrid LU & Cholesky `n_b` Sweep (`solver`)


### Hybrid LU (`dgetrf` + `dgetrs`)

| `N` | Config | `nb` | Total ms | GFLOPS | Panel ms | GPU Trailing ms | Diag SYRK ms | Overlap ms | NoCopy | `rel_res_inf` | HPL Bwd Err | `factor_res` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1024 | `lu_serial_neon_nb64` | 64 | 14.584 | 49.1 | 3.132 | 5.555 | 0.000 | 0.000 | `True` | 5.151e-16 | 0.002 | 4.469e-18 |
| 1024 | `lu_lookahead_neon_nb64` | 64 | 20.323 | 35.2 | 3.172 | 9.129 | 0.000 | 1.499 | `True` | 4.842e-16 | 0.002 | 4.737e-18 |
| 1024 | `lu_lookahead_accel_nb64` | 64 | 10.826 | 66.1 | 1.390 | 7.622 | 0.000 | 0.140 | `True` | 5.065e-16 | 0.002 | 4.181e-18 |
| 1024 | `lu_lookahead_openblas_nb64` | 64 | 11.170 | 64.1 | 1.560 | 7.660 | 0.000 | 0.267 | `True` | 4.619e-16 | 0.002 | 4.187e-18 |
| 1024 | `lu_serial_neon_nb128` | 128 | 18.590 | 38.5 | 6.031 | 5.970 | 0.000 | 0.000 | `True` | 5.387e-16 | 0.002 | 4.520e-18 |
| 1024 | `lu_lookahead_neon_nb128` | 128 | 18.421 | 38.9 | 6.103 | 10.322 | 0.000 | 2.451 | `True` | 5.126e-16 | 0.002 | 4.520e-18 |
| 1024 | `lu_lookahead_accel_nb128` | 128 | 8.250 | 86.8 | 1.891 | 6.253 | 0.000 | 0.699 | `True` | 5.911e-16 | 0.003 | 4.144e-18 |
| 1024 | `lu_lookahead_openblas_nb128` | 128 | 8.864 | 80.8 | 1.804 | 6.306 | 0.000 | 0.585 | `True` | 4.618e-16 | 0.002 | 4.155e-18 |
| 1024 | `lu_serial_neon_nb256` | 256 | 25.354 | 28.2 | 12.335 | 4.560 | 0.000 | 0.000 | `True` | 4.884e-16 | 0.002 | 4.642e-18 |
| 1024 | `lu_lookahead_neon_nb256` | 256 | 26.107 | 27.4 | 12.338 | 11.594 | 0.000 | 1.108 | `True` | 4.919e-16 | 0.002 | 4.642e-18 |
| 1024 | `lu_lookahead_accel_nb256` | 256 | 7.801 | 91.8 | 2.783 | 5.284 | 0.000 | 0.597 | `True` | 4.739e-16 | 0.002 | 4.009e-18 |
| 1024 | `lu_lookahead_openblas_nb256` | 256 | 7.974 | 89.8 | 2.245 | 5.221 | 0.000 | 0.287 | `True` | 5.635e-16 | 0.002 | 4.021e-18 |
| 1024 | `lu_serial_neon_nb512` | 512 | 38.338 | 18.7 | 26.002 | 1.907 | 0.000 | 0.000 | `True` | 4.705e-16 | 0.002 | 4.845e-18 |
| 1024 | `lu_lookahead_neon_nb512` | 512 | 38.370 | 18.7 | 26.069 | 1.955 | 0.000 | 0.000 | `True` | 4.937e-16 | 0.002 | 4.845e-18 |
| 1024 | `lu_lookahead_accel_nb512` | 512 | 7.301 | 98.0 | 4.426 | 1.962 | 0.000 | 0.000 | `True` | 5.192e-16 | 0.002 | 3.881e-18 |
| 1024 | `lu_lookahead_openblas_nb512` | 512 | 6.244 | 114.6 | 3.005 | 2.000 | 0.000 | 0.000 | `True` | 5.082e-16 | 0.002 | 3.882e-18 |
| 1024 | `lu_native_cpu_neon` | 128 | 52.559 | 13.6 | 6.083 | 0.000 | 0.000 | 0.000 | `False` | 5.485e-16 | 0.002 | 6.150e-18 |
| 1024 | `lu_native_accelerate` | 128 | 4.969 | 144.1 | 1.859 | 0.000 | 0.000 | 0.000 | `False` | 5.736e-16 | 0.003 | 3.675e-18 |
| 1024 | `lu_native_openblas` | 128 | 4.848 | 147.7 | 1.742 | 0.000 | 0.000 | 0.000 | `False` | 5.622e-16 | 0.002 | 3.679e-18 |
| 2048 | `lu_serial_neon_nb64` | 64 | 70.828 | 80.9 | 12.184 | 34.107 | 0.000 | 0.000 | `True` | 6.047e-16 | 0.001 | 4.239e-18 |
| 2048 | `lu_lookahead_neon_nb64` | 64 | 96.602 | 59.3 | 12.085 | 45.826 | 0.000 | 7.168 | `True` | 7.438e-16 | 0.002 | 4.387e-18 |
| 2048 | `lu_lookahead_accel_nb64` | 64 | 41.627 | 137.6 | 4.835 | 32.185 | 0.000 | 1.371 | `True` | 7.487e-16 | 0.002 | 4.071e-18 |
| 2048 | `lu_lookahead_openblas_nb64` | 64 | 45.939 | 124.7 | 5.633 | 35.085 | 0.000 | 1.935 | `True` | 6.745e-16 | 0.001 | 4.070e-18 |
| 2048 | `lu_serial_neon_nb128` | 128 | 80.816 | 70.9 | 22.769 | 26.503 | 0.000 | 0.000 | `True` | 7.231e-16 | 0.002 | 4.232e-18 |
| 2048 | `lu_lookahead_neon_nb128` | 128 | 71.802 | 79.8 | 22.705 | 41.703 | 0.000 | 17.455 | `True` | 6.777e-16 | 0.001 | 4.232e-18 |
| 2048 | `lu_lookahead_accel_nb128` | 128 | 30.193 | 189.7 | 6.463 | 25.145 | 0.000 | 4.903 | `True` | 6.113e-16 | 0.001 | 4.031e-18 |
| 2048 | `lu_lookahead_openblas_nb128` | 128 | 30.062 | 190.5 | 6.393 | 24.248 | 0.000 | 6.023 | `True` | 6.774e-16 | 0.001 | 4.035e-18 |
| 2048 | `lu_serial_neon_nb256` | 256 | 105.733 | 54.2 | 44.738 | 18.702 | 0.000 | 0.000 | `True` | 6.286e-16 | 0.001 | 4.278e-18 |
| 2048 | `lu_lookahead_neon_nb256` | 256 | 97.508 | 58.7 | 44.677 | 48.393 | 0.000 | 16.773 | `True` | 6.974e-16 | 0.002 | 4.278e-18 |
| 2048 | `lu_lookahead_accel_nb256` | 256 | 26.641 | 215.0 | 9.264 | 20.374 | 0.000 | 6.225 | `True` | 6.942e-16 | 0.002 | 3.912e-18 |
| 2048 | `lu_lookahead_openblas_nb256` | 256 | 27.878 | 205.4 | 7.713 | 21.194 | 0.000 | 6.916 | `True` | 6.878e-16 | 0.002 | 3.912e-18 |
| 2048 | `lu_serial_neon_nb512` | 512 | 168.132 | 34.1 | 90.834 | 12.345 | 0.000 | 0.000 | `True` | 7.100e-16 | 0.002 | 4.373e-18 |
| 2048 | `lu_lookahead_neon_nb512` | 512 | 162.692 | 35.2 | 91.011 | 55.189 | 0.000 | 8.273 | `True` | 6.348e-16 | 0.001 | 4.373e-18 |
| 2048 | `lu_lookahead_accel_nb512` | 512 | 26.168 | 218.8 | 15.018 | 15.150 | 0.000 | 5.829 | `True` | 6.978e-16 | 0.002 | 3.739e-18 |
| 2048 | `lu_lookahead_openblas_nb512` | 512 | 24.508 | 233.7 | 10.175 | 14.359 | 0.000 | 5.823 | `True` | 7.431e-16 | 0.002 | 3.744e-18 |
| 2048 | `lu_native_cpu_neon` | 128 | 472.650 | 12.1 | 22.930 | 0.000 | 0.000 | 0.000 | `False` | 7.541e-16 | 0.002 | 6.153e-18 |
| 2048 | `lu_native_accelerate` | 128 | 26.484 | 216.2 | 6.415 | 0.000 | 0.000 | 0.000 | `False` | 6.963e-16 | 0.002 | 3.172e-18 |
| 2048 | `lu_native_openblas` | 128 | 24.752 | 231.4 | 6.471 | 0.000 | 0.000 | 0.000 | `False` | 8.028e-16 | 0.002 | 3.174e-18 |

### Hybrid Cholesky (`dpotrf` + `dpotrs`)

| `N` | Config | `nb` | Total ms | GFLOPS | Panel ms | GPU Trailing ms | Diag SYRK ms | Overlap ms | NoCopy | `rel_res_inf` | HPL Bwd Err | `factor_res` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1024 | `chol_full_gemm_neon_nb64` | 64 | 8.240 | 43.4 | 0.512 | 5.358 | 0.029 | 0.000 | `True` | 1.983e-16 | 0.001 | 3.030e-19 |
| 1024 | `chol_blocked_syrk_neon_nb64` | 64 | 18.900 | 18.9 | 0.423 | 13.391 | 5.776 | 1.416 | `True` | 1.983e-16 | 0.001 | 3.028e-19 |
| 1024 | `chol_blocked_syrk_accel_nb64` | 64 | 11.068 | 32.3 | 0.058 | 10.393 | 0.261 | 0.000 | `True` | 3.372e-16 | 0.001 | 1.004e-18 |
| 1024 | `chol_blocked_syrk_openblas_nb64` | 64 | 11.496 | 31.1 | 0.162 | 10.372 | 0.877 | 0.038 | `True` | 2.479e-16 | 0.001 | 2.115e-19 |
| 1024 | `chol_full_gemm_neon_nb128` | 128 | 8.518 | 42.0 | 1.038 | 3.478 | 0.000 | 0.000 | `True` | 2.182e-16 | 0.001 | 3.833e-19 |
| 1024 | `chol_blocked_syrk_neon_nb128` | 128 | 17.275 | 20.7 | 0.987 | 10.248 | 5.285 | 0.962 | `True` | 2.182e-16 | 0.001 | 3.830e-19 |
| 1024 | `chol_blocked_syrk_accel_nb128` | 128 | 6.346 | 56.4 | 0.084 | 5.596 | 0.213 | 0.000 | `True` | 3.372e-16 | 0.001 | 1.002e-18 |
| 1024 | `chol_blocked_syrk_openblas_nb128` | 128 | 6.724 | 53.2 | 0.299 | 5.497 | 0.653 | 0.084 | `True` | 2.182e-16 | 0.001 | 1.979e-19 |
| 1024 | `chol_full_gemm_neon_nb256` | 256 | 13.897 | 25.8 | 2.504 | 4.294 | 0.000 | 0.000 | `True` | 2.182e-16 | 0.001 | 5.234e-19 |
| 1024 | `chol_blocked_syrk_neon_nb256` | 256 | 22.655 | 15.8 | 2.503 | 11.589 | 9.229 | 0.593 | `True` | 2.182e-16 | 0.001 | 5.245e-19 |
| 1024 | `chol_blocked_syrk_accel_nb256` | 256 | 4.723 | 75.8 | 0.158 | 3.883 | 0.298 | 0.011 | `True` | 3.372e-16 | 0.001 | 1.010e-18 |
| 1024 | `chol_blocked_syrk_openblas_nb256` | 256 | 6.818 | 52.5 | 0.547 | 5.365 | 0.611 | 0.045 | `True` | 2.083e-16 | 0.001 | 2.162e-19 |
| 1024 | `chol_full_gemm_neon_nb512` | 512 | 19.532 | 18.3 | 7.676 | 1.984 | 0.000 | 0.000 | `True` | 3.273e-16 | 0.001 | 7.603e-19 |
| 1024 | `chol_blocked_syrk_neon_nb512` | 512 | 31.136 | 11.5 | 7.672 | 0.000 | 13.856 | 0.000 | `True` | 3.173e-16 | 0.001 | 7.598e-19 |
| 1024 | `chol_blocked_syrk_accel_nb512` | 512 | 1.385 | 258.4 | 0.365 | 0.000 | 0.320 | 0.000 | `True` | 3.372e-16 | 0.001 | 1.015e-18 |
| 1024 | `chol_blocked_syrk_openblas_nb512` | 512 | 2.146 | 166.8 | 0.937 | 0.000 | 0.488 | 0.000 | `True` | 2.479e-16 | 0.001 | 2.423e-19 |
| 1024 | `chol_native_cpu_neon` | 128 | 34.143 | 10.5 | 0.922 | 0.000 | 29.455 | 0.000 | `False` | 2.182e-16 | 0.001 | 3.830e-19 |
| 1024 | `chol_native_accelerate` | 128 | 1.239 | 288.8 | 0.078 | 0.000 | 0.756 | 0.000 | `False` | 3.372e-16 | 0.001 | 1.015e-18 |
| 1024 | `chol_native_openblas` | 128 | 2.151 | 166.4 | 0.300 | 0.000 | 1.172 | 0.000 | `False` | 2.479e-16 | 0.001 | 2.493e-19 |
| 2048 | `chol_full_gemm_neon_nb64` | 64 | 39.135 | 73.2 | 1.474 | 27.740 | 0.031 | 0.000 | `True` | 1.042e-16 | 0.000 | 1.734e-19 |
| 2048 | `chol_blocked_syrk_neon_nb64` | 64 | 91.444 | 31.3 | 1.261 | 67.943 | 23.328 | 7.600 | `True` | 1.042e-16 | 0.000 | 1.732e-19 |
| 2048 | `chol_blocked_syrk_accel_nb64` | 64 | 62.859 | 45.6 | 0.121 | 60.292 | 1.183 | 0.000 | `True` | 4.914e-16 | 0.001 | 7.166e-19 |
| 2048 | `chol_blocked_syrk_openblas_nb64` | 64 | 62.873 | 45.5 | 0.394 | 58.641 | 3.636 | 0.509 | `True` | 8.934e-17 | 0.000 | 1.251e-19 |
| 2048 | `chol_full_gemm_neon_nb128` | 128 | 43.110 | 66.4 | 3.563 | 21.887 | 0.000 | 0.000 | `True` | 1.415e-16 | 0.000 | 2.051e-19 |
| 2048 | `chol_blocked_syrk_neon_nb128` | 128 | 81.713 | 35.0 | 3.389 | 51.537 | 22.816 | 3.741 | `True` | 1.489e-16 | 0.000 | 2.061e-19 |
| 2048 | `chol_blocked_syrk_accel_nb128` | 128 | 34.256 | 83.6 | 0.185 | 31.362 | 0.931 | 0.052 | `True` | 5.063e-16 | 0.001 | 7.166e-19 |
| 2048 | `chol_blocked_syrk_openblas_nb128` | 128 | 37.313 | 76.7 | 0.744 | 32.818 | 2.853 | 1.068 | `True` | 1.042e-16 | 0.000 | 1.099e-19 |
| 2048 | `chol_full_gemm_neon_nb256` | 256 | 57.379 | 49.9 | 7.642 | 17.596 | 0.000 | 0.000 | `True` | 1.638e-16 | 0.000 | 2.660e-19 |
| 2048 | `chol_blocked_syrk_neon_nb256` | 256 | 98.413 | 29.1 | 7.529 | 58.448 | 41.210 | 3.342 | `True` | 1.712e-16 | 0.000 | 2.665e-19 |
| 2048 | `chol_blocked_syrk_accel_nb256` | 256 | 20.966 | 136.6 | 0.370 | 17.821 | 1.327 | 0.629 | `True` | 5.063e-16 | 0.001 | 7.175e-19 |
| 2048 | `chol_blocked_syrk_openblas_nb256` | 256 | 22.935 | 124.8 | 1.020 | 18.463 | 2.655 | 1.692 | `True` | 8.934e-17 | 0.000 | 1.141e-19 |
| 2048 | `chol_full_gemm_neon_nb512` | 512 | 84.817 | 33.8 | 18.592 | 11.396 | 0.000 | 0.000 | `True` | 2.010e-16 | 0.000 | 3.769e-19 |
| 2048 | `chol_blocked_syrk_neon_nb512` | 512 | 151.016 | 19.0 | 18.664 | 65.536 | 73.926 | 2.370 | `True` | 2.085e-16 | 0.000 | 3.761e-19 |
| 2048 | `chol_blocked_syrk_accel_nb512` | 512 | 11.267 | 254.1 | 0.828 | 6.805 | 2.136 | 1.558 | `True` | 5.360e-16 | 0.001 | 7.206e-19 |
| 2048 | `chol_blocked_syrk_openblas_nb512` | 512 | 13.830 | 207.0 | 2.082 | 7.354 | 2.974 | 2.103 | `True` | 8.934e-17 | 0.000 | 1.307e-19 |
| 2048 | `chol_native_cpu_neon` | 128 | 272.616 | 10.5 | 3.415 | 0.000 | 252.887 | 0.000 | `False` | 1.489e-16 | 0.000 | 2.056e-19 |
| 2048 | `chol_native_accelerate` | 128 | 10.563 | 271.1 | 0.162 | 0.000 | 8.685 | 0.000 | `False` | 5.211e-16 | 0.001 | 7.269e-19 |
| 2048 | `chol_native_openblas` | 128 | 12.048 | 237.7 | 0.734 | 0.000 | 8.455 | 0.000 | `False` | 1.117e-16 | 0.000 | 1.641e-19 |
