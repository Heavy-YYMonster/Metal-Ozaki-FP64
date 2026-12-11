# Apple M5 Pro Phase 5 Shot 2 & Shot 3 Acceptance Report (ZGEMM, `prepare_b`, MLX, `DYLD_INTERPOSE`)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.

## 1. Environment & Hardware
- **Git Commit**: `phase5-zgemm-snapshot`
- **Device**: `Apple M5 Pro` (`tile=[128, 64, 4]`, `max_safe_k_block=65536`)
- **Platform**: `macOS-27.3-arm64-arm-64bit`, Python `3.12.13`, MLX `0.32.5` (`mode=native_primitive`)
- **Linkage Hygiene**: `0` `Accelerate.framework` links on all core dylibs + `_ozaki_mlx` (verified via `otool -L`)

## 2. Complex ZGEMM Scaling (`2M` Gaussian-CRT `4k+1` vs `4M` vs Native CPU BLAS)

| N | Metal `2M` `s=16` (TFLOPS / ms) | Metal `2M` `s=18` True FP64 (TFLOPS / ms) | Metal `4M` `s=16` (TFLOPS / ms) | CPU Accelerate (TFLOPS) | CPU OpenBLAS (TFLOPS) | `2M s=18` vs Acc / OB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2.434 (28.2 ms) | **1.823** (37.7 ms) | 1.375 (50.0 ms) | 0.585 | 0.411 | **3.11× / 4.43×** |
| 4096 | 3.770 (145.8 ms) | **3.298** (166.7 ms) | 2.079 (264.5 ms) | 0.580 | 0.390 | **5.69× / 8.45×** |
| 8192 | 4.859 (905.1 ms) | **4.292** (1024.7 ms) | 2.511 (1751.3 ms) | 0.533 | 0.372 | **8.06× / 11.55×** |

## 3. Complex ZGEMM 64-Point Exact `fractions.Fraction` Precision Audits (`N=1024`)

| Case | Executed Algo | Imbalance Fallback | Max ULP (Re / Im) | Exact 0-ULP | <= 1-ULP | Max Elementwise Rel Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `balanced_2m_s16` | `1` | False | 0 / 0 | 64/64 | 64/64 | `0.00e+00` |
| `balanced_2m_s18` | `1` | False | 0 / 0 | 64/64 | 64/64 | `0.00e+00` |
| `balanced_4m_s16` | `2` | False | 12 / 89 | 22/64 | 54/64 | `6.10e-18` |
| `conjtrans_alpha_beta_2m_s18` | `1` | 0 | 36 / 6 | 14/64 | 55/64 | `1.11e-17` |
| `imbalanced_auto_fallback_4m` | `2` | True | 1 / 2 | 35/64 | 62/64 | `1.48e-17` |

## 4. `prepare_b` Steady-State Reuse (`N=4096`)

| Mode | Standard Call (ms / TFLOPS) | One-Time `prepare_b` (ms) | Prepared Call (ms / TFLOPS) | Steady-State Gain | Break-Even Reuses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real DGEMM `s14` | 37.82 ms (3.634) | 17.30 ms | 36.72 ms (3.743) | **+2.91%** | 15.71 |
| Real DGEMM `s16` | 43.07 ms (3.191) | 13.08 ms | 41.58 ms (3.306) | **+3.46%** | 8.77 |
| Complex ZGEMM `2m_s18` | 165.13 ms (3.329) | 271.31 ms | 157.46 ms (3.491) | **+4.64%** | 35.39 |

## 5. Native MLX `float64` `Primitive` (`_ozaki_mlx`, MLX `0.32.5`, `ml-explore/mlx#1905`)

| N | Native MLX CPU `float64` (TFLOPS / ms) | Ozaki MLX GPU `s=16` (TFLOPS / ms) | Ozaki MLX GPU `s=14` (TFLOPS / ms) | Zero-Copy `uint32[...,2]` GPU `s=16` (TFLOPS) | Speedup (`s=16` / `s=14` vs MLX CPU) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 0.606 (226.9 ms) | **3.285** (41.8 ms) | **3.741** (36.7 ms) | 3.302 | **5.42× / 6.18×** |
| 8192 | 0.528 (2083.2 ms) | **3.518** (312.5 ms) | **4.001** (274.8 ms) | 3.515 | **6.67× / 7.58×** |

## 6. Unmodified NumPy `A @ B` via `DYLD_INSERT_LIBRARIES` (`libozaki_interpose_accelerate.dylib`)

| Op & N | Unmodified NumPy Accelerate (TFLOPS / ms) | Interposed True FP64 (`s=16` / ZGEMM `s=18`) | Interposed `s=14` | Speedup |
| --- | ---: | ---: | ---: | ---: |
| NumPy `float64` `N=4096` | 0.568 (241.9 ms) | **3.276** (42.0 ms) | **3.762** (36.5 ms) | **5.77× / 6.62×** |
| NumPy `float64` `N=8192` | 0.533 (2061.7 ms) | **3.514** (312.9 ms) | **3.989** (275.6 ms) | **6.59× / 7.48×** |
| NumPy `complex128` `N=4096` | 0.506 (1086.8 ms) | **3.357** (163.8 ms) | — | **6.63×** |
