# Phase 0 Microbenchmark Summary (Apple M5 Pro)

- Status: **`ok`** | Mode: `all` | Quick: `False` | Merge: `False` | Commit: `phase4-m5-snapshot`

## Environment Fingerprint
```json
{
  "cpu_brand": "Apple M5 Pro",
  "ncpu": 18,
  "perflevel0_cpus": 6,
  "perflevel1_cpus": 12,
  "perflevel2_cpus": -1,
  "mem_bytes": 68719476736,
  "macos_version": "27.3",
  "macos_build": "26C5056a",
  "sdk_version": "27.2",
  "clang_version": "Apple LLVM 21.0.0 (clang-2100.4.1.1)",
  "metal": {
    "available": true,
    "name": "Apple M5 Pro",
    "unified_memory": true,
    "gpu_core_count": 20,
    "recommended_max_working_set_bytes": 55662788608,
    "apple8": 1,
    "apple9": 1,
    "apple10": 1,
    "metal4": 1,
    "power_source": "AC Power",
    "low_power_mode": false,
    "thermal_state": "nominal"
  }
}
```

## 1. CPU BLAS DGEMM (Accelerate vs OpenBLAS NEON)

| Backend | Threads Cfg | n | Median (ms) | GFLOPS | CPU/Wall Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| accelerate | default | 256 | 0.485 | 69.12 | 1.00x |
| accelerate | default | 512 | 1.115 | 240.67 | 1.00x |
| accelerate | default | 1024 | 4.363 | 492.24 | 2.44x |
| accelerate | default | 2048 | 26.317 | 652.80 | 2.76x |
| accelerate | default | 4096 | 210.410 | 653.20 | 2.71x |
| accelerate | default | 8192 | 2056.148 | 534.74 | 1.82x |
| accelerate | 1 | 256 | 0.085 | 392.84 | 0.99x |
| accelerate | 1 | 512 | 0.589 | 455.94 | 1.00x |
| accelerate | 1 | 1024 | 4.412 | 486.68 | 1.00x |
| accelerate | 1 | 2048 | 38.924 | 441.37 | 1.00x |
| accelerate | 1 | 4096 | 318.161 | 431.98 | 1.00x |
| accelerate | 1 | 8192 | 2558.376 | 429.77 | 1.00x |
| accelerate | max | 256 | 0.086 | 390.74 | 0.99x |
| accelerate | max | 512 | 0.590 | 455.07 | 1.00x |
| accelerate | max | 1024 | 3.320 | 646.79 | 2.75x |
| accelerate | max | 2048 | 26.065 | 659.12 | 2.76x |
| accelerate | max | 4096 | 209.048 | 657.45 | 2.71x |
| accelerate | max | 8192 | 1849.888 | 594.37 | 2.24x |
| openblas | 1 | 256 | 0.069 | 489.25 | 0.99x |
| openblas | 1 | 512 | 0.516 | 520.31 | 1.00x |
| openblas | 1 | 1024 | 7.409 | 289.83 | 17.97x |
| openblas | 1 | 2048 | 35.082 | 489.71 | 1.00x |
| openblas | 1 | 4096 | 282.010 | 487.35 | 1.00x |
| openblas | 1 | 8192 | 2264.036 | 485.64 | 1.00x |
| openblas | 6 | 256 | 0.071 | 470.94 | 1.00x |
| openblas | 6 | 512 | 0.508 | 528.11 | 1.00x |
| openblas | 6 | 1024 | 4.133 | 519.66 | 1.00x |
| openblas | 6 | 2048 | 35.476 | 484.27 | 1.00x |
| openblas | 6 | 4096 | 282.632 | 486.28 | 1.00x |
| openblas | 6 | 8192 | 2265.928 | 485.24 | 1.00x |
| openblas | 18 | 256 | 0.071 | 471.21 | 1.00x |
| openblas | 18 | 512 | 0.511 | 525.31 | 1.00x |
| openblas | 18 | 1024 | 4.133 | 519.62 | 1.00x |
| openblas | 18 | 2048 | 35.449 | 484.64 | 1.00x |
| openblas | 18 | 4096 | 282.538 | 486.44 | 1.00x |
| openblas | 18 | 8192 | 2276.086 | 483.07 | 1.00x |

## 2. CPU NEON FP64 FMA Peak

| Mode | Median (ms) | GFLOPS |
| --- | ---: | ---: |
| 1_thread_pcore | 93.973 | 68.10 |
| all_cores_gcd | 118.601 | 971.32 |
| all_cores_openmp | 118.589 | 971.43 |

## 3. CPU FP64 -> s=14 INT8 Encode Throughput

| n | Mode | Median (ms) | Effective GB/s |
| ---: | --- | ---: | ---: |
| 1024 | native_f64_gcd | 3.193 | 7.22 |
| 1024 | u32_bitops_gcd | 2.797 | 8.25 |
| 1024 | native_f64_omp | 2.386 | 9.67 |
| 1024 | u32_bitops_omp | 2.447 | 9.43 |
| 2048 | native_f64_gcd | 10.075 | 9.16 |
| 2048 | u32_bitops_gcd | 10.408 | 8.87 |
| 2048 | native_f64_omp | 9.799 | 9.42 |
| 2048 | u32_bitops_omp | 10.399 | 8.87 |
| 4096 | native_f64_gcd | 40.767 | 9.05 |
| 4096 | u32_bitops_gcd | 44.183 | 8.35 |
| 4096 | native_f64_omp | 40.316 | 9.16 |
| 4096 | u32_bitops_omp | 46.342 | 7.96 |

## 4. Metal Submit & MTLSharedEvent Overhead

- Single CB waitUntilCompleted median: `0.2390 ms` (p10 `0.1689`, p90 `0.2679`)
- Pipelined 16 CB amortized median: `0.0299 ms`
- MTLSharedEvent GPU->CPU notify median: `0.2512 ms`

## 5. Shared Memory SLC Handoff Curve

| Size (MB) | GPU Exec Warm (ms / GB/s) | GPU Exec Cold (ms / GB/s) | CPU Read Warm (ms / GB/s) | CPU Read Cold (ms / GB/s) |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.0175 / 29.96 | 0.0140 / 37.45 | 0.0168 / 31.22 | 0.0102 / 51.57 |
| 1.0 | 0.0256 / 40.99 | 0.0182 / 57.46 | 0.0199 / 52.76 | 0.0267 / 39.20 |
| 2.0 | 0.0213 / 98.69 | 0.0197 / 106.41 | 0.0386 / 54.30 | 0.0390 / 53.72 |
| 4.0 | 0.0305 / 137.52 | 0.0193 / 217.89 | 0.0594 / 70.59 | 0.0591 / 70.94 |
| 8.0 | 0.0449 / 186.93 | 0.0312 / 268.44 | 0.0897 / 93.47 | 0.0982 / 85.45 |
| 12.0 | 0.0524 / 240.06 | 0.0455 / 276.55 | 0.1342 / 93.76 | 0.1453 / 86.60 |
| 16.0 | 0.0573 / 292.63 | 0.0605 / 277.12 | 0.1777 / 94.39 | 0.1934 / 86.76 |
| 20.0 | 0.0633 / 331.57 | 0.0738 / 284.36 | 0.2225 / 94.27 | 0.2415 / 86.85 |
| 24.0 | 0.0698 / 360.80 | 0.0887 / 283.83 | 0.2685 / 93.73 | 0.2888 / 87.14 |
| 32.0 | 0.1116 / 300.71 | 0.1189 / 282.27 | 0.3611 / 92.92 | 0.3886 / 86.35 |
| 48.0 | 0.7179 / 70.11 | 0.1754 / 286.93 | 0.5613 / 89.67 | 0.5809 / 86.64 |
| 64.0 | 0.6784 / 98.92 | 0.2339 / 286.94 | 0.7789 / 86.16 | 0.7818 / 85.84 |
| 96.0 | 0.8213 / 122.56 | 0.3485 / 288.88 | 1.2105 / 83.16 | 1.1883 / 84.72 |
| 128.0 | 0.8833 / 151.95 | 0.4627 / 290.04 | 1.6790 / 79.94 | 1.5778 / 85.06 |

## 6. Apple AGX ALU Instruction Throughput (`MTLMathModeSafe`)

| Operation | Median (ms) | `GInst/s` | `Arith GOPS/GFLOPS` | Rel. Inst to `fp32_fma` |
| --- | ---: | ---: | ---: | ---: |
| `fp32_fma` | 2.656 | 3789.86 | 7579.71 | 1.000x |
| `int16_mad` | 5.205 | 1933.99 | 3867.98 | 0.510x |
| `int32_mad` | 5.202 | 1935.23 | 3870.46 | 0.511x |
| `uint32_mulhi` | 10.133 | 993.38 | 993.38 | 0.262x |
| `int32_mulhi_add` | 10.153 | 1982.97 | 1982.97 | 0.523x |
| `i32_f32_cvt` | 10.157 | 2973.13 | 1982.09 | 0.784x |

## 7. MPP `matmul2d` Probe & Benchmarks

- Device: `Apple M5 Pro`

| Kernel | Compiled | Verified | Sample Sweeps (M×N×K: ms / TOPS) |
| --- | --- | --- | --- |
| `int8_nt_32x32_1sg` | true | True | 512×512×512: 0.34ms (0.78 TOPS); 1024×1024×1024: 0.48ms (4.47 TOPS); 2048×2048×2048: 1.24ms (13.86 TOPS); 4096×4096×4096: 2.67ms (51.51 TOPS); 4096×4096×128: 0.48ms (9.02 TOPS); 4096×4096×256: 0.46ms (18.66 TOPS); 4096×4096×512: 0.52ms (32.98 TOPS) |
| `int8_nt_32x64_4sg` | true | True | 512×512×512: 0.19ms (1.44 TOPS); 1024×1024×1024: 0.24ms (8.86 TOPS); 2048×2048×2048: 0.74ms (23.27 TOPS); 4096×4096×4096: 4.63ms (29.68 TOPS); 4096×4096×128: 0.46ms (9.43 TOPS); 4096×4096×256: 0.46ms (18.70 TOPS); 4096×4096×512: 0.75ms (23.03 TOPS) |
| `int8_nt_128x64_4sg` | true | True | 512×512×512: 0.17ms (1.56 TOPS); 1024×1024×1024: 0.26ms (8.35 TOPS); 2048×2048×2048: 0.49ms (34.93 TOPS); 4096×4096×4096: 2.42ms (56.81 TOPS); 4096×4096×128: 0.43ms (9.89 TOPS); 4096×4096×256: 0.46ms (18.71 TOPS); 4096×4096×512: 0.50ms (34.25 TOPS) |
| `int8_nn_128x64_4sg` | true | True | 512×512×512: 0.17ms (1.56 TOPS); 1024×1024×1024: 0.21ms (10.36 TOPS); 2048×2048×2048: 0.48ms (35.93 TOPS); 4096×4096×4096: 2.41ms (57.00 TOPS); 4096×4096×128: 0.43ms (10.06 TOPS); 4096×4096×256: 0.48ms (18.05 TOPS); 4096×4096×512: 0.51ms (34.01 TOPS) |
| `fp16_nt_128x64_4sg` | true | True | 512×512×512: 0.18ms (1.52 TOPS); 1024×1024×1024: 0.24ms (9.02 TOPS); 2048×2048×2048: 0.76ms (22.73 TOPS); 4096×4096×4096: 4.87ms (28.20 TOPS); 4096×4096×128: 0.44ms (9.69 TOPS); 4096×4096×256: 0.51ms (16.72 TOPS); 4096×4096×512: 0.79ms (21.65 TOPS) |
| `bf16_nt_128x64_4sg` | true | True | 512×512×512: 0.18ms (1.51 TOPS); 1024×1024×1024: 0.27ms (8.03 TOPS); 2048×2048×2048: 0.82ms (20.99 TOPS); 4096×4096×4096: 4.90ms (28.05 TOPS); 4096×4096×128: 0.46ms (9.45 TOPS); 4096×4096×256: 0.51ms (16.76 TOPS); 4096×4096×512: 0.74ms (23.19 TOPS) |
| `fp8e4m3_nt_64x64_4sg` | true | True | 512×512×512: 0.18ms (1.52 TOPS); 1024×1024×1024: 0.26ms (8.26 TOPS); 2048×2048×2048: 0.79ms (21.76 TOPS); 4096×4096×4096: 4.43ms (31.02 TOPS); 4096×4096×128: 0.44ms (9.67 TOPS); 4096×4096×256: 0.50ms (17.32 TOPS); 4096×4096×512: 0.72ms (23.73 TOPS) |

### INT8 Overflow Boundary Probe (`-128 * -128`)

| K | Expected `int64` | Observed `int32` | Behavior |
| ---: | ---: | ---: | --- |
| 131071 | 2147467264 | 2147467264 | `exact` |
| 131072 | 2147483648 | -2147483648 | `twos_complement_wrap` |
| 131073 | 2147500032 | -2147467264 | `twos_complement_wrap` |

### INT8 Low-Bit (>2^24) & Mixed-Sign Probe

| Case | K | Expected `int64` | Observed `int32[0]` | Max Abs Err | All Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `k1024_boundary_exact` | 1024 | 16760833 | 16760833 | 0 | `True` |
| `k1025_pow2_24_plus_1` | 1025 | 16777217 | 16777217 | 0 | `True` |
| `k4096_zpad_pow2_24_plus_1` | 4096 | 16777217 | 16777217 | 0 | `True` |
| `k2048_mixed_sign_cancel` | 2048 | 147329 | 147329 | 0 | `True` |
| `k4096_mixed_sign_varying` | 4096 | 147329 | 147329 | 0 | `True` |
| `k1024_neg127x127` | 1024 | -16516096 | -16516096 | 0 | `True` |
| `k4096_neg127x127` | 4096 | -66064384 | -66064384 | 0 | `True` |
| `k131071_neg127x127` | 131071 | -2114044159 | -2114044159 | 0 | `True` |
