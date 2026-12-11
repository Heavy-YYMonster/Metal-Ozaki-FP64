# Phase 0 Microbenchmark Summary (Apple M2)

## Environment Fingerprint
```json
{
  "cpu_brand": "Apple M2",
  "ncpu": 8,
  "perflevel0_cpus": 4,
  "perflevel1_cpus": 4,
  "perflevel2_cpus": -1,
  "mem_bytes": 25769803776,
  "macos_version": "27.3",
  "macos_build": "26C5047e",
  "clang_version": "Apple LLVM 21.0.0 (clang-2100.4.1.1)",
  "metal": {
    "available": true,
    "name": "Apple M2",
    "unified_memory": true,
    "recommended_max_working_set_bytes": 19069665280,
    "apple8": 1,
    "apple9": 0,
    "apple10": 0,
    "metal4": 0,
    "low_power_mode": false,
    "thermal_state": "nominal"
  }
}
```

## 1. CPU BLAS DGEMM (Accelerate vs OpenBLAS NEON)

| Backend | Threads Cfg | n | Median (ms) | GFLOPS | CPU/Wall Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| accelerate | default | 256 | 0.098 | 341.23 | 1.00x |
| accelerate | default | 512 | 0.780 | 344.20 | 1.00x |
| accelerate | default | 1024 | 6.237 | 344.33 | 1.00x |
| accelerate | default | 2048 | 61.219 | 280.63 | 1.00x |
| accelerate | default | 4096 | 560.283 | 245.30 | 1.00x |
| accelerate | 1 | 256 | 0.099 | 340.37 | 1.00x |
| accelerate | 1 | 512 | 0.779 | 344.66 | 1.00x |
| accelerate | 1 | 1024 | 6.284 | 341.77 | 1.00x |
| accelerate | 1 | 2048 | 60.746 | 282.82 | 1.00x |
| accelerate | 1 | 4096 | 532.941 | 257.89 | 1.00x |
| accelerate | max | 256 | 0.098 | 340.94 | 1.00x |
| accelerate | max | 512 | 0.781 | 343.89 | 1.00x |
| accelerate | max | 1024 | 6.230 | 344.72 | 1.00x |
| accelerate | max | 2048 | 65.832 | 260.96 | 1.00x |
| accelerate | max | 4096 | 509.713 | 269.64 | 1.00x |
| openblas | 1 | 256 | 0.801 | 41.89 | 3.46x |
| openblas | 1 | 512 | 7.848 | 34.20 | 7.98x |
| openblas | 1 | 1024 | 40.356 | 53.21 | 1.00x |
| openblas | 1 | 2048 | 317.890 | 54.04 | 1.00x |
| openblas | 1 | 4096 | 2542.691 | 54.05 | 1.00x |
| openblas | 4 | 256 | 0.221 | 152.20 | 1.00x |
| openblas | 4 | 512 | 1.623 | 165.42 | 1.00x |
| openblas | 4 | 1024 | 11.807 | 181.89 | 3.54x |
| openblas | 4 | 2048 | 93.732 | 183.29 | 4.03x |
| openblas | 4 | 4096 | 741.263 | 185.41 | 4.00x |
| openblas | 8 | 256 | 0.283 | 118.46 | 1.00x |
| openblas | 8 | 512 | 1.964 | 136.67 | 3.90x |
| openblas | 8 | 1024 | 15.282 | 140.52 | 7.74x |
| openblas | 8 | 2048 | 86.183 | 199.34 | 7.91x |
| openblas | 8 | 4096 | 564.275 | 243.57 | 7.88x |

## 2. CPU NEON FP64 FMA Peak

| Mode | Median (ms) | GFLOPS |
| --- | ---: | ---: |
| 1_thread_pcore | 228.016 | 28.07 |
| all_cores_gcd | 374.178 | 136.83 |
| all_cores_openmp | 387.357 | 132.18 |

## 3. CPU FP64 -> s=14 INT8 Encode Throughput

| n | Mode | Median (ms) | Effective GB/s |
| ---: | --- | ---: | ---: |
| 1024 | native_f64_gcd | 9.191 | 2.51 |
| 1024 | u32_bitops_gcd | 9.969 | 2.31 |
| 1024 | native_f64_omp | 10.301 | 2.24 |
| 1024 | u32_bitops_omp | 10.640 | 2.17 |
| 2048 | native_f64_gcd | 37.901 | 2.43 |
| 2048 | u32_bitops_gcd | 41.075 | 2.25 |
| 2048 | native_f64_omp | 41.787 | 2.21 |
| 2048 | u32_bitops_omp | 40.905 | 2.26 |
| 4096 | native_f64_gcd | 152.201 | 2.43 |
| 4096 | u32_bitops_gcd | 163.240 | 2.26 |
| 4096 | native_f64_omp | 155.153 | 2.38 |
| 4096 | u32_bitops_omp | 178.702 | 2.07 |

## 4. Metal Submit & MTLSharedEvent Overhead

- Single CB waitUntilCompleted median: `0.1615 ms` (p10 `0.1421`, p90 `0.1775`)
- Pipelined 16 CB amortized median: `0.0412 ms`
- MTLSharedEvent GPU->CPU notify median: `0.1689 ms`

## 5. Shared Memory SLC Handoff Curve

| Size (MB) | GPU Read after CPU Write (ms) | GPU Read GB/s | CPU Read after GPU Write (ms) | CPU Read GB/s |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.2436 | 2.15 | 0.0101 | 51.99 |
| 1.0 | 0.2690 | 3.90 | 0.0200 | 52.43 |
| 2.0 | 0.3005 | 6.98 | 0.0420 | 49.93 |
| 4.0 | 0.3490 | 12.02 | 0.0733 | 57.20 |
| 8.0 | 0.4193 | 20.01 | 0.1361 | 61.62 |
| 12.0 | 0.5510 | 22.84 | 0.1966 | 63.99 |
| 16.0 | 0.6484 | 25.88 | 0.3079 | 54.49 |
| 20.0 | 0.7059 | 29.71 | 0.3817 | 54.95 |
| 24.0 | 0.8123 | 30.98 | 0.4612 | 54.57 |
| 32.0 | 0.9057 | 37.05 | 0.6144 | 54.62 |
| 48.0 | 1.0878 | 46.27 | 0.8609 | 58.47 |
| 64.0 | 1.5543 | 43.18 | 1.1928 | 56.26 |
| 96.0 | 1.8331 | 54.91 | 1.7482 | 57.58 |
| 128.0 | 2.1362 | 62.83 | 2.3357 | 57.46 |

## 6. Apple AGX ALU Instruction Throughput (`MTLMathModeSafe`)

| Operation | Median (ms) | GOPS / GFLOPS | Rel. to `fp32_fma` |
| --- | ---: | ---: | ---: |
| `fp32_fma` | 6.619 | 1520.91 | 1.000x |
| `int16_mad` | 23.248 | 433.00 | 0.285x |
| `int32_mad` | 23.260 | 432.77 | 0.285x |
| `int32_mulhi` | 46.450 | 216.71 | 0.142x |
| `i32_f32_cvt` | 46.121 | 436.52 | 0.287x |

## 7. MPP `matmul2d` Probe & Benchmarks

- Device: `Apple M2`

| Kernel | Compiled | Verified | Sample Sweeps (M×N×K: ms / TOPS) |
| --- | --- | --- | --- |
| `int8_nt_32x32_1sg` | true | True | 512×512×512: 0.41ms (0.65 TOPS); 1024×1024×1024: 1.62ms (1.32 TOPS); 2048×2048×2048: 6.24ms (2.75 TOPS); 4096×4096×4096: 47.39ms (2.90 TOPS); 4096×4096×128: 1.96ms (2.19 TOPS); 4096×4096×256: 3.48ms (2.47 TOPS); 4096×4096×512: 6.43ms (2.67 TOPS) |
| `int8_nt_32x64_4sg` | true | True | 512×512×512: 0.45ms (0.59 TOPS); 1024×1024×1024: 1.29ms (1.67 TOPS); 2048×2048×2048: 7.46ms (2.30 TOPS); 4096×4096×4096: 57.08ms (2.41 TOPS); 4096×4096×128: 2.29ms (1.88 TOPS); 4096×4096×256: 4.07ms (2.11 TOPS); 4096×4096×512: 7.64ms (2.25 TOPS) |
| `int8_nt_128x64_4sg` | true | True | 512×512×512: 0.53ms (0.51 TOPS); 1024×1024×1024: 1.36ms (1.58 TOPS); 2048×2048×2048: 7.54ms (2.28 TOPS); 4096×4096×4096: 56.88ms (2.42 TOPS); 4096×4096×128: 2.38ms (1.80 TOPS); 4096×4096×256: 4.06ms (2.12 TOPS); 4096×4096×512: 7.56ms (2.27 TOPS) |
| `int8_nn_128x64_4sg` | true | True | 512×512×512: 0.51ms (0.53 TOPS); 1024×1024×1024: 1.72ms (1.25 TOPS); 2048×2048×2048: 6.49ms (2.65 TOPS); 4096×4096×4096: 48.68ms (2.82 TOPS); 4096×4096×128: 1.98ms (2.17 TOPS); 4096×4096×256: 3.47ms (2.48 TOPS); 4096×4096×512: 6.54ms (2.63 TOPS) |
| `fp16_nt_128x64_4sg` | true | True | 512×512×512: 0.55ms (0.49 TOPS); 1024×1024×1024: 1.93ms (1.12 TOPS); 2048×2048×2048: 7.41ms (2.32 TOPS); 4096×4096×4096: 55.63ms (2.47 TOPS); 4096×4096×128: 2.19ms (1.96 TOPS); 4096×4096×256: 3.89ms (2.21 TOPS); 4096×4096×512: 7.31ms (2.35 TOPS) |
| `bf16_nt_128x64_4sg` | true | True | 512×512×512: 0.88ms (0.31 TOPS); 1024×1024×1024: 2.37ms (0.91 TOPS); 2048×2048×2048: 14.03ms (1.23 TOPS); 4096×4096×4096: 114.50ms (1.20 TOPS); 4096×4096×128: 3.62ms (1.19 TOPS); 4096×4096×256: 6.62ms (1.30 TOPS); 4096×4096×512: 12.41ms (1.39 TOPS) |
| `fp8e4m3_nt_64x64_4sg` | false | - | unsupported_on_device |

### INT8 Overflow Boundary Probe (`-128 * -128`)

| K | Expected `int64` | Observed `int32` | Behavior |
| ---: | ---: | ---: | --- |
| 131071 | 2147467264 | 2147467264 | `exact` |
| 131072 | 2147483648 | 2147483647 | `saturated` |
| 131073 | 2147500032 | 2147483647 | `saturated` |
