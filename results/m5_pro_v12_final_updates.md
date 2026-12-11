# Apple M5 Pro Final Benchmark Archive (`v13-snapshot` + `cpu-stream-snapshot`)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.

## 1. Testbed, Build & Thermal Verification

- **Platform**: Apple M5 Pro (`Apple10`, ARM64 T6050, Darwin 27.3.0)
- **Hardware**: 18 CPU cores (6 P / `hw.perflevel0.logicalcpu = 6` Super + 12 M / `hw.perflevel1.logicalcpu = 12` Performance cores), 20-core GPU with Metal 4 Neural Accelerators (`smirnov_tile=64x64`, `max_safe_k_block=65536`), 24 MiB shared SLC, 64 GiB unified LPDDR5X (`hw.memsize = 68719476736`)
- **Revision**: `main` (`v13-snapshot`) + `benchmarks/phase0/bench_cpu_stream.c` and its `Makefile` target from `cpu-stream-snapshot`
- **Build command**:
  ```bash
  make -j8 build-core build-phase2 build-phase3 build-phase4 build-phase5 build-phase56 build-phase678 build-phase0
  ```
  Result: **0 compiler warnings**.
- **Execution discipline**: All benchmarks ran sequentially under `caffeinate -dis` on an idle GPU with no competing compute load.
- **Power & Thermal Checks**:
  - **Before** (`2026-12-09T04:41:33Z`): `pmset -g ps` = `AC Power` (`80%`, AC attached); `pmset -g therm` = `No thermal warning level has been recorded` (**nominal**).
  - **After** (`2026-12-09T04:53:22Z`): `pmset -g ps` = `AC Power` (`80%`, AC attached); `pmset -g therm` = `No thermal warning level has been recorded` (**nominal**).

---

## 2. Bench 1 — CPU Cold-DRAM STREAM (`256 MiB × 3 = 768 MiB`)

- **Command**: `caffeinate -dis ./build/bench_cpu_stream`
- **Config**: `array_mib = 256` (`268,435,456 B`), `total_working_set_mib = 768` (`32×` the 24 MiB SLC), `warmup = 2`, `runs = 7`, `sink = 4.833e+09`.

| Mode | Kernel | Threads (`ui_threads`) | Bytes Moved | `median_ms` | `min_ms` | `p10_ms` | `p90_ms` | `median_gbps` | `peak_gbps` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_thread_pcore` | `read` | 1 (1) | 268,435,456 | 3.821 | 3.568 | 3.568 | 3.956 | **70.26** | **75.23** |
| `1_thread_pcore` | `copy` | 1 (1) | 536,870,912 | 4.722 | 4.679 | 4.679 | 4.852 | **113.69** | **114.75** |
| `1_thread_pcore` | `triad` | 1 (1) | 805,306,368 | 6.674 | 6.212 | 6.212 | 6.683 | **120.67** | **129.63** |
| `perflevel0_pcores` | `read` | 6 (6) | 268,435,456 | 1.792 | 1.772 | 1.772 | 1.809 | **149.78** | **151.47** |
| `perflevel0_pcores` | `copy` | 6 (6) | 536,870,912 | 3.299 | 3.293 | 3.293 | 3.303 | **162.73** | **163.05** |
| `perflevel0_pcores` | `triad` | 6 (6) | 805,306,368 | 5.379 | 5.361 | 5.361 | 5.392 | **149.71** | **150.21** |
| `all_cores_qos_pthreads` | `read` | 18 (6) | 268,435,456 | 1.158 | 1.131 | 1.131 | 1.167 | **231.85** | **237.29** |
| `all_cores_qos_pthreads` | `copy` | 18 (6) | 536,870,912 | 2.137 | 2.103 | 2.103 | 2.169 | **251.18** | **255.25** |
| `all_cores_qos_pthreads` | `triad` | 18 (6) | 805,306,368 | 3.283 | 3.257 | 3.257 | 3.323 | **245.32** | **247.24** |
| `all_cores_gcd` | `read` | 18 (18) | 268,435,456 | 1.140 | 1.108 | 1.108 | 1.253 | **235.39** | **242.37** |
| `all_cores_gcd` | `copy` | 18 (18) | 536,870,912 | 2.101 | 2.087 | 2.087 | 2.120 | **255.56** | **257.19** |
| `all_cores_gcd` | `triad` | 18 (18) | 805,306,368 | 3.243 | 3.206 | 3.206 | 3.254 | **248.30** | **251.16** |

Summary: 18-core cold-DRAM STREAM sustains **255.56 GB/s copy** (`88.1%` of the GPU's `290.0 GB/s` cold DRAM rate), **248.30 GB/s triad** (`85.6%`), and **235.39 GB/s read** (`81.2%`). Our 18-core FP64 residual GEMV (`~240 GB/s`) runs at `94–97%` of the CPU's cold-DRAM copy/triad ceiling.

---

## 3. Bench 2 — 16K & 12K 3D Modular Outer-Blocked Standard vs Lossless FastMM (`v13-snapshot`)

All runs used `--bench-only --runs 3` under `caffeinate -dis`. Every FastMM output matched the 3D outer-blocked Standard reference bit-for-bit (**`0 diffs`**).

### 3.1 Real DGEMM `N = 16384`, `s = 16`
Command: `caffeinate -dis ./build/test_metal_phase7_smirnov --bench-only --bench-n 16384 --bench-s 16 --runs 3`
Standard 3D panels: `8192 rows, 4 panels`; Standard output fingerprint: `34ff3cff70089d77`.

| Algorithm | Median (ms) | Best (ms) | TFLOP/s | Speedup vs Std 3D | Stage Breakdown (ms) | Scratch / WS (MB) | Longest GPU CB (ms) | Bit Diffs |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `Standard O(N^3) Metal` (3D) | **2553.79** | 2542.78 | **3.444** | 1.000× | `8192 rows, 4 panels` | — | — | ref |
| `smirnov (r=40)` | **2327.37** | 2319.29 | **3.779** | **1.097×** | `enc=107.9 uv=893.8 gemm=1082.5 acc=227.4 crt=14.7` | `1845.0 / 14213.2` | 2259.322 | **0** |
| `wino_smirnov (r=280)` | **2575.26** | 2567.16 | **3.416** | 0.992× | `enc=112.7 uv=609.1 gemm=1789.9 acc=313.1 crt=26.3` | `1646.1 / 14159.5` | 2515.632 | **0** |
| `auto (r=7, Winograd)` | **2252.79** | 2251.53 | **3.905** | **1.134×** | `enc=114.1 uv=129.2 gemm=1979.8 acc=90.1 crt=26.3` | `1344.0 / 13632.1` | 2189.277 | **0** |

### 3.2 Complex `2M` ZGEMM `N = 16384`, `s = 18` (`2s = 36` odd slices)
Command: `caffeinate -dis ./build/test_metal_phase7_smirnov --bench-only --bench-z --bench-n 16384 --bench-s 18 --runs 3`

| Algorithm | Median (ms) | Best (ms) | TFLOP/s | Speedup vs Std 3D | Stage Breakdown (ms) | Scratch / WS (MB) | Longest GPU CB (ms) | Bit Diffs |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `Standard O(N^3) 2M` (3D) | **5785.50** | 5782.52 | **6.081** | 1.000× | 3D modular outer-blocked | — | — | ref |
| `winograd (r=7)` | **5347.63** | 5342.48 | **6.579** | **1.082×** | `enc=270.6 uv=142.3 gemm=4844.0 acc=0.0 crt=89.4` | `576.0 / 28240.4` | 5075.721 | **0** |
| `smirnov (r=40)` | **5262.46** | 5205.24 | **6.686** | **1.099×** | `enc=305.8 uv=2027.1 gemm=2331.8 acc=548.5 crt=47.4` | `1845.0 / 29689.6` | 4954.790 | **0** |
| `wino_smirnov (r=280)` | **5712.42** | 5693.08 | **6.159** | **1.013×** | `enc=296.0 uv=1322.3 gemm=3798.7 acc=758.9 crt=87.7` | `1646.1 / 29817.3` | 5414.553 | **0** |
| `auto (r=40, Smirnov)` | **5329.92** | 5212.14 | **6.601** | **1.085×** | `enc=316.1 uv=2032.4 gemm=2369.8 acc=562.1 crt=47.6` | `1845.0 / 29689.6` | 5011.896 | **0** |

### 3.3 Real DGEMM `N = 12288`, `s = 16`
Command: `caffeinate -dis ./build/test_metal_phase7_smirnov --bench-only --bench-n 12288 --bench-s 16 --runs 3`
Standard 3D panels: `6144 rows, 4 panels`; Standard output fingerprint: `b467372f10850e21`.

| Algorithm | Median (ms) | Best (ms) | TFLOP/s | Speedup vs Std 3D | Stage Breakdown (ms) | Scratch / WS (MB) | Longest GPU CB (ms) | Bit Diffs |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `Standard O(N^3) Metal` (3D) | **1115.04** | 1114.18 | **3.328** | 1.000× | `6144 rows, 4 panels` | — | — | ref |
| `winograd (r=7)` | **1019.17** | 1018.30 | **3.641** | **1.094×** | `enc=59.8 uv=35.8 gemm=908.1 acc=0.0 crt=14.9` | `324.0 / 7236.1` | 987.932 | **0** |
| `smirnov (r=40)` | **964.30** | 963.48 | **3.848** | **1.156×** | `enc=47.6 uv=358.9 gemm=429.7 acc=119.0 crt=8.2` | `1024.0 / 7936.1` | 931.936 | **0** |
| `wino_smirnov (r=280)` | **971.89** | 971.15 | **3.818** | **1.147×** | `enc=47.3 uv=375.1 gemm=414.8 acc=125.0 crt=8.0` | `1456.0 / 8368.1` | 938.572 | **0** |
| `auto (r=40)` | **966.90** | 965.64 | **3.838** | **1.153×** | `enc=48.1 uv=359.8 gemm=431.3 acc=118.6 crt=8.2` | `1024.0 / 7936.1` | 934.133 | **0** |

### 3.4 Real DGEMM `N = 12288`, `s = 14`
Command: `caffeinate -dis ./build/test_metal_phase7_smirnov --bench-only --bench-n 12288 --bench-s 14 --runs 3`
Standard 3D panels: `6144 rows, 4 panels`; Standard output fingerprint: `06afe6784908badd`.

| Algorithm | Median (ms) | Best (ms) | TFLOP/s | Speedup vs Std 3D | Stage Breakdown (ms) | Scratch / WS (MB) | Longest GPU CB (ms) | Bit Diffs |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `Standard O(N^3) Metal` (3D) | **981.17** | 977.91 | **3.782** | 1.000× | `6144 rows, 4 panels` | — | — | ref |
| `winograd (r=7)` | **894.40** | 891.92 | **4.149** | **1.097×** | `enc=57.4 uv=31.5 gemm=792.5 acc=0.0 crt=12.4` | `324.0 / 6372.1` | 862.650 | **0** |
| `smirnov (r=40)` | **855.04** | 851.45 | **4.340** | **1.148×** | `enc=47.2 uv=316.1 gemm=381.3 acc=102.9 crt=6.8` | `1024.0 / 7072.1` | 821.721 | **0** |
| `wino_smirnov (r=280)` | **859.27** | 858.73 | **4.319** | **1.142×** | `enc=46.2 uv=328.9 gemm=368.5 acc=107.9 crt=6.7` | `1456.0 / 7504.1` | 826.233 | **0** |
| `auto (r=40)` | **865.96** | 865.26 | **4.285** | **1.133×** | `enc=45.4 uv=318.2 gemm=387.9 acc=106.9 crt=6.9` | `1024.0 / 7072.1` | 834.460 | **0** |

---

## 4. Bench 3 — CPU OpenBLAS 18-Thread `VORTEX` vs Apple Accelerate (`bench_cpu_blas`)

### 4.1 OpenBLAS 0.3.34 `DYNAMIC_ARCH` Coretype Diagnostic on M5 Pro
Two LP64 OpenBLAS 0.3.34 libraries were evaluated on M5 Pro:
1. **Homebrew OpenBLAS**: `/opt/homebrew/opt/openblas/lib/libopenblas.dylib` (`OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY USE_OPENMP MAX_THREADS=56`, `parallel=2` OpenMP)
2. **`scipy_openblas32`**: `libscipy_openblas.dylib` (`OpenBLAS 0.3.34.481.3 DYNAMIC_ARCH NO_AFFINITY MAX_THREADS=64`, `parallel=1` pthreads)

In OpenBLAS 0.3.34 `DYNAMIC_ARCH` on Apple M5 Pro:
- Leaving `OPENBLAS_CORETYPE` unset selects `corename = vortexm4`, which stays single-cluster flat at `0.486 TFLOP/s` in DGEMM and regresses to `cpu/wall = 1.00×` on real `dgetrf`/`dpotrf` (`144.99 ms` / `79.59 ms` at `N=4096`) under `scipy_openblas32`.
- Setting `OPENBLAS_CORETYPE=VORTEX` selects `corename = neoversen1` (multi-threaded NEON kernels) on both libraries and unlocks true **17.4–17.9×** CPU/wall scaling across all 18 cores.
- At `N=2048`, 18-thread `VORTEX` DGEMM is virtually identical across both builds (`784.2–789.7 GF` OpenMP vs `791.8 GF` pthreads).

### 4.2 Full `bench_cpu_blas` Results (`N = 256..8192`)
Command:
```bash
caffeinate -dis env OPENBLAS_CORETYPE=VORTEX OPENBLAS_NUM_THREADS=18 \
  OPENBLAS_DYLIB=/opt/homebrew/opt/openblas/lib/libopenblas.dylib ./build/bench_cpu_blas
```

| Backend | Threads Config | `N` | `median_ms` | `p10_ms` | `p90_ms` | `gflops` | `cpu_to_wall_ratio` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `accelerate` | `default` | 256 | 0.1092 | 0.1088 | 0.1104 | 307.13 | 0.99× |
| `accelerate` | `default` | 512 | 0.7288 | 0.6870 | 0.7322 | 368.31 | 1.00× |
| `accelerate` | `default` | 1024 | 3.2636 | 3.2515 | 3.4801 | 658.01 | 2.78× |
| `accelerate` | `default` | 2048 | 28.2401 | 26.4681 | 29.8425 | 608.35 | 2.52× |
| `accelerate` | `default` | **4096** | **247.1187** | 246.4284 | 247.1187 | **556.17** | 2.05× |
| `accelerate` | `default` | **8192** | **2042.0769** | 1984.4419 | 2042.0769 | **538.43** | 1.85× |
| `accelerate` | `1` | 4096 | 319.3970 | 318.9039 | 319.3970 | 430.31 | 1.00× |
| `accelerate` | `1` | 8192 | 2582.9485 | 2574.2459 | 2582.9485 | 425.68 | 1.00× |
| `accelerate` | `max` (`32`) | 4096 | 247.5195 | 220.8494 | 247.5195 | 555.27 | 2.03× |
| `accelerate` | `max` (`32`) | 8192 | 1970.2539 | 1948.1730 | 1970.2539 | 558.06 | 2.01× |
| `openblas` (`VORTEX`) | `1` | 4096 | 2257.1290 | 2256.8240 | 2257.1290 | 60.89 | 1.00× |
| `openblas` (`VORTEX`) | `1` | 8192 | 18001.5424 | 18001.5424 | 18001.5424 | 61.08 | 1.00× |
| `openblas` (`VORTEX`) | `6` | 4096 | 417.7362 | 416.6123 | 417.7362 | 329.01 | 5.99× |
| `openblas` (`VORTEX`) | `6` | 8192 | 3439.3333 | 3406.2920 | 3439.3333 | 319.69 | 6.00× |
| `openblas` (`VORTEX`) | `18` | 256 | 0.1205 | 0.1150 | 0.1250 | 278.56 | 10.76× |
| `openblas` (`VORTEX`) | `18` | 512 | 0.4655 | 0.4566 | 0.4729 | 576.61 | 15.85× |
| `openblas` (`VORTEX`) | `18` | 1024 | 2.9221 | 2.8804 | 3.0307 | 734.92 | 17.38× |
| `openblas` (`VORTEX`) | `18` | 2048 | 21.7548 | 21.6821 | 21.9517 | 789.71 | 17.63× |
| `openblas` (`VORTEX`) | `18` | **4096** | **165.6960** | 164.2276 | 165.6960 | **829.46** | **17.77×** |
| `openblas` (`VORTEX`) | `18` | **8192** | **1366.5006** | 1338.7875 | 1366.5006 | **804.62** | **17.86×** |

All backends produced identical output checksums at every order (`2.223303e+00` at `4096`, `-4.847025e+00` at `8192`).

---

## 5. Bench 4 — `N = 16384` OpenBLAS 18-Thread `VORTEX` Dense Solvers

### 5.1 Library Selection (`N = 4096` Preliminary 18-Thread Solver Comparison)
- `scipy_openblas32` + `OPENBLAS_CORETYPE=VORTEX` (`neoversen1`, pthreads): Real LU **73.19 ms** (`17.57×`), Real Cholesky **46.51 ms** (`18.77×`), Complex LU **328.80 ms** (`17.66×`), Complex Cholesky **173.89 ms** (`17.78×`).
- Homebrew OpenBLAS + `OPENBLAS_CORETYPE=VORTEX` (`neoversen1`, OpenMP): Real LU `101.05 ms` (`11.64×`), Real Cholesky `66.57 ms` (`9.80×`), Complex LU `336.56 ms` (`13.49×`), Complex Cholesky `202.59 ms` (`13.13×`).
- `scipy_openblas32` default (`vortexm4`, pthreads): Real LU `144.99 ms` (`1.00×`), Real Cholesky `79.59 ms` (`1.00×`).

`scipy_openblas32` with `OPENBLAS_CORETYPE=VORTEX OPENBLAS_NUM_THREADS=18` is the fastest genuine 18-thread OpenBLAS solver configuration on M5 Pro (`38–43%` faster on real LU/Cholesky than Homebrew OpenMP due to lower pthread barrier latency).

### 5.2 `N = 16384` Warm 3-Run Median Results (`nrhs = 1`, `uplo = 'L'`, `trans = 'N'`)
- **Matrix construction**: Diagonally boosted random / SPD / HPD matrices matching `tests/c/test_metal_phase7_mxp.c` and `tests/c/test_metal_phase8_zmxp.c`.
- **Runtime**: `OpenBLAS 0.3.34.481.3 DYNAMIC_ARCH NO_AFFINITY neoversen1 MAX_THREADS=64`, `parallel = 1 (pthreads)`, `num_threads = 18`.

| Solver (`N = 16384`, `nrhs = 1`) | Median Total (ms) | Median Total (s) | Factor (ms) | Solve (ms) | Eff. TFLOP/s | Median CPU/Wall | `info` | `rel_x` err | Individual Warm Runs (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| **Real LU** (`dgetrf + dgetrs`) | **4699.10** | **4.699 s** | 4634.43 | 64.67 | **0.624** | **17.83×** | `(0, 0)` | `3.09e-14` | `4699.10`, `4618.44`, `4830.83` (warmup `4239.45`) |
| **Real Cholesky** (`dpotrf + dpotrs`) | **2385.08** | **2.385 s** | 2241.12 | 142.35 | **0.615** | **17.86×** | `(0, 0)` | `1.27e-14` | `2357.96`, `2385.08`, `2386.93` (warmup `2315.85`) |
| **Complex LU** (`zgetrf + zgetrs`) | **20180.59** | **20.181 s** | 20025.69 | 152.42 | **0.581** | **17.88×** | `(0, 0)` | `4.06e-14` | `19864.95`, `20263.90`, `20180.59` (warmup `20144.58`) |
| **Complex Cholesky** (`zpotrf + zpotrs`) | **9868.48** | **9.868 s** | 9544.10 | 324.38 | **0.594** | **17.75×** | `(0, 0)` | `1.17e-14` | `9881.31`, `9868.48`, `9839.44` (warmup `9407.52`) |

---

## 6. Bench 5 — GPU 3D-Blocking Correctness Suites on Apple M5 Pro (`v13-snapshot`)

- `./build/test_ozaki_metal_phase4`: **`PASS: test_ozaki_metal_phase4 (2078 checks, 0 failures)`**
  - Includes `[Group 16] 3D modular outer-blocked DGEMM (8 layouts, odd dims, alpha/beta, ACCU/DF32, late-tile NaN)`.
- `./build/test_metal_phase5_zgemm`: **`test_metal_phase5_zgemm: 754 checks, 0 failures`**
  - Includes `[Group 12] 2M 3D modular outer blocking (all 18 layouts, aligned accum, Tk=1 reuse, late-tile NaN/imbalance)`.
