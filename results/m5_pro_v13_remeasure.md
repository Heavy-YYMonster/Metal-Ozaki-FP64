# Apple M5 Pro Single-Commit Benchmark Archive (`v13-snapshot`, v13 Re-Measurement)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.
>
> **Single Source of Truth** for arXiv v1 revision re-measurement items **B1–B14**, **B18–B19**, and the **8192³ `64×64×2sg` Raw INT8 Ceiling**. Main single-commit items **B1–B10** were measured at exact development snapshot **`v13-snapshot`** (with local Apple M2 cross-generation parity B9 verified against byte-identical `csrc/`). Section 8 records a standalone **CPU Cold-DRAM STREAM Ceiling Sensitivity Probe** run on the same M5 Pro testbed alongside the tracked STREAM benchmark (`benchmarks/phase0/bench_cpu_stream.c`, snapshot `cpu-stream-snapshot`, archived in `results/m5_pro_v12_final_updates.md`).

---

## 0. B10 — Testbed, OS Build, Toolchain & Unified OpenBLAS Verification

| Parameter | Apple M5 Pro (Target Platform) | Apple M2 (Local B9 Parity Platform) |
| --- | --- | --- |
| **SoC / Architecture** | Apple M5 Pro (`T6050`, `Apple10`, `Metal 4` / `4.1`) | Apple M2 (`T8112`, `Apple8`, FP32-lowered MPP) |
| **CPU Topology** | 18 cores (`6 P/Super + 12 M/Performance`; `3 SME` 512-bit SVL + `15 NEON`) | 8 cores (`4 P + 4 E`; no FP64 SME) |
| **GPU Cores & Active Tile** | 20 cores with Neural Accelerators (`128×64×4sg` / `64×64×2sg`), `max_safe_k=65536` | 10 cores (`32×32×1sg`), `max_safe_k=1024` |
| **Unified Memory** | 64.0 GiB LPDDR5X (`51.8 GiB` recommended GPU working set) | 24.0 GiB LPDDR5 |
| **OS (`sw_vers`)** | **macOS `27.3` (`BuildVersion 26C5056a`)**, `Darwin 27.3.0 RELEASE_ARM64_T6050` | **macOS `27.3` (`BuildVersion 26C5056a`)**, `Darwin 27.3.0` |
| **Toolchain / SDK** | `Apple clang 21.0.0 (clang-2100.4.1.1)`, SDK `27.2` | `Apple LLVM 21.0.0 (clang-2100.4.1.1)`, SDK `27.2` |
| **Power / Thermal** | `AC Power` (140W PD adapter), `powermode=2`, **`nominal`** before & after every section | `AC Power`, `low_power_mode=False`, **`nominal`** |
| **Energy Telemetry** | `mactop v2.1.6` (unprivileged, dual-domain SoC package + SMC whole-machine) | — |
| **Commit / Build Hygiene** | `v13-snapshot` (`make clean && make -j8 build`: **0 warnings**, **0/10** core `Accelerate` links) | `csrc/` byte-identical to `v13-snapshot` (**0 warnings**, **0/10** core `Accelerate` links) |
| **Unified OpenBLAS** | `scipy_openblas32 0.3.34.481.6` (`libscipy_openblas.dylib`, **pthreads** `parallel=1`, `OPENBLAS_CORETYPE=VORTEX` → `neoversen1`, `18` threads) — **single library across ALL of B1, B4, B6** | `scipy_openblas32 0.3.34.481.3` (pthreads `parallel=1`, `VORTEX` → `neoversen1`, `8T` & `4T`) |

- **B10 OS Build Verification**: Live `sw_vers` on both M5 Pro and M2 confirms `ProductVersion: 27.3` paired with `BuildVersion: 26C5056a` (`Darwin 27.3.0`); it is genuine OS output, not a transcription error.
- **Unified `scipy_openblas32` Symbol Audit (`nm -gU`)**: Confirmed all 14 LP64 symbols (`_scipy_cblas_{d,z}gemm`, `_scipy_{d,z}{getrf,getrs,potrf,potrs}_`, `_scipy_openblas_get_{config,corename,num_threads,parallel}`) exported in one pthreads library (`15,837,784 B`) used consistently across B1, B4, and B6 via `OZAKI_OPENBLAS_DYLIB=<venv>/libscipy_openblas.dylib OPENBLAS_CORETYPE=VORTEX OPENBLAS_NUM_THREADS=18`.
- **SME+NEON Scheduler Default Note (`v13-snapshot`)**: At `v13-snapshot`, the default `OZAKI_SME_SCHEDULER` mode is **`timing`** (`CLUSTER_TIMING`: 100% public-API tiered QoS + FMOPA contention probe; `TPIDR_EL0` is **not** read by default). Explicit `OZAKI_SME_SCHEDULER=tpidr` enables `TPIDR_EL0` cluster claiming, and `OZAKI_SME_SCHEDULER=static_qos` uses pure static QoS without contention probing.
- **Protocol**: All benchmarks ran sequentially under `caffeinate -dis` on an idle machine. B1–B5 use **5 interleaved randomized rounds** with warmup before timing (isolated subprocess per config per round for B1, B2, B4, B5), reporting all 5 raw round timings, median, and min–max range.

---

## 1. B1 — CPU FP64 DGEMM Baselines (`4096³` & `8192³`, 5 Interleaved Isolated Rounds)

Command per isolated subprocess: `b1_worker <accel|openblas|sme_neon> <N> row <warmups> 1` (`warmups=2` at `4096`, `1` at `8192`). All 5 configs produced matching checksums at both sizes (`c0=-8.546084993108e-01` at `4096`).

### 1.1 Order `N = 4096` (`137.439 GFLOP`, 5 interleaved rounds)

| Config | Median ms [min–max] | Median TF/s [min–max] | Med CPU/Wall | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | --- |
| Apple Accelerate (`default`) | **238.48** [215.78–242.84] | **0.576** [0.566–0.637] | 2.18× | `242.84, 215.78, 237.47, 242.28, 238.48` |
| `scipy_openblas32` 18T `VORTEX` | **159.65** [158.82–185.02] | **0.861** [0.743–0.865] | 17.86× | `158.82, 185.02, 159.19, 159.65, 159.85` |
| Ours SME+NEON (`timing`, default) | **94.39** [94.01–100.56] | **1.456** [1.367–1.462] | 17.89× | `94.19, 95.96, 94.01, 100.56, 94.39` |
| Ours SME+NEON (`tpidr`) | **94.88** [94.66–99.01] | **1.449** [1.388–1.452] | 17.69× | `94.66, 99.01, 94.72, 94.88, 95.82` |
| Ours SME+NEON (`static_qos`) | **101.83** [101.76–104.88] | **1.350** [1.311–1.351] | 17.83× | `101.76, 101.83, 104.88, 101.77, 102.31` |

- `static_qos` vs `timing`: `-7.3%` (`-6.8%` vs `tpidr`). `timing` (100% public API) matches `tpidr` within `0.5%`.

### 1.2 Order `N = 8192` (`1099.512 GFLOP`, 5 interleaved rounds)

| Config | Median ms [min–max] | Median TF/s [min–max] | Med CPU/Wall | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | --- |
| Apple Accelerate (`default`) | **2118.79** [2039.63–2222.33] | **0.519** [0.495–0.539] | 1.75× | `2118.79, 2211.78, 2039.63, 2115.96, 2222.33` |
| `scipy_openblas32` 18T `VORTEX` | **1401.96** [1331.94–1440.16] | **0.784** [0.763–0.825] | 17.84× | `1331.94, 1420.86, 1440.16, 1401.96, 1400.24` |
| Ours SME+NEON (`timing`, default) | **894.60** [858.11–927.84] | **1.229** [1.185–1.281] | 17.70× | `880.74, 858.11, 894.60, 927.84, 927.64` |
| Ours SME+NEON (`tpidr`) | **889.78** [869.09–898.90] | **1.236** [1.223–1.265] | 17.60× | `869.09, 877.42, 895.13, 898.90, 889.78` |
| Ours SME+NEON (`static_qos`) | **957.25** [895.93–1011.67] | **1.149** [1.087–1.227] | 17.68× | `1011.67, 898.87, 962.20, 957.25, 895.93` |

- `static_qos` vs `timing`: `-6.5%` (`-7.0%` vs `tpidr`). `timing` (100% public API) matches `tpidr` within `0.5%`.

---

## 2. B2 — GPU Ozaki-II Products (`4096³` & `8192³`, 5 Interleaved Isolated Rounds, `NoCopy` `packed=0/0/0`)

Command per isolated subprocess: `b2_worker <real|cplx2m|cplx4m|raw_int8> <N> <s> <warmups>` (`packed_a=packed_b=packed_c=0` verified on 100% of calls).

| Workload | Median ms [min–max] | Median TF/s [min–max] | % INT8 Bound* | vs Accel | vs OB 18T | vs Ours SME (`timing`) | vs 1.68 TF Cap | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Real `4096³ s=14` | **35.55** [35.51–39.49] | **3.866** [3.481–3.871] | **95.1%** | **6.71×** | **4.49×** | 2.66× | 2.30× | `35.55, 39.49, 35.59, 35.51, 35.55` |
| Real `4096³ s=16` | **40.85** [40.72–47.60] | **3.365** [2.887–3.375] | **94.6%** | **5.84×** | **3.91×** | 2.31× | 2.00× | `47.60, 40.72, 40.82, 40.85, 40.87` |
| Real `8192³ s=8` *(Fig. 5b)* | **158.68** [158.50–180.18] | **6.929** [6.102–6.937] | **91.8%** | **13.35×** | **8.84×** | 5.64× | 4.12× | `180.18, 158.50, 158.68, 158.68, 158.95` |
| Real `8192³ s=14` | **267.18** [266.58–276.00] | **4.115** [3.984–4.124] | **95.4%** | **7.93×** | **5.25×** | 3.35× | 2.45× | `266.58, 267.18, 276.00, 267.18, 267.64` |
| Real `8192³ s=16` | **304.83** [304.28–306.25] | **3.607** [3.590–3.613] | **95.6%** | **6.95×** | **4.60×** | 2.93× | 2.15× | `304.28, 306.25, 304.54, 304.98, 304.83` |
| Complex `2M 4096³ s=18` | **95.26** [94.92–113.61] | **5.771** [4.839–5.792] | **91.2%** | — | — | — | — | `113.61, 94.92, 95.08, 95.26, 95.32` |
| Complex `2M 8192³ s=16` | **629.97** [626.31–638.76] | **6.981** [6.885–7.022] | **92.5%** | — | — | — | — | `626.59, 626.31, 638.76, 637.51, 629.97` |
| Complex `2M 8192³ s=18` | **703.51** [699.53–755.71] | **6.252** [5.820–6.287] | **93.2%** | — | — | — | — | `755.71, 699.53, 707.81, 703.51, 701.12` |
| Complex `4M 8192³ s=16` | **1251.81** [1247.10–1270.01] | **3.513** [3.463–3.527] | **93.1%** | — | — | — | — | `1247.10, 1269.26, 1249.79, 1251.81, 1270.01` |

- *INT8 bounds used*: `4096³` uses B8a `int8_nt_128x64_4sg` = `56.92 TOPS` (`3.56 TF` at `s=16`); `8192³` uses B8b `64×64×2sg swz=2` wall median = `60.38 TOPS` (`3.77 TF` at `s=16`, `4.31 TF` at `s=14`, `6.71 TF` for `2M s=18`).
- **`4096³ s=14` General-BLAS vs Raw INT8 GPU Overhead**: `real_4096_s14` median `35.55 ms` vs matched `raw_int8_4096_s14` `gemm_gpu_ms` median `31.08 ms` (raw 5 rounds: `30.97, 31.15, 31.02, 31.17, 31.08`) → **`+14.37%`** (well below the `+15%` target and improving on the earlier `+16.8%` Phase 4 run).
- **Complex `2M` vs `4M` (`8192³`)**: `2M s=16` (`6.981 TF`) is **`1.99×`** faster than `4M s=16` (`3.513 TF`); `2M s=18` (`6.252 TF`) is **`1.78×`** faster than `4M s=16`.

---

## 3. B3 — Lossless Finite-Ring FastMM Full Table (`0 Bit Diffs` on Every Call, 5 Interleaved Rounds)

Command per shape: `b3_runner <real|cplx> <N> <s> 5`. Every FastMM timed run (36/36 FastMM shape-scheme pairs × 5 rounds = **180 timed FastMM runs**, plus 36 warmups and 45 Standard reference runs = 225 timed runs total) passed exact `memcmp` parity (**`0 bit diffs`**) against Standard Ozaki-II (`Standard 3D outer-blocked` at `N ≥ 12288`).

| Shape & Precision | Standard $O(N^3)$ [min–max] | Winograd `<2,2,2;7>` | Smirnov `<3,3,6;40>` | Two-Level `<6,6,12;280>` | **`AUTO` Selector** | Speedup (`AUTO` / Best vs Std) | Bit Diffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real `4096³ s=16` | 41.4 ms (3.323 TF) [41.0–45.3] | 43.6 ms (3.153 TF) | 66.8 ms (2.058 TF) | 85.5 ms (1.608 TF) | `winograd`: **43.5 ms (3.157 TF)** | **0.950×** / 0.950× | **0** |
| Real `6144³ s=16` | 135.1 ms (3.433 TF) [134.6–146.9] | 132.7 ms (3.496 TF) | 153.9 ms (3.014 TF) | 175.5 ms (2.642 TF) | `winograd`: **132.3 ms (3.507 TF)** | **1.022×** / 1.022× | **0** |
| Real `8192³ s=16` | 321.5 ms (3.420 TF) [306.5–324.3] | 290.7 ms (3.782 TF) | 369.0 ms (2.979 TF) | 421.1 ms (2.611 TF) | `winograd`: **290.7 ms (3.783 TF)** | **1.106×** / 1.106× | **0** |
| Real `8192³ s=14` | 280.0 ms (3.926 TF) [273.9–291.0] | 258.5 ms (4.253 TF) | 323.9 ms (3.395 TF) | 370.4 ms (2.969 TF) | `winograd`: **259.1 ms (4.244 TF)** | **1.081×** / 1.083× | **0** |
| Real `12288³ s=16` (3D) | 1145.7 ms (3.239 TF) [1127.3–1183.7] | 1010.2 ms (3.673 TF) | 961.4 ms (3.860 TF) | 990.3 ms (3.747 TF) | `smirnov`: **967.5 ms (3.835 TF)** | **1.184×** / 1.192× | **0** |
| Real `12288³ s=14` (3D) | 986.3 ms (3.762 TF) [975.8–990.9] | 885.7 ms (4.190 TF) | 851.0 ms (4.360 TF) | 848.8 ms (4.372 TF) | `smirnov`: **849.8 ms (4.367 TF)** | **1.161×** / 1.162× | **0** |
| Real `16384³ s=16` (3D) | 2620.1 ms (3.357 TF) [2558.5–2674.5] | 2388.2 ms (3.683 TF) | 2416.3 ms (3.640 TF) | 2568.3 ms (3.425 TF) | `winograd`: **2266.3 ms (3.881 TF)** | **1.156×** / 1.156× | **0** |
| Complex `2M 8192³ s=18` | 740.5 ms (5.939 TF) [726.4–770.3] | 662.1 ms (6.642 TF) | 842.5 ms (5.220 TF) | 960.8 ms (4.577 TF) | `winograd`: **673.8 ms (6.528 TF)** | **1.099×** / 1.118× | **0** |
| Complex `2M 16384³ s=18` (3D, trim)* | 6272.8 ms (5.609 TF) [6236.1–6346.6] | 5973.4 ms (5.890 TF) | 5913.8 ms (5.949 TF) | 6168.6 ms (5.704 TF) | `smirnov`: **5842.9 ms (6.022 TF)** | **1.074×** / 1.074× | **0** |
| Complex `2M 16384³ s=18` *(warm 5-run)* | 5776.8 ms (6.091 TF) | 5556.2 ms (6.332 TF) | 5359.6 ms (6.565 TF) | 5648.6 ms (6.229 TF) | `smirnov`: **5229.6 ms (6.728 TF)** | **1.105×** | **0** |

- *Note on `cplx_16384_s18`*: In the interleaved 5-round run (`trim_between=1`), workspaces (~29 GiB FastMM / ~8 GiB Standard) were trimmed between schemes to prevent exceeding 64 GiB RAM, adding ~495 ms/call of Metal zero-page faulting to every scheme (`Std 6272.8 ms` vs `AUTO 5842.9 ms`, `1.074×`). The warm-workspace 5-run row (`test_metal_phase7_smirnov --bench-only --bench-z --bench-n 16384 --bench-s 18 --runs 5`) measures true steady-state latency (`Std 5776.8 ms / 6.091 TF` vs `AUTO(Smirnov) 5229.6 ms / 6.728 TF`, **`1.105×`**, `0 bit diffs`).
- *Note on `8192³` Standard baseline in B3 vs B2*: Sharing one `ctx` with FastMM's 2–4 GiB scratch buffers slightly slows interleaved Standard at `8192³` (`321.5 ms` vs B2 isolated `304.8 ms` at `s=16`, `740.5 ms` vs B2 isolated `703.5 ms` for `2M s=18`). Against B2's isolated Standard baseline, Winograd delivers **`1.049×`** at Real `8192³ s=16` (`3.783` vs `3.607 TF`), **`1.034×`** at Real `8192³ s=14` (`4.253` vs `4.115 TF`), and **`1.062×`** at Complex `2M 8192³ s=18` (`6.642` vs `6.252 TF`).
- At `4096³ s=16`, Winograd is **`5.1%` slower** (`0.949×`, `43.59 ms` vs `41.36 ms`), confirming the `6144³` breakeven (`1.022×`).

---

## 4. B4 — `N = 16384` Dense Linear Solvers Full Table (5 Interleaved Isolated Rounds)

All 4 systems (`nrhs = 1`, ColMajor) verified `info == 0` on 100% of runs (`5/5` per config), thermal `nominal` before & after every system. Effective TFLOP/s = standard ops ÷ total wall time (`2/3 N³` real LU, `1/3 N³` real Chol, `8/3 N³` cplx LU, `4/3 N³` cplx Chol). Unified `scipy_openblas32` 18T `VORTEX` used throughout.

### 4.1 Real LU (`16384`, `2/3 N³ = 2932.0 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours (`timing`) | Med CPU/Wall | Max `η` | `info==0` | Iters | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| CPU Apple Accelerate (`nb=512` blocked) | **6097.4** [5985.8–6366.0] | **0.481** [0.461–0.490] | 1.00× | 0.82× | 0.56× | 2.03× | `1.17e-04` | `True` | — | `6097.4, 6366.0, 5985.8, 6053.7, 6145.7` |
| CPU `scipy_openblas32` 18T `VORTEX` | **4978.0** [4762.8–5155.5] | **0.589** [0.569–0.616] | 1.22× | 1.00× | 0.69× | 17.88× | `1.14e-04` | `True` | — | `4762.8, 5155.5, 4978.0, 5066.6, 4857.8` |
| CPU Ours SME+NEON (`timing`, default) | **3440.0** [3160.8–3584.7] | **0.852** [0.818–0.928] | 1.77× | 1.45× | 1.00× | 16.77× | `1.04e-04` | `True` | — | `3160.8, 3584.7, 3440.0, 3364.8, 3508.5` |
| CPU Ours SME+NEON (`tpidr`) | **3453.4** [3069.5–3603.2] | **0.849** [0.814–0.955] | 1.77× | 1.44× | 1.00× | 16.62× | `9.73e-05` | `True` | — | `3069.5, 3603.2, 3334.7, 3538.7, 3453.4` |
| Hybrid Stage 3 (`s=16`) | **1205.8** [1183.3–1221.8] | **2.432** [2.400–2.478] | 5.06× | 4.13× | 2.85× | 8.03× | `2.59e-05` | `True` | — | `1183.3, 1201.1, 1205.8, 1221.8, 1218.6` |
| Hybrid Stage 2 (Ozaki-II IR `s=8`) | **769.5** [762.4–809.2] | **3.810** [3.623–3.846] | 7.92× | 6.47× | 4.47× | 6.68× | `2.55e-03` | `True` | — | `764.2, 809.2, 769.5, 776.3, 762.4` |
| Hybrid Stage 1 (`AUTO/FP16` + Krylov IR) | **346.1** [344.2–380.5] | **8.471** [7.705–8.520] | 17.62× | 14.38× | 9.94× | 9.13× | `8.76e-04` | `True` | 3 | `344.2, 346.1, 352.7, 380.5, 344.2` |

### 4.2 Real Cholesky (`16384`, `1/3 N³ = 1466.0 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours (`timing`) | Med CPU/Wall | Max `η` | `info==0` | Iters | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| CPU Apple Accelerate (`nb=512` blocked) | **3034.9** [3006.7–3148.3] | **0.483** [0.466–0.488] | 1.00× | 0.78× | 0.62× | 2.30× | `3.08e-03` | `True` | — | `3148.3, 3008.9, 3063.8, 3006.7, 3034.9` |
| CPU `scipy_openblas32` 18T `VORTEX` | **2352.9** [2298.7–2374.8] | **0.623** [0.617–0.638] | 1.29× | 1.00× | 0.80× | 17.79× | `1.78e-03` | `True` | — | `2325.9, 2371.8, 2352.9, 2374.8, 2298.7` |
| CPU Ours SME+NEON (`timing`, default) | **1883.0** [1809.5–1946.4] | **0.779** [0.753–0.810] | 1.61× | 1.25× | 1.00× | 13.62× | `1.87e-03` | `True` | — | `1883.0, 1889.5, 1843.4, 1809.5, 1946.4` |
| CPU Ours SME+NEON (`tpidr`) | **1839.3** [1824.7–1866.6] | **0.797** [0.785–0.803] | 1.65× | 1.28× | 1.02× | 13.42× | `1.87e-03` | `True` | — | `1866.6, 1859.0, 1832.0, 1839.3, 1824.7` |
| Hybrid Stage 3 (`s=16`) | **598.1** [594.0–627.3] | **2.451** [2.337–2.468] | 5.07× | 3.93× | 3.15× | 6.98× | `2.57e-04` | `True` | — | `594.0, 598.1, 627.3, 599.7, 596.8` |
| Hybrid Stage 2 (Ozaki-II IR `s=9`) | **421.1** [416.7–427.8] | **3.481** [3.427–3.518] | 7.21× | 5.59× | 4.47× | 9.69× | `1.83e-03` | `True` | — | `423.6, 417.9, 427.8, 421.1, 416.7` |
| Hybrid Stage 1 (explicit `BF16` + PCG-IR) | **146.5** [144.8–153.6] | **10.009** [9.547–10.121] | 20.72× | 16.06× | 12.86× | 7.80× | `9.47e-05` | `True` | 2 | `144.8, 146.5, 147.1, 146.3, 153.6` |
| Hybrid Stage 1 (`AUTO(BF16)` + PCG-IR) | **154.3** [144.0–183.9] | **9.499** [7.974–10.184] | 19.66× | 15.25× | 12.20× | 7.91× | `8.11e-05` | `True` | 2 | `146.2, 161.8, 144.0, 154.3, 183.9` |

### 4.3 Complex LU (`16384`, `8/3 N³ = 11728.1 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours (`timing`) | Med CPU/Wall | Max `η` | `info==0` | Iters | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| CPU Apple Accelerate (`$NEWLAPACK`) | **23286.0** [23045.1–23826.0] | **0.504** [0.492–0.509] | 1.00× | 0.86× | 0.46× | 1.86× | `5.78e-05` | `True` | — | `23361.1, 23826.0, 23045.1, 23286.0, 23051.8` |
| CPU `scipy_openblas32` 18T `VORTEX` | **20124.0** [19228.6–20250.0] | **0.583** [0.579–0.610] | 1.16× | 1.00× | 0.54× | 17.84× | `4.80e-05` | `True` | — | `19908.9, 20212.3, 20250.0, 20124.0, 19228.6` |
| CPU Ours SME+NEON (`timing`, default) | **10786.7** [10653.2–10980.0] | **1.087** [1.068–1.101] | 2.16× | 1.87× | 1.00× | 16.63× | `1.77e-05` | `True` | — | `10786.7, 10734.2, 10653.2, 10860.5, 10980.0` |
| CPU Ours SME+NEON (`tpidr`) | **10070.4** [9968.5–10434.5] | **1.165** [1.124–1.177] | 2.31× | 2.00× | 1.07× | 16.44× | `1.59e-05` | `True` | — | `10092.5, 10027.3, 9968.5, 10434.5, 10070.4` |
| Hybrid Stage 3 (`s=18`) | **3133.0** [3120.8–3168.7] | **3.743** [3.701–3.758] | 7.43× | 6.42× | 3.44× | 5.33× | `1.37e-05` | `True` | — | `3133.1, 3133.0, 3168.7, 3120.8, 3126.3` |
| Hybrid Stage 2 (Ozaki-II IR `s=8`) | **1731.3** [1721.3–1734.9] | **6.774** [6.760–6.813] | 13.45× | 11.62× | 6.23× | 6.19× | `2.35e-03` | `True` | — | `1731.3, 1723.9, 1734.9, 1721.3, 1731.5` |
| Hybrid Stage 1 (`AUTO/FP16` + Krylov IR) | **868.0** [848.8–918.8] | **13.511** [12.764–13.818] | 26.83× | 23.18× | 12.43× | 8.07× | `4.44e-03` | `True` | 4 | `868.0, 848.8, 918.8, 864.9, 904.5` |

### 4.4 Complex Cholesky (`16384`, `4/3 N³ = 5864.1 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours (`timing`) | Med CPU/Wall | Max `η` | `info==0` | Iters | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| CPU Apple Accelerate (`$NEWLAPACK`) | **12196.8** [12083.6–12417.7] | **0.481** [0.472–0.485] | 1.00× | 0.83× | 0.48× | 2.07× | `3.41e-03` | `True` | — | `12105.4, 12336.0, 12196.8, 12417.7, 12083.6` |
| CPU `scipy_openblas32` 18T `VORTEX` | **10109.0** [9798.2–10597.4] | **0.580** [0.553–0.598] | 1.21× | 1.00× | 0.58× | 17.70× | `2.91e-04` | `True` | — | `10597.4, 10108.8, 10109.0, 9798.2, 10464.0` |
| CPU Ours SME+NEON (`timing`, default) | **5835.5** [5745.3–6529.7] | **1.005** [0.898–1.021] | 2.09× | 1.73× | 1.00× | 13.61× | `2.01e-04` | `True` | — | `6529.7, 5826.7, 5835.5, 6045.1, 5745.3` |
| CPU Ours SME+NEON (`tpidr`) | **6057.2** [5847.8–6277.5] | **0.968** [0.934–1.003] | 2.01× | 1.67× | 0.96× | 13.44× | `2.01e-04` | `True` | — | `5847.8, 6057.2, 6089.7, 6036.2, 6277.5` |
| Hybrid Stage 3 (`s=18`) | **1580.8** [1578.7–1585.8] | **3.709** [3.698–3.714] | 7.72× | 6.39× | 3.69× | 8.17× | `2.21e-04` | `True` | — | `1580.8, 1578.7, 1580.6, 1585.8, 1585.0` |
| Hybrid Stage 2 (Ozaki-II IR `s=8`) | **900.0** [891.1–902.3] | **6.515** [6.499–6.581] | 13.55× | 11.23× | 6.48× | 9.16× | `1.70e-06` | `True` | — | `900.0, 891.1, 900.0, 896.3, 902.3` |
| Hybrid Stage 1 (`AUTO/FP16` + Krylov IR) | **366.3** [362.8–372.6] | **16.010** [15.738–16.165] | 33.30× | 27.60× | 15.93× | 4.76× | `7.73e-05` | `True` | 2 | `372.6, 371.2, 366.3, 362.8, 364.3` |

### 4.5 Cross-System Speedup Summary (`N = 16384`, 5-Round Medians)

- **Ours SME+NEON (`timing`) vs Accelerate**: **`1.61–2.16×`** (Real LU `1.77×`, Real Chol `1.61×`, Cplx LU `2.16×`, Cplx Chol `2.09×`).
- **Ours SME+NEON (`timing`) vs 18T OpenBLAS**: **`1.25–1.87×`**.
- **Hybrid Stage 3 (`s=16/18`) vs Ours SME+NEON (`timing`)**: **`2.85–3.69×`**.
- **Hybrid Stage 1 (real LU FP16 / real Chol BF16)**: **`17.6–20.7×`** vs Accelerate, **`14.4–16.1×`** vs 18T OpenBLAS, **`9.9–12.9×`** vs Ours CPU (`timing`).
- **Hybrid Stage 1 (all 4 systems)**: **`17.6–33.3×`** vs Accelerate, **`14.4–27.6×`** vs 18T OpenBLAS, **`9.9–15.9×`** vs Ours CPU (`timing`).
- **`timing` vs `tpidr` on CPU solvers**: Virtually identical on Real LU (`0.852` vs `0.849 TF`), within `2.3%` on Real Chol (`0.779` vs `0.797 TF`), `+3.8%` faster for `timing` on Cplx Chol (`1.005` vs `0.968 TF`), and `+7.1%` faster for `tpidr` on Cplx LU (`1.165` vs `1.087 TF`).
- **Accuracy**: All 29 solver configs × 5 rounds passed `info == 0` with `η ≤ 4.44×10⁻³` (Stage 1: `7.7×10⁻⁵` to `4.4×10⁻³`; Stage 3: `1.4×10⁻⁵` to `2.6×10⁻⁴`).

---

## 5. B5 — Solver Crossover for Fig. 6 (`N = 1024..16384`, 5 Interleaved Rounds)

Compares **Our SME+NEON CPU solver (`timing`)** against **Hybrid Stage 3 (`s=16`, with our SME+NEON panels, in-place `dgetrf+dgetrs` / `dpotrf+dpotrs`)** on identical matrices. Ratio = `CPU_median_ms / Hybrid_median_ms` (`> 1.0×` favors Hybrid).

### 5.1 Real LU Crossover (`N = 1024..16384`)

| Order `N` | Ours CPU med ms [min–max] | Ours CPU TF/s | Hybrid St3 (`s=16`) med ms [min–max] | Hybrid St3 TF/s | **Speedup (`CPU/Hyb`)** | Max `η` (Hyb) | `info==0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1024 | 7.03 [6.96–7.10] | 0.102 | 7.66 [7.48–7.77] | 0.093 | **0.919×** | `1.30e-03` | `True` |
| 2048 | 22.60 [22.43–24.16] | 0.253 | 20.64 [20.15–21.53] | 0.277 | **1.095×** | `7.54e-04` | `True` |
| 4096 | 87.47 [86.62–97.67] | 0.524 | 64.86 [62.31–67.18] | 0.706 | **1.348×** | `3.06e-04` | `True` |
| 8192 | 476.46 [471.54–477.83] | 0.769 | 246.79 [245.96–249.92] | 1.485 | **1.931×** | `1.62e-04` | `True` |
| 16384 | 3561.07 [3436.64–3615.71] | 0.823 | 1195.96 [1188.43–1216.97] | 2.452 | **2.978×** | `1.04e-04` | `True` |

### 5.2 Real Cholesky Crossover (`N = 1024..16384`)

| Order `N` | Ours CPU med ms [min–max] | Ours CPU TF/s | Hybrid St3 (`s=16`) med ms [min–max] | Hybrid St3 TF/s | **Speedup (`CPU/Hyb`)** | Max `η` (Hyb) | `info==0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1024 | 4.69 [4.37–4.82] | 0.076 | 4.36 [4.12–4.59] | 0.082 | **1.075×** | `6.26e-03` | `True` |
| 2048 | 16.42 [16.18–18.50] | 0.174 | 11.43 [11.31–11.78] | 0.251 | **1.437×** | `3.78e-03` | `True` |
| 4096 | 69.25 [69.09–69.67] | 0.331 | 33.08 [33.05–34.74] | 0.692 | **2.093×** | `3.83e-03` | `True` |
| 8192 | 330.35 [327.70–335.20] | 0.555 | 122.92 [121.12–124.28] | 1.491 | **2.687×** | `2.46e-03` | `True` |
| 16384 | 1900.87 [1886.94–1905.71] | 0.771 | 587.44 [584.11–591.46] | 2.496 | **3.236×** | `1.81e-03` | `True` |

- **Crossover verdict**: Even against our own 18-core SME+NEON CPU solver, Hybrid Stage 3 (`s=16`) breaks even **between `1024` and `2048` for Real LU** (`0.919× → 1.095×`, reaching **`2.98×`** at `16K`) and is **already ahead at `1024` for Real Cholesky** (`1.075× → 1.437×` at `2K`, reaching **`3.24×`** at `16K`).

---

## 6. B6 — 60s Sustained Dual-Domain Energy at `8192³` (Fig. 7, `mactop v2.1.6`, 100% `nominal`)

Each workload ran for 60 s in an isolated subprocess with a 20 s cooldown and verified `nominal` thermal state before and after (`100%` of `mactop` samples `nominal` across all 5 workloads).

| Workload (`8192³`, 60 s) | Calls | Sustained TF/s | Med Call ms | SoC Pkg W (`CPU / GPU / DRAM`) | **SoC GFLOP/J** | Wall SMC W (cov) | **Wall GFLOP/J** | Samples (`nominal`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPU: Ozaki-II (`s=14`)** | 219 | **4.004** | 271.76 | 47.04 (`1.7/36.9/8.4`) | **85.11** | 99.96 (100.0%) | **40.06** | 43/43 |
| **GPU: Ozaki-II (`s=16`)** | 189 | **3.452** | 321.35 | 46.46 (`1.5/36.5/8.4`) | **74.30** | 97.03 (100.0%) | **35.57** | 43/43 |
| CPU: Ours SME+NEON (`timing`) | 62 | **1.125** | 978.80 | 67.90 (`65.0/0.0/2.9`) | **16.56** | 104.01 (100.0%) | **10.81** | 42/42 |
| CPU: `scipy_openblas32` 18T `VORTEX` | 41 | **0.749** | 1485.44 | 75.44 (`73.0/0.0/2.4`) | **9.92** | 112.85 (100.0%) | **6.63** | 42/42 |
| CPU: Apple Accelerate | 29 | **0.524** | 2081.66 | 25.25 (`24.6/0.0/0.6`) | **20.76** | 33.04 (93.2%) | **15.87** | 44/44 |

- **`GPU Ozaki-II s=16` Energy Ratios (SoC package / Wall SMC)**:
  - vs Apple Accelerate: **`3.58×` SoC / `2.24×` wall**
  - vs Ours SME+NEON CPU: **`4.49×` SoC / `3.29×` wall**
  - vs 18T `VORTEX` OpenBLAS: **`7.49×` SoC / `5.36×` wall**
- **`GPU Ozaki-II s=14` Energy Ratios (SoC package / Wall SMC)**:
  - vs Apple Accelerate: **`4.10×` SoC / `2.52×` wall**
  - vs Ours SME+NEON CPU: **`5.14×` SoC / `3.70×` wall**
  - vs 18T `VORTEX` OpenBLAS: **`8.58×` SoC / `6.04×` wall**
- *SMC coverage note*: All 4 high-power workloads (`gpu_ozaki_s14`, `gpu_ozaki_s16`, `cpu_ours_sme_neon`, `cpu_openblas_18t`) achieved **`100.0%`** SMC wall-power sample coverage. `cpu_accelerate` had `93.2%` confirmed coverage (`41/44` samples with `system_power > 0`), consistent with earlier Phase 5 runs (`95.5%`).

---

## 7. B8 — Phase 0 Microbenchmark & Raw `8192³` `64×64×2sg` INT8 Ceiling (`v13-snapshot`)

### 7.1 Phase 0 Metal Microbenchmark (`run_phase0 --mode metal` at `v13-snapshot`)

| Probe / Kernel | `4096³` Median ms | Measured Rate | Verified |
| --- | ---: | ---: | :---: |
| AGX Vector `fp32_fma` (`MTLMathModeSafe`) | 2.683 | **7.505 TFLOP/s** | `True` |
| `matmul2d` `int8->i32` NT `128×64×4sg` | 2.41 | **56.92 TOPS** | `True` |
| `matmul2d` `int8->i32` NN `128×64×4sg` | 2.44 | **56.44 TOPS** | `True` |
| `matmul2d` `fp16->f32` NT `128×64×4sg` | 4.90 | **28.02 TFLOP/s** | `True` |
| `matmul2d` `bf16->f32` NT `128×64×4sg` | 5.06 | **27.14 TFLOP/s** | `True` |
| `matmul2d` `fp8_e4m3->f32` NT `64×64×4sg` | 4.41 | **31.20 TFLOP/s** | `True` |
| GPU Cold DRAM (`128 MiB`) / Warm SLC (`24 MiB`) | `0.463` / `0.072` | **289.81 / 347.71 GB/s** | `True` |
| INT8 Exact Accumulation & Low-Bit (`>2²⁴`) Probe | — | Exact through `K=131071` (wrap at `131072`), **8/8** low-bit exact | `True` |

### 7.2 Raw INT8 `matmul2d` `8192³` `64×64×2sg` NT Ceiling (`bench_int8_8k`, 5 runs after 2 warmups)

| `swizzle_log2` | Wall Median ms [min–max] | **Wall Median TOPS (Peak)** | GPU-CB Median ms [min–max] | **GPU-CB Median TOPS (Peak)** | `C[0,0]` Exact |
| ---: | ---: | ---: | ---: | ---: | :---: |
| `0` | 18.276 [18.263–18.315] | **60.162** (60.204) | 18.049 [18.046–18.084] | **60.919** (60.930) | `True` |
| `2` | 18.210 [18.101–18.286] | **60.380** (60.743) | 17.978 [17.902–18.055] | **61.157** (61.418) | `True` |
| `3` | 23.011 [21.809–23.487] | **47.782** (50.415) | 22.822 [21.619–23.283] | **48.177** (50.859) | `True` |

- Confirms the **`60.16–60.38 TOPS` wall (`60.92–61.16 TOPS` GPU-CB)** `8192³` `64×64×2sg` INT8 ceiling freshly at exact commit `v13-snapshot` (matching the prior `60.15 TOPS` characterization).

### 7.3 Raw 16-Bit (`FP16`/`BF16`) `matmul2d` `64×64×2sg` Ceiling (5 runs after 2 warmups)

Measured on the same `Apple M5 Pro` (`macOS 27.3`, `BuildVersion 26C5056a`, `MTLLanguageVersion4_0`, `MTLMathModeSafe`, AC power, `nominal`, `caffeinate -dis`), using the exact `64×64×2sg` tile and 5-run wall-median protocol as §7.2 (`C[0,0] == K` verified exact on all 20 configurations):

| Shape | Kernel (`64×64×2sg`) | `swz` | Wall Med ms | **Wall Med TFLOPS (Peak)** | GPU-CB Med ms | **GPU-CB Med TFLOPS** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `4096³` | `fp16->f32` | `0` / `2` | — | `30.34` / `30.29` | — | `31.93` / `31.73` |
| `4096³` | `fp16->f16` | `0` / `2` | — | `30.08` / **`30.87`** | — | `—` / `32.35` |
| `4096³` | `bf16->f32` | `0` / `2` | — | `30.21` / `30.52` | — | `31.70` / `31.87` |
| `4096³` | `bf16->bf16` | `0` / `2` | — | `30.66` / **`30.84`** | — | `—` / `32.37` |
| **`8192³`** | **`fp16->f16`** | **`0`** | **35.15** | **`31.28`** (`31.38`) | **34.91** | **`31.50`** |
| `8192³` | `fp16->f16` | `2` | 35.18 | `31.25` | 35.00 | `31.42` |
| **`8192³`** | **`bf16->bf16`** | **`0`** | **35.17** | **`31.26`** (`31.41`) | **34.98** | **`31.43`** |
| `8192³` | `bf16->bf16` | `2` | 35.19 | `31.24` | 35.00 | `31.41` |
| `8192³` | `fp16->f32` | `0` / `2` | 36.55 / 36.39 | `30.08` / `30.21` | — | `30.26` / `30.35` |
| `8192³` | `bf16->f32` | `0` / `2` | 35.51 / 35.48 | `30.97` / `30.99` | — | `31.15` / `31.18` |
| `8192×8192×1536` | `fp16->f16` | `0` / `2` | 6.48 / 6.50 | **`31.79`** / `31.74` | 6.29 / 6.28 | `32.79` / **`32.85`** |
| `8192×8192×1536` | `bf16->bf16` | `0` / `2` | 6.51 / 6.50 | `31.68` / **`31.73`** | 6.29 / 6.29 | `32.79` / `32.79` |

- **Ratio vs. sustained AGX FP32 vector ceiling (§7.4, `8.0 TFLOPS`)**: `31.28 / 7.955 = 3.93×` wall (`31.50 / 8.023 = 3.93×` GPU-CB) → **`3.9×`** (`8192³` `64×64×2sg` wall median: **`31.3 TFLOPS`**, superseding the earlier Phase 0 `128×64×4sg` `4096³` probe of `28.02 / 27.14 TFLOP/s`; relative to the short 2.5 ms §7.1 wall reading `7.505 TF`, the ratio was `4.2×`). On the rectangular solver trailing-update shape (`8192×8192×1536`), wall-median throughput reaches `31.79 TFLOPS` (`32.85 TFLOPS` GPU-CB).

### 7.4 Sustained GPU FP32 Vector Ceiling & FP32 `matmul2d` Verification (`8.0 TFLOPS`)

Measured on the same `Apple M5 Pro` (`macOS 27.3`, `BuildVersion 26C5056a`, AC power, `nominal`, `caffeinate -dis`, `MTLLanguageVersion4_0`; 7 runs after 2 warmups for FMA kernels, 5 runs after 2 warmups for `matmul2d`):

| Kernel / Probe | Config / Mode | Wall Med ms | **Wall Med TFLOPS (Peak)** | GPU-CB Med ms | **GPU-CB Med TFLOPS (Peak)** | Exact |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| Phase 0 `k_fp32_orig` (short CB) | `n=131072, it=1200`, `MTLMathModeSafe` | 2.68 | `7.507` (`7.592`) | 2.48 | **`8.129`** (`8.130`) | `True` |
| **Long `k_fp32_orig` (~25 ms)** | **`n=131072, it=12000`, `MTLMathModeSafe`** | **25.31** | **`7.955`** (`8.066`) | **25.09** | **`8.023`** (`8.137`) | `True` |
| Long `k_fp32_interleaved8` (~25 ms) | `n=131072, it=12000`, `MTLMathModeFast` | 25.27 | `7.967` (`8.073`) | 25.09 | `8.025` (`8.137`) | `True` |
| `matmul2d` FP32 GEMM `4096³` | `64×64×2sg`, `MTLMathModeSafe` | 17.73 | `7.751` | — | `7.860` | `C[0,0]==N` |
| `matmul2d` FP32 GEMM `8192³` | `64×64×2sg`, `MTLMathModeSafe` | 143.08 | `7.685` | — | `7.697` | `C[0,0]==N` |

- **Key Findings**:
  - The short 2.48 ms Phase 0 `k_fp32_orig` run (`7.507 TF` wall vs. `8.129 TF` GPU-CB) was depressed by `7.5%` solely from `~0.20 ms` Metal command-buffer launch/wait overhead.
  - Amortizing CB overhead over a ~25 ms kernel yields a sustained GPU FP32 vector ceiling of **`8.0 TFLOPS`** (`7.955 TFLOPS` wall / `8.023 TFLOPS` GPU-CB, `8.137 TFLOPS` peak — matching `20 cores × 256 FLOPs/cycle × ~1.59 GHz ≈ 8.14 TFLOPS`).
  - `matmul2d` FP32 GEMM sustains `7.751 TF` (`4096³`) and `7.685 TF` (`8192³`, `7.697 TF` GPU-CB), confirming FP32 `matmul2d` runs on the AGX vector ALUs rather than the Neural Accelerators.
  - **Sustained Neural Accelerator ratios vs. `8.0 TFLOPS` FP32 vector** (`7.955` wall / `8.023` GPU-CB):
    - **INT8 (`8192³`, `60.38` wall / `61.16` GPU-CB)**: `60.38 / 7.955 = 7.59×` wall, `61.16 / 8.023 = 7.62×` GPU-CB → **`7.6×`** (`4096³` `56.92 TOPS` → `7.2×`).
    - **FP16/BF16 (`8192³`, `31.28` wall / `31.50` GPU-CB)**: `31.28 / 7.955 = 3.93×` wall, `31.50 / 8.023 = 3.93×` GPU-CB → **`3.9×`**.

---

## 8. CPU Cold-DRAM STREAM Ceiling Sensitivity Probe (`512 MiB` & `1024 MiB` per Array, 18 Cores `6P + 12M`)

- **Provenance & Source Separation**:
  - **Pinned `main` (`v13-snapshot`)** covers all Metal/BLAS/solver/energy/Phase 0 benchmarks in Sections 0–7, 9, and 10 (`B1–B10`); `main` does **not** include the standalone CPU STREAM driver.
  - **Tracked paper-branch STREAM benchmark (`benchmarks/phase0/bench_cpu_stream.c`, commit `cpu-stream-snapshot`)**: archived in `results/m5_pro_v12_final_updates.md` (`256 MiB × 3 = 768 MiB`, `32×` the 24 MiB SLC, dynamic 1 MiB GCD chunks, normal NEON stores), sustaining **`255.56 GB/s` median (`257.19 GB/s` peak) copy**, `248.30 GB/s` triad, and `235.39 GB/s` read (`all_cores_gcd`, `18` threads). In `bench_cpu_stream.c`, `ui_threads=ncpu` under GCD is a harness dispatch configuration label rather than a runtime query of per-thread QoS or physical core residency.
  - **Ad-hoc ceiling sensitivity probe (this section & `CPU_STREAM_ceiling_probe` in `results/m5_pro_v13_remeasure.json`)**: a one-off probe driver compiled on the same M5 Pro testbed (extending beyond `cpu-stream-snapshot`'s dynamic 1 MiB chunk + normal NEON stores to test uniform static vs. P/M-weighted static stripes at `1.35×`/`1.65×`, inline-asm `ldp` reads, `vst1q` stores, and ARM64 non-temporal `stnp` stores) across `1.5 GiB` (`512 MiB × 3`, `64×` SLC) and `3.0 GiB` (`1024 MiB × 3`, `128×` SLC) working sets, 7 runs after 2 warmups, with checksum/sink verification on every run.
- **Bandwidth Definition**: Logical-byte STREAM effective bandwidth (`read = 1 × array_bytes / elapsed_s`, `copy = 2 × array_bytes / elapsed_s`, `triad = 3 × array_bytes / elapsed_s`; working sets `1.5–3.0 GiB ≫ 24 MiB` SLC).

| Working Set | Stripe Layout | `read_ldp` Med (Peak) GB/s | `copy_vst1q` Med (Peak) GB/s | `copy_stnp` Med (Peak) GB/s | `triad_vst1q` Med (Peak) GB/s | `triad_stnp` Med (Peak) GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `512 MiB × 3` (1.5 GiB) | `uniform_static` | 234.13 (236.19) | 251.11 (252.59) | **254.56 (255.96)** | 246.01 (246.38) | 242.96 (245.22) |
| `512 MiB × 3` (1.5 GiB) | `pm_weighted_1.35x` | 227.87 (239.67) | 245.31 (248.03) | **247.52 (250.99)** | 242.09 (243.44) | 236.13 (245.41) |
| `512 MiB × 3` (1.5 GiB) | `pm_weighted_1.65x` | 223.98 (232.81) | 241.83 (246.21) | **244.31 (248.21)** | 230.22 (237.76) | 231.41 (234.37) |
| `1024 MiB × 3` (3.0 GiB) | `uniform_static` | 238.24 (241.07) | 252.59 (255.32) | **254.41 (256.39)** | 247.14 (250.15) | 248.47 (249.53) |
| `1024 MiB × 3` (3.0 GiB) | `pm_weighted_1.35x` | 235.47 (236.04) | 247.26 (248.03) | **249.39 (256.66)** | 241.29 (244.94) | 239.23 (245.35) |
| `1024 MiB × 3` (3.0 GiB) | `pm_weighted_1.65x` | 223.79 (228.85) | 238.77 (240.97) | **242.87 (244.59)** | 233.69 (235.54) | 232.76 (237.69) |

- **Verdict (per-group medians & peaks)**: Across both the tracked paper-branch benchmark (`255.56 GB/s` copy median / `257.19 GB/s` peak at `256 MiB/array`, `cpu-stream-snapshot`) and this `1.5–3.0 GiB` ceiling sensitivity probe, M5 Pro's 18-core cold-DRAM logical-byte STREAM copy ceiling is **`~255 GB/s`** (`88%` of GPU cold DRAM `289.8 GB/s`). Specifically in this probe:
  - Top copy **median** group: `512 MiB × 3` `uniform_static` `copy_stnp` at **`254.56 GB/s` median (`255.96 GB/s` peak)**, with `1024 MiB × 3` `uniform_static` `copy_stnp` virtually identical at **`254.41 GB/s` median (`256.39 GB/s` peak)** (`copy_vst1q`: `252.59 GB/s` median / `255.32 GB/s` peak).
  - Top single copy **peak** sample (separate group): `1024 MiB × 3` `pm_weighted_1.35x` `copy_stnp` at **`249.39 GB/s` median (`256.66 GB/s` peak)**.
  - Top triad & read groups (`1024 MiB × 3` `uniform_static`): `triad_stnp` **`248.47 GB/s` median (`249.53 GB/s` peak)** (`triad_vst1q`: `247.14 GB/s` median / `250.15 GB/s` peak), and `read_ldp` **`238.24 GB/s` median (`241.07 GB/s` peak)**.
  - Non-temporal `stnp` improves copy by only `+0.7–1.4%` over `vst1q`, confirming Apple M5 Pro's hardware full-line streaming write path already avoids write-allocate traffic, and uniform static stripes outperform P/M-weighted static stripes.

---

## 9. B7 — `4096³` FAST Accuracy Spectrum Confirmation (`v13-snapshot`, Fig. 5a)

Code audit confirms 3D modular outer blocking (`ozaki_metal.mm` / `ozaki_metal_zgemm.mm`) only triggers for `N > 8192`. Re-running the 64-point exact `Fraction` audit across all 4 distributions in Fig. 5a (`uniform`, `hpl` `φ=0.5`, `wide_phi2` `φ=2`, `wide_phi4` `φ=4`) over `s ∈ {12,13,14,15,16,17,18,20}` confirms **`0` quantized ULP mismatches on 32/32 points** and **exact digit-for-digit agreement** with `results/m5_pro_phase5_acceptance.md` (`phase5-snapshot`):

| `s` | `uniform` `err_elem` (`max_ulp`) | `hpl (φ=0.5)` `err_elem` (`max_ulp`) | `wide (φ=2)` `err_elem` (`max_ulp`) | `wide (φ=4)` `err_elem` (`max_ulp`) |
| ---: | ---: | ---: | ---: | ---: |
| 12 | `4.241e-14` (`114972`) | `3.702e-14` (`214736`) | `3.572e-12` (`536723`) | `6.714e-09` (`1522785027`) |
| 13 | `2.216e-15` (`8793`) | `2.661e-15` (`60665`) | `1.061e-13` (`12618`) | `7.520e-10` (`168634978`) |
| 14 | `1.208e-16` (`999`) | `2.774e-16` (`1645`) | `1.913e-14` (`1145`) | `2.247e-11` (`2962821`) |
| 15 | `2.461e-18` (`0`) | `1.054e-17` (`208`) | `1.119e-15` (`51`) | `5.288e-12` (`88534`) |
| 16 | `2.461e-18` (`0`) | `4.763e-18` (`1`) | `6.846e-17` (`7`) | `1.569e-13` (`75354`) |
| 17 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`1`) | `9.616e-15` (`2164`) |
| 18 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `1.102e-15` (`105`) |
| 20 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`0`) |

---

## 10. B9 — Cross-Generation Apple M2 Parity & `4096³` Rates (Local Apple M2 vs Remote Apple M5 Pro)

### 10.1 Bit-for-Bit Cross-Generation SHA-256 Parity (`N = 2048`, `s = 14`, 8 Layouts + 3 Swizzles)

- **Canonical SHA-256 (64 hex chars, identical across all 12 variants on BOTH M2 and M5 Pro at `v13-snapshot`)**:
  `1a4128f92a7c9c86b2ec800c3c4be9782cb8c59abd17d8c005cbe58e4b53afd4`
- **Apple M2 (`Apple8`, `max_safe_k=1024`)**: `all_layouts_bit_exact=True`, `swizzle.all_digests_match=True`, `RowMajor_NN = 95.16 ms (0.180 TF)` (`8 layouts: 94.90–96.71 ms`, `swz 0/2/3: 95.04 / 95.19 / 95.23 ms`).
- **Apple M5 Pro (`Apple10`, `max_safe_k=65536`)**: `all_layouts_bit_exact=True`, `swizzle.all_digests_match=True`, `RowMajor_NN = 5.371 ms (3.199 TF)` (`8 layouts: 5.371–6.518 ms`, `swz 0/2/3: 5.379 / 5.452 / 5.418 ms`).

### 10.2 Local Apple M2 `4096³` DGEMM Rates (5 Interleaved Randomized Rounds, AC Power, `nominal`)

| Config (Local Apple M2, `4096³`) | Median ms [min–max] | Median TF/s [min–max] | Med CPU/Wall | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | --- |
| GPU Metal Ozaki-II `s=14` (`packed=0/0/0`) | **736.41** [735.91–739.18] | **0.1866** [0.1859–0.1868] | 0.02× | `739.18, 736.41, 737.45, 736.00, 735.91` |
| GPU Metal Ozaki-II `s=16` (`packed=0/0/0`) | **841.13** [840.80–841.36] | **0.1634** [0.1634–0.1635] | 0.02× | `840.80, 841.36, 841.13, 841.21, 841.08` |
| CPU Apple Accelerate (`cblas_dgemm$NEWLAPACK`, 1 AMX) | **439.17** [437.96–440.24] | **0.3130** [0.3122–0.3138] | 1.00× | `438.56, 437.96, 439.32, 440.24, 439.17` |
| CPU `scipy_openblas32` 8T `VORTEX` (4P+4E) | **638.14** [618.12–674.54] | **0.2154** [0.2038–0.2223] | 7.71× | `674.54, 618.12, 638.14, 651.83, 621.59` |
| CPU `scipy_openblas32` 4T `VORTEX` (4P) | **754.51** [752.42–758.03] | **0.1822** [0.1813–0.1827] | 3.99× | `752.80, 755.63, 754.51, 758.03, 752.42` |

- **M2 Ratios (`4096³`)**: GPU `s=14` is **`0.596×`** Apple Accelerate (Accelerate `1.68×` faster; `1.92×` faster than `s=16`), `0.867×` OpenBLAS 8T `VORTEX`, and `1.025×` OpenBLAS 4T `VORTEX` — confirming why pre-M5 GPUs without Neural Accelerators stay on CPU BLAS under chip-aware `AUTO` dispatch.
---

## 11. B11 — Isolated-Process Standard vs. FastMM Benchmark (`v13-b11-snapshot`, Zero Shape Special-Cases)

Measured on Apple M5 Pro (`macOS 27.3 / 26C5056a`, AC power, `nominal` thermal before & after, `caffeinate -dis`) at **`v13-audit-closeout` @ `v13-b11-snapshot`**, where both exact-shape special-cases (`prefer_wino_mode1` `M==16384 && s_odd==15` in `ozaki_metal_smirnov.mm` and `serial_encode_4k` `M==4096 && s==14` in `ozaki_metal.mm`) have been removed and replaced by a monotonic Apple10 dimension/memory-band policy (`resolve_wino_mode` capacity-scaled Mode 1 + `min_dim >= 14336` real Winograd Mode 1 + `volume > 4096³` concurrent encode). Every round executes each configuration in a **fresh isolated subprocess** (eliminating shared-context arena bias) in interleaved randomized order, and checks exact full-buffer bitwise `FNV1a-64` hash parity across all paths (`10/10` groups `bit_exact_all_modes=True`).

| Workload | Mode (`Resolved`) | Rounds | Median ms [min–max] | **Eff. TFLOPS [min–max]** | **vs. Isolated Std** | Workspace / Scratch (GiB) | Exact Hash |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Real `4096³` `s=14` | `std` (`std`) | 5 | **36.35** [36.28–36.77] | **3.780** [3.737–3.789] | **1.000×** | 0.66 / 0.00 | `ac962b3a40e94995` (`0` diffs) |
| Real `4096³` `s=16` | `std` (`std`) | 5 | **41.01** [40.99–41.14] | **3.352** [3.341–3.353] | **1.000×** | 0.75 / 0.00 | `c31e8f195d738774` (`0` diffs) |
| Real `8192³` `s=16` | `std` (`std`) | 5 | **307.09** [306.83–317.08] | **3.580** [3.468–3.583] | **1.000×** | 3.00 / 0.00 | `3c82dc02b3909de7` (`0` diffs) |
| Real `8192³` `s=16` | `auto` (`winograd`) | 5 | **293.18** [292.77–293.60] | **3.750** [3.745–3.756] | **1.048×** | 4.19 / 2.19 | `3c82dc02b3909de7` (`0` diffs) |
| Real `12K³` (`12288`) `s=14` | `std` (`std`) | 5 | **979.72** [979.14–981.41] | **3.788** [3.781–3.790] | **1.000×** | 1.48 / 0.00 | `6145a2f2f7231ca1` (`0` diffs) |
| Real `12K³` (`12288`) `s=14` | `auto` (`smirnov`) | 5 | **855.29** [852.43–858.41] | **4.339** [4.323–4.353] | **1.145×** | 6.91 / 1.00 | `6145a2f2f7231ca1` (`0` diffs) |
| Real `12K³` (`12288`) `s=14` | `winograd` (`winograd`) | 5 | **842.39** [840.93–843.63] | **4.405** [4.399–4.413] | **1.163×** | 8.37 / 4.43 | `6145a2f2f7231ca1` (`0` diffs) |
| Real `12K³` (`12288`) `s=16` | `std` (`std`) | 5 | **1115.96** [1115.37–1117.32] | **3.325** [3.321–3.327] | **1.000×** | 1.69 / 0.00 | `064751386197a0cb` (`0` diffs) |
| Real `12K³` (`12288`) `s=16` | `auto` (`smirnov`) | 5 | **971.30** [967.75–975.31] | **3.821** [3.805–3.834] | **1.149×** | 7.75 / 1.00 | `064751386197a0cb` (`0` diffs) |
| Real `12K³` (`12288`) `s=16` | `winograd` (`winograd`) | 5 | **958.36** [957.33–958.89] | **3.872** [3.870–3.876] | **1.164×** | 9.42 / 4.92 | `064751386197a0cb` (`0` diffs) |
| Real `14K³` (`14336`) `s=16` | `std` (`std`) | 3 | **1773.19** [1750.99–1806.73] | **3.323** [3.261–3.365] | **1.000×** | 2.30 / 0.00 | `71e7bc2cdd696c04` (`0` diffs) |
| Real `14K³` (`14336`) `s=16` | `auto` (`winograd`) | 3 | **1561.88** [1556.33–1566.77] | **3.773** [3.761–3.786] | **1.135×** | 10.19 / 1.00 | `71e7bc2cdd696c04` (`0` diffs) |
| Real `14K³` (`14336`) `s=16` | `winograd` (`winograd`) | 3 | **1559.06** [1555.38–1561.55] | **3.780** [3.774–3.789] | **1.137×** | 10.19 / 1.00 | `71e7bc2cdd696c04` (`0` diffs) |
| Real `14K³` (`14336`) `s=16` | `smirnov` (`smirnov`) | 3 | **1682.07** [1674.59–1687.18] | **3.503** [3.493–3.519] | **1.054×** | 10.67 / 1.39 | `71e7bc2cdd696c04` (`0` diffs) |
| Real `16K³` (`16384`) `s=16` | `std` (`std`) | 5 | **2670.84** [2620.77–2694.31] | **3.293** [3.265–3.356] | **1.000×** | 3.00 / 0.00 | `429a50e6d4dcdfbe` (`0` diffs) |
| Real `16K³` (`16384`) `s=16` | `auto` (`winograd`) | 5 | **2277.94** [2272.13–2311.55] | **3.861** [3.805–3.871] | **1.173×** | 13.31 / 1.31 | `429a50e6d4dcdfbe` (`0` diffs) |
| Real `16K³` (`16384`) `s=16` | `winograd` (`winograd`) | 5 | **2293.22** [2267.11–2299.75] | **3.836** [3.825–3.880] | **1.165×** | 13.31 / 1.31 | `429a50e6d4dcdfbe` (`0` diffs) |
| Real `16K³` (`16384`) `s=16` | `smirnov` (`smirnov`) | 5 | **2365.96** [2332.56–2424.20] | **3.718** [3.628–3.771] | **1.129×** | 13.88 / 1.80 | `429a50e6d4dcdfbe` (`0` diffs) |
| Real `16K³` (`16384`) `s=14` | `std` (`std`) | 3 | **2351.01** [2346.20–2353.81] | **3.741** [3.737–3.749] | **1.000×** | 2.63 / 0.00 | `405cf741dc5df919` (`0` diffs) |
| Real `16K³` (`16384`) `s=14` | `auto` (`winograd`) | 3 | **2017.83** [2007.03–2120.53] | **4.359** [4.148–4.383] | **1.165×** | 11.81 / 1.31 | `405cf741dc5df919` (`0` diffs) |
| Real `16K³` (`16384`) `s=14` | `smirnov` (`smirnov`) | 3 | **2132.98** [2122.65–2133.55] | **4.124** [4.123–4.144] | **1.102×** | 12.37 / 1.80 | `405cf741dc5df919` (`0` diffs) |
| Cplx 2M `12K³` (`12288`) `s=18` | `std` (`std`) | 5 | **2662.56** [2645.08–2672.77] | **5.575** [5.554–5.612] | **1.000×** | 3.81 / 0.00 | `ae623265146bc864` (`0` diffs) |
| Cplx 2M `12K³` (`12288`) `s=18` | `auto` (`smirnov`) | 5 | **2211.08** [2204.96–2230.90] | **6.713** [6.654–6.732] | **1.204×** | 16.20 / 1.00 | `ae623265146bc864` (`0` diffs) |
| Cplx 2M `16K³` (`16384`) `s=18` | `std` (`std`) | 5 | **6328.44** [6287.91–6463.76] | **5.560** [5.443–5.596] | **1.000×** | 6.77 / 0.00 | `d8c55c995f9ab960` (`0` diffs) |
| Cplx 2M `16K³` (`16384`) `s=18` | `auto` (`smirnov`) | 5 | **5594.10** [5531.28–5607.34] | **6.290** [6.275–6.361] | **1.131×** | 28.99 / 1.80 | `d8c55c995f9ab960` (`0` diffs) |

- **Key Findings (B11)**:
  - **Zero `AUTO` vs. explicit `Winograd` special-case gap**: At `16K` real `s=16`, `AUTO` (**`3.861 TFLOPS`**, `1.173×` isolated std) and explicit `Winograd` (**`3.836 TFLOPS`**, `1.165×`) now execute the exact same Mode 1 plan (`ws = 13.31 GiB`, within `0.6%`), cleanly eliminating the earlier `3.88` vs. `3.68 TFLOPS` discrepancy.
  - **General non-16K shape validation (`14K = 14336`, `s=16`)**: `AUTO` (`3.773 TFLOPS`, `1.135×`) and explicit `Winograd` (`3.780 TFLOPS`, `1.137×`) both beat `Smirnov` (`3.503 TFLOPS`, `1.054×`) by `+7.9%`, confirming the general `min_dim >= 14336` high-RAM real routing rule reflects real hardware/memory physics rather than a `16384` special-case.
  - **True isolated-process `12K` & `16K` speedups (zero shared-context penalty)**: Real `12K` `s=14/16` achieves **`1.145–1.149×`** (`AUTO` Smirnov) and **`1.163–1.164×`** (explicit Winograd Mode 1: `4.405 / 3.872 TFLOPS`); Real `16K` `s=16/14` achieves **`1.173× / 1.165×`** (`3.861 / 4.359 TFLOPS`); Complex 2M `12K/16K` `s=18` achieves **`1.204× / 1.131×`** (`6.713 / 6.290 TFLOPS`, FastMM workspaces `16.20 / 28.99 GiB` vs. isolated 3D-blocked std `3.81 / 6.77 GiB`).

---

## 12. B12 — Native Apple Accelerate `$NEWLAPACK` at `N = 16384` (5 Interleaved Isolated Rounds)

Measured on the same Apple M5 Pro (`macOS 27.3 / 26C5056a`, AC power, `nominal` before & after, `caffeinate -dis`, `nrhs=1`, ColMajor, identical `fill_bench_matrix` generator to B4) to quantify why Table 3 uses `nb=512` blocked Accelerate (`0.481 / 0.483 TFLOPS`) as the stronger real CPU Accelerate baseline:

| System (`N = 16384`, Native `$NEWLAPACK`) | Median ms [min–max] | **Eff. TFLOPS [min–max]** | Med CPU/Wall | Max `η` | `info==0` | Blocked `nb=512` / Native | Stage 1 / Native | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| Real LU (`dgetrf_ + dgetrs_`) | **8424.7** [8333.2–8455.9] | **0.348** [0.347–0.352] | `0.999×` | `1.46e-04` | `True` | **1.38×** | **24.3×** | `8333.2, 8424.7, 8381.9, 8436.5, 8455.9` |
| Real Cholesky (`dpotrf_ + dpotrs_`) | **6908.7** [6868.8–7016.1] | **0.212** [0.209–0.213] | `0.999×` | `3.41e-03` | `True` | **2.28×** | **47.2×** | `6868.8, 6960.9, 6908.7, 7016.1, 6898.3` |

- Native Apple Accelerate `dgetrf$` and `dpotrf$` execute single-threaded (`cpu/wall = 0.999×`), making our `nb=512` blocked Accelerate baseline (`0.481 / 0.483 TFLOPS`, `2.03–2.30×` CPU/Wall) **`1.38×` faster on Real LU** and **`2.28×` faster on Real Cholesky** than Apple's own native LAPACK routines.

---

## 13. B13 — Exact B4 Solver Matrix Generators & Condition-Number Characterization

Exact bitwise generator formulas from `tests/c/test_metal_phase7_mxp.c:1450-1471` (`fill_bench_matrix`, `xorshift64*`) and `tests/c/test_metal_phase8_zmxp.c:168-204` (`fill_well_cond_zlu` / `fill_well_cond_hpd`):

- **Real LU**: $A_{ij} \sim \mathcal{U}(-1, 1)$, diagonal $A_{jj} \mathrel{+}= (-1)^j (\sqrt{N} + 2.0)$ — **non-diagonally-dominant**, well-conditioned shifted random matrix (triggers partial pivoting).
- **Real Cholesky (SPD)**: Symmetric $A_{ij} \sim 0.5\,\mathcal{U}(-1, 1)$ ($i > j$), diagonal $A_{jj} = N + 2.5 + 0.5|u|$ — **strictly diagonally dominant** SPD.
- **Complex LU**: $\operatorname{Re}(A_{ij}), \operatorname{Im}(A_{ij}) \sim \mathcal{U}(-1, 1)$, diagonal $A_{jj} \mathrel{+}= ((-1)^j + 0.5i\,(-1)^{\lfloor j/2\rfloor})(\sqrt{N} + 2.5)$ — **non-diagonally-dominant**, well-conditioned shifted random matrix.
- **Complex Cholesky (HPD)**: Hermitian $A_{ij} = 0.4(u_r + iu_i)$ ($i > j$), diagonal $A_{jj} = N + 2.5 + 0.5|u|$ — **strictly diagonally dominant** HPD.

| System | `N=256` $\kappa_2$ ($\kappa_\infty$) | `N=512` $\kappa_2$ ($\kappa_\infty$) | `N=1024` $\kappa_2$ ($\kappa_\infty$) | `N=2048` $\kappa_2$ ($\kappa_\infty$) | `min_dd` (`N=2048`) | Asymptotic `N=16384` Estimate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Real LU | 4.62 (89.6) | 5.08 (172.3) | 5.51 (336.9) | **5.83** (659.3) | `0.044` (non-DD) | $\kappa_2 \approx 6.5\text{--}7$, $\kappa_\infty \approx 5.3 \times 10^3$ |
| Real Cholesky (SPD) | 1.073 (1.65) | 1.052 (1.61) | 1.036 (1.59) | **1.026** (1.58) | `3.863` (strict DD) | $\kappa_2 \approx 1.009$, $\kappa_\infty \approx 1.58$ |
| Complex LU | 7.67 (159.3) | 8.85 (336.5) | 10.19 (680.4) | **11.07** (1367.2) | `0.033` (non-DD) | $\kappa_2 \approx 13\text{--}15$, $\kappa_\infty \approx 1.1 \times 10^4$ |
| Complex Cholesky (HPD) | 1.083 (1.76) | 1.058 (1.74) | 1.041 (1.74) | **1.029** (1.73) | `3.181` (strict DD) | $\kappa_2 \approx 1.010$, $\kappa_\infty \approx 1.73$ |

---

## 14. B14 — `main` (`v13-snapshot`) M5 Pro Breakeven Control (`run_phase4.py --sections breakeven`)

Control verification on Apple M5 Pro (`macOS 27.3 / 26C5056a`, AC power, `nominal`, `--batches 2 --samples 3 --warmups 1 --seed 523610 --omit-openblas`) at unmodified `main` (`v13-snapshot`):

| `n` | Metal ms (GFLOPS) | CPU NEON ms | Accelerate ms (GFLOPS) | Metal / Accelerate |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.252 (16.6) | 0.199 | 0.010 (409.2) | `0.04×` |
| 256 | 1.180 (28.4) | 3.803 | 0.176 (190.6) | `0.15×` |
| 512 | 1.588 (169.1) | 13.929 | 0.560 (479.3) | `0.35×` |
| **1024** | **4.855 (442.4)** | 108.213 | **3.330 (645.0)** | **`0.69×`** |
| **2048** | **5.779 (2973.0)** | 1355.663 | **26.466 (649.1)** | **`4.58×`** |
| 4096 | 36.374 (3778.4) | 14048.903 | 211.929 (648.5) | `5.83×` |

- Confirms unmodified `main` (`v13-snapshot`) already exhibits `crossover_vs_accelerate = 2048` on macOS 27.3 (`1024³`: Metal `4.855 ms` vs. Accelerate `3.330 ms` at `645.0 GFLOPS`); `v13-audit-closeout` (`v13-audit-closeout-snapshot`: `4.557–4.750 ms`) introduces zero breakeven regression.

---

## 15. B18 — Apple M5 Pro CPU FP64/FP32 Unit Peaks & `1.68 TFLOPS` Modeled Ceiling Archive

Copied verbatim from the published companion repository [`Heavy-YYMonster/Apple-M5-SME-Research`](https://github.com/Heavy-YYMonster/Apple-M5-SME-Research) (`v1.0.0`, MIT license; `README.md` Tables I–II and `results/m5-pro-self-elect-20261201/summary.json`, `source_sha: 0fd7e536220084b6ef4cfe78c6a4a4fe2813477e`) on the same 18-core Apple M5 Pro (`6 P/Super + 12 M/Performance` across three 6-core clusters, `SVL = 64 B`, macOS `27.3`), so every CPU compute ceiling cited in the paper can be audited directly from this repository.

### 15.1 Per-Unit Register-Resident Microbenchmark Medians (10 runs each, 250 ms windows)

| CPU Compute Unit | Issue Rate / Width | Measured Clock | **FP64 Median (GFLOPS)** | **FP32 Median (GFLOPS)** |
| --- | --- | ---: | ---: | ---: |
| P-cluster SME (`UI` QoS, 1 unit) | `1.00 FMOPA`/cycle | `4.22 GHz` | **546.5** | **2,185.3** |
| M-cluster SME (`Default` QoS, per cluster; 2 clusters) | `0.25 FMOPA`/cycle | `4.30 GHz` | **139.8** (`279.6` total) | **559.3** (`1,118.6` total) |
| M-cluster SME (`Background` QoS, per cluster) | `0.25 FMOPA`/cycle | `1.34 GHz` | 42.8 | 171.0 |
| All 18 cores NEON (`6 × 4-wide` + `12 × 3-wide` 128-bit FMA) | `60` FMA pipes total | `4.26 GHz` | **1,020.5** (`1.02 TFLOPS`) | **2,038.7** (`2.04 TFLOPS`) |
| All 3 SME units combined (3 threads, best 3-cluster runs) | `1.50` P-SME equiv. | — | `~826` (`811.3` at 13T) | `~3,304` (`3,246.3` at 13T) |

### 15.2 Hybrid `SME + NEON` Ceiling Breakdown (`m5-pro-self-elect-20261201`, 10 runs, 250 ms windows)

| Configuration | **FP64 Total (GFLOPS)** | FP64 Split (`SME + NEON`) | **FP32 Total (GFLOPS)** | FP32 Split (`SME + NEON`) | 3-Cluster Coverage |
| --- | ---: | --- | ---: | --- | ---: |
| Best static split (`4+14` FP64 / `6+12` FP32) | **1,480.0** | `696.7 + 784.6` | **4,467.7** | `3,123.6 + 1,342.0` | `45.8%` / `83.8%` |
| Placement-aware claiming (`TPIDR_EL0`) | **1,619.5** (`-3.4%` vs ceiling) | `781.9 + 837.4` | **4,839.2** (`-3.3%` vs ceiling) | `3,159.4 + 1,680.0` | `99.3%` / `98.8%` |
| **Analytical pinned ceiling (`3 SME + 15 NEON`)** | **1,676.2** (**`1.68 TFLOPS`**) | 1 SME/cluster + remaining 5 P + 10 M NEON | **5,002.9** (**`5.00 TFLOPS`**) | 1 SME/cluster + remaining 5 P + 10 M NEON | `100%` (modeled) |

---

## 16. B19 — Product Benchmark Input Distribution Provenance

- **Uniform $[-1, 1)$ across all product benchmarks**: Every tracked matrix-product test and benchmark driver in this repository generates real entries (and both real/imaginary parts of complex entries) independently and uniformly on $[-1, 1)$:
  - `tools/bench/run_phase4.py` (`NumPy PCG64` `rng.random(shape) * 2.0 - 1.0`, verified in `results/m5_pro_phase4_acceptance.json` and `results/m2_phase4_acceptance.json`);
  - `tests/c/test_metal_phase7_smirnov.c:37-38` (`xorshift64*` `((double)(x >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0`);
  - `tests/c/test_ozaki_metal_phase4.c:86-88` (`splitmix64` `U[-1, 1)`);
  - Section 11 (B11) isolated FastMM/Standard driver (`xorshift64*` `U[-1, 1)`), which also independently re-measured `4096³ s=14/16` (`3.780 / 3.352 TFLOPS`) and `8192³ s=16` (`3.580 TFLOPS`), matching Section 2 (B2) within `< 1%` on shared `s=16` paths (`3.365` and `3.607 TFLOPS`).
- **Data-independence note**: In Ozaki-II fast scaling mode (`OZAKI_SCALE_FAST`), kernel dispatch counts, tile dimensions, and INT8 `matmul2d` work depend solely on `(M, N, K, s)` and are independent of finite input values.
