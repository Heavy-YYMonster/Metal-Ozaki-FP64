# Apple M5 Pro Final v1 Release Benchmark Archive (`v1-release-snapshot`, Unified Re-Measurement)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.
>
> **Single Source of Truth** for the final v1 release unified Apple M5 Pro re-measurement (**A6**, **A8 `N=2048`**, and **B1–B9**) executed on exact final release code commit **`v1-release-snapshot`** (`v2-memcap-release`), after landing the `balanced`-profile FastMM routing/memory-cap fixes (physical working-set routing + Tier 1 `Q7_all`/2-bank caps) and passing all dual-machine (M2 + M5 Pro) build, linkage, export, sanitizer, C, and Python `-O` release gates (`1,138 passed, 10 skipped, 0 failed`).

---

## 0. Testbed, Protocol & A6 NumPy BLAS Probe

| Parameter | Apple M5 Pro Value |
| --- | --- |
| **Commit SHA** | `v1-release-snapshot` (`v1-release-snapshot`) |
| **SoC / GPU Tile** | `Apple M5 Pro` (`Apple10`, `Metal 4`), active tile `[128, 64, 4]`, `max_safe_k_block=65536` |
| **CPU Topology** | `18` cores (`6 Super/P + 12 Perf/M`; `3 SME + 15 NEON`) |
| **Unified Memory** | `64.0 GiB` (`51.84 GiB` recommended GPU working set, `38.88 GiB` `maxBufferLength`) |
| **OS (`sw_vers`)** | `macOS 27.3` (`BuildVersion 26C60`), `Darwin 27.3.0 arm64` |
| **Toolchain / SDK** | `Apple clang version 21.0.0 (clang-2100.4.1.1)`, SDK `27.2` |
| **Unified OpenBLAS** | `OpenBLAS 0.3.34.481.3 DYNAMIC_ARCH NO_AFFINITY vortexm4 MAX_THREADS=64` (`libscipy_openblas.dylib`, pthreads `parallel=1`, `OPENBLAS_CORETYPE=VORTEX`, `18` threads, isolated to OpenBLAS subprocesses) |
| **SME+NEON Scheduler** | `OZAKI_SME_SCHEDULER=timing` (public-API tiered QoS + FMOPA contention probe) |
| **Energy Telemetry** | `mactop version: v2.1.6` (unprivileged dual-domain SoC package + SMC whole-machine) |
| **Power / Thermal** | `AC Power` under `caffeinate -dis`, `thermalState = 0 (nominal)` verified before & after **every** section and on **100%** of `mactop` samples |
| **A6 NumPy BLAS Probe** | `numpy==2.5.5` → `blas.name = "accelerate"` (`detection method = "system"`), `lapack.name = "accelerate"` — **Apple Accelerate** backs NumPy `A @ B` in `tools/bench/run_phase5.py:419` |

---

## 1. B1 — Table 1 Real FP64 DGEMM (`4096³` & `8192³`, 5 Interleaved Isolated Rounds)

Uniform $[-1, 1)$ inputs, page-aligned `NoCopy` (`packed=[0,0,0]` on 100% of GPU calls), `OZAKI_RESOURCE_PROFILE=performance`, `warmups=2` at `4096³` and `warmups=1` at `8192³`.

### 1.1 Order `4096³` (137.439 GFLOP)

| Config | Median ms [min–max] | Median TF/s [min–max] | vs Accel | vs OB 18T | vs Ours SME (`timing`) | Med CPU/Wall | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GPU Ozaki-II `s=14` (`NoCopy`) | **36.33** [36.28–36.60] | **3.783** [3.755–3.789] | 6.92× | 4.34× | 2.60× | 0.30× | `36.28, 36.38, 36.60, 36.33, 36.32` |
| GPU Ozaki-II `s=16` (`NoCopy`) | **41.26** [41.21–41.87] | **3.331** [3.283–3.335] | 6.09× | 3.82× | 2.28× | 0.26× | `41.26, 41.33, 41.87, 41.25, 41.21` |
| CPU Ours SME+NEON (`timing`) | **94.27** [93.73–101.59] | **1.458** [1.353–1.466] | 2.67× | 1.67× | 1.00× | 17.89× | `94.27, 94.28, 93.73, 94.18, 101.59` |
| CPU `scipy_openblas32` 18T `VORTEX` | **157.52** [157.17–166.25] | **0.873** [0.827–0.874] | 1.60× | 1.00× | 0.60× | 18.21× | `165.80, 157.26, 157.52, 166.25, 157.17` |
| CPU Apple Accelerate | **251.34** [230.23–270.56] | **0.547** [0.508–0.597] | 1.00× | 0.63× | 0.38× | 1.97× | `241.36, 230.23, 270.56, 270.53, 251.34` |

- **`4096³ s=14` General-BLAS vs Raw INT8 GPU Overhead**: `gpu_s14` wall median **`36.33 ms`** vs matched `raw_int8_s14` GPU-CB median **`31.10 ms`** (`61.86 TOPS`) → **`+16.80%`**.

### 1.2 Order `8192³` (1099.512 GFLOP)

| Config | Median ms [min–max] | Median TF/s [min–max] | vs Accel | vs OB 18T | vs Ours SME (`timing`) | Med CPU/Wall | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GPU Ozaki-II `s=14` (`NoCopy`) | **270.51** [270.24–271.50] | **4.065** [4.050–4.069] | 7.84× | 4.93× | 3.16× | 0.22× | `271.50, 270.51, 271.25, 270.36, 270.24` |
| GPU Ozaki-II `s=16` (`NoCopy`) | **307.58** [307.48–308.97] | **3.575** [3.559–3.576] | 6.90× | 4.34× | 2.78× | 0.20× | `308.97, 307.58, 307.58, 308.06, 307.48` |
| CPU Ours SME+NEON (`timing`) | **853.68** [822.77–888.12] | **1.288** [1.238–1.336] | 2.49× | 1.56× | 1.00× | 17.85× | `822.77, 858.54, 828.15, 853.68, 888.12` |
| CPU `scipy_openblas32` 18T `VORTEX` | **1333.38** [1244.07–1414.78] | **0.825** [0.777–0.884] | 1.59× | 1.00× | 0.64× | 17.94× | `1244.07, 1307.92, 1333.38, 1368.59, 1414.78` |
| CPU Apple Accelerate | **2122.10** [2076.45–2162.26] | **0.518** [0.509–0.530] | 1.00× | 0.63× | 0.40× | 1.76× | `2076.45, 2122.10, 2103.69, 2162.26, 2158.03` |

- **B9 Energy Trigger Check vs `v13` (`v13-snapshot`)**: `gpu_s14` `4.065` vs `4.115` (`-1.23%`), `gpu_s16` `3.575` vs `3.607` (`-0.90%`), `cpu_sme_neon_timing` `1.288` vs `1.229` (**`+4.80%`** > 3% threshold → **60 s `mactop` energy benchmark executed in Section 9**).

---

## 2. B2 — Table 2 Standard vs. FastMM `AUTO` + `balanced` Profile (`0` Bit Diffs, 5 Interleaved Isolated Rounds)

Every round executes Standard and FastMM `AUTO` (and `balanced` on 16K) in isolated subprocesses (`warmups=1`, `NoCopy` `packed=[0,0,0]`) in randomized interleaved order and verifies exact full-buffer `FNV1a-64` hash parity (`0 bit diffs` across **100%** of rounds).

| Shape & Precision | Profile | Standard `O(N³)` ms (TF/s) [min–max] | Std WS (GiB) | FastMM `AUTO` (Algo) ms (TF/s) [min–max] | FastMM WS / Extra (GiB) | Speedup vs Std | Exact Hash (`0` diffs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Real `8192³ s=16` | `performance` | 306.69 (**3.585**) [3.581–3.590] | 3.00 | `winograd`: 290.85 (**3.780**) [3.772–3.789] | 4.19 / 2.19 | **1.054×** | `cec2a4ea5a9ce683` (`0`) |
| Real `12288³ s=14` | `performance` | 971.36 (**3.820**) [3.817–3.822] | 1.48 | `smirnov`: 844.22 (**4.396**) [4.365–4.403] | 6.91 / 1.00 | **1.151×** | `8dfffbad3cbd8115` (`0`) |
| Real `12288³ s=16` | `performance` | 1108.24 (**3.348**) [3.345–3.349] | 1.69 | `smirnov`: 959.69 (**3.867**) [3.850–3.883] | 7.75 / 1.00 | **1.155×** | `20525fae86e0b0d4` (`0`) |
| Real `14336³ s=16` | `performance` | 1741.77 (**3.383**) [3.363–3.385] | 2.30 | `winograd`: 1543.45 (**3.818**) [3.813–3.818] | 10.19 / 1.00 | **1.129×** | `caa3ce5ba167c330` (`0`) |
| Real `16384³ s=14` | `performance` | 2309.78 (**3.808**) [3.782–3.876] | 2.63 | `winograd`: 1984.26 (**4.433**) [4.401–4.493] | 11.81 / 1.31 | **1.164×** | `e2ddea18ab6aca06` (`0`) |
| Real `16384³ s=16` | `performance` | 2687.81 (**3.273**) [3.235–3.281] | 3.00 | `winograd`: 2302.49 (**3.820**) [3.799–3.828] | 13.31 / 1.31 | **1.167×** | `81821c8201a5024e` (`0`) |
| Real `16384³ s=16` | **`balanced`** | *(same `std` ref)* | 3.00 | **`winograd`** (Tier 0 Mode 1): 2559.92 (**3.436**) [3.430–3.463] | **13.31** / 1.31 | **1.050×** (89.9% perf) | `81821c8201a5024e` (`0`) |
| Complex 2M `12288³ s=18` | `performance` | 2612.05 (**5.683**) [5.666–5.762] | 3.81 | `smirnov`: 2189.77 (**6.779**) [6.744–6.840] | 16.20 / 1.00 | **1.193×** | `dda5ea93348b2d1a` (`0`) |
| Complex 2M `16384³ s=18` | `performance` | 6008.61 (**5.856**) [5.765–5.890] | 6.77 | `smirnov`: 5307.31 (**6.629**) [6.563–6.679] | 28.99 / 1.80 | **1.132×** | `a242bbe62b72ef39` (`0`) |
| Complex 2M `16384³ s=18` | **`balanced`** | *(same `std` ref)* | 6.77 | **`winograd`** (Tier 1 `w=2,pp=0`): 5643.47 (**6.235**) [6.131–6.308] | **11.64** / 2.62 | **1.065×** (94.0% perf) | `a242bbe62b72ef39` (`0`) |

- **Live `balanced` A2/A3 Verification (`v1-release-snapshot`)**:
  - Real `16384³ s=16` `balanced` routes to **Level 0 Winograd Mode 1** (`13.314 GiB`, `3.436 TF`, `1.050×` Standard, `89.9%` of warm `performance` Winograd — `+6.4%` faster and `-0.24 GiB` smaller than pre-fix `balanced` Smirnov `3.230 TF / 13.55 GiB`; the `~257 ms` gap vs `performance` comes from `balanced` trimming `>= 1 GiB` idle buffers after warmup plus synchronous per-slice CBs).
  - Complex 2M `16384³ s=18` `balanced` routes to **Tier 1 Winograd Fusion #1 (`fused_crt=0, wave=2, pp=0`)** (`11.641 GiB`, `6.235 TF`, `1.065×` Standard, `94.0%` of Level 0 Smirnov `6.629 TF` — **`+10.2%` faster** and **`-7.63 GiB` (`2.49×` vs Level 0) smaller** than pre-fix `balanced` `Q7_all` `5.659 TF / 19.27 GiB`, with CRT dropping `194.1 → 89.2 ms`).
- **Unblocked `16384³ s=16` Standard GPU Stage Timeline (`collect_timeline=1`, `ws=12.00 GiB`)**: total wall `5107.1 ms` (`1.722 TF`, `48.0%` of `8192³`), of which INT8 `matmul2d` accounts for **`4932.55 ms` (`96.6%`)**, while scaling (`57.2 ms`), encode A+B (`50.7 ms`), and CRT (`26.8 ms`) total only `134.8 ms` (`2.6%`).

---

## 3. B3 — Fig. 5b `8192³` Throughput vs. Moduli Count (`s = 8..24`, `FAST`, `performance`, 5 Rounds)

| `s` | Median ms [min–max] | Median TF/s [min–max] | `60.38 / s` Ceiling (TF/s) | `% 60.38/s` | Workspace (MiB) | `NoCopy` | Raw 5 Rounds (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 8 | **161.62** [161.02–162.50] | **6.803** [6.766–6.829] | 7.548 | **90.1%** | 1537.2 | `True` | `161.32, 161.02, 162.50, 161.62, 162.00` |
| 14 | **270.69** [270.18–270.87] | **4.062** [4.059–4.070] | 4.313 | **94.2%** | 2689.2 | `True` | `270.72, 270.18, 270.36, 270.87, 270.69` |
| 16 | **308.14** [307.75–308.21] | **3.568** [3.567–3.573] | 3.774 | **94.5%** | 3073.2 | `True` | `308.15, 307.99, 307.75, 308.14, 308.21` |
| 18 | **347.90** [347.81–349.76] | **3.160** [3.144–3.161] | 3.354 | **94.2%** | 3457.2 | `True` | `347.90, 347.88, 349.76, 347.81, 348.13` |
| 19 | **374.07** [373.73–374.23] | **2.939** [2.938–2.942] | 3.178 | **92.5%** | 3649.2 | `True` | `374.09, 373.73, 373.97, 374.23, 374.07` |
| 20 | **392.50** [392.41–392.60] | **2.801** [2.801–2.802] | 3.019 | **92.8%** | 3841.2 | `True` | `392.41, 392.47, 392.60, 392.58, 392.50` |
| 21 | **412.78** [412.56–412.87] | **2.664** [2.663–2.665] | 2.875 | **92.6%** | 4033.2 | `True` | `412.56, 412.76, 412.78, 412.87, 412.80` |
| 22 | **434.27** [434.14–437.07] | **2.532** [2.516–2.533] | 2.745 | **92.2%** | 4225.2 | `True` | `434.38, 434.27, 434.27, 434.14, 437.07` |
| 23 | **452.96** [452.83–453.08] | **2.427** [2.427–2.428] | 2.625 | **92.5%** | 4417.2 | `True` | `452.93, 453.08, 452.83, 452.96, 452.96` |
| 24 | **471.55** [471.25–471.60] | **2.332** [2.331–2.333] | 2.516 | **92.7%** | 4609.2 | `True` | `471.60, 471.55, 471.25, 471.42, 471.55` |

---

## 4. B4 — Fig. 5a `4096³` Accuracy Spectrum (`s = 12..24`, `FAST`, 64-pt Exact `Fraction` Oracle)

Reuses `tools/bench/run_phase5.py`'s exact RNG seeds (`SEED=523610`, `dist_seed = SEED + 4096 + d_idx * 97`) and `sample_coordinates(4096, 4096, dist_seed, limit=64)`. Across all **52/52** `(distribution, s)` evaluations: `quantized_max_ulp = 0`, `range_violations = 0`, `crt_wrap_violations = 0`, `gemm_vs_phase3_mismatches = 0`.

### 4.1 Native FP64 (`A @ B`, Apple Accelerate-Backed NumPy) Baseline on the Exact Same 64 Points

| Distribution | `d_idx` / Seed | Native FP64 `err_elem` | Native FP64 `max_ulp` | Exact `0 ULP` Points | Min `s` (`ULP ≤ 1`) | Min `s` (`err ≤ ε₆₄`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` (`U[-1, 1)`) | `0` / `527706` | `1.276e-16` | `342` | `2/64` | **15** | **14** |
| `hpl` (`HPL (phi=0.5)`) | `1` / `527803` | `1.909e-16` | `724` | `1/64` | **16** | **15** |
| `wide_phi2` (`Wide (phi=2.0)`) | `3` / `527997` | `3.845e-15` | `367` | `3/64` | **17** | **16** |
| `wide_phi4` (`Wide (phi=4.0)`) | `4` / `528094` | `2.946e-15` | `252` | `7/64` | **20** | **19** |

### 4.2 Full `s = 12..24` Error Table (`err_elem` and `max_ulp`)

| `s` | `uniform` `err_elem` (`max_ulp`) | `hpl (φ=0.5)` `err_elem` (`max_ulp`) | `wide (φ=2)` `err_elem` (`max_ulp`) | `wide (φ=4)` `err_elem` (`max_ulp`) |
| ---: | ---: | ---: | ---: | ---: |
| 12 | `4.241e-14` (`114972`) | `3.702e-14` (`214736`) | `3.572e-12` (`536723`) | `6.714e-09` (`1522785027`) |
| 13 | `2.216e-15` (`8793`) | `2.661e-15` (`60665`) | `1.061e-13` (`12618`) | `7.520e-10` (`168634978`) |
| 14 | `1.208e-16` (`999`) | `2.774e-16` (`1645`) | `1.913e-14` (`1145`) | `2.247e-11` (`2962821`) |
| 15 | `2.461e-18` (`0`) | `1.054e-17` (`208`) | `1.119e-15` (`51`) | `5.288e-12` (`88534`) |
| 16 | `2.461e-18` (`0`) | `4.763e-18` (`1`) | `6.846e-17` (`7`) | `1.569e-13` (`75354`) |
| 17 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`1`) | `9.616e-15` (`2164`) |
| 18 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `1.102e-15` (`105`) |
| 19 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`9`) |
| 20 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`0`) |
| 21 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`0`) |
| 22 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`0`) |
| 23 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`0`) |
| 24 | `2.461e-18` (`0`) | `4.763e-18` (`0`) | `3.299e-17` (`0`) | `8.769e-17` (`0`) |

---

## 5. B5 — Complex ZGEMM `8192³` (`2M s=18`, `2M s=16`, `4M s=16`, 5 Interleaved Rounds)

| Config (`8192³`, `8N³ = 4398.05 GFLOP`, `NoCopy`) | Median ms [min–max] | Median TF/s [min–max] | Workspace (GiB) | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | --- |
| Complex `2M s=18` | **709.79** [708.48–713.60] | **6.196** [6.163–6.208] | 6.754 | `713.60, 712.08, 708.48, 709.79, 708.65` |
| Complex `2M s=16` | **635.74** [633.76–639.06] | **6.918** [6.882–6.940] | 6.004 | `634.12, 639.06, 635.74, 637.55, 633.76` |
| Complex `4M s=16` | **1253.78** [1246.19–1269.75] | **3.508** [3.464–3.529] | 7.500 | `1250.94, 1246.19, 1269.75, 1255.24, 1253.78` |

- `2M s=16` vs `4M s=16`: **`1.97×`**; `2M s=18` vs `4M s=16`: **`1.77×`**.

---

## 6. B6 — Fig. 6a `N = 16384` Dense Linear Solvers (`1 RHS`, 5 Interleaved Isolated Rounds + `balanced`)

All 29 configs × 5 rounds = **145/145** timed solves verified `info == 0`, `η ≤ 4.70×10⁻³`, AC power, and `nominal` thermal state before & after every system.

### 6.1 Real LU (`16384`, `2/3 N³ = 2932.0 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours SME | CPU/Wall | Iters | Max `η` | Idle Metal (solve→trim MB) | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| CPU Apple Accelerate (`nb=512` blocked) | **6325.83** [6165.9–6511.3] | **0.464** [0.450–0.476] | 1.00× | 0.83× | 0.54× | 1.93× | — | `1.33e-04` | 9→9 | `6165.9, 6325.8, 6283.6, 6511.3, 6334.0` |
| CPU `scipy_openblas32` 18T `VORTEX` | **5250.73** [4452.3–5410.1] | **0.558** [0.542–0.659] | 1.20× | 1.00× | 0.65× | 17.92× | — | `9.38e-05` | 9→9 | `4452.3, 4942.2, 5324.7, 5410.1, 5250.7` |
| CPU Ours SME+NEON (`timing`) | **3430.72** [3148.1–3617.9] | **0.855** [0.810–0.931] | 1.84× | 1.53× | 1.00× | 16.84× | — | `8.44e-05` | 9→9 | `3148.1, 3310.8, 3430.7, 3617.9, 3596.1` |
| Hybrid Stage 3 (`s=16`) | **1200.68** [1180.7–1227.5] | **2.442** [2.389–2.483] | 5.27× | 4.37× | 2.86× | 7.97× | — | `9.20e-05` | 3862→9 | `1180.7, 1196.2, 1200.7, 1227.5, 1202.0` |
| Hybrid Stage 2 (Ozaki-II IR `s=8`) | **767.93** [760.5–773.9] | **3.818** [3.789–3.856] | 8.24× | 6.84× | 4.47× | 6.71× | — | `2.30e-03` | 2154→9 | `760.5, 765.0, 773.9, 770.3, 767.9` |
| Hybrid Stage 1 (`AUTO/FP16`, `performance`) | **320.80** [313.8–326.5] | **9.140** [8.981–9.344] | 19.72× | 16.37× | 10.69× | 8.80× | 3 | `8.46e-04` | 584→12 | `313.8, 316.2, 320.8, 325.1, 326.5` |
| Hybrid Stage 1 (`AUTO/FP16`, **`balanced`**) | **336.51** [330.1–343.9] | **8.713** [8.525–8.883] | 18.80× | 15.60× | 10.19× | 7.21× | 3 | `8.44e-04` | 15→15 | `330.1, 339.2, 334.4, 343.9, 336.5` |

- **`balanced` vs `performance` Stage 1**: `+4.90%` wall latency (`95.3%` of peak throughput), cutting post-call idle Metal retention from `584 MB → 15 MB`.

### 6.2 Real Cholesky (`16384`, `1/3 N³ = 1466.0 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours SME | CPU/Wall | Iters | Max `η` | Idle Metal (solve→trim MB) | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| CPU Apple Accelerate (`nb=512` blocked) | **3090.45** [3017.9–3170.0] | **0.474** [0.462–0.486] | 1.00× | 0.81× | 0.61× | 2.19× | — | `2.77e-03` | 9→9 | `3157.0, 3170.0, 3090.4, 3028.6, 3017.9` |
| CPU `scipy_openblas32` 18T `VORTEX` | **2503.94** [2467.0–2615.6] | **0.585** [0.560–0.594] | 1.23× | 1.00× | 0.75× | 17.91× | — | `2.00e-03` | 9→9 | `2615.6, 2476.1, 2503.9, 2467.0, 2517.4` |
| CPU Ours SME+NEON (`timing`) | **1885.52** [1816.8–1930.1] | **0.778** [0.760–0.807] | 1.64× | 1.33× | 1.00× | 13.77× | — | `2.06e-03` | 9→9 | `1930.1, 1888.0, 1885.5, 1816.8, 1860.7` |
| Hybrid Stage 3 (`s=16`) | **584.18** [582.0–585.9] | **2.510** [2.502–2.519] | 5.29× | 4.29× | 3.23× | 7.10× | — | `2.06e-03` | 3544→9 | `585.9, 584.8, 582.0, 584.2, 583.1` |
| Hybrid Stage 2 (Ozaki-II IR `s=9`) | **407.43** [405.1–415.2] | **3.598** [3.531–3.619] | 7.59× | 6.15× | 4.63× | 9.95× | — | `2.22e-03` | 1998→9 | `415.2, 409.1, 407.4, 407.2, 405.1` |
| Hybrid Stage 1 (`AUTO/BF16`, `performance`) | **135.00** [133.1–138.3] | **10.859** [10.603–11.017] | 22.89× | 18.55× | 13.97× | 6.90× | 2 | `2.08e-03` | 551→13 | `135.0, 135.2, 133.6, 133.1, 138.3` |
| Hybrid Stage 1 (explicit `BF16`, `performance`) | **133.84** [133.1–137.7] | **10.954** [10.645–11.017] | 23.09× | 18.71× | 14.09× | 6.93× | 2 | `2.11e-03` | 551→13 | `133.7, 136.4, 137.7, 133.1, 133.8` |
| Hybrid Stage 1 (`AUTO/BF16`, **`balanced`**) | **145.81** [144.3–147.2] | **10.054** [9.959–10.156] | 21.20× | 17.17× | 12.93× | 5.44× | 2 | `2.08e-03` | 18→18 | `146.8, 144.3, 147.2, 145.6, 145.8` |

- **`balanced` vs `performance` Stage 1**: `+8.00%` wall latency (`92.6%` of peak throughput), cutting post-call idle Metal retention from `551 MB → 18 MB`.

### 6.3 Complex LU (`16384`, `8/3 N³ = 11728.1 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours SME | CPU/Wall | Iters | Max `η` | Idle Metal (solve→trim MB) | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| CPU Apple Accelerate (`$NEWLAPACK`) | **23103.08** [23021.2–23652.6] | **0.508** [0.496–0.509] | 1.00× | 0.83× | 0.42× | 1.86× | — | `1.04e-04` | 9→9 | `23097.0, 23225.5, 23652.6, 23103.1, 23021.2` |
| CPU `scipy_openblas32` 18T `VORTEX` | **19185.78** [19008.9–20752.0] | **0.611** [0.565–0.617] | 1.20× | 1.00× | 0.50× | 17.93× | — | `1.28e-04` | 9→9 | `20152.8, 20752.0, 19165.8, 19185.8, 19008.9` |
| CPU Ours SME+NEON (`timing`) | **9656.83** [9492.1–9914.1] | **1.214** [1.183–1.236] | 2.39× | 1.99× | 1.00× | 15.60× | — | `9.07e-05` | 9→9 | `9492.1, 9914.1, 9766.6, 9598.6, 9656.8` |
| Hybrid Stage 3 (`s=18`) | **3081.45** [3068.3–3126.8] | **3.806** [3.751–3.822] | 7.50× | 6.23× | 3.13× | 5.22× | — | `7.89e-05` | 8614→9 | `3072.5, 3126.8, 3082.0, 3068.3, 3081.5` |
| Hybrid Stage 2 (Ozaki-II IR `s=8`) | **1675.25** [1672.6–1695.8] | **7.001** [6.916–7.012] | 13.79× | 11.45× | 5.76× | 5.85× | — | `4.06e-03` | 4135→9 | `1672.6, 1695.8, 1674.8, 1675.2, 1676.9` |
| Hybrid Stage 1 (`AUTO/FP16`, `performance`) | **859.77** [854.2–915.9] | **13.641** [12.805–13.730] | 26.87× | 22.32× | 11.23× | 8.07× | 4 | `4.70e-03` | 1135→13 | `915.9, 878.2, 854.2, 859.8, 856.4` |
| Hybrid Stage 1 (`AUTO/FP16`, **`balanced`**) | **935.77** [884.8–947.2] | **12.533** [12.382–13.255] | 24.69× | 20.50× | 10.32× | 7.08× | 4 | `4.13e-03` | 17→17 | `942.5, 935.8, 884.8, 947.2, 886.7` |

- **`balanced` vs `performance` Stage 1**: `+8.84%` wall latency (`91.9%` of peak throughput), cutting post-call idle Metal retention from `1135 MB → 17 MB`.

### 6.4 Complex Cholesky (`16384`, `4/3 N³ = 5864.1 GFLOP`)

| Backend / Stage | Median ms [min–max] | Eff. TF/s [min–max] | vs Accel | vs OB 18T | vs Ours SME | CPU/Wall | Iters | Max `η` | Idle Metal (solve→trim MB) | Raw 5 Rounds (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| CPU Apple Accelerate (`$NEWLAPACK`) | **11730.65** [11649.0–11884.1] | **0.500** [0.493–0.503] | 1.00× | 0.85× | 0.50× | 2.02× | — | `3.04e-03` | 9→9 | `11730.7, 11662.0, 11649.0, 11884.1, 11813.1` |
| CPU `scipy_openblas32` 18T `VORTEX` | **9949.80** [9687.8–10500.4] | **0.589** [0.558–0.605] | 1.18× | 1.00× | 0.59× | 17.84× | — | `1.86e-03` | 9→9 | `9745.9, 9687.8, 10500.4, 10090.4, 9949.8` |
| CPU Ours SME+NEON (`timing`) | **5842.93** [5619.4–6118.0] | **1.004** [0.958–1.044] | 2.01× | 1.70× | 1.00× | 13.64× | — | `1.82e-03` | 9→9 | `5619.4, 5958.5, 6118.0, 5684.9, 5842.9` |
| Hybrid Stage 3 (`s=18`) | **1581.11** [1576.9–1594.8] | **3.709** [3.677–3.719] | 7.42× | 6.29× | 3.70× | 8.11× | — | `1.84e-03` | 4316→9 | `1576.9, 1580.4, 1594.8, 1582.8, 1581.1` |
| Hybrid Stage 2 (Ozaki-II IR `s=8`) | **894.81** [891.7–903.3] | **6.553** [6.492–6.576] | 13.11× | 11.12× | 6.53× | 9.15× | — | `1.83e-03` | 1924→9 | `894.8, 892.0, 903.3, 898.1, 891.7` |
| Hybrid Stage 1 (`AUTO/FP16`, `performance`) | **362.44** [361.3–365.0] | **16.179** [16.067–16.230] | 32.37× | 27.45× | 16.12× | 4.65× | 2 | `1.84e-03` | 1105→13 | `362.3, 361.3, 364.4, 362.4, 365.0` |
| Hybrid Stage 1 (`AUTO/FP16`, **`balanced`**) | **403.92** [401.7–416.3] | **14.518** [14.087–14.599] | 29.04× | 24.63× | 14.47× | 4.00× | 2 | `1.84e-03` | 18→18 | `412.4, 401.7, 416.3, 403.9, 402.9` |

- **`balanced` vs `performance` Stage 1**: `+11.44%` wall latency (`89.7%` of peak throughput), cutting post-call idle Metal retention from `1105 MB → 18 MB`.

---

## 7. B7 — Fig. 6b Solver Crossover (`N = 1024..16384`, 5 Interleaved Rounds)

In-place Stage 3 (`s=16`, adaptive `nb=0`, SME+NEON panels) vs. Ours SME+NEON CPU (`timing`).

### 7.1 Real LU Crossover

| Order `N` | Ours CPU med ms [min–max] | Ours CPU TF/s | Hybrid St3 (`s=16`) med ms [min–max] | Hybrid St3 TF/s | **Speedup (`CPU/Hyb`)** | Max `η` (Hyb) | `info==0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1024 | 7.10 [6.90–7.61] | 0.101 | 7.50 [7.38–7.96] | 0.095 | **0.946×** | `1.04e-03` | `True` |
| 2048 | 22.53 [22.02–22.85] | 0.254 | 20.00 [19.59–20.50] | 0.286 | **1.126×** | `4.94e-04` | `True` |
| 4096 | 84.71 [84.39–85.21] | 0.541 | 62.84 [61.68–67.10] | 0.729 | **1.348×** | `3.18e-04` | `True` |
| 8192 | 442.91 [431.98–453.90] | 0.827 | 234.06 [233.29–241.21] | 1.566 | **1.892×** | `1.51e-04` | `True` |
| 16384 | 3520.50 [3282.64–3722.45] | 0.833 | 1197.95 [1166.84–1212.14] | 2.448 | **2.939×** | `9.03e-05` | `True` |

### 7.2 Real Cholesky Crossover

| Order `N` | Ours CPU med ms [min–max] | Ours CPU TF/s | Hybrid St3 (`s=16`) med ms [min–max] | Hybrid St3 TF/s | **Speedup (`CPU/Hyb`)** | Max `η` (Hyb) | `info==0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1024 | 4.34 [4.27–4.62] | 0.082 | 4.17 [4.06–4.21] | 0.086 | **1.042×** | `7.73e-03` | `True` |
| 2048 | 15.92 [15.91–21.47] | 0.180 | 10.97 [10.85–11.14] | 0.261 | **1.452×** | `4.21e-03` | `True` |
| 4096 | 68.60 [67.72–69.38] | 0.334 | 32.76 [29.13–34.52] | 0.699 | **2.094×** | `3.24e-03` | `True` |
| 8192 | 332.42 [331.00–333.79] | 0.551 | 113.56 [112.19–114.52] | 1.614 | **2.927×** | `2.08e-03` | `True` |
| 16384 | 1942.91 [1914.81–1953.20] | 0.755 | 583.17 [582.37–585.64] | 2.514 | **3.332×** | `2.06e-03` | `True` |

---

## 8. B8 — Multi-RHS Stage 1 (`16K` Batched vs. Same-Source Scalar Control & `32K, 16 RHS`)

### 8.1 `N = 16384, 16 RHS`: 4-RHS Batched Krylov vs. Same-Source Scalar Control (5 Interleaved Rounds)

The same-source scalar control disables *only* the 4-RHS Krylov wave dispatch guard while keeping factorization, storage layout, and all other code identical. Note that parallel multi-threaded Stage 1 factorization is non-deterministic in low-order bits across separate runs (so full-buffer hashes differ even within the same arm, while every solve satisfies exact full-matrix `η_ref ≤ 9.03×10⁻³` and `info == 0`; deterministic bit-exact wave-vs-scalar parity on fixed factors is enforced by `test_metal_phase7_mxp` and `test_metal_phase8_zmxp`).

| Solver & Precision (`16K, 16 RHS`) | Resident | Scalar med ms [min–max] | Batched med ms [min–max] | **Total Speedup** | Krylov Speedup | Iters | Max `η` (`ref`) | `info==0` |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| Real LU (`AUTO / FP16`) | 2B FP16 | 1460.86 [1445.0–1521.4] | **594.59** [592.3–655.1] | **2.457×** | 3.408× | 3 | `1.03e-03` | `True` |
| Real Cholesky (`AUTO / BF16`) | 2B BF16 | 695.78 [693.4–790.1] | **349.98** [346.8–374.9] | **1.988×** | 2.351× | 2 | `2.27e-03` | `True` |
| Complex LU (`AUTO / FP16`) | 2B FP16 | 3356.06 [3291.1–3369.8] | **1746.93** [1732.7–1766.2] | **1.921×** | 2.536× | 4 | `9.03e-03` | `True` |
| Complex Cholesky (`AUTO / FP16`) | 2B FP16 | 1402.41 [1385.3–1437.7] | **1186.05** [1172.5–1202.7] | **1.182×** | 1.233× | 2 | `2.14e-03` | `True` |
| Real LU (explicit `BF16`, default `RESIDENT=auto`) | 4B FP32 (batch off) | 2100.79 [2070.1–2577.7] | **2074.48** [2029.7–2320.3] | **1.013×** | 1.016× | 4 | `1.32e-04` | `True` |
| Real LU (explicit `BF16`, `OZAKI_MXP_RESIDENT=bf16`) | 2B BF16 | 2042.01 [1975.4–2079.8] | **764.18** [752.1–781.0] | **2.672×** | 3.478× | 5 | `1.37e-04` | `True` |

- **Complete Default `AUTO` 4-Solver Range (`16K, 16 RHS`)**: **`1.18×–2.46×`** (Real LU `2.46×`, Real Chol `1.99×`, Complex LU `1.92×`, Complex Chol `1.18×`; with explicit `BF16` + `OZAKI_MXP_RESIDENT=bf16` Real LU reaching **`2.67×`**).

### 8.2 `N = 32768, 16 RHS`: All 4 Solvers (Default `AUTO`, 3 Rounds Each with `trim_workspace()` Between Solves)

| Solver (`32768, 16 RHS`, `AUTO`) | Median ms [min–max] | Median s | Factor / Krylov (ms) | Iters | Max `η` (exact full-matrix) | `info==0` | Raw 3 Rounds (ms) |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | --- |
| Real LU (`dgesv_mxp`, `FP16`) | **2942.6** [2941.8–2957.4] | **2.943 s** | 1502.3 / 1388.1 | 3 | `8.16e-04` | `True` | `2942.6, 2941.8, 2957.4` |
| Real Cholesky (`dposv_mxp`, `BF16`) | **1662.0** [1644.8–1667.2] | **1.662 s** | 509.1 / 1103.7 | 2 | `1.53e-03` | `True` | `1662.0, 1667.2, 1644.8` |
| Complex LU (`zgesv_mxp`, `FP16`) | **9641.3** [9595.8–9792.2] | **9.641 s** | 4159.1 / 5482.0 | 4 | `2.84e-03` | `True` | `9792.2, 9641.3, 9595.8` |
| Complex Cholesky (`zposv_mxp`, `FP16`) | **6285.8** [6240.3–6324.0] | **6.286 s** | 1895.6 / 4392.8 | 2 | `1.89e-03` | `True` | `6240.3, 6324.0, 6285.8` |

---

## 9. B9 — Fig. 6c 60 s Sustained Dual-Domain Energy at `8192³` (`mactop v2.1.6`, 100% `nominal`)

Triggered by B1's `8192³` `cpu_sme_neon_timing` delta of **`+4.80%`** (> 3% threshold vs `v13`). Each workload ran in an isolated subprocess for 60 s after warmup with a 20 s cooldown between workloads; **100%** of `mactop` samples recorded `nominal` thermal state.

| Workload (`8192³`, 60 s) | Calls | Sustained TF/s | Med Call ms | SoC Pkg W (`CPU / GPU / DRAM`) | **SoC GFLOP/J** | Wall SMC W (cov) | **Wall GFLOP/J** | Samples (`nominal`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPU: Ozaki-II (`s=14`)** | 211 | **3.863** | 284.08 | 47.44 (`4.2/35.1/8.2`) | **81.44** | 92.89 (100.0%) | **41.59** | 42/42 |
| **GPU: Ozaki-II (`s=16`)** | 193 | **3.523** | 311.17 | 51.23 (`3.7/39.1/8.5`) | **68.76** | 98.90 (100.0%) | **35.62** | 43/43 |
| CPU: Ours SME+NEON (`timing`) | 63 | **1.143** | 962.18 | 73.52 (`70.6/0.0/2.9`) | **15.55** | 107.69 (100.0%) | **10.62** | 39/39 |
| CPU: `scipy_openblas32` 18T `VORTEX` | 43 | **0.772** | 1437.94 | 79.85 (`77.5/0.0/2.4`) | **9.67** | 116.70 (100.0%) | **6.61** | 42/42 |
| CPU: Apple Accelerate | 29 | **0.520** | 2133.74 | 25.74 (`25.2/0.0/0.6`) | **20.22** | 31.10 (72.7%) | **16.74** | 44/44 |

- **`GPU Ozaki-II s=16` Energy Ratios (SoC package / Wall SMC)**:
  - vs Apple Accelerate: **`3.40×` SoC / `2.13×` wall**
  - vs Ours SME+NEON CPU: **`4.42×` SoC / `3.35×` wall**
  - vs 18T `VORTEX` OpenBLAS: **`7.11×` SoC / `5.38×` wall**
- **`GPU Ozaki-II s=14` Energy Ratios (SoC package / Wall SMC)**:
  - vs Apple Accelerate: **`4.03×` SoC / `2.48×` wall**
  - vs Ours SME+NEON CPU: **`5.24×` SoC / `3.92×` wall**
  - vs 18T `VORTEX` OpenBLAS: **`8.42×` SoC / `6.29×` wall**

---

## 10. A8 — `N = 2048` Three-Stage Adaptive Escalation Stress Capture (`nrhs = 1`, Default `AUTO`)

All 4 three-stage entry points (`dgesv_mxp`, `dposv_mxp`, `zgesv_mxp`, `zposv_mxp`) executed at **`N = 2048`, `nrhs = 1`** with default options (`ozaki_mxp_options_init` / `ozaki_zmxp_options_init`). All **26/26** cases passed `info == 0`, `A_untouched = True`, and exact full-matrix `η_ref ≤ 8.18×10⁻³` (`≤ 0.01`).

| Solver | Stress Regime (`N = 2048`) | Stage Used | `1→2` / `2→3` | Escalate Reason | Iters | `η` (exact ref) | Wall ms | `info` | `A` Untouched |
| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `dgesv_mxp` | `well_cond_kappa1e2` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 5 | `1.73e-03` | 17.92 | `0` | `True` |
| `dgesv_mxp` | `exp_1e+150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 3 | `1.76e-03` | 16.06 | `0` | `True` |
| `dgesv_mxp` | `exp_1e-150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 3 | `1.59e-03` | 17.59 | `0` | `True` |
| `dgesv_mxp` | `wide_1e+-40` | **Stage 2** | `1` / `0` | `1` (`RANGE_PREFLIGHT`) | 0 | `7.11e-04` | 293.62 | `0` | `True` |
| `dgesv_mxp` | `ill_cond_kappa1e7` | **Stage 2** | `1` / `0` | `3` (`KRYLOV_NONCONV`) | 8 | `2.43e-05` | 45.71 | `0` | `True` |
| `dgesv_mxp` | `ill_cond_kappa1e12_bimodal` | **Stage 3** | `1` / `1` | `3` (`KRYLOV_NONCONV`) | 9 | `8.97e-04` | 83.17 | `0` | `True` |
| `dposv_mxp` | `well_cond_kappa1e2` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 4 | `1.29e-03` | 10.68 | `0` | `True` |
| `dposv_mxp` | `exp_1e+150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 2 | `5.98e-03` | 9.40 | `0` | `True` |
| `dposv_mxp` | `exp_1e-150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 2 | `4.87e-03` | 12.29 | `0` | `True` |
| `dposv_mxp` | `wide_1e+-40` | **Stage 2** | `1` / `0` | `1` (`RANGE_PREFLIGHT`) | 0 | `1.09e-42` | 17.46 | `0` | `True` |
| `dposv_mxp` | `ill_cond_kappa1e7` | **Stage 2** | `1` / `0` | `4` (`NON_SPD_RETRY`) | 0 | `1.21e-05` | 24.06 | `0` | `True` |
| `dposv_mxp` | `ill_cond_kappa1e12_bimodal` | **Stage 2** | `1` / `0` | `4` (`NON_SPD_RETRY`) | 0 | `2.11e-04` | 25.74 | `0` | `True` |
| `zgesv_mxp` | `well_cond_kappa1e2` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 6 | `2.50e-03` | 34.13 | `0` | `True` |
| `zgesv_mxp` | `exp_1e+150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 4 | `4.39e-04` | 31.00 | `0` | `True` |
| `zgesv_mxp` | `exp_1e-150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 4 | `1.21e-03` | 30.71 | `0` | `True` |
| `zgesv_mxp` | `wide_1e+-40` | **Stage 2** | `1` / `0` | `1` (`RANGE_PREFLIGHT`) | 0 | `6.66e-04` | 416.50 | `0` | `True` |
| `zgesv_mxp` | `ill_cond_kappa1e7` | **Stage 2** | `1` / `0` | `3` (`KRYLOV_NONCONV`) | 7 | `2.28e-05` | 83.65 | `0` | `True` |
| `zgesv_mxp` | `ill_cond_kappa1e12_bimodal` | **Stage 3** | `1` / `1` | `3` (`KRYLOV_NONCONV`) | 8 | `8.70e-04` | 152.32 | `0` | `True` |
| `zgesv_mxp` | `imbalance_im_1e-6` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 4 | `6.01e-04` | 29.94 | `0` | `True` |
| `zposv_mxp` | `well_cond_kappa1e2` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 4 | `1.16e-03` | 18.39 | `0` | `True` |
| `zposv_mxp` | `exp_1e+150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 2 | `8.18e-03` | 17.36 | `0` | `True` |
| `zposv_mxp` | `exp_1e-150` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 2 | `6.51e-03` | 18.14 | `0` | `True` |
| `zposv_mxp` | `wide_1e+-40` | **Stage 2** | `1` / `0` | `1` (`RANGE_PREFLIGHT`) | 0 | `3.94e-42` | 148.51 | `0` | `True` |
| `zposv_mxp` | `ill_cond_kappa1e7` | **Stage 2** | `1` / `0` | `4` (`NON_SPD_RETRY`) | 0 | `5.11e-04` | 36.81 | `0` | `True` |
| `zposv_mxp` | `ill_cond_kappa1e12_bimodal` | **Stage 3** | `1` / `1` | `4` (`NON_SPD_RETRY`) | 0 | `1.38e-04` | 58.41 | `0` | `True` |
| `zposv_mxp` | `imbalance_im_1e-6` | **Stage 1** | `0` / `0` | `0` (`NONE`) | 2 | `5.19e-03` | 17.05 | `0` | `True` |
