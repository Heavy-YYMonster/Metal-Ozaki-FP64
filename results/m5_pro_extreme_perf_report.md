# Metal-Ozaki-FP64 Same-Snapshot Performance & Roofline Archive (Apple M5 Pro & M2, `v1.0.0`)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.
>
> **Archive Scope**: Consolidated, reproducible hardware characterization, accuracy verification, matched CPU baselines, and adaptive precision solver evaluation on **Apple M5 Pro (Apple10)** with dual-machine bit-exactness verification on **Apple M2 (Apple8)**.
> **Unified Code Snapshot**: Release baseline **`phase4-m5-snapshot`** (`phase4-m5-snapshot`, tree `phase4-m5-tree`, macOS `27.3 / 26C5056a`, SDK `27.2`, Apple LLVM `21.0.0`).
> **Protocol**: AC power, `thermal_state == nominal` pre- and post-run, `caffeinate -dis`, zero competing compute processes, zero environment variables (`OOB`) unless explicitly noted, warm 3-run medians (5 runs after 2 warmups for `4096³` CPU GEMMs). Unchanged Phase 5 60s dual-domain energy (`phase5-snapshot`, `results/m5_pro_phase5_acceptance.md`), Phase 5 ecosystem (`phase5-zgemm-snapshot`, `results/m5_pro_phase5_zgemm_ecosystem.md`), and historical Round 1–8 tile-characterization probes are explicitly labeled.

---

## 1. Hardware & Microarchitectural Roofline Ground Truth

### 1.1 Platform Fingerprints (`phase4-m5-snapshot`)

| Parameter | Apple M5 Pro (Target Platform) | Apple M2 (Verification Platform) |
| --- | --- | --- |
| **SoC / Architecture** | Apple M5 Pro (`Apple10`, `Metal 4` / `4.1`) | Apple M2 (`Apple8`, FP32-lowered MPP) |
| **CPU Topology** | 18 cores (`6 Super + 12 Performance`, `3 SME` 512-bit SVL + `15 NEON`) | 8 cores (`4 P + 4 E`, no FP64 SME) |
| **GPU Cores & Tile** | 20 cores with Neural Accelerators (`64×64×2sg` / `64×64×4sg` / `128×64×4sg`) | 10 cores (`32×32×1sg`) |
| **Safe INT8 `K` Block** | `65536` (exact `int32` verified through `K = 131071`, wrap at `131072`) | `1024` (FP32-lowered guard) |
| **Unified Memory** | 64.0 GiB LPDDR5X (`51.8 GiB` recommended GPU working set) | 24.0 GiB LPDDR5 |
| **OS / Toolchain** | macOS `27.3` (`26C5056a`), SDK `27.2`, Apple LLVM `21.0.0` | macOS `27.3`, SDK `27.2`, Apple LLVM `21.0.0` |
| **Linkage Hygiene** | **0 `Accelerate.framework`** links across all 16 core targets | **0 `Accelerate.framework`** links across all 16 core targets |

### 1.2 Apple10 GPU NAX (`mpp::matmul2d`) Tile & Precision Ceilings (M5 Pro)

Phase 0 `matmul2d` probes (`int8_nn_128x64_4sg`, `int8_nt_128x64_4sg`, `fp8e4m3_nt_64x64_4sg`) were re-verified at `phase4-m5-snapshot` (`results/m5_phase0_summary.md`); historical Round 1–9 standalone tile sweeps (`60.15 TOPS` / `RMW` rates) establish the microarchitectural ceilings used throughout adaptive Stage 1 dispatch:

| Kernel (`mpp::matmul2d`) | `4096³` WO | `8192³` WO | `8192²×1024` RMW | `8192²×1536` RMW | Architectural Verdict / Snapshot |
| --- | ---: | ---: | ---: | ---: | --- |
| `int8->i32 128×64×4sg` | **56.81–57.00 TOPS** *(2.41 ms)* | 49.64 TOPS* | — | — | `4096³` NN/NT re-verified at `phase4-m5-snapshot`; `*` `8192³` Round 1–8 probe |
| `int8->i32 64×64×2sg` | 46.62 TOPS* | **60.15 TOPS*** *(sub: 63.53)* | — | — | Primary Ozaki-II & FastMM tile (`swz=2..3`, Round 1–9 characterization) |
| `fp16->f32 128×64×4sg` | 28.20 TF | — | — | — | Re-verified at `phase4-m5-snapshot` (`m5_phase0_summary.md`, `4.87 ms`) |
| `fp8e4m3->f32 64×64×4sg` | **31.02 TF** *(4.43 ms)* | — | — | — | Re-verified at `phase4-m5-snapshot` (**rate-matched to FP16/BF16, NOT 2×**) |
| `fp16->f32 64×64×4sg` *(hist.)* | 24.06 TF | 22.51 TF | 5.69 ms (24.14 TF) | 7.80 ms (26.43 TF) | Register-pressure limited (`herk` symmetric path uses `64×64×4sg`) |
| `fp16->f32 64×64×2sg` *(hist.)* | 30.55 TF | 27.71 TF | 4.72 ms (29.11 TF) | 6.74 ms (30.58 TF) | #1 ColMajor RMW tile (`+21–31%`), zero-waste square GEMM |
| `fp16/bf16->f16/bf16 64×64×2sg` *(hist.)* | — | — | **4.45 / 4.46 ms (30.87 / 30.84 TF)** | **6.54 / 6.52 ms (31.51 / 31.62 TF)** | Resident 2-byte trailing (`1/2` DRAM traffic); BF16 preserves `1e±38` range |
| `fp8e4m3->f32/bf16 64×64×2sg` *(hist.)* | 31.20 TF | 32.72 TF | 4.43 ms (31.05 TF) | 6.50 ms (31.70 TF) | Same ceiling as FP16/BF16; retained lazy opt-in for future M6/M7 |
| `fp32->f32 64×64×{2,4}sg` *(hist.)* | 7.76–7.81 TF | 7.86–7.91 TF | 17.92 ms (7.67 TF) | 26.69 ms (7.72 TF) | Exact FP32 trailing fallback (unswizzled) |

### 1.3 Corrected Unified Memory & 18-Core CPU Ceilings (M5 Pro, Re-Verified at `phase4-m5-snapshot`)

> **Multi-Core Unified-Memory Finding**: Phase 0's `bench_slc_handoff` CPU Read peak (`94.39 GB/s` warm at 16 MiB / `87.14 GB/s` cold at 24 MiB) is **single-threaded**. Across all 18 CPU cores, NEON FP64 residual passes sustain **`239.3–241.1 GB/s`** (~83% of the shared `290.0 GB/s` LPDDR5X DRAM fabric).

| Subsystem & Path | Scope / Shape | Measured Rate (`phase4-m5-snapshot`) | Notes |
| --- | --- | ---: | --- |
| **GPU Cold DRAM Read/Write** | 128 MiB (`m5_phase0_summary.md`) | **290.04 GB/s** | `0.4627 ms`, shared LPDDR5X ceiling |
| **GPU Warm SLC Handoff** | 24 MiB (`m5_phase0_summary.md`) | **360.80 GB/s** | `0.0698 ms`; sharp cliff past `24 MiB` (`300.7` at `32 MiB`, `70.1 GB/s` at `48 MiB`) |
| **CPU 1-Thread Read** | 16 MiB warm / 24 MiB cold | 94.39 / 87.14 GB/s | Phase 0 single-threaded probe |
| **CPU 18-Core FP64 Residuals** | `N=16384` `dres_gen` / `dres_sym` | **239.3 / 203.1 GB/s** | `8.98 ms` / `5.29 ms` (`2.15` / `1.07 GB`) |
| **CPU 18-Core Complex Residuals** | `N=16384` `zres_gen` / `zres_herm` | **241.1 / 220.2 GB/s** | `17.81 ms` / `9.75 ms` (`4.30` / `2.15 GB`) |
| **CPU 18-Core FP64 Triangular Solves** | `N=16384` `dgetrs` / `dpotrs` | **143.3 / 150.8 GB/s** | `14.98 ms` / `14.24 ms` (`14.33 ms / 149.8 GB/s` 3-run med) |
| **CPU 18-Core Complex Triangular Solves** | `N=16384` `zgetrs` / `zpotrs` | **156.5 / 164.9 GB/s** | `27.44 ms` / `26.05 ms` |
| **CPU Accelerate `$NEWLAPACK` `DGEMM`** | `2048³` / `4096³` / `8192³` (RowMajor) | **0.659 / 0.657 / 0.594 TF** | `m5_phase0_summary.md`; isolated `4096³`: `0.650 TF` Row / `0.638 TF` Col (`0.651` best) |
| **CPU OpenBLAS LP64 `DGEMM`** | `4096³` / `8192³` (18 threads) | 0.486 / 0.483–0.486 TF | Isolated `4096³`: `0.487` Col / `0.485` Row; zero Accelerate linkage |
| **CPU NEON FP64 FMA Peak** | All 18 cores (GCD / OpenMP) | **971.3 / 971.4 GF** | Synthetic FMA peak (`m5_phase0_summary.md`) |
| **Ours `3 SME + 15 NEON` FP64 `DGEMM`** | `4096³` ColMajor | **1.465 TF** (`1.475` best) | `93.78 ms` med / `93.15 ms` best (**`2.23×`** Accel `$NEWLAPACK`); iso. `1.342`/`1.405 TF` |
| **Ours `3 SME + 15 NEON` FP32 `SGEMM`** | `4096³` RowMajor / ColMajor | **4.038 / 4.033 TF** (`4.068` best) | `33.78 ms` best (`90.4%` of `4.50 TF` register ceiling); iso. `3.982`/`3.994 TF` |

---

## 2. Same-Snapshot M5 Pro Performance Results (`phase4-m5-snapshot`)

### 2.1 Standard $O(N^3)$ Ozaki-II BLAS-3 & Production Batched Micro-Tiles

| Workload | Shape & Config | Measured Median (`phase4-m5-snapshot`) | Best (`phase4-m5-snapshot`) | Speedup / Notes |
| --- | --- | ---: | ---: | --- |
| **Real `DGEMM`** | `4096³ s=14` | **35.82 ms (3.837 TF)** | 35.70 ms (3.850 TF) | `5.84×` vs `$NEWLAPACK` (`657.5 GF`); Phase 4 suite: `36.33 ms (3.783 TF, +16.81% vs raw)` |
| **Real `DGEMM`** | `4096³ s=16` | **40.79 ms (3.369 TF)** | 40.78 ms (3.370 TF) | True FP64 `0 ULP` on `U[-1,1)` (`Fraction` 64/64 exact) |
| **Real `DGEMM` (odd `s`)** | `4096³ s=15 / 17 / 18` | 43.68 / 43.98 / 46.54 ms | `3.146 / 3.125 / 2.953 TF` | Zero-spill compile-time `const_vec4` CRT (lazy PSO) |
| **Real `DGEMM`** | `8192³ s=14` | **267.55 ms (4.110 TF)** | 267.40 ms (4.112 TF) | `6.91×` vs `$NEWLAPACK` (`594.4 GF`), **95.7%** of `60.15/14` ceil |
| **Real `DGEMM`** | `8192³ s=16` | **303.82 ms (3.619 TF)** | 303.67 ms (3.621 TF) | `6.09×` vs `$NEWLAPACK`, **96.3%** of `60.15/16` ceil |
| **Real `DGEMM` (IR low-`s`)** | `8192³ s=8` | **160.22 ms (6.862 TF)** | 160.09 ms (6.868 TF) | 4-limb `LIMB16` CRT powering Stage 2 IR |
| **Complex `ZGEMM 2M`** | `4096³ s=18` | **96.58 ms (5.692 TF)** | 96.49 ms (5.698 TF) | Coalesced B-encode + compile-time Gaussian CRT |
| **`prepare_b` `2M`** | `4096³ s=18` | **20.47 ms prep / 90.60 ms run (6.068 TF)** | — | `15.5×` prep cut vs initial Phase 5 (`318 ms`), steady-state `+6.6%` |
| **Complex `ZGEMM 2M`** | `8192³ s=18` | **715.33 ms (6.148 TF)** | 707.62 ms (6.215 TF) | `92.0%` (`93.0%` best) of `60.15×4/36 = 6.683 TF` ceil |
| **Complex `ZGEMM 2M`** | `8192³ s=16` | **631.24 ms (6.967 TF)** | 631.03 ms (6.970 TF) | `92.7%` of `60.15×4/32 = 7.519 TF` ceil |
| **Complex `ZGEMM 4M`** | `8192³ s=16` | **1266.58 ms (3.472 TF)** | 1240.62 ms (3.545 TF) | Safe Re/Im split fallback reusing pre-encoded INT8 planes |
| **Batched `DGEMM` (`NoCopy`)** | `256×96³ s=14` | **2.750 ms (0.165 TF)** | 2.708 ms (0.167 TF) | **`23.78×`** vs `65.372 ms` host loop (`packed=0/0/0`, `tgid.z = B*s`) |
| **Batched `DGEMM` (`NoCopy`)** | `256×128³ s=14` | **2.689 ms (0.399 TF)** | 2.687 ms (0.400 TF) | Adaptive `16×16`/`32×32`/`64×64` micro-tiles |
| **Batched `DGEMM` (`NoCopy`)** | `256×256³ s=14 / 16` | **9.644 ms (0.891 TF) / 10.469 ms (0.821 TF)** | 9.641 / 10.381 ms | **`6.91×`** vs `66.668 ms` host loop (`packed=0/0/0`) |
| **Batched `DGEMM` (`NoCopy`)** | `256×512³ s=14 / 16` | **43.786 ms (1.569 TF) / 48.196 ms (1.426 TF)** | 43.473 / 47.747 ms | Production `ozaki_metal_dgemm_strided_batched` |
| **Batched `DGEMM` (`NoCopy`)** | `256×1024³ s=14` | **252.559 ms (2.177 TF)** | 252.363 ms (2.178 TF) | Multi-chunk zero-copy `packed=0/0/0` |

### 2.2 Exact Lossless Finite-Ring Fast Matrix Multiplication (`0 Bit Diffs` Breaking $O(N^3)$, `phase4-m5-snapshot`)

Every entry below is bit-for-bit identical (**`0 bit diffs` / `0 ULP`**) to standard $O(N^3)$ Ozaki-II at exact commit `phase4-m5-snapshot`:

| Workload | Standard $O(N^3)$ | Winograd `<2,2,2;7>` | Smirnov `<3,3,6;40>` | Two-Level `<6,6,12;280>` | **`AUTO` Winner (`phase4-m5-snapshot`)** | Speedup vs $O(N^3)$ | Scratch (`AUTO`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DGEMM 4096³ s=16` | 41.23 ms (3.334 TF) | 43.74 ms (3.142 TF) | 67.07 ms (2.049 TF) | 85.58 ms (1.606 TF) | `wino`: 43.76 ms (3.141 TF) | `0.942×` | 784 MiB (`0 diffs`) |
| **`DGEMM 6144³ s=16`** | 134.70 ms (3.444 TF) | 132.81 ms (3.493 TF) | 153.69 ms (3.018 TF) | 175.45 ms (2.644 TF) | **`wino`: 132.09 ms (3.512 TF)** | **`1.020×`** *(breakeven)* | 1260 MiB (`0 diffs`) |
| **`DGEMM 8192³ s=16`** | 307.82 ms (3.572 TF) | 291.91 ms (3.767 TF) | 370.19 ms (2.970 TF) | 422.46 ms (2.603 TF) | **`wino`: 291.53 ms (3.771 TF)** | **`1.056×`** *(> `3.759` ceil)* | 2240 MiB (`0 diffs`) |
| **`DGEMM 8192³ s=14`** | 268.90 ms (4.089 TF) | 257.90 ms (4.263 TF) | 327.00 ms (3.362 TF) | 373.95 ms (2.940 TF) | **`wino`: 257.62 ms (4.268 TF)** | **`1.044×`** | 2016 MiB (`0 diffs`) |
| **`DGEMM 12288³ s=16`** | 1247.67 ms (2.974 TF) | 1014.86 ms (3.657 TF) | **959.87 ms (3.866 TF)** | 966.84 ms (3.838 TF) | **`smir`: 962.07 ms (3.857 TF)** | **`1.297×`** *(best `1.300×`)* | 1024 MiB (`0 diffs`) |
| **`DGEMM 12288³ s=14`** | 1056.82 ms (3.511 TF) | 889.15 ms (4.173 TF) | 850.01 ms (4.366 TF) | 849.19 ms (4.370 TF) | **`smir`: 847.57 ms (4.378 TF)** | **`1.247×`** *(> `4.296` ceil)* | 1024 MiB (`0 diffs`) |
| **`DGEMM 16384³ s=16`** | 4733.99 ms (1.858 TF) | — | **2304.72 ms (3.817 TF)** | 2530.56 ms (3.476 TF) | **`smir`: 2387.30 ms (3.685 TF)** | **`2.054×`** *(Smir) / `1.983×`* | 1845 MiB (`0 diffs`) |
| **`ZGEMM 2M 8192³ s=18`** | 713.35 ms (6.165 TF) | 671.53 ms (6.549 TF) | 842.39 ms (5.221 TF) | 963.35 ms (4.565 TF) | **`wino`: 665.93 ms (6.604 TF)** | **`1.071×`** | 4480 MiB (`0 diffs`) |

### 2.3 Dense Solvers ($N = 16384$ & $N = 8192$): Matched CPU Baselines vs Three-Stage Adaptive Ladder (`phase4-m5-snapshot`, True IEEE FP64)

All CPU baselines and GPU/hybrid solver paths below were measured at exact commit `phase4-m5-snapshot` in isolated processes (`AC Power`, `nominal` thermal):

| Solver & Shape | Backend / Stage | Total Time [ms] *(Best)* | Eff. Rate [TF] | Fac. Time [ms] / [TF] | Stage Breakdown / Notes | HPL Err | Gain vs `$NEWLAPACK` / `Blocked` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| **Real LU `16K`** | CPU Accelerate `$NEWLAPACK` (mono) | 8237.07 | 0.356 | 8133.65 / 0.360 | `dgetrf$NEWLAPACK` + `dgetrs$NEWLAPACK` | — | `1.00×` |
| Real LU `16K` | CPU Accelerate (`nb=512` blocked) | 6074.15 | 0.483 | 6056.31 / 0.484 | `cblas_dgemm$NEWLAPACK` trailing | — | `1.36×` / `1.00×` |
| Real LU `16K` | CPU OpenBLAS LP64 (18T) | 9218.20 | 0.318 | 9171.04 / 0.320 | Zero Accelerate linkage | — | `0.89×` / `0.66×` |
| Real LU `16K` | **Ours `3 SME + 15 NEON` CPU** | **3111.26** | **0.942** | 3094.94 / 0.947 | Pure CPU (zero Accelerate / GPU) | — | `2.65×` / **`1.95×`** |
| Real LU `16K` | Stage 3 Direct (`s=16`) | 1238.01 *(1237.36)* | 2.368 | — | `gpu=970.5 pan=479.1 trsm=347.0 ovlp=574.6` | `1.87e-5` | `6.65×` / `4.91×` |
| Real LU `16K` | Stage 2 `DGESV_IR` (`s=8` / `s=10`) | 975.7 / 923.04 | 3.005 / 3.176 | `s=8 fac=848.6 (it=3)` | `s=10`: `gpu=825.0 pan=433.3 ovlp=481.6` | `7.0e-5` / `2.6e-10` | `8.44×` / `6.23×` |
| **Real LU `16K`** | **Stage 1 MxP `AUTO/FP16`** | **330.61** *(325.64)* | **8.868** *(9.004)* | **230.49 / 12.72** | **`kry=81.1(it=3) gpu=178.7 pan=160.7 trsm=16.9`** | `8.72e-4` | **`24.9×`** / **`18.4×`** |
| Real LU `16K` | Stage 1 MxP `FP8 E4M3` (opt-in) | 439.54 *(435.56)* | 6.671 | 268.90 / 10.90 | `kry=148.7(it=6) gpu=234.1 pan=167.3` | `1.65e-3` | `18.7×` / `13.8×` |
| Real LU `8K` | Accel mono / blk / OB / SME | 1115.4 / 781.2 / 972.6 / **447.0** | `0.33 / 0.47 / 0.38 / 0.82` | `fac: 1090 / 777 / 961 / 442` | Matched `N=8192` CPU baselines | — | — |
| **Real LU `8K`** | **Stage 1 MxP `AUTO/FP16`** | **92.04** *(88.99)* | **3.982** *(4.118)* | **67.90 / 5.40** | `kry=20.65(it=3) gpu=23.4 pan=46.7` | `1.33e-3` | **`12.1×`** / **`8.49×`** |
| **Real Chol `16K`** | CPU Accelerate `$NEWLAPACK` (mono) | 6581.24 | 0.223 | 6434.22 / 0.228 | `dpotrf$NEWLAPACK` + `dpotrs$NEWLAPACK` | — | `1.00×` |
| Real Chol `16K` | CPU Accelerate (`nb=512` blocked) | 2957.50 | 0.496 | 2942.84 / 0.498 | `cblas_dgemm$NEWLAPACK` trailing | — | `2.23×` / `1.00×` |
| Real Chol `16K` | CPU OpenBLAS LP64 (18T) | 3760.35 | 0.390 | 3533.32 / 0.415 | Zero Accelerate linkage | — | `1.75×` / `0.79×` |
| Real Chol `16K` | **Ours `3 SME + 15 NEON` CPU** | **2017.96** | **0.726** | 2003.33 / 0.732 | Pure CPU (zero Accelerate / GPU) | — | `3.26×` / **`1.47×`** |
| Real Chol `16K` | Stage 3 Direct (`s=16`) | 609.76 *(605.51)* | 2.404 | — | `gpu=549.7 pan=76.0 trsm=265.5 ovlp=314.7` | `2.57e-4` | `10.8×` / `4.85×` |
| Real Chol `16K` | Stage 2 `DPOSV_IR` (`s=9` / `s=10`) | 468.0 / 451.31 | 3.133 / 3.248 | `s=9 fac=434.7 (it=0)` | `s=10`: `gpu=373.1 pan=75.7 trsm=257.2` | `6.2e-4` / `3.1e-4` | `14.1×` / `6.32×` |
| Real Chol `16K` | Stage 1 MxP `AUTO(BF16)` | 146.12 *(139.61)* | 10.033 *(10.501)* | **81.42 / 18.01** | `kry=55.6(it=2) gpu=64.7 pan=27.4 trsm=19.4` | `8.11e-5` | **`45.0×`** / **`20.2×`** |
| **Real Chol `16K`** | **Stage 1 MxP `BF16`** | **139.76** *(136.56)* | **10.490** *(10.736)* | 90.42 / 16.21 | `kry=39.7(it=2) gpu=73.0 pan=29.3 trsm=20.7` | `8.11e-5` | **`47.1×`** / **`21.2×`** |
| Real Chol `16K` | Stage 1 MxP `FP8 E4M3` (opt-in) | 186.87 *(184.60)* | 7.845 | 109.95 / 13.33 | `kry=65.6(it=3) gpu=98.7 pan=24.4` | `8.11e-5` | `35.2×` / `15.8×` |
| Real Chol `8K` | Accel mono / blk / OB / SME | 840.2 / 375.8 / 517.9 / **322.8** | `0.22 / 0.49 / 0.35 / 0.57` | `fac: 809 / 372 / 472 / 319` | Matched `N=8192` CPU baselines | — | — |
| **Real Chol `8K`** | **Stage 1 MxP `BF16`** (`AUTO`) | **37.96** *(37.42)* | **4.827** *(4.898)* | **23.66 / 7.75** | `kry=11.68(it=2) gpu=11.3 pan=9.7 trsm=8.6` | `4.32e-4` | **`22.1×`** / **`9.90×`** |
| **Complex LU `16K`** | CPU Accelerate `$NEWLAPACK` | 23104.29 | 0.508 | 22557.57 / 0.520 | `zgetrf$NEWLAPACK` + `zgetrs$NEWLAPACK` | — | `1.00×` |
| Complex LU `16K` | CPU OpenBLAS LP64 (18T) | 21544.66 | 0.544 | 21402.78 / 0.548 | Zero Accelerate linkage | — | `1.07×` |
| Complex LU `16K` | **Ours `3 SME + 15 NEON` CPU** | **10415.53** | **1.126** | 10388.01 / 1.129 | Pure CPU (`zgetrf/s` Gauss-3M SME) | — | **`2.22×` Acc / `2.07×` OB** |
| Complex LU `16K` | Stage 3 `ZGETRF s=18` | 3796.59 | 3.089 | — | `gpu=2824.2 pan=1392.3 trsm=474.8` | `1.32e-5` | `6.09×` |
| Complex LU `16K` | Stage 2 `ZGESV_IR` (`s=8` / `s=10`) | **1981.3** / 2064.25 | **5.92** / 5.682 | `s=8 fac=1780.1 (it=3)` | `s=8`: `gpu=1591.4 pan=655.7 swp=140.7` | `4.52e-3` / `3.33e-3` | `11.7×` |
| **Complex LU `16K`** | **Stage 1 ZMxP `AUTO/FP16`** | **904.77** | **12.963** | **742.12 / 15.80** | **`kry=162.6(it=4) gpu=512.9 pan=557.9 ovlp=566.5`** | `1.91e-3` | **`25.5×` Acc / `23.8×` OB** |
| Complex LU `16K` | Stage 1 ZMxP `FP8 E4M3` (opt-in) | 1109.16 | 10.574 | 771.23 / 15.21 | `kry=337.9(it=8) gpu=615.0 pan=474.0` | `1.35e-4` | `20.8×` |
| Complex LU `8K` | Accel / OB / SME | 2953.9 / 2292.7 / **1396.6** | `0.50 / 0.64 / 1.05` | `fac: 2810 / 2255 / 1388` | Matched `N=8192` CPU baselines | — | — |
| **Complex LU `8K`** | **Stage 1 ZMxP `AUTO/FP16`** | **258.96** | **5.661** | **214.74 / 6.83** | `kry=44.21(it=4) gpu=74.5 pan=153.4 ovlp=155.0` | `1.96e-4` | **`11.4×` Acc / `8.85×` OB** |
| **Complex Chol `16K`** | CPU Accelerate `$NEWLAPACK` | 11661.25 | 0.503 | 11257.78 / 0.521 | `zpotrf$NEWLAPACK` + `zpotrs$NEWLAPACK` | — | `1.00×` |
| Complex Chol `16K` | CPU OpenBLAS LP64 (18T) | 9867.81 | 0.594 | 9499.94 / 0.617 | Zero Accelerate linkage | — | `1.18×` |
| Complex Chol `16K` | **Ours `3 SME + 15 NEON` CPU** | **6174.66** | **0.950** | 6149.11 / 0.954 | Pure CPU (`zpotrf/s` Gauss-3M SME) | — | **`1.89×` Acc / `1.60×` OB** |
| Complex Chol `16K` | Stage 3 `ZPOTRF s=18` | 1664.82 | 3.522 | — | `gpu=1500.4 pan=195.8 trsm=819.2` | `1.99e-4` | `7.00×` |
| Complex Chol `16K` | Stage 2 `ZPOSV_IR` (`s=8` / `s=10`) | **897.8** / 1040.21 | **6.53** / 5.637 | `s=8 fac=828.9 (it=1)` | `s=8`: `gpu=738.8 pan=86.5 trsm=454.7` | `3.44e-3` / `1.85e-6` | `13.0×` |
| **Complex Chol `16K`** | **Stage 1 ZMxP `AUTO/FP16`** | **369.39** | **15.875** | **300.45 / 19.52** | **`kry=68.9(it=2) gpu=249.3 pan=63.6 trsm=50.7`** *(BF16: `383.8 ms / 15.28 TF`)* | `7.73e-5` | **`31.6×` Acc / `26.7×` OB** |
| Complex Chol `16K` | Stage 1 ZMxP `FP8 E4M3` (opt-in) | 451.05 | 13.001 | 327.40 / 17.91 | `kry=123.6(it=3) gpu=306.6 pan=57.6` | `8.07e-5` | `25.9×` |
| Complex Chol `8K` | Accel / OB / SME | 1532.2 / 1301.8 / **992.9** | `0.48 / 0.56 / 0.74` | `fac: 1428 / 1207 / 985` | Matched `N=8192` CPU baselines | — | — |
| **Complex Chol `8K`** | **Stage 1 ZMxP `AUTO/FP16`** | **93.66** | **7.826** | **73.28 / 10.00** | `kry=20.37(it=2) gpu=36.1 pan=28.7 trsm=24.9` | `4.26e-4` | **`16.4×` Acc / `13.9×` OB** |

---

## 3. Accuracy, Escalation Ladders & Dual-Machine Verification Gates (`phase4-m5-snapshot`)

### 3.1 Dual-Machine Integrated Test Matrix

| Suite / Gate | Local Apple M2 (`phase4-m5-snapshot`) | Remote Apple M5 Pro (`phase4-m5-snapshot`) |
| --- | --- | --- |
| Clean Build (`-Wall -Wextra -Werror` on Phase 6–8, `-ffp-contract=off`) | **0 warnings** | **0 warnings** |
| `otool -L` across all 16 core dylibs & binaries | **0 `Accelerate` linkage** | **0 `Accelerate` linkage** |
| Clean `MPFR_DIR=` (`mpfr=0`) build & C11/NEON run | **PASS** | — |
| `double` code tokens in `csrc/metal/shaders/*.metal` | **0** | **0** |
| `test_ozaki_sme_neon_dgemm` | PASS (NEON FP32 + unavail FP64) | PASS (`3 SME + 15 NEON`, SVL 64B) |
| `test_ozaki_sme_neon_solver` | `2,166,076 / 2,166,076` PASS | PASS |
| `test_ozaki_metal` (Gates 1–5 vs MPFR) | PASS (`kb=1024`, `0 ULP`) | PASS (`kb=65536`, `0 ULP`) |
| `test_ozaki_metal_phase4` | `1,976 / 1,976` PASS | `1,999 / 1,999` PASS |
| `test_metal_phase4_solver` (`+ --stress-2048` on M5 Pro) | `3,113 / 3,113` PASS | `12,737 / 12,737` PASS + `--stress-2048` PASS |
| `test_ozaki_zgemm_core` | `7,042 / 7,042` PASS | `7,042 / 7,042` PASS |
| `test_metal_phase5_zgemm` | `698 / 698` PASS | `698 / 698` PASS |
| `test_metal_phase6_zsolver` (`+ --stress-2048` on M5 Pro) | PASS | PASS + `--stress-2048` PASS |
| `test_metal_phase7_mxp` (ladder + FP8) | PASS (`0 failures`) | PASS (`0 failures`, Metal 4.1 FP8 PASS) |
| `test_metal_phase7_smirnov` (`Winograd`/`Smirnov`/`2-Level`/`Z2M`) | PASS (`0 bit diffs`) | PASS (`0 bit diffs`) |
| `test_metal_phase8_zmxp` (`+ --stress-2048` on M5 Pro) | PASS (`0 failures`) | PASS (`0 failures`, Metal 4.1 FP8 `N=16K` PASS) |
| `python -O -m pytest -v` | **`715 passed, 10 skipped, 0 failed`** | **`715 passed, 10 skipped, 0 failed`** *(78.3 s)* |

### 3.2 Escalation Ladder, Numerical Stress & Phase 4 Acceptance Notes

- **Real & Complex 2K Escalation Ladders**: Verified clean (`0 failures`) at `phase4-m5-snapshot` on both M2 and M5 Pro across extreme exponent (`1e±150`), interleaved `wide_1e±40`, ill-conditioned `kappa = 1e12`, singular/non-SPD `info`, and `2M -> 4M` complex imbalance escalation (`im = 1e-6`), leaving caller `A` and the strict upper Cholesky triangle bit-for-bit untouched.
- **Cross-Generation Layout Parity**: `2048³ s=14` across all 8 layouts and `swizzle_log2 ∈ {0, 2, 3}` produces identical SHA-256 digest `1a4128f92a7c9c86...` on both M2 and M5 Pro.
- **Phase 4 Acceptance (`results/m5_pro_phase4_acceptance.md`, `phase4-m5-snapshot`, `26C5056a`)**: All numerical gates (`numerics_coeff_fraction`: `0 ULP` quantized, `64/64` unquantized exact at `s=16` `α=0.1`; `numerics_layout_swizzle`; `numerics_solver_backward_err = 0.003`) and `perf_tflops_4096_s14 = 3.783 TF` (`>= 2.5 TF`) pass. `perf_overhead_vs_raw_pct` improved from `+19.61%` (`phase4-prev-snapshot`) to **`+16.81%`** (against `31.100 ms` raw-INT8 GEMM vs `15.0%` target). On `macOS 26C5056a`, Accelerate sped up `2.3–3.5×` at `N=128..512` (`3.571 ms` at `1024`), placing empirical GPU crossover at `1024` vs OpenBLAS and `2048` vs `$NEWLAPACK` (`3.115 TF`, `4.80×`).

---

## 4. Dual-Domain Energy, Ecosystem Bridges & Negative Results

- **Dual-Domain Energy (`results/m5_pro_phase5_acceptance.md`, archived at `phase5-snapshot`, `macOS 27.3 / 26C5047e`, 60 s sustained, `nominal`)**:
  - `8192³ s=14`: **77.73 GFLOPS/W** SoC (`48.82 W`) / **38.93 GFLOPS/W** whole-machine SMC (`97.48 W`) — **`3.83×` SoC / `2.48×` SMC** vs Accelerate (`20.29 / 15.70 GFLOPS/W`).
  - `8192³ s=16`: **67.92 GFLOPS/W** SoC (`50.19 W`) / **33.57 GFLOPS/W** whole-machine SMC (`101.54 W`) — **`3.35×` SoC / `2.14×` SMC** vs Accelerate.
- **Ecosystem Bridges (`results/m5_pro_phase5_zgemm_ecosystem.md`, archived at `phase5-zgemm-snapshot`)**:
  - Unmodified NumPy via `DYLD_INTERPOSE` (`libozaki_interpose_accelerate.dylib`): `float64 8192³` **`3.514 TF` (`s=16`, `6.59×`) / `3.989 TF` (`s=14`, `7.48×`)**; `complex128 4096³` **`3.357 TF` (`6.63×`)**.
  - Native MLX `OzakiFP64Matmul` `Primitive` (`extensions/mlx/`, zero-copy `uint32[...,2]` + `mx.grad` VJP): `8192³` **`3.518 TF` (`s=16`, `6.67×`) / `4.001 TF` (`s=14`, `7.58×`)** vs MLX CPU `float64`.
- **Confirmed Negative Results & Architectural Boundaries**:
  1. **Fused `s`-loop / grouped-slice GEMM+CRT**: Regression (`+20%..+145%`) on Apple10 due to register pressure dropping NAX occupancy; separated `64×64×2sg` remains optimal.
  2. **Metal 4.1 `FP8 E4M3` on M5 Pro**: `31.02 TF` (`4096³` Phase 0 probe at `phase4-m5-snapshot`) / `32.72 TF` (`8192³` hist.), rate-matched to `FP16`/`BF16` rather than `2×`; validated end-to-end on `16K` real/complex solvers (`6.67 / 7.85 TF` real, `10.57 / 13.00 TF` complex) and retained as lazy opt-in for future hardware.
  3. **Simultaneous CPU+GPU trailing split**: Contends on shared LPDDR5X bandwidth; pure GPU trailing (`OZAKI_HYBRID_TRAILING=0`) remains optimal for `N >= 1536..2048`.
  4. **Apple M2 (`Apple8`)**: `4096³ s=14` takes `741.3–761.7 ms` (`0.185 TF`, `0.66×` Accelerate); chip-aware `AUTO` dispatch keeps M1–M4 on CPU BLAS.
