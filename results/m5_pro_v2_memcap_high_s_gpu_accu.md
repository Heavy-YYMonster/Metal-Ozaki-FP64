# Apple M5 Pro v2 Benchmark Archive (Resource Profiles, High-`s` CRT `s=19..24`, Single-CB GPU `ACCU`, and FastMM Memcap)

- **Measured Branch / Commits**: `v2-memcap-release` — Benches 1–3 at `v2-memcap-snapshot`; Follow-up cold-compile / `vec2`-default confirmation & Bench 4 (16K FastMM Memcap Ladder) at `v2-memcap-tier2-snapshot`
- **Raw Data Archive**: [m5_pro_v2_memcap_high_s_gpu_accu.json](m5_pro_v2_memcap_high_s_gpu_accu.json)
- **Follow-Up Tuning & Verification Note**: Benches 1–3 below were collected at commit `v2-memcap-snapshot` and drove two follow-up optimizations (landed in `v2-high-s-lazy-snapshot` and verified on Apple M5 Pro at `v2-memcap-tier2-snapshot` in Sections 5–6):
  1. **Defaulting `s ∈ {19..24}` fast-path CRT to `vec2`** (`OZAKI_CRT_HIGH_S_VEC2` unset/empty → `vec2`; explicit `0`/`n`/`N`/`f`/`F` → `vec4` diagnostic override), after `vec2` beat `vec4` on GPU `t_crt_ms` on 12/12 `(N, s)` pairs (`1.04–1.25×` CRT speedup, 0 bit diffs).
  2. **Splitting `s ∈ {19..24}` specialized CRT kernels (84 kernels + `kS19..kS24` tables) into lazy `csrc/metal/shaders/ozaki_crt_high_s.metal`** (compiled on demand under `ctx->mutex` via canonical `ctx->shader_dir`), eliminating the one-time `311 s` (`5m 11s`) cold Metal shader compilation overhead observed at `v2-memcap-snapshot` for callers using `s ≤ 18`.

---

## 1. Environment, Probe & Correctness Verification

- **Hardware / OS**: Apple M5 Pro (`Apple10`, 64 GiB unified memory, 6 Super + 12 Performance CPU cores), `macOS 27.3 (26C60)`, `arm64`.
- **Protocol**: AC power and `thermalState = nominal` (`0`) verified before and after every benchmark block; `caffeinate -dis` active throughout; 2 warmups + 5 timed iterations (median reported alongside `[min–max]`); reference INT8 ceiling `60.38 TOPS`.
- **Apple10 Runtime Probe**: `active_tile = (128, 64, 4)`, `max_safe_k_block = 65536`, `int8_lowbit_exact_gt24 = true`, default `resource_profile = balanced`, `maxBufferLength = 38.88 GiB`, `recommendedMaxWorkingSetSize = 51.84 GiB`. Warm `MetalContext()` creation: `0.150 s` (one-time cold shader library compile at `v2-memcap-snapshot` before lazy split: `311 s`).
- **Build & Linkage**: `make -j12 build` (**0** compiler warnings); `otool -L` **0** `Accelerate.framework` linkage on `libmetal_ozaki_core.dylib` and `libmetal_ozaki.dylib`.
- **Correctness Suites (`unset OZAKI_RESOURCE_PROFILE`, `max_safe_k_block = 65536`)**:
  - `test_metal_phase4_m2_shaders`: **PASS** (`9,846` swizzle configs, `147` MPP dispatches, `840` strided encode, `96 + 120 + 1,440` GPU shift/NF, `4` multi-K shapes; `0` failures).
  - `test_ozaki_metal_phase4`: **PASS** (`2,107` checks, `0` failures).
  - `test_metal_phase5_zgemm`: **PASS** (`768` checks, `0` failures).
  - `python -O -m pytest -v tests/python/test_resource_profiles.py tests/python/test_high_s_crt.py tests/python/test_gpu_accu_scaling.py`: **PASS** (`176 passed, 0 failed` in `3.68 s`).
  - **Large-`K` GPU `ACCU` (`s=16`, `wide_phi4`)**: `2048×2048×4096` and `4096³` both ran in `k_block_count = 1`, `fused = ['gpu_panel']`, **0** bit diffs vs CPU `ACCU`, 64-pt `Fraction` `quantized_max_ulp = 0`, `range/wrap = 0`, skipping the `uint64` bound buffer (`32 MiB` / `128 MiB` saved via private `int32` fast path).

---

## 2. Bench 1 — High-`s` Spectrum (`s=14..24`) & `vec4` vs `vec2` A/B

All runs used `FAST` scaling, `performance` profile, and verified **0 bit diffs** between `vec4` and `vec2` on all 12 `(N, s)` pairs. Measured low-`s` (`s=14, 16`) baseline throughput at `v2-memcap-snapshot` was `3.815 / 3.369 TF` (`36.03 / 40.80 ms`) at `4096³` and `4.115 / 3.614 TF` (`267.19 / 304.23 ms`) at `8192³`.

### 2.1 `4096³` (`137.44 GFLOPs`)

| `s` | Variant | Median ms `[min–max]` | Median TF | `% 60.38/s` | `t_scale` | `t_enc` | `t_gemm` | `t_crt` (`v4` / `v2`) | `v2` CRT Speedup | Workspace (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | base (`vec4`) | 36.03 `[35.81–36.38]` | **3.815** | 88.5% | 2.84 | 2.85 | 30.31 | 1.37 | — | 673.2 |
| 16 | base (`vec4`) | 40.80 `[40.67–40.98]` | **3.369** | 89.3% | 3.00 | 3.14 | 34.63 | 1.63 | — | 769.2 |
| 18 | base (`vec4`) | 46.22 `[46.08–46.32]` | **2.973** | 88.6% | 2.97 | 3.47 | 38.96 | 2.54 | — | 865.2 |
| 19* | `vec4` / `vec2` | 55.51 / **55.17** `[55.13–55.21]` | 2.476 / **2.491** | 77.9 / 78.4% | 2.91 | 6.13 | 41.14 | 2.88 / **2.48** | **1.16×** | 913.2 |
| 20 | `vec4` / `vec2` | 53.60 / **53.39** `[53.34–53.45]` | 2.564 / **2.574** | 84.9 / 85.3% | 3.04 | 6.49 | 43.32 | 2.68 / **2.56** | **1.05×** | 961.2 |
| 21 | `vec4` / `vec2` | 56.85 / **56.17** `[56.15–56.25]` | 2.418 / **2.447** | 84.1 / 85.1% | 2.94 | 6.87 | 45.51 | 3.46 / **2.77** | **1.25×** | 1009.2 |
| 22 | `vec4` / `vec2` | 59.14 / **59.03** `[58.99–59.09]` | 2.324 / **2.328** | 84.7 / 84.8% | 2.92 | 7.24 | 47.69 | 3.20 / **3.07** | **1.04×** | 1057.2 |
| 23 | `vec4` / `vec2` | 62.40 / **61.82** `[61.74–62.05]` | 2.203 / **2.223** | 83.9 / 84.7% | 2.93 | 7.53 | 49.88 | 3.91 / **3.27** | **1.19×** | 1105.2 |
| 24 | `vec4` / `vec2` | 65.24 / **64.37** `[64.34–64.55]` | 2.107 / **2.135** | 83.7 / 84.9% | 2.95 | 7.85 | 52.06 | 4.28 / **3.42** | **1.25×** | 1153.2 |

*\*At `4096³ s=19`, `0.5·log2(M_19) − 0.5·log2(4096/3) = 68.0217` falls near an integer floor boundary, triggering `FAST` ambiguous-shift host replay (`+~4 ms`) at `4096³` only (absent at `8192³`, where the fractional part is `0.5217`). Crossing `s ≥ 19` also enters the `total_shift ≥ 12` encode path (`emit_enc4_std_shift_fast`).*

### 2.2 `8192³` (`1099.51 GFLOPs`) + `s=20` Epilogues

| `s` | Variant | Median ms `[min–max]` | Median TF | `% 60.38/s` | `t_scale` | `t_enc` | `t_gemm` | `t_crt` (`v4` / `v2`) | `v2` CRT Speedup | Workspace (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | base (`vec4`) | 267.19 `[266.96–267.32]` | **4.115** | 95.4% | 10.02 | 11.32 | 244.36 | 5.40 | — | 2689.3 |
| 16 | base (`vec4`) | 304.23 `[304.16–304.56]` | **3.614** | 95.8% | 10.18 | 12.54 | 279.48 | 6.59 | — | 3073.3 |
| 18 | base (`vec4`) | 343.84 `[343.66–344.48]` | **3.198** | 95.3% | 10.21 | 13.79 | 314.55 | 10.14 | — | 3457.3 |
| 19 | `vec4` / `vec2` | 372.44 / **370.93** `[370.80–371.44]` | 2.952 / **2.964** | 92.9 / **93.3%** | 11.31 | 24.52 | 331.97 | 11.41 / **9.90** | **1.15×** | 3649.3 |
| 20 | `vec4` / `vec2` | 390.26 / **389.84** `[389.64–390.55]` | 2.817 / **2.820** | 93.3 / **93.4%** | 11.46 | 25.91 | 349.45 | 10.67 / **10.18** | **1.05×** | 3841.3 |
| 21 | `vec4` / `vec2` | 413.43 / **410.07** `[409.82–411.34]` | 2.660 / **2.681** | 92.5 / **93.3%** | 11.24 | 27.34 | 367.34 | 13.74 / **11.02** | **1.25×** | 4033.3 |
| 22 | `vec4` / `vec2` | 431.08 / 431.90 `[430.47–432.20]` | 2.551 / 2.546 | 92.9 / 92.8% | 11.44 | 28.84 | 385.20 | 12.65 / **12.17** | **1.04×** | 4225.3 |
| 23 | `vec4` / `vec2` | 452.29 / **449.91** `[449.47–451.33]` | 2.431 / **2.444** | 92.6 / **93.1%** | 11.29 | 30.07 | 402.31 | 15.55 / **13.06** | **1.19×** | 4417.3 |
| 24 | `vec4` / `vec2` | 472.03 / **468.49** `[468.36–470.06]` | 2.329 / **2.347** | 92.6 / **93.3%** | 11.17 | 31.28 | 419.38 | 17.07 / **13.65** | **1.25×** | 4609.3 |
| 20 | `pow2 (-1, 1)` | 403.82 `[403.72–404.22]` | **2.723** | 90.2% | 15.58 | 26.10 | 349.46 | 12.79 | — | 3840.7 |
| 20 | `gen (0.1, 0.3)` | 409.60 `[409.41–410.10]` | **2.684** | 88.9% | 15.46 | 26.11 | 349.51 | 18.25 | — | 3840.7 |

**Key Finding**: `vec2` beats `vec4` on GPU `t_crt_ms` and `fused_gpu_panel_ms` across **12/12** `(N, s)` pairs (`1.04–1.25×` CRT speedup), completely eliminating `vec4`'s register-spill sawtooth at odd `s` (`19, 21, 23`) and `s=24` (`9.90 → 10.18 → 11.02 → 12.17 → 13.06 → 13.65 ms` smooth scaling at `8192³`), with **0** bit diffs.

---

## 3. Bench 2 — Single-CB GPU `ACCU` vs `FAST` & Wide-Exponent `s*` Sweep

### 3.1 Uniform Throughput & Workspace (`performance`, `actual_scale_backend = 1`, `quantized_max_ulp = 0`)

| `N` | `s` | Mode | Median ms `[min–max]` | Median TF | `Δ` vs `FAST` | `t_scale` | `t_enc` | `t_gemm` | `t_crt` | Workspace (MiB) | Fused CBs |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 14 | `FAST` / `ACCU` | 36.24 / **42.91** `[42.83–42.96]` | 3.792 / **3.203** | +18.4% | 3.36 / 7.76 | 2.84 | 30.32 | 1.36 | 673.2 / **768.6** (+95.4) | 5 / **1** |
| 4096 | 16 | `FAST` / `ACCU` | 41.13 / **47.70** `[47.66–48.19]` | 3.341 / **2.881** | +16.0% | 3.32 / 7.67 | 3.15 | 34.63 | 1.65 | 769.2 / **864.6** (+95.4) | 5 / **1** |
| 4096 | 20 | `FAST` / `ACCU` | 53.62 / **60.79** `[60.63–61.80]` | 2.563 / **2.261** | +13.4% | 3.30 / 7.69 | 6.49 | 43.36 | 2.68 | 961.2 / **1056.6** (+95.4) | 5 / **1** |
| 8192 | 14 | `FAST` / `ACCU` | 267.32 / **300.69** `[300.40–301.32]` | 4.113 / **3.657** | **+12.5%** | 9.71 / 39.47 | 11.30 | 244.55 | 5.40 | 2689.3 / **3073.3** (+384.0) | 9 / **1** |
| 8192 | 16 | `FAST` / `ACCU` | 304.40 / **338.41** `[338.34–340.78]` | 3.612 / **3.249** | **+11.2%** | 9.81 / 39.58 | 12.51 | 279.77 | 6.58 | 3073.3 / **3457.3** (+384.0) | 9 / **1** |
| 8192 | 20 | `FAST` / `ACCU` | 390.08 / **425.41** `[425.27–426.75]` | 2.819 / **2.585** | **+9.1%** | 9.79 / 39.30 | 25.84 | 349.53 | 10.69 | 3841.3 / **4225.3** (+384.0) | 9 / **1** |

At `8192³`, Apple10's private `int32` fast path skips the `512 MiB` `uint64` bound buffer and keeps single-CB GPU `ACCU` within **9.1%–12.5%** of `FAST`.

### 3.2 Wide-Exponent `s*` Sweep (`4096³`, `s=14..24`, 64-pt Exact `Fraction` Oracle)

All 88 `(dist, mode, s)` evaluations recorded `quantized_max_ulp = 0`, `range_violations = 0`, and `crt_wrap_violations = 0`.

| Distribution | Native FP64 (`err` / `ULP`) | Mode | `s*` (`err ≤ 2⁻⁵²`) | TF @ `s*(eps)` | `s*` (`ULP ≤ 1`) | TF @ `s*(ULP)` | `err` / `ULP` @ `s*(ULP)` |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `uniform` | `1.28e-16` / `342` | `FAST` / `ACCU` | **14** / **14** | 3.722 / 3.186 | **15** / **15** | **3.490** / **3.000** | `2.46e-18` / `0` |
| `wide_phi4` | `2.95e-15` / `252` | `FAST` / `ACCU` | **19** / **19** | 2.588 / 2.273 | **20** / **20** | **2.188** / **2.156** | `8.77e-17` / `0` |
| `wide_phi5` | `4.17e-15` / `45` | `FAST` / `ACCU` | **22** / **22** | 2.203 / 1.962 | **22** / **22** | **2.203** / **1.962** | `7.59e-17` / `0` |
| `wide_phi6` | `4.26e-15` / `176` | `FAST` / `ACCU` | **22** / **22** | 2.178 / 1.941 | **22** / **22** | **2.178** / **1.941** | `9.74e-17` / `0` (`1` ACCU; `0` @ `s=23`) |

### 3.3 `8192³` Wide-Exponent Confirmation (64-pt `Fraction`, 0 Quant/Wrap Errors)

- **`wide_phi4`** (native FP64 `err = 9.56e-15`, `ULP = 154`): both `FAST` and `ACCU` achieve `≤ 1 ULP` (`7.51e-17`, `1 ULP`) at **`s=20`** (`2.615 TF` FAST / `2.450 TF` ACCU) and `0 ULP` (64/64 exact) at `s=21` (`2.440 / 2.348 TF`). At `s=24`, single-CB `ACCU` (**2.117 TF**, 1 CB) beats `FAST` (`2.007 TF`, 10 CBs due to ambiguous-shift replay).
- **`wide_phi5`** (native FP64 `err = 8.52e-15`, `ULP = 263`): both `FAST` and `ACCU` achieve `≤ 1 ULP` (`8.21e-17`, `1 ULP`) at **`s=21`** and `0 ULP` (64/64 exact) at **`s=22`**, with single-CB `ACCU` **beating `FAST` outright** at `s=21, 22, 23` (**2.391 / 2.291 / 2.191 TF** vs `2.346 / 2.241 / 2.134 TF`, 1 CB vs 10 CBs).

---

## 4. Bench 3 — Resource Profiles (`8192³`, Isolated Subprocess per Profile)

Every profile matched the `performance` baseline with full-array SHA-256 **0-bit-diff** parity and `fused_events_truncated = false` (`capacity = 1088` for tiled profiles).

| Op | `OZAKI_RESOURCE_PROFILE` → Active | Workspace (MiB) | Mem Cut | Panels (`tile_ev`) | Median ms `[min–max]` | Median TF | `% Perf` | Full-Array SHA-256 | Truncated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| DGEMM `s=16` | `performance` → `performance` | 3073.3 | 1.00× | 1 (`7`) | 306.88 `[306.57–307.25]` | **3.583** | 100.0% | ref | `false` |
| DGEMM `s=16` | `unset` → **`balanced`** | **768.7** | **4.00×** | 4 (`8`) | 333.75 `[333.67–334.68]` | **3.294** | **92.0%** | **0-bit-diff** | `false` |
| DGEMM `s=16` | `balanced` → `balanced` | **768.7** | **4.00×** | 4 (`8`) | 334.65 `[334.53–335.44]` | **3.286** | **91.7%** | **0-bit-diff** | `false` |
| DGEMM `s=16` | `background` → `background` | **192.7** | **15.95×** | 16 (`64`) | 375.62 `[375.55–376.54]` | **2.927** | **81.7%** | **0-bit-diff** | `false` |
| ZGEMM 2M `s=18` | `performance` → `performance` | 6916.2 | 1.00× | 1 (`1`) | 701.49 `[700.96–702.84]` | **6.270** | 100.0% | ref | `false` |
| ZGEMM 2M `s=18` | `unset` → **`balanced`** | **1732.2** | **3.99×** | 4 (`8`) | 763.75 `[763.51–764.46]` | **5.758** | **91.8%** | **0-bit-diff** | `false` |
| ZGEMM 2M `s=18` | `balanced` → `balanced` | **1732.2** | **3.99×** | 4 (`8`) | 764.84 `[764.10–765.59]` | **5.750** | **91.7%** | **0-bit-diff** | `false` |
| ZGEMM 2M `s=18` | `background` → `background` | **436.2** | **15.86×** | 16 (`64`) | 852.70 `[852.20–853.06]` | **5.158** | **82.3%** | **0-bit-diff** | `false` |

---

## 5. Follow-Up Confirmation (`v2-memcap-tier2-snapshot`): Lazy High-`s` Cold-Compile, Default `vec2` & FastMM Suites

Verified on Apple M5 Pro (`Apple10`, 64 GiB, AC Power, `thermalState = nominal`) in a clean detached worktree at `v2-memcap-tier2-snapshot`:

- **Build & Static Gates**: `make -j12 build` (**0** compiler warnings); `otool -L` across all 11 core/Metal/test targets (incl. `test_metal_phase7_smirnov`) (**0** `Accelerate.framework` linkage); `nm -gU build/libmetal_ozaki.dylib` (**0** `_for_test` exports).
- **Cold Shader Compile After Lazy `ozaki_crt_high_s.metal` Split**:
  - Cold `MetalContext(profile='performance')` with isolated `TMPDIR`: **`1.162 s`** — a **`267.6×` speedup** vs the `311 s` (`5m 11s`) monolithic cold compile measured at `v2-memcap-snapshot`.
  - First `s=16` dispatch: `0.001 s` (high-`s` library stays unloaded); first lazy `s=20` compile + dispatch: **`0.243 s`**; warm `MetalContext()` creation: `0.092 s`.
- **Default High-`s` `vec2` Confirmation (`8192³ s=20`, `OZAKI_CRT_HIGH_S_VEC2` unset, 2 warmups + 5 runs)**: **`391.60 ms`** `[391.50–391.82]` (**`2.808 TFLOPS`**), confirming default `vec2` parity with Bench 1 (`389.84 ms` / `2.820 TF`).
- **M5 Pro FastMM & v2 Correctness Suites**:
  - `OPENBLAS_DYLIB=/opt/homebrew/opt/openblas/lib/libopenblas.dylib ./build/test_metal_phase7_smirnov`: **PASS** (`18 s`, `smirnov_tile = 64×64`, `max_safe_k_block = 65536`, **0** bit diffs across all algorithms, Tier 1/2/1C memcap ladder, and resource profiles).
  - `python -O -m pytest -v tests/python/test_fastmm_memcap.py tests/python/test_high_s_crt.py tests/python/test_gpu_accu_scaling.py`: **PASS** (`186 passed, 0 failed` in `6.13 s`).

---

## 6. Bench 4 — 16K FastMM Memory-Cap Escalation Ladder (`v2-memcap-tier2-snapshot`)

All runs used `algo="auto"`, `alpha = 1`, `beta = 0`, page-aligned `NoCopy` operands (`nocopy = true`), `caffeinate -dis`, AC power, and `thermalState = nominal` before and after every block. Every tier matched Level 0 with **full-array SHA-256 0-bit-diff** parity.

### 6.1 `16384³` Real `DGEMM` `s=16` (`8.796 TFLOPs`, 2 warmups + 5 timed runs)

| Tier / Config | Profile | Env Override | Algo (`w`) | Workspace (GiB) | Scratch (GiB) | Mem Cut | Median ms `[min–max]` | Median TF | `% Level 0` | Full-Array SHA-256 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Level 0 (baseline)** | `performance` | none | `winograd` (`1`) | 13.31 | 1.31 | 1.00× | 2224.24 `[2223.27–2232.18]` | **3.955** | 100.0% | ref |
| **Tier 1 (Fusion #1, 2-bank)** | `performance` | `CAP=7168 MiB` | `winograd` (`2`) | **6.63** | 2.62 | **2.01×** | 2296.32 `[2293.84–2296.94]` | **3.831** | **96.9%** | **0-bit-diff** |
| **Tier 1 (Fusion #1, 1-bank)** | `performance` | `CAP=6144 MiB` | `winograd` (`1`) | **5.31** | 1.31 | **2.51×** | 2437.99 `[2437.69–2439.82]` | **3.608** | **91.2%** | **0-bit-diff** |
| **Tier 2 (3D `B=8192`)** | `performance` | `B=8192, CAP=2560` | `winograd` (`4`) | **2.31** | 1.31 | **5.76×** | 2397.70 `[2397.11–2398.40]` | **3.669** | **92.8%** | **0-bit-diff** |
| **Tier 2 (3D `B=4096`)** | `performance` | `B=4096, CAP=1024` | `winograd` (`4`) | **0.91** | 0.66 | **14.69×** | 2775.36 `[2772.80–2777.61]` | **3.169** | **80.1%** | **0-bit-diff** |
| Default `balanced` | `balanced` | none | `smirnov` (`1`) | 13.55 | 1.47 | 0.98× | 2723.12 `[2718.59–2732.31]` | **3.230** | 81.7% | **0-bit-diff** |

### 6.2 `16384³` Complex 2M `ZGEMM` `s=18` (`35.184 TFLOPs`, 2 warmups + 3 timed runs)

| Tier / Config | Profile | Env Override | Algo (`w`) | Workspace (GiB) | Scratch (GiB) | Mem Cut | Median ms `[min–max]` | Median TF | `% Level 0` | Full-Array SHA-256 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Level 0 (baseline)** | `performance` | none | `smirnov` (`1`) | 28.99 | 1.80 | 1.00× | 5246.74 `[5184.62–5318.17]` | **6.706** | 100.0% | ref |
| **Tier 1 (Fusion #1, 2-bank)** | `performance` | `CAP=16384 MiB` | `winograd` (`4`) | **14.27** | 5.25 | **2.03×** | 5234.97 `[5233.96–5237.89]` | **6.721** | **100.2%** | **0-bit-diff** |
| **Tier 1 (Fusion #1, 1-bank)** | `performance` | `CAP=13312 MiB` | `winograd` (`2`) | **11.64** | 2.62 | **2.49×** | 5527.90 `[5527.15–5530.14]` | **6.365** | **94.9%** | **0-bit-diff** |
| **Tier 2 (3D `B=8192`)** | `performance` | `B=8192, CAP=4096` | `winograd` (`4`) | **3.58** | 1.31 | **8.10×** | 5759.77 `[5759.08–5760.02]` | **6.109** | **91.1%** | **0-bit-diff** |
| **Tier 2 (3D `B=4096`)** | `performance` | `B=4096, CAP=1536` | `winograd` (`6`) | **1.07** | 0.49 | **27.08×** | 6612.70 `[6610.80–6631.54]` | **5.321** | **79.3%** | **0-bit-diff** |
| Default `balanced` | `balanced` | none | `winograd` (`2`)* | **19.27** | 19.25 | **1.50×** | 6217.74 `[6209.80–6227.70]` | **5.659** | 84.4% | **0-bit-diff** |

*\*Under `balanced` on 64 GiB M5 Pro (`ws_limit ~ 25.9 GiB`), `16384³` Complex 2M `s=18` (`28.99 GiB` Level 0) automatically escalated to Tier 1 `Winograd Fusion #1 + #2` (`wino_fused_crt`, zero `C_rem`), staying strictly inside budget at `19.27 GiB`.*

**Key Takeaways**:
- **Level 0 `performance` Baseline**: `16384³` Real `s=16` sustains **`3.955 TFLOPS`** (`13.31 GiB`) and Complex 2M `s=18` sustains **`6.706 TFLOPS`** (`28.99 GiB`) at Level 0 with unchanged Winograd/Smirnov execution plans.
- **Tier 1 (`Winograd Fusion #1`)**: Cuts workspace **`2.01–2.51×`** while retaining **`96.9%`** of Real `s=16` throughput (`3.831 TF` @ `6.63 GiB`) and **`100.2%`** of Complex 2M `s=18` throughput (**`6.721 TF` @ `14.27 GiB`**, slightly outperforming Level 0 Smirnov at half the RAM!).
- **Tier 2 (3D Outer-Blocked `Winograd Fusion #1`)**: Cuts workspace **`5.76–8.10×`** at `B=8192` while sustaining **`92.8%`** Real (`3.669 TF` @ `2.31 GiB`) and **`91.1%`** Complex 2M (`6.109 TF` @ `3.58 GiB`), and scales down to **`0.91 GiB` (`14.7×` cut, `3.169 TF`)** Real and **`1.07 GiB` (`27.1×` cut, `5.321 TF`)** Complex 2M at `B=4096` — all with **0 bit diffs**.
