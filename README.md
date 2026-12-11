# Metal-Ozaki-FP64

English | [简体中文](README_zh-CN.md) | [日本語](README_ja.md)

**High-throughput IEEE-754 double-precision (`FP64`) matrix multiplication (`DGEMM` / `ZGEMM`) and dense linear solvers (`LU` / `Cholesky`) on Apple Silicon GPUs via the Ozaki-II scheme.**

Built on a zero-dependency pure C11 + Metal 4 core (with **zero static `Accelerate.framework` linkage**), `Metal-Ozaki-FP64` turns M5-generation GPU INT8/16-bit Neural Accelerators into **3.57–6.92 TFLOPS** FP64 GEMM and **9.1–16.2 TFLOPS** adaptive linear solvers—with bit-exact subcubic FastMM (`0 bit diffs`), drop-in NumPy/SciPy BLAS acceleration, and an optional MLX `Primitive`.

arXiv preprint (link forthcoming) · [Paper Source](paper/arxiv/main.tex) · [M5 Pro Benchmark Archive](results/m5_pro_v1_release_remeasure.md) · [Evaluation Contract](docs/evaluation_contract.md) · [Citation](CITATION.cff) · [License (Apache-2.0)](LICENSE)

![Metal-Ozaki-FP64 vs. Apple Accelerate on Apple M5 Pro](results/figures/m5_pro_headline_comparison.svg)

> **Hardware support:** Full GPU acceleration runs on **Apple M5 Pro / M5+** (`Apple10`, macOS with Metal 4 Neural Accelerators). On **Apple M1–M4** (`Apple7–9`), the full Python/C API and bit-exact numerical results work identically, and `AUTO` dispatch routes GEMM to the CPU fallback by default because pre-M5 GPUs lower INT8 matrix operations to FP32.

---

## Quickstart

**Requirements:** Apple Silicon Mac (macOS), Xcode Command Line Tools (`clang`), and Python 3.11+ (no Homebrew needed).

### 1. Install & Check

```bash
python -m pip install "git+https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git"
metal-ozaki-doctor
```

### 2. Python Script (FP64 GEMM & Adaptive Solver)

Use `MetalContext` for the full API (`DGEMM`/`ZGEMM`, lossless `gemm_fastmm`, and the 3-stage `solve_mxp` solvers):

```python
import numpy as np
from metal_ozaki import MetalContext

rng = np.random.default_rng(0)
A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
H, b = A.T @ A + 1024 * np.eye(1024), rng.standard_normal(1024)

with MetalContext() as ctx:
    C = ctx.gemm(A, B)                                            # FP64 DGEMM (default s=16)
    x, info = ctx.solve_mxp(H, b, sym_pos=True, return_info=True) # 3-stage adaptive solver
    print(f"stage={info['stage_used']}, hpl_err={info['final_hpl_err']:.2e}")
```

More examples: [`examples/quickstart.py`](examples/quickstart.py) (Python) · [`examples/quickstart_c.c`](examples/quickstart_c.c) (C11).

### 3. Zero-Code Drop-In for Existing NumPy / SciPy

Intercept existing Accelerate-linked NumPy/SciPy `DGEMM` and `ZGEMM` calls (`A @ B`, `np.matmul`) with no code edits (solvers and `gemm_fastmm` require the `MetalContext` API above):

```bash
metal-ozaki-run --s 16 -- python your_script.py

# Reproduce the benchmark configuration (performance profile):
metal-ozaki-run --performance --s 16 -- python your_script.py
```

For OpenBLAS interposition and MLX integration, see [Drop-In BLAS Interposition & MLX Extension](#drop-in-blas-interposition--mlx-extension).

### 4. Jupyter Notebook / Interactive Sessions

```python
# Cell 1 — install once (restart kernel after installing)
# %pip install "git+https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git"

import numpy as np
from metal_ozaki import MetalContext

# Reuse one context across cells (default `balanced` keeps macOS/browser responsive)
ctx = MetalContext()
```

```python
# Cell 2 — run GEMM and solves without reinitializing Metal shaders
rng = np.random.default_rng(0)
A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
H, b = A.T @ A + 1024 * np.eye(1024), rng.standard_normal(1024)

C = ctx.gemm(A, B)                     # FP64 DGEMM (default s=16)
x = ctx.solve_mxp(H, b, sym_pos=True)  # 3-stage solver (sym_pos=False for general LU)

# After large 16K+ solves, release cached GPU buffers while keeping `ctx` warm
ctx.trim_workspace()
# Call `ctx.close()` when finished with the notebook
```

```python
# Cell 3 — temporary full-speed burst (works the same in Python scripts)
# Releases the performance workspace on exit without stacking onto `ctx`
with MetalContext(profile="performance") as fast_ctx:
    C_fast = fast_ctx.gemm(A, B)
    x_fast = fast_ctx.solve_mxp(H, b, sym_pos=True)
```

- **Reuse, memory & process-wide settings**: Creating a `MetalContext` initializes Metal shader pipelines, so reuse one context across calls rather than creating a new one inside a loop. Workspaces are allocated lazily on first use, and the default `balanced` profile automatically releases idle workspaces `>= 1 GiB` after each call (only unclosed `performance` contexts retain large caches). To change the process-wide CPU core budget (`OZAKI_RESOURCE_PROFILE`, `OZAKI_CPU_MAX_THREADS`, `OZAKI_SME_SCHEDULER`), set `os.environ[...]` in Cell 1 before the first CPU call (restart the kernel to change it later).
- **Zero-code BLAS interposition in Jupyter**: Because macOS `DYLD_INSERT_LIBRARIES` is read at process startup, launch Jupyter from a non-SIP Python (venv / uv / conda / Homebrew) via `metal-ozaki-run --s 16 -- python -m jupyter lab`.

---

## Apple M5 Pro Benchmarks

Measured on Apple M5 Pro (`Apple10`, 20 GPU cores, 18 CPU cores, 64 GiB unified LPDDR5X) using the `performance` resource profile, 5-round interleaved randomized medians on AC power at nominal thermal state (`caffeinate`). Full ranges and protocols are archived in [`results/m5_pro_v1_release_remeasure.md`](results/m5_pro_v1_release_remeasure.md); the complete paper source lives in [`paper/arxiv/`](paper/arxiv/).

- **Precision operating points**: In 4096-order 64-point real exact audits, `s = 16` achieves `0 ULP` on uniform inputs, `≤ 1 ULP` for exponent spread `φ ≤ 0.5`, and `≤ 7 ULP` at `φ = 2`; in our 1024-order 64-point complex audit ([`results/m5_pro_phase5_zgemm_ecosystem.md`](results/m5_pro_phase5_zgemm_ecosystem.md)), 2M `s = 18` achieves `0 ULP` on uniform balanced inputs. Wider exponent spreads can raise `s` (up to `24` real / `22` complex 2M) or rely on solver escalation.

| Workload | Config | Effective FP64 | Key Metric / Speedup |
| --- | --- | ---: | --- |
| **Real `DGEMM`** | `8192³`, `s=16` (`s=14`) | **`3.57`** (`4.06`) TFLOPS | **95%** of INT8 bound · **`6.9×`** Acc. · **`2.1×`** CPU ceiling |
| **Complex `ZGEMM 2M`** | `8192³`, `s=18` (`s=16`) | **`6.20`** (`6.92`) TFLOPS | **92%** of INT8 bound · **`1.97×`** vs 4M |
| **Subcubic FastMM** | `12K–16K`, `s=16` / `Z2M s=18` | **`3.87` / `6.78`** TFLOPS | **`+13–19%`** vs standard (12K+ blocked) · **`0 bit diffs`** |
| **CPU `SME+NEON`** | `4096³` / `8192³` FP64 | **`1.46` / `1.29`** TFLOPS | **`2.7×` / `2.5×`** Acc. · **`1.7×` / `1.6×`** OB |
| **Real `16K` LU** | Stage 1 (`FP16`, 1 RHS) | **`9.14`** TFLOPS | **`20×`** Acc. · **`16×`** OB · **`10.7×`** SME+NEON |
| **Real `16K` Cholesky** | Stage 1 (`BF16`, 1 RHS) | **`10.86`** TFLOPS | **`23×`** Acc. · **`19×`** OB · **`14.0×`** SME+NEON |
| **Complex `16K` LU / Chol** | Stage 1 (`FP16`, 1 RHS) | **`13.64` / `16.18`** TFLOPS | **`27×` / `32×`** Acc. · **`11.2×` / `16.1×`** SME+NEON |
| **SoC Energy (`8192³`)** | 60 s, `s=16` (`s=14`) | **`68.8`** (`81.4`) GFLOP/J | **`3.4×`** SoC efficiency vs Acc. at `s=16` |

Abbreviations: `Acc. = Apple Accelerate`, `OB = 18-thread OpenBLAS (VORTEX)`. All four `16K` well-conditioned solvers achieve `η ≤ 4.7e-3`, and the default `balanced` profile retains `90–95%` of Stage 1 throughput.

<details>
<summary><strong>Full Benchmark Breakdown (4096³, High-s, Balanced FastMM, Stage 2/3, Multi-RHS &amp; RSS Reclamation)</strong></summary>

#### Additional GEMM, FastMM, Solver Stages &amp; Energy

| Workload | Shape & Config | Effective FP64 Rate | Key Metric / Speedup |
| --- | --- | ---: | --- |
| **Real `DGEMM` (`4096³`)** | `s=16` / `s=14` | **`3.33`** / **`3.78 TFLOPS`** | **88% / 88%** of `60.38/s` INT8 bound (`6.1× / 6.9×` Acc.) |
| **Real `DGEMM` (high `s`)** | `8192³ s=18` / `s=20` / `s=24` | **`3.16` / `2.80` / `2.33 TFLOPS`** | **94% / 93% / 93%** of INT8 bound (`s=20`: `1.7×` CPU ceiling `1.68`) |
| **Subcubic FastMM (Real `s=16`)** | `8192` / `12K` / `16K` (`AUTO`) | **`3.78` / `3.87` / `3.82 TFLOPS`** | **`1.05×` / `1.15×` / `1.17×`** vs standard Ozaki-II (outer-blocked from 12K), `0 bit diffs` |
| **Subcubic FastMM (`s=14` / `Z2M`)** | `16K s=14` (`Winograd`) / `Z2M 12K` / `16K s=18` | **`4.43`** / **`6.78`** / **`6.63 TFLOPS`** | **`1.16×` / `1.19×` / `1.13×`** vs outer-blocked standard (`12K s=14`: `4.40`, `1.15×`), `0 diffs` |
| **Subcubic FastMM (`balanced`, `16K`)** | Real `s=16` / `Z2M s=18` | **`3.44`** / **`6.23 TFLOPS`** | **`1.05×` / `1.06×`** vs standard at `13.3` / `11.6 GiB` (`90%` / `94%` of `performance`), `0 diffs` |
| **Real `16K` LU (Stages 2 / 3)** | Stage 2 `s=8` / Stage 3 `s=16` | **`3.82`** / **`2.44 TFLOPS`** | vs blocked Acc. (`0.46`), OB (`0.56`), SME+NEON (`0.85`) |
| **Real `16K` Cholesky (Stages 2 / 3)** | Stage 2 `s=9` / Stage 3 `s=16` | **`3.60`** / **`2.51 TFLOPS`** | vs blocked Acc. (`0.47`), OB (`0.59`), SME+NEON (`0.78`) |
| **Complex `16K` LU (Stages 2 / 3)** | Stage 2 `s=8` / Stage 3 `s=18` | **`7.00`** / **`3.81 TFLOPS`** | vs Acc. (`0.51`), OB (`0.61`), SME+NEON (`1.21`) |
| **Complex `16K` Cholesky (Stages 2 / 3)** | Stage 2 `s=8` / Stage 3 `s=18` | **`6.55`** / **`3.71 TFLOPS`** | vs Acc. (`0.50`), OB (`0.59`), SME+NEON (`1.00`) |
| **Whole-Machine SMC Energy (`8192³`)** | 60 s, `s=16` / `s=14` | **`35.6` / `41.6 GFLOP/J`** | Paired with SoC **`68.8` / `81.4 GFLOP/J`** |

Note: Benchmark Stage 2 entries above use `s = 8` (`s = 9` for real Cholesky), while the API default is `s = 10`; CPU reference rates for `4096³` / `8192³` DGEMM are Accelerate `0.55 / 0.52`, 18T OpenBLAS `0.87 / 0.82`, and 4M complex `8192³ s=16` is `3.51 TFLOPS`.

#### Multi-RHS (16K / 32K) &amp; Workspace Reclamation Calibration (64 GiB M5 Pro)

The 2-byte resident solvers refine multiple RHS in groups of four, sharing factor and matrix reads. The table shows end-to-end effective FP64 throughput (TFLOPS, counting factorization ops only, matching the paper) from the release re-measurement, including factorization and refinement; the column-by-column control disables only the four-RHS grouping.

| Solver | Stage 1 format | 16K, 16 RHS, column by column | 16K, 16 RHS, grouped | Speedup | 32K, 16 RHS |
| --- | --- | ---: | ---: | ---: | ---: |
| Real Cholesky | BF16 | 2.11 TFLOPS | **4.19 TFLOPS** | 1.99× | **7.06 TFLOPS** |
| Real LU | FP16 | 2.01 TFLOPS | **4.93 TFLOPS** | 2.46× | **7.97 TFLOPS** |
| Complex HPD Cholesky | FP16 | 4.18 TFLOPS | **4.94 TFLOPS** | 1.18× | **7.46 TFLOPS** |
| Complex LU | FP16 | 3.49 TFLOPS | **6.71 TFLOPS** | 1.92× | **9.73 TFLOPS** |

- Every solve returned `info == 0` with scaled backward error at most `9.03e-3`.
- Explicit BF16 real LU groups RHS only with `OZAKI_MXP_RESIDENT=bf16` (2-byte resident factors), which gives `2.67×`; by default it keeps 4-byte factors and does not group.
- An earlier calibration across 80 Stage 1 cases at 8K, 16K, 24K, and 32K with 1, 4, 5, 8, and 16 RHS passed every solve with scaled backward error at most `5.68e-4`, preserving caller `A` and the Cholesky strict upper triangle bit-for-bit.
- All four idle workspace counters returned to zero in the eight 24K/32K trim probes. In the 32K complex LU probe, process RSS dropped from `20.38 GiB` after the solve to `16.37 GiB` immediately after `trim_workspace()`, and to `0.35 GiB` after context destruction and caller input release.

</details>

---

## Key Capabilities

- **General BLAS `DGEMM`, Complex 2M `ZGEMM` & Batching**

  Full `C <- alpha * op(A) * op(B) + beta * C` with exact single-rounding `alpha`, bit-exact integer IEEE-754 `beta * C0` (never reading `C0` when `beta == 0`), pre-write `NaN`/`Inf` protection, complex 2M Gaussian-CRT (automatic 4M fallback on Re/Im scale imbalance), GPU-batched micro-tiles (**`24×`** faster on `256 × 96³`), and `prepare_b` caching for repeated `A_i @ B` calls.

- **Bit-Exact Subcubic FastMM (`0 bit diffs`)**

  Exact modular arithmetic over $\mathbb{Z}/m_t\mathbb{Z}$ lets Strassen–Winograd and Smirnov algorithms add **13–19%** at orders `12K–16K` with zero floating-point stability loss. Under memory caps (`balanced` / `background` or `OZAKI_FASTMM_MEM_CAP_MB`), `AUTO` steps down smoothly across bit-identical workspace tiers.

- **Three-Stage Adaptive Linear Solvers (`LU` / `Cholesky`, up to `32K`)**

  Starts with fast 16-bit GPU trailing updates + FP64 Krylov iterative refinement (**Stage 1**), and automatically escalates to reduced-modulus (**Stage 2**) or full-precision Ozaki-II (**Stage 3**) when dynamic range or conditioning demands it—preserving caller `A` and the Cholesky strict upper triangle bit-for-bit.

- **Self-Hosted `3 SME + 15 NEON` CPU BLAS**

  Public-API tiered QoS + contention-probe scheduling delivers **`1.46` / `1.29 TFLOPS`** native FP64 `DGEMM` (`2.5–2.7×` Apple Accelerate) with zero static `Accelerate.framework` linkage—usable both as the solver panel engine and standalone via `backend="sme_neon"` on 512-bit SVL FP64 SME Macs. See our companion study [Apple-M5-SME-Research](https://github.com/Heavy-YYMonster/Apple-M5-SME-Research).

---

## Python & C API Overview

```python
import numpy as np
import metal_ozaki
from metal_ozaki import MetalContext
from metal_ozaki.solver import hybrid_lu_solve, hybrid_cholesky_solve, make_lu_matrix, make_spd_matrix

metal_ozaki.doctor()

A = np.array([[5.0, 1.0], [1.0, 3.0]])
H = np.array([[5.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]])
B = np.array([[1.0, 2.0], [3.0, 4.0]])
A_batch = np.stack([A, A])
B_batch = np.stack([B, B])

with MetalContext() as ctx:
    # General BLAS DGEMM (single-rounding RNE(alpha * Q) + staged IEEE-754 beta * C0)
    C, info = ctx.gemm(
        A, B, alpha=-1.0, beta=1.0, C=B.copy(),
        trans_a=False, trans_b=False, s=16,
        backend="auto", cpu_fallback="auto", return_info=True,
    )

    # Strided 3D or pointer-list batched DGEMM
    C_batch = ctx.gemm_batched(A_batch, B_batch, alpha=1.0, beta=0.0, s=14, backend="metal")

    # Complex 2M/4M ZGEMM and cached prepared-B encoding for repeated A_i @ B calls
    Z_prod = ctx.zgemm(H, H, s=18)
    b_prep = ctx.prepare_b(B)

    # Bit-exact finite-ring FastMM (s=0 -> FP64 default: 16 real / 18 complex 2M)
    C_fast, fastmm = ctx.gemm_fastmm(A, A, algo="auto", return_info=True)

    # Three-stage adaptive real/complex solvers (vector or multi-RHS matrix)
    X, mxp = ctx.solve_mxp(A, B, sym_pos=True, return_info=True)

    # Direct complex & hybrid real CPU-panel / Metal-trailing LU & Cholesky
    lu = ctx.zlu_factor(H)
    chol = ctx.zcholesky(H)
    Z, ir = ctx.zsolve(H, B, sym_pos=True, return_info=True)
    lu_res = hybrid_lu_solve(ctx, make_lu_matrix(512), np.ones(512))
    chol_res = hybrid_cholesky_solve(ctx, make_spd_matrix(512), np.ones(512))

    # Release idle Metal, solver, and FastMM workspace buffers
    ctx.trim_workspace()
```

### Runnable Examples

- **Python ([`examples/quickstart.py`](examples/quickstart.py))**: Exercises `ctx.gemm`, `ctx.zgemm`, `ctx.gemm_fastmm`, `ctx.solve_mxp` (Cholesky/LU, 1-RHS & 4-RHS), `MetalContext(profile="balanced")`, `ctx.trim_workspace()`, and `metal_ozaki.doctor()`:
  ```bash
  python examples/quickstart.py
  # Or from a local source build (passes under both regular python and python -O):
  OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -O examples/quickstart.py
  ```
- **C11 + Metal ([`examples/quickstart_c.c`](examples/quickstart_c.c))**: Minimal C11 program using `ozaki_metal_create()`, `ozaki_metal_dgemm_blas()` (with portable C11 fallback if Metal is absent), `ozaki_metal_trim_workspace()`, and `ozaki_metal_destroy()`:
  ```bash
  clang -std=c11 -O3 -I csrc/include examples/quickstart_c.c \
    -L build -lmetal_ozaki -lmetal_ozaki_core -Wl,-rpath,$PWD/build -o build/quickstart_c
  ./build/quickstart_c
  ```

<details>
<summary><strong>Detailed API &amp; Implementation Contracts (Solvers, FastMM Tiers, Zero-Copy NoCopy, Fast Path)</strong></summary>

- **Three-Stage Solver Internals (`csrc/include/ozaki_mxp.h`, `ozaki_zmxp.h`, `ozaki_zsolver.h`)**:
  - **Stage 1**: `N >= 2048` defaults to 2-byte resident `FP16`/`BF16` storage (retrying in FP32 storage if needed, while smaller matrices keep FP32 storage) for 16-bit trailing updates (`31.3 TFLOPS` at order 8192) + FP32 panels & diagonal overlay + CPU guarded `STRTRI`/`CTRTRI` + GPU TRSM-as-GEMM & GPU `LASWP` + 3M Karatsuba complex trailing (auto-guarded to 4M on Re/Im imbalance) + opt-in Metal 4.1 `FP8 E4M3` + FP64 GMRES-IR (LU) and preconditioned CG-IR (SPD/HPD Cholesky), targeting default scaled backward error $\eta \le 0.01$ (relaxed to $1/N$ for $N < 100$).
  - **Stage 2 (default `s = 10`)**: Reduced-modulus Ozaki-II trailing + FP64 (or guarded FP32 at low `s`) panels + FP64 iterative refinement (GMRES/CG Krylov for single RHS; stationary IR for multi-RHS).
  - **Stage 3 (`s = 16 / 18`)**: FP64 SME+NEON panels + GPU `DSYRK`/`ZHERK` + exact 1-based LAPACK `info`. Verified across extreme scaling (`10^±150`), interleaved wide exponents, ill-conditioned (`kappa = 10^12`), and singular/non-SPD matrices.
- **FastMM Schemes & Memory Tiers (`csrc/include/ozaki_smirnov.h`)**:
  - Implements **Strassen–Winograd `<2,2,2;7>`** (division-free, covers $m_0 = 256$ and all odd moduli), **pure-dyadic Smirnov `<3,3,6;40>`** (exact $/8 \bmod m_t$ for odd moduli with Winograd fallback for $m_0 = 256$), and **2-level `Winograd ⊗ Smirnov <6,6,12;280>`**. Under workspace caps, `AUTO` steps from full plan → Winograd fusion (Tier 1) → outer-blocked Winograd (Tier 2) → budgeted standard path (Tier 1C).
- **Batched Micro-Tiles & Complex 2M (`tgid.z = B * s`)**:
  - Native Row/ColMajor + 4-way real / 9-way complex transpose encoding, 2D tile swizzle, complex 2M Gaussian-CRT (`4k+1` moduli, `s = 18` default / `s = 15` throughput, `OZ_ZFLAG_IMBALANCED` 4M fallback at `s = 16`), and batched throughput of `0.89 / 1.57 / 2.18 TFLOPS` on `256 × {256³, 512³, 1024³}` (`23.8×` on `256 × 96³`).
- **`solve_mxp` / `zlu_factor` / `zcholesky` / `zsolve`**:
  - `solve_mxp` selects the real or complex three-stage solver from input dtypes, accepts a 1D vector or 2D multi-RHS matrix (preserving shape and keeping caller arrays untouched), uses the lower triangle when `sym_pos=True`, and reports `stage_used`, `stage1_prec_used`, and `final_hpl_err`. Precision requests include `"auto"`, `"fp16"`, `"bf16"`, `"fp32"`, and `"fp8"`.
  - `zlu_factor` returns packed factors and 0-based pivots; `zcholesky` returns the lower factor with the original strict upper triangle preserved bit-for-bit; both return LAPACK `info` and a profile; `zsolve` runs Ozaki-II iterative refinement.
- **Unified-Memory Hybrid Solvers (`hybrid_*`, `dgetrf`/`dgetrs`, `chol_mode="gpu_dsyrk"`)**:
  - Uses zero-copy `NoCopy` wrapping when shared arrays are page-aligned, have span `>= page_size` and a multiple of `page_size`, and fit within `maxBufferLength` (otherwise a staging copy is used).
  - Combines lower-triangular tile-skipping INT8 GEMM (`OZAKI_CHOL_GPU_DSYRK = 2`), single `L21` encode reuse, lower-masked CRT preserving the strict upper triangle without backup buffers, Metal GPU `laswp` row permutations, runtime-gated FP64 `sme_neon` CPU panel feeding, and chip-aware `trailing_backend="auto"` (`N >= 1536` LU / `N >= 2048` Cholesky on Apple10). See [`results/m5_pro_phase5_acceptance.md`](results/m5_pro_phase5_acceptance.md) and [`results/m5_pro_phase5_zgemm_ecosystem.md`](results/m5_pro_phase5_zgemm_ecosystem.md).
- **Prepared-B & Direct `MTLBuffer` Entry**:
  - `ctx.prepare_b(B)` / `ctx.prepare_b_complex(B)` cache GPU-encoded `B_mod` + `nu` across repeated `A_i @ B` calls (`ozaki_metal_prepare_b_{dgemm,zgemm}`).
  - `ozaki_metal_dgemm_mtl_buffers` dispatches directly on caller-owned `MTLStorageModeShared` buffers.
- **Contiguous RowMajor Fast Path (`ctx.dgemm_phase3`)**:
  - Direct `alpha=1, beta=0` contiguous RowMajor entry supporting full-matrix, serial-panel, and double-buffered DGEMM:
    ```python
    from metal_ozaki.metal import MetalContext

    ctx = MetalContext()
    C, stats = ctx.dgemm_phase3(A, B, s=14, scale_backend="gpu")
    ```

</details>

---

## Desktop Resource Profiles, Dispatch & Backends

### Chip Dispatch Behavior

| Architecture / Chip | Hardware Capabilities | `AUTO` Dispatch Behavior | Notes |
| --- | --- | --- | --- |
| **Apple M5 Pro / M5+ (`Apple10`)** | Metal 4 NAX INT8 (`max_safe_k = 65536`), 18-core `3 SME + 15 NEON` CPU BLAS | Routes GEMM with `2MNK >= 2×512³` to Metal GPU; smaller/non-finite calls to CPU | Delivers `3.57–6.92 TFLOPS` GEMM and `9.1–16.2 TFLOPS` Stage 1 solver throughput (`performance` profile) |
| **Apple M1–M4 (`Apple7–9`)** | Metal FP32-lowered MPP (`max_safe_k = 1024`), NEON / LP64 OpenBLAS CPU | Routes `AUTO` GEMM to CPU fallback unless `backend="metal"`, `auto_min_flops`, or `OZAKI_BACKEND=metal` is set | **100% numerical (`0 ULP`), Three-Stage solver, and Python API parity** |

### Desktop Resource Profiles

Set `OZAKI_RESOURCE_PROFILE` before starting the process, pass `MetalContext(profile=...)` for per-context Metal policies, or run `metal-ozaki-run --profile balanced -- python your_script.py` (`--polite` is a shorthand for `balanced`). Because CPU worker pools and OpenBLAS are process-wide, set the environment variable (or use `metal-ozaki-run`) to apply a profile to both CPU and Metal.

| Profile | M2 / M5 Pro CPU workers | SME worker QoS (Tier 0 / Tier 1) | Metal memory & reclamation policy |
| --- | ---: | --- | --- |
| `balanced` (default) | 4 / 14 | User Initiated / Default | 50% Metal solver/FastMM workspace budget, auto-trim at warning/critical pressure, releases idle planes `>= 1 GiB` |
| `performance` | 4 / 18 | User Interactive / Default | Full workspace heuristics, auto-trim only at critical pressure |
| `background` | 2 / 9 | Utility / Utility | 30% Metal solver/FastMM workspace budget, auto-trim at warning/critical pressure, releases idle planes `>= 256 MiB` |

- **Core budget**: `performance` counts the fastest physical tier (and also counts the `Performance` tier when the fastest tier is named `Super`, giving 18 workers on M5 Pro and 4 on M2); `balanced` reserves four cores on chips with `Super` and `Performance` tiers (14 on M5 Pro). Existing lower thread limits stay in effect.
- **Desktop responsiveness & reclamation**: `balanced` and `background` slice large BLAS DGEMM and FastMM command buffers so other graphics work can interleave, and when an MxP factor cannot fit the Metal budget, its automatic trailing backend can fall back to the CPU for a higher stage. Anonymous `mmap` `NoCopy` Metal planes apply to 2-byte-resident Stage 1 solvers (excluding `FP8` requests): `N >= 24576` under `performance`, `>= 1 GiB` original FP64 input matrix under `balanced`, and `>= 256 MiB` 2-byte plane footprint under `background`.
- **Zero idle thread spin**: Python discovers `scipy-openblas32` lazily without importing/loading OpenBLAS until a CPU fallback actually needs it, keeping pure-Metal workloads at **0** OpenBLAS worker threads.

### Environment Overrides

| Variable | Effect |
| --- | --- |
| `OZAKI_RESOURCE_PROFILE` | `balanced` (default), `performance`, or `background` |
| `OZAKI_CPU_MAX_THREADS` | Caps CPU workers across OpenBLAS, SME/NEON teams, GCD, and solver workers (overrides profile default) |
| `OZAKI_BACKEND` | Overrides `backend="auto"` (`metal`, `openblas`, `accelerate`, `cpu_neon`, `sme_neon`; complex ZGEMM ignores `sme_neon` and retains `auto`) |
| `OZAKI_AUTO_FALLBACK_CPU` | Overrides `cpu_fallback="auto"` (`openblas`, `accelerate`, `cpu_neon`, `sme_neon`) |
| `OZAKI_OPENBLAS_DYLIB` | Explicit path to an LP64 `libopenblas.dylib` (`OPENBLAS_DYLIB` also accepted) |
| `OPENBLAS_NUM_THREADS` | Can only lower the OpenBLAS ceiling (`OMP_NUM_THREADS` takes precedence for OpenMP OpenBLAS builds; `GOTO_NUM_THREADS` is the last fallback) |
| `OZAKI_FASTMM_MEM_CAP_MB` | Explicit workspace cap (MiB) for FastMM stepped memory degradation |
| `OZAKI_SME_SCHEDULER` | SME+NEON cluster scheduler: `timing` (default, public-API QoS + contention probes), `tpidr` / `sticky` / `per-tile` (opt-in undocumented macOS `TPIDR_EL0` CPU/cluster placement), or `static` / `static_qos` |

<details>
<summary><strong>Backend Allowlists, Option A Tiered CPU Fallback &amp; Installing LP64 OpenBLAS</strong></summary>

- **Backend parameter allowlists**:
  - `ctx.gemm()` / `ctx.gemm_batched()`: `backend` in `{"auto", "metal", "openblas", "accelerate", "cpu_neon", "sme_neon"}`; `cpu_fallback` in `{"auto", "openblas", "accelerate", "cpu_neon", "sme_neon"}` (default `"auto"`; `"sme_neon"` is real-only and runtime-gated to FP64 SME hosts with 512-bit SVL).
  - Real solvers (`hybrid_lu_*`, `hybrid_cholesky_*`): `panel_backend` in `{"auto", "openblas", "accelerate", "cpu_neon", "sme_neon"}` (default `"auto"`); `trailing_backend` in `{"auto", "metal", "openblas", "accelerate", "cpu_neon", "sme_neon"}` (default `"metal"`).
  - Complex solvers (`zlu_factor`, `zcholesky`): `panel_backend` in `{"auto", "sme_neon", "cpu_neon"}` (default `"auto"`); `trailing_backend` in `{"auto", "metal", "sme_neon", "cpu_neon"}` (default `"auto"`).
- **Option A Tiered CPU Fallback** (when `cpu_fallback="auto"` or `panel_backend="auto"`):
  1. **LP64 OpenBLAS (`openblas`)**: Probed from `OZAKI_OPENBLAS_DYLIB` / `OPENBLAS_DYLIB`, Python's `scipy-openblas32` (auto-registered fallback without eager import), or Homebrew (`/opt/homebrew/opt/openblas/lib/libopenblas.dylib`, `/usr/local/opt/openblas/lib/libopenblas.dylib`). Rejects ILP64 (`openblas64` / `USE64BITINT`) builds and respects the active CPU thread cap and any lower pre-existing limit.
  2. **Apple Accelerate (`accelerate`)**: Loaded lazily via `dlopen`/`dlsym` (`$NEWLAPACK` LP64, zero static linkage); uses a parallel GCD `laswp` override instead of Accelerate's single-threaded `dlaswp`.
  3. **Built-in pure C11 fallback (`cpu_neon`)**: Zero-dependency portable fallback when neither OpenBLAS nor Accelerate is available.
  4. **Optional FP64 SME/NEON (`sme_neon`)**: Runtime-gated Apple Silicon FP64 SME (512-bit SVL) real DGEMM & solver panel backend; automatically selected by `panel_backend="auto"` on eligible SME hosts for real solvers at `N >= 1024` (falling back to OpenBLAS → Accelerate → C11 for `N < 1024` or non-SME hosts) and for all complex solvers (`sme_neon` → `cpu_neon`), or selectable explicitly (`backend="sme_neon"` / `OZAKI_AUTO_FALLBACK_CPU=sme_neon`).
- **Manual overrides**: `OZAKI_CPU_MAX_THREADS` and `OZAKI_METAL_PANEL_TILED` take precedence over profile defaults.
- **Installing LP64 OpenBLAS for C/C++ or standalone environments** (Python installs already include `scipy-openblas32`):
  ```bash
  # Option 1: Homebrew (recommended for both C and Python)
  brew install openblas

  # Option 2: Python wheel (auto-registered on import)
  pip install scipy-openblas32

  # Option 3: Custom LP64 OpenBLAS build
  export OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib
  ```
  Verify detection anytime with `make doctor` or `metal_ozaki.doctor()`.

</details>

---

## Drop-In BLAS Interposition & MLX Extension

### BLAS Interposition (`DYLD_INSERT_LIBRARIES` + CLI)

```bash
# Inspect Metal, OpenBLAS, DYLD_INTERPOSE, thread budget, and MLX status
metal-ozaki-doctor

# Run any existing NumPy / SciPy script on Metal FP64 with zero code edits
metal-ozaki-run --s 16 -- python my_script.py
```

- **Accelerate interposer** (`build/libmetal_ozaki_interpose_accelerate.dylib`, `--target accelerate`): The only optional library linking `Accelerate.framework`; interposes `$NEWLAPACK`, `$NEWLAPACK$ILP64`, and legacy CBLAS/Fortran `dgemm`/`zgemm` via `__DATA,__interpose` with dyld4 recursion guards. **Recommended on arm64 macOS `dyld4`** for standard `TWOLEVEL` binaries, including macOS NumPy/SciPy linked to Accelerate.
- **OpenBLAS interposer** (`build/libmetal_ozaki_interpose_openblas.dylib`, `--target openblas`): Zero `Accelerate` linkage. On arm64 macOS `dyld4`, standard `TWOLEVEL` binaries ignore `DYLD_FORCE_FLAT_NAMESPACE=1`, so this library intercepts `-Wl,-flat_namespace` binaries and `dlsym(RTLD_DEFAULT, ...)` lookups (resolving each underlying `cblas_*`/`scipy_*` symbol via `RTLD_NEXT`, loaded dyld image scan, and LP64 OpenBLAS fallback, aborting explicitly rather than silently dropping unresolved calls). For `TWOLEVEL` interposition against a specific OpenBLAS dylib, compile `csrc/interpose/ozaki_interpose_openblas.c` with `-DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE` (plus `-DOZAKI_OPENBLAS_TWOLEVEL_SCIPY` for `scipy_openblas32`) linked against that dylib.

### Building the Native MLX Extension

`extensions/mlx/` (`metal_ozaki.mlx_ext`, `ml-explore/mlx#1905`) provides a native C++/ObjC++ `OzakiFP64Matmul` `Primitive` (`eval_gpu`, `eval_cpu`, exact `vjp` for `mx.grad`, zero-copy `mx.float64` & `mx.uint32[..., 2]` bit-views) alongside an `mx.custom_function` Python fallback.

From the repository root, use a single Python environment so pip build isolation does not hide `mlx` and `nanobind` (setting `OZAKI_BUILD_MLX=1` makes the build fail if the native extension cannot compile):

```bash
python -m pip install "setuptools>=68" wheel "mlx>=0.32.5" "nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"
OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"
python -c 'from metal_ozaki import _ozaki_mlx; print(_ozaki_mlx.__file__)'
```

---

## Building from Source, Architecture & Benchmarks

### Portable Wheel Build

```bash
git clone https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git
cd Metal-Ozaki-FP64
python -m pip install build
python -m build --wheel
python -m pip install dist/metal_ozaki_fp64-*.whl
```

Optional build toggles: `OZAKI_WHEEL_WITH_MPFR=1` (arbitrary-precision MPFR oracle), `OZAKI_WHEEL_WITH_OMP=1` (Homebrew `libomp`), and `OZAKI_BUILD_MLX=1` with extra `metal-ozaki-fp64[mlx]`.

### Source Build & Full Test Suite

```bash
# 1. Recommended Homebrew libraries (libomp, mpfr+gmp for MPFR oracle, openblas for LP64 CPU BLAS/LAPACK)
brew bundle

# 2. Self-contained Python environment inside .venv/
UV_PROJECT_ENVIRONMENT=.venv uv sync

# 3. Verify toolchain, build all C, Metal, ZGEMM, FastMM & solver libraries, and run tests
make doctor
make build
make test
```

- **Architecture & Toolchain**: Pure C11 core (`csrc/`) + optional runtime-gated Darwin arm64 512-bit SVL FP64 SME/NEON assembly (`csrc/sme/ozaki_sme_gemm.S`) compiled with system **Apple Clang** + `GNU Make` (`pthread` / Apple GCD by default; optional Homebrew `libomp`; no Homebrew `gcc`, `llvm`, or `cmake` required for core builds). Produces `build/libmetal_ozaki_core.{dylib,a}` and `build/libmetal_ozaki.dylib` with **zero static `Accelerate.framework` linkage**.
- **Documentation & Benchmark Archives**: [Evaluation Contract](docs/evaluation_contract.md) · [M5 Pro Release Archive](results/m5_pro_v1_release_remeasure.md) · [M5 Pro General-BLAS & Solver Report](results/m5_pro_phase4_acceptance.md) · [M2 General-BLAS & Solver Report](results/m2_phase4_acceptance.md) · [M2 Contiguous Fast-Path Report](results/m2_phase3_acceptance.md) · [8192³ Precision Audit](results/m2_8192_s16_accuracy.json).

<details>
<summary><strong>Reproducing Acceptance, Accuracy-Spectrum &amp; Microbenchmark Suites</strong></summary>

The source checkout includes acceptance, spectrum, plotting, and reference runners under `tools/bench/` (`run_phase5` and `plot_phase5` sweep `s=12..24` Pareto frontiers, solver scaling, and dual-domain power efficiency). `make test-py-core` runs the Python suite without archive-marked runner tests.

```bash
# Fast general-BLAS & solver smoke acceptance
make phase4-acceptance QUICK=1

# Full general-BLAS & solver acceptance (idle GPU, AC power, nominal thermal state)
make bench-phase0-metal
make phase4-acceptance

# Quick accuracy-spectrum (s=12..24) + solver scaling smoke run
OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -m run_phase5 --quick --out-dir results/spectrum_quick

# Accuracy spectrum & hardware microbenchmarks
make phase1-spectrum
make bench-phase0

# Contiguous fast-path quick smoke or full acceptance
make phase3-acceptance QUICK=1
make phase3-acceptance
```

</details>

---

## Algorithm Attribution

This project provides an independent Apple Silicon implementation of the **Ozaki-II Scheme**, originally proposed by Katsuhisa Ozaki, Yuki Uchino, and Toshiyuki Imamura ([IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)).

## Acknowledgments

The author gratefully acknowledges the support of the Google Antigravity Research Access Program.

## Citation

If you use **Metal-Ozaki-FP64** in academic or engineering work, please cite this software release and accompanying technical preprint ([CITATION.cff](CITATION.cff) · arXiv preprint, link forthcoming), as well as the original Ozaki-II Scheme paper where appropriate:

```bibtex
@misc{zhang2026metalozakifp64,
  author       = {Huanyu Zhang},
  title        = {Boosting {FP64} Linear Algebra on Apple Silicon with {GPU} Neural Accelerators via the {Ozaki-II} Scheme},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64}},
  note         = {Department of Physics, The University of Tokyo. Software release (\texttt{paper-v1}) and technical preprint.}
}
```

## License

Copyright © 2026 Huanyu Zhang. The original software implementation in this repository is licensed under the [Apache License, Version 2.0](LICENSE).
