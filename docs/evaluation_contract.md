# Numerical Evaluation Contract & Verification Gates

> This document records the numerical criteria, experiments and design targets defined on 2026-11-25 for the paper. The error metrics still apply to v2. Historical modes such as `FIXED_MOD1` and `df32` are no longer selectable. For current algorithms see the [public headers](../csrc/include). For v2 performance thresholds see the [paired driver](../tools/bench/verify_m5_parity.py).

---

## 1. Three Evaluation Layers

| Layer | Scope & Requirement | Commitment |
| --- | --- | --- |
| **Layer 1: Operator** | Square & rectangular scans ($n = 256$ up to memory capacity), skinny-$K$ shapes ($K = 128, 256, 512$), batch mode. Distributions aligned with GEMMul8 / arXiv:2504.08009v2: $U[-1, 1)$, HPL-like ($\phi = 0.5$), wide exponent spread ($\phi \in \{1, 2, 3, 4\}$), and strong-cancellation benchmarks. | **Committed at start** |
| **Layer 2: Solver** | Unified-memory Hybrid LU & Cholesky: CPU executes numerically sensitive panel factorization in native FP64; GPU executes trailing update $A_{22} \leftarrow A_{22} - L_{21} U_{12}$ using emulated DGEMM. Explicitly models the Rank-$n_b$ $O(MN)$ CRT fixed-cost vs CPU panel $O(N n_b^2)$ optimal $n_b$ trade-off. Evaluates residual $\|Ax - b\|$ and backward error. | **Committed at start** |
| **Layer 3: Integration** | End-to-end NumPy / SciPy (`DYLD_INSERT_LIBRARIES` + `DYLD_INTERPOSE` covering `cblas_dgemm$NEWLAPACK`, `cblas_dgemm$NEWLAPACK$ILP64`, Fortran `dgemm_$NEWLAPACK`, and OpenBLAS symbols) and MLX custom FP64 matmul extension (`mlx #1905`). Automatic fallback to Accelerate below breakeven or excessive estimated $s$. | **Target** |

---

## 2. Fixed Error Metrics

All precision tiers and solver variants report exact IEEE-754 bit-level comparisons against Layer-1 arbitrary-precision truth ($C = \mathrm{fl}_{\mathrm{FP64}}(A \cdot B)$ via MPFR / `fractions.Fraction`) using:

$$
\mathrm{err}_{\mathrm{elem}} = \max_{(|A|\,|B|)_{ij} > 0} \frac{|\hat{C}_{ij} - C_{ij}|}{(|A|\,|B|)_{ij}},
\qquad
\mathrm{err}_{\mathrm{norm}} = \frac{\|\hat{C} - C\|_F}{\|\,|A|\,|B|\,\|_F}
$$

- **Zero-denominator entries** ($(|A||B|)_{ij} = 0$) are excluded from $\mathrm{err}_{\mathrm{elem}}$ and reported separately (`zero_denom_count`, `zero_denom_max_abs_err`).
- **Two-reference decomposition**:
  - *Quantization error*: Layer 1 (exact $AB$) vs Layer 2 (exact integer dot product $D^{-1}(A' B')E^{-1}$).
  - *Reconstruction error*: Layer 2 vs Layer 3 (modular GEMMs + CRT + RNE pack). Reconstruction error MUST be strictly zero for exact integer CRT paths (`EXACT_INT`, `LIMB16`).

---

## 3. Primary Architecture vs Controlled Ablations

- **Primary Pipeline (End-to-End GPU)**:
  1. GPU `uint2` bit-operation encoding (`double` → centered `int8_t` residues).
  2. M5 `matmul2d` (`int8_t × int8_t → int32_t`) with 2D column-panel tile swizzle and in-loop `K`-block reduction every $< 2^{17}$ steps ($K_{\text{block}} = 65536$).
  3. CRT Reconstruction (two accuracy tiers):
     - **Universal Default Exact Tier (`LIMB16`)**: `uint8_t` residual planes + parameterized 16-bit limb exact integer CRT (`LIMB16`, scaling cleanly across $s \in [2, 24]$, up to 192 bits) — **designated default exact path** with zero reconstruction error vs `EXACT_INT`.
     - **Fast Fixed-Point Mod-1 Tier (`FIXED_MOD1_96` / `FIXED_MOD1_128`)**: unsigned fixed-point fractional `mod-1` accumulation followed by multiplication by $P$ and **nearest-integer rounding** prior to IEEE-754 RNE packing. Provably recovers exact integers ($|\hat{Z} - Z| \le \frac{P \sum (m_t - 1)}{2^{W+1}} < 0.5$) under the sufficient condition $P \sum_{t=0}^{s-1}(m_t - 1) < 2^W$ (assuming the strict CRT domain $|Z| < P/2$): on the standard moduli table, `FIXED_MOD1_96` is provably exact for $s \le 10$ ($\le 0.010$ before rounding) and `FIXED_MOD1_128` for $s \le 14$ ($\le 0.0056$ before rounding). Above those bounds (e.g., $s=14$ with 96-bit or $s=16$ with 128-bit), sparse-overlap dot products ($|Z| \ll P$) can suffer relative error from truncation noise, so both CPU and GPU paths automatically fall back to `LIMB16`.
     - (`df32` is retained solely as a negative-control baseline reproducing the $\sim 10^{-11}$ floor.)
  4. In-kernel `clz` + sticky-bit strict IEEE-754 RNE bit-packing directly to `uint2` (8 B `double`), avoiding double rounding and CPU rounding transfers.
- **Controlled Ablations**:
  - CPU-side encoding and fine-grained 64/128-row SLC panel pipelining are quantitatively evaluated against Roofline bounds (B re-read traffic $\ge 15\text{ GB}$ at $n=4096$, shared SoC TDP budget, Fusion dual-die interconnect).
- **`accu` Scaling Mode**:
  - Uses normalized BF16 or coarse INT8/UINT8 `matmul2d` (~7% overhead) to tighten $|A||B|$ bounds instead of narrow-exponent FP16.

---

## 4. Timing, Fingerprinting & Power Protocol

Every benchmark run MUST persist a machine-readable JSON hardware/software fingerprint:
- Chip brand, CPU P/M/E core counts, GPU name & core count, RAM size, macOS product & build version, Apple clang version, SDK version, power source & thermal state.
- Plugged-in AC power, high-power mode, warmup iterations followed by median / p10 / p90 wall time, plus a **10-minute sustained steady-state thermal run** for full-pipeline GEMM and solver acceptance.
- Report 3 timing tiers: (1) pure matrix unit, (2) full GPU/CPU pipeline, (3) Python end-to-end.
- Throughput formula: $\mathrm{TFLOPS}_{\text{real}} = \frac{2MNK}{t \cdot 10^{12}}$, $\mathrm{TFLOPS}_{\text{complex}} = \frac{8MNK}{t \cdot 10^{12}}$.
- Power efficiency: `GFLOPS/W` via `mactop` / `powermetrics` matched against Accelerate DGEMM & multi-threaded OpenBLAS NEON DGEMM.

---

## 5. Verification Gates by Subsystem

| Subsystem | Gate Criterion | Fallback / Action on Failure |
| --- | --- | --- |
| **Hardware & Microbenchmark Baselines** | M5 `matmul2d` INT8 $\ge 45$ TOPS & bit-exact INT32 up to $K = 2^{17}-1$ | Recalibrate projections; probe `simdgroup MMA`; hard stop only if hardware saturates/errs irremediably |
| **Hardware & Microbenchmark Baselines** | Measure real Accelerate DGEMM ($n=256..8192$) & OpenBLAS NEON curves | Calibrate GPU GEMM speedup targets if Accelerate utilizes multi-threading on M5 |
| **Hardware & Microbenchmark Baselines** | Measure AGX `int16` / `imad32` / `mulhi` / `fp32_fma` throughput ratios | Choose FP32-FMA or 16-bit vs `mulhi` for Barrett & CRT limbs |
| **C11 Core & CRT Reconstruction** | All 5+1 golden tests pass in pure C11 and cross-verify against Python `Fraction` | Fix numerical contract before touching Metal kernels |
| **C11 Core & CRT Reconstruction** | `LIMB16` is the universal exact default with zero reconstruction error vs `EXACT_INT` for $s \in [2, 24]$; with nearest-integer rounding, `FIXED_MOD1_96` ($s \le 10$) and `FIXED_MOD1_128` ($s \le 14$) recover exact CRT integers (and fall back cleanly to `LIMB16` above); sparse-overlap counterexample ($t = 2^{-50}$) has 0 ULP error; `df32` reproduces $\sim 10^{-11}$ floor | Fallback to `LIMB16` outside $P \sum (m_t-1) < 2^W$ |
| **Single-Modulus & Full Ozaki-II GEMM** | Single-modulus $n=4096$ INT8 GEMM $\ge 85\%$ of measured hardware peak | Fix tiling/swizzle/layout before full-pipeline integration |
| **Single-Modulus & Full Ozaki-II GEMM** | Non-GEMM overhead (encode + CRT + RNE pack) $\le 15\%$ at $n=4096$; `fixed_mod1` or `8-bit residual + LIMB16` meets latency budget | Select best CRT tier per $s$ range |
| **General BLAS & Hybrid Solvers** | $n=4096, s=14$ hits $\ge 2.5$ TFLOPS and clear speedup over calibrated Accelerate baseline; Hybrid LU/Cholesky residual matches native FP64 | Re-evaluate optimal $n_b$ & fused Rank-$n_b$ CRT kernel |
| **Complex ZGEMM & Precision Spectrum** | $U[-1, 1)$ & HPL ($\phi=0.5$) reach native FP64 precision at $s \le 16$; ZGEMM passes real/imag & Hermitian checks | Debug scaling/truncation vs arXiv:2504.08009v2 |
