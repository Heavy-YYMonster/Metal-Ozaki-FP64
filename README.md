# Metal-Ozaki-FP64 2.0.0

English · [简体中文](README_zh-CN.md) · [日本語](README_ja.md)

**Double-precision matrix products and linear solves on Apple Silicon.** Use NumPy arrays or the [C11 API](examples/quickstart_c.c). On M5, Metal-Ozaki uses the GPU’s Neural Accelerators for large products and pairs them with CPU factorization and FP64 refinement for dense solves.

[Quickstart](#quickstart) · [Jupyter](#jupyter-notebook) · [Resource profiles](#resource-profiles) · [Benchmarks](#performance-on-m5-pro) · [Architecture](#architecture) · [Cite](#citation) · [Reproduce with paper-v1](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1)

> **[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)**
>
> Huanyu Zhang · [arXiv:2612.18788](https://arxiv.org/abs/2612.18788v1) [cs.AR] · 11 December 2026 · [PDF](https://arxiv.org/pdf/2612.18788) · [LaTeX source](paper/arxiv/main.tex)

**M5 Pro · [paper-v1 benchmarks](#performance-on-m5-pro)**

An 8,192 × 8,192 real matrix product took **308 ms** with Metal-Ozaki and 2.12 s with Apple Accelerate (**6.9×**). A well-conditioned 16,384 × 16,384 complex Cholesky solve with one right-hand side took **362 ms** end to end, a **32.4×** speedup over Accelerate.

![Paper figure 1. M5 Pro real matrix products and single-RHS LU and Cholesky solves compared with CPU baselines](docs/figures/fig1_headline.svg)

## What changed in v2.0.0

- **Simpler internals, easier maintenance.** Matrix products and solvers now share more of their implementation while retaining comparable overall performance on the M5 Pro.
- **Less setup in Python and Jupyter.** Call `mo.gemm` or `mo.solve_mxp` directly. The rewritten [Quickstart](#quickstart) takes you from installation to checking the residual of a solve in a script or notebook.
- **More predictable resource use on macOS.** We recalibrated [all three profiles](#resource-profiles) so Metal workspace and library-managed CPU threads follow the selected budget more consistently across products and solves.

## Quickstart

Use an Apple Silicon Mac with **macOS 26+** and native **arm64 Python 3.11+**. Already using a notebook? Go to [Jupyter Notebook](#jupyter-notebook).

**With a [release wheel](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/releases)**, run the following in your Python environment from the download directory. The wheel includes the native libraries and shaders.

```sh
python -m pip install ./metal_ozaki_fp64-2.0.0-py3-none-macosx_26_0_arm64.whl
metal-ozaki-doctor
```

**From source**, install Xcode Command Line Tools with a Metal 4 SDK. In the directory containing this README and `pyproject.toml`, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
metal-ozaki-doctor
```

If `python3 --version` shows an older Python, use a newer interpreter for the first command, e.g. `python3.12 -m venv .venv`.

### Python

**You can skip `MetalContext` in v2.** The first call creates a shared context. Later calls in the same Python process or notebook kernel reuse it. The library closes it automatically on normal exit. Here we form a Gram matrix, add a positive diagonal and solve `H @ x = b`.

```python
import numpy as np
import metal_ozaki as mo

n = 1024
A = np.random.default_rng(0).standard_normal((n, n))
b = np.ones(n)

G = mo.gemm(A, A.T)
H = G + n * np.eye(n)
x = mo.solve_mxp(H, b, sym_pos=True)

print(np.linalg.norm(H @ x - b) / np.linalg.norm(b))
```

The printed relative residual should be close to zero. For a general square system, use `mo.solve_mxp(A, b)`. The first call can take longer while Metal compiles shaders.

**Which backend ran?** On M1–M4, automatic matrix multiplication normally uses the CPU. On M5, larger products like this one normally use Metal. To inspect the choice, run the following with the same `A`.

```python
G, info = mo.gemm(A, A.T, return_info=True)
print(info["backend_name"], info["precision_name"])
```

To try the GPU explicitly, use `mo.gemm(A, A.T, backend="metal")`. For complex arrays, use `mo.zgemm(Z, Z, trans_b="H")` to compute `Z @ Z.conj().T`. The [Python example](examples/quickstart.py) also shows how to reuse a right operand.

### Jupyter Notebook

Install once in the current kernel. If you downloaded the wheel, use `%pip install` followed by the path to the `.whl` file. If you opened the notebook in the v2 source directory, use this cell instead.

```ipython
%pip install .
```

Restart the kernel after installation or upgrade. Run the [Python example above](#python) in a cell. Subsequent cells can call `mo.gemm` and `mo.solve_mxp` directly.

**Give a solve its own resource budget.** Call `fast.solve_mxp` inside the block. A plain `mo.solve_mxp` call still uses the shared profile, even inside `with`. Put repeated solves in the same block to reuse the temporary context.

```python
with mo.MetalContext(profile="performance") as fast:
    x = fast.solve_mxp(H, b, sym_pos=True)

print(mo.default_context().profile)
```

Exiting the block closes `fast`. The shared context stays open and prints `balanced` with the default settings. A temporary context has its own workspace, so both can occupy memory at once.

## Resource profiles

Start with **`balanced`**. Choose `background` while using other apps, or `performance` when the calculation has the Mac to itself. Profiles adjust resource budgets. They do not select precision or force the GPU.

| Profile | Typical use | M2 workers | M5 Pro workers | Metal workspace budget |
|---|---|---:|---:|---|
| `balanced` (default) | Everyday work | 4 | 14 | 50% |
| `background` | A long job alongside other apps | 2 | 9 | 30% |
| `performance` | A dedicated run | 4 | 18 | Algorithm-specific |

Worker counts are per library-managed team on the two tested Macs. Percentages apply to Metal’s recommended working set on paths that budget workspace. **Each context plans independently.** Concurrent contexts can add up. These settings do not cap total process memory or GPU utilization.

For example, on the 64 GiB M5 Pro, Metal recommended a 51.84 GiB working set. That gives `balanced` a planning limit of **25.92 GiB** and `background` **15.55 GiB** before tighter algorithm limits. Your own Mac reports its recommendation through `ctx.memory_limits`.

**Scripts and C programs** inherit the profile set at launch.

```sh
OZAKI_RESOURCE_PROFILE=background python simulation.py
```

**In a notebook**, `mo.set_default_profile("background")` changes the shared context for subsequent calls. Use `mo.set_default_profile(None)` to follow the environment again. A change closes the old context and invalidates operands prepared on it.

### Check and release GPU workspace

Run this after the Python example. The explicit Metal call makes the workspace visible even on Macs where automatic selection would use the CPU.

```python
ctx = mo.default_context()
print(ctx.device_name, ctx.profile)
print(ctx.memory_limits["recommended_working_set_bytes"] / 2**30, "GiB")

G, info = mo.gemm(A, A.T, backend="metal", return_info=True)
p = info["profile"]
print(p["workspace_bytes"] / 2**20, "MiB requested")
print(p["workspace_reserved_bytes"] / 2**20, "MiB reserved")
```

The first number is the device recommendation. The next two describe this product’s requested workspace and reusable buffer capacity at the time of reporting. They exclude your NumPy arrays. macOS may reclaim physical memory later.

| When you want to… | Use |
|---|---|
| Free idle buffers and keep compiled shaders for later cells | `mo.trim_workspace()` |
| Close the shared context and recreate it on the next call | `mo.close_default_context()` |
| Release a temporary context’s idle scratch before leaving its block | `fast.trim_workspace()` inside `with` |

<details>
<summary>Thread limits, memory and concurrent calls</summary>

- Calls on one Python context run serially. Separate contexts can run concurrently. Each context sets the budget for its Metal operations and library-managed CPU teams, including solver panels. Context-free calls such as `lu_solve` and `cholesky_solve` use the process profile.
- Set `OZAKI_CPU_MAX_THREADS` before launch to lower the worker limit. Where thread controls are available, OpenBLAS uses the process budget at first load and respects lower limits. Temporary contexts leave that shared pool alone. Accelerate manages its own threads.
- On a macOS memory-pressure warning, `balanced` and `background` try to release idle workspace. At critical pressure all three profiles do so.
- Your arrays, prepared operands, CPU scratch, cached buffers and driver allocations also consume memory. Trimming does not free arrays you still hold. If memory is tight, reuse one context and trim it before opening another.

</details>

## Operations

| Task | Python API |
|---|---|
| Real or complex product | `mo.gemm(A, B)` (alias `dgemm`) or `mo.zgemm(Z, W)` |
| Batch of real products | `mo.gemm_batched(A_batch, B_batch)` |
| Large real or complex product | `mo.gemm_fastmm(A, B)` chooses a plan for the shape and workspace |
| Solve with a vector or matrix of right-hand sides | `mo.solve_mxp(A, b)` for adaptive mixed precision, `mo.solve(A, b)` for Ozaki iterative refinement |
| Reuse a factorization | `lu_factor` + `lu_solve` or `cholesky` + `cholesky_solve`. Check `info` first. LU pivots are zero-based sequential swaps. |

Use `sym_pos=True` only for symmetric or Hermitian positive definite matrices. The solver reads the lower triangle. For diagnostics, `x, info = mo.solve_mxp(A, b, return_info=True)` reports `stage_used` and `final_hpl_err`, a scaled backward error.

## Performance on M5 Pro

The table shows [five-round medians](results/m5_pro_v1_release_remeasure.md) for **`paper-v1`** on a 64 GiB M5 Pro using `performance`. For reproduction, use the [frozen snapshot](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1) with its matching headers, shaders and scripts.

| Workload | Order | Time | Effective TFLOP/s | vs. Accelerate |
|---|---:|---:|---:|---:|
| Real GEMM (`s=16`) | 8,192 | 307.58 ms | **3.575** | **6.90×** |
| Real GEMM (`s=14`, HPL) | 8,192 | 270.51 ms | 4.065 | 7.84× |
| Complex GEMM (2M, `s=18`) | 8,192 | 709.79 ms | **6.196** | — |
| Real LU | 16,384 | 320.80 ms | **9.140** | 19.72× |
| Real Cholesky | 16,384 | 135.00 ms | **10.859** | 22.89× |
| Complex LU | 16,384 | 859.77 ms | **13.641** | 26.87× |
| Complex Cholesky | 16,384 | 362.44 ms | **16.179** | 32.37× |

The real solve baseline uses a blocked factorization built on Accelerate DGEMM (`nb=512`). Complex solves use Accelerate LAPACK. The complex product measurement has no matched Accelerate baseline.

All four solves used well-conditioned systems with one right-hand side and finished in Stage 1. Throughput counts one factorization over the entire solve time, including FP64 refinement. **The default `balanced` profile retained 90–95% of that throughput** in the same study.

- **FastMM** improved throughput by **13–19%** at orders 12K–16K with identical output bits to standard Ozaki-II at the same precision. The 16K real product (`s=16`) used 13.3 GiB of workspace versus 3.0 GiB for the standard blocked path.
- **16 right-hand sides** took **595 ms** for 16K real LU with refinement in groups of four, down from 1,461 ms when refining one column at a time.
- **Energy efficiency** reached **68.8 GFLOP/J** on 8K real GEMM (`s=16`), 3.4× Accelerate per joule of SoC package energy in a 60-second run.

[Full comparison](results/figures/m5_pro_headline_comparison.svg) · [Accuracy vs. speed](results/figures/m5_pro_pareto_spectrum.svg) · [Solver scaling](results/figures/m5_pro_solver_scaling.svg) · [Energy](results/figures/m5_pro_energy_efficiency.svg)

## Architecture

### One memory pool for CPU and GPU

On the M5 Pro, Metal 4 exposes the matrix units inside the GPU. These run the large INT8 products and 16-bit solver updates. The CPU handles small products, factorization panels and residual checks. Both processors can access the same physical memory. Packing and temporary buffers still count toward memory use.

![Paper figure 2. Dispatch to CPU and GPU on the M5 Pro, with shared unified memory](docs/figures/fig2_architecture.svg)

### How INT8 products yield an FP64 result

Ozaki-II scales the inputs and encodes them as remainders for `s` pairwise coprime moduli. Each modulus gives the GPU one INT8 matrix product for real GEMM. Integer shaders use the Chinese remainder theorem (CRT) to reconstruct the quantized product and round it to binary64.

![Paper figure 3. Scaling, residue encoding, modular products and CRT reconstruction, with the FastMM alternative](docs/figures/fig3_ozaki_fastmm.svg)

The measured INT8 rate was 60.38 TOPS. At `s=16`, the standard real product has a throughput bound of **60.38 / 16 ≈ 3.77 TFLOP/s**. The 8K product reaches about **95%** of it. FastMM changes step 3 by replacing eight block products with seven (Winograd) or 54 with 40 (Smirnov on odd moduli). Exact modular arithmetic preserves the remainders.

### How the solver overlaps work and checks the answer

During LU, the GPU updates the next panel first. The CPU can then factor that panel while the GPU updates the rest of the matrix. This overlap is possible because the two tasks work on different columns.

![Paper figure 4. LU lookahead and three precision stages with FP64 residual checks](docs/figures/fig4_solver_pipeline.svg)

`solve_mxp` checks the residual against the original FP64 system. If the input range or backward error calls for more precision, it can move from 16-bit updates to reduced-modulus Ozaki-II and then to the full setting. Stage 3 reports the error it achieved. Inspect `info["final_hpl_err"]` when your application needs a specific tolerance.

[Paper](https://arxiv.org/abs/2612.18788) · [Source for figures 1–4](paper/arxiv/figures)

## Accuracy and backends

On Metal, Ozaki-II splits FP64 inputs into INT8 matrix products and reconstructs a binary64 result. Exact reconstruction applies to the quantized product. Input quantization can change the result relative to the original matrices. CPU backends use native FP64. See the [numerical evaluation criteria](docs/evaluation_contract.md).

<details>
<summary>Precision, solver stages and backend selection</summary>

- `s` counts CRT moduli. Real Metal GEMM defaults to `s=16`. Use `s=14` for HPL throughput comparisons. Complex Metal GEMM defaults to Gaussian 2M at `s=18` and can switch to 4M when real and imaginary scales differ too much.
- Real Metal GEMM and complex 2M round `α Q` once, then add the separately rounded `β C`. Complex 4M rounds the four real products before combining them. Zero `β` skips reading the old output. Active inputs must be finite and the output must not overlap them.
- `solve_mxp` starts with low-precision factors and high-precision refinement, then escalates to reduced and full modulus counts when needed. Stage 1 supports FP16, BF16 and FP32. `prec="fp8"` requests E4M3 through probed Metal 4.1 support. Unsupported devices fall back to FP16. Inspect `return_info=True` to see the actual stage and precision.
- GEMM AUTO normally uses the CPU on M1–M4 and considers workload on Apple10 GPUs. CPU fallback tries LP64 OpenBLAS, dynamically loaded Accelerate, then portable C. On supported CPUs, `backend="sme_neon"` selects SME+NEON for real and complex products. This backend uses guarded 3M/4M for complex products and direct multiplication for small shapes. GPU `algo="2m"` and `"4m"` select separate algorithms.

</details>

## Advanced usage

**Moving from v1?** In v1, ordinary products used `ctx.gemm(A, B)`. Top-level `solve_mxp` and `gemm_fastmm` created a temporary context when you omitted `ctx`. In v2 the top-level calls reuse `mo.default_context()`. Existing `with mo.MetalContext() as ctx` blocks still work when you want explicit control over lifetime or resources.

<details>
<summary>C and existing applications</summary>

The public headers in [csrc/include](csrc/include) document layout, lifetime and return codes. Call `ozaki_metal_dgemm_blas` for real GEMM and `ozaki_metal_zgemm_blas` for complex GEMM. Rebuild v1 callers against the current headers. Legacy profiling functions and experimental modes have been removed. Discard the output if a Metal GEMM returns `-3`. A batch may also be partially updated after an allocation error. Restore the initial output before retrying with nonzero `β`.

Launch the process with the wrapper to intercept supported BLAS calls. Use `--target openblas` for compatible LP64 OpenBLAS configurations. For notebooks, launch the kernel through the wrapper. Environment changes inside a running kernel are too late.

```sh
metal-ozaki-run --dry-run -- python my_script.py
metal-ozaki-run --target accelerate -- python my_script.py
```

</details>

<details>
<summary>Optional MLX support</summary>

Build the native extension in an environment containing its headers. Use `metal_ozaki.mlx_ext.matmul` with binary64 arrays or pairs of uint32 words. Use `mx.eval` to wait for completion. The Python-only primitive has been retired.

```sh
python -m pip install "setuptools>=77.0.3" wheel "mlx>=0.32.5" "nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"
OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"
```

</details>

<details>
<summary>Build and check the native libraries</summary>

Run these commands from the source directory with `uv` installed. The [C11 example](examples/quickstart_c.c) includes the compile and link commands.

```sh
uv sync --frozen --no-install-project
make build
make check
```

</details>

## Algorithm Attribution

This project provides an independent Apple Silicon implementation of the **Ozaki-II Scheme**, originally proposed by Katsuhisa Ozaki, Yuki Uchino, and Toshiyuki Imamura ([IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)).

## Acknowledgments

The author gratefully acknowledges the support of the Google Antigravity Research Access Program.

## Citation

If you use **Metal-Ozaki-FP64** in research or engineering, please cite the preprint and specify the software version you used. Please also cite the original Ozaki-II paper when discussing the underlying algorithm.

The preprint reports measurements from [`paper-v1`](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1). For the current software, cite **Metal-Ozaki-FP64 2.0.0** using [CITATION.cff](CITATION.cff).

### Preprint

Huanyu Zhang. *[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)*. [arXiv:2612.18788v1](https://arxiv.org/abs/2612.18788v1) [cs.AR].

Submitted 11 December 2026 · 16 pages · 7 figures · 2 tables

```bibtex
@misc{zhang2026metalozakifp64,
  author        = {Zhang, Huanyu},
  title         = {Boosting {FP64} Linear Algebra on {Apple Silicon} with {GPU} Neural Accelerators via the {Ozaki-II} Scheme},
  year          = {2026},
  month         = dec,
  howpublished  = {arXiv:2612.18788 [cs.AR]},
  eprint        = {2612.18788},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  doi           = {10.48550/arXiv.2612.18788},
  url           = {https://arxiv.org/abs/2612.18788}
}
```

### Original algorithm

Katsuhisa Ozaki, Yuki Uchino, Toshiyuki Imamura. *[Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique](https://doi.org/10.1177/10943420261467787)*. The International Journal of High Performance Computing Applications, 2026. [arXiv:2504.08009](https://arxiv.org/abs/2504.08009).

```bibtex
@article{ozaki2026ozaki2,
  author  = {Ozaki, Katsuhisa and Uchino, Yuki and Imamura, Toshiyuki},
  title   = {{Ozaki} scheme {II}: A {GEMM}-oriented emulation of floating-point matrix multiplication using an integer modular technique},
  journal = {The International Journal of High Performance Computing Applications},
  year    = {2026},
  doi     = {10.1177/10943420261467787},
  note    = {Online first},
  url     = {https://arxiv.org/abs/2504.08009}
}
```

## License

Copyright © 2026 Huanyu Zhang. The original software implementation in this repository is licensed under the [Apache License, Version 2.0](LICENSE).
