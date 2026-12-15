# Metal-Ozaki-FP64 2.0.0

[English](README.md) · 简体中文 · [日本語](README_ja.md)

**在 Apple Silicon 上计算双精度矩阵乘积、求解稠密线性方程组。** 直接传入 NumPy 数组，也可以用 [C11 接口](examples/quickstart_c.c)。在 M5 上，大规模矩阵乘法用到 GPU 内的神经加速器。求解线性方程组时，CPU 负责分解面板和 FP64 迭代精化，GPU 负责大块矩阵更新。

[快速上手](#快速上手) · [Jupyter](#jupyter-notebook) · [资源档位](#资源档位) · [性能](#m5-pro-性能) · [架构设计](#架构设计) · [引用](#引用citation) · [用 paper-v1 复现](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1)

> **[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)**
>
> Huanyu Zhang · [arXiv:2612.18788](https://arxiv.org/abs/2612.18788v1) [cs.AR] · 2026 年 12 月 11 日 · [PDF](https://arxiv.org/pdf/2612.18788) · [LaTeX 源码](paper/arxiv/main.tex)

**M5 Pro · [paper-v1 性能实测](#m5-pro-性能)**

两个 8,192 阶实矩阵相乘，Apple Accelerate 用时 2.12 秒，Metal-Ozaki 用时 **308 毫秒（6.9 倍加速）**。对 16,384 阶、单右端的良态复数正定系统，Cholesky 求解全程用时 **362 毫秒**，相对 Accelerate 加速 **32.4 倍**。

![论文图 1。M5 Pro 上实数矩阵乘法、单右端 LU 和 Cholesky 求解与 CPU 基线的对比](docs/figures/fig1_headline.svg)

## v2.0.0 更新

- **精简代码结构，提高可维护性。** 矩阵乘法和求解器共用更多底层实现，在 M5 Pro 上保持了与论文版相当的整体性能。
- **简化 Python 和 Jupyter Notebook 的用法，重写[快速上手](#快速上手)。** 直接调用 `mo.gemm` 和 `mo.solve_mxp` 就能复用上下文。示例从安装讲到求解和残差检查。
- **重新校准 macOS 上的[三档资源预设](#资源档位)。** 矩阵乘法与求解器现在更一致地按所选档位规划 Metal 工作区、分配库自行管理的 CPU 线程。

## 快速上手

需要 Apple Silicon Mac、**macOS 26 或更高版本**和**原生 arm64 Python 3.11 或更高版本**。已经在用 Notebook？可以直接看 [Jupyter Notebook](#jupyter-notebook)。

**使用[预编译 Wheel](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/releases)** 时，请激活自己的 Python 环境，在下载目录运行以下命令。安装包已包含原生库和着色器。

```sh
python -m pip install ./metal_ozaki_fp64-2.0.0-py3-none-macosx_26_0_arm64.whl
metal-ozaki-doctor
```

**从源码安装**时，请先安装带 Metal 4 SDK 的 Xcode 命令行工具，然后在包含本文件和 `pyproject.toml` 的目录运行以下命令。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
metal-ozaki-doctor
```

可先用 `python3 --version` 查看版本。如果低于 3.11，请用已安装的新版 Python 创建虚拟环境，例如 `python3.12 -m venv .venv`。

### Python

**v2 不需要手动创建 `MetalContext`。** 首次调用时，库会创建默认上下文。同一 Python 进程或 Notebook 内核中的后续调用会复用它，进程正常退出时会自动关闭。下面先计算格拉姆矩阵，再给对角线加上正数，使矩阵正定，最后求解 `H @ x = b`。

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

输出的相对残差应接近零。对于一般方阵，直接用 `mo.solve_mxp(A, b)`。首次调用可能要等 Metal 编译着色器。

**刚才用的是 CPU 还是 GPU？** 在 M1–M4 上，矩阵乘法通常自动选择 CPU。在 M5 上，上例这样规模的乘法通常会走 Metal。用同一个 `A` 运行下面的代码，就能看到实际后端和精度路径。

```python
G, info = mo.gemm(A, A.T, return_info=True)
print(info["backend_name"], info["precision_name"])
```

想直接试用 GPU，可以调用 `mo.gemm(A, A.T, backend="metal")`。对于复数矩阵，`mo.zgemm(Z, Z, trans_b="H")` 计算的是 `Z @ Z.conj().T`。[完整 Python 示例](examples/quickstart.py) 还展示了如何复用右侧矩阵。

### Jupyter Notebook

只需在当前内核中安装一次。如果已下载 Wheel，在单元格里输入 `%pip install`，后面加上 `.whl` 文件路径。如果在 v2 源码目录中打开 Notebook，则直接运行下面的单元格。

```ipython
%pip install .
```

安装或升级后重启内核，在新单元格中运行[上面的 Python 示例](#python)。之后的单元格都可以直接调用 `mo.gemm` 和 `mo.solve_mxp`。

**只给这次求解增加资源预算。** 在下面的 `with` 块中用 `fast.solve_mxp`。即使在块内，直接调用 `mo.solve_mxp` 也仍然使用共享档位。连续求解时，把循环放在同一个块内即可复用临时上下文。

```python
with mo.MetalContext(profile="performance") as fast:
    x = fast.solve_mxp(H, b, sym_pos=True)

print(mo.default_context().profile)
```

退出 `with` 后，`fast` 会关闭，共享上下文继续保留。默认设置下这里会打印 `balanced`。临时上下文有自己的工作区，两份工作区可能同时占用内存。

## 资源档位

日常使用建议保留默认的 **`balanced`**。一边计算一边用其他应用时选 `background`，把 Mac 留给计算任务时选 `performance`。档位控制资源预算，不改变目标精度，也不会强制使用 GPU。

| 档位 | 适用场景 | M2 线程数 | M5 Pro 线程数 | Metal 工作区预算 |
|---|---|---:|---:|---|
| `balanced`（默认） | 日常工作 | 4 | 14 | 50% |
| `background` | 边工作边跑长任务 | 2 | 9 | 30% |
| `performance` | 独占计算 | 4 | 18 | 由算法决定 |

线程数为两台测试机上库自行管理的每组工作线程的预算。百分比以 Metal 建议工作集为基数，适用于按预算规划工作区的计算。**每个上下文独立规划**，并发时资源占用可能叠加。档位不限制整个进程的内存总量或 GPU 使用率。

例如，在测试用的 64 GiB M5 Pro 上，Metal 建议工作集为 51.84 GiB。按此计算，`balanced` 的规划上限为 **25.92 GiB**，`background` 为 **15.55 GiB**。算法自身的上限可能更低。在自己的 Mac 上可用 `ctx.memory_limits` 查看建议值。

**Python 脚本和 C 程序**可以在启动时指定档位。

```sh
OZAKI_RESOURCE_PROFILE=background python simulation.py
```

**在 Notebook 中**，可用 `mo.set_default_profile("background")` 修改后续调用的共享档位。`mo.set_default_profile(None)` 恢复为环境变量指定的档位。切换档位会关闭原来的共享上下文，在其中预处理的矩阵也会失效。

### 查看和释放 GPU 工作区

在上面的 Python 示例之后运行。这里显式指定 Metal，方便在默认走 CPU 的 Mac 上也能看到 GPU 工作区用量。

```python
ctx = mo.default_context()
print(ctx.device_name, ctx.profile)
print(ctx.memory_limits["recommended_working_set_bytes"] / 2**30, "GiB")

G, info = mo.gemm(A, A.T, backend="metal", return_info=True)
p = info["profile"]
print(p["workspace_bytes"] / 2**20, "MiB requested")
print(p["workspace_reserved_bytes"] / 2**20, "MiB reserved")
```

第一个数值是设备建议的工作集大小。后两个数值分别是这次乘法申请的工作区峰值和记录时可复用的缓冲区容量，都不含你的 NumPy 数组。释放缓冲区后，macOS 的物理内存统计可能稍后才会下降。

| 你想做什么 | 调用方式 |
|---|---|
| 释放空闲缓冲区，保留已编译的着色器，方便后续单元格复用 | `mo.trim_workspace()` |
| 关闭共享上下文，下次计算时自动重建 | `mo.close_default_context()` |
| 在临时计算结束前主动释放空闲工作区 | 在 `with` 块内调用 `fast.trim_workspace()` |

<details>
<summary>线程上限、内存与并发</summary>

- 同一个 Python 上下文内的调用串行执行，不同上下文可以并发。上下文控制本次 Metal 运算和库自行管理的 CPU 线程组，包括求解器的面板计算。`lu_solve` 和 `cholesky_solve` 等不接收上下文的调用使用进程档位。
- 启动前可用 `OZAKI_CPU_MAX_THREADS` 进一步降低线程上限。若 OpenBLAS 提供线程控制接口，首次加载时按进程预算设限，并保留已有的更低限制。临时上下文不会修改共享线程池。Accelerate 自行管理线程。
- 收到 macOS 内存压力警告时，`balanced` 和 `background` 会尝试回收空闲工作区。压力达到危急级别时，三个档位都会尝试回收。
- 用户数组、预处理矩阵、CPU 临时空间、缓存和驱动分配都会占用内存。清理工作区不会释放仍被引用的数组。内存紧张时尽量复用一个上下文，需要另开上下文时可先清理原来的工作区。

</details>

## 常用操作

| 任务 | Python 接口 |
|---|---|
| 实数或复数矩阵乘法 | `mo.gemm(A, B)`（别名 `dgemm`）或 `mo.zgemm(Z, W)` |
| 实数批量乘法 | `mo.gemm_batched(A_batch, B_batch)` |
| 大型实数或复数矩阵乘法 | `mo.gemm_fastmm(A, B)` 按形状和工作区选择算法 |
| 求解一个或多个右端 | `mo.solve_mxp(A, b)` 使用自适应混合精度，`mo.solve(A, b)` 使用 Ozaki 迭代精化 |
| 复用分解 | `lu_factor` + `lu_solve` 或 `cholesky` + `cholesky_solve`。复用前检查 `info`。LU 主元下标从零开始，按顺序交换行。 |

仅对实对称正定或厄米正定矩阵使用 `sym_pos=True`，此时只读取下三角。需要了解求解过程时，调用 `x, info = mo.solve_mxp(A, b, return_info=True)`，查看实际使用的阶段 `stage_used` 和缩放后的后向误差 `final_hpl_err`。

## M5 Pro 性能

下表是 **`paper-v1`** 在 64 GiB M5 Pro 上使用 `performance` 档位的[五轮测试中位数](results/m5_pro_v1_release_remeasure.md)。复现时，请使用[论文快照](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1)及其配套的头文件、着色器和脚本。

| 任务 | 阶数 | 耗时 | 有效 TFLOP/s | 相对 Accelerate |
|---|---:|---:|---:|---:|
| 实数 GEMM (`s=16`) | 8,192 | 307.58 ms | **3.575** | **6.90×** |
| 实数 GEMM (`s=14`, HPL) | 8,192 | 270.51 ms | 4.065 | 7.84× |
| 复数 GEMM (2M, `s=18`) | 8,192 | 709.79 ms | **6.196** | — |
| 实数 LU | 16,384 | 320.80 ms | **9.140** | 19.72× |
| 实数 Cholesky | 16,384 | 135.00 ms | **10.859** | 22.89× |
| 复数 LU | 16,384 | 859.77 ms | **13.641** | 26.87× |
| 复数 Cholesky | 16,384 | 362.44 ms | **16.179** | 32.37× |

实数求解的对照组基于 Accelerate DGEMM 做分块分解（`nb=512`），复数求解的对照组使用 Accelerate LAPACK。复数矩阵乘法未测同口径的 Accelerate 基线。

四项求解都使用单右端的良态系统，均在第一阶段收敛。有效吞吐量按一次分解的计算量除以包含 FP64 精化在内的完整求解时间计算。同一组实验中，**默认 `balanced` 档保留了约 90–95% 的求解吞吐量**。

- **FastMM** 在 12K–16K 阶的测试中提高了 **13–19%** 的吞吐量，输出与相同精度设置的标准 Ozaki-II 逐位一致。加速需要更多工作区。以 16K 阶实数乘法（`s=16`）为例，FastMM 用了 13.3 GiB，标准分块路径用了 3.0 GiB。
- **一次求解 16 个右端**时，16K 阶实数 LU 每四列一起精化，全程用时 **595 毫秒**，逐列精化则需 1,461 毫秒。
- **能效**方面，8K 阶实数 GEMM（`s=16`）连续运行 60 秒，按 SoC 封装能耗计算达到 **68.8 GFLOP/J**，为 Accelerate 的 3.4 倍。

[完整对照图](results/figures/m5_pro_headline_comparison.svg) · [精度与速度](results/figures/m5_pro_pareto_spectrum.svg) · [求解器随规模的变化](results/figures/m5_pro_solver_scaling.svg) · [能效](results/figures/m5_pro_energy_efficiency.svg)

## 架构设计

### CPU 和 GPU 如何共享内存、分担计算

在 M5 Pro 上，Metal 4 可以调用 GPU 内部的矩阵运算单元，执行大规模 INT8 乘法和求解器中的 16 位矩阵更新。CPU 负责小矩阵乘法、面板分解和残差检查。两者可以访问同一块物理内存，数据打包和临时缓冲区仍会占用空间。

![论文图 2。M5 Pro 上 CPU、GPU 的任务分配与统一内存架构](docs/figures/fig2_architecture.svg)

### 用 INT8 乘法得到 FP64 结果

Ozaki-II 先缩放输入，再针对 `s` 个两两互素的模数分别计算余数。实数 GEMM 在每个模数下执行一次 INT8 矩阵乘法。整数着色器通过中国剩余定理（CRT）重构量化后的乘积，再舍入为 binary64。

![论文图 3。缩放、余数编码、模乘法和 CRT 重构，以及替换第三步的 FastMM](docs/figures/fig3_ozaki_fastmm.svg)

实测 INT8 吞吐量为 60.38 TOPS。取 `s=16` 时，标准实数乘法的吞吐上限约为 **60.38 / 16 ≈ 3.77 TFLOP/s**。8K 阶乘法达到了该上限的 **95%**。FastMM 改变图中的第三步。Winograd 将 8 次分块乘法减至 7 次，Smirnov 在奇数模数下将 54 次减至 40 次。模运算是精确的，重组后余数不变。

### 让分解与矩阵更新并行，再用原方程验算

LU 分解时，GPU 优先更新下一块面板。随后 CPU 开始分解这块面板，同时 GPU 更新矩阵的剩余部分。两个任务处理不同的列，因此可以并行。

![论文图 4。LU 前瞻调度、三级精度升级和 FP64 残差检查](docs/figures/fig4_solver_pipeline.svg)

`solve_mxp` 使用原始 FP64 方程组检查残差。当输入范围或后向误差要求更高精度时，求解器可以从 16 位更新升级到使用较少模数的 Ozaki-II，再升级到完整精度。第三阶段会报告实际达到的误差。应用有明确容差要求时，请检查 `info["final_hpl_err"]`。

[论文](https://arxiv.org/abs/2612.18788) · [图 1–4 的源文件](paper/arxiv/figures)

## 精度与计算后端

Metal 后端使用 Ozaki-II 算法将 FP64 输入分解为多组 INT8 矩阵乘法，再重建 binary64 结果。精确重构针对量化后的乘积。输入量化可能使结果与原始矩阵的乘积有差异。CPU 后端使用原生 FP64。详见[数值评估标准](docs/evaluation_contract.md)。

<details>
<summary>精度选项、求解阶段与后端选择</summary>

- `s` 表示 CRT 模数个数。实数默认用 `s=16`，复现 HPL 吞吐数据时用 `s=14`。复数 Metal 乘法默认使用高斯 2M（`s=18`），实部和虚部幅度失衡时可切换到 4M。
- Metal 实数 GEMM 和复数 2M 对 `α Q` 舍入一次，再加上独立舍入的 `β C`。复数 4M 先分别舍入四个实数乘积，再组合。当 `β` 为零时不读取原输出。活动元素必须有限，输出不得覆盖活动输入。
- `solve_mxp` 先用低精度因子做高精度迭代精化，必要时先用较少的模数求解，再升级到完整精度。第一阶段支持 FP16、BF16、FP32。显式传入 `prec="fp8"` 可请求 E4M3，运行时探测 Metal 4.1 能力，不支持时回退 FP16。用 `return_info=True` 查看实际阶段和精度。
- M1–M4 上 GEMM 的 AUTO 通常选 CPU，Apple10 GPU 上会考虑工作量。CPU 回退依次尝试 LP64 OpenBLAS、动态加载的 Accelerate、可移植 C 实现。支持时，实复数乘法均可用 `backend="sme_neon"` 指定自研后端。该后端对复数按条件选择 3M 或 4M，极小矩阵直接相乘。GPU 的 `algo="2m"` 和 `"4m"` 单独选择。

</details>

## 进阶用法

**从 v1 迁移。** v1 的普通矩阵乘法需要调用 `ctx.gemm(A, B)`。顶层 `solve_mxp` 和 `gemm_fastmm` 允许省略 `ctx`，但每次都会创建临时上下文。v2 的顶层函数会复用 `mo.default_context()`。如果需要独立设置档位或控制释放时机，仍可使用 `with mo.MetalContext() as ctx`。

<details>
<summary>C 接口与已有程序</summary>

[公共头文件](csrc/include) 说明了布局、生命周期和返回码。实数和复数入口分别为 `ozaki_metal_dgemm_blas` 和 `ozaki_metal_zgemm_blas`。旧版性能分析接口与实验模式已经移除，迁移时请对照当前头文件重新编译。Metal GEMM 返回 `-3` 时应丢弃输出。C 批量接口分配失败时也可能已经写入部分切片。以非零 `β` 重试前，先恢复初始输出。

可通过启动器拦截兼容的 BLAS 调用。使用 LP64 OpenBLAS 时，按链接方式选择 `--target openblas`。Jupyter 需要在内核进程启动之前设置拦截环境。

```sh
metal-ozaki-run --dry-run -- python my_script.py
metal-ozaki-run --target accelerate -- python my_script.py
```

</details>

<details>
<summary>可选的 MLX 支持</summary>

在已安装依赖和头文件的同一环境内构建原生扩展。`metal_ozaki.mlx_ext.matmul` 接受 binary64 数组或成对的 uint32 字。用 `mx.eval` 等待计算结束。旧的纯 Python 算子已移除。

```sh
python -m pip install "setuptools>=77.0.3" wheel "mlx>=0.32.5" "nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"
OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"
```

</details>

<details>
<summary>构建和检查原生库</summary>

安装 `uv` 后，在源码目录运行以下命令。[C11 示例](examples/quickstart_c.c) 中附有编译和链接命令。

```sh
uv sync --frozen --no-install-project
make build
make check
```

</details>

## 算法归属

本项目提供了面向 Apple Silicon 的 **Ozaki-II Scheme** 独立实现，原始方案由 Katsuhisa Ozaki、Yuki Uchino 与 Toshiyuki Imamura 提出（[IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)）。

## 致谢

作者诚挚感谢 Google Antigravity Research Access Program 的支持。

## 引用（Citation）

如果 **Metal-Ozaki-FP64** 对您的科研或工程工作有所帮助，请引用配套预印本，并注明实际使用的软件版本。讨论底层算法时，也请引用 Ozaki 团队的原始论文。

预印本中的实验使用 [`paper-v1`](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1)。如使用当前软件，请按 [CITATION.cff](CITATION.cff) 引用 **Metal-Ozaki-FP64 2.0.0**。

### 本项目预印本

Huanyu Zhang. *[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)*. [arXiv:2612.18788v1](https://arxiv.org/abs/2612.18788v1) [cs.AR].

2026 年 12 月 11 日提交 · 16 页 · 7 幅图 · 2 张表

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

### 原始算法论文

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

## 许可证（License）

Copyright © 2026 Huanyu Zhang。本仓库原创软件实现基于 [Apache License, Version 2.0](LICENSE) 开源。
