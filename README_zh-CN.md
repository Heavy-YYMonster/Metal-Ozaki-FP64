# Metal-Ozaki-FP64

[English](README.md) | 简体中文 | [日本語](README_ja.md)

**基于 Ozaki-II 方案的 Apple Silicon GPU 高吞吐 IEEE-754 双精度（`FP64`）矩阵乘法（`DGEMM` / `ZGEMM`）与稠密线性求解器（`LU` / `Cholesky`）。**

基于零外部依赖的纯 C11 + Metal 4 核心构建（核心库**零静态链接 `Accelerate.framework`**），`Metal-Ozaki-FP64` 将 M5 代 GPU 的 INT8/16 位神经加速器转化为 **3.57–6.92 TFLOPS** 的 FP64 矩阵乘法与 **9.1–16.2 TFLOPS** 的自适应线性求解器，同时提供逐位精确亚立方 FastMM（`0 bit diffs`）、零代码修改的 NumPy/SciPy BLAS 劫持工具以及可选原生 MLX `Primitive`。

arXiv 预印本（链接待公布） · [论文源码](paper/arxiv/main.tex) · [M5 Pro 基准归档](results/m5_pro_v1_release_remeasure.md) · [评测契约](docs/evaluation_contract.md) · [引用信息](CITATION.cff) · [许可证（Apache-2.0）](LICENSE)

![Metal-Ozaki-FP64 vs. Apple Accelerate on Apple M5 Pro](results/figures/m5_pro_headline_comparison.svg)

> **硬件支持：** 完整 GPU 加速面向 **Apple M5 Pro / M5+**（`Apple10`，配备 Metal 4 神经加速器）。在 **Apple M1–M4**（`Apple7–9`）上，全部 Python/C API 与逐位数值结果完全一致；由于早期 GPU 会将 INT8 矩阵运算降级到 FP32，默认 `AUTO` 调度会将 GEMM 路由至 CPU 回退路径。

---

## 快速开始

**环境要求：** Apple Silicon Mac（macOS）、Xcode Command Line Tools（`clang`）、Python 3.11+（无需 Homebrew）。

### 1. 安装与环境检查

```bash
python -m pip install "git+https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git"
metal-ozaki-doctor
```

### 2. Python 脚本（FP64 矩阵乘法与自适应求解器）

通过 `MetalContext` 使用完整功能（`DGEMM`/`ZGEMM`、无损亚立方 `gemm_fastmm` 与三阶段 `solve_mxp` 求解器）：

```python
import numpy as np
from metal_ozaki import MetalContext

rng = np.random.default_rng(0)
A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
H, b = A.T @ A + 1024 * np.eye(1024), rng.standard_normal(1024)

with MetalContext() as ctx:
    C = ctx.gemm(A, B)                                            # FP64 DGEMM（默认 s=16）
    x, info = ctx.solve_mxp(H, b, sym_pos=True, return_info=True) # 三阶段自适应求解器
    print(f"stage={info['stage_used']}, hpl_err={info['final_hpl_err']:.2e}")
```

更多完整示例：[`examples/quickstart.py`](examples/quickstart.py)（Python）· [`examples/quickstart_c.c`](examples/quickstart_c.c)（C11）。

### 3. 零代码加速现有 NumPy / SciPy

无需改动代码，自动劫持链接 Accelerate 的现有 NumPy/SciPy `DGEMM` 与 `ZGEMM` 调用（`A @ B`、`np.matmul`；求解器与 `gemm_fastmm` 需使用上方 `MetalContext` 接口）：

```bash
metal-ozaki-run --s 16 -- python your_script.py

# 复现基准测试配置（performance 档位）：
metal-ozaki-run --performance --s 16 -- python your_script.py
```

OpenBLAS 劫持与 MLX 集成见[生态集成：零代码 BLAS 劫持与 MLX 扩展](#生态集成零代码-blas-劫持与-mlx-扩展)。

### 4. Jupyter Notebook / 交互式环境

```python
# Cell 1 — 首次安装（装完重启 Kernel）
# %pip install "git+https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git"

import numpy as np
from metal_ozaki import MetalContext

# 跨 Cell 复用一个上下文（默认 balanced 档位可保证浏览器与系统流畅）
ctx = MetalContext()
```

```python
# Cell 2 — 直接计算，无需重复初始化 Metal 着色器
rng = np.random.default_rng(0)
A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
H, b = A.T @ A + 1024 * np.eye(1024), rng.standard_normal(1024)

C = ctx.gemm(A, B)                     # FP64 DGEMM（默认 s=16）
x = ctx.solve_mxp(H, b, sym_pos=True)  # 三阶段求解器（通用 LU 传 sym_pos=False）

# 跑完 16K+ 大求解后可立即释放缓存显存，同时保持 ctx 温热
ctx.trim_workspace()
# 结束实验后调用 ctx.close() 释放上下文
```

```python
# Cell 3 — 临时冲刺满速（performance 档位，普通 Python 脚本用法相同）
# 离开 with 块时自动释放工作区缓存，不与外层 ctx 叠加
with MetalContext(profile="performance") as fast_ctx:
    C_fast = fast_ctx.gemm(A, B)
    x_fast = fast_ctx.solve_mxp(H, b, sym_pos=True)
```

- **复用、内存与进程级设置**：创建 `MetalContext` 会初始化 Metal 着色器管线，请复用同一个上下文（避免在循环内反复新建）。工作区按需懒分配，默认 `balanced` 档位每次调用结束后会自动释放 `>= 1 GiB` 的空闲工作区（仅未关闭的 `performance` 上下文会长期保留大缓存）。如需修改进程级 CPU 线程预算（`OZAKI_RESOURCE_PROFILE`、`OZAKI_CPU_MAX_THREADS`、`OZAKI_SME_SCHEDULER`），请在 Cell 1 首次调用 CPU 后端前设置 `os.environ[...]`（之后修改需重启 Kernel）。
- **在 Jupyter 里零代码劫持 BLAS**：因为 macOS 的 `DYLD_INSERT_LIBRARIES` 仅在进程启动时生效，请从终端用非系统 SIP Python（venv / uv / conda / Homebrew）启动：`metal-ozaki-run --s 16 -- python -m jupyter lab`。

---

## Apple M5 Pro 实测性能

在 Apple M5 Pro（`Apple10`，20 GPU 核心、18 CPU 核心、64 GiB 统一内存 LPDDR5X）上测得：使用 `performance` 资源档位，交流供电、标称热状态（`caffeinate`），5 轮交替随机顺序中位数。完整范围与测试协议归档于 [`results/m5_pro_v1_release_remeasure.md`](results/m5_pro_v1_release_remeasure.md)，论文源码见 [`paper/arxiv/`](paper/arxiv/)。

- **精度工作点**：在 4096 阶 64 点实数精确真值审计中，`s = 16` 在均匀分布输入上达到 `0 ULP`、指数离散度 `φ ≤ 0.5` 时为 `≤ 1 ULP`、`φ = 2` 时为 `≤ 7 ULP`；在 1024 阶 64 点复数精确审计（[`results/m5_pro_phase5_zgemm_ecosystem.md`](results/m5_pro_phase5_zgemm_ecosystem.md)）中，复数 2M `s = 18` 在均匀平衡输入上达到 `0 ULP`。更宽指数跨度的输入可提高 `s`（实数最高 `24` / 复数 2M 最高 `22`）或交由求解器升级处理。

| 负载 | 配置 | 等效 FP64 | 关键指标 / 加速比 |
| --- | --- | ---: | --- |
| **实数 `DGEMM`** | `8192³`, `s=16` (`s=14`) | **`3.57`** (`4.06`) TFLOPS | **95%** INT8 上限 · **`6.9×`** Acc. · **`2.1×`** CPU 上限 |
| **复数 `ZGEMM 2M`** | `8192³`, `s=18` (`s=16`) | **`6.20`** (`6.92`) TFLOPS | **92%** INT8 上限 · **`1.97×`** vs 4M |
| **亚立方 FastMM** | `12K–16K`, `s=16` / `Z2M s=18` | **`3.87` / `6.78`** TFLOPS | **`+13–19%`** 较标准路径（12K 起分块）· **`0 bit diffs`** |
| **CPU `SME+NEON`** | `4096³` / `8192³` FP64 | **`1.46` / `1.29`** TFLOPS | **`2.7×` / `2.5×`** Acc. · **`1.7×` / `1.6×`** OB |
| **实数 `16K` LU** | Stage 1 (`FP16`, 1 RHS) | **`9.14`** TFLOPS | **`20×`** Acc. · **`16×`** OB · **`10.7×`** SME+NEON |
| **实数 `16K` Cholesky** | Stage 1 (`BF16`, 1 RHS) | **`10.86`** TFLOPS | **`23×`** Acc. · **`19×`** OB · **`14.0×`** SME+NEON |
| **复数 `16K` LU / Chol** | Stage 1 (`FP16`, 1 RHS) | **`13.64` / `16.18`** TFLOPS | **`27×` / `32×`** Acc. · **`11.2×` / `16.1×`** SME+NEON |
| **SoC 能效（`8192³`）** | 60 秒, `s=16` (`s=14`) | **`68.8`** (`81.4`) GFLOP/J | `s=16` 下较 Acc. **`3.4×`** SoC 能效 |

缩写说明：`Acc. = Apple Accelerate`，`OB = 18 线程 OpenBLAS（VORTEX）`。四种 `16K` 良态求解器均满足 `η ≤ 4.7e-3`，且默认 `balanced` 档位保留 `90–95%` 的 Stage 1 吞吐。

<details>
<summary><strong>完整基准拆解（4096³、大 s、balanced FastMM、Stage 2/3、多右端项与内存回收）</strong></summary>

#### 补充 GEMM、FastMM、求解器阶段与整机能效

| 负载 | 形状与配置 | 等效 FP64 吞吐 | 关键指标 / 加速比 |
| --- | --- | ---: | --- |
| **实数 `DGEMM`（`4096³`）** | `s=16` / `s=14` | **`3.33`** / **`3.78 TFLOPS`** | 占 `60.38/s` INT8 上限 **88% / 88%**（`6.1× / 6.9×` Acc.） |
| **实数 `DGEMM`（大 `s`）** | `8192³ s=18` / `s=20` / `s=24` | **`3.16` / `2.80` / `2.33 TFLOPS`** | 占 INT8 上限 **94% / 93% / 93%**（`s=20` 为 CPU 上限 `1.68` 的 `1.7×`） |
| **亚立方 FastMM（实数 `s=16`）** | `8192` / `12K` / `16K`（`AUTO`） | **`3.78` / `3.87` / `3.82 TFLOPS`** | 较标准 Ozaki-II（12K 起外层分块）**`1.05×` / `1.15×` / `1.17×`**，`0 bit diffs` |
| **亚立方 FastMM（`s=14` / `Z2M`）** | `16K s=14`（`Winograd`） / `Z2M 12K` / `16K s=18` | **`4.43`** / **`6.78`** / **`6.63 TFLOPS`** | 较外层分块标准 **`1.16×` / `1.19×` / `1.13×`**（`12K s=14`：`4.40`，`1.15×`），`0 diffs` |
| **亚立方 FastMM（`balanced`，`16K`）** | 实数 `s=16` / `Z2M s=18` | **`3.44`** / **`6.23 TFLOPS`** | 较标准路径 **`1.05×` / `1.06×`**，工作区 `13.3` / `11.6 GiB`（`performance` 的 `90%` / `94%`），`0 diffs` |
| **实数 `16K` LU（Stage 2 / 3）** | Stage 2 `s=8` / Stage 3 `s=16` | **`3.82`** / **`2.44 TFLOPS`** | 对照分块 Acc.（`0.46`）、OB（`0.56`）、SME+NEON（`0.85`） |
| **实数 `16K` Cholesky（Stage 2 / 3）** | Stage 2 `s=9` / Stage 3 `s=16` | **`3.60`** / **`2.51 TFLOPS`** | 对照分块 Acc.（`0.47`）、OB（`0.59`）、SME+NEON（`0.78`） |
| **复数 `16K` LU（Stage 2 / 3）** | Stage 2 `s=8` / Stage 3 `s=18` | **`7.00`** / **`3.81 TFLOPS`** | 对照 Acc.（`0.51`）、OB（`0.61`）、SME+NEON（`1.21`） |
| **复数 `16K` Cholesky（Stage 2 / 3）** | Stage 2 `s=8` / Stage 3 `s=18` | **`6.55`** / **`3.71 TFLOPS`** | 对照 Acc.（`0.50`）、OB（`0.59`）、SME+NEON（`1.00`） |
| **整机 SMC 能效（`8192³`）** | 60 秒, `s=16` / `s=14` | **`35.6` / `41.6 GFLOP/J`** | 对应 SoC 封装 **`68.8` / `81.4 GFLOP/J`** |

注：上述基准中的 Stage 2 使用 `s = 8`（实数 Cholesky 为 `s = 9`），而 API 默认值为 `s = 10`；`4096³` / `8192³` DGEMM 的 CPU 对照为 Accelerate `0.55 / 0.52`、18 线程 OpenBLAS `0.87 / 0.82`，复数 4M `8192³ s=16` 为 `3.51 TFLOPS`。

#### 多右端项（16K / 32K）与工作区回收校准（64 GiB M5 Pro）

2 字节驻留求解器以每组 4 个右端项进行精化，组内共享因子与矩阵读取。下表给出发布版复测中包含分解与精化的端到端等效 FP64 吞吐（单位：TFLOPS，仅计分解浮点量，与论文口径一致）；逐列对照组只关闭了 4 右端项分组，其余代码完全相同。

| 求解器 | Stage 1 格式 | 16K, 16 RHS, 逐列 | 16K, 16 RHS, 分组 | 加速比 | 32K, 16 RHS |
| --- | --- | ---: | ---: | ---: | ---: |
| 实数 Cholesky | BF16 | 2.11 TFLOPS | **4.19 TFLOPS** | 1.99× | **7.06 TFLOPS** |
| 实数 LU | FP16 | 2.01 TFLOPS | **4.93 TFLOPS** | 2.46× | **7.97 TFLOPS** |
| 复数 HPD Cholesky | FP16 | 4.18 TFLOPS | **4.94 TFLOPS** | 1.18× | **7.46 TFLOPS** |
| 复数 LU | FP16 | 3.49 TFLOPS | **6.71 TFLOPS** | 1.92× | **9.73 TFLOPS** |

- 全部求解均返回 `info == 0`，缩放后向误差不超过 `9.03e-3`。
- 显式指定 BF16 的实数 LU 只有在设置 `OZAKI_MXP_RESIDENT=bf16`（2 字节驻留因子）时才会分组，加速比为 `2.67×`；默认情况下它保留 4 字节因子，不分组。
- 更早的一次校准覆盖 8K、16K、24K 与 32K 规模及 1、4、5、8、16 右端项的全部 80 组 Stage 1 用例，全部通过，最大缩放后向误差为 `5.68e-4`，调用方输入矩阵 `A` 与 Cholesky 严格上三角均按位保持不变。
- 在 8 组 24K/32K 内存回收探针中，全部 4 项空闲工作区计数器均归零。在 32K 复数 LU 探针中，求解结束后进程 RSS 为 `20.38 GiB`，调用 `trim_workspace()` 后立即降至 `16.37 GiB`，销毁上下文并释放调用方输入后进一步回落至 `0.35 GiB`。

</details>

---

## 核心能力

- **通用 BLAS `DGEMM`、复数 2M `ZGEMM` 与批处理**

  完整支持 `C <- alpha * op(A) * op(B) + beta * C`，提供单次舍入 `alpha`、逐位精确整数 IEEE-754 `beta * C0`（`beta == 0` 时从不读 `C0`）、写前 `NaN`/`Inf` 保护、复数 2M Gaussian-CRT（实虚失衡自动回退 4M）、GPU 微瓦片批处理（`256 × 96³` 提速 **`24×`**）以及面向重复 `A_i @ B` 调用的 `prepare_b` 缓存。

- **逐位精确亚立方 FastMM（`0 bit diffs`）**

  借助有限环 $\mathbb{Z}/m_t\mathbb{Z}$ 上的精确模算术，Strassen–Winograd 与 Smirnov 算法可在 `12K–16K` 阶提速 **13–19%** 且零浮点稳定性损失；在内存上限下（`balanced` / `background` 或 `OZAKI_FASTMM_MEM_CAP_MB`），`AUTO` 会沿逐位一致的阶梯平滑降级。

- **三阶段自适应线性求解器（`LU` / `Cholesky`，最高支持 `32K`）**

  默认采用高速 16 位 GPU 尾更新 + FP64 Krylov 迭代精化（**Stage 1**），遇到宽指数范围或病态系统时自动升级至低模数（**Stage 2**）或全精度 Ozaki-II（**Stage 3**），并按位保留调用方输入 `A` 与 Cholesky 严格上三角。

- **自托管 `3 SME + 15 NEON` CPU BLAS**

  纯公开 API 分级 QoS + 竞争探测调度实现 **`1.46` / `1.29 TFLOPS`** 原生 FP64 `DGEMM`（Apple Accelerate 的 `2.5–2.7×`），零静态 `Accelerate.framework` 链接——既驱动求解器面板分解，也可在 512-bit SVL FP64 SME Mac 上通过 `backend="sme_neon"` 独立调用。详见姊妹研究仓库 [Apple-M5-SME-Research](https://github.com/Heavy-YYMonster/Apple-M5-SME-Research)。

---

## Python 与 C API 概览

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
    # 通用 BLAS DGEMM（单次舍入 RNE(alpha * Q) + 分阶段 IEEE-754 beta * C0）
    C, info = ctx.gemm(
        A, B, alpha=-1.0, beta=1.0, C=B.copy(),
        trans_a=False, trans_b=False, s=16,
        backend="auto", cpu_fallback="auto", return_info=True,
    )

    # 步长三维数组或指针列表批处理 DGEMM
    C_batch = ctx.gemm_batched(A_batch, B_batch, alpha=1.0, beta=0.0, s=14, backend="metal")

    # 复数 2M/4M ZGEMM 与面向重复 A_i @ B 调用的 Prepared-B 预编码缓存
    Z_prod = ctx.zgemm(H, H, s=18)
    b_prep = ctx.prepare_b(B)

    # 逐位精确有限环 FastMM（s=0 -> FP64 默认：实数 16 / 复数 2M 为 18）
    C_fast, fastmm = ctx.gemm_fastmm(A, A, algo="auto", return_info=True)

    # 三阶段自适应实数 / 复数求解器（支持单右端向量或多右端矩阵）
    X, mxp = ctx.solve_mxp(A, B, sym_pos=True, return_info=True)

    # 直接复数求解器与 CPU 面板 / Metal 尾矩阵混合实数 LU & Cholesky
    lu = ctx.zlu_factor(H)
    chol = ctx.zcholesky(H)
    Z, ir = ctx.zsolve(H, B, sym_pos=True, return_info=True)
    lu_res = hybrid_lu_solve(ctx, make_lu_matrix(512), np.ones(512))
    chol_res = hybrid_cholesky_solve(ctx, make_spd_matrix(512), np.ones(512))

    # 释放 Metal 上下文、求解器与 FastMM 的空闲工作区缓冲
    ctx.trim_workspace()
```

### 可运行示例

- **Python（[`examples/quickstart.py`](examples/quickstart.py)）**：完整演示 `ctx.gemm`、`ctx.zgemm`、`ctx.gemm_fastmm`、`ctx.solve_mxp`（Cholesky/LU，单右端与 4 右端）、`MetalContext(profile="balanced")`、`ctx.trim_workspace()` 与 `metal_ozaki.doctor()`：
  ```bash
  python examples/quickstart.py
  # 或基于本地源码构建运行（在常规 python 与 python -O 下均通过）：
  OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -O examples/quickstart.py
  ```
- **C11 + Metal（[`examples/quickstart_c.c`](examples/quickstart_c.c)）**：精简 C11 示例，演示 `ozaki_metal_create()`、`ozaki_metal_dgemm_blas()`（无 Metal 时自动回退纯 C11）、`ozaki_metal_trim_workspace()` 与 `ozaki_metal_destroy()`：
  ```bash
  clang -std=c11 -O3 -I csrc/include examples/quickstart_c.c \
    -L build -lmetal_ozaki -lmetal_ozaki_core -Wl,-rpath,$PWD/build -o build/quickstart_c
  ./build/quickstart_c
  ```

<details>
<summary><strong>详细 API 与实现契约（三阶段求解器、FastMM 阶梯、零拷贝 NoCopy、连续快速路径）</strong></summary>

- **三阶段求解器内部机制（`csrc/include/ozaki_mxp.h`、`ozaki_zmxp.h`、`ozaki_zsolver.h`）**：
  - **Stage 1**：`N >= 2048` 默认采用 2 字节驻留 `FP16`/`BF16` 存储（必要时回退 FP32 存储重试，较小矩阵保留 FP32 存储）执行 16 位尾更新（8192 阶 `31.3 TFLOPS`）+ FP32 面板与对角覆盖层 + CPU 受保护 `STRTRI`/`CTRTRI` + GPU TRSM-as-GEMM 与 GPU `LASWP` + 3M Karatsuba 复数尾更新（实虚失衡自动回退 4M）+ 可选 Metal 4.1 `FP8 E4M3` + FP64 GMRES-IR（LU）与预条件 CG-IR（SPD/HPD Cholesky），默认缩放后向误差目标 $\eta \le 0.01$（$N < 100$ 时放宽至 $1/N$）。
  - **Stage 2（默认 `s = 10`）**：低模数 Ozaki-II 尾更新 + FP64（或低 `s` 下受保护 FP32）面板 + FP64 迭代精化（单右端采用 GMRES/CG Krylov，多右端采用定常迭代精化）。
  - **Stage 3（`s = 16 / 18`）**：FP64 SME+NEON 面板 + GPU `DSYRK`/`ZHERK` + 精确 1 起始 LAPACK `info`。已验证极端缩放（`10^±150`）、交错宽指数、高条件数（`kappa = 10^12`）与奇异/非正定矩阵。
- **FastMM 方案与内存降级阶梯（`csrc/include/ozaki_smirnov.h`）**：
  - 实现 **Strassen–Winograd `<2,2,2;7>`**（免除法，覆盖 $m_0 = 256$ 与全部奇模数）、**纯二进 Smirnov `<3,3,6;40>`**（奇模数精确 $/8 \bmod m_t$，偶模数 $m_0 = 256$ 自动回退 Winograd）与 **两级组合 `Winograd ⊗ Smirnov <6,6,12;280>`**。工作区受限时，`AUTO` 按完整方案 → Winograd 融合（Tier 1）→ 外层分块 Winograd（Tier 2）→ 预算标准路径（Tier 1C）逐级降级。
- **微瓦片批处理与复数 2M（`tgid.z = B * s`）**：
  - 原生 Row/ColMajor + 4 种实数 / 9 种复数转置布局、二维瓦片重排（swizzle）、复数 2M Gaussian-CRT（`4k+1` 模数，默认 `s = 18` / 吞吐档 `s = 15`，`OZ_ZFLAG_IMBALANCED` 触发 4M `s = 16` 回退），批处理在 `256 × {256³, 512³, 1024³}` 上达 `0.89 / 1.57 / 2.18 TFLOPS`（`256 × 96³` 为 `23.8×`）。
- **`solve_mxp` / `zlu_factor` / `zcholesky` / `zsolve`**：
  - `solve_mxp` 根据输入数据类型自动选择实数或复数三阶段求解器，支持一维向量或二维多右端矩阵（保持形状且不改动调用方输入数组）；`sym_pos=True` 时使用下三角作为有效输入；诊断信息返回 `stage_used`、`stage1_prec_used` 与 `final_hpl_err`，精度请求支持 `"auto"`、`"fp16"`、`"bf16"`、`"fp32"` 与 `"fp8"`。
  - `zlu_factor` 返回压缩因子与 0 起始主元索引；`zcholesky` 返回下三角因子并按位保留原始严格上三角；两者均提供 LAPACK `info` 与耗时剖析；`zsolve` 采用 Ozaki-II 迭代精化。
- **统一内存混合求解器（`hybrid_*`、`dgetrf`/`dgetrs`、`chol_mode="gpu_dsyrk"`）**：
  - 当共享数组满足页对齐、跨度 `>= page_size` 且为 `page_size` 整数倍、并不超过 `maxBufferLength` 时启用零拷贝 `NoCopy` 包装（否则使用暂存拷贝）。
  - 结合下三角跳过瓦片 INT8 GEMM（`OZAKI_CHOL_GPU_DSYRK = 2`）、单次 `L21` 编码复用、无需备份缓冲即可按位保留严格上三角的下三角掩码 CRT、Metal GPU `laswp` 行置换、运行时门控的 FP64 `sme_neon` CPU 面板供给器与芯片感知 `trailing_backend="auto"`（Apple10 上 LU `N >= 1536` / Cholesky `N >= 2048`）。归档实测见 [`results/m5_pro_phase5_acceptance.md`](results/m5_pro_phase5_acceptance.md) 与 [`results/m5_pro_phase5_zgemm_ecosystem.md`](results/m5_pro_phase5_zgemm_ecosystem.md)。
- **Prepared-B 与直通 `MTLBuffer` 入口**：
  - `ctx.prepare_b(B)` / `ctx.prepare_b_complex(B)` 为重复 `A_i @ B` 调用缓存 GPU 编码后的 `B_mod` 与 `nu`（`ozaki_metal_prepare_b_{dgemm,zgemm}`）。
  - `ozaki_metal_dgemm_mtl_buffers` 直接在调用方持有的 `MTLStorageModeShared` 缓冲上派发计算。
- **连续 RowMajor 快速路径（`ctx.dgemm_phase3`）**：
  - 直通 `alpha=1, beta=0` 连续 RowMajor 入口，支持全矩阵、串行面板与双缓冲 DGEMM：
    ```python
    from metal_ozaki.metal import MetalContext

    ctx = MetalContext()
    C, stats = ctx.dgemm_phase3(A, B, s=14, scale_backend="gpu")
    ```

</details>

---

## 桌面资源档位、调度与后端

### 芯片调度指南

| 架构 / 芯片 | 硬件能力 | `AUTO` 调度行为 | 说明 |
| --- | --- | --- | --- |
| **Apple M5 Pro / M5+（`Apple10`）** | Metal 4 NAX INT8（`max_safe_k = 65536`），18 核 `3 SME + 15 NEON` CPU BLAS | 将 `2MNK >= 2×512³` 的 GEMM 路由至 Metal GPU；较小规模或非有限输入路由至 CPU | 完整释放 `3.57–6.92 TFLOPS` GEMM 与 `9.1–16.2 TFLOPS` Stage 1 求解器吞吐（`performance` 档位） |
| **Apple M1–M4（`Apple7–9`）** | Metal FP32 降级 MPP（`max_safe_k = 1024`），NEON / LP64 OpenBLAS CPU | `AUTO` GEMM 默认路由至 CPU 回退，除非显式设置 `backend="metal"`、自定义 `auto_min_flops` 或 `OZAKI_BACKEND=metal` | **100% 数值精度（`0 ULP`）、三阶段求解器与 Python API 完全一致** |

### 桌面资源档位（Desktop Resource Profiles）

可在进程启动前设置 `OZAKI_RESOURCE_PROFILE`，对单个上下文传入 `MetalContext(profile=...)`，或使用 `metal-ozaki-run --profile balanced -- python your_script.py`（`--polite` 等价于 `balanced`）。由于 CPU 线程池与 OpenBLAS 为进程级全局资源，若希望同时作用于 CPU 与 Metal，请通过环境变量或 `metal-ozaki-run` 指定档位。

| 档位（Profile） | M2 / M5 Pro CPU 工作线程 | SME 工作线程 QoS（Tier 0 / Tier 1） | Metal 内存与回收策略 |
| --- | ---: | --- | --- |
| `balanced`（默认） | 4 / 14 | User Initiated / Default | 50% Metal 求解器 / FastMM 工作区预算，warning/critical 压力下自动回收，空闲平面 `>= 1 GiB` 即释放 |
| `performance` | 4 / 18 | User Interactive / Default | 完整工作区启发式策略，仅在 critical 压力下自动回收 |
| `background` | 2 / 9 | Utility / Utility | 30% Metal 求解器 / FastMM 工作区预算，warning/critical 压力下自动回收，空闲平面 `>= 256 MiB` 即释放 |

- **线程预算规则**：`performance` 统计最快物理核层级（当最快层级命名为 `Super` 时同时纳入 `Performance` 层级，M5 Pro 为 18 线程、M2 为 4 线程）；`balanced` 在具备 `Super` 与 `Performance` 两级核心的芯片上预留 4 个核心（M5 Pro 为 14 线程）。进程已有的更低线程上限保持生效。
- **桌面响应与大内存回收**：`balanced` 与 `background` 会对大尺寸 BLAS DGEMM 和 FastMM 提交执行有界命令缓冲分片，方便图形驱动穿插响应桌面任务；当 MxP 分解无法装入 Metal 内存预算时，自动尾矩阵后端可切换至 CPU 执行更高阶段求解。匿名 `mmap` `NoCopy` Metal 缓冲平面适用于 2 字节驻留的 Stage 1 求解器（不含 `FP8` 请求）：`performance` 在 `N >= 24576` 时启用，`balanced` 为原始 FP64 输入矩阵 `>= 1 GiB`，`background` 为 2 字节驻留平面占用 `>= 256 MiB`。
- **零空闲线程自旋**：Python 延迟发现 `scipy-openblas32`，仅在 CPU 回退真正触发时才加载 OpenBLAS，纯 Metal 负载下 OpenBLAS 工作线程数为 **0**。

### 环境变量覆盖

| 变量 | 说明 |
| --- | --- |
| `OZAKI_RESOURCE_PROFILE` | `balanced`（默认）、`performance` 或 `background` |
| `OZAKI_CPU_MAX_THREADS` | 统一限制 OpenBLAS、SME/NEON 线程组、GCD 与求解器工作线程上限（优先于档位默认） |
| `OZAKI_BACKEND` | 覆盖 `backend="auto"`（`metal`、`openblas`、`accelerate`、`cpu_neon`、`sme_neon`；复数 ZGEMM 忽略 `sme_neon` 并保留 `auto`） |
| `OZAKI_AUTO_FALLBACK_CPU` | 覆盖 `cpu_fallback="auto"`（`openblas`、`accelerate`、`cpu_neon`、`sme_neon`） |
| `OZAKI_OPENBLAS_DYLIB` | 显式指定 LP64 `libopenblas.dylib` 路径（也接受 `OPENBLAS_DYLIB`） |
| `OPENBLAS_NUM_THREADS` | 仅能进一步降低 OpenBLAS 线程上限（OpenMP 构建的 OpenBLAS 优先读取 `OMP_NUM_THREADS`，最后回退 `GOTO_NUM_THREADS`） |
| `OZAKI_FASTMM_MEM_CAP_MB` | 显式指定 FastMM 逐级省内存降级的工作区上限（MiB） |
| `OZAKI_SME_SCHEDULER` | SME+NEON 簇调度器：`timing`（默认，纯公开 API QoS + 竞争探测）、`tpidr` / `sticky` / `per-tile`（可选读取未公开 macOS `TPIDR_EL0` CPU/簇编号），或 `static` / `static_qos` |

<details>
<summary><strong>后端参数列表、Option A 分层 CPU 回退与安装 LP64 OpenBLAS</strong></summary>

- **后端参数允许取值**：
  - `ctx.gemm()` / `ctx.gemm_batched()`：`backend` 取值 `{"auto", "metal", "openblas", "accelerate", "cpu_neon", "sme_neon"}`；`cpu_fallback` 取值 `{"auto", "openblas", "accelerate", "cpu_neon", "sme_neon"}`（默认 `"auto"`；`"sme_neon"` 仅支持实数且门控至 512-bit SVL FP64 SME 主机）。
  - 实数求解器（`hybrid_lu_*`、`hybrid_cholesky_*`）：`panel_backend` 取值 `{"auto", "openblas", "accelerate", "cpu_neon", "sme_neon"}`（默认 `"auto"`）；`trailing_backend` 取值 `{"auto", "metal", "openblas", "accelerate", "cpu_neon", "sme_neon"}`（默认 `"metal"`）。
  - 复数求解器（`zlu_factor`、`zcholesky`）：`panel_backend` 取值 `{"auto", "sme_neon", "cpu_neon"}`（默认 `"auto"`）；`trailing_backend` 取值 `{"auto", "metal", "sme_neon", "cpu_neon"}`（默认 `"auto"`）。
- **Option A 分层 CPU 回退**（当 `cpu_fallback="auto"` 或 `panel_backend="auto"` 时）：
  1. **LP64 OpenBLAS（`openblas`）**：依次探测 `OZAKI_OPENBLAS_DYLIB` / `OPENBLAS_DYLIB`、Python 的 `scipy-openblas32`（延迟发现、自动注册）或 Homebrew（`/opt/homebrew/opt/openblas/lib/libopenblas.dylib`、`/usr/local/opt/openblas/lib/libopenblas.dylib`）。自动拒绝 ILP64（`openblas64` / `USE64BITINT`）构建，并遵循 CPU 线程上限与既有更低限制。
  2. **Apple Accelerate（`accelerate`）**：通过 `dlopen`/`dlsym` 延迟解析 `$NEWLAPACK` LP64 符号（零静态链接）；行置换使用并行 GCD `laswp` 覆盖单线程 `dlaswp`。
  3. **内置纯 C11 回退（`cpu_neon`）**：当 OpenBLAS 与 Accelerate 均不可用时的零依赖可移植实现。
  4. **可选 FP64 SME/NEON（`sme_neon`）**：运行时门控的 Apple Silicon FP64 SME（512-bit SVL）实数 DGEMM 与求解器面板后端；在具备 SME 的主机上，`panel_backend="auto"` 对实数求解器在 `N >= 1024` 时自动选用 `sme_neon`（`N < 1024` 或非 SME 主机回退 OpenBLAS → Accelerate → C11），对复数求解器解析为 `sme_neon` → `cpu_neon`；也可显式指定（`backend="sme_neon"` / `OZAKI_AUTO_FALLBACK_CPU=sme_neon`）。
- **手动覆盖**：`OZAKI_CPU_MAX_THREADS` 与 `OZAKI_METAL_PANEL_TILED` 优先于档位默认值。
- **为 C/C++ 或独立环境安装 LP64 OpenBLAS**（Python 安装已自动包含 `scipy-openblas32`）：
  ```bash
  # 方式 1：Homebrew（同时推荐给 C 与 Python 用户）
  brew install openblas

  # 方式 2：Python wheel（导入 metal_ozaki 时自动注册）
  pip install scipy-openblas32

  # 方式 3：自定义 LP64 OpenBLAS 路径
  export OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib
  ```
  随时通过 `make doctor` 或 `metal_ozaki.doctor()` 验证检测状态。

</details>

---

## 生态集成：零代码 BLAS 劫持与 MLX 扩展

### BLAS 劫持（`DYLD_INSERT_LIBRARIES` + CLI）

```bash
# 检查 Metal、OpenBLAS、DYLD_INTERPOSE、线程预算与 MLX 状态
metal-ozaki-doctor

# 零代码修改，在 Metal FP64 上运行任意 NumPy / SciPy 脚本
metal-ozaki-run --s 16 -- python my_script.py
```

- **Accelerate 劫持库**（`build/libmetal_ozaki_interpose_accelerate.dylib`，`--target accelerate`）：唯一链接 `Accelerate.framework` 的可选库；通过 `__DATA,__interpose` 覆盖 `$NEWLAPACK`、`$NEWLAPACK$ILP64` 及传统 CBLAS/Fortran `dgemm`/`zgemm`，带 dyld4 递归保护。**在 arm64 macOS `dyld4` 上推荐用于标准 `TWOLEVEL` 二进制**（包括链接 Accelerate 的 macOS NumPy/SciPy）。
- **OpenBLAS 劫持库**（`build/libmetal_ozaki_interpose_openblas.dylib`，`--target openblas`）：零 `Accelerate` 链接。在 arm64 macOS `dyld4` 下标准 `TWOLEVEL` 二进制会忽略 `DYLD_FORCE_FLAT_NAMESPACE=1`，因此该库面向 `-Wl,-flat_namespace` 二进制及 `dlsym(RTLD_DEFAULT, ...)` 查询（经 `RTLD_NEXT`、已加载 dyld 镜像扫描和 LP64 OpenBLAS 回退解析 `cblas_*`/`scipy_*` 符号，解析失败时显式中止）。如需针对特定 OpenBLAS 动态库执行 `TWOLEVEL` 劫持，可使用 `-DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE`（针对 `scipy_openblas32` 附加 `-DOZAKI_OPENBLAS_TWOLEVEL_SCIPY`）编译并链接 `csrc/interpose/ozaki_interpose_openblas.c`。

### 构建原生 MLX 扩展

`extensions/mlx/`（`metal_ozaki.mlx_ext`，`ml-explore/mlx#1905`）提供原生 C++/ObjC++ `OzakiFP64Matmul` `Primitive`（`eval_gpu`、`eval_cpu`、用于 `mx.grad` 的精确 `vjp` 以及零拷贝 `mx.float64` / `mx.uint32[..., 2]` 比特视图），并附带 `mx.custom_function` Python 回退实现。

在仓库根目录使用同一个 Python 环境安装依赖并构建，避免 pip 构建隔离隐藏 `mlx` 与 `nanobind`（设置 `OZAKI_BUILD_MLX=1` 后若无法编译原生扩展则构建直接报错）：

```bash
python -m pip install "setuptools>=68" wheel "mlx>=0.32.5" "nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"
OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"
python -c 'from metal_ozaki import _ozaki_mlx; print(_ozaki_mlx.__file__)'
```

---

## 从源码构建、架构与基准复现

### 本地构建便携 Wheel

```bash
git clone https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git
cd Metal-Ozaki-FP64
python -m pip install build
python -m build --wheel
python -m pip install dist/metal_ozaki_fp64-*.whl
```

可选构建开关：`OZAKI_WHEEL_WITH_MPFR=1`（任意精度 MPFR 真值）、`OZAKI_WHEEL_WITH_OMP=1`（Homebrew `libomp`），以及搭配 `metal-ozaki-fp64[mlx]` 的 `OZAKI_BUILD_MLX=1`。

### 源码构建与完整测试套件

```bash
# 1. 推荐的 Homebrew 依赖（libomp、用于任意精度真值验证的 mpfr+gmp、用于 LP64 CPU BLAS/LAPACK 的 openblas）
brew bundle

# 2. 在 .venv/ 内建立自包含 Python 环境
UV_PROJECT_ENVIRONMENT=.venv uv sync

# 3. 检查工具链，编译全部 C、Metal、ZGEMM、FastMM 与求解器库并运行测试
make doctor
make build
make test
```

- **架构与工具链**：纯 C11 核心（`csrc/`）+ 运行时门控 Darwin arm64 512-bit SVL FP64 SME/NEON 汇编核（`csrc/sme/ozaki_sme_gemm.S`），锁定系统 **Apple Clang** + `GNU Make`（默认使用 `pthread` / Apple GCD，可选 Homebrew `libomp`，核心构建无需 Homebrew `gcc`、`llvm` 或 `cmake`），编译产出 `build/libmetal_ozaki_core.{dylib,a}` 与 `build/libmetal_ozaki.dylib`，**零静态链接 `Accelerate.framework`**。
- **文档与基准归档**：[评测契约](docs/evaluation_contract.md) · [M5 Pro 发布版归档](results/m5_pro_v1_release_remeasure.md) · [M5 Pro 通用 BLAS 与求解器报告](results/m5_pro_phase4_acceptance.md) · [M2 通用 BLAS 与求解器报告](results/m2_phase4_acceptance.md) · [M2 连续快速路径报告](results/m2_phase3_acceptance.md) · [8192³ 精度审计记录](results/m2_8192_s16_accuracy.json)。

<details>
<summary><strong>复现验收、精度谱与微基准测试套件</strong></summary>

源码仓库在 `tools/bench/` 下提供验收、精度谱、绘图与参考脚本（`run_phase5` 与 `plot_phase5` 扫描 `s=12..24` 帕累托前沿、求解器扩展曲线与双域能效）。`make test-py-core` 运行不包含归档标记用例的核心 Python 测试。

```bash
# 快速通用 BLAS 与求解器烟测验收
make phase4-acceptance QUICK=1

# 完整通用 BLAS 与求解器验收（空闲 GPU、交流供电、标称热状态）
make bench-phase0-metal
make phase4-acceptance

# 快速精度谱（s=12..24）与求解器扩展性烟测
OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -m run_phase5 --quick --out-dir results/spectrum_quick

# 精度谱与硬件微基准测试
make phase1-spectrum
make bench-phase0

# 连续快速路径烟测或完整验收
make phase3-acceptance QUICK=1
make phase3-acceptance
```

</details>

---

## 算法归属

本项目提供了面向 Apple Silicon 的 **Ozaki-II Scheme** 独立实现，原始方案由 Katsuhisa Ozaki、Yuki Uchino 与 Toshiyuki Imamura 提出（[IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)）。

## 致谢

作者诚挚感谢 Google Antigravity Research Access Program 的支持。

## 引用（Citation）

如果 **Metal-Ozaki-FP64** 对您的科研或工程工作有所帮助，请引用本软件发布版本及配套技术预印本（[CITATION.cff](CITATION.cff) · arXiv 预印本，链接待公布），并酌情同时引用原始 Ozaki-II Scheme 论文：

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

## 许可证（License）

Copyright © 2026 Huanyu Zhang。本仓库原创软件实现基于 [Apache License, Version 2.0](LICENSE) 开源。
