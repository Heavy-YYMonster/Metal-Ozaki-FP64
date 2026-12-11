# Metal-Ozaki-FP64

[English](README.md) | [简体中文](README_zh-CN.md) | 日本語

> **翻訳について：** 本日本語版 README は **Gemini 4 Neon** によって翻訳されたものです。表現や細部に差異がある場合は、[英語版 README](README.md) を正本としてご参照ください。

**Ozaki-II スキームにより、Apple Silicon GPU 上で高スループットな IEEE-754 倍精度（`FP64`）行列乗算（`DGEMM` / `ZGEMM`）および密線形方程式ソルバー（`LU` / `Cholesky`）を実現するライブラリです。**

外部依存ゼロの純粋な C11 + Metal 4 コア（コアライブラリは **`Accelerate.framework` への静的リンクなし**）で構築されており、M5 世代 GPU の INT8 / 16-bit Neural Accelerators を **3.57–6.92 TFLOPS** の FP64 行列乗算および **9.1–16.2 TFLOPS** の適応型線形ソルバーへと変換します。ビット完全一致の亜立方 FastMM（`0 bit diffs`）、コード変更不要の NumPy/SciPy BLAS 高速化、およびオプションのネイティブ MLX `Primitive` 拡張も備えています。

arXiv プレプリント（リンク公開予定） · [論文 LaTeX ソース](paper/arxiv/main.tex) · [M5 Pro ベンチマーク記録](results/m5_pro_v1_release_remeasure.md) · [評価規約](docs/evaluation_contract.md) · [引用情報](CITATION.cff) · [ライセンス（Apache-2.0）](LICENSE)

![Metal-Ozaki-FP64 vs. Apple Accelerate on Apple M5 Pro](results/figures/m5_pro_headline_comparison.svg)

> **対応ハードウェア：** フル GPU アクセラレーションは **Apple M5 Pro / M5+（`Apple10`、Metal 4 Neural Accelerators 搭載 macOS）** で動作します。**Apple M1–M4（`Apple7–9`）** でもすべての Python/C API とビット完全一致の数値精度がそのまま動作しますが、M5 以前の GPU では INT8 行列演算が FP32 にフォールバックされるため、既定の `AUTO` ディスパッチでは GEMM を CPU フォールバックへルーティングします。

---

## クイックスタート

**動作要件：** Apple Silicon 搭載 Mac（macOS）、Xcode Command Line Tools（`clang`）、Python 3.11 以上（Homebrew 不要）。

### 1. インストールと環境確認

```bash
python -m pip install "git+https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git"
metal-ozaki-doctor
```

### 2. Python スクリプト（FP64 GEMM & 適応型線形ソルバー）

フル機能（`DGEMM`/`ZGEMM`、ビット完全一致 `gemm_fastmm`、3 段階 `solve_mxp` ソルバー）を使う場合は `MetalContext` を利用します。

```python
import numpy as np
from metal_ozaki import MetalContext

rng = np.random.default_rng(0)
A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
H, b = A.T @ A + 1024 * np.eye(1024), rng.standard_normal(1024)

with MetalContext() as ctx:
    C = ctx.gemm(A, B)                                            # FP64 DGEMM（既定 s=16）
    x, info = ctx.solve_mxp(H, b, sym_pos=True, return_info=True) # 3 段階適応型ソルバー
    print(f"stage={info['stage_used']}, hpl_err={info['final_hpl_err']:.2e}")
```

その他の実行例：[`examples/quickstart.py`](examples/quickstart.py)（Python）· [`examples/quickstart_c.c`](examples/quickstart_c.c)（C11）。

### 3. 既存の NumPy / SciPy をコード変更なしで高速化

Accelerate にリンクされた既存の NumPy / SciPy の `DGEMM` / `ZGEMM` 呼び出し（`A @ B`、`np.matmul`）をコード変更なしでフックします（線形ソルバーと `gemm_fastmm` は上記 `MetalContext` API を使用してください）。

```bash
metal-ozaki-run --s 16 -- python your_script.py

# 論文ベンチマーク設定（performance プロファイル）を再現する場合：
metal-ozaki-run --performance --s 16 -- python your_script.py
```

OpenBLAS 向けインターポーズや MLX 統合の詳細は[エコシステム統合：コード変更不要の BLAS インターポーズと MLX 拡張](#エコシステム統合コード変更不要の-blas-インターポーズと-mlx-拡張)をご参照ください。

### 4. Jupyter Notebook / 対話環境での利用

```python
# Cell 1 — 初回インストール（完了後カーネルを再起動）
# %pip install "git+https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git"

import numpy as np
from metal_ozaki import MetalContext

# セル間で 1 つのコンテキストを再利用（既定の balanced でブラウザ・OS の応答性を維持）
ctx = MetalContext()
```

```python
# Cell 2 — Metal シェーダを再初期化せずに GEMM と求解を実行
rng = np.random.default_rng(0)
A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
H, b = A.T @ A + 1024 * np.eye(1024), rng.standard_normal(1024)

C = ctx.gemm(A, B)                     # FP64 DGEMM（既定 s=16）
x = ctx.solve_mxp(H, b, sym_pos=True)  # 3 段階ソルバー（一般 LU は sym_pos=False）

# 16K+ の大規模求解後にキャッシュ済み GPU バッファを即座に解放（ctx は温まったまま維持）
ctx.trim_workspace()
# ノートブック終了時に ctx.close() を呼び出して解放
```

```python
# Cell 3 — 一時的に最高速で実行（performance プロファイル；通常の Python スクリプトでも同様）
# with ブロック終了時に作業領域キャッシュを自動解放し、外側の ctx と重複占有しません
with MetalContext(profile="performance") as fast_ctx:
    C_fast = fast_ctx.gemm(A, B)
    x_fast = fast_ctx.solve_mxp(H, b, sym_pos=True)
```

- **再利用・メモリ・プロセス全体の設定**：`MetalContext` の作成時には Metal シェーダパイプラインが初期化されるため、ループ内で毎回作り直さず 1 つのコンテキストを再利用してください。作業領域は初回使用時に遅延確保され、既定の `balanced` プロファイルでは各呼び出し後に `>= 1 GiB` のアイドル領域が自動解放されます（大きなキャッシュを保持し続けるのは未クローズの `performance` コンテキストのみです）。プロセス全体の CPU コア予算（`OZAKI_RESOURCE_PROFILE`、`OZAKI_CPU_MAX_THREADS`、`OZAKI_SME_SCHEDULER`）を変更する場合は、Cell 1 で初回 CPU 呼び出し前に `os.environ[...]` を設定してください（以降の変更にはカーネル再起動が必要です）。
- **Jupyter でのコード変更不要 BLAS インターポーズ**：macOS の `DYLD_INSERT_LIBRARIES` はプロセス起動時に読み込まれるため、非 SIP 環境の Python（venv / uv / conda / Homebrew）から `metal-ozaki-run --s 16 -- python -m jupyter lab` で起動してください。

---

## Apple M5 Pro ベンチマーク

Apple M5 Pro（`Apple10`、20 GPU コア、18 CPU コア、64 GiB ユニファイドメモリ LPDDR5X）にて、`performance` リソースプロファイル、AC 電源接続、`nominal` 熱状態（`caffeinate` 有効）、ウォームアップ後 5 ラウンド交互ランダム順実行の中央値を計測しました。最小–最大範囲と測定プロトコルの全記録は [`results/m5_pro_v1_release_remeasure.md`](results/m5_pro_v1_release_remeasure.md)、論文ソース一式は [`paper/arxiv/`](paper/arxiv/) に収録されています。

- **精度動作点**：4096 次・64 点の実数厳密有理数監査において、`s = 16` は一様分布入力で `0 ULP`、指数幅 `φ ≤ 0.5` で `≤ 1 ULP`、`φ = 2` で `≤ 7 ULP` を達成しています。1024 次・64 点の複素厳密監査（[`results/m5_pro_phase5_zgemm_ecosystem.md`](results/m5_pro_phase5_zgemm_ecosystem.md)）では、2M `s = 18` が一様バランス入力で `0 ULP` を達成しています。指数幅がさらに広い入力では `s` を増やす（実数最大 `24` / 複素 2M 最大 `22`）か、ソルバーの段階的エスカレーションを利用できます。

| ワークロード | 設定 | 実効 FP64 | 主な指標・高速化率 |
| --- | --- | ---: | --- |
| **実数 `DGEMM`** | `8192³`, `s=16` (`s=14`) | **`3.57`** (`4.06`) TFLOPS | INT8 上限の **95%** · **`6.9×`** Acc. · **`2.1×`** CPU 上限 |
| **複素 `ZGEMM 2M`** | `8192³`, `s=18` (`s=16`) | **`6.20`** (`6.92`) TFLOPS | INT8 上限の **92%** · **`1.97×`** vs 4M |
| **亜立方 FastMM** | `12K–16K`, `s=16` / `Z2M s=18` | **`3.87` / `6.78`** TFLOPS | **`+13–19%`** 標準経路比（12K 以降ブロック化）· **`0 bit diffs`** |
| **CPU `SME+NEON`** | `4096³` / `8192³` FP64 | **`1.46` / `1.29`** TFLOPS | **`2.7×` / `2.5×`** Acc. · **`1.7×` / `1.6×`** OB |
| **実数 `16K` LU** | Stage 1 (`FP16`, 1 RHS) | **`9.14`** TFLOPS | **`20×`** Acc. · **`16×`** OB · **`10.7×`** SME+NEON |
| **実数 `16K` Cholesky** | Stage 1 (`BF16`, 1 RHS) | **`10.86`** TFLOPS | **`23×`** Acc. · **`19×`** OB · **`14.0×`** SME+NEON |
| **複素 `16K` LU / Chol** | Stage 1 (`FP16`, 1 RHS) | **`13.64` / `16.18`** TFLOPS | **`27×` / `32×`** Acc. · **`11.2×` / `16.1×`** SME+NEON |
| **SoC 電力効率（`8192³`）** | 60 秒, `s=16` (`s=14`) | **`68.8`** (`81.4`) GFLOP/J | `s=16` で Acc. 比 **`3.4×`** の SoC 電力効率 |

略記：`Acc. = Apple Accelerate`、`OB = 18 スレッド OpenBLAS (VORTEX)`。全 4 種の `16K` 良条件ソルバーで `η ≤ 4.7e-3` を達成し、既定の `balanced` プロファイルでも Stage 1 性能の `90–95%` を維持します。

<details>
<summary><strong>詳細ベンチマーク内訳（4096³・高 s・balanced FastMM・Stage 2/3・複数右辺・RSS 解放）</strong></summary>

#### 追加 GEMM・FastMM・ソルバーステージ・システム全体電力効率

| ワークロード | サイズ・設定 | 実効 FP64 性能 | 主な指標・高速化率 |
| --- | --- | ---: | --- |
| **実数 `DGEMM`（`4096³`）** | `s=16` / `s=14` | **`3.33`** / **`3.78 TFLOPS`** | `60.38/s` INT8 上限の **88% / 88%**（Acc. 比 `6.1× / 6.9×`） |
| **実数 `DGEMM`（高 `s`）** | `8192³ s=18` / `s=20` / `s=24` | **`3.16` / `2.80` / `2.33 TFLOPS`** | INT8 上限の **94% / 93% / 93%**（`s=20` は CPU 上限 `1.68` の `1.7×`） |
| **亜立方 FastMM（実数 `s=16`）** | `8192` / `12K` / `16K`（`AUTO`） | **`3.78` / `3.87` / `3.82 TFLOPS`** | 標準 Ozaki-II（12K 以降外層ブロック化）比 **`1.05×` / `1.15×` / `1.17×`**、`0 bit diffs` |
| **亜立方 FastMM（`s=14` / `Z2M`）** | `16K s=14`（`Winograd`） / `Z2M 12K` / `16K s=18` | **`4.43`** / **`6.78`** / **`6.63 TFLOPS`** | 外層ブロック標準比 **`1.16×` / `1.19×` / `1.13×`**（`12K s=14`：`4.40`、`1.15×`）、`0 diffs` |
| **亜立方 FastMM（`balanced`、`16K`）** | 実数 `s=16` / `Z2M s=18` | **`3.44`** / **`6.23 TFLOPS`** | 標準経路比 **`1.05×` / `1.06×`**、作業領域 `13.3` / `11.6 GiB`（`performance` 比 `90%` / `94%`）、`0 diffs` |
| **実数 `16K` LU（Stage 2 / 3）** | Stage 2 `s=8` / Stage 3 `s=16` | **`3.82`** / **`2.44 TFLOPS`** | 対照：ブロック Acc.（`0.46`）、OB（`0.56`）、SME+NEON（`0.85`） |
| **実数 `16K` Cholesky（Stage 2 / 3）** | Stage 2 `s=9` / Stage 3 `s=16` | **`3.60`** / **`2.51 TFLOPS`** | 対照：ブロック Acc.（`0.47`）、OB（`0.59`）、SME+NEON（`0.78`） |
| **複素 `16K` LU（Stage 2 / 3）** | Stage 2 `s=8` / Stage 3 `s=18` | **`7.00`** / **`3.81 TFLOPS`** | 対照：Acc.（`0.51`）、OB（`0.61`）、SME+NEON（`1.21`） |
| **複素 `16K` Cholesky（Stage 2 / 3）** | Stage 2 `s=8` / Stage 3 `s=18` | **`6.55`** / **`3.71 TFLOPS`** | 対照：Acc.（`0.50`）、OB（`0.59`）、SME+NEON（`1.00`） |
| **システム全体 SMC 電力効率（`8192³`）** | 60 秒, `s=16` / `s=14` | **`35.6` / `41.6 GFLOP/J`** | 対応する SoC パッケージ **`68.8` / `81.4 GFLOP/J`** |

注：上記ベンチマークの Stage 2 は `s = 8`（実数 Cholesky は `s = 9`）を使用していますが、API 既定値は `s = 10` です。`4096³` / `8192³` DGEMM の CPU 基準値は Accelerate `0.55 / 0.52`、18T OpenBLAS `0.87 / 0.82`、複素 4M `8192³ s=16` は `3.51 TFLOPS` です。

#### 複数右辺（16K / 32K）およびワークスペース解放キャリブレーション（64 GiB M5 Pro）

2 バイト常駐ソルバーは複数の右辺ベクトル（RHS）を 4 本単位でグループ化して反復改良し、分解因子と行列の読み込みを共有します。下表はリリース再測定における分解＋反復改良のエンドツーエンド実効 FP64 スループット（単位：TFLOPS、論文と同様に分解演算量のみ計上）です。列単位（column by column）の対照群では 4 本グループ化のみを無効化しています。

| ソルバー | Stage 1 形式 | 16K, 16 RHS（列単位） | 16K, 16 RHS（グループ化） | 高速化率 | 32K, 16 RHS |
| --- | --- | ---: | ---: | ---: | ---: |
| 実数 Cholesky | BF16 | 2.11 TFLOPS | **4.19 TFLOPS** | 1.99× | **7.06 TFLOPS** |
| 実数 LU | FP16 | 2.01 TFLOPS | **4.93 TFLOPS** | 2.46× | **7.97 TFLOPS** |
| 複素 HPD Cholesky | FP16 | 4.18 TFLOPS | **4.94 TFLOPS** | 1.18× | **7.46 TFLOPS** |
| 複素 LU | FP16 | 3.49 TFLOPS | **6.71 TFLOPS** | 1.92× | **9.73 TFLOPS** |

- すべての求解で `info == 0`、スケーリング後退誤差は最大 `9.03e-3` でした。
- 明示的 BF16 実数 LU は `OZAKI_MXP_RESIDENT=bf16`（2 バイト常駐因子）指定時のみグループ化を行い、`2.67×` を達成します（既定では 4 バイト因子を保持しグループ化しません）。
- 先行キャリブレーション（8K / 16K / 24K / 32K × 1, 4, 5, 8, 16 RHS の全 80 ケース）でもすべて合格し、最大スケーリング後退誤差は `5.68e-4`、入力行列 `A` および Cholesky の厳密上三角成分はビット単位で保持されました。
- 24K / 32K の 8 本のメモリ解放プローブでは、4 つのアイドル作業領域カウンタがすべてゼロに戻りました。32K 複素 LU プローブでは、プロセス RSS が求解直後の `20.38 GiB` から `trim_workspace()` 直後に `16.37 GiB` へ低下し、コンテキスト破棄と入力解放後に `0.35 GiB` まで戻りました。

</details>

---

## 主な機能

- **汎用 BLAS `DGEMM`・複素 2M `ZGEMM`・バッチ処理**

  単一回丸め `alpha`・ビット完全一致整数 IEEE-754 `beta * C0`（`beta == 0` 時は `C0` を一切参照しない）・書き込み前 `NaN`/`Inf` 保護を備えた完全な `C <- alpha * op(A) * op(B) + beta * C`、複素 2M Gaussian-CRT（実虚不均衡時は 4M へ自動フォールバック）、GPU マイクロタイルバッチ（`256 × 96³` で **`24×`** 高速）、および繰り返し `A_i @ B` 向け `prepare_b` キャッシュを提供します。

- **ビット完全一致の亜立方 FastMM（`0 bit diffs`）**

  有限環 $\mathbb{Z}/m_t\mathbb{Z}$ 上の厳密な剰余演算により、Strassen–Winograd と Smirnov アルゴリズムを数値安定性劣化ゼロで適用し、`12K–16K` 規模で **13–19%** 高速化します。メモリ上限下（`balanced` / `background` または `OZAKI_FASTMM_MEM_CAP_MB`）では、`AUTO` がビット完全一致の階層に沿って滑らかにフォールバックします。

- **3 段階適応型線形ソルバー（`LU` / `Cholesky`、最大 `32K`）**

  高速な 16-bit GPU trailing 更新＋FP64 Krylov 反復改良（**Stage 1**）から開始し、ダイナミックレンジや条件数に応じて少数法（**Stage 2**）またはフル精度 Ozaki-II（**Stage 3**）へ自動エスカレーションします。呼び出し側の入力 `A` と Cholesky の厳密上三角成分はビット単位で保持されます。

- **自社実装 `3 SME + 15 NEON` CPU BLAS**

  公開 API のみの階層 QoS + 競合プローブスケジューリングにより、**`1.46` / `1.29 TFLOPS`** のネイティブ FP64 `DGEMM`（Apple Accelerate 比 `2.5–2.7×`）を `Accelerate.framework` 静的リンクなしで達成します。ソルバーのパネルエンジンとしてはもちろん、512-bit SVL FP64 SME 搭載 Mac では `backend="sme_neon"` で単体利用も可能です。姉妹研究リポジトリ [Apple-M5-SME-Research](https://github.com/Heavy-YYMonster/Apple-M5-SME-Research) もご参照ください。

---

## Python・C API 概要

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
    # 汎用 BLAS DGEMM（単一回丸め RNE(alpha * Q) + 段階的 IEEE-754 beta * C0）
    C, info = ctx.gemm(
        A, B, alpha=-1.0, beta=1.0, C=B.copy(),
        trans_a=False, trans_b=False, s=16,
        backend="auto", cpu_fallback="auto", return_info=True,
    )

    # ストライド 3D 配列またはポインタ配列バッチ DGEMM
    C_batch = ctx.gemm_batched(A_batch, B_batch, alpha=1.0, beta=0.0, s=14, backend="metal")

    # 複素 2M/4M ZGEMM と繰り返し A_i @ B 向け Prepared-B キャッシュ
    Z_prod = ctx.zgemm(H, H, s=18)
    b_prep = ctx.prepare_b(B)

    # 有限環上のビット完全一致 FastMM（s=0 -> FP64 既定：実数 16 / 複素 2M 18）
    C_fast, fastmm = ctx.gemm_fastmm(A, A, algo="auto", return_info=True)

    # 3 段階適応型 実数 / 複素ソルバー（単一ベクトルまたは複数 RHS 行列）
    X, mxp = ctx.solve_mxp(A, B, sym_pos=True, return_info=True)

    # 直接複素ソルバーおよび CPU パネル / Metal trailing ハイブリッド実数 LU & Cholesky
    lu = ctx.zlu_factor(H)
    chol = ctx.zcholesky(H)
    Z, ir = ctx.zsolve(H, B, sym_pos=True, return_info=True)
    lu_res = hybrid_lu_solve(ctx, make_lu_matrix(512), np.ones(512))
    chol_res = hybrid_cholesky_solve(ctx, make_spd_matrix(512), np.ones(512))

    # Metal コンテキスト・ソルバー・FastMM のアイドル作業領域を解放
    ctx.trim_workspace()
```

### 実行可能なサンプル

- **Python（[`examples/quickstart.py`](examples/quickstart.py)）**：`ctx.gemm`、`ctx.zgemm`、`ctx.gemm_fastmm`、`ctx.solve_mxp`（Cholesky/LU、1-RHS & 4-RHS）、`MetalContext(profile="balanced")`、`ctx.trim_workspace()`、`metal_ozaki.doctor()` を一括実行します。
  ```bash
  python examples/quickstart.py
  # ローカルソースビルドから実行する場合（通常 python / python -O 双方で合格）：
  OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -O examples/quickstart.py
  ```
- **C11 + Metal（[`examples/quickstart_c.c`](examples/quickstart_c.c)）**：`ozaki_metal_create()`、`ozaki_metal_dgemm_blas()`（Metal 非対応時は純粋 C11 へフォールバック）、`ozaki_metal_trim_workspace()`、`ozaki_metal_destroy()` を用いる最小 C11 プログラムです。
  ```bash
  clang -std=c11 -O3 -I csrc/include examples/quickstart_c.c \
    -L build -lmetal_ozaki -lmetal_ozaki_core -Wl,-rpath,$PWD/build -o build/quickstart_c
  ./build/quickstart_c
  ```

<details>
<summary><strong>詳細 API・実装仕様（3 段階ソルバー、FastMM 階層、ゼロコピー NoCopy、連続高速経路）</strong></summary>

- **3 段階ソルバーの内部仕様（`csrc/include/ozaki_mxp.h`, `ozaki_zmxp.h`, `ozaki_zsolver.h`）**：
  - **Stage 1**：`N >= 2048` は既定で 2 バイト常駐 `FP16`/`BF16` 格納（必要時は FP32 格納で再試行、小規模行列は FP32 格納）を用いて 16-bit trailing 更新（8192 次 `31.3 TFLOPS`）+ FP32 パネルおよび対角オーバーレイ + CPU 保護付き `STRTRI`/`CTRTRI` + GPU TRSM-as-GEMM & GPU `LASWP` + 3M Karatsuba 複素 trailing（実虚不均衡時は 4M 自動保護）+ オプション Metal 4.1 `FP8 E4M3` + FP64 GMRES-IR（LU）/ 前処理付き CG-IR（SPD/HPD Cholesky）を実行し、既定スケーリング後退誤差 $\eta \le 0.01$（$N < 100$ では $1/N$ に緩和）を目標とします。
  - **Stage 2（既定 `s = 10`）**：少数法 Ozaki-II trailing 更新 + FP64（または低 `s` での保護付き FP32）パネル + FP64 反復改良（単一 RHS は GMRES/CG Krylov、複数 RHS は定常反復改良）。
  - **Stage 3（`s = 16 / 18`）**：FP64 SME+NEON パネル + GPU `DSYRK`/`ZHERK` + 厳密な 1 始まりの LAPACK `info`。極端なスケーリング（`10^±150`）、交互広ダイナミックレンジ、悪条件（`kappa = 10^12`）、特異・非正定値行列で検証済みです。
- **FastMM 方式とメモリ階層（`csrc/include/ozaki_smirnov.h`）**：
  - **Strassen–Winograd `<2,2,2;7>`**（除算不要で $m_0 = 256$ と全奇法に対応）、**純二進 Smirnov `<3,3,6;40>`**（奇法での厳密 $/8 \bmod m_t$、$m_0 = 256$ は自動で Winograd へフォールバック）、および **2 階層 `Winograd ⊗ Smirnov <6,6,12;280>`** を実装。メモリ上限下ではフルプラン → Winograd 融合（Tier 1）→ 外層ブロック化 Winograd（Tier 2）→ 予算制約標準経路（Tier 1C）へと自動移行します。
- **バッチマイクロタイルおよび複素 2M（`tgid.z = B * s`）**：
  - 行/列優先と実数 4 種・複素 9 種の転置エンコード、2D タイルスウィズル、複素 2M Gaussian-CRT（`4k+1` 型の法、既定 `s = 18` / スループット設定 `s = 15`、`OZ_ZFLAG_IMBALANCED` 時は 4M `s = 16` へ自動フォールバック）、および `256 × {256³, 512³, 1024³}` で `0.89 / 1.57 / 2.18 TFLOPS`（`256 × 96³` で `23.8×`）を実現します。
- **`solve_mxp` / `zlu_factor` / `zcholesky` / `zsolve`**：
  - `solve_mxp` は入力 dtype から実数・複素 3 段階ソルバーを自動選択し、1 次元ベクトルまたは 2 次元複数 RHS 行列を受け取ります（形状を保持し入力配列は変更しません）。`sym_pos=True` では下三角を有効入力として扱い、診断情報に `stage_used`、`stage1_prec_used`、`final_hpl_err` を返します。精度指定は `"auto"`、`"fp16"`、`"bf16"`、`"fp32"`、`"fp8"` に対応します。
  - `zlu_factor` はパック済み因子と 0 始まりピボットを返し、`zcholesky` は元の厳密上三角をビット単位で保持したまま下三角因子を返します（いずれも LAPACK `info` とプロファイルを返却）。`zsolve` は Ozaki-II 反復改良を実行します。
- **ユニファイドメモリハイブリッドソルバー（`hybrid_*`, `dgetrf`/`dgetrs`, `chol_mode="gpu_dsyrk"`）**：
  - 共有配列がページ境界整列・スパン `>= page_size` かつ `page_size` の整数倍・`maxBufferLength` 以内を満たす場合にゼロコピー `NoCopy` ラップを使用し、満たさない場合はステージングコピーへ自動フォールバックします。
  - 下三角タイルスキップ INT8 GEMM（`OZAKI_CHOL_GPU_DSYRK = 2`）、単一 `L21` エンコード再利用、バックアップ不要で厳密上三角を保持する下三角マスク CRT、Metal GPU `laswp` 行置換、実行時ゲート付き FP64 `sme_neon` CPU パネル供給、およびチップ対応 `trailing_backend="auto"`（Apple10 で LU `N >= 1536` / Cholesky `N >= 2048`）を組み合わせています。測定記録は [`results/m5_pro_phase5_acceptance.md`](results/m5_pro_phase5_acceptance.md) および [`results/m5_pro_phase5_zgemm_ecosystem.md`](results/m5_pro_phase5_zgemm_ecosystem.md) をご参照ください。
- **Prepared-B と直接 `MTLBuffer` エントリ**：
  - `ctx.prepare_b(B)` / `ctx.prepare_b_complex(B)` は繰り返される `A_i @ B` 呼び出し向けに GPU エンコード済み `B_mod` と `nu` をキャッシュします（`ozaki_metal_prepare_b_{dgemm,zgemm}`）。
  - `ozaki_metal_dgemm_mtl_buffers` は呼び出し側所有の `MTLStorageModeShared` バッファ上で直接ディスパッチします。
- **連続 RowMajor 高速経路（`ctx.dgemm_phase3`）**：
  - `alpha=1, beta=0` 連続 RowMajor 向け直接エントリ（全行列・シリアルパネル・ダブルバッファ DGEMM 対応）：
    ```python
    from metal_ozaki.metal import MetalContext

    ctx = MetalContext()
    C, stats = ctx.dgemm_phase3(A, B, s=14, scale_backend="gpu")
    ```

</details>

---

## デスクトップリソースプロファイル・ディスパッチ・バックエンド

### チップ別ディスパッチ挙動

| アーキテクチャ / チップ | ハードウェア機能 | `AUTO` ディスパッチ挙動 | 備考 |
| --- | --- | --- | --- |
| **Apple M5 Pro / M5+（`Apple10`）** | Metal 4 NAX INT8（`max_safe_k = 65536`）、18 コア `3 SME + 15 NEON` CPU BLAS | `2MNK >= 2×512³` の GEMM を Metal GPU へ、小規模・非有限入力を CPU へ振り分け | `performance` プロファイルで `3.57–6.92 TFLOPS` GEMM および `9.1–16.2 TFLOPS` Stage 1 ソルバー性能を発揮 |
| **Apple M1–M4（`Apple7–9`）** | FP32 フォールバック MPP（`max_safe_k = 1024`）、NEON / LP64 OpenBLAS CPU | `backend="metal"`、`auto_min_flops`、`OZAKI_BACKEND=metal` 未指定時は CPU フォールバックへ振り分け | **数値精度（`0 ULP`）、3 段階ソルバー、Python API は 100% 同一** |

### デスクトップリソースプロファイル

プロセス起動前に `OZAKI_RESOURCE_PROFILE` を設定するか、コンテキスト単位で `MetalContext(profile=...)` を指定するか、`metal-ozaki-run --profile balanced -- python your_script.py`（`--polite` は `balanced` の別名）を使用してください。CPU ワーカースレッドプールと OpenBLAS はプロセス全体で共有されるため、CPU と Metal 双方へ適用する場合は環境変数または `metal-ozaki-run` で指定します。

| プロファイル | M2 / M5 Pro CPU ワーカー数 | SME ワーカー QoS（Tier 0 / Tier 1） | Metal メモリ・解放ポリシー |
| --- | ---: | --- | --- |
| `balanced`（既定） | 4 / 14 | User Initiated / Default | Metal ソルバー / FastMM 作業領域上限 50%、warning/critical 圧力時に自動解放、`>= 1 GiB` のアイドル平面を解放 |
| `performance` | 4 / 18 | User Interactive / Default | フル作業領域ヒューリスティクス、critical 圧力時のみ自動解放 |
| `background` | 2 / 9 | Utility / Utility | Metal ソルバー / FastMM 作業領域上限 30%、warning/critical 圧力時に自動解放、`>= 256 MiB` のアイドル平面を解放 |

- **コア予算ルール**：`performance` は最速物理階層（最速階層名が `Super` の場合は `Performance` 階層も含む）を計上するため M5 Pro で 18、M2 で 4 ワーカーとなります。`balanced` は `Super` と `Performance` の両階層を持つチップで 4 コアをデスクトップ用に温存します（M5 Pro で 14 ワーカー）。プロセス側で既に設定済みのより小さいスレッド上限は維持されます。
- **デスクトップ応答性と解放**：`balanced` と `background` では大規模 BLAS DGEMM と FastMM のコマンドバッファを分割し、他のグラフィックス処理を挟み込めるようにします。MxP 分解が Metal 予算に収まらない場合、自動 trailing バックエンドは CPU 側の上位ステージへフォールバックできます。匿名 `mmap` `NoCopy` Metal 平面は 2 バイト常駐 Stage 1 ソルバー（`FP8` 要求を除く）に適用され、`performance` は `N >= 24576`、`balanced` は元 FP64 入力行列 `>= 1 GiB`、`background` は 2 バイト常駐平面 `>= 256 MiB` で有効になります。
- **アイドルスレッド自旋ゼロ**：Python は `scipy-openblas32` を遅延探索し、CPU フォールバックが実際に必要になるまで OpenBLAS をロードしないため、純粋な Metal ワークロードでは OpenBLAS ワーカースレッド数が **0** に保たれます。

### 環境変数による上書き

| 環境変数 | 動作 |
| --- | --- |
| `OZAKI_RESOURCE_PROFILE` | `balanced`（既定）、`performance`、または `background` |
| `OZAKI_CPU_MAX_THREADS` | OpenBLAS・SME/NEON・GCD・ソルバーワーカー全体の CPU スレッド上限（プロファイル既定値より優先） |
| `OZAKI_BACKEND` | `backend="auto"` を上書き（`metal`, `openblas`, `accelerate`, `cpu_neon`, `sme_neon`；複素 ZGEMM では `sme_neon` を無視し `auto` を維持） |
| `OZAKI_AUTO_FALLBACK_CPU` | `cpu_fallback="auto"` を上書き（`openblas`, `accelerate`, `cpu_neon`, `sme_neon`） |
| `OZAKI_OPENBLAS_DYLIB` | LP64 `libopenblas.dylib` の明示パス（`OPENBLAS_DYLIB` も可） |
| `OPENBLAS_NUM_THREADS` | OpenBLAS 上限をさらに引き下げる場合のみ有効（OpenMP ビルド OpenBLAS は `OMP_NUM_THREADS` を優先、最終フォールバックは `GOTO_NUM_THREADS`） |
| `OZAKI_FASTMM_MEM_CAP_MB` | FastMM 段階的メモリ削減用の明示的な作業領域上限（MiB） |
| `OZAKI_SME_SCHEDULER` | SME+NEON クラスタスケジューラ：`timing`（既定・公開 API QoS + 競合プローブ）、`tpidr` / `sticky` / `per-tile`（非公開 macOS `TPIDR_EL0` CPU/クラスタ番号参照、オプトイン）、または `static` / `static_qos` |

<details>
<summary><strong>バックエンド指定値一覧・Option A 階層 CPU フォールバック・LP64 OpenBLAS の導入</strong></summary>

- **バックエンド引数の許可値**：
  - `ctx.gemm()` / `ctx.gemm_batched()`：`backend` は `{"auto", "metal", "openblas", "accelerate", "cpu_neon", "sme_neon"}`、`cpu_fallback` は `{"auto", "openblas", "accelerate", "cpu_neon", "sme_neon"}`（既定 `"auto"`；`"sme_neon"` は実数専用かつ 512-bit SVL FP64 SME ホストで実行時有効化）。
  - 実数ソルバー（`hybrid_lu_*`, `hybrid_cholesky_*`）：`panel_backend` は `{"auto", "openblas", "accelerate", "cpu_neon", "sme_neon"}`（既定 `"auto"`）、`trailing_backend` は `{"auto", "metal", "openblas", "accelerate", "cpu_neon", "sme_neon"}`（既定 `"metal"`）。
  - 複素ソルバー（`zlu_factor`, `zcholesky`）：`panel_backend` は `{"auto", "sme_neon", "cpu_neon"}`（既定 `"auto"`）、`trailing_backend` は `{"auto", "metal", "sme_neon", "cpu_neon"}`（既定 `"auto"`）。
- **Option A 階層 CPU フォールバック**（`cpu_fallback="auto"` または `panel_backend="auto"` 時）：
  1. **LP64 OpenBLAS（`openblas`）**：`OZAKI_OPENBLAS_DYLIB` / `OPENBLAS_DYLIB`、Python の `scipy-openblas32`（事前インポートなしで自動登録）、または Homebrew（`/opt/homebrew/opt/openblas/lib/libopenblas.dylib`、`/usr/local/opt/openblas/lib/libopenblas.dylib`）から探索します。ILP64（`openblas64` / `USE64BITINT`）ビルドは自動拒否し、CPU スレッド予算と既存のより低い制限を遵守します。
  2. **Apple Accelerate（`accelerate`）**：`dlopen`/`dlsym` により `$NEWLAPACK` LP64 シンボルを遅延解決（静的リンクなし）。ソルバーの行置換では Accelerate のシングルスレッド `dlaswp` を避け、並列 GCD `laswp` で上書きします。
  3. **組み込み純粋 C11 フォールバック（`cpu_neon`）**：OpenBLAS・Accelerate いずれも利用できない場合のゼロ依存ポータブル実装。
  4. **オプション FP64 SME/NEON（`sme_neon`）**：512-bit SVL FP64 SME 対応 Apple Silicon で実行時有効化される実数 DGEMM & ソルバーパネルバックエンド。対応ホストでは `panel_backend="auto"` により実数ソルバーの `N >= 1024`（`N < 1024` や非 SME ホストは OpenBLAS → Accelerate → C11）および全複素ソルバー（`sme_neon` → `cpu_neon`）で自動選択されるほか、`backend="sme_neon"` / `OZAKI_AUTO_FALLBACK_CPU=sme_neon` で明示選択も可能です。
- **手動上書き**：`OZAKI_CPU_MAX_THREADS` と `OZAKI_METAL_PANEL_TILED` はプロファイル既定値より優先されます。
- **C/C++・独立環境向け LP64 OpenBLAS インストール**（Python インストールには `scipy-openblas32` が標準同梱）：
  ```bash
  # 方法 1: Homebrew（C と Python 双方に推奨）
  brew install openblas

  # 方法 2: Python wheel（インポート時に自動登録）
  pip install scipy-openblas32

  # 方法 3: カスタム LP64 OpenBLAS パス指定
  export OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib
  ```
  検出状況はいつでも `make doctor` または `metal_ozaki.doctor()` で確認できます。

</details>

---

## エコシステム統合：コード変更不要の BLAS インターポーズと MLX 拡張

### BLAS インターポーズ（`DYLD_INSERT_LIBRARIES` + CLI）

```bash
# Metal・OpenBLAS・DYLD_INTERPOSE・スレッド予算・MLX 状態を確認
metal-ozaki-doctor

# 既存の NumPy / SciPy スクリプトをコード変更なしで Metal FP64 実行
metal-ozaki-run --s 16 -- python my_script.py
```

- **Accelerate インターポーザ**（`build/libmetal_ozaki_interpose_accelerate.dylib`、`--target accelerate`）：`Accelerate.framework` にリンクする唯一のオプションライブラリ。`__DATA,__interpose` により `$NEWLAPACK`、`$NEWLAPACK$ILP64`、従来の CBLAS/Fortran `dgemm`/`zgemm` を dyld4 再帰ガード付きでフックします。Accelerate リンク版 macOS NumPy/SciPy を含む**標準 `TWOLEVEL` バイナリ（arm64 macOS `dyld4`）に推奨**されます。
- **OpenBLAS インターポーザ**（`build/libmetal_ozaki_interpose_openblas.dylib`、`--target openblas`）：`Accelerate` リンクなし。arm64 macOS `dyld4` では標準 `TWOLEVEL` バイナリが `DYLD_FORCE_FLAT_NAMESPACE=1` を無視するため、`-Wl,-flat_namespace` バイナリおよび `dlsym(RTLD_DEFAULT, ...)` 参照を対象とします（`RTLD_NEXT`・ロード済み dyld イメージ走査・LP64 OpenBLAS フォールバックで各 `cblas_*`/`scipy_*` シンボルを解決し、未解決呼び出しは黙って落とさず明示的に中断）。特定 OpenBLAS dylib に対し `TWOLEVEL` インターポーズが必要な場合は、`csrc/interpose/ozaki_interpose_openblas.c` を `-DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE`（`scipy_openblas32` 向けには `-DOZAKI_OPENBLAS_TWOLEVEL_SCIPY` も追加）付きで対象 dylib にリンクしてビルドしてください。

### ネイティブ MLX 拡張のビルド

`extensions/mlx/`（`metal_ozaki.mlx_ext`、`ml-explore/mlx#1905`）は、ネイティブ C++/ObjC++ の `OzakiFP64Matmul` `Primitive`（`eval_gpu`、`eval_cpu`、`mx.grad` 向け厳密 `vjp`、ゼロコピー `mx.float64` & `mx.uint32[..., 2]` ビットビュー）と `mx.custom_function` Python フォールバックを提供します。

リポジトリルートで単一の Python 環境を使用し、pip のビルド隔離で `mlx` と `nanobind` が隠れないようにビルドします（`OZAKI_BUILD_MLX=1` を指定すると、ネイティブ拡張がコンパイルできない場合に明示的にエラー終了します）。

```bash
python -m pip install "setuptools>=68" wheel "mlx>=0.32.5" "nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"
OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"
python -c 'from metal_ozaki import _ozaki_mlx; print(_ozaki_mlx.__file__)'
```

---

## ソースビルド・アーキテクチャ・ベンチマーク再現

### ポータブル Wheel ビルド

```bash
git clone https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64.git
cd Metal-Ozaki-FP64
python -m pip install build
python -m build --wheel
python -m pip install dist/metal_ozaki_fp64-*.whl
```

オプションビルドフラグ：`OZAKI_WHEEL_WITH_MPFR=1`（任意精度 MPFR 参照実装）、`OZAKI_WHEEL_WITH_OMP=1`（Homebrew `libomp`）、および `metal-ozaki-fp64[mlx]` 向け `OZAKI_BUILD_MLX=1`。

### ソースからのビルドとフルテスト

```bash
# 1. 推奨 Homebrew ライブラリ（libomp、MPFR オラクル用 mpfr+gmp、LP64 CPU BLAS/LAPACK 用 openblas）
brew bundle

# 2. .venv/ に独立した Python 環境を構築
UV_PROJECT_ENVIRONMENT=.venv uv sync

# 3. ツールチェーン確認、全 C・Metal・ZGEMM・FastMM・ソルバー群のビルドおよびテスト実行
make doctor
make build
make test
```

- **アーキテクチャとツールチェーン**：純粋 C11 コア（`csrc/`）+ 実行時ゲート付き Darwin arm64 512-bit SVL FP64 SME/NEON アセンブリ（`csrc/sme/ozaki_sme_gemm.S`）を標準 **Apple Clang** + `GNU Make` でビルドします（既定並列化は `pthread` / Apple GCD、オプションで Homebrew `libomp`；コアビルドに Homebrew `gcc` / `llvm` / `cmake` は不要）。`build/libmetal_ozaki_core.{dylib,a}` と `build/libmetal_ozaki.dylib` は **`Accelerate.framework` への静的リンクゼロ** で生成されます。
- **ドキュメント・ベンチマーク記録**：[評価規約](docs/evaluation_contract.md) · [M5 Pro リリース記録](results/m5_pro_v1_release_remeasure.md) · [M5 Pro 汎用 BLAS・ソルバー報告書](results/m5_pro_phase4_acceptance.md) · [M2 汎用 BLAS・ソルバー報告書](results/m2_phase4_acceptance.md) · [M2 連続高速経路報告書](results/m2_phase3_acceptance.md) · [8192³ 精度監査記録](results/m2_8192_s16_accuracy.json)。

<details>
<summary><strong>受け入れテスト・精度スペクトル・マイクロベンチマークの再現</strong></summary>

ソースチェックアウト内の `tools/bench/` に受け入れテスト・精度スペクトル・作図・参照スクリプトを収録しています（`run_phase5` / `plot_phase5` は `s=12..24` パレートフロンティア、ソルバースケーリング、二系統電力効率を計測）。`make test-py-core` はアーカイブ依存テストを除いた Python コアテストを実行します。

```bash
# 汎用 BLAS・ソルバーのスモーク受け入れテスト
make phase4-acceptance QUICK=1

# 汎用 BLAS・ソルバーのフル受け入れテスト（アイドル GPU、AC 電源、nominal 熱状態）
make bench-phase0-metal
make phase4-acceptance

# 精度スペクトル（s=12..24）＋ソルバースケーリングのスモーク実行
OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -m run_phase5 --quick --out-dir results/spectrum_quick

# 精度スペクトルおよびハードウェアマイクロベンチマーク
make phase1-spectrum
make bench-phase0

# 連続高速経路のスモーク / フル受け入れテスト
make phase3-acceptance QUICK=1
make phase3-acceptance
```

</details>

---

## アルゴリズムの帰属

本プロジェクトは、Katsuhisa Ozaki・Yuki Uchino・Toshiyuki Imamura によって提案された **Ozaki-II Scheme**（[IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)）の Apple Silicon 向け独立実装です。

## 謝辞

著者は Google Antigravity Research Access Program の支援に深く感謝いたします。

## 引用（Citation）

学術研究や開発で **Metal-Ozaki-FP64** をご利用の際は、本ソフトウェアリリースおよび関連プレプリント（[CITATION.cff](CITATION.cff) · arXiv プレプリント公開予定）に加え、必要に応じて原論文（Ozaki-II Scheme）も併せて引用してください。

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

## ライセンス

Copyright © 2026 Huanyu Zhang. 本リポジトリ内のオリジナルソフトウェア実装は [Apache License, Version 2.0](LICENSE) の下で公開されています。
