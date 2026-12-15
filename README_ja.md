# Metal-Ozaki-FP64 2.0.0

[English](README.md) · [简体中文](README_zh-CN.md) · 日本語

**Apple Silicon で倍精度の行列積を計算し、密行列の連立一次方程式を解きます。** NumPy 配列をそのまま渡すか、[C11 API](examples/quickstart_c.c) を利用できます。M5 では GPU 内の Neural Accelerator が大規模な行列積を処理します。連立方程式の求解では、CPU によるパネル分解と FP64 の反復改良を組み合わせます。

[クイックスタート](#クイックスタート) · [Jupyter](#jupyter-notebook) · [リソース設定](#リソース設定) · [性能](#m5-pro-での性能) · [アーキテクチャ](#アーキテクチャ) · [引用](#引用citation) · [paper-v1 で再現](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1)

> **[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)**
>
> Huanyu Zhang · [arXiv:2612.18788](https://arxiv.org/abs/2612.18788v1) [cs.AR] · 2026年12月11日 · [PDF](https://arxiv.org/pdf/2612.18788) · [LaTeX ソース](paper/arxiv/main.tex)

**M5 Pro · [paper-v1 の測定結果](#m5-pro-での性能)**

8,192 次の実行列の積は Apple Accelerate で 2.12 秒、Metal-Ozaki で **308 ミリ秒（6.9 倍）** でした。条件の良い 16,384 次の複素エルミート正定値系を右辺 1 本で解いた場合、コレスキー法による求解全体で **362 ミリ秒**、Accelerate の **32.4 倍**の性能でした。

![論文の図 1。M5 Pro での実行列積、右辺 1 本の LU 法とコレスキー法の CPU との比較](docs/figures/fig1_headline.svg)

## v2.0.0 の主な変更点

- **コードを整理して保守性を向上。** 行列積とソルバーの共通処理をまとめ、M5 Pro では論文版と同等の総合性能を維持しました。
- **Python と Jupyter Notebook での操作を簡素化。** `mo.gemm` と `mo.solve_mxp` を直接呼ぶだけでコンテキストを再利用できます。[クイックスタート](#クイックスタート)を書き直し、インストールから求解後の残差の確認までを紹介しています。
- **macOS の[リソース設定](#リソース設定)を再調整。** 行列積とソルバーの両方で、Metal の作業領域とライブラリが管理する CPU スレッドに、選んだ設定がより一貫して反映されます。

## クイックスタート

Apple Silicon 搭載 Mac、**macOS 26 以降**、**arm64 版 Python 3.11 以降**が必要です。ノートブックをお使いの方は [Jupyter Notebook](#jupyter-notebook) から始められます。

**[ビルド済みの wheel](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/releases) を使う場合**は、使用する Python 環境を有効にして、ダウンロード先のディレクトリで次のコマンドを実行してください。ネイティブライブラリとシェーダーが入っています。

```sh
python -m pip install ./metal_ozaki_fp64-2.0.0-py3-none-macosx_26_0_arm64.whl
metal-ozaki-doctor
```

**ソースからインストールする場合**は、Metal 4 SDK を含む Xcode Command Line Tools を用意し、このファイルと `pyproject.toml` があるディレクトリで実行してください。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
metal-ozaki-doctor
```

`python3 --version` でバージョンを確認できます。3.11 未満なら、新しい Python で仮想環境を作成してください。Python 3.12 をインストール済みなら `python3.12 -m venv .venv` が使えます。

### Python

**v2 では `MetalContext` を自分で作る必要はありません。** 最初の呼び出しで共有コンテキストが作成されます。同じ Python プロセスやカーネルの中で再利用され、正常終了時に自動的に閉じられます。次の例ではグラム行列の対角成分に正の値を加えて正定値行列を作り、`H @ x = b` を解きます。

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

表示される相対残差はゼロに近い値になります。一般の正方行列には `mo.solve_mxp(A, b)` を使います。初回は Metal のシェーダーのコンパイルに時間がかかる場合があります。

**CPU と GPU のどちらで計算したか確認するには？** 行列積の自動選択では、M1–M4 は通常 CPU を使います。M5 では上の例のような大きな積に通常 Metal を使います。同じ `A` を使って、実際のバックエンドと演算精度を確認できます。

```python
G, info = mo.gemm(A, A.T, return_info=True)
print(info["backend_name"], info["precision_name"])
```

明示的に GPU を試すには `mo.gemm(A, A.T, backend="metal")` を使います。複素行列では `mo.zgemm(Z, Z, trans_b="H")` で `Z @ Z.conj().T` を計算できます。[Python の実行例](examples/quickstart.py) では右側の行列を再利用する方法も紹介しています。

### Jupyter Notebook

現在のカーネルの環境に一度だけインストールします。wheel をダウンロード済みなら、セルに `%pip install` と入力し、その後に `.whl` ファイルのパスを指定します。v2 のソースディレクトリでノートブックを開いた場合は、次のセルを実行してください。

```ipython
%pip install .
```

インストールまたは更新後にカーネルを再起動し、[上の Python の例](#python) をセルで実行してください。以降のセルでは `mo.gemm` や `mo.solve_mxp` を直接呼び出せます。

**今回の求解だけに多くのリソースを割り当てる**には、次のように `fast.solve_mxp` を呼び出します。`with` の中でも `mo.solve_mxp` は共有設定を使います。連続して解く場合は、同じブロック内で繰り返すと一時コンテキストを再利用できます。

```python
with mo.MetalContext(profile="performance") as fast:
    x = fast.solve_mxp(H, b, sym_pos=True)

print(mo.default_context().profile)
```

ブロックを抜けると `fast` は閉じられます。共有コンテキストはそのまま残り、既定では `balanced` と表示されます。一時コンテキストには独自の作業領域があり、両方が同時にメモリを使うことがあります。

## リソース設定

普段は既定の **`balanced`** をお勧めします。他のアプリを使いながら長時間計算する場合は `background`、Mac を計算専用にする場合は `performance` が適しています。設定を切り替えても目標精度は変わらず、GPU の使用も強制されません。

| 設定 | 用途 | M2 スレッド数 | M5 Pro スレッド数 | Metal 作業領域の予算 |
|---|---|---:|---:|---|
| `balanced`（既定） | 日常の作業 | 4 | 14 | 50% |
| `background` | 他の作業と並行する長時間の計算 | 2 | 9 | 30% |
| `performance` | 計算専用 | 4 | 18 | アルゴリズムによる |

スレッド数は検証機でライブラリが管理するグループごとの上限です。割合は Metal の推奨ワーキングセットを基準とし、予算を使う処理に適用されます。**各コンテキストは独立に作業領域を計画します。** 並行して使うと使用量が積み重なる場合があります。プロセス全体のメモリや GPU 使用率に上限を設ける機能はありません。

例えば、検証に使った 64 GiB の M5 Pro では Metal の推奨ワーキングセットが 51.84 GiB でした。この場合、計画上の上限は `balanced` で **25.92 GiB**、`background` で **15.55 GiB** です。アルゴリズムによってはさらに小さくなります。お使いの Mac の推奨値は `ctx.memory_limits` で確認できます。

**Python スクリプトと C プログラム**では起動時に設定できます。

```sh
OZAKI_RESOURCE_PROFILE=background python simulation.py
```

**ノートブック**では `mo.set_default_profile("background")` で以降の共有設定を変更できます。`mo.set_default_profile(None)` で環境変数の設定に戻ります。設定を切り替えると古い共有コンテキストは閉じられ、そこで前処理した行列は無効になります。

### GPU の作業領域を確認して解放する

上の Python の例に続けて実行してください。自動選択で CPU が使われる Mac でも GPU の使用量を確認できるよう、ここでは明示的に Metal を指定します。

```python
ctx = mo.default_context()
print(ctx.device_name, ctx.profile)
print(ctx.memory_limits["recommended_working_set_bytes"] / 2**30, "GiB")

G, info = mo.gemm(A, A.T, backend="metal", return_info=True)
p = info["profile"]
print(p["workspace_bytes"] / 2**20, "MiB requested")
print(p["workspace_reserved_bytes"] / 2**20, "MiB reserved")
```

最初の数値はデバイスの推奨値です。続く 2 つの数値はこの行列積が要求した作業領域のピークと、記録時に再利用できるバッファの容量です。NumPy 配列の分は含みません。バッファの解放後、物理メモリの使用量に反映されるまで時間がかかることがあります。

| 目的 | 呼び出し方 |
|---|---|
| シェーダーを残して空きバッファを解放する | `mo.trim_workspace()` |
| 共有コンテキストを閉じて次回の呼び出しで再作成する | `mo.close_default_context()` |
| 一時コンテキストの使用中に空き領域を解放する | `with` の中で `fast.trim_workspace()` |

<details>
<summary>スレッド数、メモリ、並行実行について</summary>

- 同じ Python コンテキストへの呼び出しは順に実行されます。別のコンテキストは並行して利用できます。Metal の処理と、ソルバーのパネル計算を含むライブラリ管理下の CPU スレッド群には、各コンテキストの設定が適用されます。`lu_solve` や `cholesky_solve` などコンテキストを受け取らない関数はプロセスの設定を使います。
- 起動前に `OZAKI_CPU_MAX_THREADS` で上限をさらに下げられます。OpenBLAS のスレッド制御 API が使える場合、最初の読み込み時にプロセスの設定と既存の低い上限を反映します。一時コンテキストは共有プールの設定を変更しません。Accelerate は独自にスレッドを管理します。
- macOS がメモリ不足の警告を出すと、`balanced` と `background` は空き領域の解放を試みます。危険レベルでは 3 つの設定すべてが対象になります。
- 配列、前処理済みの行列、CPU の一時領域、キャッシュ、ドライバーの割り当てもメモリを消費します。作業領域を解放しても参照中の配列は残ります。メモリに余裕がないときはコンテキストを再利用し、別のコンテキストを開く前に空きバッファを解放してください。

</details>

## 主な操作

| 目的 | Python API |
|---|---|
| 実数または複素数の行列積 | `mo.gemm(A, B)`（別名 `dgemm`）または `mo.zgemm(Z, W)` |
| 実行列のバッチ積 | `mo.gemm_batched(A_batch, B_batch)` |
| 大きな実行列または複素行列の積 | `mo.gemm_fastmm(A, B)` が形状と作業領域に応じて方式を選択 |
| 右辺がベクトルまたは行列の連立一次方程式 | 適応型混合精度の `mo.solve_mxp(A, b)`、Ozaki の反復改良を使う `mo.solve(A, b)` |
| 分解の再利用 | `lu_factor` + `lu_solve` または `cholesky` + `cholesky_solve`。先に `info` を確認してください。LU のピボットは 0 始まりで順に行を交換します。 |

`sym_pos=True` は実対称正定値行列とエルミート正定値行列に限って指定します。このとき下三角だけを読みます。`x, info = mo.solve_mxp(A, b, return_info=True)` で実際の段階 `stage_used` とスケーリングした後退誤差 `final_hpl_err` を確認できます。

## M5 Pro での性能

以下は **`paper-v1`** を 64 GiB の M5 Pro で `performance` に設定して測定した[5 回の中央値](results/m5_pro_v1_release_remeasure.md)です。再現には[論文版](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1)のヘッダー、シェーダー、スクリプトを組み合わせてください。

| 処理 | 次数 | 時間 | 実効 TFLOP/s | 対 Accelerate |
|---|---:|---:|---:|---:|
| 実数 GEMM (`s=16`) | 8,192 | 307.58 ms | **3.575** | **6.90×** |
| 実数 GEMM (`s=14`, HPL) | 8,192 | 270.51 ms | 4.065 | 7.84× |
| 複素数 GEMM (2M, `s=18`) | 8,192 | 709.79 ms | **6.196** | — |
| 実数 LU 法 | 16,384 | 320.80 ms | **9.140** | 19.72× |
| 実数コレスキー法 | 16,384 | 135.00 ms | **10.859** | 22.89× |
| 複素数 LU 法 | 16,384 | 859.77 ms | **13.641** | 26.87× |
| 複素数コレスキー法 | 16,384 | 362.44 ms | **16.179** | 32.37× |

求解の比較対象は、実数では Accelerate DGEMM を使うブロック分解（`nb=512`）、複素数では Accelerate LAPACK です。複素行列積では同じ条件の Accelerate の測定値がありません。

4 つの求解はいずれも条件の良い行列と 1 本の右辺を使い、第 1 段階で収束しました。実効性能は、分解 1 回分の演算数を FP64 の反復改良も含めた求解時間で割った値です。同じ実験で、**既定の `balanced` はこの求解性能の約 90–95% を維持**しました。

- **FastMM** では 12K–16K 次で性能が **13–19%** 向上し、同じ精度設定の標準 Ozaki-II と出力がビット単位で一致しました。16K 次の実行列積（`s=16`）では、標準のブロック処理の作業領域が 3.0 GiB だったのに対し、FastMM は 13.3 GiB を使用しました。
- **右辺が 16 本**ある 16K 次の実数 LU 法では、反復改良を 1 列ずつ行うと 1,461 ミリ秒、4 列ずつまとめると **595 ミリ秒**で求解できました。
- **エネルギー効率**は 8K 次の実数 GEMM（`s=16`）を 60 秒間実行したとき、SoC パッケージの消費エネルギーあたり **68.8 GFLOP/J** で、Accelerate の 3.4 倍でした。

[比較の全体図](results/figures/m5_pro_headline_comparison.svg) · [精度と速度](results/figures/m5_pro_pareto_spectrum.svg) · [行列サイズと求解性能](results/figures/m5_pro_solver_scaling.svg) · [エネルギー効率](results/figures/m5_pro_energy_efficiency.svg)

## アーキテクチャ

### CPU と GPU の分担とユニファイドメモリ

M5 Pro では Metal 4 を通じて GPU 内の行列演算器を利用し、大規模な INT8 行列積と 16 ビットの行列更新を実行します。CPU は小さな行列積、パネル分解、残差の確認を担当します。両者は同じ物理メモリにアクセスできますが、データの並べ替えや一時バッファにもメモリが必要です。

![論文の図 2。M5 Pro での CPU と GPU の分担とユニファイドメモリ](docs/figures/fig2_architecture.svg)

### INT8 の行列積から FP64 の結果を得る仕組み

Ozaki-II は入力をスケーリングし、互いに素な `s` 個の法に対する剰余に変換します。実行列積では法ごとに 1 回の INT8 行列積を計算します。整数演算を行うシェーダーが中国剰余定理（CRT）を使って量子化後の積を復元し、binary64 に丸めます。

![論文の図 3。スケーリング、剰余への変換、法ごとの積、CRT による復元と FastMM](docs/figures/fig3_ozaki_fastmm.svg)

実測した INT8 性能は 60.38 TOPS です。`s=16` での標準的な実行列積の上限は **60.38 / 16 ≈ 3.77 TFLOP/s** となり、8K 次ではその約 **95%** に達しました。FastMM は図の第 3 ステップを置き換えます。Winograd は 8 回のブロック積を 7 回に、Smirnov は奇数の法で 54 回を 40 回に減らします。剰余演算は厳密なので、再結合した剰余は変わりません。

### 分解と行列更新の並行実行と解の検証

LU 分解では GPU が次のパネルを優先して更新します。そのパネルを CPU が分解する間に、GPU は残りの行列を更新できます。処理対象の列が重ならないため、並行して実行できます。

![論文の図 4。LU の先読み、3 段階の精度切り替えと FP64 の残差確認](docs/figures/fig4_solver_pipeline.svg)

`solve_mxp` は元の FP64 の方程式を使って残差を確認します。入力の範囲や後退誤差に応じて、16 ビット更新から法の個数を抑えた Ozaki-II、さらに通常の精度設定へと移行します。第 3 段階では実際に得られた誤差を報告します。許容誤差が決まっている場合は `info["final_hpl_err"]` を確認してください。

[論文](https://arxiv.org/abs/2612.18788) · [図 1–4 のソース](paper/arxiv/figures)

## 精度とバックエンド

Metal では Ozaki-II によって FP64 入力を複数の INT8 行列積に分解し、結果を binary64 に復元します。厳密に復元する対象は量子化後の積です。入力の量子化により、元の行列の積とは差が生じることがあります。CPU ではネイティブの FP64 演算を使います。[数値精度の評価基準](docs/evaluation_contract.md)をご覧ください。

<details>
<summary>精度の指定、求解の段階、バックエンドの選択</summary>

- `s` は CRT の法の個数です。実行列では精度を重視する場合に `s=16`、HPL のスループット測定には `s=14` を使います。複素行列積の既定はガウス整数を使う 2M（`s=18`）です。実部と虚部の大きさが偏ると 4M に切り替えられます。
- Metal の実数 GEMM と複素数 2M は `α Q` を一度だけ丸め、別に丸めた `β C` を加算します。複素数 4M は 4 つの実数積を個別に丸めてから合成します。`β` がゼロのときは元の出力を読みません。有効な入力は有限である必要があり、出力との重なりは許されません。
- `solve_mxp` は低精度の因子と高精度の反復改良から始めます。必要に応じて少数の法、さらに全ての法を使う段階に進みます。第 1 段階では FP16、BF16、FP32 を利用できます。`prec="fp8"` は Metal 4.1 の対応を確認してから E4M3 を使います。非対応の場合は FP16 に切り替わります。`return_info=True` で実際の段階と精度を確認できます。
- GEMM の AUTO は M1–M4 では通常 CPU を使い、Apple10 GPU では演算量も考慮します。CPU では LP64 OpenBLAS、動的に読み込む Accelerate、移植可能な C 実装の順で選びます。対応 CPU では実数・複素数ともに `backend="sme_neon"` を指定できます。この実装は複素行列積で条件に応じて 3M と 4M を使い分け、ごく小さな行列は直接計算します。GPU の `algo="2m"` と `"4m"` は別に指定します。

</details>

## 応用

**v1 から移行する場合。** v1 の通常の行列積には `ctx.gemm(A, B)` を使いました。トップレベルの `solve_mxp` と `gemm_fastmm` は `ctx` を省略すると毎回一時コンテキストを作成しました。v2 のトップレベル関数は `mo.default_context()` を再利用します。コンテキストの寿命やリソースを個別に管理したい場合は、引き続き `with mo.MetalContext() as ctx` が使えます。

<details>
<summary>C API と既存のアプリケーション</summary>

[公開ヘッダー](csrc/include) にレイアウト、有効期間、戻り値の説明があります。実数には `ozaki_metal_dgemm_blas`、複素数には `ozaki_metal_zgemm_blas` を使います。旧プロファイル API と実験用モードは削除されたため、移行時には現行ヘッダーで再コンパイルしてください。Metal GEMM が `-3` を返した場合、出力は破棄してください。C のバッチ API でメモリ確保に失敗したときも、出力の一部が既に更新されていることがあります。`β` がゼロでない場合は元の出力を復元してから再試行してください。

対応する BLAS 呼び出しを置き換えるには、ランチャーからプロセスを起動します。対応する LP64 OpenBLAS 構成では `--target openblas` を指定します。Jupyter の場合はカーネル起動前に設定してください。

```sh
metal-ozaki-run --dry-run -- python my_script.py
metal-ozaki-run --target accelerate -- python my_script.py
```

</details>

<details>
<summary>MLX 拡張（任意）</summary>

ヘッダーを含む依存パッケージと同じ環境でネイティブ拡張をビルドします。`metal_ozaki.mlx_ext.matmul` は binary64 配列または uint32 のペアを受け取ります。完了を待つには `mx.eval` を使います。従来の Python のみの演算子は廃止しました。

```sh
python -m pip install "setuptools>=77.0.3" wheel "mlx>=0.32.5" "nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"
OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"
```

</details>

<details>
<summary>ネイティブライブラリのビルドと確認</summary>

`uv` をインストールして、ソースディレクトリで実行してください。[C11 の実行例](examples/quickstart_c.c) にコンパイルとリンクのコマンドがあります。

```sh
uv sync --frozen --no-install-project
make build
make check
```

</details>

## アルゴリズムの帰属

本プロジェクトは、Katsuhisa Ozaki・Yuki Uchino・Toshiyuki Imamura によって提案された **Ozaki-II Scheme**（[IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)）の Apple Silicon 向け独立実装です。

## 謝辞

著者は Google Antigravity Research Access Program の支援に深く感謝いたします。

## 引用（Citation）

学術研究や開発で **Metal-Ozaki-FP64** をご利用の際は、プレプリントを引用し、使用したソフトウェアのバージョンを明記してください。アルゴリズムに言及する場合は、Ozaki らの原論文も併せて引用してください。

プレプリントの実験には [`paper-v1`](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/tree/paper-v1) を使用しました。現行版をお使いの場合は [CITATION.cff](CITATION.cff) に従って **Metal-Ozaki-FP64 2.0.0** を引用してください。

### 本プロジェクトのプレプリント

Huanyu Zhang. *[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)*. [arXiv:2612.18788v1](https://arxiv.org/abs/2612.18788v1) [cs.AR].

2026年12月11日投稿 · 全16ページ · 図7点 · 表2点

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

### アルゴリズムの原論文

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

## ライセンス

Copyright © 2026 Huanyu Zhang. 本リポジトリ内のオリジナルソフトウェア実装は [Apache License, Version 2.0](LICENSE) の下で公開されています。
