# Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme

This directory contains the LaTeX sources of the `Metal-Ozaki-FP64` arXiv preprint.

| File | Purpose |
| --- | --- |
| `main.tex` | English arXiv manuscript source |
| `figures/*.tex` | TikZ / `pgfplots` figure sources included by `main.tex` |
| `refs.bib`, `main.bbl` | Bibliography database and compiled bibliography |

## Build

Compile with `latexmk` (`pdfLaTeX`, TeX Live 2024+):

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## arXiv Source Bundle

Upload `main.tex`, `main.bbl`, and `figures/*.tex` (all included in the deterministic release tarball).
