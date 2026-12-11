#!/usr/bin/env python3
"""Self-contained quickstart for Metal-Ozaki-FP64.

Demonstrates:
  1. Runtime inspection via ``metal_ozaki.doctor()``.
  2. Desktop-friendly ``MetalContext(profile="balanced")`` and ``ctx.trim_workspace()``.
  3. True IEEE-754 FP64 ``ctx.gemm`` (``s=16``, 0-ULP parity vs ``a @ b`` on exact
     dyadic inputs, plus general ``alpha``/``beta`` accuracy on Gaussian matrices).
  4. Complex 2M Gaussian-CRT ``ctx.zgemm`` (``s=18``).
  5. Lossless finite-ring ``ctx.gemm_fastmm(a, b, algo="auto")`` (0 bit diffs vs
     standard ``s=16`` Metal Ozaki-II).
  6. Three-stage adaptive ``ctx.solve_mxp`` for SPD Cholesky and general LU
     (both 1-RHS vector and 4-RHS matrix right-hand sides).

Run from the repository root (after ``make build``):
    OZAKI_BUILD_DIR=$PWD/build .venv/bin/python examples/quickstart.py
    OZAKI_BUILD_DIR=$PWD/build .venv/bin/python -O examples/quickstart.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

try:
    import metal_ozaki
except ImportError:
    if "__file__" in globals():
        _repo_py = Path(__file__).resolve().parent.parent / "wrappers" / "python"
        if _repo_py.is_dir():
            sys.path.insert(0, str(_repo_py))
    import metal_ozaki

from metal_ozaki import MetalContext


def _require(condition: bool, message: str) -> None:
    """Enforce checks even under ``python -O`` (never rely on bare ``assert``)."""
    if not condition:
        raise AssertionError(message)


def _max_ulp_diff_f64(actual: np.ndarray, expected: np.ndarray) -> int:
    """Compute exact maximum ULP distance between two finite float64 arrays."""
    a = np.ascontiguousarray(actual, dtype=np.float64)
    b = np.ascontiguousarray(expected, dtype=np.float64)
    _require(a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}")
    _require(bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b))), "non-finite values in ULP check")

    sign_bit = np.uint64(1 << 63)
    mag_mask = np.uint64((1 << 63) - 1)

    def _ordered(arr: np.ndarray) -> np.ndarray:
        u = arr.view(np.uint64)
        mag = u & mag_mask
        return np.where((u & sign_bit) != 0, sign_bit - mag, sign_bit + mag)

    oa = _ordered(a)
    ob = _ordered(b)
    diff = np.maximum(oa, ob) - np.minimum(oa, ob)
    return int(diff.max()) if diff.size else 0


def _relative_residual(a: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    res = a @ x - b
    a_inf = float(np.linalg.norm(a, ord=np.inf))
    if b.ndim == 1:
        denom = a_inf * float(np.linalg.norm(x, ord=np.inf)) + float(np.linalg.norm(b, ord=np.inf))
        return float(np.linalg.norm(res, ord=np.inf)) / max(denom, 1e-300)
    worst = 0.0
    for col in range(b.shape[1]):
        denom = (
            a_inf * float(np.linalg.norm(x[:, col], ord=np.inf))
            + float(np.linalg.norm(b[:, col], ord=np.inf))
        )
        worst = max(worst, float(np.linalg.norm(res[:, col], ord=np.inf)) / max(denom, 1e-300))
    return worst


def main() -> None:
    print(f"Metal-Ozaki-FP64 Python package v{metal_ozaki.__version__}")
    report = metal_ozaki.doctor(print_report=True)
    _require(bool(report["core_lib_loaded"]), "libmetal_ozaki_core.dylib failed to load")
    _require(bool(report["metal_available"]), "Metal GPU is required for MetalContext quickstart")

    rng = np.random.default_rng(20261207)
    n = 128

    with MetalContext(profile="balanced") as ctx:
        _require(ctx.profile == "balanced", f"expected profile='balanced', got {ctx.profile!r}")
        tile_m, tile_n, tile_sg = ctx.active_tile
        print(
            f"\n[Context] device={ctx.device_name!r}, profile={ctx.profile!r}, "
            f"tile={tile_m}x{tile_n} ({tile_sg} sg), max_safe_k_block={ctx.max_safe_k_block}"
        )

        # (a) General FP64 ctx.gemm (s=16): exact 0-ULP parity on dyadic inputs + general alpha/beta
        a_dyadic = rng.integers(-7, 8, size=(n, n)).astype(np.float64) / 16.0
        b_dyadic = rng.integers(-7, 8, size=(n, n)).astype(np.float64) / 16.0
        c_dyadic, info_dyadic = ctx.gemm(
            a_dyadic, b_dyadic, s=16, backend="metal", return_info=True
        )
        ref_dyadic = a_dyadic @ b_dyadic
        ulp_dyadic = _max_ulp_diff_f64(c_dyadic, ref_dyadic)
        _require(info_dyadic["backend_name"] == "metal", f"expected metal backend, got {info_dyadic}")
        _require(info_dyadic["actual_s"] == 16, f"expected s=16, got {info_dyadic['actual_s']}")
        _require(ulp_dyadic == 0, f"expected 0-ULP parity on dyadic DGEMM, got {ulp_dyadic} ULP")

        a_real = rng.standard_normal((n, n))
        b_real = rng.standard_normal((n, n))
        c0_real = rng.standard_normal((n, n))
        alpha_r, beta_r = -0.75, 0.5
        c_blas = c0_real.copy()
        ctx.gemm(
            a_real,
            b_real,
            alpha=alpha_r,
            beta=beta_r,
            C=c_blas,
            s=16,
            backend="metal",
        )
        ref_blas = alpha_r * (a_real @ b_real) + beta_r * c0_real
        rel_err_dgemm = float(np.linalg.norm(c_blas - ref_blas) / np.linalg.norm(ref_blas))
        _require(rel_err_dgemm < 1e-14, f"DGEMM relative error too large: {rel_err_dgemm:.3e}")
        print(
            f"[DGEMM]  {n}x{n} s=16 (metal): dyadic max_ulp={ulp_dyadic}, "
            f"general alpha/beta rel_err={rel_err_dgemm:.3e}"
        )

        # (b) Complex 2M ctx.zgemm (s=18)
        za = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        zb = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        zc, zinfo = ctx.zgemm(za, zb, s=18, algo="2m", backend="metal", return_info=True)
        zref = za @ zb
        rel_err_zgemm = float(np.linalg.norm(zc - zref) / np.linalg.norm(zref))
        _require(zinfo["backend_name"] == "metal", f"expected metal backend, got {zinfo}")
        _require(zinfo["algo_name"] == "2m", f"expected 2m ZGEMM, got {zinfo['algo_name']}")
        _require(zinfo["actual_s"] == 18, f"expected s=18, got {zinfo['actual_s']}")
        _require(rel_err_zgemm < 1e-14, f"ZGEMM 2M relative error too large: {rel_err_zgemm:.3e}")
        print(
            f"[ZGEMM]  {n}x{n} 2M s={zinfo['actual_s']} ({zinfo['backend_name']}): "
            f"rel_err={rel_err_zgemm:.3e}"
        )

        # (c) Lossless finite-ring ctx.gemm_fastmm (algo="auto", default s=0 -> 16 real)
        c_std_s16 = ctx.gemm(a_real, b_real, s=16, backend="metal")
        c_fastmm, finfo = ctx.gemm_fastmm(a_real, b_real, algo="auto", return_info=True)
        bit_diffs = int(np.count_nonzero(c_fastmm.view(np.uint64) != c_std_s16.view(np.uint64)))
        _require(
            bit_diffs == 0,
            f"expected lossless 0 bit diffs vs standard s=16 Ozaki-II, got {bit_diffs}",
        )
        print(
            f"[FastMM] {n}x{n} algo={finfo['algo_name']} (rank={finfo['tensor_rank']}): "
            f"bit_diffs_vs_standard_s16={bit_diffs}"
        )

        # (d) Three-stage adaptive ctx.solve_mxp: SPD Cholesky + general LU (1-RHS & 4-RHS)
        m_mat = rng.standard_normal((n, n)) / math.sqrt(n)
        a_spd = m_mat.T @ m_mat + 2.0 * np.eye(n)
        a_lu = rng.standard_normal((n, n)) / math.sqrt(n) + 3.0 * np.eye(n)
        b_vec = rng.standard_normal(n)
        b_mat = rng.standard_normal((n, 4))

        a_spd_orig = a_spd.copy()
        a_lu_orig = a_lu.copy()
        b_vec_orig = b_vec.copy()
        b_mat_orig = b_mat.copy()

        for label, a_mat, sym_pos in (
            ("SPD Cholesky", a_spd, True),
            ("General LU", a_lu, False),
        ):
            for rhs_label, rhs in (("1-RHS vec", b_vec), ("4-RHS mat", b_mat)):
                x, sinfo = ctx.solve_mxp(a_mat, rhs, sym_pos=sym_pos, return_info=True)
                _require(x.shape == rhs.shape, f"{label} {rhs_label}: shape {x.shape} != {rhs.shape}")
                rel_res = _relative_residual(a_mat, x, rhs)
                hpl_err = float(sinfo["final_hpl_err"])
                _require(
                    math.isfinite(rel_res) and rel_res < 1e-13,
                    f"{label} {rhs_label}: residual too large ({rel_res:.3e})",
                )
                _require(
                    math.isfinite(hpl_err) and hpl_err < 0.01,
                    f"{label} {rhs_label}: HPL error too large ({hpl_err:.3e})",
                )
                print(
                    f"[MxP]    {label:12s} ({rhs_label}): stage={sinfo['stage_used']}, "
                    f"krylov_iters={sinfo['krylov_iters']}, hpl_err={hpl_err:.2e}, "
                    f"rel_res={rel_res:.2e}"
                )

        _require(
            bool(np.array_equal(a_spd.view(np.uint64), a_spd_orig.view(np.uint64))),
            "solve_mxp modified caller A_spd",
        )
        _require(
            bool(np.array_equal(a_lu.view(np.uint64), a_lu_orig.view(np.uint64))),
            "solve_mxp modified caller A_lu",
        )
        _require(
            bool(np.array_equal(b_vec.view(np.uint64), b_vec_orig.view(np.uint64))),
            "solve_mxp modified caller 1-RHS vector",
        )
        _require(
            bool(np.array_equal(b_mat.view(np.uint64), b_mat_orig.view(np.uint64))),
            "solve_mxp modified caller 4-RHS matrix",
        )

        # (e) Immediately release idle Metal / solver / FastMM workspace buffers
        ctx.trim_workspace()
        print("[Memory] ctx.trim_workspace() completed cleanly.")

    print("\nAll Metal-Ozaki-FP64 quickstart checks passed.")


if __name__ == "__main__":
    main()
