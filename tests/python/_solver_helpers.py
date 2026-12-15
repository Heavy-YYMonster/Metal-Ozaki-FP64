"""Deterministic systems, independent residual metrics, and end-to-end test drivers."""

from __future__ import annotations

import math
import numpy as np

import metal_ozaki as mo
from metal_ozaki import _abi as abi, _validation as v
from metal_ozaki._validation import bounded_int, _validate_ipiv


_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1
_F64_EPS = float(np.finfo(np.float64).eps)
_SOLVER_SYMBOLS = (
    "ozaki_solver_options_init",
    "ozaki_metal_dgetrf",
    "ozaki_dgetrs",
    "ozaki_metal_dpotrf",
    "ozaki_dpotrs",
)


def solver_available():
    return mo.metal_is_available() and all(hasattr(abi.metal_lib(), name) for name in _SOLVER_SYMBOLS)


def _as_real_f64_array(raw, name):
    return np.asarray(v._as_numeric_array(raw, name, real=True), dtype=np.float64)


def _validate_square_matrix(A, name: str = "A") -> np.ndarray:
    arr = _as_real_f64_array(A, name)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D square matrix, got shape {arr.shape}")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got shape {arr.shape}")
    if arr.shape[0] > _INT32_MAX:
        raise ValueError(f"{name} dimension {arr.shape[0]} exceeds int32 limit")
    return arr


def _validate_rhs(b, n: int, name: str = "b") -> tuple[np.ndarray, bool]:
    arr = _as_real_f64_array(b, name)
    if arr.ndim == 1:
        if arr.shape[0] != n:
            raise ValueError(f"{name} length ({arr.shape[0]}) must match matrix dimension ({n})")
        return arr, True
    if arr.ndim == 2:
        if arr.shape[0] != n:
            raise ValueError(f"{name} row count ({arr.shape[0]}) must match matrix dimension ({n})")
        if arr.shape[1] > _INT32_MAX:
            raise ValueError(f"{name} column count ({arr.shape[1]}) exceeds int32 limit")
        return arr, False
    raise ValueError(f"{name} must be 1D (N,) or 2D (N, nrhs), got shape {arr.shape}")


def _safe_ratio(num: float, denom: float) -> float:
    if math.isnan(num) or math.isnan(denom):
        return math.nan
    if denom == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return num / denom


def _nan_propagating_max(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.max(np.asarray(values, dtype=np.float64)))


def _solve_residual_metrics(A_f64: np.ndarray, b_f64: np.ndarray, x_f64: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (rel_res_inf, rel_res_2, hpl_backward_err, norm_A_fro) for 1D or 2D RHS."""
    n = A_f64.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    norm_a_fro = float(np.linalg.norm(A_f64, ord="fro"))
    B = b_f64[:, None] if b_f64.ndim == 1 else b_f64
    X = x_f64[:, None] if x_f64.ndim == 1 else x_f64
    nrhs = B.shape[1]
    if nrhs == 0:
        return 0.0, 0.0, 0.0, norm_a_fro

    norm_a_inf = float(np.max(np.sum(np.abs(A_f64), axis=1)))
    R = A_f64 @ X - B

    rel_inf_cols: list[float] = []
    rel_2_cols: list[float] = []
    hpl_cols: list[float] = []
    scale_hpl = float(n) * _F64_EPS

    for j in range(nrhs):
        r_j = R[:, j]
        x_j = X[:, j]
        b_j = B[:, j]

        r_inf = float(np.max(np.abs(r_j)))
        x_inf = float(np.max(np.abs(x_j)))
        b_inf = float(np.max(np.abs(b_j)))
        denom_inf = norm_a_inf * x_inf + b_inf
        rel_inf = _safe_ratio(r_inf, denom_inf)
        rel_inf_cols.append(rel_inf)
        hpl_cols.append(rel_inf / scale_hpl)

        r_2 = float(np.linalg.norm(r_j, ord=2))
        x_2 = float(np.linalg.norm(x_j, ord=2))
        b_2 = float(np.linalg.norm(b_j, ord=2))
        denom_2 = norm_a_fro * x_2 + b_2
        rel_2_cols.append(_safe_ratio(r_2, denom_2))

    return (
        _nan_propagating_max(rel_inf_cols),
        _nan_propagating_max(rel_2_cols),
        _nan_propagating_max(hpl_cols),
        norm_a_fro,
    )


def lu_solve_metrics(A, b, x, lu=None, ipiv=None) -> dict:
    """Compute standardized LU solve residual, HPL backward error, and optional PA - LU residual.

    Supports 1D (N,) and 2D (N, nrhs) b/x (taking per-column worst case for multi-RHS)
    and 0-based sequential row swaps ipiv matching ozaki_metal_dgetrf.
    """
    A_f64 = _validate_square_matrix(A, "A")
    n = A_f64.shape[0]
    b_f64, b_is_1d = _validate_rhs(b, n, "b")
    x_f64, x_is_1d = _validate_rhs(x, n, "x")
    if b_is_1d != x_is_1d or b_f64.shape != x_f64.shape:
        raise ValueError(f"x shape {x_f64.shape} must match b shape {b_f64.shape}")

    if (lu is None) != (ipiv is None):
        raise ValueError("lu and ipiv must either both be provided or both be None")

    lu_f64 = None
    ipiv_arr = None
    if lu is not None:
        lu_f64 = _validate_square_matrix(lu, "lu")
        if lu_f64.shape != A_f64.shape:
            raise ValueError(f"lu shape {lu_f64.shape} must match A shape {A_f64.shape}")
        ipiv_arr = _validate_ipiv(ipiv, n)

    rel_res_inf, rel_res_2, hpl_backward_err, norm_a_fro = _solve_residual_metrics(A_f64, b_f64, x_f64)

    factor_res: float | None = None
    if lu_f64 is not None and ipiv_arr is not None:
        if n == 0:
            factor_res = 0.0
        else:
            perm = np.arange(n, dtype=np.intp)
            for i in range(n):
                piv = int(ipiv_arr[i])
                if piv != i:
                    perm[i], perm[piv] = perm[piv], perm[i]
            PA = A_f64[perm, :]
            L = np.tril(lu_f64, k=-1)
            L[np.diag_indices(n)] = 1.0
            U = np.triu(lu_f64)
            diff_fro = float(np.linalg.norm(PA - (L @ U), ord="fro"))
            factor_res = _safe_ratio(diff_fro, float(n) * norm_a_fro)

    return {
        "rel_res_inf": rel_res_inf,
        "rel_res_2": rel_res_2,
        "hpl_backward_err": hpl_backward_err,
        "factor_res": factor_res,
    }


def cholesky_solve_metrics(A, b, x, L=None) -> dict:
    """Compute standardized Cholesky solve residual, HPL backward error, and optional A - L L^T residual.

    Reconstructs the active symmetric matrix A_sym = tril(A) + tril(A, -1)^T from the lower
    triangle of A (and uses np.tril(L) when L is provided), so arbitrary or NaN values in the
    unread strict upper triangle never pollute solve or factorization residuals.
    """
    A_f64 = _validate_square_matrix(A, "A")
    n = A_f64.shape[0]
    b_f64, b_is_1d = _validate_rhs(b, n, "b")
    x_f64, x_is_1d = _validate_rhs(x, n, "x")
    if b_is_1d != x_is_1d or b_f64.shape != x_f64.shape:
        raise ValueError(f"x shape {x_f64.shape} must match b shape {b_f64.shape}")

    L_f64 = None
    if L is not None:
        L_f64 = _validate_square_matrix(L, "L")
        if L_f64.shape != A_f64.shape:
            raise ValueError(f"L shape {L_f64.shape} must match A shape {A_f64.shape}")

    A_sym = np.tril(A_f64) + np.tril(A_f64, k=-1).T
    rel_res_inf, rel_res_2, hpl_backward_err, norm_a_fro = _solve_residual_metrics(A_sym, b_f64, x_f64)

    factor_res: float | None = None
    if L_f64 is not None:
        if n == 0:
            factor_res = 0.0
        else:
            L_lower = np.tril(L_f64)
            diff_fro = float(np.linalg.norm(A_sym - (L_lower @ L_lower.T), ord="fro"))
            factor_res = _safe_ratio(diff_fro, float(n) * norm_a_fro)

    return {
        "rel_res_inf": rel_res_inf,
        "rel_res_2": rel_res_2,
        "hpl_backward_err": hpl_backward_err,
        "factor_res": factor_res,
    }


def make_spd_matrix(n: int, seed: int = 523610, cond_boost: float | None = None) -> np.ndarray:
    """Construct a reproducible n x n symmetric positive-definite float64 matrix.

    Forms A = (G @ G^T) / n + boost * I (symmetrized bit-for-bit) where G ~ Uniform(-1, 1).
    Default cond_boost=1.0 produces a well-conditioned SPD matrix (kappa_2 <= ~2.4) for any n.
    """
    n_i = bounded_int(n, "n", 0)
    seed_i = bounded_int(seed, "seed", 0, _UINT64_MAX)
    if cond_boost is None:
        boost = 1.0
    else:
        if isinstance(cond_boost, (bool, np.bool_)) or not isinstance(
            cond_boost, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"cond_boost must be a positive real number or None, got {type(cond_boost).__name__}")
        boost = float(cond_boost)
        if not math.isfinite(boost) or boost <= 0.0:
            raise ValueError(f"cond_boost must be finite and > 0, got {cond_boost!r}")

    if n_i == 0:
        return np.empty((0, 0), dtype=np.float64)

    rng = np.random.default_rng(seed_i)
    G = rng.uniform(-1.0, 1.0, size=(n_i, n_i))
    A = (G @ G.T) / float(n_i)
    A = 0.5 * (A + A.T)
    A[np.diag_indices(n_i)] += boost
    return A


def make_lu_matrix(n: int, kind: str = "random", seed: int = 523610) -> np.ndarray:
    """Construct a reproducible n x n float64 test matrix for LU factorization.

    Supported kinds:
      - "random": standard normal entries N(0, 1)
      - "hpl": HPL-style uniform [-0.5, 0.5] entries
      - "illcond": dense random orthogonal SVD construction with kappa_2 = 1e6
    """
    n_i = bounded_int(n, "n", 0)
    seed_i = bounded_int(seed, "seed", 0, _UINT64_MAX)
    if not isinstance(kind, str):
        raise TypeError(f"kind must be a str, got {type(kind).__name__}")
    mode = kind.lower()
    if mode not in ("random", "hpl", "illcond"):
        raise ValueError(f"Unknown matrix kind {kind!r}; expected 'random', 'hpl', or 'illcond'")

    if n_i == 0:
        return np.empty((0, 0), dtype=np.float64)

    rng = np.random.default_rng(seed_i)
    if mode == "random":
        A = rng.standard_normal((n_i, n_i))
        if n_i == 1 and A[0, 0] == 0.0:
            A[0, 0] = 1.0
        return A

    if mode == "hpl":
        A = rng.uniform(-0.5, 0.5, size=(n_i, n_i))
        if n_i == 1 and abs(A[0, 0]) < 0.1:
            A[0, 0] = 0.5
        return A

    # mode == "illcond": controlled condition number kappa_2 == 1e6.
    if n_i == 1:
        return np.array([[1.0]], dtype=np.float64)
    q1, _ = np.linalg.qr(rng.standard_normal((n_i, n_i)))
    q2, _ = np.linalg.qr(rng.standard_normal((n_i, n_i)))
    sigma = np.geomspace(1.0, 1e-6, n_i)
    return np.ascontiguousarray((q1 * sigma) @ q2.T, dtype=np.float64)


def hybrid_lu_factor(ctx, A, **options):
    return mo.lu_factor(_validate_square_matrix(A), ctx=ctx, **options)


def hybrid_cholesky_factor(ctx, A, **options):
    return mo.cholesky(_validate_square_matrix(A), ctx=ctx, **options)


def _solve(ctx, A, b, sym_pos, options):
    a = _validate_square_matrix(A)
    rhs, _ = _validate_rhs(b, a.shape[0])
    fn = hybrid_cholesky_factor if sym_pos else hybrid_lu_factor
    factor = fn(ctx, a, **options)
    x = metrics = None
    if not factor["info"]:
        if sym_pos:
            x = mo.cholesky_solve(factor, rhs)
            metrics = cholesky_solve_metrics(a, rhs, x, L=factor["L"])
        else:
            x = mo.lu_solve(factor, rhs)
            metrics = lu_solve_metrics(a, rhs, x, lu=factor["lu"], ipiv=factor["ipiv"])
    return dict(factor, x=x, metrics=metrics)


def hybrid_lu_solve(ctx, A, b, **options):
    return _solve(ctx, A, b, False, options)


def hybrid_cholesky_solve(ctx, A, b, **options):
    return _solve(ctx, A, b, True, options)
