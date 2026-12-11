"""Python ctypes bindings, metrics, and high-level APIs for Phase 4 Hybrid Solvers.

Passing nb=0 uses the native solver's default panel width of 256.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes as ct
import math
import os
import weakref

import numpy as np

from ._lib import (
    OPENBLAS_INSTALL_HINT,
    OZAKI_CRT_DF32,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_MAX_MODULI,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    _bind_cpu_blas_symbols,
    _require_sme_neon,
)
from ._metal_profile import (
    BACKEND_NAMES,
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_CPU_SME_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    bounded_int,
)
from . import metal as _metal_mod
from .metal import MetalContext

OZAKI_CHOL_FULL_GEMM = 0
OZAKI_CHOL_BLOCKED_SYRK = 1
OZAKI_CHOL_GPU_DSYRK = 2

PANEL_BACKEND_MAP = {
    "auto": OZAKI_BACKEND_AUTO,
    "cpu_neon": OZAKI_BACKEND_CPU_NEON,
    "accelerate": OZAKI_BACKEND_ACCELERATE,
    "openblas": OZAKI_BACKEND_OPENBLAS,
    "sme_neon": OZAKI_BACKEND_CPU_SME_NEON,
}
TRAILING_BACKEND_MAP = {
    "auto": OZAKI_BACKEND_AUTO,
    "metal": OZAKI_BACKEND_METAL,
    "cpu_neon": OZAKI_BACKEND_CPU_NEON,
    "accelerate": OZAKI_BACKEND_ACCELERATE,
    "openblas": OZAKI_BACKEND_OPENBLAS,
    "sme_neon": OZAKI_BACKEND_CPU_SME_NEON,
}
CHOL_MODE_MAP = {
    "full_gemm": OZAKI_CHOL_FULL_GEMM,
    "blocked_syrk": OZAKI_CHOL_BLOCKED_SYRK,
    "gpu_dsyrk": OZAKI_CHOL_GPU_DSYRK,
}
CHOL_MODE_NAMES = {value: name for name, value in CHOL_MODE_MAP.items()}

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
_BOUND_LIB_REF = None


class SolverOptions(ct.Structure):
    """C ABI mirror of ozaki_solver_options_t (11 x c_int = 44 bytes exact)."""

    _fields_ = [
        ("nb", ct.c_int),
        ("s", ct.c_int),
        ("scale_mode", ct.c_int),
        ("crt_mode", ct.c_int),
        ("panel_backend", ct.c_int),
        ("trailing_backend", ct.c_int),
        ("lookahead", ct.c_int),
        ("chol_mode", ct.c_int),
        ("syrk_leaf", ct.c_int),
        ("gpu_min_trailing", ct.c_int),
        ("tile_swizzle_log2", ct.c_int),
    ]


class SolverProfile(ct.Structure):
    """C ABI mirror of ozaki_solver_profile_t (7 x c_double + 6 x c_int = 80 bytes exact)."""

    _fields_ = [
        ("total_ms", ct.c_double),
        ("cpu_panel_ms", ct.c_double),
        ("cpu_swap_ms", ct.c_double),
        ("cpu_trsm_ms", ct.c_double),
        ("gpu_trailing_ms", ct.c_double),
        ("cpu_diag_syrk_ms", ct.c_double),
        ("lookahead_overlap_ms", ct.c_double),
        ("trailing_gpu_calls", ct.c_int),
        ("trailing_cpu_calls", ct.c_int),
        ("effective_nb", ct.c_int),
        ("actual_panel_backend", ct.c_int),
        ("actual_trailing_backend", ct.c_int),
        ("nocopy_active", ct.c_int),
    ]


if ct.sizeof(SolverOptions) != 44:
    raise RuntimeError(f"SolverOptions ABI size mismatch: expected 44, got {ct.sizeof(SolverOptions)}")
if ct.sizeof(SolverProfile) != 80:
    raise RuntimeError(f"SolverProfile ABI size mismatch: expected 80, got {ct.sizeof(SolverProfile)}")


def bind_solver(lib) -> None:
    """Bind Phase 4 solver C symbols on libmetal_ozaki.dylib with hasattr guards."""
    p = ct.POINTER
    f64_p = p(ct.c_double)
    i32_p = p(ct.c_int)
    opts_p = p(SolverOptions)
    prof_p = p(SolverProfile)

    if hasattr(lib, "ozaki_solver_options_init"):
        lib.ozaki_solver_options_init.argtypes = [opts_p]
        lib.ozaki_solver_options_init.restype = None

    if hasattr(lib, "ozaki_metal_dgetrf"):
        lib.ozaki_metal_dgetrf.argtypes = [
            ct.c_void_p,
            ct.c_int,
            f64_p,
            ct.c_int,
            i32_p,
            opts_p,
            prof_p,
        ]
        lib.ozaki_metal_dgetrf.restype = ct.c_int

    if hasattr(lib, "ozaki_dgetrs"):
        lib.ozaki_dgetrs.argtypes = [
            ct.c_int,
            ct.c_int,
            f64_p,
            ct.c_int,
            i32_p,
            f64_p,
            ct.c_int,
        ]
        lib.ozaki_dgetrs.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_dpotrf"):
        lib.ozaki_metal_dpotrf.argtypes = [
            ct.c_void_p,
            ct.c_int,
            f64_p,
            ct.c_int,
            opts_p,
            prof_p,
        ]
        lib.ozaki_metal_dpotrf.restype = ct.c_int

    if hasattr(lib, "ozaki_dpotrs"):
        lib.ozaki_dpotrs.argtypes = [
            ct.c_int,
            ct.c_int,
            f64_p,
            ct.c_int,
            f64_p,
            ct.c_int,
        ]
        lib.ozaki_dpotrs.restype = ct.c_int

    _bind_cpu_blas_symbols(lib)


def _solver_lib():
    global _BOUND_LIB_REF
    lib = _metal_mod.metal_lib()
    cached = _BOUND_LIB_REF() if _BOUND_LIB_REF is not None else None
    if cached is not lib:
        bind_solver(lib)
        try:
            _BOUND_LIB_REF = weakref.ref(lib)
        except TypeError:
            _BOUND_LIB_REF = None
    return lib


def solver_available() -> bool:
    """Return True if Metal is available and libmetal_ozaki.dylib exports all solver symbols."""
    try:
        lib = _solver_lib()
    except (FileNotFoundError, OSError):
        return False
    if not bool(lib.ozaki_metal_is_available()):
        return False
    return all(hasattr(lib, sym) for sym in _SOLVER_SYMBOLS)


def _require_solver_symbol(lib, name: str):
    if not hasattr(lib, name):
        raise NotImplementedError(
            f"libmetal_ozaki.dylib does not export {name!r}; rebuild with Phase 4 Milestone 4.4 solver support."
        )
    return getattr(lib, name)


def _validate_bool_flag(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _is_real_numeric_dtype(dtype: np.dtype) -> bool:
    return dtype.kind in ("i", "u", "f")


def _as_real_f64_array(raw, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray)):
        raise TypeError(f"{name} must be a real numeric array, got {type(raw).__name__}")
    if isinstance(raw, np.ndarray):
        arr = raw
    else:
        if _contains_bool_in_nested_sequence(raw):
            raise TypeError(f"{name} must contain real numeric values, not bool")
        arr = np.asarray(raw)
    if not _is_real_numeric_dtype(arr.dtype):
        raise TypeError(f"{name} must have real numeric dtype (int/uint/float), got {arr.dtype}")
    return np.asarray(arr, dtype=np.float64)


def _contains_bool_in_nested_sequence(obj) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == object:
            return any(_contains_bool_in_nested_sequence(item) for item in obj.flat)
        return False
    if isinstance(obj, memoryview):
        return obj.format == "?"
    if isinstance(obj, (str, bytes, bytearray, range)):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool_in_nested_sequence(item) for item in obj)
    return False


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


def _validate_ipiv(ipiv, n: int) -> np.ndarray:
    if isinstance(ipiv, (bool, np.bool_, str, bytes, bytearray)):
        raise TypeError(f"ipiv must be a 1D integer array, got {type(ipiv).__name__}")
    if isinstance(ipiv, np.ndarray):
        arr = ipiv
    else:
        if _contains_bool_in_nested_sequence(ipiv):
            raise TypeError("ipiv must contain integer indices, not bool")
        arr = np.asarray(ipiv)
    if arr.ndim != 1:
        raise ValueError(f"ipiv must be 1D, got shape {arr.shape}")
    if arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"ipiv must have integer dtype, got {arr.dtype}")
    if arr.shape[0] != n:
        raise ValueError(f"ipiv length ({arr.shape[0]}) must match matrix dimension ({n})")
    if n > 0:
        min_v = int(np.min(arr))
        max_v = int(np.max(arr))
        if min_v < 0 or max_v >= n:
            raise ValueError(f"ipiv entries must be 0-based indices in [0, {n - 1}], got range [{min_v}, {max_v}]")
    return np.ascontiguousarray(arr, dtype=np.intp)


def _parse_panel_backend(value) -> int:
    if value is None:
        return OZAKI_BACKEND_AUTO
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("panel_backend must be a backend name, int enum, or None, not bool")
    if isinstance(value, str):
        key = value.lower()
        if key in PANEL_BACKEND_MAP:
            return PANEL_BACKEND_MAP[key]
        raise ValueError(
            f"Unknown panel_backend {value!r}; expected one of {tuple(PANEL_BACKEND_MAP)}"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in PANEL_BACKEND_MAP.values():
            return iv
        raise ValueError(
            f"Invalid panel_backend enum {iv}; expected one of {tuple(PANEL_BACKEND_MAP.values())}"
        )
    raise TypeError(f"panel_backend must be str, int enum, or None, got {type(value).__name__}")


def _parse_trailing_backend(value) -> int:
    if value is None:
        return OZAKI_BACKEND_AUTO
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("trailing_backend must be a backend name, int enum, or None, not bool")
    if isinstance(value, str):
        key = value.lower()
        if key in TRAILING_BACKEND_MAP:
            return TRAILING_BACKEND_MAP[key]
        raise ValueError(
            f"Unknown trailing_backend {value!r}; expected one of {tuple(TRAILING_BACKEND_MAP)}"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in TRAILING_BACKEND_MAP.values():
            return iv
        raise ValueError(
            f"Invalid trailing_backend enum {iv}; expected one of {tuple(TRAILING_BACKEND_MAP.values())}"
        )
    raise TypeError(f"trailing_backend must be str, int enum, or None, got {type(value).__name__}")


def _parse_chol_mode(value) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("chol_mode must be a Cholesky mode name or int enum, not bool")
    if isinstance(value, str):
        key = value.lower()
        if key in CHOL_MODE_MAP:
            return CHOL_MODE_MAP[key]
        raise ValueError(f"Unknown chol_mode {value!r}; expected one of {tuple(CHOL_MODE_MAP)}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in CHOL_MODE_NAMES:
            return iv
        raise ValueError(
            f"Invalid chol_mode enum {iv}; expected OZAKI_CHOL_FULL_GEMM ({OZAKI_CHOL_FULL_GEMM}), "
            f"OZAKI_CHOL_BLOCKED_SYRK ({OZAKI_CHOL_BLOCKED_SYRK}), "
            f"or OZAKI_CHOL_GPU_DSYRK ({OZAKI_CHOL_GPU_DSYRK})"
        )
    raise TypeError(f"chol_mode must be str or int enum, got {type(value).__name__}")


def _resolve_ctx_ptr(ctx, trailing_be: int):
    if ctx is None:
        if trailing_be == OZAKI_BACKEND_METAL:
            raise ValueError("ctx must be an open MetalContext when trailing_backend is 'metal'")
        return None
    if not isinstance(ctx, MetalContext):
        raise TypeError(f"ctx must be a MetalContext or None, got {type(ctx).__name__}")
    return ctx._require_open()


def _page_size() -> int:
    try:
        ps = int(os.sysconf("SC_PAGESIZE"))
    except (AttributeError, OSError, ValueError):
        ps = 16384
    if ps <= 0 or ps % 8 != 0:
        ps = 16384
    return ps


def alloc_page_aligned_col_major(
    A_f64: np.ndarray,
    *,
    page_align: bool = True,
    page_size: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray | None]:
    """Allocate a ColMajor float64 working matrix for zero-copy Metal solver calls.

    When page_align=True and N > 0, the base address is page-aligned and lda >= N is
    chosen so that lda * N * 8 is a positive multiple of SC_PAGESIZE (with lda == N for
    page-multiple square dimensions such as 64, 128, 256, 512, 1024, 2048, where the exact
    ColMajor active span ((N - 1) * lda + N) * 8 is also a page multiple and satisfies
    Metal's newBufferWithBytesNoCopy constraints with nocopy_active == 1; odd N always has
    an odd active element count and falls back cleanly to the staging arena).
    When page_align=False and N > 0, the base address is 8-byte aligned and deliberately
    non-page-aligned (offset +8 from a page boundary) so the unaligned arena path is tested
    deterministically.

    Returns (work_array, lda, backing_uint8_array).
    """
    A_arr = _validate_square_matrix(A_f64, "A")
    align_b = _validate_bool_flag(page_align, "page_align")
    n = A_arr.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=np.float64, order="F"), 1, None

    ps = _page_size() if page_size is None else bounded_int(page_size, "page_size", 8)
    if ps % 8 != 0:
        raise ValueError(f"page_size must be a multiple of 8 bytes, got {ps}")

    if align_b:
        page_doubles = ps // 8
        step = page_doubles // math.gcd(n, page_doubles)
        lda = ((n + step - 1) // step) * step
        if lda > _INT32_MAX:
            raise ValueError(f"Page-aligned lda={lda} exceeds int32 limit for N={n}")
        span_bytes = lda * n * 8
        raw = np.empty(span_bytes + ps, dtype=np.uint8)
        off = (-raw.ctypes.data) % ps
        work = raw[off : off + span_bytes].view(np.float64).reshape((lda, n), order="F")
        work[:n, :n] = A_arr
        if lda > n:
            work[n:, :] = 0.0
        return work, lda, raw

    lda = n
    span_bytes = lda * n * 8
    raw = np.empty(span_bytes + ps + 8, dtype=np.uint8)
    off = ((-raw.ctypes.data) % ps) + 8
    work = raw[off : off + span_bytes].view(np.float64).reshape((lda, n), order="F")
    work[:n, :n] = A_arr
    return work, lda, raw


def report_solver_profile(prof: SolverProfile) -> dict:
    """Convert a populated SolverProfile ctypes struct into a JSON-friendly dictionary."""
    panel_be = int(prof.actual_panel_backend)
    trail_be = int(prof.actual_trailing_backend)
    return {
        "total_ms": float(prof.total_ms),
        "cpu_panel_ms": float(prof.cpu_panel_ms),
        "cpu_swap_ms": float(prof.cpu_swap_ms),
        "cpu_trsm_ms": float(prof.cpu_trsm_ms),
        "gpu_trailing_ms": float(prof.gpu_trailing_ms),
        "cpu_diag_syrk_ms": float(prof.cpu_diag_syrk_ms),
        "lookahead_overlap_ms": float(prof.lookahead_overlap_ms),
        "trailing_gpu_calls": int(prof.trailing_gpu_calls),
        "trailing_cpu_calls": int(prof.trailing_cpu_calls),
        "effective_nb": int(prof.effective_nb),
        "actual_panel_backend": panel_be,
        "actual_panel_backend_name": BACKEND_NAMES.get(panel_be, f"unknown({panel_be})"),
        "actual_trailing_backend": trail_be,
        "actual_trailing_backend_name": BACKEND_NAMES.get(trail_be, f"unknown({trail_be})"),
        "nocopy_active": int(prof.nocopy_active),
    }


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


def _build_lu_options(
    *,
    nb: int,
    s: int,
    scale_mode: int,
    crt_mode: int,
    panel_backend: str | int | None,
    trailing_backend: str | int | None,
    lookahead: bool,
    gpu_min_trailing: int,
    tile_swizzle_log2: int,
) -> SolverOptions:
    nb_i = bounded_int(nb, "nb", 0)
    s_i = bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    scale_i = bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = bounded_int(crt_mode, "crt_mode", 0, 4)
    panel_i = _parse_panel_backend(panel_backend)
    trailing_i = _parse_trailing_backend(trailing_backend)
    lookahead_b = _validate_bool_flag(lookahead, "lookahead")
    gpu_min_i = bounded_int(gpu_min_trailing, "gpu_min_trailing", 0)
    swizzle_i = bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)

    return SolverOptions(
        nb=nb_i,
        s=s_i,
        scale_mode=scale_i,
        crt_mode=crt_i,
        panel_backend=panel_i,
        trailing_backend=trailing_i,
        lookahead=1 if lookahead_b else 0,
        chol_mode=OZAKI_CHOL_GPU_DSYRK,
        syrk_leaf=0,
        gpu_min_trailing=gpu_min_i,
        tile_swizzle_log2=swizzle_i,
    )


def _build_cholesky_options(
    *,
    nb: int,
    s: int,
    scale_mode: int,
    crt_mode: int,
    panel_backend: str | int | None,
    trailing_backend: str | int | None,
    lookahead: bool,
    chol_mode: str | int,
    syrk_leaf: int,
    gpu_min_trailing: int,
    tile_swizzle_log2: int,
) -> SolverOptions:
    nb_i = bounded_int(nb, "nb", 0)
    s_i = bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    scale_i = bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = bounded_int(crt_mode, "crt_mode", 0, 4)
    panel_i = _parse_panel_backend(panel_backend)
    trailing_i = _parse_trailing_backend(trailing_backend)
    lookahead_b = _validate_bool_flag(lookahead, "lookahead")
    chol_i = _parse_chol_mode(chol_mode)
    leaf_i = bounded_int(syrk_leaf, "syrk_leaf", 0)
    gpu_min_i = bounded_int(gpu_min_trailing, "gpu_min_trailing", 0)
    swizzle_i = bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)

    return SolverOptions(
        nb=nb_i,
        s=s_i,
        scale_mode=scale_i,
        crt_mode=crt_i,
        panel_backend=panel_i,
        trailing_backend=trailing_i,
        lookahead=1 if lookahead_b else 0,
        chol_mode=chol_i,
        syrk_leaf=leaf_i,
        gpu_min_trailing=gpu_min_i,
        tile_swizzle_log2=swizzle_i,
    )


def _check_solver_backends(lib, panel_be: int, trailing_be: int) -> None:
    if panel_be == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(lib, "panel_backend")
    if trailing_be == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(lib, "trailing_backend")
    if panel_be == OZAKI_BACKEND_OPENBLAS:
        if hasattr(lib, "ozaki_cpu_openblas_has_lapack") and not bool(lib.ozaki_cpu_openblas_has_lapack()):
            raise RuntimeError(
                "OpenBLAS LAPACK symbols (dgetrf_/dlaswp_/dpotrf_/cblas_dtrsm/cblas_dsyrk) "
                "are unavailable for panel_backend='openblas'. "
                f"{OPENBLAS_INSTALL_HINT}"
            )
    if trailing_be == OZAKI_BACKEND_OPENBLAS:
        if hasattr(lib, "ozaki_cpu_openblas_available") and not bool(lib.ozaki_cpu_openblas_available()):
            raise RuntimeError(
                "OpenBLAS backend requested (trailing_backend='openblas') "
                "but no LP64 OpenBLAS library could be loaded. "
                f"{OPENBLAS_INSTALL_HINT}"
            )


def _format_solver_failure(lib, fn_name: str, rc: int, opts: SolverOptions) -> str:
    msg = f"{fn_name} failed (rc={rc})"
    if opts.panel_backend == OZAKI_BACKEND_OPENBLAS:
        has_lapack = (
            bool(lib.ozaki_cpu_openblas_has_lapack())
            if hasattr(lib, "ozaki_cpu_openblas_has_lapack")
            else False
        )
        if not has_lapack:
            return f"{msg}: OpenBLAS LAPACK is unavailable for panel_backend='openblas'. {OPENBLAS_INSTALL_HINT}"
    if opts.trailing_backend == OZAKI_BACKEND_OPENBLAS:
        has_ob = (
            bool(lib.ozaki_cpu_openblas_available())
            if hasattr(lib, "ozaki_cpu_openblas_available")
            else False
        )
        if not has_ob:
            return f"{msg}: OpenBLAS is unavailable for trailing_backend='openblas'. {OPENBLAS_INSTALL_HINT}"
    return msg


def _run_backsolve(lib, name, legacy_solve, backend, *args) -> None:
    selected_name = f"{name}_with_backend"
    selected_solve = getattr(lib, selected_name, None)
    if selected_solve is not None and backend != OZAKI_BACKEND_AUTO:
        if getattr(selected_solve, "argtypes", None) is None:
            selected_solve.restype = ct.c_int
            selected_solve.argtypes = [*legacy_solve.argtypes, ct.c_int]
        rc = selected_solve(*args, backend)
        name = selected_name
    else:
        if backend == OZAKI_BACKEND_CPU_SME_NEON:
            raise RuntimeError(f"The loaded Ozaki library does not export {selected_name} for the sme_neon backsolve")
        rc = legacy_solve(*args)
    if rc != 0:
        raise RuntimeError(f"{name} failed (rc={rc})")


def _run_lu_factor(
    ctx,
    A_f64: np.ndarray,
    opts: SolverOptions,
    page_align: bool,
) -> tuple[np.ndarray, np.ndarray, int, dict]:
    ctx_ptr = _resolve_ctx_ptr(ctx, opts.trailing_backend)
    lib = _solver_lib()
    fn = _require_solver_symbol(lib, "ozaki_metal_dgetrf")
    _check_solver_backends(lib, opts.panel_backend, opts.trailing_backend)

    n = A_f64.shape[0]
    work, lda, _backing = alloc_page_aligned_col_major(A_f64, page_align=page_align)
    ipiv = np.zeros((n,), dtype=np.int32)
    prof = SolverProfile()

    rc = fn(
        ctx_ptr,
        n,
        work.ctypes.data_as(ct.POINTER(ct.c_double)),
        lda,
        ipiv.ctypes.data_as(ct.POINTER(ct.c_int)),
        ct.byref(opts),
        ct.byref(prof),
    )
    if rc < 0:
        raise RuntimeError(_format_solver_failure(lib, "ozaki_metal_dgetrf", rc, opts))

    lu_out = work if lda == n or n == 0 else np.array(work[:n, :n], dtype=np.float64, order="F")
    return lu_out, ipiv, int(rc), report_solver_profile(prof)


def _run_cholesky_factor(
    ctx,
    A_f64: np.ndarray,
    opts: SolverOptions,
    page_align: bool,
) -> tuple[np.ndarray, int, dict]:
    ctx_ptr = _resolve_ctx_ptr(ctx, opts.trailing_backend)
    lib = _solver_lib()
    fn = _require_solver_symbol(lib, "ozaki_metal_dpotrf")
    _check_solver_backends(lib, opts.panel_backend, opts.trailing_backend)

    n = A_f64.shape[0]
    work, lda, _backing = alloc_page_aligned_col_major(A_f64, page_align=page_align)
    prof = SolverProfile()

    rc = fn(
        ctx_ptr,
        n,
        work.ctypes.data_as(ct.POINTER(ct.c_double)),
        lda,
        ct.byref(opts),
        ct.byref(prof),
    )
    if rc < 0:
        raise RuntimeError(_format_solver_failure(lib, "ozaki_metal_dpotrf", rc, opts))

    L_out = work if lda == n or n == 0 else np.array(work[:n, :n], dtype=np.float64, order="F")
    return L_out, int(rc), report_solver_profile(prof)


def hybrid_lu_factor(
    ctx,
    A,
    *,
    nb: int = 256,
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_LIMB16,
    panel_backend: str | int | None = "auto",
    trailing_backend: str | int | None = "metal",
    lookahead: bool = True,
    gpu_min_trailing: int = 128,
    tile_swizzle_log2: int = 0,
    page_align: bool = True,
) -> dict:
    """Compute hybrid CPU/GPU LU factorization P*A = L*U via ozaki_metal_dgetrf.

    Returns dict with keys: 'lu', 'ipiv', 'info', 'profile'.
    Does not mutate caller's A. Singular matrices return info > 0 without raising.
    """
    A_f64 = _validate_square_matrix(A, "A")
    align_b = _validate_bool_flag(page_align, "page_align")
    opts = _build_lu_options(
        nb=nb,
        s=s,
        scale_mode=scale_mode,
        crt_mode=crt_mode,
        panel_backend=panel_backend,
        trailing_backend=trailing_backend,
        lookahead=lookahead,
        gpu_min_trailing=gpu_min_trailing,
        tile_swizzle_log2=tile_swizzle_log2,
    )
    lu_out, ipiv, info, profile = _run_lu_factor(ctx, A_f64, opts, align_b)
    return {
        "lu": lu_out,
        "ipiv": ipiv,
        "info": info,
        "profile": profile,
    }


def hybrid_lu_solve(
    ctx,
    A,
    b,
    *,
    nb: int = 256,
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_LIMB16,
    panel_backend: str | int | None = "auto",
    trailing_backend: str | int | None = "metal",
    lookahead: bool = True,
    gpu_min_trailing: int = 128,
    tile_swizzle_log2: int = 0,
    page_align: bool = True,
) -> dict:
    """Factor A = P^T L U and solve A*x = b via ozaki_metal_dgetrf + ozaki_dgetrs.

    Returns dict with keys: 'x', 'lu', 'ipiv', 'info', 'profile', 'metrics'.
    When A is singular (info > 0), returns x=None and metrics=None without raising.
    """
    A_f64 = _validate_square_matrix(A, "A")
    n = A_f64.shape[0]
    b_f64, b_is_1d = _validate_rhs(b, n, "b")
    align_b = _validate_bool_flag(page_align, "page_align")
    opts = _build_lu_options(
        nb=nb,
        s=s,
        scale_mode=scale_mode,
        crt_mode=crt_mode,
        panel_backend=panel_backend,
        trailing_backend=trailing_backend,
        lookahead=lookahead,
        gpu_min_trailing=gpu_min_trailing,
        tile_swizzle_log2=tile_swizzle_log2,
    )
    _resolve_ctx_ptr(ctx, opts.trailing_backend)
    lib = _solver_lib()
    solve_fn = _require_solver_symbol(lib, "ozaki_dgetrs")

    lu_out, ipiv, info, profile = _run_lu_factor(ctx, A_f64, opts, align_b)
    if info > 0:
        return {
            "x": None,
            "lu": lu_out,
            "ipiv": ipiv,
            "info": info,
            "profile": profile,
            "metrics": None,
        }

    b_2d = b_f64[:, None] if b_is_1d else b_f64
    nrhs = b_2d.shape[1]
    x_work = np.array(b_2d, dtype=np.float64, order="F")
    ld = max(1, n)
    _run_backsolve(
        lib, "ozaki_dgetrs", solve_fn, profile["actual_panel_backend"],
        n,
        nrhs,
        lu_out.ctypes.data_as(ct.POINTER(ct.c_double)),
        ld,
        ipiv.ctypes.data_as(ct.POINTER(ct.c_int)),
        x_work.ctypes.data_as(ct.POINTER(ct.c_double)),
        ld,
    )

    x_out = x_work[:, 0].copy() if b_is_1d else x_work
    metrics = lu_solve_metrics(A_f64, b_f64, x_out, lu=lu_out, ipiv=ipiv)
    return {
        "x": x_out,
        "lu": lu_out,
        "ipiv": ipiv,
        "info": 0,
        "profile": profile,
        "metrics": metrics,
    }


def hybrid_cholesky_factor(
    ctx,
    A,
    *,
    nb: int = 256,
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_LIMB16,
    panel_backend: str | int | None = "auto",
    trailing_backend: str | int | None = "metal",
    lookahead: bool = True,
    chol_mode: str | int = "gpu_dsyrk",
    syrk_leaf: int = 0,
    gpu_min_trailing: int = 128,
    tile_swizzle_log2: int = 0,
    page_align: bool = True,
) -> dict:
    """Compute hybrid CPU/GPU lower Cholesky factorization A = L*L^T via ozaki_metal_dpotrf.

    Returns dict with keys: 'L', 'info', 'profile'.
    Does not mutate caller's A; preserves strict upper triangle of A in returned 'L'.
    Non-SPD matrices return info > 0 without raising.
    With FAST/LIMB16, eligible GPU_DSYRK updates overlap the next CPU panel by default.
    Set lookahead=False to keep each GPU_DSYRK trailing update whole.
    """
    A_f64 = _validate_square_matrix(A, "A")
    align_b = _validate_bool_flag(page_align, "page_align")
    opts = _build_cholesky_options(
        nb=nb,
        s=s,
        scale_mode=scale_mode,
        crt_mode=crt_mode,
        panel_backend=panel_backend,
        trailing_backend=trailing_backend,
        lookahead=lookahead,
        chol_mode=chol_mode,
        syrk_leaf=syrk_leaf,
        gpu_min_trailing=gpu_min_trailing,
        tile_swizzle_log2=tile_swizzle_log2,
    )
    L_out, info, profile = _run_cholesky_factor(ctx, A_f64, opts, align_b)
    return {
        "L": L_out,
        "info": info,
        "profile": profile,
    }


def hybrid_cholesky_solve(
    ctx,
    A,
    b,
    *,
    nb: int = 256,
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_LIMB16,
    panel_backend: str | int | None = "auto",
    trailing_backend: str | int | None = "metal",
    lookahead: bool = True,
    chol_mode: str | int = "gpu_dsyrk",
    syrk_leaf: int = 0,
    gpu_min_trailing: int = 128,
    tile_swizzle_log2: int = 0,
    page_align: bool = True,
) -> dict:
    """Factor A = L*L^T and solve A*x = b via ozaki_metal_dpotrf + ozaki_dpotrs.

    Returns dict with keys: 'x', 'L', 'info', 'profile', 'metrics'.
    When A is not SPD (info > 0), returns x=None and metrics=None without raising.
    Lookahead defaults to True as in hybrid_cholesky_factor.
    """
    A_f64 = _validate_square_matrix(A, "A")
    n = A_f64.shape[0]
    b_f64, b_is_1d = _validate_rhs(b, n, "b")
    align_b = _validate_bool_flag(page_align, "page_align")
    opts = _build_cholesky_options(
        nb=nb,
        s=s,
        scale_mode=scale_mode,
        crt_mode=crt_mode,
        panel_backend=panel_backend,
        trailing_backend=trailing_backend,
        lookahead=lookahead,
        chol_mode=chol_mode,
        syrk_leaf=syrk_leaf,
        gpu_min_trailing=gpu_min_trailing,
        tile_swizzle_log2=tile_swizzle_log2,
    )
    _resolve_ctx_ptr(ctx, opts.trailing_backend)
    lib = _solver_lib()
    solve_fn = _require_solver_symbol(lib, "ozaki_dpotrs")

    L_out, info, profile = _run_cholesky_factor(ctx, A_f64, opts, align_b)
    if info > 0:
        return {
            "x": None,
            "L": L_out,
            "info": info,
            "profile": profile,
            "metrics": None,
        }

    b_2d = b_f64[:, None] if b_is_1d else b_f64
    nrhs = b_2d.shape[1]
    x_work = np.array(b_2d, dtype=np.float64, order="F")
    ld = max(1, n)
    _run_backsolve(
        lib, "ozaki_dpotrs", solve_fn, profile["actual_panel_backend"],
        n,
        nrhs,
        L_out.ctypes.data_as(ct.POINTER(ct.c_double)),
        ld,
        x_work.ctypes.data_as(ct.POINTER(ct.c_double)),
        ld,
    )

    x_out = x_work[:, 0].copy() if b_is_1d else x_work
    metrics = cholesky_solve_metrics(A_f64, b_f64, x_out, L=L_out)
    return {
        "x": x_out,
        "L": L_out,
        "info": 0,
        "profile": profile,
        "metrics": metrics,
    }


__all__ = [
    "OZAKI_BACKEND_ACCELERATE",
    "OZAKI_BACKEND_AUTO",
    "OZAKI_BACKEND_CPU_NEON",
    "OZAKI_BACKEND_CPU_SME_NEON",
    "OZAKI_BACKEND_METAL",
    "OZAKI_BACKEND_OPENBLAS",
    "OZAKI_CHOL_BLOCKED_SYRK",
    "OZAKI_CHOL_FULL_GEMM",
    "OZAKI_CHOL_GPU_DSYRK",
    "OZAKI_CRT_DF32",
    "OZAKI_CRT_EXACT_INT",
    "OZAKI_CRT_FIXED_MOD1_96",
    "OZAKI_CRT_FIXED_MOD1_128",
    "OZAKI_CRT_LIMB16",
    "OZAKI_SCALE_ACCU",
    "OZAKI_SCALE_FAST",
    "CHOL_MODE_MAP",
    "CHOL_MODE_NAMES",
    "PANEL_BACKEND_MAP",
    "TRAILING_BACKEND_MAP",
    "SolverOptions",
    "SolverProfile",
    "alloc_page_aligned_col_major",
    "bind_solver",
    "cholesky_solve_metrics",
    "hybrid_cholesky_factor",
    "hybrid_cholesky_solve",
    "hybrid_lu_factor",
    "hybrid_lu_solve",
    "lu_solve_metrics",
    "make_lu_matrix",
    "make_spd_matrix",
    "report_solver_profile",
    "solver_available",
]
