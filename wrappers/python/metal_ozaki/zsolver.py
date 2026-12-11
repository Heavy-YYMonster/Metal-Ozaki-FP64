"""Python bindings for the Phase 6 complex factorization and refinement APIs."""

from __future__ import annotations

import ctypes as ct
import math
import weakref

import numpy as np

from ._lib import OZAKI_MAX_MODULI, OZAKI_SCALE_FAST, _require_sme_neon
from ._metal_profile import (
    BACKEND_NAMES,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_CPU_SME_NEON,
    OZAKI_BACKEND_METAL,
    bounded_int,
)
from .api import _INT32_MAX, _contains_bool_in_sequence, _validate_real_scalar
from .zgemm import Complex64, OZAKI_Z2M_MAX_MODULI, OZAKI_ZGEMM_ALGO_2M, parse_zgemm_algo


class ZSolverOptions(ct.Structure):
    """C ABI mirror of ozaki_zsolver_options_t."""

    _fields_ = [
        ("nb", ct.c_int),
        ("s", ct.c_int),
        ("scale_mode", ct.c_int),
        ("zgemm_algo", ct.c_int),
        ("imbalance_delta_bits", ct.c_int),
        ("panel_backend", ct.c_int),
        ("trailing_backend", ct.c_int),
        ("lookahead", ct.c_int),
        ("her_leaf", ct.c_int),
        ("gpu_min_trailing", ct.c_int),
        ("tile_swizzle_log2", ct.c_int),
        ("pad0", ct.c_int),
    ]


class ZSolverProfile(ct.Structure):
    """C ABI mirror of ozaki_zsolver_profile_t."""

    _fields_ = [
        ("total_ms", ct.c_double),
        ("cpu_panel_ms", ct.c_double),
        ("cpu_swap_ms", ct.c_double),
        ("cpu_trsm_ms", ct.c_double),
        ("gpu_trailing_ms", ct.c_double),
        ("cpu_diag_herk_ms", ct.c_double),
        ("lookahead_overlap_ms", ct.c_double),
        ("trailing_gpu_calls", ct.c_int),
        ("trailing_cpu_calls", ct.c_int),
        ("effective_nb", ct.c_int),
        ("actual_s", ct.c_int),
        ("actual_panel_backend", ct.c_int),
        ("actual_trailing_backend", ct.c_int),
        ("fell_back_4m_calls", ct.c_int),
        ("pad0", ct.c_int),
    ]


class ZIROptions(ct.Structure):
    """C ABI mirror of ozaki_zir_options_t."""

    _fields_ = [
        ("solver_opts", ZSolverOptions),
        ("s_factor", ct.c_int),
        ("s_fallback", ct.c_int),
        ("max_iters", ct.c_int),
        ("target_hpl_err", ct.c_double),
        ("use_gpu_residual", ct.c_int),
    ]


class ZIRInfo(ct.Structure):
    """C ABI mirror of ozaki_zir_info_t."""

    _fields_ = [
        ("total_ms", ct.c_double),
        ("factor_ms", ct.c_double),
        ("solve_ms", ct.c_double),
        ("refine_ms", ct.c_double),
        ("fallback_ms", ct.c_double),
        ("final_hpl_err", ct.c_double),
        ("iterations", ct.c_int),
        ("used_s_factor", ct.c_int),
        ("fell_back_full_s", ct.c_int),
        ("factor_profile", ZSolverProfile),
    ]


for _abi_type, _expected_size in (
    (ZSolverOptions, 48),
    (ZSolverProfile, 88),
    (ZIROptions, 80),
    (ZIRInfo, 152),
):
    actual_size = ct.sizeof(_abi_type)
    if actual_size != _expected_size:
        raise RuntimeError(
            f"{_abi_type.__name__} ABI size mismatch: expected {_expected_size}, got {actual_size}"
        )


_COMPLEX_P = ct.POINTER(Complex64)
_INT_P = ct.POINTER(ct.c_int)
_NATIVE_F64 = np.dtype("=f8")
_NATIVE_C128 = np.dtype("=c16")
_BOUND_LIB_REF = None


def bind_zsolver(lib) -> None:
    """Bind available complex solver symbols, including on older library builds."""
    dims = [ct.c_int, ct.c_int]
    matrix = [_COMPLEX_P, ct.c_int]
    opts = ct.POINTER(ZSolverOptions)
    prof = ct.POINTER(ZSolverProfile)
    ir_opts = ct.POINTER(ZIROptions)
    ir_info = ct.POINTER(ZIRInfo)
    ir_args = [ct.c_void_p, *dims, *matrix, *matrix, ir_opts, ir_info]
    signatures = (
        ("ozaki_zsolver_options_init", [opts], None),
        ("ozaki_metal_zgetrf", [ct.c_void_p, *dims, *matrix, _INT_P, opts, _INT_P, prof], ct.c_int),
        ("ozaki_metal_zgetrs", [*dims, *matrix, _INT_P, *matrix], ct.c_int),
        ("ozaki_metal_zpotrf", [ct.c_void_p, ct.c_int, *matrix, opts, _INT_P, prof], ct.c_int),
        ("ozaki_metal_zpotrs", [*dims, *matrix, *matrix], ct.c_int),
        ("ozaki_zir_options_init", [ir_opts], None),
        ("ozaki_metal_zgesv_ir", ir_args, ct.c_int),
        ("ozaki_metal_zposv_ir", ir_args, ct.c_int),
    )
    for name, args, result in signatures:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = args
            fn.restype = result


def _zsolver_lib():
    from .metal import metal_lib

    global _BOUND_LIB_REF
    lib = metal_lib()
    cached = _BOUND_LIB_REF() if _BOUND_LIB_REF is not None else None
    if cached is not lib:
        bind_zsolver(lib)
        try:
            _BOUND_LIB_REF = weakref.ref(lib)
        except TypeError:
            _BOUND_LIB_REF = None
    return lib


def _require_zsolver_symbol(lib, name: str):
    fn = getattr(lib, name, None)
    if fn is None:
        raise NotImplementedError(
            f"libmetal_ozaki.dylib does not export {name!r}; rebuild with Phase 6 solver support."
        )
    return fn


def _validate_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _as_numeric_array(value, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a numeric array")
    if _contains_bool_in_sequence(value):
        raise TypeError(f"{name} must contain numeric values, not bool")
    array = np.asarray(value)
    if array.dtype.kind not in ("i", "u", "f", "c"):
        raise TypeError(f"{name} must have integer, real, or complex dtype, got {array.dtype}")
    return array


def _square_matrix(A) -> np.ndarray:
    a = _as_numeric_array(A, "A")
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A must be a square matrix, got shape {a.shape}")
    bounded_int(a.shape[0], "A dimension", 1, _INT32_MAX)
    return a


def _to_native_array(array, dtype, name, *, copy: bool) -> np.ndarray:
    if dtype.kind == "f" and array.dtype.kind == "c":
        raise TypeError(f"{name} has complex dtype, which cannot be converted to a real solver input")
    with np.errstate(over="ignore", invalid="ignore"):
        if copy:
            return np.array(array, dtype=dtype, order="F", copy=True)
        return np.require(array, dtype=dtype, requirements=("F", "ALIGNED"))


def _all_finite(array: np.ndarray) -> bool:
    # Keep the validation scratch bounded even for the large matrix entry points.
    cols_per_chunk = max(1, (1 << 20) // array.shape[0])
    return all(
        np.isfinite(array[:, col:col + cols_per_chunk]).all()
        for col in range(0, array.shape[1], cols_per_chunk)
    )


def _prepare_matrix(a, dtype, sym_pos: bool, *, copy: bool) -> np.ndarray:
    if sym_pos and a.dtype.kind == "c" and np.any(a.diagonal().imag != 0.0):
        raise ValueError("A must have a real diagonal for a Hermitian solve")
    a_f = _to_native_array(a, dtype, "A", copy=copy)
    if sym_pos:
        if not all(np.isfinite(a_f[j:, j]).all() for j in range(a_f.shape[1])):
            raise ValueError("A lower triangle, including the diagonal, must be finite")
    elif not _all_finite(a_f):
        raise ValueError("A must contain only finite active entries")
    return a_f


def _prepare_solve_inputs(A, b, *, sym_pos, dtype=None) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return native Fortran arrays and whether b was a vector."""
    sym_pos = _validate_bool(sym_pos, "sym_pos")
    a = _square_matrix(A)
    rhs = _as_numeric_array(b, "b")
    if rhs.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {rhs.shape}")
    if rhs.shape[0] != a.shape[0]:
        raise ValueError(f"b row count ({rhs.shape[0]}) must match A dimension ({a.shape[0]})")
    if np.shares_memory(a, rhs):
        raise ValueError("A and b must not overlap")

    vector_rhs = rhs.ndim == 1
    rhs = rhs[:, None] if vector_rhs else rhs
    bounded_int(rhs.shape[1], "b column count", 1, _INT32_MAX)

    if dtype is None:
        dtype = _NATIVE_C128 if "c" in (a.dtype.kind, rhs.dtype.kind) else _NATIVE_F64
    else:
        dtype = np.dtype(dtype).newbyteorder("=")
        if dtype not in (_NATIVE_F64, _NATIVE_C128):
            raise TypeError("solver dtype must be float64 or complex128")

    a_f = _prepare_matrix(a, dtype, sym_pos, copy=False)
    b_f = _to_native_array(rhs, dtype, "b", copy=True)
    if not _all_finite(b_f):
        raise ValueError("b must contain only finite active entries")
    return a_f, b_f, vector_rhs


_PANEL_BACKENDS = {
    "auto": OZAKI_BACKEND_AUTO,
    "cpu_neon": OZAKI_BACKEND_CPU_NEON,
    "sme_neon": OZAKI_BACKEND_CPU_SME_NEON,
}
_TRAILING_BACKENDS = {**_PANEL_BACKENDS, "metal": OZAKI_BACKEND_METAL}


def _parse_backend(value, name: str, names: dict[str, int]) -> int:
    if value is None:
        return OZAKI_BACKEND_AUTO
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a backend name or integer enum")
    if isinstance(value, str):
        kind = names.get(value.lower())
        if kind is not None:
            return kind
    elif isinstance(value, (int, np.integer)):
        if value in names.values():
            return int(value)
    else:
        raise TypeError(f"{name} must be a backend name or integer enum")
    raise ValueError(f"Unsupported {name} {value!r}, expected one of {tuple(names)}")


def _fill_solver_options(
    opts, *, nb=0, s=0, scale_mode=OZAKI_SCALE_FAST, zgemm_algo="auto",
    imbalance_delta_bits=12, panel_backend="auto", trailing_backend="auto",
    lookahead=True, her_leaf=0, gpu_min_trailing=256, tile_swizzle_log2=0,
) -> None:
    opts.nb = bounded_int(nb, "nb", 0)
    opts.zgemm_algo = parse_zgemm_algo(zgemm_algo, "zgemm_algo")
    max_s = OZAKI_Z2M_MAX_MODULI if opts.zgemm_algo == OZAKI_ZGEMM_ALGO_2M else OZAKI_MAX_MODULI
    opts.s = bounded_int(s, "s", 0, max_s)
    opts.scale_mode = bounded_int(scale_mode, "scale_mode", 0, 1)
    opts.imbalance_delta_bits = bounded_int(imbalance_delta_bits, "imbalance_delta_bits", 0)
    opts.panel_backend = _parse_backend(panel_backend, "panel_backend", _PANEL_BACKENDS)
    opts.trailing_backend = _parse_backend(trailing_backend, "trailing_backend", _TRAILING_BACKENDS)
    opts.lookahead = _validate_bool(lookahead, "lookahead")
    opts.her_leaf = bounded_int(her_leaf, "her_leaf", 0)
    opts.gpu_min_trailing = bounded_int(gpu_min_trailing, "gpu_min_trailing", 0)
    opts.tile_swizzle_log2 = bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)


def _require_solver_context(ctx):
    from .metal import MetalContext

    if ctx is None:
        return None
    if not isinstance(ctx, MetalContext):
        raise TypeError(f"ctx must be a MetalContext or None, got {type(ctx).__name__}")
    return ctx._require_open()


def _context_ptr(ctx, lib, opts):
    if ctx is None and opts.trailing_backend == OZAKI_BACKEND_METAL:
        raise ValueError("ctx must be an open MetalContext for trailing_backend='metal'")
    if opts.panel_backend == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(lib, "panel_backend")
    if opts.trailing_backend == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(lib, "trailing_backend")
    return _require_solver_context(ctx)


def _validate_target_hpl_err(value) -> float:
    try:
        target = _validate_real_scalar(value, "target_hpl_err")
    except OverflowError:
        raise ValueError("target_hpl_err must be finite and positive") from None
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_hpl_err must be finite and positive")
    return target


def _profile_dict(profile: ZSolverProfile) -> dict:
    result = {name: getattr(profile, name) for name, _ in profile._fields_ if name != "pad0"}
    for field in ("actual_panel_backend", "actual_trailing_backend"):
        backend = result[field]
        result[field + "_name"] = BACKEND_NAMES.get(backend, f"unknown({backend})")
    return result


def _factor(A, ctx, sym_pos: bool, solver_options: dict) -> dict:
    _require_solver_context(ctx)
    a = _prepare_matrix(_square_matrix(A), _NATIVE_C128, sym_pos, copy=True)
    lib = _zsolver_lib()
    name = "ozaki_metal_zpotrf" if sym_pos else "ozaki_metal_zgetrf"
    factor = _require_zsolver_symbol(lib, name)
    opts = ZSolverOptions()
    _require_zsolver_symbol(lib, "ozaki_zsolver_options_init")(ct.byref(opts))
    _fill_solver_options(opts, **solver_options)
    ptr = _context_ptr(ctx, lib, opts)

    n = a.shape[0]
    profile = ZSolverProfile()
    info = ct.c_int()
    array = a.ctypes.data_as(_COMPLEX_P)
    if sym_pos:
        rc = factor(ptr, n, array, n, ct.byref(opts), ct.byref(info), ct.byref(profile))
        result = {"L": a}
    else:
        ipiv = np.zeros(n, dtype=np.intc)
        rc = factor(ptr, n, n, array, n, ipiv.ctypes.data_as(_INT_P),
                    ct.byref(opts), ct.byref(info), ct.byref(profile))
        result = {"lu": a, "ipiv": ipiv}
    if rc < 0:
        raise RuntimeError(f"{name} failed (rc={rc})")
    result.update(info=rc if rc > 0 else info.value, profile=_profile_dict(profile))
    return result


def zlu_factor(A, *, ctx=None, **solver_options) -> dict:
    """Factor P @ A = L @ U, returning lu, zero-based ipiv, info and profile.

    With the default automatic backend, ctx=None uses the native CPU solver.
    A singular pivot is returned as positive LAPACK info.
    """
    return _factor(A, ctx, False, solver_options)


def zcholesky(A, *, ctx=None, **solver_options) -> dict:
    """Factor the Hermitian matrix defined by A's lower triangle.

    The returned L stores the factor in its lower triangle. A nonpositive
    leading minor is returned as positive LAPACK info.
    """
    return _factor(A, ctx, True, solver_options)


def zsolve(
    A, b, *, ctx=None, sym_pos=False, s_factor=0, s_fallback=0, max_iters=0,
    target_hpl_err=0.01, use_gpu_residual=False, return_info=False, **solver_options,
):
    """Solve A @ x = b with complex iterative refinement.

    For sym_pos=True, A supplies the lower triangle of a Hermitian matrix.
    Set s_factor (or its alias s) to select the primary factorization precision.
    Returns x with the shape of b, or (x, info) if return_info is True.
    """
    sym_pos = _validate_bool(sym_pos, "sym_pos")
    return_info = _validate_bool(return_info, "return_info")
    _require_solver_context(ctx)
    target = _validate_target_hpl_err(target_hpl_err)
    a, x, vector_rhs = _prepare_solve_inputs(A, b, sym_pos=sym_pos, dtype=_NATIVE_C128)
    lib = _zsolver_lib()
    name = "ozaki_metal_zposv_ir" if sym_pos else "ozaki_metal_zgesv_ir"
    solve = _require_zsolver_symbol(lib, name)

    opts = ZIROptions()
    _require_zsolver_symbol(lib, "ozaki_zir_options_init")(ct.byref(opts))
    _fill_solver_options(opts.solver_opts, **solver_options)
    factor_s = bounded_int(s_factor, "s_factor", 0, OZAKI_Z2M_MAX_MODULI)
    if opts.solver_opts.s:
        if factor_s and factor_s != opts.solver_opts.s:
            raise ValueError("s and s_factor specify different moduli counts")
        factor_s = opts.solver_opts.s
    fallback_s = bounded_int(s_fallback, "s_fallback", 0, OZAKI_Z2M_MAX_MODULI)
    if factor_s != 0 and not 8 <= factor_s <= OZAKI_Z2M_MAX_MODULI:
        raise ValueError("s_factor must be 0 or between 8 and 22")
    if 0 < fallback_s < 15:
        raise ValueError("s_fallback must be 0 or between 15 and 22")
    opts.s_factor = factor_s
    opts.s_fallback = fallback_s
    opts.max_iters = bounded_int(max_iters, "max_iters", 0, 64)
    opts.target_hpl_err = target
    opts.use_gpu_residual = _validate_bool(use_gpu_residual, "use_gpu_residual")
    ptr = _context_ptr(ctx, lib, opts.solver_opts)

    n, nrhs = x.shape
    info = ZIRInfo()
    rc = solve(ptr, n, nrhs, a.ctypes.data_as(_COMPLEX_P), n,
               x.ctypes.data_as(_COMPLEX_P), n, ct.byref(opts), ct.byref(info))
    if rc > 0:
        reason = "A is not Hermitian positive definite" if sym_pos else "A is singular"
        raise np.linalg.LinAlgError(f"{reason} (info={rc})")
    if rc < 0:
        raise RuntimeError(f"{name} failed (rc={rc})")

    result = x[:, 0] if vector_rhs else x
    if not return_info:
        return result
    info_dict = {field: getattr(info, field) for field, _ in info._fields_ if field != "factor_profile"}
    info_dict["factor_profile"] = _profile_dict(info.factor_profile)
    return result, info_dict


__all__ = [
    "ZSolverOptions", "ZSolverProfile", "ZIROptions", "ZIRInfo",
    "bind_zsolver", "zlu_factor", "zcholesky", "zsolve",
]
