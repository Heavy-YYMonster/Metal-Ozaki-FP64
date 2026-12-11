"""Phase 7 real and Phase 8 complex mixed-precision Metal solvers."""

from __future__ import annotations

from contextlib import nullcontext
import ctypes as ct
import weakref

import numpy as np

from . import metal as _metal_mod
from ._metal_profile import OZAKI_BACKEND_AUTO
from .solver import SolverOptions, _validate_bool_flag
from .zgemm import Complex64
from .zsolver import ZSolverOptions, _prepare_solve_inputs, _validate_target_hpl_err


_PRECISIONS = {
    "auto": 0,
    "fp16": 1,
    "bf16": 2,
    "fp32": 3,
    "stage2": 4,
    "stage3": 5,
    "fp8": 6,
}
_OPTION_FIELDS = [
    ("stage1_prec", ct.c_int),
    ("stage2_s", ct.c_int),
    ("stage3_s", ct.c_int),
    ("max_krylov_iters", ct.c_int),
    ("nb", ct.c_int),
    ("disable_stage1", ct.c_int),
    ("target_hpl_err", ct.c_double),
    ("disable_stage2", ct.c_int),
]
_INFO_FIELDS = [
    ("total_ms", ct.c_double),
    ("stage1_factor_ms", ct.c_double),
    ("stage1_krylov_ms", ct.c_double),
    ("stage2_ms", ct.c_double),
    ("stage3_ms", ct.c_double),
    ("final_hpl_err", ct.c_double),
    ("gpu_trailing_ms", ct.c_double),
    ("cpu_panel_ms", ct.c_double),
    ("cpu_trsm_ms", ct.c_double),
    ("cpu_swap_ms", ct.c_double),
    ("lookahead_overlap_ms", ct.c_double),
    ("krylov_iters", ct.c_int),
    ("stage_used", ct.c_int),
    ("stage1_prec_used", ct.c_int),
    ("escalated_1_to_2", ct.c_int),
    ("escalated_2_to_3", ct.c_int),
    ("escalate_reason", ct.c_int),
]


class MxpOptions(ct.Structure):
    """C ABI mirror of ozaki_mxp_options_t."""

    _fields_ = _OPTION_FIELDS + [("solver_opts", SolverOptions)]


class ZMxpOptions(ct.Structure):
    """C ABI mirror of ozaki_zmxp_options_t."""

    _fields_ = _OPTION_FIELDS + [
        ("zgemm_mode", ct.c_int),
        ("solver_opts", ZSolverOptions),
    ]


class MxpInfo(ct.Structure):
    """C ABI mirror of ozaki_mxp_info_t."""

    _fields_ = _INFO_FIELDS


class ZMxpInfo(ct.Structure):
    """C ABI mirror of ozaki_zmxp_info_t."""

    _fields_ = _INFO_FIELDS + [
        ("gpu_3m_calls", ct.c_int),
        ("gpu_4m_calls", ct.c_int),
    ]


for _struct, _expected_size in (
    (MxpOptions, 80), (MxpInfo, 112), (ZMxpOptions, 88), (ZMxpInfo, 120),
):
    if ct.sizeof(_struct) != _expected_size:
        raise RuntimeError(
            f"{_struct.__name__} ABI size mismatch: expected {_expected_size}, got {ct.sizeof(_struct)}"
        )


def bind_mxp(lib) -> None:
    """Bind the available real and complex MxP symbols independently."""
    p = ct.POINTER
    for prefix, family, scalar, options, info in (
        ("d", "mxp", ct.c_double, MxpOptions, MxpInfo),
        ("z", "zmxp", Complex64, ZMxpOptions, ZMxpInfo),
    ):
        options_init = getattr(lib, f"ozaki_{family}_options_init", None)
        if options_init is not None:
            options_init.argtypes = [p(options)]
            options_init.restype = None

        trim = getattr(lib, f"ozaki_{family}_trim_workspace", None)
        if trim is not None:
            trim.argtypes = [ct.c_void_p]
            trim.restype = None

        for op in ("gesv", "posv"):
            fn = getattr(lib, f"ozaki_metal_{prefix}{op}_mxp", None)
            if fn is not None:
                fn.argtypes = [
                    ct.c_void_p, ct.c_int, ct.c_int, p(scalar), ct.c_int,
                    p(scalar), ct.c_int, p(options), p(info),
                ]
                fn.restype = ct.c_int


_BOUND_LIB_REF = None


def _mxp_lib():
    global _BOUND_LIB_REF
    lib = _metal_mod.metal_lib()
    cached = _BOUND_LIB_REF() if _BOUND_LIB_REF is not None else None
    if cached is not lib:
        bind_mxp(lib)
        try:
            _BOUND_LIB_REF = weakref.ref(lib)
        except TypeError:
            _BOUND_LIB_REF = None
    return lib


def _require_mxp_symbol(lib, name: str):
    fn = getattr(lib, name, None)
    if fn is None:
        raise NotImplementedError(
            f"libmetal_ozaki.dylib does not export {name!r}; rebuild with Phase 7/8 MxP support."
        )
    return fn


def solve_mxp(
    A,
    b,
    *,
    ctx: _metal_mod.MetalContext | None = None,
    sym_pos: bool = False,
    prec: str = "auto",
    target_hpl_err: float = 0.01,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float | int]]:
    """Solve A @ x = b with the three-stage mixed-precision Metal solver.

    A must be square. b can be a vector or a matrix of right-hand sides.
    With sym_pos=True, the solver uses the lower triangle of a symmetric
    or Hermitian positive-definite A. A and b are preserved.

    The result uses complex128 if either input is complex, and float64
    otherwise. With return_info=True, return (x, info), where info includes
    the native stage_used and stage1_prec_used codes. The requested precision
    can be auto, fp16, bf16, fp32, fp8, stage2, or stage3.
    For matrices smaller than 100 rows, Stage 1 uses the larger of
    target_hpl_err and 1 / N as its HPL tolerance.
    """
    sym_pos = _validate_bool_flag(sym_pos, "sym_pos")
    return_info = _validate_bool_flag(return_info, "return_info")
    if not isinstance(prec, str):
        raise TypeError("prec must be a precision name")
    precision = _PRECISIONS.get(prec.lower())
    if precision is None:
        raise ValueError(f"Unknown prec {prec!r}; expected one of {tuple(_PRECISIONS)}")
    target = _validate_target_hpl_err(target_hpl_err)
    if ctx is not None:
        if not isinstance(ctx, _metal_mod.MetalContext):
            raise TypeError("ctx must be a MetalContext or None")
        ctx._require_open()

    a_f, b_f, vector_rhs = _prepare_solve_inputs(A, b, sym_pos=sym_pos)
    if a_f.dtype.kind == "c":
        prefix, family = "z", "zmxp"
        opts, info = ZMxpOptions(), ZMxpInfo()
        data_p = ct.POINTER(Complex64)
    else:
        prefix, family = "d", "mxp"
        opts, info = MxpOptions(), MxpInfo()
        data_p = ct.POINTER(ct.c_double)

    op = "posv" if sym_pos else "gesv"
    symbol = f"ozaki_metal_{prefix}{op}_mxp"
    lib = _mxp_lib()
    solve = _require_mxp_symbol(lib, symbol)
    _require_mxp_symbol(lib, f"ozaki_{family}_options_init")(ct.byref(opts))
    opts.stage1_prec = precision
    opts.target_hpl_err = target

    n, nrhs = b_f.shape
    ld = max(1, n)
    with (_metal_mod.MetalContext() if ctx is None else nullcontext(ctx)) as active_ctx:
        if getattr(active_ctx, "profile", "performance") != "performance":
            # Permit the native workspace-budget fallback to run on CPU.
            opts.solver_opts.trailing_backend = OZAKI_BACKEND_AUTO
        rc = solve(
            active_ctx._require_open(), n, nrhs,
            a_f.ctypes.data_as(data_p), ld, b_f.ctypes.data_as(data_p), ld,
            ct.byref(opts), ct.byref(info),
        )
    if rc > 0:
        if sym_pos:
            raise np.linalg.LinAlgError(f"leading principal minor {rc} is not positive definite")
        raise np.linalg.LinAlgError(f"matrix is singular at pivot {rc}")
    if rc == -2:
        raise MemoryError(f"{symbol} could not allocate solver workspace")
    if rc < 0:
        raise RuntimeError(f"{symbol} failed with rc={rc}")

    x = b_f[:, 0] if vector_rhs else b_f
    if return_info:
        return x, {name: getattr(info, name) for name, _ in info._fields_}
    return x


__all__ = ["solve_mxp"]
