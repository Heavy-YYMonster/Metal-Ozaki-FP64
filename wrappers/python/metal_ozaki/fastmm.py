"""Opt-in, lossless Metal FastMM for real and complex matrix products."""

from __future__ import annotations

import ctypes as ct
import math

import numpy as np

from ._lib import OZAKI_MAX_MODULI, OZAKI_ROW_MAJOR
from ._metal_profile import bounded_int
from .api import (
    _check_row_major_ld,
    _contains_bool_in_sequence,
    _prepare_output_c,
    _validate_real_scalar,
)
from .zgemm import (
    OZAKI_Z2M_MAX_MODULI,
    Complex64,
    infer_order_from_complex_c,
    prepare_complex_output_c,
    validate_complex_scalar,
)

OZAKI_FASTMM_ALGO_AUTO = 0
OZAKI_FASTMM_ALGO_WINOGRAD = 1
OZAKI_FASTMM_ALGO_SMIRNOV = 2
OZAKI_FASTMM_ALGO_WINO_SMIRNOV = 3

_ALGO_NAMES = {
    OZAKI_FASTMM_ALGO_AUTO: "auto",
    OZAKI_FASTMM_ALGO_WINOGRAD: "winograd",
    OZAKI_FASTMM_ALGO_SMIRNOV: "smirnov",
    OZAKI_FASTMM_ALGO_WINO_SMIRNOV: "wino_smirnov",
}
_ALGO_IDS = {name: value for value, name in _ALGO_NAMES.items()}
_NATIVE_ERRORS = {
    -1: "invalid input, non-finite value, or overlapping buffers",
    -2: "out of memory",
    -3: "Metal execution failed",
}


class SmirnovInfo(ct.Structure):
    _fields_ = [
        ("total_ms", ct.c_double),
        ("encode_ms", ct.c_double),
        ("uv_ms", ct.c_double),
        ("gemm_ms", ct.c_double),
        ("accum_ms", ct.c_double),
        ("crt_ms", ct.c_double),
        ("peak_scratch_bytes", ct.c_uint64),
        ("total_workspace_bytes", ct.c_uint64),
        ("tensor_rank", ct.c_int),
        ("odd_slices_used", ct.c_int),
        ("standard_slices_used", ct.c_int),
        ("group_batch_slices", ct.c_int),
        ("algo_used", ct.c_int),
        ("winograd_slices_used", ct.c_int),
    ]


if ct.sizeof(SmirnovInfo) != 88:
    raise RuntimeError(f"SmirnovInfo ABI size mismatch: expected 88, got {ct.sizeof(SmirnovInfo)}")


def bind_fastmm(lib) -> None:
    """Bind the available FastMM symbols on a Metal dylib."""
    for name, scalar in (
        ("ozaki_metal_dgemm_fastmm", ct.c_double),
        ("ozaki_metal_zgemm_2m_fastmm", Complex64),
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
            ptr = ct.POINTER(scalar)
            fn.argtypes = [
                ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
                scalar, ptr, ct.c_int, ptr, ct.c_int,
                scalar, ptr, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(SmirnovInfo),
            ]
            fn.restype = ct.c_int

    if hasattr(lib, "ozaki_smirnov_trim_workspace"):
        lib.ozaki_smirnov_trim_workspace.argtypes = [ct.c_void_p]
        lib.ozaki_smirnov_trim_workspace.restype = None
    if hasattr(lib, "ozaki_fastmm_algo_name"):
        lib.ozaki_fastmm_algo_name.argtypes = [ct.c_int]
        lib.ozaki_fastmm_algo_name.restype = ct.c_char_p


def _parse_algo(algo) -> int:
    if isinstance(algo, str):
        key = algo.strip().lower()
        if key in _ALGO_IDS:
            return _ALGO_IDS[key]
        raise ValueError(f"Unknown FastMM algorithm {algo!r}. Expected one of {tuple(_ALGO_IDS)}")
    return bounded_int(algo, "algo", OZAKI_FASTMM_ALGO_AUTO, OZAKI_FASTMM_ALGO_WINO_SMIRNOV)


def _matrix(raw, name: str) -> np.ndarray:
    if not isinstance(raw, np.ndarray) and _contains_bool_in_sequence(raw):
        raise TypeError(f"{name} must contain real or complex numbers, not bool")
    array = np.asarray(raw)
    if array.dtype.kind not in ("i", "u", "f", "c"):
        raise TypeError(f"{name} must have real or complex numeric dtype, got {array.dtype}")
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {array.shape}")
    for dim in array.shape:
        bounded_int(dim, f"{name} dimension", 0)
    return array


def _coefficient(value, name: str, use_complex: bool):
    if use_complex:
        scalar = validate_complex_scalar(value, name)
        components = (scalar.re, scalar.im)
    else:
        scalar = _validate_real_scalar(value, name)
        components = (scalar,)
    if not all(math.isfinite(x) for x in components):
        raise ValueError(f"{name} must be finite")
    return scalar, not any(components)


def _row_major_input(matrix: np.ndarray, dtype: np.dtype) -> tuple[np.ndarray, int]:
    rows, cols = matrix.shape
    stride0, stride1 = matrix.strides
    itemsize = dtype.itemsize
    if (matrix.dtype == dtype and matrix.flags.aligned
            and min(stride0, stride1) >= 0 and stride0 % itemsize == stride1 % itemsize == 0):
        ld = _check_row_major_ld(rows, cols, stride0 // itemsize, stride1 // itemsize)
        if ld is not None:
            return matrix, ld
    return np.require(matrix, dtype=dtype, requirements=("C", "A")), max(1, cols)


def gemm_fastmm(A, B, *, ctx=None, algo="auto", s=0, alpha=1.0, beta=0.0, C=None, return_info=False):
    """Compute ``alpha * A @ B + beta * C`` using the explicit Metal FastMM path.

    Complex inputs, coefficients, or output select lossless 2M complex GEMM.
    The default ``s=0`` selects 16 moduli for real GEMM or 18 for complex 2M.
    A supplied C must be a writable native float64 or complex128 BLAS view
    of the result shape. It is returned by identity. With ``return_info=True``
    return ``(C, info)`` where ``info`` contains the native profile fields.
    """
    from .metal import MetalContext, _infer_order_from_c, _validate_bool_flag, metal_lib

    report = _validate_bool_flag(return_info, "return_info")
    if ctx is not None:
        if not isinstance(ctx, MetalContext):
            raise TypeError("ctx must be a MetalContext or None")
        ctx._require_open()
    a = _matrix(A, "A")
    b = _matrix(B, "B")
    m, k = a.shape
    k_b, n = b.shape
    if k != k_b:
        raise ValueError(f"Incompatible FastMM shapes: A={a.shape}, B={b.shape}")
    if C is not None and not isinstance(C, np.ndarray):
        raise TypeError("C must be a writeable numpy.ndarray")

    complex_scalar = (complex, np.complexfloating, Complex64)
    use_complex = (a.dtype.kind == "c" or b.dtype.kind == "c"
                   or (C is not None and C.dtype.kind == "c")
                   or isinstance(alpha, complex_scalar) or isinstance(beta, complex_scalar))
    alpha_value, alpha_zero = _coefficient(alpha, "alpha", use_complex)
    beta_value, beta_zero = _coefficient(beta, "beta", use_complex)
    moduli = bounded_int(s, "s", 0, OZAKI_Z2M_MAX_MODULI if use_complex else OZAKI_MAX_MODULI)
    algo_id = _parse_algo(algo)

    product_active = m > 0 and n > 0 and k > 0 and not alpha_zero
    if C is not None and product_active:
        for name, operand in (("A", a), ("B", b)):
            if np.shares_memory(C, operand):
                raise RuntimeError(f"Output C overlaps active input {name} (in-place aliasing is forbidden)")

    lib = metal_lib()
    symbol = "ozaki_metal_zgemm_2m_fastmm" if use_complex else "ozaki_metal_dgemm_fastmm"
    fn = getattr(lib, symbol, None)
    if fn is None:
        raise NotImplementedError(f"FastMM requires {symbol!r} in libmetal_ozaki.dylib. Rebuild with FastMM support.")
    if getattr(fn, "argtypes", None) is None:
        bind_fastmm(lib)

    if use_complex:
        order = OZAKI_ROW_MAJOR if C is None else infer_order_from_complex_c(C)
        output, ldc = prepare_complex_output_c(C, m, n, beta_value, order)
        dtype = np.dtype(np.complex128)
        ptr = ct.POINTER(Complex64)
    else:
        order = OZAKI_ROW_MAJOR if C is None else _infer_order_from_c(C)
        output, ldc = _prepare_output_c(C, m, n, beta_value, order)
        dtype = np.dtype(np.float64)
        ptr = ct.POINTER(ct.c_double)

    if product_active:
        a_work, lda = _row_major_input(a, dtype)
        b_work, ldb = _row_major_input(b, dtype)
        a_ptr = a_work.ctypes.data_as(ptr)
        b_ptr = b_work.ctypes.data_as(ptr)
    else:
        a_ptr, lda = None, max(1, k)
        b_ptr, ldb = None, max(1, n)
    c_work = output
    if order != OZAKI_ROW_MAJOR:
        c_work = np.empty((m, n), dtype=dtype) if beta_zero else np.array(output, order="C")
        ldc = max(1, n)
    info = SmirnovInfo() if report else None
    args = (
        m, n, k, alpha_value, a_ptr, lda, b_ptr, ldb,
        beta_value, c_work.ctypes.data_as(ptr), ldc,
        moduli, algo_id, ct.byref(info) if info is not None else None,
    )
    if ctx is None:
        with MetalContext() as temporary:
            rc = fn(temporary._require_open(), *args)
    else:
        rc = fn(ctx._require_open(), *args)
    if rc != 0:
        reason = _NATIVE_ERRORS.get(rc, "unexpected native status")
        raise RuntimeError(f"{symbol} failed (rc={rc}, {reason})")
    if c_work is not output:
        np.copyto(output, c_work)
    if info is None:
        return output
    fields = {name: getattr(info, name) for name, _ in SmirnovInfo._fields_}
    fields["algo_name"] = _ALGO_NAMES.get(info.algo_used, "unknown")
    return output, fields


__all__ = [
    "OZAKI_FASTMM_ALGO_AUTO",
    "OZAKI_FASTMM_ALGO_WINOGRAD",
    "OZAKI_FASTMM_ALGO_SMIRNOV",
    "OZAKI_FASTMM_ALGO_WINO_SMIRNOV",
    "SmirnovInfo",
    "gemm_fastmm",
]
