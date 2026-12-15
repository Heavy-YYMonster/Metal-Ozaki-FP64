"""Validation and zero-copy NumPy layouts shared by real and complex operations."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
import math
from operator import index
import os

import numpy as np

from . import _abi as abi
from ._abi import (
    Complex64, OZAKI_COL_MAJOR, OZAKI_CONJ_TRANS, OZAKI_NO_TRANS, OZAKI_ROW_MAJOR,
    OZAKI_TRANS, OZAKI_Z2M_MAX_MODULI, OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M,
)

_INT32_MAX = 2**31 - 1
_NATIVE_F64 = np.dtype("=f8")
_NATIVE_C128 = np.dtype("=c16")


def _is_integer(value):
    # np.timedelta64 inherits np.integer but its units are not BLAS parameters.
    if isinstance(value, np.generic):
        return value.dtype.kind in ("i", "u")
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value):
    if isinstance(value, np.generic):
        return value.dtype.kind in ("i", "u", "f")
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def bounded_int(value, name, lo, hi=2**31-1):
    if isinstance(value, (bool, np.generic)) and not _is_integer(value):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    try:
        value = index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return value


def _validate_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _validate_real_scalar(value, name: str) -> float:
    if not _is_real(value):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def validate_complex_scalar(value, name: str) -> Complex64:
    if isinstance(value, Complex64):
        return Complex64(float(value.re), float(value.im))
    if _is_real(value):
        return Complex64(float(value), 0.0)
    if isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        return Complex64(float(c.real), float(c.imag))
    raise TypeError(f"{name} must be a real or complex number, got {type(value).__name__}")


def enum(value, name: str, choices, *, allow_none=False):
    if allow_none and value is None:
        return 0
    if isinstance(value, str):
        key = value.lower()
        if key in choices:
            return choices[key]
    elif _is_integer(value):
        if value in choices.values():
            return int(value)
    else:
        raise TypeError(f"{name} must be a name or integer enum, got {type(value).__name__}")
    raise ValueError(f"Unknown {name} {value!r}, expected one of {tuple(choices)}")


def parse_zgemm_algo(value, name="algo"):
    if isinstance(value, str):
        value = value.strip()
    return enum(value, name, abi.ZGEMM_ALGO_MAP)


def _parse_order(order):
    return enum(order, "order", {"c": OZAKI_ROW_MAJOR, "f": OZAKI_COL_MAJOR})


def _parse_trans(trans, name):
    if isinstance(trans, (bool, np.bool_)):
        return bool(trans)
    if not _is_integer(trans):
        raise TypeError(f"{name} must be bool or a transpose enum")
    if trans not in (OZAKI_NO_TRANS, OZAKI_TRANS):
        raise ValueError(f"{name} must be bool, OZAKI_NO_TRANS, or OZAKI_TRANS")
    return trans == OZAKI_TRANS


def parse_complex_trans_conj(trans, conj, trans_name, conj_name):
    conj = _validate_bool(conj, conj_name)
    if isinstance(trans, str):
        trans = enum(trans.strip(), trans_name, {
            "n": OZAKI_NO_TRANS, "no_trans": OZAKI_NO_TRANS, "notrans": OZAKI_NO_TRANS,
            "t": OZAKI_TRANS, "trans": OZAKI_TRANS, "c": OZAKI_CONJ_TRANS,
            "h": OZAKI_CONJ_TRANS, "conj_trans": OZAKI_CONJ_TRANS, "conjtrans": OZAKI_CONJ_TRANS,
        })
    if _is_integer(trans) and trans == OZAKI_CONJ_TRANS:
        if conj:
            raise ValueError(f"Cannot combine {trans_name}=ConjTrans with {conj_name}=True")
        return True, True
    return _parse_trans(trans, trans_name), conj


def _contains_bool_in_sequence(obj) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == object:
            return any(_contains_bool_in_sequence(item) for item in obj.flat)
        return False
    if isinstance(obj, memoryview):
        return obj.format == "?"
    if isinstance(obj, (str, bytes, bytearray, range)):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool_in_sequence(item) for item in obj)
    return False


def _as_numeric_array(raw, name, *, real=False):
    # Validate before coercion. A mixed Python list can otherwise hide booleans.
    if isinstance(raw, (str, bytes, bytearray)) or _contains_bool_in_sequence(raw):
        raise TypeError(f"{name} must contain numeric values, not bool or text")
    arr = np.asarray(raw)
    if real and arr.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"{name} must have real numeric dtype, got {arr.dtype}")
    if arr.dtype.kind not in ("i", "u", "f", "c"):
        raise TypeError(f"{name} must have integer, real, or complex dtype, got {arr.dtype}")
    return arr


def _strides(arr, name):
    if arr.size and arr.ctypes.data % 8:
        raise ValueError(f"{name} data pointer is not 8-byte aligned")
    if min(arr.strides) < 0:
        raise ValueError(f"{name} has negative stride {arr.strides}")
    if any(s % arr.itemsize for s in arr.strides):
        raise ValueError(f"{name} has non-{arr.itemsize}-byte-aligned stride {arr.strides}")
    return tuple(s // arr.itemsize for s in arr.strides)


def _check_row_major_ld(rows, cols, e0, e1):
    if rows == 0 or cols == 0:
        return max(1, cols)
    if cols > 1 and e1 != 1:
        return None
    if rows == 1:
        return cols
    return e0 if cols <= e0 <= _INT32_MAX else None


def _leading_dimensions(arr, name):
    rows, cols = arr.shape[-2:]
    # For native doubles and complex pairs, aligned C order fixes every stride
    # unless an axis is empty or a singleton. Those axes still need validation.
    if arr.flags.c_contiguous and arr.flags.aligned and min(arr.shape) > 1 and cols <= _INT32_MAX:
        return cols, None
    er, ec = _strides(arr, name)[-2:]
    if not arr.size:
        return max(1, cols), max(1, rows)
    return _check_row_major_ld(rows, cols, er, ec), _check_row_major_ld(cols, rows, ec, er)


def _check_output(c, dtype, name, ndim):
    if not isinstance(c, np.ndarray):
        raise TypeError(f"{name} must be a writeable {dtype.name} numpy.ndarray")
    if c.dtype != dtype:
        raise ValueError(f"{name} must have native {dtype.name} dtype, got {c.dtype}")
    if not c.flags.writeable:
        raise ValueError(f"{name} must be writeable")
    if c.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array, got shape {c.shape}")


def output_order(c, order, dtype=_NATIVE_F64, *, batched=False):
    if order is not None:
        return _parse_order(order)
    if c is None:
        return OZAKI_ROW_MAJOR
    name = "C_batch" if batched else "C"
    _check_output(c, dtype, name, 3 if batched else 2)
    row, col = _leading_dimensions(c, name)
    if col and (not row or (c.flags.f_contiguous and not c.flags.c_contiguous)):
        return OZAKI_COL_MAJOR
    if row:
        return OZAKI_ROW_MAJOR
    raise ValueError(f"{name} does not have a valid RowMajor or ColMajor BLAS layout")


def _prepare_input_operand(raw, trans, c_order, name, *, dtype=_NATIVE_F64, conj=False, batched=False):
    """Return the original view, native view, logical shape, transform and ld.

    Normalize array protocols once. Keep the original storage for output alias
    checks even if a dtype conversion or standalone conjugation requires a copy.
    """
    source = arr = _as_numeric_array(raw, name, real=dtype == _NATIVE_F64)
    ndim = 3 if batched else 2
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array, got shape {arr.shape}")
    if max(arr.shape) > _INT32_MAX:
        raise ValueError(f"{name} dimensions {arr.shape} exceed int32 limit")
    col = c_order == OZAKI_COL_MAJOR
    if arr.dtype != dtype:
        if col and batched:
            arr = np.ascontiguousarray(arr.swapaxes(-1, -2), dtype=dtype).swapaxes(-1, -2)
        else:
            arr = np.array(arr, dtype=dtype, order="F" if col else "C")
    op = arr.swapaxes(-1, -2) if trans else arr
    row_ld, col_ld = _leading_dimensions(op, name)
    direct, flipped = (col_ld, row_ld) if col else (row_ld, col_ld)
    if direct and not conj:
        return source, op, op.shape[-2:], OZAKI_NO_TRANS, direct
    if flipped:
        return source, op, op.shape[-2:], OZAKI_CONJ_TRANS if conj else OZAKI_TRANS, flipped
    if direct:
        packed = np.conj(op, order="F" if col else "C")
        return source, packed, op.shape[-2:], OZAKI_NO_TRANS, max(1, op.shape[-2 if col else -1])
    raise ValueError(f"{name} view with shape={op.shape} does not have a valid BLAS C or F leading dimension")


def _prepare_output_c(c, m, n, beta, c_order, *, dtype=_NATIVE_F64, batch=None):
    batched = batch is not None
    shape = (batch, m, n) if batched else (m, n)
    name = "C_batch" if batched else "C"
    col = c_order == OZAKI_COL_MAJOR
    if c is None:
        if all(shape) and not is_zero(beta):
            raise ValueError(f"{name} must be provided when beta != 0.0")
        if col and batched:
            c = np.zeros((batch, n, m), dtype=dtype).swapaxes(-1, -2)
        else:
            c = np.zeros(shape, dtype=dtype, order="F" if col else "C")
        return c, max(1, m if col else n)

    _check_output(c, dtype, name, len(shape))
    if c.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {c.shape}")
    ld = _leading_dimensions(c, name)[int(col)]
    if ld is None:
        raise ValueError(f"{name} does not have a valid {'ColMajor' if col else 'RowMajor'} BLAS layout")
    if batched:
        outer, inner = (n, m) if col else (m, n)
        stride = c.strides[0] // c.itemsize
        if _strided_batch_slices_overlap(batch, outer, inner, ld, stride):
            raise ValueError("C_batch has overlapping active output slices")
    return c, ld


def is_zero(value):
    if isinstance(value, Complex64):
        return value.re == 0.0 and value.im == 0.0
    return value == 0.0


def check_overlap(c, operand, name):
    if np.shares_memory(c, operand):
        raise RuntimeError(f"Output C overlaps active input {name} (in-place aliasing is forbidden)")


def _min_pos_mult_in_mod_range(a: int, m: int, lo: int, hi: int) -> int | None:
    """Return smallest integer x >= 1 with (a * x) % m in [lo, hi], or None if impossible.

    Requires m > 0 and 0 <= lo <= hi < m. Exact O(log m) Euclidean reduction.
    """
    a %= m
    if a == 0:
        return 1 if lo == 0 else None
    if lo == 0:
        best = m // math.gcd(a, m)
        if hi >= 1:
            sub = _min_pos_mult_in_mod_range(a, m, 1, hi)
            if sub is not None and sub < best:
                return sub
        return best

    k0 = (lo + a - 1) // a
    if k0 * a <= hi:
        return k0

    lo_r = lo % a
    hi_r = hi % a
    y = _min_pos_mult_in_mod_range(m, a, a - hi_r, a - lo_r)
    if y is None:
        return None
    return (m * y + lo + a - 1) // a


def _strided_batch_slices_overlap(batch: int, outer: int, inner: int, ld: int, elem_stride: int) -> bool:
    """Return True iff any two distinct strided batch slices in [0, batch) share an active element."""
    if batch <= 1 or outer <= 0 or inner <= 0:
        return False
    if elem_stride == 0:
        return True
    slice_span = (outer - 1) * ld + inner
    if elem_stride >= slice_span:
        return False
    if elem_stride < inner:
        return True

    max_d = min(batch - 1, (slice_span - 1) // elem_stride)
    if max_d < 1:
        return False

    last_start = (outer - 1) * ld
    d_last = (last_start + elem_stride - 1) // elem_stride
    if 1 <= d_last <= max_d and d_last * elem_stride < slice_span:
        return True

    if outer <= 1 or last_start <= 0:
        return False
    max_d1 = min(batch - 1, (last_start - 1) // elem_stride)
    if max_d1 < 1:
        return False

    d1 = _min_pos_mult_in_mod_range(elem_stride, ld, 0, inner - 1)
    if d1 is not None and d1 <= max_d1:
        return True
    if inner > 1:
        d2 = _min_pos_mult_in_mod_range(elem_stride, ld, ld - inner + 1, ld - 1)
        if d2 is not None and d2 <= max_d1:
            return True
    return False


def _same_ld_slices_overlap(base0: int, base1: int, outer: int, inner: int, ld: int) -> bool:
    """Return True iff two 2D float64 slices with identical (outer, inner, ld) share any byte."""
    if outer <= 0 or inner <= 0:
        return False
    if base1 < base0:
        base0, base1 = base1, base0
    span_bytes = ((outer - 1) * ld + inner) * 8
    diff = base1 - base0
    if diff >= span_bytes:
        return False
    stride_bytes = ld * 8
    inner_bytes = inner * 8
    q = diff // stride_bytes
    r = diff % stride_bytes
    if q < outer and r < inner_bytes:
        return True
    if (q + 1) < outer and (r + inner_bytes) > stride_bytes:
        return True
    return False


def _validate_batch_container(value, name: str) -> None:
    if isinstance(value, np.ndarray):
        if value.ndim != 3:
            raise ValueError(f"{name} ndarray must be 3D (batch, rows, cols), got shape {value.shape}")
        return
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a 3D numpy.ndarray or sequence of 2D matrices, got {type(value).__name__}")


def _check_disjoint_c_views(c_views, M, N, ldc, c_order, copied):
    if not c_views or M == 0 or N == 0:
        return
    outer, inner = (M, N) if c_order == OZAKI_ROW_MAJOR else (N, M)
    span_bytes = ((outer - 1) * ldc + inner) * 8
    entries = sorted((v.ctypes.data, idx) for idx, v in enumerate(c_views))
    # Native overlap checks see only the converted buffers. Test each original
    # view against output slices whose byte spans intersect it, including
    # outputs in other batches. np.shares_memory ignores unused padding.
    for source, name in copied:
        lo, hi = np.lib.array_utils.byte_bounds(source)
        start = bisect_right(entries, (int(lo) - span_bytes, len(entries)))
        for j in range(start, len(entries)):
            base, idx = entries[j]
            if base >= hi:
                break
            check_overlap(c_views[idx], source, name)
    n_views = len(entries)
    for i in range(n_views):
        start0, idx0 = entries[i]
        end0 = start0 + span_bytes
        for j in range(i + 1, n_views):
            start1, idx1 = entries[j]
            if start1 >= end0:
                break
            if _same_ld_slices_overlap(start0, start1, outer, inner, ldc):
                raise ValueError(
                    f"C_batch[{idx0}] and C_batch[{idx1}] have overlapping active output elements "
                    f"(base {start0:#x} vs {start1:#x}, outer={outer}, inner={inner}, ld={ldc})"
                )


def resolve_prepared_complex_s(algo: int, s: int) -> tuple[int, int]:
    """Mirror C++ z_resolve_options (s_2m, s_4m) resolution for PreparedBComplex."""
    if algo == OZAKI_ZGEMM_ALGO_2M:
        s_2m = 18 if s == 0 else s
        s_4m = 0
        return s_2m, s_4m
    if algo == OZAKI_ZGEMM_ALGO_4M:
        return 0, (16 if s == 0 else s)
    if s > OZAKI_Z2M_MAX_MODULI:
        return 0, s
    s_2m = 18 if s == 0 else s
    s_4m = 16 if (s == 0 or s <= 18) else min(s, 24)
    return s_2m, s_4m


def _square_matrix(A, *, allow_empty=False) -> np.ndarray:
    a = _as_numeric_array(A, "A")
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A must be a square matrix, got shape {a.shape}")
    bounded_int(a.shape[0], "A dimension", 0 if allow_empty else 1, _INT32_MAX)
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
    cols_per_chunk = max(1, (1 << 20) // max(1, array.shape[0]))
    return all(
        np.isfinite(array[:, col:col + cols_per_chunk]).all()
        for col in range(0, array.shape[1], cols_per_chunk)
    )


def check_matrix_finite(a, sym_pos, *, lapack_diagonal=False):
    if not sym_pos:
        if not _all_finite(a):
            raise ValueError("A must contain only finite active entries")
        return
    # POTRF reports the first nonpositive or NaN pivot as LAPACK info.
    # Positive infinity would instead produce a successful, unusable factor.
    if lapack_diagonal and np.isposinf(a.diagonal().real).any():
        raise ValueError("A lower triangle must not contain positive infinity")
    offset = int(lapack_diagonal)
    if not all(np.isfinite(a[j + offset:, j]).all() for j in range(a.shape[1])):
        raise ValueError("A lower triangle must contain finite active entries")


def _prepare_matrix(a, dtype, sym_pos: bool, *, copy: bool, lapack_diagonal=False) -> np.ndarray:
    if sym_pos and a.dtype.kind == "c" and np.any(a.diagonal().imag != 0.0):
        raise ValueError("A must have a real diagonal for a Hermitian solve")
    a_f = _to_native_array(a, dtype, "A", copy=copy)
    check_matrix_finite(a_f, sym_pos, lapack_diagonal=lapack_diagonal)
    return a_f


def _prepare_solve_inputs(A, b, *, sym_pos, dtype=None, allow_empty=False) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return native Fortran arrays and whether b was a vector."""
    sym_pos = _validate_bool(sym_pos, "sym_pos")
    a = _square_matrix(A, allow_empty=allow_empty)
    rhs = _as_numeric_array(b, "b")
    if rhs.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {rhs.shape}")
    if rhs.shape[0] != a.shape[0]:
        raise ValueError(f"b row count ({rhs.shape[0]}) must match A dimension ({a.shape[0]})")
    if np.shares_memory(a, rhs):
        raise ValueError("A and b must not overlap")

    vector_rhs = rhs.ndim == 1
    rhs = rhs[:, None] if vector_rhs else rhs
    bounded_int(rhs.shape[1], "b column count", 0 if allow_empty else 1, _INT32_MAX)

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


def _validate_target_hpl_err(value) -> float:
    try:
        target = _validate_real_scalar(value, "target_hpl_err")
    except OverflowError:
        raise ValueError("target_hpl_err must be finite and positive") from None
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_hpl_err must be finite and positive")
    return target


def _validate_ipiv(ipiv, n: int) -> np.ndarray:
    if isinstance(ipiv, (bool, np.bool_, str, bytes, bytearray)):
        raise TypeError(f"ipiv must be a 1D integer array, got {type(ipiv).__name__}")
    if isinstance(ipiv, np.ndarray):
        arr = ipiv
    else:
        if _contains_bool_in_sequence(ipiv):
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
        if min_v < 0 or max_v >= n or np.any(arr < np.arange(n)):
            raise ValueError(f"0-based pivots must satisfy i <= ipiv[i] < {n}")
    return np.ascontiguousarray(arr, dtype=np.intp)


def _page_size() -> int:
    try:
        ps = int(os.sysconf("SC_PAGESIZE"))
    except (AttributeError, OSError, ValueError):
        ps = 16384
    if ps <= 0 or ps % 8 != 0:
        ps = 16384
    return ps


def alloc_page_aligned_col_major(A_f64, *, page_align=True, page_size=None):
    """Return a square working matrix, its padded leading dimension and backing storage."""
    a = _as_numeric_array(A_f64, "A", real=True)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a square matrix")
    n = bounded_int(a.shape[0], "A dimension", 0)
    aligned = _validate_bool(page_align, "page_align")
    if not n:
        return np.empty((0, 0), dtype=np.float64, order="F"), 1, None
    ps = _page_size() if page_size is None else bounded_int(page_size, "page_size", 8)
    if ps % 8:
        raise ValueError(f"page_size must be a multiple of 8 bytes, got {ps}")
    step = ps // math.gcd(ps, n * 8) if aligned else 1
    ld = bounded_int(((n + step - 1) // step) * step, "lda", 1)
    span = ld * n * 8
    # An 8-byte offset exercises the staging path when NoCopy is disabled.
    raw = np.empty(span + ps + 8, dtype=np.uint8)
    offset = (-raw.ctypes.data) % ps + (0 if aligned else 8)
    work = raw[offset:offset + span].view(np.float64).reshape((ld, n), order="F")
    work[:n] = a
    work[n:] = 0
    return work, ld, raw


_MAX_TIMELINE_EVENT_CAPACITY = 65536
_MIN_FULL_MATRIX_TIMELINE_CAPACITY = 256
_PROFILE_3D_BLOCK_THRESHOLD = {
    "performance": 8192,
    "balanced": 4096,
    "background": 2048,
}


def _parse_large_block_dim_env(env_name: str) -> int:
    raw = os.environ.get(env_name, "")
    if not raw or not (raw.isascii() and raw.isdigit()):
        return 0
    try:
        val = int(raw)
    except ValueError:
        return 0
    if val < 64 or val > 16384 or (val % 64) != 0:
        return 0
    return val


def estimate_timeline_capacity(m, n=0, k=0, *, panel_rows=0, batch_count=1,
                               block_env="OZAKI_METAL_LARGE_BLOCK_DIM", resource_profile=None):
    """Bound event storage without changing the native choice of schedule."""
    if panel_rows:
        panels = max(1, (m + panel_rows - 1) // panel_rows)
        count = 32 * (panels + 1)
    else:
        count = max(_MIN_FULL_MATRIX_TIMELINE_CAPACITY, 32 * (1 + (m + 1023) // 1024))
        override = _parse_large_block_dim_env(block_env)
        threshold = override or _PROFILE_3D_BLOCK_THRESHOLD[abi._resolve_resource_profile(resource_profile)]
        if max(m, n, k) > threshold:
            step = override or 1024
            tiles = math.prod(max(1, (d + step - 1) // step) for d in (m, n, k))
            count = max(count, 2 * tiles + 64)
    return min(count * max(1, batch_count), _MAX_TIMELINE_EVENT_CAPACITY)


def _timeline(mode, m, n, k, options, *, resource_profile=None, panel_rows=0, batch_count=1):
    for name, value in (("m", m), ("n", n), ("k", k), ("batch_count", batch_count)):
        bounded_int(value, name, 0)
    is_complex = isinstance(options, abi.ZgemmOptions)
    info = abi.ZgemmInfo() if is_complex else abi.GemmInfo()
    if isinstance(mode, (bool, np.bool_)):
        options.collect_timeline = int(mode)
    elif isinstance(mode, str):
        options.collect_timeline = enum(mode, "profile", {"stages": 1, "fused": 2})
    else:
        raise TypeError("profile must be bool or str ('stages', 'fused')")
    if options.collect_timeline:
        key = "OZAKI_METAL_Z2M_LARGE_BLOCK_DIM" if is_complex else "OZAKI_METAL_LARGE_BLOCK_DIM"
        capacity = estimate_timeline_capacity(m, n, k, panel_rows=panel_rows, batch_count=batch_count,
                                              block_env=key, resource_profile=resource_profile)
        # Anchor the storage on the parent, not an ephemeral ctypes field wrapper.
        info._events_buf = (abi.Event * capacity)()
        info.profile.events = info._events_buf
        info.profile.event_capacity = capacity
    return options, info


def _common_gemm_options(opts, scale_mode, crt_mode, backend, cpu_fallback, tile_swizzle_log2, auto_min_flops):
    opts.scale_mode = bounded_int(scale_mode, "scale_mode", 0, 1)
    opts.crt_mode = bounded_int(crt_mode, "crt_mode", 0, 1)
    opts.backend = enum(backend, "backend", abi.BACKEND_MAP)
    opts.cpu_fallback_backend = enum(cpu_fallback, "cpu_fallback", abi.CPU_FALLBACK_MAP, allow_none=True)
    opts.tile_swizzle_log2 = bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)
    opts.auto_min_flops = bounded_int(auto_min_flops, "auto_min_flops", 0, 2**64 - 1)


def setup_gemm_options(m, *, n=0, k=0, s=16, scale_mode=0, crt_mode=1, backend="auto",
                       cpu_fallback="auto", panel_rows=0, slots=1, scale_backend="gpu",
                       encode_backend="gpu", k_block_size=0, tile_swizzle_log2=0, auto_min_flops=0,
                       profile=False, batch_count=1, resource_profile=None):
    opts = abi.GemmOptions()
    opts.s = bounded_int(s, "s", 1, abi.OZAKI_MAX_MODULI)
    _common_gemm_options(opts, scale_mode, crt_mode, backend, cpu_fallback, tile_swizzle_log2, auto_min_flops)
    opts.panel_rows = bounded_int(panel_rows, "panel_rows", 0)
    slots = bounded_int(slots, "slots", 1, 2)
    if not opts.panel_rows and slots != 1:
        raise ValueError("Use a positive panel_rows with two slots")
    opts.schedule = slots if opts.panel_rows else 0
    for name, value in (("scale_backend", scale_backend), ("encode_backend", encode_backend)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be 'cpu' or 'gpu'")
        if value not in ("cpu", "gpu"):
            raise ValueError(f"Unknown {name} {value!r}")
        setattr(opts, name, int(value == "gpu"))
    opts.k_block_size = bounded_int(k_block_size, "k_block_size", 0)
    return _timeline(profile, m, n, k, opts, resource_profile=resource_profile,
                     panel_rows=opts.panel_rows, batch_count=batch_count)


def setup_zgemm_options(m, *, n=0, k=0, s=0, scale_mode=0, crt_mode=1, backend="auto",
                        cpu_fallback="auto", algo="auto", imbalance_delta_bits=12,
                        tile_swizzle_log2=0, auto_min_flops=0, profile=False, resource_profile=None):
    opts = abi.ZgemmOptions()
    opts.zgemm_algo = parse_zgemm_algo(algo)
    max_s = OZAKI_Z2M_MAX_MODULI if opts.zgemm_algo == OZAKI_ZGEMM_ALGO_2M else abi.OZAKI_MAX_MODULI
    opts.s = bounded_int(s, "s", 0, max_s)
    _common_gemm_options(opts, scale_mode, crt_mode, backend, cpu_fallback, tile_swizzle_log2, auto_min_flops)
    opts.imbalance_delta_bits = bounded_int(imbalance_delta_bits, "imbalance_delta_bits", 0)
    return _timeline(profile, m, n, k, opts, resource_profile=resource_profile)
