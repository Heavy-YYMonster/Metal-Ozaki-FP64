"""High-level NumPy wrapper over the pure C11 Ozaki-II reference library."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import math
from operator import index
import struct
import numpy as np

from ._lib import (
    OZAKI_COL_MAJOR,
    OZAKI_CRT_EXACT_INT,
    OZAKI_ENCODE_U32_BITOPS,
    OZAKI_MAX_MODULI,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
    AlphaDecomp,
    KBlockReport,
    ModuliTable,
    OzakiMetrics,
    U32Pair,
    load_lib,
)

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        _LIB = load_lib()
    return _LIB


def _as_contiguous_real_f64_2d(raw, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray)):
        raise TypeError(f"{name} must be a real numeric array, got {type(raw).__name__}")
    if isinstance(raw, np.ndarray):
        if not _is_real_numeric_dtype(raw.dtype):
            raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
        arr = np.ascontiguousarray(raw, dtype=np.float64)
    else:
        if _contains_bool_in_sequence(raw):
            raise TypeError(f"{name} must contain real numeric values, not bool")
        probe = np.asarray(raw)
        if not _is_real_numeric_dtype(probe.dtype):
            raise TypeError(f"{name} must have real numeric dtype, got {probe.dtype}")
        arr = np.ascontiguousarray(probe, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}")
    return arr


def _validate_uint64_seed(value, name: str = "seed") -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        ival = index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from exc
    if not (0 <= ival <= (1 << 64) - 1):
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {ival}")
    return ival


def dgemm_mpfr(A: np.ndarray, B: np.ndarray, prec_bits: int = 512) -> np.ndarray:
    a = _as_contiguous_real_f64_2d(A, "A")
    b = _as_contiguous_real_f64_2d(B, "B")
    M, K = a.shape
    K2, N = b.shape
    if K != K2 or M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Incompatible dgemm_mpfr shapes: A={a.shape}, B={b.shape}")
    if max(M, N, K) >= 2**31:
        raise ValueError("dgemm_mpfr dimensions must fit in int32")
    prec_i = _bounded_int(prec_bits, "prec_bits", 0)
    if prec_i != 0 and prec_i < 53:
        raise ValueError(f"prec_bits must be 0 (auto) or >= 53, got {prec_i}")
    c = np.zeros((M, N), dtype=np.float64)
    rc = lib().ozaki_dgemm_mpfr(
        M, N, K,
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prec_i,
    )
    if rc != 0:
        raise RuntimeError(f"ozaki_dgemm_mpfr failed (rc={rc}, has_mpfr={lib().ozaki_has_mpfr()})")
    return c


def dgemm_ref(
    A: np.ndarray,
    B: np.ndarray,
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_EXACT_INT,
    enc_mode: int = OZAKI_ENCODE_U32_BITOPS,
    k_block_size: int = 65536,
    return_trace: bool = False,
):
    a = _as_contiguous_real_f64_2d(A, "A")
    b = _as_contiguous_real_f64_2d(B, "B")
    M, K = a.shape
    K2, N = b.shape
    if K != K2 or M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Incompatible dgemm_ref shapes: A={a.shape}, B={b.shape}")
    if max(M, N, K) >= 2**31:
        raise ValueError("dgemm_ref dimensions must fit in int32")
    s_i = _bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    scale_i = _bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = _bounded_int(crt_mode, "crt_mode", 0, 4)
    enc_i = _bounded_int(enc_mode, "enc_mode", 0, 1)
    kb_i = _bounded_int(k_block_size, "k_block_size", 0)
    if not isinstance(return_trace, bool):
        raise TypeError(f"return_trace must be bool, got {type(return_trace).__name__}")
    c = np.zeros((M, N), dtype=np.float64)

    tr_ptr = lib().ozaki_trace_alloc(M, N, K, s_i) if return_trace else None
    if return_trace and not tr_ptr:
        raise MemoryError(f"ozaki_trace_alloc failed for shape ({M}, {N}, {K}, s={s_i})")
    try:
        rc = lib().ozaki_dgemm_ref(
            M, N, K,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            s_i, scale_i, crt_i, enc_i, kb_i, tr_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"ozaki_dgemm_ref failed (rc={rc})")
        if not return_trace:
            return c
        tr = tr_ptr.contents
        info = {
            "range_violations": int(tr.range_violations),
            "Z_exact_overflow": int(tr.Z_exact_overflow),
            "mu_A": np.ctypeslib.as_array(tr.mu_A, shape=(M,)).copy(),
            "nu_B": np.ctypeslib.as_array(tr.nu_B, shape=(N,)).copy(),
            "C_layer2": np.ctypeslib.as_array(tr.C_layer2, shape=(M, N)).copy(),
            "C_rem": np.ctypeslib.as_array(tr.C_rem, shape=(s_i, M, N)).copy(),
        }
        return c, info
    finally:
        if tr_ptr:
            lib().ozaki_trace_free(tr_ptr)


def compute_metrics(A: np.ndarray, B: np.ndarray, C_hat: np.ndarray, C_ref: np.ndarray) -> dict:
    a = _as_contiguous_real_f64_2d(A, "A")
    b = _as_contiguous_real_f64_2d(B, "B")
    ch = _as_contiguous_real_f64_2d(C_hat, "C_hat")
    cr = _as_contiguous_real_f64_2d(C_ref, "C_ref")
    M, K = a.shape
    K2, N = b.shape
    if K != K2 or ch.shape != (M, N) or cr.shape != (M, N) or M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Incompatible compute_metrics shapes: A={a.shape}, B={b.shape}, C_hat={ch.shape}, C_ref={cr.shape}")
    if max(M, N, K) >= 2**31:
        raise ValueError("compute_metrics dimensions must fit in int32")
    out = OzakiMetrics()
    lib().ozaki_compute_metrics(
        M, N, K,
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out),
    )
    return {
        "err_elem": float(out.err_elem),
        "err_norm": float(out.err_norm),
        "max_abs_err": float(out.max_abs_err),
        "zero_denom_count": int(out.zero_denom_count),
        "zero_denom_max_abs_err": float(out.zero_denom_max_abs_err),
        "max_ulp_diff": int(out.max_ulp_diff),
        "total_elements": int(out.total_elements),
    }


def generate_matrix(rows: int, cols: int, kind: int, param: float = 0.0, seed: int = 1) -> np.ndarray:
    rows_i = _bounded_int(rows, "rows", 1)
    cols_i = _bounded_int(cols, "cols", 1)
    kind_i = _bounded_int(kind, "kind", 0, 1)
    param_f = _validate_real_scalar(param, "param")
    if not math.isfinite(param_f):
        raise ValueError(f"param must be finite, got {param_f!r}")
    seed_u = _validate_uint64_seed(seed, "seed")
    out = np.empty((rows_i, cols_i), dtype=np.float64)
    lib().ozaki_generate_matrix(
        rows_i, cols_i, kind_i, param_f, seed_u, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    return out


def generate_cancel_pair(M: int, N: int, K: int, cancel_scale: float = 1e-12, seed: int = 1):
    m_i = _bounded_int(M, "M", 1)
    n_i = _bounded_int(N, "N", 1)
    k_i = _bounded_int(K, "K", 1)
    scale_f = _validate_real_scalar(cancel_scale, "cancel_scale")
    if not math.isfinite(scale_f):
        raise ValueError(f"cancel_scale must be finite, got {scale_f!r}")
    seed_u = _validate_uint64_seed(seed, "seed")
    A = np.empty((m_i, k_i), dtype=np.float64)
    B = np.empty((k_i, n_i), dtype=np.float64)
    lib().ozaki_generate_cancel_pair(
        m_i, n_i, k_i, scale_f, seed_u,
        A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return A, B


def moduli_table(s: int) -> ModuliTable:
    s = _bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    tbl = ModuliTable()
    rc = lib().ozaki_init_moduli_table(s, ctypes.byref(tbl))
    if rc != 0:
        raise RuntimeError(f"ozaki_init_moduli_table failed for s={s}")
    return tbl


def kblock_test(K: int, modulus: int, k_block_size: int = 65536, val_a: int = -128, val_b: int = -128) -> KBlockReport:
    K = _bounded_int(K, "K", 1)
    modulus = _bounded_int(modulus, "modulus", 2, 256)
    k_block_size = _bounded_int(k_block_size, "k_block_size", 1)
    val_a = _bounded_int(val_a, "val_a", -128, 127)
    val_b = _bounded_int(val_b, "val_b", -128, 127)
    rep = KBlockReport()
    rc = lib().ozaki_int8_gemm_kblock_test(K, modulus, k_block_size, val_a, val_b, ctypes.byref(rep))
    if rc != 0:
        raise RuntimeError("ozaki_int8_gemm_kblock_test failed")
    return rep


_INT32_MAX = (1 << 31) - 1
_NATIVE_F64 = np.dtype("=f8")


def _bounded_int(value, name: str, lo: int, hi: int = _INT32_MAX) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        iv = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not lo <= iv <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {iv}")
    return iv


def _validate_real_scalar(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def _parse_order(order: str | int) -> int:
    if isinstance(order, (bool, np.bool_)):
        raise TypeError("order must be 'C', 'F', OZAKI_ROW_MAJOR, or OZAKI_COL_MAJOR, not bool")
    if isinstance(order, str):
        u = order.upper()
        if u == "C":
            return OZAKI_ROW_MAJOR
        if u == "F":
            return OZAKI_COL_MAJOR
        raise ValueError(f"Unknown order {order!r}; expected 'C', 'F', OZAKI_ROW_MAJOR, or OZAKI_COL_MAJOR")
    if isinstance(order, (int, np.integer)):
        iv = int(order)
        if iv in (OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR):
            return iv
        raise ValueError(f"Unknown order {iv}; expected OZAKI_ROW_MAJOR (101) or OZAKI_COL_MAJOR (102)")
    raise TypeError(f"order must be str or int, got {type(order).__name__}")


def _parse_trans(trans: bool | int, name: str) -> bool:
    if isinstance(trans, (bool, np.bool_)):
        return bool(trans)
    if isinstance(trans, (int, np.integer)):
        iv = int(trans)
        if iv == OZAKI_NO_TRANS:
            return False
        if iv == OZAKI_TRANS:
            return True
        raise ValueError(f"{name} must be bool, OZAKI_NO_TRANS (111), or OZAKI_TRANS (112), got {iv}")
    raise TypeError(f"{name} must be bool or transpose enum, got {type(trans).__name__}")


def _validate_blas_view_strides(arr: np.ndarray, name: str) -> tuple[int, int]:
    """Validate 2D float64 view strides and return element strides (e0, e1)."""
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}")
    if arr.ctypes.data % 8 != 0 and arr.size > 0:
        raise ValueError(f"{name} data pointer is not 8-byte aligned")
    s0, s1 = arr.strides
    if s0 < 0 or s1 < 0:
        raise ValueError(f"{name} has negative stride {arr.strides}; negative strides are not supported")
    if s0 % 8 != 0 or s1 % 8 != 0:
        raise ValueError(f"{name} has non-8-byte-aligned stride {arr.strides}")
    return s0 // 8, s1 // 8


def _check_row_major_ld(rows: int, cols: int, e0: int, e1: int) -> int | None:
    if rows == 0 or cols == 0:
        ld = max(1, cols)
        return ld if ld <= _INT32_MAX else None
    if cols > 1 and e1 != 1:
        return None
    if rows > 1:
        if e0 < cols or e0 > _INT32_MAX:
            return None
        return e0
    ld = max(1, cols)
    return ld if ld <= _INT32_MAX else None


def _check_col_major_ld(rows: int, cols: int, e0: int, e1: int) -> int | None:
    if rows == 0 or cols == 0:
        ld = max(1, rows)
        return ld if ld <= _INT32_MAX else None
    if rows > 1 and e0 != 1:
        return None
    if cols > 1:
        if e1 < rows or e1 > _INT32_MAX:
            return None
        return e1
    ld = max(1, rows)
    return ld if ld <= _INT32_MAX else None


def _is_real_numeric_dtype(dtype: np.dtype) -> bool:
    return dtype.kind in ("i", "u", "f")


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


def _prepare_input_operand(
    raw,
    trans: bool,
    c_order: int,
    name: str,
) -> tuple[np.ndarray, tuple[int, int], int, int]:
    """Resolve input matrix A or B without copying when it is a valid C/F float64 view.

    Returns (backing_array, logical_op_shape, c_trans_enum, ld).
    """
    if isinstance(raw, np.ndarray):
        if not _is_real_numeric_dtype(raw.dtype):
            raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
        if raw.dtype == _NATIVE_F64:
            arr = raw
        else:
            np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
            arr = np.array(raw, dtype=np.float64, order=np_order)
    else:
        if _contains_bool_in_sequence(raw):
            raise TypeError(f"{name} must contain real numeric values, not bool")
        probe = np.asarray(raw)
        if not _is_real_numeric_dtype(probe.dtype):
            raise TypeError(f"{name} must have real numeric dtype, got {probe.dtype}")
        np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
        arr = np.array(probe, dtype=np.float64, order=np_order)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}")

    op = arr.T if trans else arr
    rows, cols = op.shape
    if rows > _INT32_MAX or cols > _INT32_MAX:
        raise ValueError(f"{name} dimensions {op.shape} exceed int32 limit")

    e0, e1 = _validate_blas_view_strides(op, name)

    if c_order == OZAKI_ROW_MAJOR:
        ld_row = _check_row_major_ld(rows, cols, e0, e1)
        if ld_row is not None:
            return op, (rows, cols), OZAKI_NO_TRANS, ld_row
        ld_col = _check_col_major_ld(rows, cols, e0, e1)
        if ld_col is not None:
            return op, (rows, cols), OZAKI_TRANS, ld_col
    else:
        ld_col = _check_col_major_ld(rows, cols, e0, e1)
        if ld_col is not None:
            return op, (rows, cols), OZAKI_NO_TRANS, ld_col
        ld_row = _check_row_major_ld(rows, cols, e0, e1)
        if ld_row is not None:
            return op, (rows, cols), OZAKI_TRANS, ld_row

    raise ValueError(
        f"{name} view with shape={op.shape} and element strides=({e0}, {e1}) "
        f"does not have a valid BLAS C or F leading dimension"
    )


def _prepare_output_c(
    C: np.ndarray | None,
    M: int,
    N: int,
    beta: float,
    c_order: int,
) -> tuple[np.ndarray, int]:
    np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
    if C is None:
        if M > 0 and N > 0 and beta != 0.0 and math.isfinite(beta):
            raise ValueError("C must be provided when beta != 0.0")
        c_arr = np.zeros((M, N), dtype=np.float64, order=np_order)
        ldc = max(1, N) if c_order == OZAKI_ROW_MAJOR else max(1, M)
        return c_arr, ldc

    if not isinstance(C, np.ndarray):
        raise TypeError(f"C must be a writeable float64 numpy.ndarray, got {type(C).__name__}")
    if C.dtype != _NATIVE_F64:
        raise ValueError(f"C must have native float64 dtype, got {C.dtype}")
    if not C.flags.writeable:
        raise ValueError("C must be writeable")
    if C.ndim != 2 or C.shape != (M, N):
        raise ValueError(f"C must have shape {(M, N)}, got {C.shape}")

    e0, e1 = _validate_blas_view_strides(C, "C")
    if c_order == OZAKI_ROW_MAJOR:
        ldc = _check_row_major_ld(M, N, e0, e1)
        if ldc is None:
            raise ValueError(
                f"C view with shape={C.shape} and element strides=({e0}, {e1}) "
                f"is not a valid RowMajor (order='C') BLAS layout"
            )
    else:
        ldc = _check_col_major_ld(M, N, e0, e1)
        if ldc is None:
            raise ValueError(
                f"C view with shape={C.shape} and element strides=({e0}, {e1}) "
                f"is not a valid ColMajor (order='F') BLAS layout"
            )
    return C, ldc


def _require_symbol(c_lib: ctypes.CDLL, name: str):
    if not hasattr(c_lib, name):
        raise NotImplementedError(f"libmetal_ozaki_core.dylib does not export {name!r}; rebuild with Phase 4 C11 core.")
    return getattr(c_lib, name)


def _f64_to_u32pair(x: float) -> U32Pair:
    bits = struct.unpack("<Q", struct.pack("<d", float(x)))[0]
    return U32Pair(bits & 0xFFFFFFFF, (bits >> 32) & 0xFFFFFFFF)


def _u32pair_to_f64(p: U32Pair) -> float:
    bits = (int(p.hi) << 32) | int(p.lo)
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def decompose_alpha(alpha: float) -> AlphaDecomp:
    """Decompose a finite binary64 alpha via C11 ozaki_decompose_alpha."""
    a_val = _validate_real_scalar(alpha, "alpha")
    fn = _require_symbol(lib(), "ozaki_decompose_alpha")
    out = AlphaDecomp()
    rc = fn(a_val, ctypes.byref(out))
    if rc != 0:
        raise RuntimeError(f"ozaki_decompose_alpha failed (rc={rc}) for alpha={a_val!r}")
    return out


def soft_f64_mul(a: float, b: float) -> float:
    """Multiply two binary64 values via C11 bit-exact integer ozaki_soft_f64_mul."""
    fa = _validate_real_scalar(a, "a")
    fb = _validate_real_scalar(b, "b")
    fn = _require_symbol(lib(), "ozaki_soft_f64_mul")
    return _u32pair_to_f64(fn(_f64_to_u32pair(fa), _f64_to_u32pair(fb)))


def soft_f64_add(a: float, b: float) -> float:
    """Add two binary64 values via C11 bit-exact integer ozaki_soft_f64_add."""
    fa = _validate_real_scalar(a, "a")
    fb = _validate_real_scalar(b, "b")
    fn = _require_symbol(lib(), "ozaki_soft_f64_add")
    return _u32pair_to_f64(fn(_f64_to_u32pair(fa), _f64_to_u32pair(fb)))


def dgemm_blas_ref(
    A,
    B,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    C: np.ndarray | None = None,
    trans_a: bool | int = False,
    trans_b: bool | int = False,
    order: str | int = "C",
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_EXACT_INT,
    enc_mode: int = OZAKI_ENCODE_U32_BITOPS,
    k_block_size: int = 65536,
) -> np.ndarray:
    """Call C11 ozaki_dgemm_blas_ref with zero-copy support for strided/transposed NumPy views."""
    c_order = _parse_order(order)
    ta = _parse_trans(trans_a, "trans_a")
    tb = _parse_trans(trans_b, "trans_b")
    a_val = _validate_real_scalar(alpha, "alpha")
    b_val = _validate_real_scalar(beta, "beta")
    s_i = _bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    scale_i = _bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = _bounded_int(crt_mode, "crt_mode", 0, 4)
    enc_i = _bounded_int(enc_mode, "enc_mode", 0, 1)
    kb_i = _bounded_int(k_block_size, "k_block_size", 0)

    a_view, (M, K), c_trans_a, lda = _prepare_input_operand(A, ta, c_order, "A")
    b_view, (K2, N), c_trans_b, ldb = _prepare_input_operand(B, tb, c_order, "B")
    if K != K2:
        raise ValueError(f"Incompatible dgemm_blas_ref shapes: op(A)={(M, K)}, op(B)={(K2, N)}")

    c_view, ldc = _prepare_output_c(C, M, N, b_val, c_order)

    fn = _require_symbol(lib(), "ozaki_dgemm_blas_ref")
    dbl_p = ctypes.POINTER(ctypes.c_double)
    rc = fn(
        c_order,
        c_trans_a,
        c_trans_b,
        M,
        N,
        K,
        a_val,
        a_view.ctypes.data_as(dbl_p),
        lda,
        b_view.ctypes.data_as(dbl_p),
        ldb,
        b_val,
        c_view.ctypes.data_as(dbl_p),
        ldc,
        s_i,
        scale_i,
        crt_i,
        enc_i,
        kb_i,
    )
    if rc != 0:
        raise RuntimeError(f"ozaki_dgemm_blas_ref failed (rc={rc})")
    return c_view
