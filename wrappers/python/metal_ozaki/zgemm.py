"""ctypes ABI, validation, and prepared-B handles for Phase 5 ZGEMM & prepare_b."""

from __future__ import annotations

import ctypes as ct
import math
import numpy as np

from . import _metal_profile as profile_abi
from ._lib import (
    OZAKI_COL_MAJOR,
    OZAKI_CRT_LIMB16,
    OZAKI_MAX_MODULI,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
)
from .api import (
    _INT32_MAX,
    _check_col_major_ld,
    _check_row_major_ld,
    _contains_bool_in_sequence,
    lib as core_lib,
)

OZAKI_CONJ_TRANS = 113
OZAKI_Z2M_MAX_MODULI = 22

OZAKI_ZGEMM_ALGO_AUTO = 0
OZAKI_ZGEMM_ALGO_2M = 1
OZAKI_ZGEMM_ALGO_4M = 2

ZGEMM_ALGO_MAP = {
    "auto": OZAKI_ZGEMM_ALGO_AUTO,
    "2m": OZAKI_ZGEMM_ALGO_2M,
    "4m": OZAKI_ZGEMM_ALGO_4M,
}
ACTUAL_ZGEMM_ALGO_NAMES = {
    0: "native_cpu",
    OZAKI_ZGEMM_ALGO_2M: "2m",
    OZAKI_ZGEMM_ALGO_4M: "4m",
}

_NATIVE_C128 = np.dtype("=c16")
_UINT64_MAX = (1 << 64) - 1


class Complex64(ct.Structure):
    _fields_ = [
        ("re", ct.c_double),
        ("im", ct.c_double),
    ]


class ZgemmOptions(ct.Structure):
    _fields_ = [
        ("s", ct.c_int),
        ("scale_mode", ct.c_int),
        ("crt_mode", ct.c_int),
        ("backend", ct.c_int),
        ("cpu_fallback_backend", ct.c_int),
        ("zgemm_algo", ct.c_int),
        ("imbalance_delta_bits", ct.c_int),
        ("tile_swizzle_log2", ct.c_int),
        ("collect_timeline", ct.c_int),
        ("pad0", ct.c_int),
        ("auto_min_flops", ct.c_uint64),
    ]


class ZgemmInfo(ct.Structure):
    _fields_ = [
        ("profile", profile_abi.Profile),
        ("actual_backend", ct.c_int),
        ("precision_semantics", ct.c_int),
        ("actual_s", ct.c_int),
        ("actual_zgemm_algo", ct.c_int),
        ("fell_back_nonfinite", ct.c_int),
        ("fell_back_imbalance", ct.c_int),
        ("packed_a", ct.c_int),
        ("packed_b", ct.c_int),
        ("packed_c", ct.c_int),
        ("pad0", ct.c_int),
    ]


# Strict runtime ABI verification (never uses bare `assert`, safe under `python -O`).
if ct.sizeof(Complex64) != 16:
    raise RuntimeError(f"Complex64 ctypes.sizeof={ct.sizeof(Complex64)} != 16")
if ct.sizeof(ZgemmOptions) != 48:
    raise RuntimeError(f"ZgemmOptions ctypes.sizeof={ct.sizeof(ZgemmOptions)} != 48")
if ct.sizeof(ZgemmInfo) != 192:
    raise RuntimeError(f"ZgemmInfo ctypes.sizeof={ct.sizeof(ZgemmInfo)} != 192")


def bind_prepare_b_dgemm(lib) -> None:
    """Bind Phase 5 real-DGEMM prepared-B symbols with hasattr guards."""
    p = ct.POINTER
    f64 = p(ct.c_double)
    opts_p = p(profile_abi.GemmOptions)
    info_p = p(profile_abi.GemmInfo)
    void_pp = p(ct.c_void_p)

    if hasattr(lib, "ozaki_metal_prepare_b_dgemm"):
        lib.ozaki_metal_prepare_b_dgemm.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int,
            f64, ct.c_int,
            opts_p, void_pp,
        ]
        lib.ozaki_metal_prepare_b_dgemm.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_dgemm_prepared_b"):
        lib.ozaki_metal_dgemm_prepared_b.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            ct.c_double, f64, ct.c_int,
            ct.c_void_p,
            ct.c_double, f64, ct.c_int,
            opts_p, info_p,
        ]
        lib.ozaki_metal_dgemm_prepared_b.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_prepared_b_destroy"):
        lib.ozaki_metal_prepared_b_destroy.argtypes = [ct.c_void_p]
        lib.ozaki_metal_prepared_b_destroy.restype = None


def bind_zgemm(lib) -> None:
    """Bind Phase 5 ZGEMM & prepared-B ZGEMM symbols with hasattr guards."""
    p = ct.POINTER
    c64_p = p(Complex64)
    opts_p = p(ZgemmOptions)
    info_p = p(ZgemmInfo)
    void_pp = p(ct.c_void_p)

    if hasattr(lib, "ozaki_zgemm_options_init"):
        lib.ozaki_zgemm_options_init.argtypes = [opts_p]
        lib.ozaki_zgemm_options_init.restype = None

    if hasattr(lib, "ozaki_metal_zgemm_blas"):
        lib.ozaki_metal_zgemm_blas.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            Complex64, c64_p, ct.c_int,
            c64_p, ct.c_int,
            Complex64, c64_p, ct.c_int,
            opts_p, info_p,
        ]
        lib.ozaki_metal_zgemm_blas.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_prepare_b_zgemm"):
        lib.ozaki_metal_prepare_b_zgemm.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int,
            c64_p, ct.c_int,
            opts_p, void_pp,
        ]
        lib.ozaki_metal_prepare_b_zgemm.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_zgemm_prepared_b"):
        lib.ozaki_metal_zgemm_prepared_b.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            Complex64, c64_p, ct.c_int,
            ct.c_void_p,
            Complex64, c64_p, ct.c_int,
            opts_p, info_p,
        ]
        lib.ozaki_metal_zgemm_prepared_b.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_prepared_b_zgemm_destroy"):
        lib.ozaki_metal_prepared_b_zgemm_destroy.argtypes = [ct.c_void_p]
        lib.ozaki_metal_prepared_b_zgemm_destroy.restype = None

    if hasattr(lib, "ozaki_zgemm_mpfr"):
        lib.ozaki_zgemm_mpfr.argtypes = [
            ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            Complex64, c64_p, ct.c_int,
            c64_p, ct.c_int,
            Complex64, c64_p, ct.c_int,
            ct.c_int,
        ]
        lib.ozaki_zgemm_mpfr.restype = ct.c_int

    if hasattr(lib, "ozaki_zgemm_ref"):
        lib.ozaki_zgemm_ref.argtypes = [
            ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            Complex64, c64_p, ct.c_int,
            c64_p, ct.c_int,
            Complex64, c64_p, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        ]
        lib.ozaki_zgemm_ref.restype = ct.c_int

    for cpu_sym in (
        "ozaki_cpu_neon_zgemm",
        "ozaki_cpu_accelerate_zgemm",
        "ozaki_cpu_openblas_zgemm",
    ):
        if hasattr(lib, cpu_sym):
            fn = getattr(lib, cpu_sym)
            fn.argtypes = [
                ct.c_int, ct.c_int, ct.c_int,
                ct.c_int, ct.c_int, ct.c_int,
                Complex64, c64_p, ct.c_int,
                c64_p, ct.c_int,
                Complex64, c64_p, ct.c_int,
            ]
            fn.restype = ct.c_int


def _is_complex_or_real_numeric_dtype(dtype: np.dtype) -> bool:
    return dtype.kind in ("i", "u", "f", "c")


def validate_complex_scalar(value, name: str) -> Complex64:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real or complex number, not bool")
    if isinstance(value, Complex64):
        return Complex64(float(value.re), float(value.im))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return Complex64(float(value), 0.0)
    if isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        return Complex64(float(c.real), float(c.imag))
    raise TypeError(f"{name} must be a real or complex number, got {type(value).__name__}")


def parse_zgemm_algo(value, name: str = "algo") -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be 'auto', '2m', '4m', or int enum, not bool")
    if isinstance(value, str):
        key = value.strip().lower()
        if key in ZGEMM_ALGO_MAP:
            return ZGEMM_ALGO_MAP[key]
        raise ValueError(f"Unknown {name} {value!r}; expected one of {tuple(ZGEMM_ALGO_MAP)}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (OZAKI_ZGEMM_ALGO_AUTO, OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M):
            return iv
        raise ValueError(
            f"Unknown {name} enum {iv}; expected 0 (AUTO), 1 (2M), or 2 (4M)"
        )
    raise TypeError(f"{name} must be str or int enum, got {type(value).__name__}")


def parse_complex_trans_conj(trans, conj, trans_name: str, conj_name: str) -> tuple[bool, bool]:
    if not isinstance(conj, (bool, np.bool_)):
        raise TypeError(f"{conj_name} must be a bool, got {type(conj).__name__}")
    want_conj = bool(conj)

    if isinstance(trans, (bool, np.bool_)):
        return bool(trans), want_conj
    if isinstance(trans, str):
        u = trans.strip().upper()
        if u in ("N", "NO_TRANS", "NOTRANS"):
            return False, want_conj
        if u in ("T", "TRANS"):
            return True, want_conj
        if u in ("C", "H", "CONJ_TRANS", "CONJTRANS"):
            if want_conj:
                raise ValueError(
                    f"Cannot combine {trans_name}={trans!r} (ConjTrans) with {conj_name}=True"
                )
            return True, True
        raise ValueError(
            f"Unknown {trans_name} {trans!r}; expected bool, 'N', 'T', 'C', or 111/112/113"
        )
    if isinstance(trans, (int, np.integer)):
        iv = int(trans)
        if iv == OZAKI_NO_TRANS:
            return False, want_conj
        if iv == OZAKI_TRANS:
            return True, want_conj
        if iv == OZAKI_CONJ_TRANS:
            if want_conj:
                raise ValueError(
                    f"Cannot combine {trans_name}=OZAKI_CONJ_TRANS with {conj_name}=True"
                )
            return True, True
        raise ValueError(
            f"{trans_name} enum must be 111 (NO_TRANS), 112 (TRANS), or 113 (CONJ_TRANS), got {iv}"
        )
    raise TypeError(
        f"{trans_name} must be bool, str ('N'/'T'/'C'), or int enum, got {type(trans).__name__}"
    )


def validate_complex_blas_view_strides(arr: np.ndarray, name: str) -> tuple[int, int]:
    """Validate 2D complex128 view strides and return element strides (e0, e1)."""
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}")
    if arr.ctypes.data % 8 != 0 and arr.size > 0:
        raise ValueError(f"{name} data pointer is not 8-byte aligned")
    s0, s1 = arr.strides
    if s0 < 0 or s1 < 0:
        raise ValueError(f"{name} has negative stride {arr.strides}; negative strides are not supported")
    if s0 % 16 != 0 or s1 % 16 != 0:
        raise ValueError(f"{name} has non-16-byte-aligned stride {arr.strides}")
    return s0 // 16, s1 // 16


def infer_order_from_complex_c(C: np.ndarray) -> int:
    if not isinstance(C, np.ndarray):
        raise TypeError(f"C must be a writeable complex128 numpy.ndarray, got {type(C).__name__}")
    if C.dtype != _NATIVE_C128:
        raise ValueError(f"C must have native complex128 dtype, got {C.dtype}")
    if not C.flags.writeable:
        raise ValueError("C must be writeable")
    if C.ndim != 2:
        raise ValueError(f"C must be a 2D matrix, got shape {C.shape}")
    M, N = C.shape
    e0, e1 = validate_complex_blas_view_strides(C, "C")
    ld_row = _check_row_major_ld(M, N, e0, e1)
    ld_col = _check_col_major_ld(M, N, e0, e1)
    if ld_row is not None and ld_col is not None:
        if C.flags.f_contiguous and not C.flags.c_contiguous:
            return OZAKI_COL_MAJOR
        return OZAKI_ROW_MAJOR
    if ld_row is not None:
        return OZAKI_ROW_MAJOR
    if ld_col is not None:
        return OZAKI_COL_MAJOR
    raise ValueError(
        f"C view with shape={C.shape} and element strides=({e0}, {e1}) "
        f"does not have a valid RowMajor or ColMajor BLAS layout"
    )


def prepare_complex_input_operand(
    raw,
    want_trans: bool,
    want_conj: bool,
    c_order: int,
    name: str,
) -> tuple[np.ndarray, tuple[int, int], int, int]:
    """Resolve 2D complex128 input operand without copying when a valid BLAS view exists.

    Returns (backing_array, logical_op_shape, c_trans_enum, ld).
    """
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray)):
        raise TypeError(f"{name} must be a real or complex numeric array, got {type(raw).__name__}")

    if isinstance(raw, np.ndarray):
        if not _is_complex_or_real_numeric_dtype(raw.dtype):
            raise TypeError(f"{name} must have real or complex numeric dtype, got {raw.dtype}")
        if raw.dtype == _NATIVE_C128:
            arr = raw
        else:
            np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
            arr = np.array(raw, dtype=np.complex128, order=np_order)
    else:
        if _contains_bool_in_sequence(raw):
            raise TypeError(f"{name} must contain real or complex numeric values, not bool")
        probe = np.asarray(raw)
        if not _is_complex_or_real_numeric_dtype(probe.dtype):
            raise TypeError(f"{name} must have real or complex numeric dtype, got {probe.dtype}")
        np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
        arr = np.array(probe, dtype=np.complex128, order=np_order)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}")

    op = arr.T if want_trans else arr
    rows, cols = op.shape
    if rows > _INT32_MAX or cols > _INT32_MAX:
        raise ValueError(f"{name} dimensions {op.shape} exceed int32 limit")

    e0, e1 = validate_complex_blas_view_strides(op, name)

    if not want_conj:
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
    else:
        # CBLAS OZAKI_CONJ_TRANS conjugates AND transposes relative to c_order.
        if c_order == OZAKI_ROW_MAJOR:
            ld_col = _check_col_major_ld(rows, cols, e0, e1)
            if ld_col is not None:
                return op, (rows, cols), OZAKI_CONJ_TRANS, ld_col
            ld_row = _check_row_major_ld(rows, cols, e0, e1)
            if ld_row is not None:
                conj_arr = np.ascontiguousarray(np.conj(op), dtype=np.complex128)
                return conj_arr, (rows, cols), OZAKI_NO_TRANS, max(1, cols)
        else:
            ld_row = _check_row_major_ld(rows, cols, e0, e1)
            if ld_row is not None:
                return op, (rows, cols), OZAKI_CONJ_TRANS, ld_row
            ld_col = _check_col_major_ld(rows, cols, e0, e1)
            if ld_col is not None:
                conj_arr = np.asfortranarray(np.conj(op), dtype=np.complex128)
                return conj_arr, (rows, cols), OZAKI_NO_TRANS, max(1, rows)

    raise ValueError(
        f"{name} view with shape={op.shape} and element strides=({e0}, {e1}) "
        f"does not have a valid BLAS C or F leading dimension"
    )


def prepare_complex_output_c(
    C: np.ndarray | None,
    M: int,
    N: int,
    beta: Complex64,
    c_order: int,
) -> tuple[np.ndarray, int]:
    np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
    beta_nonzero = (beta.re != 0.0 or beta.im != 0.0)
    if C is None:
        if M > 0 and N > 0 and beta_nonzero:
            raise ValueError("C must be provided when beta != 0")
        c_arr = np.zeros((M, N), dtype=np.complex128, order=np_order)
        ldc = max(1, N) if c_order == OZAKI_ROW_MAJOR else max(1, M)
        return c_arr, ldc

    if not isinstance(C, np.ndarray):
        raise TypeError(f"C must be a writeable complex128 numpy.ndarray, got {type(C).__name__}")
    if C.dtype != _NATIVE_C128:
        raise ValueError(f"C must have native complex128 dtype, got {C.dtype}")
    if not C.flags.writeable:
        raise ValueError("C must be writeable")
    if C.ndim != 2 or C.shape != (M, N):
        raise ValueError(f"C must have shape {(M, N)}, got {C.shape}")

    e0, e1 = validate_complex_blas_view_strides(C, "C")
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


def setup_zgemm_options(
    m: int,
    *,
    n: int = 0,
    k: int = 0,
    s: int = 0,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_LIMB16,
    backend: str | int = "auto",
    cpu_fallback: str | int | None = "auto",
    algo: str | int = "auto",
    imbalance_delta_bits: int = 12,
    tile_swizzle_log2: int = 0,
    auto_min_flops: int = 0,
    profile: bool | str = False,
    resource_profile: str | None = None,
) -> tuple[ZgemmOptions, ZgemmInfo]:
    m_i = profile_abi.bounded_int(m, "m", 0)
    n_i = profile_abi.bounded_int(n, "n", 0)
    k_i = profile_abi.bounded_int(k, "k", 0)
    algo_i = parse_zgemm_algo(algo, "algo")
    max_s = OZAKI_Z2M_MAX_MODULI if algo_i == OZAKI_ZGEMM_ALGO_2M else OZAKI_MAX_MODULI
    s_i = profile_abi.bounded_int(s, "s", 0, max_s)
    scale_i = profile_abi.bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = profile_abi.bounded_int(crt_mode, "crt_mode", 0, 4)
    backend_i = profile_abi.parse_backend(backend, "backend")
    fallback_i = profile_abi.parse_cpu_fallback(cpu_fallback, "cpu_fallback")
    if profile_abi.OZAKI_BACKEND_CPU_SME_NEON in (backend_i, fallback_i):
        raise ValueError("The sme_neon backend only supports real FP64 operations")
    imb_i = profile_abi.bounded_int(imbalance_delta_bits, "imbalance_delta_bits", 0)
    swizzle_i = profile_abi.bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)
    min_flops_i = profile_abi.bounded_int(auto_min_flops, "auto_min_flops", 0, _UINT64_MAX)
    timeline_i = profile_abi._parse_timeline_mode(profile)

    opts = ZgemmOptions(
        s_i,
        scale_i,
        crt_i,
        backend_i,
        fallback_i,
        algo_i,
        imb_i,
        swizzle_i,
        timeline_i,
        0,
        min_flops_i,
    )
    info = ZgemmInfo()
    if opts.collect_timeline:
        cap = profile_abi.estimate_timeline_capacity(
            m_i,
            n_i,
            k_i,
            panel_rows=0,
            batch_count=1,
            block_env="OZAKI_METAL_Z2M_LARGE_BLOCK_DIM",
            panel_env="OZAKI_Z2M_PANEL_ROWS",
            resource_profile=resource_profile,
        )
        events_buf = (profile_abi.Event * cap)()
        info.profile.event_capacity = cap
        info.profile.events = events_buf
        info._events_buf = events_buf
    return opts, info


def report_zgemm_info(info: ZgemmInfo) -> dict:
    prof = profile_abi.report(info.profile)
    actual_backend = int(info.actual_backend)
    precision_semantics = int(info.precision_semantics)
    actual_algo = int(info.actual_zgemm_algo)
    return {
        "actual_backend": actual_backend,
        "backend_name": profile_abi.BACKEND_NAMES.get(actual_backend, f"unknown({actual_backend})"),
        "precision_semantics": precision_semantics,
        "precision_name": profile_abi.PRECISION_NAMES.get(
            precision_semantics, f"unknown({precision_semantics})"
        ),
        "actual_s": int(info.actual_s),
        "actual_zgemm_algo": actual_algo,
        "algo_name": ACTUAL_ZGEMM_ALGO_NAMES.get(actual_algo, f"unknown({actual_algo})"),
        "fell_back_nonfinite": bool(info.fell_back_nonfinite),
        "fell_back_imbalance": bool(info.fell_back_imbalance),
        "packed_a": bool(info.packed_a),
        "packed_b": bool(info.packed_b),
        "packed_c": bool(info.packed_c),
        "profile": prof,
    }


class PreparedB:
    """Context-managed GPU-resident pre-encoded B handle for repeated real A_i @ B."""

    def __init__(
        self,
        ctx,
        lib,
        ptr: int,
        *,
        order: int,
        trans_b: int,
        K: int,
        N: int,
        s: int,
        scale_mode: int,
        crt_mode: int,
        backend: str | int,
        cpu_fallback: str | int | None,
        tile_swizzle_log2: int,
        auto_min_flops: int,
    ):
        self._ctx = ctx
        self._lib = lib
        self._ptr = ptr
        self._order = order
        self._trans_b = trans_b
        self._K = K
        self._N = N
        self._s = s
        self._scale_mode = scale_mode
        self._crt_mode = crt_mode
        self._backend = backend
        self._cpu_fallback = cpu_fallback
        self._tile_swizzle_log2 = tile_swizzle_log2
        self._auto_min_flops = auto_min_flops

    @property
    def closed(self) -> bool:
        return not bool(getattr(self, "_ptr", None))

    @property
    def shape(self) -> tuple[int, int]:
        return (self._K, self._N)

    @property
    def order(self) -> int:
        return self._order

    @property
    def s(self) -> int:
        return self._s

    def _require_open(self) -> int:
        ptr = getattr(self, "_ptr", None)
        if not ptr:
            raise RuntimeError("PreparedB handle is closed")
        return ptr

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            lib = getattr(self, "_lib", None)
            if lib is not None and hasattr(lib, "ozaki_metal_prepared_b_destroy"):
                lib.ozaki_metal_prepared_b_destroy(ptr)

    def __enter__(self) -> PreparedB:
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        self.close()

    def gemm(
        self,
        A,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        C: np.ndarray | None = None,
        trans_a: bool | int = False,
        s: int | None = None,
        scale_mode: int | None = None,
        crt_mode: int | None = None,
        backend: str | int | None = None,
        cpu_fallback: str | int | None = None,
        panel_rows: int = 0,
        slots: int = 1,
        scale_backend: str = "gpu",
        encode_backend: str = "gpu",
        k_block_size: int = 0,
        tile_swizzle_log2: int | None = None,
        auto_min_flops: int | None = None,
        profile: bool | str = False,
        return_info: bool = False,
    ):
        """Execute real DGEMM against this prepared B handle.

        Error contract: native ``rc == -1`` (invalid arguments, aliasing, or
        pre-write non-finite input) and ``rc == -2`` (allocation failure) leave
        ``C`` untouched. Native ``rc == -3`` (mid-execution Metal GPU error)
        drains already-committed work and may leave ``C`` partially updated;
        discard ``C`` on ``rc == -3``. Timeline capture never raises after
        ``rc == 0``; truncated timelines set ``info['profile']['events_truncated']``.
        """
        return self._ctx.gemm_prepared_b(
            A,
            self,
            alpha=alpha,
            beta=beta,
            C=C,
            trans_a=trans_a,
            s=s,
            scale_mode=scale_mode,
            crt_mode=crt_mode,
            backend=backend,
            cpu_fallback=cpu_fallback,
            panel_rows=panel_rows,
            slots=slots,
            scale_backend=scale_backend,
            encode_backend=encode_backend,
            k_block_size=k_block_size,
            tile_swizzle_log2=tile_swizzle_log2,
            auto_min_flops=auto_min_flops,
            profile=profile,
            return_info=return_info,
        )


def check_complex_c_overlap(
    C: np.ndarray | None,
    c_view: np.ndarray,
    operand,
    alpha: Complex64,
    K: int,
    name: str,
) -> None:
    """Reject C overlapping active input operands even if conjugation materialized a copy."""
    if C is None or K <= 0 or (alpha.re == 0.0 and alpha.im == 0.0):
        return
    if not isinstance(operand, np.ndarray) or c_view.size == 0 or operand.size == 0:
        return
    if np.shares_memory(c_view, operand):
        raise RuntimeError(
            f"Output C overlaps active input {name} (in-place aliasing is forbidden)"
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


class PreparedBComplex:
    """Context-managed GPU-resident pre-encoded complex B handle for repeated A_i @ B."""

    def __init__(
        self,
        ctx,
        lib,
        ptr: int,
        *,
        order: int,
        trans_b: int,
        K: int,
        N: int,
        s: int,
        s_2m: int | None = None,
        s_4m: int | None = None,
        scale_mode: int,
        crt_mode: int,
        backend: str | int,
        cpu_fallback: str | int | None,
        algo: str | int,
        imbalance_delta_bits: int,
        tile_swizzle_log2: int,
        auto_min_flops: int,
    ):
        self._ctx = ctx
        self._lib = lib
        self._ptr = ptr
        self._order = order
        self._trans_b = trans_b
        self._K = K
        self._N = N
        self._s = s
        if s_2m is None or s_4m is None:
            resolved_algo = parse_zgemm_algo(algo)
            r2m, r4m = resolve_prepared_complex_s(resolved_algo, s)
            self._s_2m = r2m if s_2m is None else s_2m
            self._s_4m = r4m if s_4m is None else s_4m
        else:
            self._s_2m = s_2m
            self._s_4m = s_4m
        self._scale_mode = scale_mode
        self._crt_mode = crt_mode
        self._backend = backend
        self._cpu_fallback = cpu_fallback
        self._algo = algo
        self._imbalance_delta_bits = imbalance_delta_bits
        self._tile_swizzle_log2 = tile_swizzle_log2
        self._auto_min_flops = auto_min_flops

    @property
    def closed(self) -> bool:
        return not bool(getattr(self, "_ptr", None))

    @property
    def shape(self) -> tuple[int, int]:
        return (self._K, self._N)

    @property
    def order(self) -> int:
        return self._order

    @property
    def s(self) -> int:
        return self._s

    @property
    def algo(self) -> str | int:
        return self._algo

    def _require_open(self) -> int:
        ptr = getattr(self, "_ptr", None)
        if not ptr:
            raise RuntimeError("PreparedBComplex handle is closed")
        return ptr

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            lib = getattr(self, "_lib", None)
            if lib is not None and hasattr(lib, "ozaki_metal_prepared_b_zgemm_destroy"):
                lib.ozaki_metal_prepared_b_zgemm_destroy(ptr)

    def __enter__(self) -> PreparedBComplex:
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        self.close()

    def zgemm(
        self,
        A,
        *,
        alpha: complex | float = 1.0 + 0.0j,
        beta: complex | float = 0.0 + 0.0j,
        C: np.ndarray | None = None,
        trans_a: bool | int | str = False,
        conj_a: bool = False,
        s: int | None = None,
        scale_mode: int | None = None,
        crt_mode: int | None = None,
        backend: str | int | None = None,
        cpu_fallback: str | int | None = None,
        algo: str | int | None = None,
        imbalance_delta_bits: int | None = None,
        tile_swizzle_log2: int | None = None,
        auto_min_flops: int | None = None,
        profile: bool | str = False,
        return_info: bool = False,
    ):
        """Execute complex ZGEMM against this prepared B handle.

        Error contract: native ``rc == -1`` (invalid arguments, aliasing, or
        pre-write non-finite input) and ``rc == -2`` (allocation failure) leave
        ``C`` untouched. Native ``rc == -3`` (mid-execution Metal GPU error)
        drains already-committed work and may leave ``C`` partially updated;
        discard ``C`` on ``rc == -3``. Timeline capture never raises after
        ``rc == 0``; truncated timelines set ``info['profile']['events_truncated']``.
        """
        return self._ctx.zgemm_prepared_b(
            A,
            self,
            alpha=alpha,
            beta=beta,
            C=C,
            trans_a=trans_a,
            conj_a=conj_a,
            s=s,
            scale_mode=scale_mode,
            crt_mode=crt_mode,
            backend=backend,
            cpu_fallback=cpu_fallback,
            algo=algo,
            imbalance_delta_bits=imbalance_delta_bits,
            tile_swizzle_log2=tile_swizzle_log2,
            auto_min_flops=auto_min_flops,
            profile=profile,
            return_info=return_info,
        )


def zgemm_mpfr(
    A,
    B,
    *,
    alpha: complex | float = 1.0 + 0.0j,
    beta: complex | float = 0.0 + 0.0j,
    C: np.ndarray | None = None,
    trans_a: bool | int | str = False,
    trans_b: bool | int | str = False,
    conj_a: bool = False,
    conj_b: bool = False,
    order: str | int = "C",
    prec_bits: int = 512,
) -> np.ndarray:
    """Call C11 Layer-1 MPFR arbitrary-precision complex ZGEMM."""
    from .api import _parse_order

    c_order = _parse_order(order)
    ta, ca = parse_complex_trans_conj(trans_a, conj_a, "trans_a", "conj_a")
    tb, cb = parse_complex_trans_conj(trans_b, conj_b, "trans_b", "conj_b")
    a_val = validate_complex_scalar(alpha, "alpha")
    b_val = validate_complex_scalar(beta, "beta")
    prec_i = profile_abi.bounded_int(prec_bits, "prec_bits", 0)
    if prec_i != 0 and prec_i < 53:
        raise ValueError(f"prec_bits must be 0 (auto) or >= 53, got {prec_i}")

    a_view, (M, K), c_ta, lda = prepare_complex_input_operand(A, ta, ca, c_order, "A")
    b_view, (K2, N), c_tb, ldb = prepare_complex_input_operand(B, tb, cb, c_order, "B")
    if K != K2:
        raise ValueError(f"Incompatible zgemm_mpfr shapes: op(A)={(M, K)}, op(B)={(K2, N)}")
    c_view, ldc = prepare_complex_output_c(C, M, N, b_val, c_order)
    check_complex_c_overlap(C, c_view, A, a_val, K, "A")
    check_complex_c_overlap(C, c_view, B, a_val, K, "B")

    clib = core_lib()
    bind_zgemm(clib)
    if not hasattr(clib, "ozaki_zgemm_mpfr"):
        raise NotImplementedError("libmetal_ozaki_core.dylib does not export ozaki_zgemm_mpfr")
    c64_p = ct.POINTER(Complex64)
    rc = clib.ozaki_zgemm_mpfr(
        c_order, c_ta, c_tb, M, N, K,
        a_val, a_view.ctypes.data_as(c64_p), lda,
        b_view.ctypes.data_as(c64_p), ldb,
        b_val, c_view.ctypes.data_as(c64_p), ldc,
        prec_i,
    )
    if rc != 0:
        raise RuntimeError(f"ozaki_zgemm_mpfr failed (rc={rc}, has_mpfr={clib.ozaki_has_mpfr()})")
    return c_view


def zgemm_ref(
    A,
    B,
    *,
    alpha: complex | float = 1.0 + 0.0j,
    beta: complex | float = 0.0 + 0.0j,
    C: np.ndarray | None = None,
    trans_a: bool | int | str = False,
    trans_b: bool | int | str = False,
    conj_a: bool = False,
    conj_b: bool = False,
    order: str | int = "C",
    s: int = 18,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_LIMB16,
    k_block_size: int = 65536,
) -> np.ndarray:
    """Call C11 Layer-2/3 2M Gaussian-CRT mathematical reference ZGEMM."""
    from .api import _parse_order

    c_order = _parse_order(order)
    ta, ca = parse_complex_trans_conj(trans_a, conj_a, "trans_a", "conj_a")
    tb, cb = parse_complex_trans_conj(trans_b, conj_b, "trans_b", "conj_b")
    a_val = validate_complex_scalar(alpha, "alpha")
    b_val = validate_complex_scalar(beta, "beta")
    s_i = profile_abi.bounded_int(s, "s", 1, OZAKI_Z2M_MAX_MODULI)
    scale_i = profile_abi.bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = profile_abi.bounded_int(crt_mode, "crt_mode", 0, 3)
    kb_i = profile_abi.bounded_int(k_block_size, "k_block_size", 0)

    a_view, (M, K), c_ta, lda = prepare_complex_input_operand(A, ta, ca, c_order, "A")
    b_view, (K2, N), c_tb, ldb = prepare_complex_input_operand(B, tb, cb, c_order, "B")
    if K != K2:
        raise ValueError(f"Incompatible zgemm_ref shapes: op(A)={(M, K)}, op(B)={(K2, N)}")
    c_view, ldc = prepare_complex_output_c(C, M, N, b_val, c_order)
    check_complex_c_overlap(C, c_view, A, a_val, K, "A")
    check_complex_c_overlap(C, c_view, B, a_val, K, "B")

    clib = core_lib()
    bind_zgemm(clib)
    if not hasattr(clib, "ozaki_zgemm_ref"):
        raise NotImplementedError("libmetal_ozaki_core.dylib does not export ozaki_zgemm_ref")
    c64_p = ct.POINTER(Complex64)
    rc = clib.ozaki_zgemm_ref(
        c_order, c_ta, c_tb, M, N, K,
        a_val, a_view.ctypes.data_as(c64_p), lda,
        b_view.ctypes.data_as(c64_p), ldb,
        b_val, c_view.ctypes.data_as(c64_p), ldc,
        s_i, scale_i, crt_i, kb_i,
    )
    if rc != 0:
        raise RuntimeError(f"ozaki_zgemm_ref failed (rc={rc})")
    return c_view
