"""Metal DGEMM, panel scheduling, and profiling bindings."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import math
import os
import numpy as np

from . import _metal_profile as profile_abi
from . import zgemm as zgemm_abi
from ._lib import (
    OPENBLAS_INSTALL_HINT,
    OZAKI_COL_MAJOR,
    OZAKI_CRT_LIMB16,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
    _autoregister_scipy_openblas_once,
    _bind_cpu_blas_symbols,
    _build_dir,
    _require_sme_neon,
    _resolve_resource_profile,
)
from ._metal_profile import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_CPU_SME_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64,
    OZAKI_PRECISION_NONE,
)
from .api import (
    _INT32_MAX,
    _NATIVE_F64,
    _as_contiguous_real_f64_2d,
    _check_col_major_ld,
    _check_row_major_ld,
    _contains_bool_in_sequence,
    _is_real_numeric_dtype,
    _parse_order,
    _parse_trans,
    _prepare_input_operand,
    _prepare_output_c,
    _validate_blas_view_strides,
    _validate_real_scalar,
)

OZAKI_METAL_PIPE_HYBRID_REF = 0
OZAKI_METAL_PIPE_FULL_GPU = 1

OZAKI_METAL_TILE_AUTO = 0
OZAKI_METAL_TILE_32x32_1SG = 1
OZAKI_METAL_TILE_128x64_4SG = 2

_MTL_LIB = None


def metal_lib() -> ctypes.CDLL:
    global _MTL_LIB
    if _MTL_LIB is None:
        path = _build_dir() / "libmetal_ozaki.dylib"
        if not path.exists():
            raise FileNotFoundError(f"Metal library not found at {path}; run `make build` first.")
        lib = ctypes.CDLL(str(path))
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)

        lib.ozaki_metal_is_available.argtypes = []
        lib.ozaki_metal_is_available.restype = ctypes.c_int
        lib.ozaki_metal_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        lib.ozaki_metal_create.restype = ctypes.c_void_p
        create_profile = getattr(lib, "ozaki_metal_create_with_resource_profile", None)
        if create_profile is not None:
            create_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
            create_profile.restype = ctypes.c_void_p
        lib.ozaki_metal_destroy.argtypes = [ctypes.c_void_p]
        lib.ozaki_metal_destroy.restype = None
        lib.ozaki_metal_trim_workspace.argtypes = [ctypes.c_void_p]
        lib.ozaki_metal_trim_workspace.restype = None

        lib.ozaki_metal_device_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.ozaki_metal_device_name.restype = None
        if hasattr(lib, "ozaki_metal_last_gemm_pso_name"):
            lib.ozaki_metal_last_gemm_pso_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
            lib.ozaki_metal_last_gemm_pso_name.restype = None
        lib.ozaki_metal_active_tile.argtypes = [ctypes.c_void_p, c_i32_p, c_i32_p, c_i32_p]
        lib.ozaki_metal_active_tile.restype = None
        lib.ozaki_metal_max_safe_k_block.argtypes = [ctypes.c_void_p]
        lib.ozaki_metal_max_safe_k_block.restype = ctypes.c_int
        lib.ozaki_metal_int8_lowbit_exact_gt24.argtypes = [ctypes.c_void_p]
        lib.ozaki_metal_int8_lowbit_exact_gt24.restype = ctypes.c_int

        lib.ozaki_metal_int8_gemm_raw.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i8_p, c_i8_p, c_i32_p, c_dbl_p,
        ]
        lib.ozaki_metal_int8_gemm_raw.restype = ctypes.c_int

        lib.ozaki_metal_int8_gemm_mod_u8.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i8_p, c_i8_p, c_u16_p, ctypes.c_int, c_u8_p, c_dbl_p,
        ]
        lib.ozaki_metal_int8_gemm_mod_u8.restype = ctypes.c_int

        lib.ozaki_metal_dgemm.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, c_dbl_p, c_dbl_p,
        ]
        lib.ozaki_metal_dgemm.restype = ctypes.c_int

        profile_abi.bind(lib)
        profile_abi.bind_phase4(lib)
        zgemm_abi.bind_prepare_b_dgemm(lib)
        zgemm_abi.bind_zgemm(lib)
        _bind_cpu_blas_symbols(lib)
        _autoregister_scipy_openblas_once(lib)
        _MTL_LIB = lib
    return _MTL_LIB


def _validated_moduli(moduli, batch):
    if isinstance(moduli, np.ndarray):
        if moduli.ndim != 1 or not np.issubdtype(moduli.dtype, np.integer):
            raise ValueError(f"moduli ndarray must be 1D integer, got shape={moduli.shape}, dtype={moduli.dtype}")
        mod_seq = moduli.tolist()
    else:
        if isinstance(moduli, (str, bytes)):
            raise ValueError("moduli must be a 1D sequence of integers in [2, 256]")
        try:
            mod_seq = list(moduli)
        except TypeError as exc:
            raise ValueError("moduli must be a 1D sequence of integers in [2, 256]") from exc

    if len(mod_seq) != batch:
        raise ValueError(f"moduli length ({len(mod_seq)}) must equal batch ({batch})")
    validated_mods: list[int] = []
    for m in mod_seq:
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)):
            raise ValueError(f"modulus must be an integer, got {m!r} ({type(m).__name__})")
        mi = int(m)
        if mi < 2 or mi > 256:
            raise ValueError(f"modulus {mi} out of valid range [2, 256]")
        validated_mods.append(mi)

    return np.ascontiguousarray(validated_mods, dtype=np.uint16)


def metal_is_available() -> bool:
    return bool(metal_lib().ozaki_metal_is_available())


_PHASE4_METAL_SYMBOLS = (
    "ozaki_metal_gemm_options_init",
    "ozaki_metal_dgemm_blas",
    "ozaki_metal_dgemm_strided_batched",
    "ozaki_metal_dgemm_batch",
)
_PHASE5_PREPARE_B_DGEMM_SYMBOLS = (
    "ozaki_metal_prepare_b_dgemm",
    "ozaki_metal_dgemm_prepared_b",
    "ozaki_metal_prepared_b_destroy",
)
_PHASE5_ZGEMM_SYMBOLS = (
    "ozaki_zgemm_options_init",
    "ozaki_metal_zgemm_blas",
    "ozaki_metal_prepare_b_zgemm",
    "ozaki_metal_zgemm_prepared_b",
    "ozaki_metal_prepared_b_zgemm_destroy",
)
_INT64_MAX = (1 << 63) - 1


def metal_has_phase4_blas() -> bool:
    try:
        lib = metal_lib()
    except (FileNotFoundError, OSError):
        return False
    if not bool(lib.ozaki_metal_is_available()):
        return False
    return all(hasattr(lib, sym) for sym in _PHASE4_METAL_SYMBOLS)


def metal_has_prepare_b_dgemm() -> bool:
    try:
        lib = metal_lib()
    except (FileNotFoundError, OSError):
        return False
    if not bool(lib.ozaki_metal_is_available()):
        return False
    return all(hasattr(lib, sym) for sym in _PHASE5_PREPARE_B_DGEMM_SYMBOLS)


def metal_has_phase5_zgemm() -> bool:
    try:
        lib = metal_lib()
    except (FileNotFoundError, OSError):
        return False
    if not bool(lib.ozaki_metal_is_available()):
        return False
    return all(hasattr(lib, sym) for sym in _PHASE5_ZGEMM_SYMBOLS)


def _require_metal_symbol(lib: ctypes.CDLL, name: str):
    if not hasattr(lib, name):
        raise NotImplementedError(
            f"libmetal_ozaki.dylib does not export {name!r}; rebuild with Phase 4 Metal BLAS."
        )
    return getattr(lib, name)


def _check_explicit_openblas_available(lib, backend_i: int) -> None:
    if backend_i != OZAKI_BACKEND_OPENBLAS:
        return
    if hasattr(lib, "ozaki_cpu_openblas_available") and not bool(lib.ozaki_cpu_openblas_available()):
        raise RuntimeError(
            "OpenBLAS backend requested (backend='openblas') but no LP64 OpenBLAS library could be loaded. "
            f"{OPENBLAS_INSTALL_HINT}"
        )


def _check_real_gemm_backends(lib, opts: profile_abi.GemmOptions, *, require_openblas=True) -> None:
    if opts.backend == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(lib, "backend")
    if opts.cpu_fallback_backend == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(lib, "cpu_fallback")
    if require_openblas:
        _check_explicit_openblas_available(lib, opts.backend)
    _apply_legacy_sme_override(lib, opts)


def _apply_legacy_sme_override(lib, opts: profile_abi.GemmOptions | zgemm_abi.ZgemmOptions) -> None:
    if (
        opts.backend != OZAKI_BACKEND_AUTO
        or opts.cpu_fallback_backend != OZAKI_BACKEND_AUTO
        or hasattr(lib, "ozaki_cpu_sme_neon_available")
        or os.environ.get("OZAKI_AUTO_FALLBACK_CPU", "").lower() != "sme_neon"
    ):
        return

    # Older libraries would reject an unknown fallback environment value. Pass
    # their Option A result explicitly so they still apply the normal GPU threshold.
    environment_backend = os.environ.get("OZAKI_BACKEND", "").lower()
    if environment_backend not in ("", "auto"):
        opts.cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON
    elif isinstance(opts, zgemm_abi.ZgemmOptions):
        resolve = getattr(lib, "ozaki_cpu_resolve_auto_zgemm_backend", None)
        opts.cpu_fallback_backend = resolve() if resolve is not None else OZAKI_BACKEND_CPU_NEON
    else:
        resolve = getattr(lib, "ozaki_cpu_resolve_auto_backend", None)
        opts.cpu_fallback_backend = resolve(0) if resolve is not None else OZAKI_BACKEND_CPU_NEON


def _format_gemm_failure(lib, fn_name: str, rc: int, backend_i: int, fallback_i: int) -> str:
    msg = f"{fn_name} failed (rc={rc})"
    if rc != -1:
        return msg
    env_be = (os.environ.get("OZAKI_BACKEND") or "").lower()
    env_fb = (os.environ.get("OZAKI_AUTO_FALLBACK_CPU") or "").lower()
    effective_auto = backend_i == OZAKI_BACKEND_AUTO and env_be in ("", "auto")
    wants_openblas = (
        backend_i == OZAKI_BACKEND_OPENBLAS
        or (backend_i == OZAKI_BACKEND_AUTO and env_be == "openblas")
        or (
            effective_auto
            and (
                fallback_i == OZAKI_BACKEND_OPENBLAS
                or (fallback_i == OZAKI_BACKEND_AUTO and env_fb == "openblas")
            )
        )
    )
    if wants_openblas:
        ob_ok = (
            bool(lib.ozaki_cpu_openblas_available())
            if hasattr(lib, "ozaki_cpu_openblas_available")
            else False
        )
        if not ob_ok:
            return f"{msg}: OpenBLAS backend is unavailable. {OPENBLAS_INSTALL_HINT}"
    return msg


def _as_contiguous_int8_planes(raw, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray)):
        raise TypeError(f"{name} must be an integer array, got {type(raw).__name__}")
    if isinstance(raw, np.ndarray):
        if raw.dtype.kind not in ("i", "u"):
            raise TypeError(f"{name} must have integer dtype, got {raw.dtype}")
        probe = raw
    else:
        if _contains_bool_in_sequence(raw):
            raise TypeError(f"{name} must contain integer values, not bool")
        probe = np.asarray(raw)
        if probe.dtype.kind not in ("i", "u"):
            raise TypeError(f"{name} must have integer dtype, got {probe.dtype}")
    if probe.size > 0 and probe.dtype != np.int8:
        min_v = int(probe.min())
        max_v = int(probe.max())
        if min_v < -128 or max_v > 127:
            raise ValueError(f"{name} integer values must be in [-128, 127], got [{min_v}, {max_v}]")
    return np.ascontiguousarray(probe, dtype=np.int8)


def _validate_bool_flag(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _infer_order_from_c(C: np.ndarray) -> int:
    if not isinstance(C, np.ndarray):
        raise TypeError(f"C must be a writeable float64 numpy.ndarray, got {type(C).__name__}")
    if C.dtype != _NATIVE_F64:
        raise ValueError(f"C must have native float64 dtype, got {C.dtype}")
    if not C.flags.writeable:
        raise ValueError("C must be writeable")
    if C.ndim != 2:
        raise ValueError(f"C must be a 2D matrix, got shape {C.shape}")
    M, N = C.shape
    e0, e1 = _validate_blas_view_strides(C, "C")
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


def _validate_3d_blas_view_strides(arr: np.ndarray, name: str) -> tuple[int, int, int]:
    """Validate 3D float64 view strides and return element strides (eb, e0, e1)."""
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3D array, got shape {arr.shape}")
    if arr.ctypes.data % 8 != 0 and arr.size > 0:
        raise ValueError(f"{name} data pointer is not 8-byte aligned")
    sb, s0, s1 = arr.strides
    if sb < 0 or s0 < 0 or s1 < 0:
        raise ValueError(f"{name} has negative stride {arr.strides}; negative strides are not supported")
    if sb % 8 != 0 or s0 % 8 != 0 or s1 % 8 != 0:
        raise ValueError(f"{name} has non-8-byte-aligned stride {arr.strides}")
    eb = sb // 8
    if eb > _INT64_MAX:
        raise ValueError(f"{name} batch stride {eb} exceeds int64 limit")
    return eb, s0 // 8, s1 // 8


def _infer_order_from_3d_c(C_batch: np.ndarray) -> int:
    if not isinstance(C_batch, np.ndarray):
        raise TypeError(f"C_batch must be a writeable float64 3D numpy.ndarray, got {type(C_batch).__name__}")
    if C_batch.dtype != _NATIVE_F64:
        raise ValueError(f"C_batch must have native float64 dtype, got {C_batch.dtype}")
    if not C_batch.flags.writeable:
        raise ValueError("C_batch must be writeable")
    if C_batch.ndim != 3:
        raise ValueError(f"C_batch must be a 3D array, got shape {C_batch.shape}")
    batch, M, N = C_batch.shape
    _, e0, e1 = _validate_3d_blas_view_strides(C_batch, "C_batch")
    if batch == 0:
        if C_batch.flags.f_contiguous and not C_batch.flags.c_contiguous:
            return OZAKI_COL_MAJOR
        return OZAKI_ROW_MAJOR
    ld_row = _check_row_major_ld(M, N, e0, e1)
    ld_col = _check_col_major_ld(M, N, e0, e1)
    if ld_row is not None and ld_col is not None:
        if M > 0 and N > 0 and e0 == 1 and e1 != 1:
            return OZAKI_COL_MAJOR
        return OZAKI_ROW_MAJOR
    if ld_row is not None:
        return OZAKI_ROW_MAJOR
    if ld_col is not None:
        return OZAKI_COL_MAJOR
    raise ValueError(
        f"C_batch view with shape={C_batch.shape} and slice element strides=({e0}, {e1}) "
        f"does not have a valid RowMajor or ColMajor BLAS layout"
    )


def _prepare_3d_input_operand(
    raw: np.ndarray,
    trans: bool,
    c_order: int,
    name: str,
) -> tuple[np.ndarray, int, tuple[int, int], int, int, int]:
    """Resolve 3D batched float64 operand without copying when valid C/F slices exist."""
    if not _is_real_numeric_dtype(raw.dtype):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    if raw.ndim != 3:
        raise ValueError(f"{name} must be a 3D array, got shape {raw.shape}")

    if raw.dtype == _NATIVE_F64:
        arr = raw
    elif c_order == OZAKI_COL_MAJOR:
        arr = np.ascontiguousarray(raw.transpose(0, 2, 1), dtype=np.float64).transpose(0, 2, 1)
    else:
        arr = np.array(raw, dtype=np.float64, order="C")

    op = arr.transpose(0, 2, 1) if trans else arr
    batch, rows, cols = op.shape
    if batch > _INT32_MAX or rows > _INT32_MAX or cols > _INT32_MAX:
        raise ValueError(f"{name} dimensions {op.shape} exceed int32 limit")

    eb, e0, e1 = _validate_3d_blas_view_strides(op, name)

    if batch == 0:
        ld = max(1, cols) if c_order == OZAKI_ROW_MAJOR else max(1, rows)
        return op, 0, (rows, cols), OZAKI_NO_TRANS, ld, eb

    if c_order == OZAKI_ROW_MAJOR:
        ld_row = _check_row_major_ld(rows, cols, e0, e1)
        if ld_row is not None:
            return op, batch, (rows, cols), OZAKI_NO_TRANS, ld_row, eb
        ld_col = _check_col_major_ld(rows, cols, e0, e1)
        if ld_col is not None:
            return op, batch, (rows, cols), OZAKI_TRANS, ld_col, eb
    else:
        ld_col = _check_col_major_ld(rows, cols, e0, e1)
        if ld_col is not None:
            return op, batch, (rows, cols), OZAKI_NO_TRANS, ld_col, eb
        ld_row = _check_row_major_ld(rows, cols, e0, e1)
        if ld_row is not None:
            return op, batch, (rows, cols), OZAKI_TRANS, ld_row, eb

    raise ValueError(
        f"{name} view with shape={op.shape} and slice element strides=({e0}, {e1}) "
        f"does not have a valid BLAS C or F leading dimension"
    )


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


def _prepare_3d_output_c(
    C_batch: np.ndarray | None,
    batch: int,
    M: int,
    N: int,
    beta: float,
    c_order: int,
) -> tuple[np.ndarray, int, int]:
    if C_batch is None:
        if batch > 0 and M > 0 and N > 0 and beta != 0.0:
            raise ValueError("C_batch must be provided when beta != 0.0")
        if c_order == OZAKI_COL_MAJOR:
            c_arr = np.zeros((batch, N, M), dtype=np.float64, order="C").transpose(0, 2, 1)
            ldc = max(1, M)
        else:
            c_arr = np.zeros((batch, M, N), dtype=np.float64, order="C")
            ldc = max(1, N)
        stride_c = M * N
        if stride_c > _INT64_MAX:
            raise ValueError(f"C_batch slice stride {stride_c} exceeds int64 limit")
        return c_arr, ldc, stride_c

    if not isinstance(C_batch, np.ndarray):
        raise TypeError(f"C_batch must be a writeable float64 3D numpy.ndarray, got {type(C_batch).__name__}")
    if C_batch.dtype != _NATIVE_F64:
        raise ValueError(f"C_batch must have native float64 dtype, got {C_batch.dtype}")
    if not C_batch.flags.writeable:
        raise ValueError("C_batch must be writeable")
    if C_batch.ndim != 3 or C_batch.shape != (batch, M, N):
        raise ValueError(f"C_batch must have shape {(batch, M, N)}, got {C_batch.shape}")

    eb, e0, e1 = _validate_3d_blas_view_strides(C_batch, "C_batch")
    if batch == 0:
        ldc = max(1, N) if c_order == OZAKI_ROW_MAJOR else max(1, M)
        return C_batch, ldc, eb
    if c_order == OZAKI_ROW_MAJOR:
        ldc = _check_row_major_ld(M, N, e0, e1)
        if ldc is None:
            raise ValueError(
                f"C_batch view with shape={C_batch.shape} and slice element strides=({e0}, {e1}) "
                f"is not a valid RowMajor (order='C') BLAS layout"
            )
        outer, inner = M, N
    else:
        ldc = _check_col_major_ld(M, N, e0, e1)
        if ldc is None:
            raise ValueError(
                f"C_batch view with shape={C_batch.shape} and slice element strides=({e0}, {e1}) "
                f"is not a valid ColMajor (order='F') BLAS layout"
            )
        outer, inner = N, M

    if _strided_batch_slices_overlap(batch, outer, inner, ldc, eb):
        raise ValueError(
            f"C_batch batch element stride ({eb}) causes overlapping active output slices "
            f"(batch={batch}, outer={outer}, inner={inner}, ld={ldc})"
        )
    return C_batch, ldc, eb


def _validate_batch_container(value, name: str) -> None:
    if isinstance(value, np.ndarray):
        if value.ndim != 3:
            raise ValueError(f"{name} ndarray must be 3D (batch, rows, cols), got shape {value.shape}")
        return
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a 3D numpy.ndarray or sequence of 2D matrices, got {type(value).__name__}")


def _check_disjoint_c_views(c_views: list[np.ndarray], M: int, N: int, ldc: int, c_order: int) -> None:
    if len(c_views) <= 1 or M == 0 or N == 0:
        return
    outer, inner = (M, N) if c_order == OZAKI_ROW_MAJOR else (N, M)
    span_bytes = ((outer - 1) * ldc + inner) * 8
    entries = sorted((v.ctypes.data, idx) for idx, v in enumerate(c_views))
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


class MetalContext:
    """A Metal context with its own resource profile.

    The profile argument applies to this context. CPU worker pools use
    the process-wide OZAKI_RESOURCE_PROFILE.
    """

    def __init__(self, tile_preset: int = OZAKI_METAL_TILE_AUTO, *, profile: str | None = None):
        tile_preset = profile_abi.bounded_int(tile_preset, "tile_preset", 0, 2)
        err = ctypes.create_string_buffer(2048)
        resolved_profile = _resolve_resource_profile(profile)
        lib = metal_lib()
        create_profile = getattr(lib, "ozaki_metal_create_with_resource_profile", None)
        if create_profile is not None:
            self._resource_profile = resolved_profile
            self._ptr = create_profile(tile_preset, resolved_profile.encode("ascii"), err, len(err))
        elif resolved_profile == "performance" or (
            profile is None and os.environ.get("OZAKI_RESOURCE_PROFILE") not in ("balanced", "background")
        ):
            self._resource_profile = "performance"
            self._ptr = lib.ozaki_metal_create(tile_preset, err, len(err))
        else:
            raise RuntimeError(
                f"Resource profile {resolved_profile!r} requires an updated libmetal_ozaki.dylib "
                "(the loaded native library does not support resource profiles)"
            )
        if not self._ptr:
            raise RuntimeError(f"ozaki_metal_create failed: {err.value.decode('utf-8', 'replace')}")

    @property
    def profile(self) -> str:
        """Metal resource policy captured when the context was created."""
        return self._resource_profile

    def _require_open(self) -> int:
        ptr = getattr(self, "_ptr", None)
        if not ptr:
            raise RuntimeError("MetalContext is closed")
        return ptr

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            metal_lib().ozaki_metal_destroy(ptr)

    def trim_workspace(self) -> None:
        """Release idle Metal, solver, and FastMM workspace buffers."""
        metal_lib().ozaki_metal_trim_workspace(self._require_open())

    def solve_mxp(self, A, b, *, sym_pos=False, prec="auto",
                  target_hpl_err=0.01, return_info=False):
        """Solve a real or complex system with three-stage mixed precision."""
        from .mxp import solve_mxp

        return solve_mxp(A, b, ctx=self, sym_pos=sym_pos, prec=prec,
                         target_hpl_err=target_hpl_err, return_info=return_info)

    def zlu_factor(self, A, **options):
        """Factor a complex matrix and return packed LU and zero-based pivots."""
        from .zsolver import zlu_factor

        return zlu_factor(A, ctx=self, **options)

    def zcholesky(self, A, **options):
        """Factor the active lower triangle of a complex HPD matrix."""
        from .zsolver import zcholesky

        return zcholesky(A, ctx=self, **options)

    def zsolve(self, A, b, *, sym_pos=False, return_info=False, **options):
        """Solve a complex system with Ozaki-II iterative refinement."""
        from .zsolver import zsolve

        return zsolve(A, b, ctx=self, sym_pos=sym_pos, return_info=return_info, **options)

    def gemm_fastmm(self, A, B, *, algo="auto", s=0, alpha=1.0, beta=0.0,
                    C=None, return_info=False):
        """Use lossless FastMM. By default, use 16 real or 18 complex 2M moduli."""
        from .fastmm import gemm_fastmm

        return gemm_fastmm(A, B, ctx=self, algo=algo, s=s, alpha=alpha, beta=beta,
                           C=C, return_info=return_info)

    def __enter__(self) -> MetalContext:
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        self.close()

    @property
    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        metal_lib().ozaki_metal_device_name(self._require_open(), buf, 256)
        return buf.value.decode("utf-8", "replace")

    @property
    def last_gemm_pso_name(self) -> str:
        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_last_gemm_pso_name")
        buf = ctypes.create_string_buffer(128)
        fn(self._require_open(), buf, 128)
        return buf.value.decode("utf-8", "replace")

    @property
    def active_tile(self) -> tuple[int, int, int]:
        sm, sn, nsg = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        metal_lib().ozaki_metal_active_tile(self._require_open(), ctypes.byref(sm), ctypes.byref(sn), ctypes.byref(nsg))
        return sm.value, sn.value, nsg.value

    @property
    def max_safe_k_block(self) -> int:
        return int(metal_lib().ozaki_metal_max_safe_k_block(self._require_open()))

    @property
    def int8_lowbit_exact_gt24(self) -> bool:
        return bool(metal_lib().ozaki_metal_int8_lowbit_exact_gt24(self._require_open()))

    def int8_gemm_raw(self, A_mod: np.ndarray, B_mod_nk: np.ndarray) -> np.ndarray:
        ptr = self._require_open()
        a = _as_contiguous_int8_planes(A_mod, "A_mod")
        b = _as_contiguous_int8_planes(B_mod_nk, "B_mod_nk")
        if a.ndim == 2:
            a = a[None, :, :]
        elif a.ndim != 3:
            raise ValueError(f"A_mod must be 2D or 3D, got shape {a.shape}")
        if b.ndim == 2:
            b = b[None, :, :]
        elif b.ndim != 3:
            raise ValueError(f"B_mod_nk must be 2D or 3D, got shape {b.shape}")
        batch, M, K = a.shape
        batch_b, N, K2 = b.shape
        if batch != batch_b or K != K2 or batch <= 0 or M <= 0 or N <= 0 or K <= 0:
            raise ValueError(f"Incompatible int8_gemm_raw shapes: A={a.shape}, B={b.shape}")
        if max(batch, M, N, K) >= 2**31:
            raise ValueError("int8_gemm_raw dimensions must fit in int32")
        c = np.zeros((batch, M, N), dtype=np.int32)
        rc = metal_lib().ozaki_metal_int8_gemm_raw(
            ptr, batch, M, N, K,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            None,
        )
        if rc != 0:
            raise RuntimeError(f"ozaki_metal_int8_gemm_raw failed (rc={rc})")
        return c

    def int8_gemm_mod_u8(
        self,
        A_mod: np.ndarray,
        B_mod_nk: np.ndarray,
        moduli: list[int] | tuple[int, ...],
        k_block_size: int = 0,
    ) -> np.ndarray:
        ptr = self._require_open()
        k_block_size = profile_abi.bounded_int(k_block_size, "k_block_size", 0)
        a = _as_contiguous_int8_planes(A_mod, "A_mod")
        b = _as_contiguous_int8_planes(B_mod_nk, "B_mod_nk")
        if a.ndim == 2:
            a = a[None, :, :]
        elif a.ndim != 3:
            raise ValueError(f"A_mod must be 2D or 3D, got shape {a.shape}")
        if b.ndim == 2:
            b = b[None, :, :]
        elif b.ndim != 3:
            raise ValueError(f"B_mod_nk must be 2D or 3D, got shape {b.shape}")
        batch, M, K = a.shape
        batch_b, N, K2 = b.shape
        if batch != batch_b or K != K2 or batch <= 0 or M <= 0 or N <= 0 or K <= 0:
            raise ValueError(f"Incompatible int8_gemm_mod_u8 shapes: A={a.shape}, B={b.shape}")
        if max(batch, M, N, K) >= 2**31:
            raise ValueError("int8_gemm_mod_u8 dimensions must fit in int32")

        mods = _validated_moduli(moduli, batch)
        c = np.zeros((batch, M, N), dtype=np.uint8)
        rc = metal_lib().ozaki_metal_int8_gemm_mod_u8(
            ptr, batch, M, N, K,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            mods.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            k_block_size,
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            None,
        )
        if rc != 0:
            raise RuntimeError(f"ozaki_metal_int8_gemm_mod_u8 failed (rc={rc})")
        return c

    def dgemm(
        self,
        A: np.ndarray,
        B: np.ndarray,
        s: int = 16,
        scale_mode: int = OZAKI_SCALE_FAST,
        crt_mode: int = OZAKI_CRT_LIMB16,
        pipe_mode: int = OZAKI_METAL_PIPE_FULL_GPU,
        k_block_size: int = 0,
    ) -> np.ndarray:
        ptr = self._require_open()
        s = profile_abi.bounded_int(s, "s", 1, 24)
        scale_mode = profile_abi.bounded_int(scale_mode, "scale_mode", 0, 1)
        crt_mode = profile_abi.bounded_int(crt_mode, "crt_mode", 0, 4)
        pipe_mode = profile_abi.bounded_int(pipe_mode, "pipe_mode", 0, 1)
        k_block_size = profile_abi.bounded_int(k_block_size, "k_block_size", 0)
        a = _as_contiguous_real_f64_2d(A, "A")
        b = _as_contiguous_real_f64_2d(B, "B")
        M, K = a.shape
        K2, N = b.shape
        if K != K2 or M <= 0 or N <= 0 or K <= 0:
            raise ValueError(f"Incompatible dgemm shapes: A={a.shape}, B={b.shape}")
        if max(M, N, K) >= 2**31:
            raise ValueError("dgemm dimensions must fit in int32")
        c = np.zeros((M, N), dtype=np.float64)
        rc = metal_lib().ozaki_metal_dgemm(
            ptr, M, N, K,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            s, scale_mode, crt_mode, pipe_mode, k_block_size,
            None, None, None,
        )
        if rc != 0:
            raise RuntimeError(f"ozaki_metal_dgemm failed (rc={rc})")
        return c

    @property
    def memory_limits(self) -> dict:
        max_buffer, recommended = ctypes.c_uint64(), ctypes.c_uint64()
        metal_lib().ozaki_metal_device_memory_limits(self._require_open(), ctypes.byref(max_buffer),
                                                      ctypes.byref(recommended))
        return {"max_buffer_length_bytes": max_buffer.value, "recommended_working_set_bytes": recommended.value}

    def dgemm_phase3(self, A, B, *, s=16, scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
                     panel_rows=0, slots=1, scale_backend="cpu", encode_backend="gpu", profile=False,
                     points=None, k_block_size=0):
        """Return (C, stats). Pass points=[(row, col), ...] for independent residue checks.

        panel_rows=0 selects a full matrix. One or two slots select serial or pipelined panels.
        profile='stages' isolates GPU stages. 'fused' records production command-buffer boundaries.
        """
        ctx_ptr = self._require_open()
        a = _as_contiguous_real_f64_2d(A, "A")
        b = _as_contiguous_real_f64_2d(B, "B")
        if a.shape[1] != b.shape[0]:
            raise ValueError(f"Incompatible dgemm_phase3 shapes: A={a.shape}, B={b.shape}")
        m, k = a.shape
        n = b.shape[1]
        if min(m, n, k) <= 0 or max(m, n, k) >= 2**31:
            raise ValueError("Matrix dimensions must be positive int32 values")
        s = profile_abi.bounded_int(s, "s", 1, 24)
        scale_mode = profile_abi.bounded_int(scale_mode, "scale_mode", 0, 1)
        crt_mode = profile_abi.bounded_int(crt_mode, "crt_mode", 0, 4)
        opts, timing = profile_abi.setup(m, panel_rows, slots, scale_backend, encode_backend, k_block_size, profile)
        samples, values = profile_abi.sample_buffers(points, m, n, s)
        c = np.empty((m, n), dtype=np.float64)
        ptr = ctypes.POINTER(ctypes.c_double)
        rc = metal_lib().ozaki_metal_dgemm_profile(
            ctx_ptr, m, n, k, a.ctypes.data_as(ptr), b.ctypes.data_as(ptr), c.ctypes.data_as(ptr),
            s, scale_mode, crt_mode, ctypes.byref(opts), None,
            ctypes.byref(samples) if samples is not None else None, ctypes.byref(timing))
        if rc != 0:
            raise RuntimeError(f"ozaki_metal_dgemm_profile failed (rc={rc})")
        stats = profile_abi.report(timing)
        if samples is not None:
            stats["samples"] = {name: array.tolist() for name, array in values.items()}
        return c, stats

    def phase3_baseline(self, A_mod, B_mod_nk, moduli, *, kind="raw", panel_rows=0, slots=1,
                        k_block_size=0, profile=False, return_remainders=False):
        """Replay already-encoded planes with the production panel and safe-K geometry."""
        ctx_ptr = self._require_open()
        return_remainders = _validate_bool_flag(return_remainders, "return_remainders")
        a = _as_contiguous_int8_planes(A_mod, "A_mod")
        b = _as_contiguous_int8_planes(B_mod_nk, "B_mod_nk")
        if a.ndim == 2:
            a = a[None, :, :]
        if b.ndim == 2:
            b = b[None, :, :]
        if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[2]:
            raise ValueError(f"Incompatible encoded planes: A={a.shape}, B_NK={b.shape}")
        batch, m, k = a.shape
        n = b.shape[1]
        if min(batch, m, n, k) <= 0 or max(batch, m, n, k) >= 2**31:
            raise ValueError("Expected positive int32 dimensions")
        mods = _validated_moduli(moduli, batch)
        kinds = {"raw": 0, "mod_u8": 1, "mod_i32": 2}
        if kind not in kinds or (return_remainders and kind == "raw"):
            raise ValueError("A complete remainder matrix requires mod_u8 or mod_i32")
        opts, timing = profile_abi.setup(m, panel_rows, slots, "cpu", "gpu", k_block_size, profile)
        rem = np.empty((batch, m, n), dtype=np.uint8) if return_remainders else None
        ptr = ctypes.POINTER(ctypes.c_int8)
        rc = metal_lib().ozaki_metal_int8_gemm_profile(
            ctx_ptr, batch, m, n, k, a.ctypes.data_as(ptr), b.ctypes.data_as(ptr),
            mods.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), kinds[kind],
            ctypes.byref(opts), rem.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if rem is not None else None,
            ctypes.byref(timing))
        if rc != 0:
            raise RuntimeError(f"ozaki_metal_int8_gemm_profile failed (rc={rc})")
        return rem, profile_abi.report(timing)

    def gemm(
        self,
        A,
        B,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        C: np.ndarray | None = None,
        trans_a: bool | int = False,
        trans_b: bool | int = False,
        order: str | int | None = None,
        s: int = 16,
        scale_mode: int = OZAKI_SCALE_FAST,
        crt_mode: int = OZAKI_CRT_LIMB16,
        backend: str | int = "auto",
        cpu_fallback: str | int | None = "auto",
        panel_rows: int = 0,
        slots: int = 1,
        scale_backend: str = "gpu",
        encode_backend: str = "gpu",
        k_block_size: int = 0,
        tile_swizzle_log2: int = 0,
        auto_min_flops: int = 0,
        profile: bool | str = False,
        return_info: bool = False,
    ):
        """Phase 4 BLAS DGEMM: C <- alpha * op(A) * op(B) + beta * C.

        Supports zero-copy C-order/F-order/transposed/strided float64 NumPy views,
        selectable GPU/CPU backends, chip-aware AUTO dispatch, and full telemetry.

        Error contract:
            - Native ``rc == -1`` (invalid arguments, aliasing/overlap, or
              pre-write non-finite inputs) and ``rc == -2`` (buffer allocation
              failure) leave ``C`` untouched.
            - Native ``rc == -3`` (mid-execution Metal command-buffer creation,
              submission, or execution error) drains already-committed GPU work
              and, in multi-tile/3D-blocked paths, may leave ``C`` partially
              updated; callers should discard ``C`` on ``rc == -3``.

        Timeline capture (``profile='stages' | 'fused'``) never raises after a
        successful native GEMM (``rc == 0``). If more native events occurred
        than the pre-allocated buffer capacity, ``info['profile']['events']``
        returns the captured prefix alongside ``events_total``,
        ``events_capacity``, and ``events_truncated=True``.
        """
        ctx_ptr = self._require_open()
        ret_info = _validate_bool_flag(return_info, "return_info")
        ta = _parse_trans(trans_a, "trans_a")
        tb = _parse_trans(trans_b, "trans_b")
        a_val = _validate_real_scalar(alpha, "alpha")
        b_val = _validate_real_scalar(beta, "beta")

        if order is not None:
            c_order = _parse_order(order)
        elif C is not None:
            c_order = _infer_order_from_c(C)
        else:
            c_order = OZAKI_ROW_MAJOR

        a_view, (M, K), c_trans_a, lda = _prepare_input_operand(A, ta, c_order, "A")
        b_view, (K2, N), c_trans_b, ldb = _prepare_input_operand(B, tb, c_order, "B")
        if K != K2:
            raise ValueError(f"Incompatible gemm shapes: op(A)={(M, K)}, op(B)={(K2, N)}")

        if C is None and M > 0 and N > 0 and b_val != 0.0:
            raise ValueError("C must be provided when beta != 0.0")
        c_view, ldc = _prepare_output_c(C, M, N, b_val, c_order)

        opts, info = profile_abi.setup_gemm_options(
            M,
            n=N,
            k=K,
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
            resource_profile=self._resource_profile,
        )

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_dgemm_blas")
        _check_real_gemm_backends(lib, opts)
        dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = fn(
            ctx_ptr,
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
            ctypes.byref(opts),
            ctypes.byref(info),
        )
        if rc != 0:
            raise RuntimeError(
                _format_gemm_failure(lib, "ozaki_metal_dgemm_blas", rc, opts.backend, opts.cpu_fallback_backend)
            )
        if ret_info:
            return c_view, profile_abi.report_gemm_info(info)
        return c_view

    def gemm_batched(
        self,
        A_batch,
        B_batch,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        C_batch=None,
        trans_a: bool | int = False,
        trans_b: bool | int = False,
        order: str | int | None = None,
        s: int = 16,
        scale_mode: int = OZAKI_SCALE_FAST,
        crt_mode: int = OZAKI_CRT_LIMB16,
        backend: str | int = "auto",
        cpu_fallback: str | int | None = "auto",
        panel_rows: int = 0,
        slots: int = 1,
        scale_backend: str = "gpu",
        encode_backend: str = "gpu",
        k_block_size: int = 0,
        tile_swizzle_log2: int = 0,
        auto_min_flops: int = 0,
        profile: bool | str = False,
        return_info: bool = False,
    ):
        """Phase 4 batched BLAS DGEMM for 3D strided arrays or sequences of 2D arrays.

        Error contract:
            - Native ``rc == -1`` (upfront argument, overlap/aliasing, or
              explicit-Metal full-batch non-finite validation failure) occurs
              before any slice writes to ``C_batch``, leaving all slices
              untouched.
            - Native ``rc == -2`` (host/Metal allocation failure) or
              ``rc == -3`` (mid-execution Metal command-buffer/GPU error):
              because batched execution may run slice-by-slice after upfront
              validation, a failure on a subsequent slice can leave earlier
              slices already updated in ``C_batch`` (while draining in-flight
              GPU work). Callers must treat ``C_batch`` as potentially
              partially updated and must not retry in-place with ``beta != 0``
              without discarding or restoring ``C_batch``.
        """
        ctx_ptr = self._require_open()
        ret_info = _validate_bool_flag(return_info, "return_info")
        ta = _parse_trans(trans_a, "trans_a")
        tb = _parse_trans(trans_b, "trans_b")
        a_val = _validate_real_scalar(alpha, "alpha")
        b_val = _validate_real_scalar(beta, "beta")

        _validate_batch_container(A_batch, "A_batch")
        _validate_batch_container(B_batch, "B_batch")
        if C_batch is not None:
            _validate_batch_container(C_batch, "C_batch")

        is_strided_3d = (
            isinstance(A_batch, np.ndarray)
            and isinstance(B_batch, np.ndarray)
            and (C_batch is None or isinstance(C_batch, np.ndarray))
        )

        if is_strided_3d:
            if order is not None:
                c_order = _parse_order(order)
            elif C_batch is not None:
                c_order = _infer_order_from_3d_c(C_batch)
            else:
                c_order = OZAKI_ROW_MAJOR

            a_view, batch_a, (M, K), c_trans_a, lda, stride_a = _prepare_3d_input_operand(
                A_batch, ta, c_order, "A_batch"
            )
            b_view, batch_b, (K2, N), c_trans_b, ldb, stride_b = _prepare_3d_input_operand(
                B_batch, tb, c_order, "B_batch"
            )
            if batch_a != batch_b:
                raise ValueError(
                    f"Incompatible gemm_batched batch counts: A_batch={batch_a}, B_batch={batch_b}"
                )
            if K != K2:
                raise ValueError(
                    f"Incompatible gemm_batched matrix shapes: op(A)={(M, K)}, op(B)={(K2, N)}"
                )

            c_view, ldc, stride_c = _prepare_3d_output_c(
                C_batch, batch_a, M, N, b_val, c_order
            )

            opts, info = profile_abi.setup_gemm_options(
                M,
                n=N,
                k=K,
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
                batch_count=batch_a,
                resource_profile=self._resource_profile,
            )

            lib = metal_lib()
            fn = _require_metal_symbol(lib, "ozaki_metal_dgemm_strided_batched")
            _check_real_gemm_backends(lib, opts)
            dbl_p = ctypes.POINTER(ctypes.c_double)
            rc = fn(
                ctx_ptr,
                c_order,
                c_trans_a,
                c_trans_b,
                M,
                N,
                K,
                a_val,
                a_view.ctypes.data_as(dbl_p),
                lda,
                stride_a,
                b_view.ctypes.data_as(dbl_p),
                ldb,
                stride_b,
                b_val,
                c_view.ctypes.data_as(dbl_p),
                ldc,
                stride_c,
                batch_a,
                ctypes.byref(opts),
                ctypes.byref(info),
            )
            if rc != 0:
                raise RuntimeError(
                    _format_gemm_failure(
                        lib, "ozaki_metal_dgemm_strided_batched", rc, opts.backend, opts.cpu_fallback_backend
                    )
                )
            if ret_info:
                return c_view, profile_abi.report_gemm_info(info)
            return c_view

        # Pointer-array batch mode (sequence of 2D arrays, or mixed sequence/3D inputs).
        batch_count = len(A_batch)
        if len(B_batch) != batch_count:
            raise ValueError(
                f"Incompatible gemm_batched batch counts: A_batch={batch_count}, B_batch={len(B_batch)}"
            )
        if C_batch is not None and len(C_batch) != batch_count:
            raise ValueError(
                f"Incompatible gemm_batched batch counts: A_batch={batch_count}, C_batch={len(C_batch)}"
            )
        if batch_count > _INT32_MAX:
            raise ValueError(f"batch_count {batch_count} exceeds int32 limit")

        if order is not None:
            c_order = _parse_order(order)
        elif C_batch is not None and batch_count > 0:
            c_order = _infer_order_from_c(C_batch[0])
        else:
            c_order = OZAKI_ROW_MAJOR

        dbl_p = ctypes.POINTER(ctypes.c_double)
        if batch_count == 0:
            if isinstance(A_batch, np.ndarray):
                if not _is_real_numeric_dtype(A_batch.dtype):
                    raise TypeError(f"A_batch must have real numeric dtype, got {A_batch.dtype}")
                if A_batch.dtype == _NATIVE_F64:
                    _validate_3d_blas_view_strides(A_batch, "A_batch")
            if isinstance(B_batch, np.ndarray):
                if not _is_real_numeric_dtype(B_batch.dtype):
                    raise TypeError(f"B_batch must have real numeric dtype, got {B_batch.dtype}")
                if B_batch.dtype == _NATIVE_F64:
                    _validate_3d_blas_view_strides(B_batch, "B_batch")
            if isinstance(C_batch, np.ndarray):
                if C_batch.dtype != _NATIVE_F64:
                    raise ValueError(f"C_batch must have native float64 dtype, got {C_batch.dtype}")
                if not C_batch.flags.writeable:
                    raise ValueError("C_batch must be writeable")
                _validate_3d_blas_view_strides(C_batch, "C_batch")
            opts, info = profile_abi.setup_gemm_options(
                0,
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
                batch_count=0,
                resource_profile=self._resource_profile,
            )
            lib = metal_lib()
            fn = _require_metal_symbol(lib, "ozaki_metal_dgemm_batch")
            _check_real_gemm_backends(lib, opts)
            dummy_ptrs = (dbl_p * 1)()
            rc = fn(
                ctx_ptr,
                c_order,
                OZAKI_NO_TRANS,
                OZAKI_NO_TRANS,
                0,
                0,
                0,
                a_val,
                dummy_ptrs,
                1,
                dummy_ptrs,
                1,
                b_val,
                dummy_ptrs,
                1,
                0,
                ctypes.byref(opts),
                ctypes.byref(info),
            )
            if rc != 0:
                raise RuntimeError(
                    _format_gemm_failure(lib, "ozaki_metal_dgemm_batch", rc, opts.backend, opts.cpu_fallback_backend)
                )
            result = C_batch if C_batch is not None else []
            if ret_info:
                return result, profile_abi.report_gemm_info(info)
            return result

        a_views: list[np.ndarray] = []
        b_views: list[np.ndarray] = []
        M = K = N = 0
        c_trans_a = c_trans_b = OZAKI_NO_TRANS
        lda = ldb = 1

        for i in range(batch_count):
            a_v, a_shape, a_tr, a_ld = _prepare_input_operand(
                A_batch[i], ta, c_order, f"A_batch[{i}]"
            )
            b_v, b_shape, b_tr, b_ld = _prepare_input_operand(
                B_batch[i], tb, c_order, f"B_batch[{i}]"
            )
            if a_shape[1] != b_shape[0]:
                raise ValueError(
                    f"Incompatible gemm_batched shapes at index {i}: op(A)={a_shape}, op(B)={b_shape}"
                )
            if i == 0:
                M, K = a_shape
                N = b_shape[1]
                c_trans_a, lda = a_tr, a_ld
                c_trans_b, ldb = b_tr, b_ld
            else:
                if a_shape != (M, K):
                    raise ValueError(
                        f"A_batch[{i}] op shape {a_shape} does not match A_batch[0] op shape {(M, K)}"
                    )
                if b_shape != (K, N):
                    raise ValueError(
                        f"B_batch[{i}] op shape {b_shape} does not match B_batch[0] op shape {(K, N)}"
                    )
                if a_tr != c_trans_a or a_ld != lda:
                    raise ValueError(
                        f"A_batch[{i}] layout/ld ({a_tr}, {a_ld}) does not match A_batch[0] ({c_trans_a}, {lda})"
                    )
                if b_tr != c_trans_b or b_ld != ldb:
                    raise ValueError(
                        f"B_batch[{i}] layout/ld ({b_tr}, {b_ld}) does not match B_batch[0] ({c_trans_b}, {ldb})"
                    )
            a_views.append(a_v)
            b_views.append(b_v)

        c_views: list[np.ndarray] = []
        if C_batch is None:
            if M > 0 and N > 0 and b_val != 0.0:
                raise ValueError("C_batch must be provided when beta != 0.0")
            np_order = "F" if c_order == OZAKI_COL_MAJOR else "C"
            ldc = max(1, N) if c_order == OZAKI_ROW_MAJOR else max(1, M)
            c_views = [
                np.zeros((M, N), dtype=np.float64, order=np_order)
                for _ in range(batch_count)
            ]
        else:
            ldc = 1
            for i in range(batch_count):
                c_v, c_ld = _prepare_output_c(C_batch[i], M, N, b_val, c_order)
                if i == 0:
                    ldc = c_ld
                elif c_ld != ldc:
                    raise ValueError(
                        f"C_batch[{i}] leading dimension {c_ld} does not match C_batch[0] ({ldc})"
                    )
                c_views.append(c_v)
            _check_disjoint_c_views(c_views, M, N, ldc, c_order)

        opts, info = profile_abi.setup_gemm_options(
            M,
            n=N,
            k=K,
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
            batch_count=batch_count,
            resource_profile=self._resource_profile,
        )

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_dgemm_batch")
        _check_real_gemm_backends(lib, opts)
        a_ptrs = (dbl_p * batch_count)(*(v.ctypes.data_as(dbl_p) for v in a_views))
        b_ptrs = (dbl_p * batch_count)(*(v.ctypes.data_as(dbl_p) for v in b_views))
        c_ptrs = (dbl_p * batch_count)(*(v.ctypes.data_as(dbl_p) for v in c_views))

        rc = fn(
            ctx_ptr,
            c_order,
            c_trans_a,
            c_trans_b,
            M,
            N,
            K,
            a_val,
            a_ptrs,
            lda,
            b_ptrs,
            ldb,
            b_val,
            c_ptrs,
            ldc,
            batch_count,
            ctypes.byref(opts),
            ctypes.byref(info),
        )
        if rc != 0:
            raise RuntimeError(
                _format_gemm_failure(lib, "ozaki_metal_dgemm_batch", rc, opts.backend, opts.cpu_fallback_backend)
            )

        result = C_batch if C_batch is not None else c_views
        if ret_info:
            return result, profile_abi.report_gemm_info(info)
        return result

    def prepare_b(
        self,
        B,
        *,
        trans_b: bool | int = False,
        order: str | int = "C",
        s: int = 16,
        scale_mode: int = OZAKI_SCALE_FAST,
        crt_mode: int = OZAKI_CRT_LIMB16,
        backend: str | int = "auto",
        cpu_fallback: str | int | None = "auto",
        scale_backend: str = "gpu",
        encode_backend: str = "gpu",
        k_block_size: int = 0,
        tile_swizzle_log2: int = 0,
        auto_min_flops: int = 0,
    ) -> zgemm_abi.PreparedB:
        """Pre-scale and pre-encode real operand B onto GPU for repeated A_i @ B."""
        ctx_ptr = self._require_open()
        c_order = _parse_order(order)
        tb = _parse_trans(trans_b, "trans_b")
        b_view, (K, N), c_trans_b, ldb = _prepare_input_operand(B, tb, c_order, "B")

        opts, _ = profile_abi.setup_gemm_options(
            1,
            s=s,
            scale_mode=scale_mode,
            crt_mode=crt_mode,
            backend=backend,
            cpu_fallback=cpu_fallback,
            scale_backend=scale_backend,
            encode_backend=encode_backend,
            k_block_size=k_block_size,
            tile_swizzle_log2=tile_swizzle_log2,
            auto_min_flops=auto_min_flops,
            profile=False,
        )
        if opts.scale_mode != OZAKI_SCALE_FAST:
            raise ValueError("prepare_b requires scale_mode=OZAKI_SCALE_FAST (0)")

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_prepare_b_dgemm")
        _check_real_gemm_backends(lib, opts, require_openblas=False)
        pb_ptr = ctypes.c_void_p()
        dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = fn(
            ctx_ptr,
            c_order,
            c_trans_b,
            K,
            N,
            b_view.ctypes.data_as(dbl_p) if K > 0 and N > 0 else None,
            ldb,
            ctypes.byref(opts),
            ctypes.byref(pb_ptr),
        )
        if rc != 0 or not pb_ptr.value:
            raise RuntimeError(f"ozaki_metal_prepare_b_dgemm failed (rc={rc})")

        return zgemm_abi.PreparedB(
            self,
            lib,
            pb_ptr.value,
            order=c_order,
            trans_b=c_trans_b,
            K=K,
            N=N,
            s=int(opts.s),
            scale_mode=int(opts.scale_mode),
            crt_mode=int(opts.crt_mode),
            backend=backend,
            cpu_fallback=cpu_fallback,
            tile_swizzle_log2=int(opts.tile_swizzle_log2),
            auto_min_flops=int(opts.auto_min_flops),
        )

    def gemm_prepared_b(
        self,
        A,
        prepared_b: zgemm_abi.PreparedB,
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
        """Execute real DGEMM reusing a PreparedB handle: C <- alpha * op(A) * op(B) + beta * C.

        Error contract: native ``rc == -1`` and ``rc == -2`` leave ``C``
        untouched. Native ``rc == -3`` (mid-execution Metal GPU error) drains
        in-flight GPU work and may leave ``C`` partially updated; discard ``C``
        on ``rc == -3``.
        """
        ctx_ptr = self._require_open()
        if not isinstance(prepared_b, zgemm_abi.PreparedB):
            raise TypeError(f"prepared_b must be a PreparedB handle, got {type(prepared_b).__name__}")
        if prepared_b._ctx is not self:
            raise ValueError("prepared_b belongs to a different MetalContext")
        pb_ptr = prepared_b._require_open()

        ret_info = _validate_bool_flag(return_info, "return_info")
        ta = _parse_trans(trans_a, "trans_a")
        a_val = _validate_real_scalar(alpha, "alpha")
        b_val = _validate_real_scalar(beta, "beta")
        c_order = prepared_b._order
        K, N = prepared_b.shape

        a_view, (M, K_a), c_trans_a, lda = _prepare_input_operand(A, ta, c_order, "A")
        if K_a != K:
            raise ValueError(
                f"Incompatible gemm_prepared_b shapes: op(A)={(M, K_a)}, prepared B={(K, N)}"
            )
        if C is None and M > 0 and N > 0 and b_val != 0.0:
            raise ValueError("C must be provided when beta != 0.0")
        c_view, ldc = _prepare_output_c(C, M, N, b_val, c_order)

        opts, info = profile_abi.setup_gemm_options(
            M,
            n=N,
            k=K,
            s=prepared_b._s if s is None else s,
            scale_mode=prepared_b._scale_mode if scale_mode is None else scale_mode,
            crt_mode=prepared_b._crt_mode if crt_mode is None else crt_mode,
            backend=prepared_b._backend if backend is None else backend,
            cpu_fallback=prepared_b._cpu_fallback if cpu_fallback is None else cpu_fallback,
            panel_rows=panel_rows,
            slots=slots,
            scale_backend=scale_backend,
            encode_backend=encode_backend,
            k_block_size=k_block_size,
            tile_swizzle_log2=prepared_b._tile_swizzle_log2 if tile_swizzle_log2 is None else tile_swizzle_log2,
            auto_min_flops=prepared_b._auto_min_flops if auto_min_flops is None else auto_min_flops,
            profile=profile,
            resource_profile=self._resource_profile,
        )

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_dgemm_prepared_b")
        _check_real_gemm_backends(lib, opts)
        dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = fn(
            ctx_ptr,
            c_order,
            c_trans_a,
            M,
            N,
            K,
            a_val,
            a_view.ctypes.data_as(dbl_p) if M > 0 and K > 0 else None,
            lda,
            pb_ptr,
            b_val,
            c_view.ctypes.data_as(dbl_p) if M > 0 and N > 0 else None,
            ldc,
            ctypes.byref(opts),
            ctypes.byref(info),
        )
        if rc != 0:
            raise RuntimeError(
                _format_gemm_failure(
                    lib, "ozaki_metal_dgemm_prepared_b", rc, opts.backend, opts.cpu_fallback_backend
                )
            )
        if ret_info:
            return c_view, profile_abi.report_gemm_info(info)
        return c_view

    def zgemm(
        self,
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
        order: str | int | None = None,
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
        return_info: bool = False,
    ):
        """Phase 5 Complex ZGEMM (2M Gaussian-CRT + 4M exact fallback): C <- alpha*op(A)*op(B) + beta*C.

        Error contract:
            - Native ``rc == -1`` (invalid arguments, aliasing/overlap, or
              pre-write non-finite inputs) and ``rc == -2`` (buffer allocation
              failure) leave ``C`` untouched.
            - Native ``rc == -3`` (mid-execution Metal command-buffer creation,
              submission, or execution error) drains already-committed GPU work
              and, in multi-tile/3D-blocked paths, may leave ``C`` partially
              updated; callers should discard ``C`` on ``rc == -3``.

        Timeline capture (``profile='stages' | 'fused'``) never raises after a
        successful native ZGEMM (``rc == 0``). If more native events occurred
        than the pre-allocated buffer capacity, ``info['profile']['events']``
        returns the captured prefix alongside ``events_total``,
        ``events_capacity``, and ``events_truncated=True``.
        """
        ctx_ptr = self._require_open()
        ret_info = _validate_bool_flag(return_info, "return_info")
        ta, ca = zgemm_abi.parse_complex_trans_conj(trans_a, conj_a, "trans_a", "conj_a")
        tb, cb = zgemm_abi.parse_complex_trans_conj(trans_b, conj_b, "trans_b", "conj_b")
        a_val = zgemm_abi.validate_complex_scalar(alpha, "alpha")
        b_val = zgemm_abi.validate_complex_scalar(beta, "beta")

        if order is not None:
            c_order = _parse_order(order)
        elif C is not None:
            c_order = zgemm_abi.infer_order_from_complex_c(C)
        else:
            c_order = OZAKI_ROW_MAJOR

        a_view, (M, K), c_trans_a, lda = zgemm_abi.prepare_complex_input_operand(
            A, ta, ca, c_order, "A"
        )
        b_view, (K2, N), c_trans_b, ldb = zgemm_abi.prepare_complex_input_operand(
            B, tb, cb, c_order, "B"
        )
        if K != K2:
            raise ValueError(f"Incompatible zgemm shapes: op(A)={(M, K)}, op(B)={(K2, N)}")

        c_view, ldc = zgemm_abi.prepare_complex_output_c(C, M, N, b_val, c_order)
        zgemm_abi.check_complex_c_overlap(C, c_view, A, a_val, K, "A")
        zgemm_abi.check_complex_c_overlap(C, c_view, B, a_val, K, "B")

        opts, info = zgemm_abi.setup_zgemm_options(
            M,
            n=N,
            k=K,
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
            resource_profile=self._resource_profile,
        )

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_zgemm_blas")
        _check_explicit_openblas_available(lib, opts.backend)
        _apply_legacy_sme_override(lib, opts)
        c64_p = ctypes.POINTER(zgemm_abi.Complex64)
        rc = fn(
            ctx_ptr,
            c_order,
            c_trans_a,
            c_trans_b,
            M,
            N,
            K,
            a_val,
            a_view.ctypes.data_as(c64_p) if M > 0 and K > 0 else None,
            lda,
            b_view.ctypes.data_as(c64_p) if K > 0 and N > 0 else None,
            ldb,
            b_val,
            c_view.ctypes.data_as(c64_p) if M > 0 and N > 0 else None,
            ldc,
            ctypes.byref(opts),
            ctypes.byref(info),
        )
        if rc != 0:
            raise RuntimeError(
                _format_gemm_failure(
                    lib, "ozaki_metal_zgemm_blas", rc, opts.backend, opts.cpu_fallback_backend
                )
            )
        if ret_info:
            return c_view, zgemm_abi.report_zgemm_info(info)
        return c_view

    def prepare_b_complex(
        self,
        B,
        *,
        trans_b: bool | int | str = False,
        conj_b: bool = False,
        order: str | int = "C",
        s: int = 0,
        scale_mode: int = OZAKI_SCALE_FAST,
        crt_mode: int = OZAKI_CRT_LIMB16,
        backend: str | int = "auto",
        cpu_fallback: str | int | None = "auto",
        algo: str | int = "auto",
        imbalance_delta_bits: int = 12,
        tile_swizzle_log2: int = 0,
        auto_min_flops: int = 0,
    ) -> zgemm_abi.PreparedBComplex:
        """Pre-scale and pre-encode complex operand B onto GPU for repeated A_i @ B."""
        ctx_ptr = self._require_open()
        c_order = _parse_order(order)
        tb, cb = zgemm_abi.parse_complex_trans_conj(trans_b, conj_b, "trans_b", "conj_b")
        b_view, (K, N), c_trans_b, ldb = zgemm_abi.prepare_complex_input_operand(
            B, tb, cb, c_order, "B"
        )

        opts, _ = zgemm_abi.setup_zgemm_options(
            1,
            s=s,
            scale_mode=scale_mode,
            crt_mode=crt_mode,
            backend=backend,
            cpu_fallback=cpu_fallback,
            algo=algo,
            imbalance_delta_bits=imbalance_delta_bits,
            tile_swizzle_log2=tile_swizzle_log2,
            auto_min_flops=auto_min_flops,
            profile=False,
        )
        if opts.scale_mode != OZAKI_SCALE_FAST:
            raise ValueError("prepare_b_complex requires scale_mode=OZAKI_SCALE_FAST (0)")

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_prepare_b_zgemm")
        _apply_legacy_sme_override(lib, opts)
        pb_ptr = ctypes.c_void_p()
        c64_p = ctypes.POINTER(zgemm_abi.Complex64)
        rc = fn(
            ctx_ptr,
            c_order,
            c_trans_b,
            K,
            N,
            b_view.ctypes.data_as(c64_p) if K > 0 and N > 0 else None,
            ldb,
            ctypes.byref(opts),
            ctypes.byref(pb_ptr),
        )
        if rc != 0 or not pb_ptr.value:
            raise RuntimeError(f"ozaki_metal_prepare_b_zgemm failed (rc={rc})")

        s_2m_prep, s_4m_prep = zgemm_abi.resolve_prepared_complex_s(
            int(opts.zgemm_algo), int(opts.s)
        )
        return zgemm_abi.PreparedBComplex(
            self,
            lib,
            pb_ptr.value,
            order=c_order,
            trans_b=c_trans_b,
            K=K,
            N=N,
            s=int(opts.s),
            s_2m=s_2m_prep,
            s_4m=s_4m_prep,
            scale_mode=int(opts.scale_mode),
            crt_mode=int(opts.crt_mode),
            backend=backend,
            cpu_fallback=cpu_fallback,
            algo=algo,
            imbalance_delta_bits=int(opts.imbalance_delta_bits),
            tile_swizzle_log2=int(opts.tile_swizzle_log2),
            auto_min_flops=int(opts.auto_min_flops),
        )

    def zgemm_prepared_b(
        self,
        A,
        prepared_b: zgemm_abi.PreparedBComplex,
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
        """Execute complex ZGEMM reusing a PreparedBComplex handle.

        Error contract: native ``rc == -1`` and ``rc == -2`` leave ``C``
        untouched. Native ``rc == -3`` (mid-execution Metal GPU error) drains
        in-flight GPU work and may leave ``C`` partially updated; discard ``C``
        on ``rc == -3``.
        """
        ctx_ptr = self._require_open()
        if not isinstance(prepared_b, zgemm_abi.PreparedBComplex):
            raise TypeError(
                f"prepared_b must be a PreparedBComplex handle, got {type(prepared_b).__name__}"
            )
        if prepared_b._ctx is not self:
            raise ValueError("prepared_b belongs to a different MetalContext")
        pb_ptr = prepared_b._require_open()

        ret_info = _validate_bool_flag(return_info, "return_info")
        ta, ca = zgemm_abi.parse_complex_trans_conj(trans_a, conj_a, "trans_a", "conj_a")
        a_val = zgemm_abi.validate_complex_scalar(alpha, "alpha")
        b_val = zgemm_abi.validate_complex_scalar(beta, "beta")
        c_order = prepared_b._order
        K, N = prepared_b.shape

        a_view, (M, K_a), c_trans_a, lda = zgemm_abi.prepare_complex_input_operand(
            A, ta, ca, c_order, "A"
        )
        if K_a != K:
            raise ValueError(
                f"Incompatible zgemm_prepared_b shapes: op(A)={(M, K_a)}, prepared B={(K, N)}"
            )
        c_view, ldc = zgemm_abi.prepare_complex_output_c(C, M, N, b_val, c_order)
        zgemm_abi.check_complex_c_overlap(C, c_view, A, a_val, K, "A")

        eff_algo_arg = prepared_b._algo if algo is None else algo
        if s is None:
            parsed_eff_algo = zgemm_abi.parse_zgemm_algo(eff_algo_arg)
            if parsed_eff_algo == zgemm_abi.OZAKI_ZGEMM_ALGO_4M and prepared_b._s_4m > 0:
                eff_s = prepared_b._s_4m
            elif parsed_eff_algo == zgemm_abi.OZAKI_ZGEMM_ALGO_2M and prepared_b._s_2m > 0:
                eff_s = prepared_b._s_2m
            else:
                eff_s = prepared_b._s
        else:
            eff_s = s

        opts, info = zgemm_abi.setup_zgemm_options(
            M,
            n=N,
            k=K,
            s=eff_s,
            scale_mode=prepared_b._scale_mode if scale_mode is None else scale_mode,
            crt_mode=prepared_b._crt_mode if crt_mode is None else crt_mode,
            backend=prepared_b._backend if backend is None else backend,
            cpu_fallback=prepared_b._cpu_fallback if cpu_fallback is None else cpu_fallback,
            algo=eff_algo_arg,
            imbalance_delta_bits=(
                prepared_b._imbalance_delta_bits
                if imbalance_delta_bits is None
                else imbalance_delta_bits
            ),
            tile_swizzle_log2=(
                prepared_b._tile_swizzle_log2
                if tile_swizzle_log2 is None
                else tile_swizzle_log2
            ),
            auto_min_flops=(
                prepared_b._auto_min_flops if auto_min_flops is None else auto_min_flops
            ),
            profile=profile,
            resource_profile=self._resource_profile,
        )

        lib = metal_lib()
        fn = _require_metal_symbol(lib, "ozaki_metal_zgemm_prepared_b")
        _check_explicit_openblas_available(lib, opts.backend)
        _apply_legacy_sme_override(lib, opts)
        c64_p = ctypes.POINTER(zgemm_abi.Complex64)
        rc = fn(
            ctx_ptr,
            c_order,
            c_trans_a,
            M,
            N,
            K,
            a_val,
            a_view.ctypes.data_as(c64_p) if M > 0 and K > 0 else None,
            lda,
            pb_ptr,
            b_val,
            c_view.ctypes.data_as(c64_p) if M > 0 and N > 0 else None,
            ldc,
            ctypes.byref(opts),
            ctypes.byref(info),
        )
        if rc != 0:
            raise RuntimeError(
                _format_gemm_failure(
                    lib, "ozaki_metal_zgemm_prepared_b", rc, opts.backend, opts.cpu_fallback_backend
                )
            )
        if ret_info:
            return c_view, zgemm_abi.report_zgemm_info(info)
        return c_view
