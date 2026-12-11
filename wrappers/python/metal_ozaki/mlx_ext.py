"""High-level MLX FP64 matmul extension facade (addressing ml-explore/mlx#1905).

Dispatches through the compiled native C++/ObjC++ ``_ozaki_mlx`` ``Primitive``
when available (zero ``NoCopy`` page wiring, full GPU-accelerated lazy MLX
graph, ``mx.grad``, and ``mx.compile`` support on both ``mx.float64`` and
zero-copy ``mx.uint32[..., 2]`` bit-views), and gracefully falls back to an
``mx.custom_function`` + ``MetalContext.gemm`` / CPU BLAS wrapper when ``mlx``
is installed without the compiled C++ extension.

In fallback mode, eager evaluation executes on Metal Ozaki-II GPU (or the
selected Option A CPU BLAS backend when ``stream=mx.cpu`` / CPU ``backend`` is
requested), while traced ``mx.grad`` / ``mx.vjp`` / ``mx.compile`` calls detect
MLX tracer arrays and route through pure-MLX CPU FP64 ``mx.matmul`` so the live
computation graph and autograd tape stay intact without crashing.
"""

from __future__ import annotations

import atexit
import ctypes
import importlib
import importlib.util
from operator import index
import os
from pathlib import Path
import shutil
import threading
import warnings

import numpy as np

from ._lib import (
    OPENBLAS_INSTALL_HINT,
    OZAKI_MAX_MODULI,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
    _ensure_shader_dir_env,
    _find_repo_root,
    _require_sme_neon,
    _sme_neon_available,
    load_lib,
)
from ._metal_profile import (
    BACKEND_NAMES,
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_CPU_SME_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    parse_backend,
)
from .metal import MetalContext, metal_is_available

MLX_INSTALL_HINT = 'pip install "metal-ozaki-fp64[mlx]"'
_INT32_MAX = (1 << 31) - 1

_SCALE_MODE_MAP = {
    "fast": OZAKI_SCALE_FAST,
    "accu": OZAKI_SCALE_ACCU,
}

_CPU_BACKENDS = (
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_BACKEND_CPU_SME_NEON,
)

_TRACER_ERROR_TOKENS = (
    "tracer",
    "traced",
    "attempting to eval",
    "without a primitive",
    "without a value",
    "compile",
    "vjp",
    "jvp",
    "vmap",
)

_NATIVE_LOCK = threading.Lock()
_NATIVE_EXT_LOADED = False
_NATIVE_EXT_MOD = None
_NATIVE_EXT_NAME: str | None = None

_CTX_LOCK = threading.Lock()
_SHARED_METAL_CTX: MetalContext | None = None

_FALLBACK_WARN_LOCK = threading.Lock()
_FALLBACK_WARNED = False

_FALLBACK_OP_CACHE_LOCK = threading.Lock()
_FALLBACK_OP_CACHE: dict[tuple[int, int, int, bool, bool, int, bool, str | None], object] = {}

_CPU_DGEMM_BIND_LOCK = threading.Lock()


def _close_shared_metal_ctx() -> None:
    global _SHARED_METAL_CTX
    with _CTX_LOCK:
        if _SHARED_METAL_CTX is not None:
            try:
                _SHARED_METAL_CTX.close()
            finally:
                _SHARED_METAL_CTX = None


atexit.register(_close_shared_metal_ctx)


def _get_shared_metal_ctx() -> MetalContext:
    global _SHARED_METAL_CTX
    with _CTX_LOCK:
        if _SHARED_METAL_CTX is None:
            _SHARED_METAL_CTX = MetalContext()
        return _SHARED_METAL_CTX


def _import_mlx():
    """Import and return ``mlx.core``, raising an actionable ImportError if absent."""
    try:
        return importlib.import_module("mlx.core")
    except Exception as exc:
        raise ImportError(
            f"MLX (`mlx.core`) is not installed. Install it with: {MLX_INSTALL_HINT}"
        ) from exc


def is_mlx_installed() -> bool:
    """Return True iff the ``mlx`` Python package can be found."""
    try:
        return importlib.util.find_spec("mlx") is not None
    except (ImportError, ValueError):
        return False


def _ensure_openblas_registered() -> None:
    """Register bundled scipy_openblas32 before native `_ozaki_mlx` probes OpenBLAS."""
    try:
        from . import _lib as _lib_mod

        try:
            load_lib()
        except Exception:
            pass
        # In editable checkouts where both build/libmetal_ozaki_core.dylib and _native/libmetal_ozaki_core.dylib
        # exist, _ozaki_mlx's @loader_path/_native RPATH loads _native/libmetal_ozaki_core.dylib.
        # Mirror scipy_openblas32 registration there so native CPU fallback sees it too.
        native_core = _lib_mod._native_dir() / "libmetal_ozaki_core.dylib"
        primary_core = (_lib_mod._build_dir() / "libmetal_ozaki_core.dylib").resolve()
        if native_core.is_file() and native_core.resolve() != primary_core:
            ob_path = _lib_mod._discover_scipy_openblas_dylib()
            if ob_path:
                native_lib = ctypes.CDLL(str(native_core))
                if hasattr(native_lib, "ozaki_cpu_set_openblas_path"):
                    fn = native_lib.ozaki_cpu_set_openblas_path
                    fn.argtypes = [ctypes.c_char_p]
                    fn.restype = None
                    fn(os.fsencode(ob_path))
    except Exception:
        pass


def _load_native_ext():
    """Attempt to import the compiled native ``_ozaki_mlx`` nanobind extension."""
    global _NATIVE_EXT_LOADED, _NATIVE_EXT_MOD, _NATIVE_EXT_NAME
    with _NATIVE_LOCK:
        if _NATIVE_EXT_LOADED:
            return _NATIVE_EXT_MOD

        _ensure_shader_dir_env()
        _ensure_openblas_registered()

        # Import mlx.core before _ozaki_mlx so nanobind's `mlx` domain types
        # (mlx::core::array, Stream, Device) are registered first.
        if is_mlx_installed():
            try:
                importlib.import_module("mlx.core")
            except Exception:
                _NATIVE_EXT_LOADED = True
                _NATIVE_EXT_MOD = None
                _NATIVE_EXT_NAME = None
                return None
        else:
            _NATIVE_EXT_LOADED = True
            _NATIVE_EXT_MOD = None
            _NATIVE_EXT_NAME = None
            return None

        for mod_name in ("metal_ozaki._ozaki_mlx", "_ozaki_mlx"):
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
            if hasattr(mod, "fp64_matmul") and hasattr(mod, "backend_info"):
                _NATIVE_EXT_LOADED = True
                _NATIVE_EXT_MOD = mod
                _NATIVE_EXT_NAME = mod_name
                return mod

        _NATIVE_EXT_LOADED = True
        _NATIVE_EXT_MOD = None
        _NATIVE_EXT_NAME = None
        return None


def is_native_ext_available() -> bool:
    """Return True iff the compiled C++/ObjC++ ``_ozaki_mlx`` extension is loadable."""
    return _load_native_ext() is not None


def _reset_native_cache_for_tests() -> None:
    """Clear cached native extension & fallback warning state (test helper)."""
    global _NATIVE_EXT_LOADED, _NATIVE_EXT_MOD, _NATIVE_EXT_NAME, _FALLBACK_WARNED
    with _NATIVE_LOCK:
        _NATIVE_EXT_LOADED = False
        _NATIVE_EXT_MOD = None
        _NATIVE_EXT_NAME = None
    with _FALLBACK_WARN_LOCK:
        _FALLBACK_WARNED = False
    with _FALLBACK_OP_CACHE_LOCK:
        _FALLBACK_OP_CACHE.clear()


def _parse_s(s) -> int:
    if isinstance(s, (bool, np.bool_)):
        raise TypeError("s must be an integer in [1, 24], not bool")
    try:
        iv = index(s)
    except TypeError as exc:
        raise TypeError(f"s must be an integer in [1, 24], got {type(s).__name__}") from exc
    if not (1 <= iv <= OZAKI_MAX_MODULI):
        raise ValueError(f"s must be in [1, {OZAKI_MAX_MODULI}], got {iv}")
    return int(iv)


def _parse_scale_mode(scale_mode) -> int:
    if isinstance(scale_mode, (bool, np.bool_)):
        raise TypeError("scale_mode must be 'fast', 'accu', 0, or 1, not bool")
    if isinstance(scale_mode, str):
        key = scale_mode.strip().lower()
        if key in _SCALE_MODE_MAP:
            return _SCALE_MODE_MAP[key]
        raise ValueError(
            f"Unknown scale_mode {scale_mode!r}; expected 'fast' or 'accu'"
        )
    if isinstance(scale_mode, (int, np.integer)):
        iv = int(scale_mode)
        if iv in (OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU):
            return iv
        raise ValueError(
            f"Invalid scale_mode enum {iv}; expected 0 (OZAKI_SCALE_FAST) or 1 (OZAKI_SCALE_ACCU)"
        )
    raise TypeError(
        f"scale_mode must be str or int enum, got {type(scale_mode).__name__}"
    )


def _parse_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _validate_mlx_operand(mx, value, name: str):
    arr_type = getattr(mx, "array", None)
    if arr_type is not None and isinstance(arr_type, type):
        if not isinstance(value, arr_type):
            raise TypeError(
                f"{name} must be an mlx.core.array, got {type(value).__name__}"
            )
    else:
        if isinstance(value, (bool, np.bool_, int, float, str, bytes, bytearray, np.ndarray)):
            raise TypeError(
                f"{name} must be an mlx.core.array, got {type(value).__name__}"
            )
        if not (hasattr(value, "shape") and hasattr(value, "dtype")):
            raise TypeError(
                f"{name} must be an mlx.core.array, got {type(value).__name__}"
            )
    return value


def _validate_operands(mx, a, b, transpose_a: bool, transpose_b: bool) -> dict[str, object]:
    _validate_mlx_operand(mx, a, "a")
    _validate_mlx_operand(mx, b, "b")

    mx_f64 = getattr(mx, "float64", None)
    mx_u32 = getattr(mx, "uint32", None)
    a_is_f64 = mx_f64 is not None and a.dtype == mx_f64
    b_is_f64 = mx_f64 is not None and b.dtype == mx_f64
    a_is_u32 = mx_u32 is not None and a.dtype == mx_u32
    b_is_u32 = mx_u32 is not None and b.dtype == mx_u32

    if not ((a_is_f64 and b_is_f64) or (a_is_u32 and b_is_u32)):
        raise TypeError(
            f"a and b must both have dtype mlx.core.float64 or both have dtype "
            f"mlx.core.uint32 (paired [..., 2] FP64 bit-view); got a.dtype={a.dtype!r}, "
            f"b.dtype={b.dtype!r}"
        )

    is_u32_pair = a_is_u32
    a_shape = tuple(int(d) for d in a.shape)
    b_shape = tuple(int(d) for d in b.shape)
    min_ndim = 3 if is_u32_pair else 2
    max_ndim = 4 if is_u32_pair else 3

    if len(a_shape) != len(b_shape) or not (min_ndim <= len(a_shape) <= max_ndim):
        expected = "3D (M, K, 2) or 4D (B, M, K, 2)" if is_u32_pair else "2D (M, K) or 3D (B, M, K)"
        raise ValueError(
            f"Expected matching {expected} shapes, got a.shape={a_shape}, b.shape={b_shape}"
        )

    if is_u32_pair and (a_shape[-1] != 2 or b_shape[-1] != 2):
        raise ValueError(
            f"uint32 FP64 bit-view arrays must have trailing dimension == 2, "
            f"got a.shape={a_shape}, b.shape={b_shape}"
        )

    is_batched = len(a_shape) == max_ndim
    dim_off = 1 if is_batched else 0
    batch_a = a_shape[0] if is_batched else 1
    batch_b = b_shape[0] if is_batched else 1
    if batch_a != batch_b:
        raise ValueError(
            f"Mismatched batch dimensions: a.shape={a_shape}, b.shape={b_shape}"
        )

    a_rows, a_cols = a_shape[dim_off], a_shape[dim_off + 1]
    b_rows, b_cols = b_shape[dim_off], b_shape[dim_off + 1]
    m = a_cols if transpose_a else a_rows
    k_a = a_rows if transpose_a else a_cols
    k_b = b_cols if transpose_b else b_rows
    n = b_rows if transpose_b else b_cols

    if k_a != k_b:
        raise ValueError(
            f"Incompatible matmul shapes after transpose_a={transpose_a}, "
            f"transpose_b={transpose_b}: op(a)={(m, k_a)}, op(b)={(k_b, n)}"
        )

    for dim_name, dim_val in (("batch", batch_a), ("M", m), ("N", n), ("K", k_a)):
        if dim_val < 0 or dim_val > _INT32_MAX:
            raise ValueError(
                f"Dimension {dim_name}={dim_val} is outside valid int32 range [0, {_INT32_MAX}]"
            )

    return {
        "is_u32_pair": is_u32_pair,
        "is_batched": is_batched,
        "batch": batch_a,
        "m": m,
        "n": n,
        "k": k_a,
    }


def _emit_fallback_warning_once() -> None:
    global _FALLBACK_WARNED
    if os.environ.get("OZAKI_QUIET", "").strip() == "1":
        return
    with _FALLBACK_WARN_LOCK:
        if _FALLBACK_WARNED:
            return
        _FALLBACK_WARNED = True
    warnings.warn(
        "Native `_ozaki_mlx` C++ Primitive extension is not compiled; falling back "
        "to `mx.custom_function` + `MetalContext.gemm` (exact custom VJP enabled). "
        f"Install/build the native extension with: {MLX_INSTALL_HINT}",
        UserWarning,
        stacklevel=3,
    )


def _classify_mlx_stream(mx, stream) -> str | None:
    """Return 'cpu', 'gpu', or None for an MLX Stream / Device / DeviceType."""
    if stream is None:
        return None
    mx_cpu = getattr(mx, "cpu", None)
    mx_gpu = getattr(mx, "gpu", None)
    if mx_cpu is not None and stream == mx_cpu:
        return "cpu"
    if mx_gpu is not None and stream == mx_gpu:
        return "gpu"

    target = getattr(stream, "device", stream)
    if mx_cpu is not None and target == mx_cpu:
        return "cpu"
    if mx_gpu is not None and target == mx_gpu:
        return "gpu"

    dev_type = getattr(target, "type", None)
    if dev_type is not None:
        if mx_cpu is not None and dev_type == mx_cpu:
            return "cpu"
        if mx_gpu is not None and dev_type == mx_gpu:
            return "gpu"
        dt_text = str(dev_type).lower()
        if "cpu" in dt_text and "gpu" not in dt_text:
            return "cpu"
        if "gpu" in dt_text and "cpu" not in dt_text:
            return "gpu"

    text = str(target).lower()
    if "cpu" in text and "gpu" not in text:
        return "cpu"
    if "gpu" in text and "cpu" not in text:
        return "gpu"
    return None


def _is_tracer_eval_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _TRACER_ERROR_TOKENS)


def _try_materialize_mlx_to_f64_numpy(arr, *, is_u32_pair: bool) -> np.ndarray | None:
    """Materialize a concrete MLX array to float64 NumPy, or return None on tracers."""
    if bool(getattr(arr, "_is_tracer", False)):
        return None
    try:
        if not is_u32_pair:
            raw = np.asarray(arr, dtype=np.float64)
            return np.ascontiguousarray(raw, dtype=np.float64)
        u32 = np.ascontiguousarray(np.asarray(arr, dtype=np.uint32), dtype=np.uint32)
    except (ValueError, RuntimeError) as exc:
        if _is_tracer_eval_error(exc):
            return None
        raise
    if u32.ndim < 1 or u32.shape[-1] != 2:
        raise ValueError(f"Expected uint32[..., 2] bit-view, got shape {u32.shape}")
    return u32.view(np.float64).reshape(u32.shape[:-1])


def _mlx_to_f64_numpy(arr, *, is_u32_pair: bool) -> np.ndarray:
    if not is_u32_pair:
        return np.ascontiguousarray(np.asarray(arr, dtype=np.float64), dtype=np.float64)
    u32 = np.ascontiguousarray(np.asarray(arr, dtype=np.uint32), dtype=np.uint32)
    if u32.ndim < 1 or u32.shape[-1] != 2:
        raise ValueError(f"Expected uint32[..., 2] bit-view, got shape {u32.shape}")
    return u32.view(np.float64).reshape(u32.shape[:-1])


def _mx_transpose_last2(mx, arr, *, stream=None):
    stream_args = {"stream": stream} if stream is not None else {}
    swapaxes = getattr(mx, "swapaxes", None)
    if swapaxes is not None:
        return swapaxes(arr, -1, -2, **stream_args)
    transpose = getattr(mx, "transpose", None)
    if transpose is not None:
        axes = list(range(len(arr.shape)))
        axes[-1], axes[-2] = axes[-2], axes[-1]
        return transpose(arr, axes, **stream_args)
    raise RuntimeError(
        "Traced MLX graph transpose requires `mx.swapaxes`/`mx.transpose` or the "
        f"compiled native `_ozaki_mlx` C++ Primitive ({MLX_INSTALL_HINT})."
    )


def _run_traced_mlx_cpu_matmul(
    mx,
    x,
    y,
    *,
    transpose_a: bool,
    transpose_b: bool,
    is_u32_pair: bool,
):
    """Pure-MLX CPU FP64 fallback for traced `mx.grad` / `mx.vjp` / `mx.compile`."""
    mx_matmul = getattr(mx, "matmul", None)
    if mx_matmul is None:
        raise RuntimeError(
            "Traced MLX execution (`mx.grad` / `mx.vjp` / `mx.compile`) in fallback "
            "mode requires `mx.matmul` or the compiled native `_ozaki_mlx` C++ "
            f"Primitive. Install/build the native extension with: {MLX_INSTALL_HINT}"
        )
    cpu_stream = getattr(mx, "cpu", None)

    def _call_mx_matmul(lhs, rhs):
        if cpu_stream is not None:
            return mx_matmul(lhs, rhs, stream=cpu_stream)
        return mx_matmul(lhs, rhs)

    if not is_u32_pair:
        x_op = _mx_transpose_last2(mx, x, stream=cpu_stream) if transpose_a else x
        y_op = _mx_transpose_last2(mx, y, stream=cpu_stream) if transpose_b else y
        return _call_mx_matmul(x_op, y_op)

    mx_view = getattr(mx, "view", None)
    mx_reshape = getattr(mx, "reshape", None)
    if mx_view is None or mx_reshape is None:
        raise RuntimeError(
            "Traced MLX `uint32[..., 2]` graphs require `mx.view`/`mx.reshape` or "
            f"the compiled native `_ozaki_mlx` C++ Primitive ({MLX_INSTALL_HINT})."
        )
    stream_args = {"stream": cpu_stream} if cpu_stream is not None else {}
    x_f64 = mx_reshape(mx_view(x, mx.float64, **stream_args), x.shape[:-1], **stream_args)
    y_f64 = mx_reshape(mx_view(y, mx.float64, **stream_args), y.shape[:-1], **stream_args)
    x_op = _mx_transpose_last2(mx, x_f64, stream=cpu_stream) if transpose_a else x_f64
    y_op = _mx_transpose_last2(mx, y_f64, stream=cpu_stream) if transpose_b else y_f64
    c_f64 = _call_mx_matmul(x_op, y_op)
    c_shape = tuple(int(d) for d in c_f64.shape)
    return mx_reshape(mx_view(c_f64, mx.uint32, **stream_args), (*c_shape, 2), **stream_args)


def _f64_numpy_to_mlx(mx, arr: np.ndarray, *, is_u32_pair: bool):
    f64 = np.ascontiguousarray(arr, dtype=np.float64)
    if not is_u32_pair:
        return mx.array(f64, dtype=mx.float64)
    u32 = f64.view(np.uint32).reshape(*f64.shape, 2)
    return mx.array(u32, dtype=mx.uint32)


def pack_fp64_as_u32pair(arr):
    """Reinterpret a NumPy ``float64`` or MLX ``float64`` array as ``uint32[..., 2]``.

    Useful when an MLX GPU stream restricts ``mx.float64`` ops to CPU
    (``ml-explore/mlx#1905``): the returned ``uint32[..., 2]`` array stores the
    exact little-endian ``(lo, hi)`` IEEE-754 binary64 bit pairs.
    """
    if isinstance(arr, np.ndarray):
        if arr.dtype != np.float64:
            raise TypeError(f"pack_fp64_as_u32pair requires float64 ndarray, got {arr.dtype}")
        orig_shape = arr.shape
        f64 = np.ascontiguousarray(arr, dtype=np.float64)
        return f64.view(np.uint32).reshape(*orig_shape, 2)

    mx = _import_mlx()
    _validate_mlx_operand(mx, arr, "arr")
    if arr.dtype != mx.float64:
        raise TypeError(f"pack_fp64_as_u32pair requires float64 MLX array, got {arr.dtype}")
    orig_shape = tuple(int(d) for d in arr.shape)
    f64 = np.ascontiguousarray(np.asarray(arr, dtype=np.float64), dtype=np.float64)
    u32 = f64.view(np.uint32).reshape(*orig_shape, 2)
    return mx.array(u32, dtype=mx.uint32)


def unpack_u32pair_as_fp64(arr):
    """Reinterpret a ``uint32[..., 2]`` IEEE-754 bit-view back to ``float64``."""
    if isinstance(arr, np.ndarray):
        if arr.dtype != np.uint32:
            raise TypeError(f"unpack_u32pair_as_fp64 requires uint32 ndarray, got {arr.dtype}")
        if arr.ndim < 1 or arr.shape[-1] != 2:
            raise ValueError(f"Expected trailing dimension == 2, got shape {arr.shape}")
        u32 = np.ascontiguousarray(arr, dtype=np.uint32)
        return u32.view(np.float64).reshape(u32.shape[:-1])

    mx = _import_mlx()
    _validate_mlx_operand(mx, arr, "arr")
    if arr.dtype != mx.uint32:
        raise TypeError(f"unpack_u32pair_as_fp64 requires uint32 MLX array, got {arr.dtype}")
    shape = tuple(int(d) for d in arr.shape)
    if len(shape) < 1 or shape[-1] != 2:
        raise ValueError(f"Expected trailing dimension == 2, got shape {shape}")
    u32 = np.ascontiguousarray(np.asarray(arr, dtype=np.uint32), dtype=np.uint32)
    f64 = u32.view(np.float64).reshape(u32.shape[:-1])
    return mx.array(f64, dtype=mx.float64)


_CPU_DGEMM_SYMBOLS = {
    OZAKI_BACKEND_OPENBLAS: "ozaki_cpu_openblas_dgemm",
    OZAKI_BACKEND_ACCELERATE: "ozaki_cpu_accelerate_dgemm",
    OZAKI_BACKEND_CPU_NEON: "ozaki_cpu_neon_dgemm",
    OZAKI_BACKEND_CPU_SME_NEON: "ozaki_cpu_sme_neon_dgemm",
}


def _bind_cpu_dgemm_fn(clib, sym_name: str):
    if not hasattr(clib, sym_name):
        return None
    fn = getattr(clib, sym_name)
    with _CPU_DGEMM_BIND_LOCK:
        if getattr(fn, "argtypes", None) is None:
            dbl_p = ctypes.POINTER(ctypes.c_double)
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_double, dbl_p, ctypes.c_int,
                dbl_p, ctypes.c_int,
                ctypes.c_double, dbl_p, ctypes.c_int,
            ]
            fn.restype = ctypes.c_int
    return fn


def _resolve_cpu_backend(clib, backend: int) -> int:
    """Resolve Option A CPU backend (honoring explicit requests and env override)."""
    if backend in _CPU_BACKENDS:
        return backend
    env_override = os.environ.get("OZAKI_AUTO_FALLBACK_CPU", "").strip().lower()
    if env_override:
        override_map = {
            "openblas": OZAKI_BACKEND_OPENBLAS,
            "accelerate": OZAKI_BACKEND_ACCELERATE,
            "cpu_neon": OZAKI_BACKEND_CPU_NEON,
            "sme_neon": OZAKI_BACKEND_CPU_SME_NEON,
        }
        if env_override in override_map:
            cand = override_map[env_override]
            if cand == OZAKI_BACKEND_OPENBLAS and hasattr(clib, "ozaki_cpu_openblas_available"):
                if bool(clib.ozaki_cpu_openblas_available()):
                    return OZAKI_BACKEND_OPENBLAS
            elif cand == OZAKI_BACKEND_ACCELERATE and hasattr(clib, "ozaki_cpu_accelerate_available"):
                if bool(clib.ozaki_cpu_accelerate_available()):
                    return OZAKI_BACKEND_ACCELERATE
            elif cand == OZAKI_BACKEND_CPU_NEON:
                return OZAKI_BACKEND_CPU_NEON
            elif cand == OZAKI_BACKEND_CPU_SME_NEON and _sme_neon_available(clib):
                return OZAKI_BACKEND_CPU_SME_NEON
    if hasattr(clib, "ozaki_cpu_resolve_auto_backend"):
        return int(clib.ozaki_cpu_resolve_auto_backend(0))
    return OZAKI_BACKEND_CPU_NEON


def _run_cpu_blas_fallback(
    a_np: np.ndarray,
    b_np: np.ndarray,
    *,
    s: int,
    scale_mode: int,
    transpose_a: bool,
    transpose_b: bool,
    backend: int = OZAKI_BACKEND_AUTO,
) -> np.ndarray:
    """Native FP64 CPU BLAS path honoring the selected CPU backend."""
    from . import api as _api_mod

    if a_np.ndim not in (2, 3) or b_np.ndim != a_np.ndim:
        raise ValueError(f"Unsupported matrix rank {a_np.ndim}; expected 2D or 3D")

    is_batched = a_np.ndim == 3
    dim_off = 1 if is_batched else 0
    batch = int(a_np.shape[0]) if is_batched else 1
    m = int(a_np.shape[dim_off + 1] if transpose_a else a_np.shape[dim_off])
    k = int(a_np.shape[dim_off] if transpose_a else a_np.shape[dim_off + 1])
    n = int(b_np.shape[dim_off] if transpose_b else b_np.shape[dim_off + 1])
    out_shape = (batch, m, n) if is_batched else (m, n)

    if backend == OZAKI_BACKEND_CPU_SME_NEON:
        _require_sme_neon(_api_mod.lib(), "backend")

    if batch == 0 or m == 0 or n == 0 or k == 0:
        return np.zeros(out_shape, dtype=np.float64)

    clib = _api_mod.lib()
    resolved = _resolve_cpu_backend(clib, backend)

    if resolved == OZAKI_BACKEND_OPENBLAS:
        if hasattr(clib, "ozaki_cpu_openblas_available") and not bool(clib.ozaki_cpu_openblas_available()):
            raise RuntimeError(
                f"Requested backend='openblas' is unavailable. {OPENBLAS_INSTALL_HINT}"
            )
    elif resolved == OZAKI_BACKEND_ACCELERATE:
        if hasattr(clib, "ozaki_cpu_accelerate_available") and not bool(clib.ozaki_cpu_accelerate_available()):
            raise RuntimeError("Requested backend='accelerate' is unavailable on this host.")

    sym_name = _CPU_DGEMM_SYMBOLS.get(resolved, "ozaki_cpu_neon_dgemm")
    fn = _bind_cpu_dgemm_fn(clib, sym_name)
    if fn is None:
        if resolved == OZAKI_BACKEND_CPU_SME_NEON or backend in (OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_ACCELERATE):
            raise RuntimeError(f"libmetal_ozaki_core.dylib does not export {sym_name!r}; rebuild libmetal_ozaki_core.dylib.")
        # Defensive fallback for pre-Phase-4 libmetal_ozaki_core.dylib builds lacking CPU BLAS symbols.
        if not is_batched:
            return _api_mod.dgemm_blas_ref(
                a_np,
                b_np,
                trans_a=transpose_a,
                trans_b=transpose_b,
                s=s,
                scale_mode=scale_mode,
            )
        out = np.empty(out_shape, dtype=np.float64)
        for bi in range(batch):
            out[bi] = _api_mod.dgemm_blas_ref(
                a_np[bi],
                b_np[bi],
                trans_a=transpose_a,
                trans_b=transpose_b,
                s=s,
                scale_mode=scale_mode,
            )
        return out

    dbl_p = ctypes.POINTER(ctypes.c_double)
    c_ta = OZAKI_TRANS if transpose_a else OZAKI_NO_TRANS
    c_tb = OZAKI_TRANS if transpose_b else OZAKI_NO_TRANS
    ldc = max(1, n)
    out = np.empty(out_shape, dtype=np.float64)

    for bi in range(batch):
        a_sl = np.ascontiguousarray(a_np[bi] if is_batched else a_np, dtype=np.float64)
        b_sl = np.ascontiguousarray(b_np[bi] if is_batched else b_np, dtype=np.float64)
        c_sl = out[bi] if is_batched else out
        lda = max(1, int(a_sl.shape[1]))
        ldb = max(1, int(b_sl.shape[1]))
        rc = int(
            fn(
                OZAKI_ROW_MAJOR,
                c_ta,
                c_tb,
                m,
                n,
                k,
                1.0,
                a_sl.ctypes.data_as(dbl_p),
                lda,
                b_sl.ctypes.data_as(dbl_p),
                ldb,
                0.0,
                c_sl.ctypes.data_as(dbl_p),
                ldc,
            )
        )
        if rc != 0:
            be_name = BACKEND_NAMES.get(resolved, str(resolved))
            raise RuntimeError(f"{sym_name} failed (backend={be_name}, rc={rc})")
    return out


def _run_metal_context_gemm(
    a_np: np.ndarray,
    b_np: np.ndarray,
    *,
    s: int,
    scale_mode: int,
    transpose_a: bool,
    transpose_b: bool,
    backend: int,
    force_gpu_stream: bool = False,
) -> np.ndarray:
    if backend in _CPU_BACKENDS:
        return _run_cpu_blas_fallback(
            a_np,
            b_np,
            s=s,
            scale_mode=scale_mode,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            backend=backend,
        )

    try:
        has_metal = bool(metal_is_available())
    except Exception:
        has_metal = False

    if not has_metal:
        if backend == OZAKI_BACKEND_METAL:
            raise RuntimeError(
                "Metal GPU is not available for backend='metal'; use backend='auto' or a CPU backend."
            )
        return _run_cpu_blas_fallback(
            a_np,
            b_np,
            s=s,
            scale_mode=scale_mode,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            backend=OZAKI_BACKEND_AUTO,
        )

    # Match native _ozaki_mlx IEEE-754 parity: non-finite operands fall back to
    # Option A CPU BLAS even when backend='metal' or OZAKI_BACKEND=metal is set.
    if not (np.all(np.isfinite(a_np)) and np.all(np.isfinite(b_np))):
        return _run_cpu_blas_fallback(
            a_np,
            b_np,
            s=s,
            scale_mode=scale_mode,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            backend=OZAKI_BACKEND_AUTO,
        )

    ctx = _get_shared_metal_ctx()
    # Insulate MLX fallback from ambient OZAKI_BACKEND=metal/bogus env overrides,
    # mirroring extensions/mlx/ozaki_mlx_primitive.mm.
    if backend == OZAKI_BACKEND_METAL or force_gpu_stream:
        eff_backend = OZAKI_BACKEND_METAL
    else:
        is_batched = a_np.ndim == 3
        dim_off = 1 if is_batched else 0
        m_dim = int(a_np.shape[dim_off + 1] if transpose_a else a_np.shape[dim_off])
        k_dim = int(a_np.shape[dim_off] if transpose_a else a_np.shape[dim_off + 1])
        n_dim = int(b_np.shape[dim_off] if transpose_b else b_np.shape[dim_off + 1])
        flops = 2 * m_dim * n_dim * k_dim
        is_apple10 = (
            int(getattr(ctx, "max_safe_k_block", 0)) >= 65536
            and bool(getattr(ctx, "int8_lowbit_exact_gt24", False))
        )
        if is_apple10 and flops >= 2 * 512 * 512 * 512:
            eff_backend = OZAKI_BACKEND_METAL
        else:
            return _run_cpu_blas_fallback(
                a_np,
                b_np,
                s=s,
                scale_mode=scale_mode,
                transpose_a=transpose_a,
                transpose_b=transpose_b,
                backend=OZAKI_BACKEND_AUTO,
            )

    try:
        if a_np.ndim == 2:
            return ctx.gemm(
                a_np,
                b_np,
                trans_a=transpose_a,
                trans_b=transpose_b,
                s=s,
                scale_mode=scale_mode,
                backend=eff_backend,
                auto_min_flops=0,
            )
        if a_np.ndim == 3:
            return ctx.gemm_batched(
                a_np,
                b_np,
                trans_a=transpose_a,
                trans_b=transpose_b,
                s=s,
                scale_mode=scale_mode,
                backend=eff_backend,
                auto_min_flops=0,
            )
    except RuntimeError:
        return _run_cpu_blas_fallback(
            a_np,
            b_np,
            s=s,
            scale_mode=scale_mode,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            backend=OZAKI_BACKEND_AUTO,
        )
    raise ValueError(f"Unsupported matrix rank {a_np.ndim}; expected 2D or 3D")


def _get_fallback_custom_op(
    mx,
    *,
    s: int,
    scale_mode: int,
    transpose_a: bool,
    transpose_b: bool,
    backend: int,
    is_u32_pair: bool,
    stream_kind: str | None = None,
    stream=None,
):
    key = (id(mx), s, scale_mode, transpose_a, transpose_b, backend, is_u32_pair, stream_kind)
    if stream is None:
        with _FALLBACK_OP_CACHE_LOCK:
            cached = _FALLBACK_OP_CACHE.get(key)
            if cached is not None:
                return cached

    custom_fn = getattr(mx, "custom_function", None)
    if custom_fn is None:
        raise RuntimeError(
            "Installed mlx.core does not provide `mx.custom_function`; "
            f"upgrade MLX (>= 0.24) via: {MLX_INSTALL_HINT}"
        )

    @custom_fn
    def _ozaki_fallback_op(x, y):
        a_np = _try_materialize_mlx_to_f64_numpy(x, is_u32_pair=is_u32_pair)
        b_np = (
            None
            if a_np is None
            else _try_materialize_mlx_to_f64_numpy(y, is_u32_pair=is_u32_pair)
        )
        if a_np is None or b_np is None:
            # Traced execution (mx.grad / mx.vjp / mx.compile): preserve live MLX
            # graph via pure-MLX CPU FP64 matmul instead of breaking the tape.
            return _run_traced_mlx_cpu_matmul(
                mx,
                x,
                y,
                transpose_a=transpose_a,
                transpose_b=transpose_b,
                is_u32_pair=is_u32_pair,
            )

        if stream_kind == "cpu":
            cpu_backend = backend if backend in _CPU_BACKENDS else OZAKI_BACKEND_AUTO
            c_np = _run_cpu_blas_fallback(
                a_np,
                b_np,
                s=s,
                scale_mode=scale_mode,
                transpose_a=transpose_a,
                transpose_b=transpose_b,
                backend=cpu_backend,
            )
        else:
            c_np = _run_metal_context_gemm(
                a_np,
                b_np,
                s=s,
                scale_mode=scale_mode,
                transpose_a=transpose_a,
                transpose_b=transpose_b,
                backend=backend,
                force_gpu_stream=(stream_kind == "gpu"),
            )
        return _f64_numpy_to_mlx(mx, c_np, is_u32_pair=is_u32_pair)

    @_ozaki_fallback_op.vjp
    def _ozaki_fallback_vjp(primals, cotangent, outputs=None):
        del outputs
        pa, pb = primals
        dc = cotangent[0] if isinstance(cotangent, (tuple, list)) else cotangent

        if not transpose_a:
            op_da = _get_fallback_custom_op(
                mx,
                s=s,
                scale_mode=scale_mode,
                transpose_a=False,
                transpose_b=(not transpose_b),
                backend=backend,
                is_u32_pair=is_u32_pair,
                stream_kind=stream_kind,
                stream=stream,
            )
            grad_a = op_da(dc, pb)
        else:
            op_da = _get_fallback_custom_op(
                mx,
                s=s,
                scale_mode=scale_mode,
                transpose_a=transpose_b,
                transpose_b=True,
                backend=backend,
                is_u32_pair=is_u32_pair,
                stream_kind=stream_kind,
                stream=stream,
            )
            grad_a = op_da(pb, dc)

        if not transpose_b:
            op_db = _get_fallback_custom_op(
                mx,
                s=s,
                scale_mode=scale_mode,
                transpose_a=(not transpose_a),
                transpose_b=False,
                backend=backend,
                is_u32_pair=is_u32_pair,
                stream_kind=stream_kind,
                stream=stream,
            )
            grad_b = op_db(pa, dc)
        else:
            op_db = _get_fallback_custom_op(
                mx,
                s=s,
                scale_mode=scale_mode,
                transpose_a=True,
                transpose_b=transpose_a,
                backend=backend,
                is_u32_pair=is_u32_pair,
                stream_kind=stream_kind,
                stream=stream,
            )
            grad_b = op_db(dc, pa)

        return (grad_a, grad_b)

    mx_stream_ctx = getattr(mx, "stream", None)
    mx_cpu = getattr(mx, "cpu", None)
    # MLX GPU streams reject float64 mx.custom_function nodes (ml-explore/mlx#1905).
    # Schedule the float64 custom_function wrapper on a CPU stream while keeping
    # stream_kind intact so MetalContext vs CPU BLAS dispatch still honors the caller.
    if not is_u32_pair and mx_stream_ctx is not None and mx_cpu is not None:
        target_ctx_stream = stream if (stream_kind == "cpu" and stream is not None) else mx_cpu

        def run_float64_safe(x, y):
            with mx_stream_ctx(target_ctx_stream):
                return _ozaki_fallback_op(x, y)

        if stream is None:
            with _FALLBACK_OP_CACHE_LOCK:
                _FALLBACK_OP_CACHE[key] = run_float64_safe
        return run_float64_safe

    if stream is not None:
        # The VJP can run after the forward stream context exits. Bind the
        # actual stream to this call without retaining it in the process cache.
        def run_on_stream(x, y):
            if mx_stream_ctx is not None:
                with mx_stream_ctx(stream):
                    return _ozaki_fallback_op(x, y)
            return _ozaki_fallback_op(x, y)

        return run_on_stream

    with _FALLBACK_OP_CACHE_LOCK:
        _FALLBACK_OP_CACHE[key] = _ozaki_fallback_op
    return _ozaki_fallback_op


def matmul(
    a,
    b,
    *,
    s: int = 16,
    scale_mode: str | int = "fast",
    transpose_a: bool = False,
    transpose_b: bool = False,
    backend: str | int = "auto",
    stream=None,
):
    """Compute FP64 matrix multiplication on MLX arrays via Metal-Ozaki-FP64.

    Parameters
    ----------
    a, b : mlx.core.array
        Either both ``mx.float64`` (2D ``(M, K) @ (K, N)`` or 3D
        ``(B, M, K) @ (B, K, N)``) or both zero-copy ``mx.uint32[..., 2]``
        IEEE-754 binary64 bit-views.
    s : int, default 16
        Number of Ozaki-II RNS moduli in ``[1, 24]`` (``16`` matches native
        binary64 accuracy; ``14`` targets HPL/literature throughput).
    scale_mode : {'fast', 'accu'} or int, default 'fast'
        Ozaki-II scaling strategy (``0`` = FAST Cauchy-Schwarz, ``1`` = ACCU).
    transpose_a, transpose_b : bool, default False
        Whether to logically transpose ``a`` and/or ``b`` on the last two
        matrix axes (before the trailing ``2`` axis for ``uint32`` bit-views).
    backend : {'auto', 'metal', 'openblas', 'accelerate', 'cpu_neon', 'sme_neon'} or int
        Execution backend selection. ``'auto'`` and ``'metal'`` dispatch
        directly through the native ``_ozaki_mlx`` C++ ``Primitive`` when
        compiled (full GPU-accelerated eager + traced ``mx.grad``/``mx.compile``),
        falling back to ``mx.custom_function`` + ``MetalContext.gemm`` / CPU BLAS
        otherwise (with transparent pure-MLX CPU FP64 fallback during tracing).
    stream : mlx.core.Stream | mlx.core.Device | None, optional
        Explicit MLX execution stream/device forwarded to the native
        ``_ozaki_mlx`` primitive when available and honored in fallback mode
        (explicit CPU streams route to Option A CPU BLAS instead of Metal GPU).
        Note that on MLX >= 0.24, GPU-mode Ozaki primitives execute on Apple
        Metal GPU while being orchestrated through MLX's native CPU
        ``Fence``/``Event`` scheduler: ``mx.eval(c)``, ``np.asarray(c)``,
        downstream dependent ops on any stream, and ``mx.synchronize(mx.cpu)``
        wait for completion, whereas bare ``mx.synchronize()`` /
        ``mx.synchronize(mx.gpu)`` after ``mx.async_eval(c)`` only drains the
        GPU stream and does not wait on ``c``.
    """
    s_i = _parse_s(s)
    scale_i = _parse_scale_mode(scale_mode)
    ta = _parse_bool(transpose_a, "transpose_a")
    tb = _parse_bool(transpose_b, "transpose_b")
    backend_i = parse_backend(backend, "backend")

    mx = _import_mlx()
    meta = _validate_operands(mx, a, b, ta, tb)
    stream_kind = _classify_mlx_stream(mx, stream)
    if backend_i == OZAKI_BACKEND_METAL and stream_kind == "cpu":
        raise ValueError("backend='metal' cannot be combined with a CPU MLX stream")

    _ensure_openblas_registered()
    native = _load_native_ext()
    use_native = native is not None and backend_i in (OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL)
    if use_native:
        target_stream = stream
        if target_stream is None and backend_i == OZAKI_BACKEND_METAL:
            target_stream = getattr(mx, "gpu", None)
        return native.fp64_matmul(
            a,
            b,
            s=s_i,
            scale_mode=scale_i,
            transpose_a=ta,
            transpose_b=tb,
            stream=target_stream,
        )

    if native is None and backend_i in (OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL) and stream_kind != "cpu":
        _emit_fallback_warning_once()

    op = _get_fallback_custom_op(
        mx,
        s=s_i,
        scale_mode=scale_i,
        transpose_a=ta,
        transpose_b=tb,
        backend=backend_i,
        is_u32_pair=bool(meta["is_u32_pair"]),
        stream_kind=stream_kind,
        stream=stream,
    )
    return op(a, b)


def doctor() -> dict[str, object]:
    """Return a JSON-serializable diagnostic report for MLX + Ozaki-II FP64."""
    mlx_installed = is_mlx_installed()
    mlx_version: str | None = None
    if mlx_installed:
        try:
            mx = importlib.import_module("mlx.core")
            raw_ver = getattr(mx, "__version__", None)
            if raw_ver is not None:
                mlx_version = str(raw_ver)
        except Exception:
            mlx_version = None

    nanobind_installed = False
    try:
        nanobind_installed = importlib.util.find_spec("nanobind") is not None
    except (ImportError, ValueError):
        nanobind_installed = False

    _ensure_openblas_registered()
    native = _load_native_ext()
    native_available = native is not None
    native_info: dict[str, object] | None = None
    if native is not None:
        try:
            raw_info = dict(native.backend_info())
            if isinstance(raw_info.get("active_tile"), tuple):
                raw_info["active_tile"] = list(raw_info["active_tile"])
            native_info = raw_info
        except Exception:
            native_info = None

    metal_lib_loaded = False
    metal_ok = False
    try:
        metal_ok = bool(metal_is_available())
        metal_lib_loaded = True
    except (FileNotFoundError, OSError):
        metal_lib_loaded = False
        metal_ok = False
    except Exception:
        metal_lib_loaded = False
        metal_ok = False

    cmake_path = shutil.which("cmake")
    cmake_src = _find_repo_root() / "extensions" / "mlx"
    cmake_src_exists = (cmake_src / "CMakeLists.txt").is_file()

    if mlx_installed and native_available:
        mode = "native_primitive"
        status = "available (native _ozaki_mlx C++ Primitive)"
    elif mlx_installed and metal_ok:
        mode = "custom_function_fallback"
        status = "mlx installed (mx.custom_function + MetalContext fallback active)"
    elif mlx_installed and not metal_lib_loaded:
        mode = "unavailable_metal"
        status = "mlx installed (libmetal_ozaki.dylib not found)"
    elif mlx_installed:
        mode = "unavailable_metal"
        status = "mlx installed (Metal GPU device unavailable)"
    else:
        mode = "not_installed"
        status = f"mlx not installed ({MLX_INSTALL_HINT})"

    return {
        "mlx_installed": mlx_installed,
        "mlx_version": mlx_version,
        "nanobind_installed": nanobind_installed,
        "native_ext_available": native_available,
        "native_ext_module": _NATIVE_EXT_NAME,
        "native_backend_info": native_info,
        "metal_lib_loaded": metal_lib_loaded,
        "metal_available": metal_ok,
        "fallback_available": bool(mlx_installed and metal_ok),
        "cmake_available": cmake_path is not None,
        "cmake_source_present": cmake_src_exists,
        "mode": mode,
        "supported_backends": list(BACKEND_NAMES.values()),
        "supports_float64": True,
        "supports_uint32_pair": True,
        "install_hint": MLX_INSTALL_HINT,
        "status": status,
    }


__all__ = [
    "MLX_INSTALL_HINT",
    "doctor",
    "is_mlx_installed",
    "is_native_ext_available",
    "matmul",
    "pack_fp64_as_u32pair",
    "unpack_u32pair_as_fp64",
]
