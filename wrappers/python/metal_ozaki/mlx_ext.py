"""MLX FP64 matrix products using the optional native Ozaki primitive."""

from __future__ import annotations

import ctypes as ct
from functools import cache
import importlib
import importlib.util
import shutil

import numpy as np

from . import _abi as abi, _validation as v


MLX_INSTALL_HINT = 'pip install "metal-ozaki-fp64[mlx]"'
_BUILD_HINT = "Build the native _ozaki_mlx extension with OZAKI_BUILD_MLX=1 and --no-build-isolation."


def _installed(package):
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def is_mlx_installed():
    return _installed("mlx")


def _import_mlx():
    try:
        return importlib.import_module("mlx.core")
    except (ImportError, RuntimeError, OSError) as exc:
        raise ImportError(f"Cannot load mlx.core. Install it with {MLX_INSTALL_HINT}") from exc


def _ensure_openblas_registered():
    """Register scipy_openblas32 on the core image loaded by the MLX extension."""
    # An editable checkout can have both a local build and a separate copy
    # loaded through the extension's @loader_path/_native RPATH.
    abi._probe(abi.lib)
    name = "libmetal_ozaki_core.dylib"
    bundled = abi._native_dir() / name
    if bundled.is_file() and bundled.resolve() != (abi._build_dir() / name).resolve():
        library = ct.CDLL(str(bundled))
        abi._bind(library, "ozaki_cpu_set_openblas_path", None, ct.c_char_p)
        abi._autoregister_scipy_openblas(library)


@cache
def _native():
    # First register the mlx nanobind domain, including array and stream types.
    _import_mlx()
    abi._ensure_shader_dir_env()
    _ensure_openblas_registered()
    try:
        return importlib.import_module("metal_ozaki._ozaki_mlx")
    except ModuleNotFoundError as exc:
        if exc.name != "metal_ozaki._ozaki_mlx":
            raise
        try:
            return importlib.import_module("_ozaki_mlx")
        except ModuleNotFoundError as missing:
            raise ImportError(_BUILD_HINT) from missing


def is_native_ext_available():
    """Return True if the compiled MLX primitive can be loaded."""
    try:
        _native()
    except (ImportError, RuntimeError, OSError):
        return False
    return True


def pack_fp64_as_u32pair(arr):
    """View float64 values as pairs of uint32 words, least significant first."""
    if isinstance(arr, np.ndarray):
        if arr.dtype != np.float64:
            raise TypeError(f"Expected float64, got {arr.dtype}")
        return np.ascontiguousarray(arr).view(np.uint32).reshape((*arr.shape, 2))
    mx = _import_mlx()
    if not isinstance(arr, mx.array) or arr.dtype != mx.float64:
        raise TypeError("Expected a float64 MLX array")
    expanded = mx.reshape(arr, (*arr.shape, 1), stream=mx.cpu)
    return mx.view(expanded, mx.uint32, stream=mx.cpu)


def unpack_u32pair_as_fp64(arr):
    """Restore uint32[..., 2] pairs as float64 values without rounding."""
    if isinstance(arr, np.ndarray):
        if arr.dtype != np.uint32:
            raise TypeError(f"Expected uint32, got {arr.dtype}")
        if arr.shape[-1:] != (2,):
            raise ValueError(f"Expected trailing dimension == 2, got shape {arr.shape}")
        return np.ascontiguousarray(arr).view(np.float64).reshape(arr.shape[:-1])
    mx = _import_mlx()
    if not isinstance(arr, mx.array) or arr.dtype != mx.uint32:
        raise TypeError("Expected a uint32 MLX array")
    if not arr.ndim or arr.shape[-1] != 2:
        raise ValueError(f"Expected trailing dimension == 2, got shape {arr.shape}")
    return mx.reshape(mx.view(arr, mx.float64, stream=mx.cpu), arr.shape[:-1], stream=mx.cpu)


def _matrix_shape(mx, array, name, transpose):
    if not isinstance(array, mx.array):
        raise TypeError(f"{name} must be an mlx.core.array")
    shape = tuple(array.shape)
    if array.dtype == mx.uint32:
        if shape[-1:] != (2,):
            raise ValueError("uint32 FP64 inputs must have trailing dimension == 2")
        shape = shape[:-1]
    elif array.dtype != mx.float64:
        raise TypeError(f"{name} must contain float64 or uint32 FP64 pairs")
    if len(shape) not in (2, 3) or min(shape) < 0 or max(shape) >= 2**31:
        raise ValueError(f"{name} must be a matrix or a batch of matrices with int32 dimensions")
    return shape[:-2] + shape[-2:][::-1] if transpose else shape


def _stream(mx, stream, backend):
    if stream is None:
        if backend == abi.OZAKI_BACKEND_AUTO:
            return None
        return mx.gpu if backend == abi.OZAKI_BACKEND_METAL else mx.cpu
    target = getattr(stream, "device", stream)
    kind = getattr(target, "type", target)
    if kind not in (mx.cpu, mx.gpu):
        raise TypeError("stream must be an MLX stream or device")
    if backend == abi.OZAKI_BACKEND_METAL and kind == mx.cpu:
        raise ValueError("backend='metal' cannot be combined with a CPU MLX stream")
    if backend in abi.CPU_FALLBACK_MAP.values() and backend and kind == mx.gpu:
        raise ValueError("A CPU backend cannot be combined with a GPU MLX stream")
    return stream


def matmul(a, b, *, s=16, scale_mode="fast", transpose_a=False, transpose_b=False,
           backend="auto", stream=None):
    """Multiply two lazy MLX matrices or batches with matching FP64 representations.

    Use mx.float64 or mx.uint32[..., 2] to carry the original binary64 bits.
    A GPU request uses Metal on shared MLX buffers. A rejected input (such as
    a non-finite value) or insufficient workspace triggers CPU fallback. A
    failed Metal command is never retried. MLX's CPU encoder orders the work,
    so use mx.eval(result) to wait for completion. An explicit CPU provider
    stays selected during differentiation.
    """
    s = v.bounded_int(s, "s", 1, abi.OZAKI_MAX_MODULI)
    if isinstance(scale_mode, str):
        scale_mode = scale_mode.strip()
    mode = v.enum(scale_mode, "scale_mode", {"fast": 0, "accu": 1})
    ta = v._validate_bool(transpose_a, "transpose_a")
    tb = v._validate_bool(transpose_b, "transpose_b")
    backend = v.enum(backend, "backend", abi.BACKEND_MAP)
    mx = _import_mlx()
    left = _matrix_shape(mx, a, "a", ta)
    right = _matrix_shape(mx, b, "b", tb)
    if a.dtype != b.dtype:
        raise TypeError("a and b must use the same FP64 representation")
    if left[:-2] != right[:-2] or left[-1] != right[-2]:
        raise ValueError(f"Incompatible matmul dimensions {left} and {right}")
    target = _stream(mx, stream, backend)
    return _native().fp64_matmul(a, b, s=s, scale_mode=mode, transpose_a=ta,
                                 transpose_b=tb, backend=backend, stream=target)


def doctor():
    """Report MLX availability separately from Metal device availability."""
    installed = is_mlx_installed()
    version = native = details = None
    mode, status = "not_installed", f"MLX is not installed ({MLX_INSTALL_HINT})"
    if installed:
        try:
            version = getattr(_import_mlx(), "__version__", None)
            native = _native()
            details = dict(native.backend_info())
            mode, status = "native_primitive", "available (native _ozaki_mlx C++ Primitive)"
        except (ImportError, RuntimeError, OSError) as exc:
            mode, status = "unavailable", str(exc)
    metal = abi._probe(abi.metal_lib)
    return {
        "mlx_installed": installed,
        "mlx_version": version,
        "nanobind_installed": _installed("nanobind"),
        "native_ext_available": native is not None,
        "native_ext_module": native.__name__ if native is not None else None,
        "native_backend_info": details,
        "metal_lib_loaded": metal is not None,
        "metal_available": metal is not None and bool(metal.ozaki_metal_is_available()),
        "cmake_available": shutil.which("cmake") is not None,
        "cmake_source_present": (abi._find_repo_root() / "extensions/mlx/CMakeLists.txt").is_file(),
        "mode": mode,
        "supported_backends": list(abi.BACKEND_MAP),
        "supports_float64": True,
        "supports_uint32_pair": True,
        "install_hint": MLX_INSTALL_HINT,
        "status": status,
    }


__all__ = [
    "MLX_INSTALL_HINT", "doctor", "is_mlx_installed", "is_native_ext_available",
    "matmul", "pack_fp64_as_u32pair", "unpack_u32pair_as_fp64",
]
