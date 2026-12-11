"""Tests for the Metal-Ozaki-FP64 MLX C++/ObjC++ extension and Python facade."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import types
import warnings

import numpy as np
import pytest

from metal_ozaki import mlx_ext
from metal_ozaki._lib import _build_dir

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXT_DIR = _REPO_ROOT / "extensions" / "mlx"
_FACADE_PATH = _REPO_ROOT / "wrappers" / "python" / "metal_ozaki" / "mlx_ext.py"
_OWNED_FILES = (
    _EXT_DIR / "CMakeLists.txt",
    _EXT_DIR / "ozaki_mlx_primitive.h",
    _EXT_DIR / "ozaki_mlx_primitive.mm",
    _EXT_DIR / "ozaki_mlx_bindings.cpp",
    _FACADE_PATH,
    Path(__file__).resolve(),
)


# ---------------------------------------------------------------------------
# Lightweight Mock MLX with reverse-mode tape for custom_function + grad tests
# ---------------------------------------------------------------------------


class _MockDtype:
    def __init__(self, name: str, np_dtype):
        self.name = name
        self.np_dtype = np.dtype(np_dtype)

    def __repr__(self) -> str:
        return f"mock_mlx.{self.name}"


class _MockArray:
    def __init__(self, data, dtype: _MockDtype | None = None, *, _vjp_node=None):
        if isinstance(data, _MockArray):
            dt = dtype if dtype is not None else data.dtype
            raw = data._data
        else:
            raw = np.asarray(data)
            if dtype is None:
                if raw.dtype == np.uint32:
                    dt = _MOCK_U32
                elif raw.dtype == np.float32:
                    dt = _MOCK_F32
                else:
                    dt = _MOCK_F64
            else:
                dt = dtype
        self._data = np.array(raw, dtype=dt.np_dtype, copy=True)
        self.dtype = dt
        self.shape = self._data.shape
        self.ndim = self._data.ndim
        self._vjp_node = _vjp_node

    def __array__(self, dtype=None, copy=None):
        if dtype is None:
            return self._data
        return self._data.astype(dtype, copy=bool(copy))

    def __repr__(self) -> str:
        return f"_MockArray(shape={self.shape}, dtype={self.dtype})"


_MOCK_F64 = _MockDtype("float64", np.float64)
_MOCK_F32 = _MockDtype("float32", np.float32)
_MOCK_U32 = _MockDtype("uint32", np.uint32)


def _build_mock_mlx() -> types.ModuleType:
    mx = types.ModuleType("mlx.core")
    mx.__version__ = "0.24.0-mock"
    mx.float64 = _MOCK_F64
    mx.float32 = _MOCK_F32
    mx.uint32 = _MOCK_U32
    mx.gpu = ("device", "gpu")
    mx.cpu = ("device", "cpu")
    mx.array = _MockArray
    mx.stream = nullcontext

    class _MockCustomFunction:
        def __init__(self, fn):
            self._fn = fn
            self._vjp_fn = None

        def vjp(self, vjp_fn):
            self._vjp_fn = vjp_fn
            return vjp_fn

        def __call__(self, *args):
            out = self._fn(*args)
            if isinstance(out, _MockArray) and self._vjp_fn is not None:
                out._vjp_node = (self._vjp_fn, tuple(args), out)
            return out

    def _custom_function(fn):
        return _MockCustomFunction(fn)

    def _grad(fn, argnums=0):
        def _grad_fn(*args):
            out = fn(*args)
            if not isinstance(out, _MockArray) or out._vjp_node is None:
                raise RuntimeError("Mock grad requires output produced by a custom_function")
            vjp_fn, primals, fwd_out = out._vjp_node
            # Scalar loss sum(out): upstream cotangent is ones_like(out)
            if fwd_out.dtype == mx.uint32 and fwd_out.ndim >= 1 and fwd_out.shape[-1] == 2:
                ones_f64 = np.ones(fwd_out.shape[:-1], dtype=np.float64)
                cot = _MockArray(
                    ones_f64.view(np.uint32).reshape(*ones_f64.shape, 2),
                    mx.uint32,
                )
            else:
                cot = _MockArray(np.ones(fwd_out.shape, dtype=np.float64), mx.float64)
            grads = vjp_fn(primals, cot, fwd_out)
            if isinstance(argnums, int):
                return grads[argnums]
            return tuple(grads[i] for i in argnums)

        return _grad_fn

    def _eval(*args):
        del args
        return None

    mx.custom_function = _custom_function
    mx.grad = _grad
    mx.eval = _eval
    return mx


def _max_ulp_diff(a: np.ndarray, b: np.ndarray) -> int:
    fa = np.ascontiguousarray(a, dtype=np.float64).ravel()
    fb = np.ascontiguousarray(b, dtype=np.float64).ravel()
    if fa.size == 0:
        return 0
    ua = fa.view(np.uint64)
    ub = fb.view(np.uint64)
    sign_mask = np.uint64(1 << 63)
    oa = np.where((ua & sign_mask) != 0, (~ua).astype(np.uint64), ua ^ sign_mask)
    ob = np.where((ub & sign_mask) != 0, (~ub).astype(np.uint64), ub ^ sign_mask)
    diff = np.where(oa >= ob, oa - ob, ob - oa)
    return int(np.max(diff))


# ---------------------------------------------------------------------------
# 1. Static / AST / Hygiene / Source Contract Tests (always run)
# ---------------------------------------------------------------------------


def test_zero_bare_asserts_in_mlx_ext() -> None:
    """mlx_ext.py must contain zero bare assert statements (python -O safe)."""
    tree = ast.parse(_FACADE_PATH.read_text(encoding="utf-8"), filename=str(_FACADE_PATH))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"Found bare assert statements in mlx_ext.py at lines {asserts}"


def test_no_local_user_paths_in_owned_files() -> None:
    """Committed extension/facade/test files must contain zero local user home paths."""
    forbidden = "/" + "Users/"
    leaks: list[str] = []
    for path in _OWNED_FILES:
        text = path.read_text(encoding="utf-8")
        if forbidden in text:
            leaks.append(str(path.relative_to(_REPO_ROOT)))
    assert leaks == [], f"Found forbidden local home path in: {leaks}"


def test_cmake_and_cpp_source_contracts() -> None:
    """Verify CMakeLists.txt and C++/ObjC++ extension satisfy Phase 5 Shot 3 contracts."""
    cmake_txt = (_EXT_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
    hdr_txt = (_EXT_DIR / "ozaki_mlx_primitive.h").read_text(encoding="utf-8")
    mm_txt = (_EXT_DIR / "ozaki_mlx_primitive.mm").read_text(encoding="utf-8")
    bind_txt = (_EXT_DIR / "ozaki_mlx_bindings.cpp").read_text(encoding="utf-8")

    # CMake build flags, MLX discovery, nanobind domain, relocatable RPATHs, and zero Accelerate linkage.
    for token in (
        "OBJCXX",
        "nanobind_add_module",
        "_ozaki_mlx",
        "NB_DOMAIN mlx",
        "find_package(MLX 0.32.5 CONFIG REQUIRED",
        "import mlx; print(mlx.__path__[0])",
        "ozaki_metal",
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-fobjc-arc",
        "-framework Metal",
        "-framework Foundation",
        "@loader_path",
        "@loader_path/_native",
        "@loader_path/../mlx/lib",
        "BUILD_WITH_INSTALL_RPATH TRUE",
        "INSTALL_RPATH_USE_LINK_PATH FALSE",
    ):
        assert token in cmake_txt, f"Missing {token!r} in extensions/mlx/CMakeLists.txt"
    metadata = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "mlx>=0.32.5" in metadata["project"]["optional-dependencies"]["mlx"]
    assert "-framework Accelerate" not in cmake_txt, "CMakeLists.txt must NOT link Accelerate"
    assert "${_OZAKI_METAL_LIB_DIR}" not in cmake_txt.split("set(_OZAKI_RPATHS", 1)[1], (
        "CMakeLists.txt must NOT embed build-host _OZAKI_METAL_LIB_DIR into RPATH"
    )
    assert "_OZAKI_MLX_LIB_DIR" not in cmake_txt, (
        "CMakeLists.txt must NOT embed build-host _OZAKI_MLX_LIB_DIR into RPATH"
    )

    # Primitive header & implementation contracts (upstream ml-explore/mlx >= 0.24).
    for token in (
        "class OzakiFP64Matmul : public mlx::core::Primitive",
        "eval_cpu(",
        "eval_gpu(",
        "std::vector<mlx::core::array>& outputs) override",
        "vjp(",
        "output_shapes(",
        "is_equivalent(",
        "void print(std::ostream& os);",
        "fp64_matmul(",
    ):
        assert token in hdr_txt, f"Missing {token!r} in ozaki_mlx_primitive.h"

    for token in (
        "ozaki_metal_dgemm_mtl_buffers(",
        "ozaki_cpu_openblas_dgemm(",
        "ozaki_cpu_accelerate_dgemm(",
        "ozaki_cpu_neon_dgemm(",
        "arr.buffer().ptr()",
        "arr.data_size()",
        "arr.offset()",
        "mx::float64",
        "mx::uint32",
        "MTLStorageModeShared",
        "sync_mlx_metal_stream",
        "always_false_v",
        "static_assert(",
        "new SharedMetalContext()",
        "~SharedMetalContext() = delete;",
    ):
        assert token in mm_txt, f"Missing {token!r} in ozaki_mlx_primitive.mm"
    assert "commit_commands_and_reset" not in mm_txt, (
        "ozaki_mlx_primitive.mm must NEVER use async commit_commands_and_reset()"
    )
    assert "conformsToProtocol:@protocol(MTLBuffer)" not in mm_txt, (
        "ozaki_mlx_primitive.mm must NOT send ObjC conformsToProtocol: to arbitrary void*"
    )

    # nanobind module contracts.
    for token in (
        "NB_MODULE(_ozaki_mlx",
        '"fp64_matmul"',
        '"backend_info"',
        '"s"_a = 16',
        '"scale_mode"_a = 0',
        '"transpose_a"_a = false',
        '"transpose_b"_a = false',
        '"stream"_a = nb::none()',
    ):
        assert token in bind_txt, f"Missing {token!r} in ozaki_mlx_bindings.cpp"


# ---------------------------------------------------------------------------
# 2. Python Facade Diagnostics, Packing, and Validation Tests (always run)
# ---------------------------------------------------------------------------


def test_doctor_and_availability_queries() -> None:
    """doctor(), is_mlx_installed(), and is_native_ext_available() return valid JSON schemas."""
    installed = mlx_ext.is_mlx_installed()
    native = mlx_ext.is_native_ext_available()
    assert isinstance(installed, bool)
    assert isinstance(native, bool)
    if not installed:
        assert native is False

    rep = mlx_ext.doctor()
    assert isinstance(rep, dict)
    expected_keys = {
        "mlx_installed",
        "mlx_version",
        "nanobind_installed",
        "native_ext_available",
        "native_ext_module",
        "native_backend_info",
        "metal_lib_loaded",
        "metal_available",
        "fallback_available",
        "cmake_available",
        "cmake_source_present",
        "mode",
        "supported_backends",
        "supports_float64",
        "supports_uint32_pair",
        "install_hint",
        "status",
    }
    assert expected_keys.issubset(rep.keys())
    assert rep["mlx_installed"] is installed
    assert rep["native_ext_available"] is native
    assert rep["cmake_source_present"] is True
    assert rep["supports_float64"] is True
    assert rep["supports_uint32_pair"] is True
    assert 'pip install "metal-ozaki-fp64[mlx]"' in str(rep["install_hint"])

    # Strict RFC 8259 JSON serialization check.
    encoded = json.dumps(rep, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["mode"] == rep["mode"]


def test_u32pair_pack_unpack_roundtrip() -> None:
    """pack_fp64_as_u32pair / unpack_u32pair_as_fp64 preserve every IEEE-754 bit."""
    specials = np.array(
        [
            [0.0, -0.0, 1.0, -1.0],
            [np.finfo(np.float64).tiny, np.finfo(np.float64).smallest_subnormal, np.inf, -np.inf],
            [3.141592653589793, -2.718281828459045, 1e308, -1e-308],
        ],
        dtype=np.float64,
    )
    packed = mlx_ext.pack_fp64_as_u32pair(specials)
    assert packed.dtype == np.uint32
    assert packed.shape == (3, 4, 2)
    unpacked = mlx_ext.unpack_u32pair_as_fp64(packed)
    assert unpacked.dtype == np.float64
    assert unpacked.shape == (3, 4)
    np.testing.assert_array_equal(unpacked.view(np.uint64), specials.view(np.uint64))

    # 3D batched roundtrip including custom NaN payload.
    arr3 = np.zeros((2, 3, 2), dtype=np.float64)
    arr3.view(np.uint64)[0, 1, 1] = np.uint64(0x7FF8000012345678)
    arr3[1, :, :] = np.array([[1.25, -0.5], [42.0, -1e-200], [7.5, 0.125]])
    rt3 = mlx_ext.unpack_u32pair_as_fp64(mlx_ext.pack_fp64_as_u32pair(arr3))
    np.testing.assert_array_equal(rt3.view(np.uint64), arr3.view(np.uint64))

    with pytest.raises(TypeError):
        mlx_ext.pack_fp64_as_u32pair(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(TypeError):
        mlx_ext.unpack_u32pair_as_fp64(np.zeros((2, 2, 2), dtype=np.int32))
    with pytest.raises(ValueError):
        mlx_ext.unpack_u32pair_as_fp64(np.zeros((2, 2, 3), dtype=np.uint32))


def test_matmul_missing_mlx_raises_actionable_import_error(monkeypatch) -> None:
    """Calling matmul without mlx installed raises ImportError with install hint."""
    def _fail_import():
        raise ImportError(
            f"MLX (`mlx.core`) is not installed. Install it with: {mlx_ext.MLX_INSTALL_HINT}"
        )

    monkeypatch.setattr(mlx_ext, "_import_mlx", _fail_import)
    with pytest.raises(ImportError, match=r'pip install "metal-ozaki-fp64\[mlx\]"'):
        mlx_ext.matmul(np.eye(4), np.eye(4))


def test_matmul_strict_input_validation(monkeypatch) -> None:
    """Strict parameter and operand validation rejects invalid types, ranges, and shapes."""
    mock_mx = _build_mock_mlx()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)

    a = mock_mx.array(np.eye(4, dtype=np.float64), dtype=mock_mx.float64)
    b = mock_mx.array(np.eye(4, dtype=np.float64), dtype=mock_mx.float64)

    # Invalid s
    for bad_s, exc_t in ((0, ValueError), (25, ValueError), (True, TypeError), (16.0, TypeError), ("16", TypeError)):
        with pytest.raises(exc_t):
            mlx_ext.matmul(a, b, s=bad_s)

    # Invalid scale_mode
    for bad_sm, exc_t in (("invalid", ValueError), (2, ValueError), (-1, ValueError), (True, TypeError), (1.0, TypeError)):
        with pytest.raises(exc_t):
            mlx_ext.matmul(a, b, scale_mode=bad_sm)

    # Invalid transpose flags
    for bad_flag in (1, 0, "true", None):
        with pytest.raises(TypeError):
            mlx_ext.matmul(a, b, transpose_a=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mlx_ext.matmul(a, b, transpose_b=bad_flag)  # type: ignore[arg-type]

    # Invalid backend
    for bad_be, exc_t in (("cuda", ValueError), (99, ValueError), (True, TypeError), (3.14, TypeError)):
        with pytest.raises(exc_t):
            mlx_ext.matmul(a, b, backend=bad_be)  # type: ignore[arg-type]

    # Non-MLX operands
    with pytest.raises(TypeError):
        mlx_ext.matmul(np.eye(4), b)
    with pytest.raises(TypeError):
        mlx_ext.matmul(a, [[1.0, 0.0], [0.0, 1.0]])

    # Unsupported / mismatched dtypes
    a_f32 = mock_mx.array(np.eye(4, dtype=np.float32), dtype=mock_mx.float32)
    a_u32 = mock_mx.array(np.zeros((4, 4, 2), dtype=np.uint32), dtype=mock_mx.uint32)
    with pytest.raises(TypeError):
        mlx_ext.matmul(a_f32, a_f32)
    with pytest.raises(TypeError):
        mlx_ext.matmul(a, a_u32)

    # Invalid ranks / trailing dim / mismatched batch / mismatched K
    with pytest.raises(ValueError):
        mlx_ext.matmul(
            mock_mx.array(np.zeros((4,), dtype=np.float64), dtype=mock_mx.float64),
            mock_mx.array(np.zeros((4,), dtype=np.float64), dtype=mock_mx.float64),
        )
    with pytest.raises(ValueError):
        mlx_ext.matmul(
            mock_mx.array(np.zeros((4, 4, 3), dtype=np.uint32), dtype=mock_mx.uint32),
            mock_mx.array(np.zeros((4, 4, 3), dtype=np.uint32), dtype=mock_mx.uint32),
        )
    with pytest.raises(ValueError):
        mlx_ext.matmul(
            mock_mx.array(np.zeros((2, 4, 3), dtype=np.float64), dtype=mock_mx.float64),
            mock_mx.array(np.zeros((3, 3, 5), dtype=np.float64), dtype=mock_mx.float64),
        )
    with pytest.raises(ValueError):
        mlx_ext.matmul(
            mock_mx.array(np.zeros((4, 5), dtype=np.float64), dtype=mock_mx.float64),
            mock_mx.array(np.zeros((6, 4), dtype=np.float64), dtype=mock_mx.float64),
        )


# ---------------------------------------------------------------------------
# 3. Mock-MLX custom_function Fallback + Live MetalContext + VJP Grad Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal required")
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_mock_mlx_fallback_2d_forward_and_vjp_finite_diff(
    monkeypatch, transpose_a: bool, transpose_b: bool
) -> None:
    """Verify 2D fallback forward accuracy (Metal GPU) and exact VJP vs finite diff."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setenv("OZAKI_QUIET", "1")

    rng = np.random.default_rng(100 + 2 * int(transpose_a) + int(transpose_b))
    M, K, N = 11, 13, 9
    a_np = rng.uniform(-1.5, 1.5, size=(K, M) if transpose_a else (M, K)).astype(np.float64)
    b_np = rng.uniform(-1.5, 1.5, size=(N, K) if transpose_b else (K, N)).astype(np.float64)

    a_mx = mock_mx.array(a_np, dtype=mock_mx.float64)
    b_mx = mock_mx.array(b_np, dtype=mock_mx.float64)
    active_backend = "metal" if mlx_ext.doctor()["metal_available"] else "auto"

    # Forward accuracy (live Metal GPU when available, else CPU Ozaki-II fallback)
    c_mx = mlx_ext.matmul(
        a_mx, b_mx, s=16, scale_mode="fast",
        transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
    )
    c_got = np.asarray(c_mx, dtype=np.float64)
    op_a = a_np.T if transpose_a else a_np
    op_b = b_np.T if transpose_b else b_np
    c_ref = op_a @ op_b

    assert c_got.shape == (M, N)
    rel_err = float(np.linalg.norm(c_got - c_ref) / np.linalg.norm(c_ref))
    assert rel_err <= 1e-14, f"rel_err={rel_err:.3e}"
    denom = np.abs(op_a) @ np.abs(op_b)
    err_elem = float(np.max(np.abs(c_got - c_ref) / denom))
    assert err_elem <= 2e-15, f"err_elem={err_elem:.3e}"

    # Positive well-conditioned check: <= 1 ULP vs exact Fraction ground truth, <= 2 ULP vs NumPy
    a_pos = mock_mx.array(np.abs(a_np) + 0.5, dtype=mock_mx.float64)
    b_pos = mock_mx.array(np.abs(b_np) + 0.5, dtype=mock_mx.float64)
    c_pos = np.asarray(
        mlx_ext.matmul(
            a_pos, b_pos, s=16, scale_mode="fast",
            transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
        ),
        dtype=np.float64,
    )
    op_a_pos = np.asarray(a_pos).T if transpose_a else np.asarray(a_pos)
    op_b_pos = np.asarray(b_pos).T if transpose_b else np.asarray(b_pos)
    c_pos_exact = np.array(
        [
            [
                float(sum(Fraction(float(op_a_pos[i, k])) * Fraction(float(op_b_pos[k, j])) for k in range(K)))
                for j in range(N)
            ]
            for i in range(M)
        ],
        dtype=np.float64,
    )
    # Positive well-conditioned check:
    # - Metal Ozaki-II s=16 (~125-bit CRT) achieves <= 1 ULP vs exact Fraction ground truth
    # - Headless native FP64 CPU BLAS (OpenBLAS/Accelerate) achieves <= 3 ULP vs exact Fraction
    ulp_limit_exact = 1 if active_backend == "metal" else 3
    assert _max_ulp_diff(c_pos, c_pos_exact) <= ulp_limit_exact
    assert _max_ulp_diff(c_pos, op_a_pos @ op_b_pos) <= 2

    # VJP gradients vs central finite differences on L(A, B) = sum(matmul(A, B))
    def loss_fn(x, y):
        return mlx_ext.matmul(
            x, y, s=16, scale_mode="fast",
            transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
        )

    grad_a_mx, grad_b_mx = mock_mx.grad(loss_fn, argnums=(0, 1))(a_mx, b_mx)
    grad_a = np.asarray(grad_a_mx, dtype=np.float64)
    grad_b = np.asarray(grad_b_mx, dtype=np.float64)
    assert grad_a.shape == a_np.shape
    assert grad_b.shape == b_np.shape

    eps = 1e-6
    fd_a = np.zeros_like(a_np)
    for idx in np.ndindex(a_np.shape):
        ap = a_np.copy()
        am = a_np.copy()
        ap[idx] += eps
        am[idx] -= eps
        lp = float(np.sum((ap.T if transpose_a else ap) @ op_b))
        lm = float(np.sum((am.T if transpose_a else am) @ op_b))
        fd_a[idx] = (lp - lm) / (2.0 * eps)

    fd_b = np.zeros_like(b_np)
    for idx in np.ndindex(b_np.shape):
        bp = b_np.copy()
        bm = b_np.copy()
        bp[idx] += eps
        bm[idx] -= eps
        lp = float(np.sum(op_a @ (bp.T if transpose_b else bp)))
        lm = float(np.sum(op_a @ (bm.T if transpose_b else bm)))
        fd_b[idx] = (lp - lm) / (2.0 * eps)

    np.testing.assert_allclose(grad_a, fd_a, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(grad_b, fd_b, rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal required")
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_mock_mlx_fallback_3d_batched_and_u32pair_vjp(
    monkeypatch, transpose_a: bool, transpose_b: bool
) -> None:
    """Verify 3D batched forward + VJP for both float64 and uint32[..., 2] bit-views."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setenv("OZAKI_QUIET", "1")

    rng = np.random.default_rng(200 + 2 * int(transpose_a) + int(transpose_b))
    B, M, K, N = 3, 7, 9, 5
    a_np = rng.uniform(-1.0, 1.0, size=(B, K, M) if transpose_a else (B, M, K)).astype(np.float64)
    b_np = rng.uniform(-1.0, 1.0, size=(B, N, K) if transpose_b else (B, K, N)).astype(np.float64)

    op_a = np.swapaxes(a_np, -1, -2) if transpose_a else a_np
    op_b = np.swapaxes(b_np, -1, -2) if transpose_b else b_np
    c_ref = np.matmul(op_a, op_b)

    # Analytical VJP for L = sum(C) (dC = ones(B, M, N))
    dc = np.ones((B, M, N), dtype=np.float64)
    da_ref = np.matmul(op_b, np.swapaxes(dc, -1, -2)) if transpose_a else np.matmul(dc, np.swapaxes(op_b, -1, -2))
    db_ref = np.matmul(np.swapaxes(dc, -1, -2), op_a) if transpose_b else np.matmul(np.swapaxes(op_a, -1, -2), dc)

    active_backend = "metal" if mlx_ext.doctor()["metal_available"] else "auto"

    # 1) float64 batched
    a_f64 = mock_mx.array(a_np, dtype=mock_mx.float64)
    b_f64 = mock_mx.array(b_np, dtype=mock_mx.float64)
    c_f64 = mlx_ext.matmul(
        a_f64, b_f64, s=16, scale_mode="accu",
        transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
    )
    np.testing.assert_allclose(np.asarray(c_f64, dtype=np.float64), c_ref, rtol=1e-13, atol=1e-13)

    ga_f64, gb_f64 = mock_mx.grad(
        lambda x, y: mlx_ext.matmul(
            x, y, s=16, scale_mode="fast",
            transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
        ),
        argnums=(0, 1),
    )(a_f64, b_f64)
    np.testing.assert_allclose(np.asarray(ga_f64, dtype=np.float64), da_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gb_f64, dtype=np.float64), db_ref, rtol=1e-13, atol=1e-13)

    # 2) uint32[..., 2] raw IEEE-754 bit-view batched
    a_u32 = mlx_ext.pack_fp64_as_u32pair(a_f64)
    b_u32 = mlx_ext.pack_fp64_as_u32pair(b_f64)
    assert a_u32.dtype == mock_mx.uint32
    assert a_u32.shape == (*a_np.shape, 2)

    c_u32 = mlx_ext.matmul(
        a_u32, b_u32, s=16, scale_mode="fast",
        transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
    )
    assert c_u32.dtype == mock_mx.uint32
    assert c_u32.shape == (B, M, N, 2)
    c_u32_f64 = np.asarray(mlx_ext.unpack_u32pair_as_fp64(c_u32), dtype=np.float64)
    np.testing.assert_allclose(c_u32_f64, c_ref, rtol=1e-13, atol=1e-13)

    ga_u32, gb_u32 = mock_mx.grad(
        lambda x, y: mlx_ext.matmul(
            x, y, s=16, scale_mode="fast",
            transpose_a=transpose_a, transpose_b=transpose_b, backend=active_backend,
        ),
        argnums=(0, 1),
    )(a_u32, b_u32)
    np.testing.assert_allclose(
        np.asarray(mlx_ext.unpack_u32pair_as_fp64(ga_u32), dtype=np.float64),
        da_ref, rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(mlx_ext.unpack_u32pair_as_fp64(gb_u32), dtype=np.float64),
        db_ref, rtol=1e-13, atol=1e-13,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal required")
def test_mock_mlx_fallback_warning_once_and_native_dispatch(monkeypatch) -> None:
    """Fallback emits actionable hint once; native _ozaki_mlx takes precedence when present."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.delenv("OZAKI_QUIET", raising=False)

    a = mock_mx.array(np.eye(4, dtype=np.float64), dtype=mock_mx.float64)
    b = mock_mx.array(np.eye(4, dtype=np.float64), dtype=mock_mx.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = mlx_ext.matmul(a, b, backend="auto")
        _ = mlx_ext.matmul(a, b, backend="auto")
    user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warns) == 1
    assert 'pip install "metal-ozaki-fp64[mlx]"' in str(user_warns[0].message)

    # Verify native extension dispatch path when _ozaki_mlx is present
    calls: list[dict[str, object]] = []
    mock_native = types.SimpleNamespace(
        fp64_matmul=lambda xa, xb, *, s, scale_mode, transpose_a, transpose_b, stream: (
            calls.append(
                {
                    "s": s,
                    "scale_mode": scale_mode,
                    "transpose_a": transpose_a,
                    "transpose_b": transpose_b,
                    "stream": stream,
                }
            )
            or mock_mx.array(np.asarray(xa) @ np.asarray(xb), dtype=mock_mx.float64)
        ),
        backend_info=lambda: {"native_extension": True, "metal_available": True},
    )
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: mock_native)

    out_auto = mlx_ext.matmul(a, b, s=14, scale_mode="accu", backend="auto")
    out_metal = mlx_ext.matmul(a, b, s=16, scale_mode="fast", backend="metal")
    assert np.asarray(out_auto).shape == (4, 4)
    assert np.asarray(out_metal).shape == (4, 4)
    assert len(calls) == 2
    assert calls[0] == {"s": 14, "scale_mode": 1, "transpose_a": False, "transpose_b": False, "stream": None}
    assert calls[1] == {"s": 16, "scale_mode": 0, "transpose_a": False, "transpose_b": False, "stream": mock_mx.gpu}

    # Explicit CPU backend bypasses native Metal default and uses CPU BLAS path
    out_cpu = mlx_ext.matmul(a, b, backend="cpu_neon")
    np.testing.assert_allclose(np.asarray(out_cpu), np.eye(4), rtol=0.0, atol=0.0)
    assert len(calls) == 2


def test_doctor_distinguishes_missing_dylib_vs_unavailable_gpu(monkeypatch) -> None:
    """doctor() distinguishes missing libmetal_ozaki.dylib from unavailable Metal GPU."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "is_mlx_installed", lambda: True)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setattr(
        mlx_ext.importlib,
        "import_module",
        lambda name, _orig=mlx_ext.importlib.import_module: (
            mock_mx if name == "mlx.core" else _orig(name)
        ),
    )

    # Case 1: libmetal_ozaki.dylib missing (FileNotFoundError)
    def _missing_dylib():
        raise FileNotFoundError("libmetal_ozaki.dylib not found")

    monkeypatch.setattr(mlx_ext, "metal_is_available", _missing_dylib)
    rep_missing = mlx_ext.doctor()
    assert rep_missing["mode"] == "unavailable_metal"
    assert rep_missing["metal_lib_loaded"] is False
    assert rep_missing["metal_available"] is False
    assert "libmetal_ozaki.dylib not found" in str(rep_missing["status"])
    json.dumps(rep_missing, allow_nan=False)

    # Case 2: libmetal_ozaki.dylib loaded cleanly, but Metal GPU device unavailable
    monkeypatch.setattr(mlx_ext, "metal_is_available", lambda: False)
    rep_no_gpu = mlx_ext.doctor()
    assert rep_no_gpu["mode"] == "unavailable_metal"
    assert rep_no_gpu["metal_lib_loaded"] is True
    assert rep_no_gpu["metal_available"] is False
    assert "Metal GPU device unavailable" in str(rep_no_gpu["status"])
    json.dumps(rep_no_gpu, allow_nan=False)


def test_fallback_stream_routing_cpu_vs_gpu(monkeypatch) -> None:
    """Fallback mode routes explicit CPU streams to CPU BLAS and GPU streams to Metal."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setenv("OZAKI_QUIET", "1")

    class _MockDevice:
        def __init__(self, dev_type):
            self.type = dev_type

    class _MockStream:
        def __init__(self, device, idx=0):
            self.device = device
            self.index = idx

    rng = np.random.default_rng(314)
    a_np = rng.uniform(-1.0, 1.0, size=(6, 8)).astype(np.float64)
    b_np = rng.uniform(-1.0, 1.0, size=(8, 5)).astype(np.float64)
    a_mx = mock_mx.array(a_np, dtype=mock_mx.float64)
    b_mx = mock_mx.array(b_np, dtype=mock_mx.float64)

    cpu_calls: list[int] = []
    gpu_calls: list[dict[str, object]] = []
    orig_cpu_fallback = mlx_ext._run_cpu_blas_fallback

    def _spy_cpu(*args, **kwargs):
        cpu_calls.append(int(kwargs.get("backend", -1)))
        return orig_cpu_fallback(*args, **kwargs)

    def _spy_metal(an, bn, *, s, scale_mode, transpose_a, transpose_b, backend, force_gpu_stream=False):
        gpu_calls.append({"backend": backend, "force_gpu_stream": force_gpu_stream})
        return an @ bn

    monkeypatch.setattr(mlx_ext, "_run_cpu_blas_fallback", _spy_cpu)
    monkeypatch.setattr(mlx_ext, "_run_metal_context_gemm", _spy_metal)

    # 1. stream=mx.cpu routes to CPU BLAS (never touches MetalContext)
    c1 = mlx_ext.matmul(a_mx, b_mx, backend="auto", stream=mock_mx.cpu)
    np.testing.assert_allclose(np.asarray(c1), a_np @ b_np, rtol=1e-13, atol=1e-13)
    assert len(cpu_calls) == 1
    assert cpu_calls[0] == mlx_ext.OZAKI_BACKEND_AUTO
    assert gpu_calls == []

    # 2. stream=Stream(Device(cpu)) also routes to CPU BLAS, honoring explicit CPU backend
    cpu_stream = _MockStream(_MockDevice(mock_mx.cpu), 0)
    c2 = mlx_ext.matmul(a_mx, b_mx, backend="cpu_neon", stream=cpu_stream)
    np.testing.assert_allclose(np.asarray(c2), a_np @ b_np, rtol=1e-13, atol=1e-13)
    assert len(cpu_calls) == 2
    assert cpu_calls[1] == mlx_ext.OZAKI_BACKEND_CPU_NEON
    assert gpu_calls == []

    # 3. stream=Stream(Device(gpu)) routes to Metal with force_gpu_stream=True
    gpu_stream = _MockStream(_MockDevice(mock_mx.gpu), 0)
    c3 = mlx_ext.matmul(a_mx, b_mx, backend="auto", stream=gpu_stream)
    np.testing.assert_allclose(np.asarray(c3), a_np @ b_np, rtol=1e-13, atol=1e-13)
    assert len(gpu_calls) == 1
    assert gpu_calls[0] == {"backend": mlx_ext.OZAKI_BACKEND_AUTO, "force_gpu_stream": True}


def test_headless_cpu_fallback_honors_backend(monkeypatch) -> None:
    """When Metal is absent, _run_cpu_blas_fallback honors auto/openblas/accelerate/cpu_neon."""
    from metal_ozaki import api as _ozaki_api

    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setattr(
        mlx_ext,
        "metal_is_available",
        lambda: (_ for _ in ()).throw(FileNotFoundError("no libmetal_ozaki.dylib")),
    )
    monkeypatch.setenv("OZAKI_QUIET", "1")

    # Fail if single-threaded C11 Ozaki dgemm_blas_ref is mistakenly called when libmetal_ozaki_core has CPU BLAS!
    monkeypatch.setattr(
        _ozaki_api,
        "dgemm_blas_ref",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("headless fallback must dispatch via ozaki_cpu_*_dgemm, not dgemm_blas_ref")
        ),
    )

    clib = _ozaki_api.lib()
    rng = np.random.default_rng(777)
    a2 = rng.uniform(-1.0, 1.0, size=(7, 9)).astype(np.float64)
    b2 = rng.uniform(-1.0, 1.0, size=(9, 5)).astype(np.float64)
    ref2 = a2 @ b2

    a3 = rng.uniform(-1.0, 1.0, size=(2, 5, 7)).astype(np.float64)
    b3 = rng.uniform(-1.0, 1.0, size=(2, 7, 4)).astype(np.float64)
    ref3 = np.matmul(a3, b3)

    # Explicit backend="metal" must fail clearly when Metal is unavailable
    with pytest.raises(RuntimeError, match="Metal GPU is not available"):
        mlx_ext.matmul(
            mock_mx.array(a2, dtype=mock_mx.float64),
            mock_mx.array(b2, dtype=mock_mx.float64),
            backend="metal",
        )

    candidates = ["auto", "cpu_neon"]
    if bool(clib.ozaki_cpu_openblas_available()):
        candidates.append("openblas")
    if bool(clib.ozaki_cpu_accelerate_available()):
        candidates.append("accelerate")

    called_syms: list[str] = []
    orig_bind = mlx_ext._bind_cpu_dgemm_fn

    def _spy_bind(lib_obj, sym_name: str):
        called_syms.append(sym_name)
        return orig_bind(lib_obj, sym_name)

    monkeypatch.setattr(mlx_ext, "_bind_cpu_dgemm_fn", _spy_bind)

    for be in candidates:
        c2 = mlx_ext.matmul(
            mock_mx.array(a2, dtype=mock_mx.float64),
            mock_mx.array(b2, dtype=mock_mx.float64),
            backend=be,
        )
        np.testing.assert_allclose(np.asarray(c2), ref2, rtol=1e-13, atol=1e-13)

        c3 = mlx_ext.matmul(
            mock_mx.array(a3, dtype=mock_mx.float64),
            mock_mx.array(b3, dtype=mock_mx.float64),
            backend=be,
        )
        np.testing.assert_allclose(np.asarray(c3), ref3, rtol=1e-13, atol=1e-13)

    assert "ozaki_cpu_neon_dgemm" in called_syms
    if "openblas" in candidates:
        assert "ozaki_cpu_openblas_dgemm" in called_syms
    if "accelerate" in candidates:
        assert "ozaki_cpu_accelerate_dgemm" in called_syms

    # Zero-dimension edge case (K=0) in headless mode
    c_k0 = mlx_ext.matmul(
        mock_mx.array(np.zeros((3, 0), dtype=np.float64), dtype=mock_mx.float64),
        mock_mx.array(np.zeros((0, 4), dtype=np.float64), dtype=mock_mx.float64),
        backend="auto",
    )
    np.testing.assert_array_equal(np.asarray(c_k0), np.zeros((3, 4), dtype=np.float64))


@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_fallback_tracer_grad_preserves_graph_with_pure_mlx_cpu_matmul(
    monkeypatch, transpose_a: bool, transpose_b: bool
) -> None:
    """When MLX passes tracer arrays inside mx.grad, fallback uses pure-MLX CPU matmul cleanly."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()

    # Build a tracer-aware mock MLX where tracer arrays reject np.asarray() just like real MLX.
    class _TracerArray(_MockArray):
        def __init__(self, data, dtype=None, *, _vjp_node=None, _is_tracer: bool = False):
            super().__init__(data, dtype, _vjp_node=_vjp_node)
            self._is_tracer = _is_tracer

        def __array__(self, dtype=None, copy=None):
            if self._is_tracer:
                raise ValueError("[eval] Attempting to eval an array without a primitive.")
            return super().__array__(dtype=dtype, copy=copy)

    traced_matmul_calls: list[dict[str, object]] = []

    def _mock_swapaxes(arr, ax1, ax2, *, stream=None):
        assert stream == mock_mx.cpu
        return _TracerArray(
            np.swapaxes(arr._data, ax1, ax2),
            arr.dtype,
            _is_tracer=getattr(arr, "_is_tracer", False),
        )

    def _mock_matmul(lhs, rhs, *, stream=None):
        traced_matmul_calls.append({"stream": stream, "lhs_tracer": getattr(lhs, "_is_tracer", False)})
        out_np = np.matmul(lhs._data, rhs._data)
        return _TracerArray(
            out_np,
            mock_mx.float64,
            _is_tracer=bool(getattr(lhs, "_is_tracer", False) or getattr(rhs, "_is_tracer", False)),
        )

    def _mock_view(arr, dtype, *, stream=None):
        assert stream == mock_mx.cpu
        return _TracerArray(
            np.ascontiguousarray(arr._data).view(dtype.np_dtype),
            dtype,
            _is_tracer=getattr(arr, "_is_tracer", False),
        )

    def _mock_reshape(arr, shape, *, stream=None):
        assert stream == mock_mx.cpu
        return _TracerArray(
            arr._data.reshape(shape),
            arr.dtype,
            _is_tracer=getattr(arr, "_is_tracer", False),
        )

    def _tracer_grad(fn, argnums=0):
        def _grad_fn(*args):
            traced_args = tuple(
                _TracerArray(a._data, a.dtype, _is_tracer=True) for a in args
            )
            out = fn(*traced_args)
            assert getattr(out, "_is_tracer", False) is True, (
                "Traced forward output lost tracer connection!"
            )
            assert out._vjp_node is not None
            vjp_fn, primals, fwd_out = out._vjp_node
            if fwd_out.dtype == mock_mx.uint32 and fwd_out.ndim >= 1 and fwd_out.shape[-1] == 2:
                ones_f64 = np.ones(fwd_out.shape[:-1], dtype=np.float64)
                cot = _TracerArray(
                    ones_f64.view(np.uint32).reshape(*ones_f64.shape, 2),
                    mock_mx.uint32,
                    _is_tracer=True,
                )
            else:
                cot = _TracerArray(np.ones(fwd_out.shape, dtype=np.float64), mock_mx.float64, _is_tracer=True)
            grads = vjp_fn(primals, cot, fwd_out)
            # Materialize tracer results (simulating mx.eval after tracing finishes)
            unwrapped = tuple(_MockArray(g._data, g.dtype) for g in grads)
            if isinstance(argnums, int):
                return unwrapped[argnums]
            return tuple(unwrapped[i] for i in argnums)

        return _grad_fn

    mock_mx.array = _TracerArray
    mock_mx.swapaxes = _mock_swapaxes
    mock_mx.matmul = _mock_matmul
    mock_mx.view = _mock_view
    mock_mx.reshape = _mock_reshape
    mock_mx.grad = _tracer_grad

    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setenv("OZAKI_QUIET", "1")

    rng = np.random.default_rng(900 + 2 * int(transpose_a) + int(transpose_b))
    M, K, N = 6, 8, 5
    a_np = rng.uniform(-1.0, 1.0, size=(K, M) if transpose_a else (M, K)).astype(np.float64)
    b_np = rng.uniform(-1.0, 1.0, size=(N, K) if transpose_b else (K, N)).astype(np.float64)
    op_a = a_np.T if transpose_a else a_np
    op_b = b_np.T if transpose_b else b_np
    dc = np.ones((M, N), dtype=np.float64)
    da_ref = (op_b @ dc.T) if transpose_a else (dc @ op_b.T)
    db_ref = (dc.T @ op_a) if transpose_b else (op_a.T @ dc)

    # float64 traced grad
    a_mx = _TracerArray(a_np, mock_mx.float64)
    b_mx = _TracerArray(b_np, mock_mx.float64)
    ga, gb = mock_mx.grad(
        lambda x, y: mlx_ext.matmul(
            x, y, s=16, transpose_a=transpose_a, transpose_b=transpose_b, backend="auto"
        ),
        argnums=(0, 1),
    )(a_mx, b_mx)
    assert len(traced_matmul_calls) == 3  # 1 fwd + 2 bwd
    assert all(c["stream"] == mock_mx.cpu for c in traced_matmul_calls)
    np.testing.assert_allclose(np.asarray(ga), da_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gb), db_ref, rtol=1e-13, atol=1e-13)

    # uint32[..., 2] traced grad
    traced_matmul_calls.clear()
    a_u32 = _TracerArray(mlx_ext.pack_fp64_as_u32pair(a_np), mock_mx.uint32)
    b_u32 = _TracerArray(mlx_ext.pack_fp64_as_u32pair(b_np), mock_mx.uint32)
    ga_u, gb_u = mock_mx.grad(
        lambda x, y: mlx_ext.matmul(
            x, y, s=16, transpose_a=transpose_a, transpose_b=transpose_b, backend="auto"
        ),
        argnums=(0, 1),
    )(a_u32, b_u32)
    assert len(traced_matmul_calls) == 3
    np.testing.assert_allclose(
        mlx_ext.unpack_u32pair_as_fp64(np.asarray(ga_u)), da_ref, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        mlx_ext.unpack_u32pair_as_fp64(np.asarray(gb_u)), db_ref, rtol=1e-13, atol=1e-13
    )


def test_fallback_tracer_without_mx_matmul_raises_actionable_error(monkeypatch) -> None:
    """If a tracer hits fallback without mx.matmul available, raise actionable RuntimeError."""
    mock_mx = _build_mock_mlx()
    mlx_ext._reset_native_cache_for_tests()

    class _OnlyTracer(_MockArray):
        _is_tracer = True

        def __array__(self, dtype=None, copy=None):
            raise ValueError("[eval] Attempting to eval an array without a primitive.")

    mock_mx.array = _OnlyTracer
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: mock_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    monkeypatch.setenv("OZAKI_QUIET", "1")

    a = _OnlyTracer(np.eye(3, dtype=np.float64), mock_mx.float64)
    b = _OnlyTracer(np.eye(3, dtype=np.float64), mock_mx.float64)
    with pytest.raises(RuntimeError, match=r'pip install "metal-ozaki-fp64\[mlx\]"'):
        mlx_ext.matmul(a, b)


# ---------------------------------------------------------------------------
# 4. Native C++/ObjC++ Compile, Linkage, and Live MTLBuffer GPU Harness Test
# ---------------------------------------------------------------------------


_MOCK_MLX_HEADERS: dict[str, str] = {
    "mlx/stream.h": r"""
#pragma once
#include <variant>

namespace mlx::core {
struct Device {
  enum class DeviceType { cpu, gpu };
  static constexpr DeviceType cpu = DeviceType::cpu;
  static constexpr DeviceType gpu = DeviceType::gpu;
  DeviceType type = DeviceType::gpu;
  int index = 0;
  Device() = default;
  Device(DeviceType t, int idx = 0) : type(t), index(idx) {}
};

struct Stream {
  int index = 0;
  Device device = Device(Device::gpu, 0);
  Stream() = default;
  Stream(int idx, Device dev) : index(idx), device(dev) {}
};

using StreamOrDevice = std::variant<std::monostate, Stream, Device, Device::DeviceType>;

inline Stream to_stream(StreamOrDevice s) {
  if (auto* st = std::get_if<Stream>(&s)) return *st;
  if (auto* dev = std::get_if<Device>(&s)) return Stream(0, *dev);
  if (auto* dt = std::get_if<Device::DeviceType>(&s)) return Stream(0, Device(*dt, 0));
  return Stream(0, Device(Device::gpu, 0));
}
}  // namespace mlx::core
""",
    "mlx/allocator.h": r"""
#pragma once
#include <cstddef>

namespace mlx::core::allocator {
struct Buffer {
  void* mtl_buf = nullptr;
  void* host_ptr = nullptr;
  void (*deleter)(void*) = nullptr;
  void* ptr() const { return mtl_buf; }
  void* raw_ptr() const { return host_ptr; }
};

Buffer malloc(size_t size);
void free(Buffer buf);
}  // namespace mlx::core::allocator
""",
    "mlx/array.h": r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "mlx/allocator.h"

namespace mlx::core {

class Primitive;

using Shape = std::vector<int>;
using Strides = std::vector<int64_t>;

struct Dtype {
  enum class Val { float64, uint32, float32 };
  Val val;
  size_t size;
  constexpr bool operator==(const Dtype& o) const { return val == o.val; }
  constexpr bool operator!=(const Dtype& o) const { return val != o.val; }
};

inline constexpr Dtype float64{Dtype::Val::float64, 8};
inline constexpr Dtype uint32{Dtype::Val::uint32, 4};
inline constexpr Dtype float32{Dtype::Val::float32, 4};

struct ArrayImpl;

class array {
 public:
  inline array(
      Shape shape,
      Dtype dtype,
      std::shared_ptr<Primitive> prim,
      std::vector<array> inputs);

  inline array(
      Shape shape,
      Dtype dtype,
      allocator::Buffer buf,
      size_t byte_offset = 0,
      Strides custom_strides = {},
      bool owns = true,
      size_t storage_elems = 0);

  inline const Shape& shape() const;
  inline const Strides& strides() const;
  inline size_t ndim() const;
  inline Dtype dtype() const;
  inline size_t itemsize() const;
  inline size_t offset() const;
  inline size_t data_size() const;
  inline const allocator::Buffer& buffer() const;
  inline std::shared_ptr<Primitive> primitive_ptr() const;
  inline const std::vector<array>& inputs() const;

  inline size_t size() const;
  inline size_t nbytes() const;
  inline void set_data(allocator::Buffer buf);

  template <typename T>
  T* data();
  template <typename T>
  const T* data() const;

 private:
  inline void compute_row_strides();
  std::shared_ptr<ArrayImpl> impl_;
};

struct ArrayImpl {
  Shape shape;
  Strides strides;
  Dtype dtype = float64;
  std::shared_ptr<Primitive> primitive;
  std::vector<array> inputs;
  allocator::Buffer buf;
  size_t byte_offset = 0;
  size_t data_size = 0;
  bool owns_buf = false;

  ArrayImpl() = default;
  ArrayImpl(const ArrayImpl&) = delete;
  ArrayImpl& operator=(const ArrayImpl&) = delete;

  ~ArrayImpl() {
    if (owns_buf && buf.deleter) {
      buf.deleter(buf.mtl_buf ? buf.mtl_buf : buf.host_ptr);
    }
  }
};

inline array::array(
    Shape shape,
    Dtype dtype,
    std::shared_ptr<Primitive> prim,
    std::vector<array> inputs)
    : impl_(std::make_shared<ArrayImpl>()) {
  impl_->shape = std::move(shape);
  impl_->dtype = dtype;
  impl_->primitive = std::move(prim);
  impl_->inputs = std::move(inputs);
  compute_row_strides();
}

inline array::array(
    Shape shape,
    Dtype dtype,
    allocator::Buffer buf,
    size_t byte_offset,
    Strides custom_strides,
    bool owns,
    size_t storage_elems)
    : impl_(std::make_shared<ArrayImpl>()) {
  impl_->shape = std::move(shape);
  impl_->strides = std::move(custom_strides);
  impl_->dtype = dtype;
  impl_->buf = buf;
  impl_->byte_offset = byte_offset;
  impl_->owns_buf = owns;
  if (impl_->strides.empty()) {
    compute_row_strides();
  }
  impl_->data_size = storage_elems > 0 ? storage_elems : size();
}

inline const Shape& array::shape() const { return impl_->shape; }
inline const Strides& array::strides() const { return impl_->strides; }
inline size_t array::ndim() const { return impl_->shape.size(); }
inline Dtype array::dtype() const { return impl_->dtype; }
inline size_t array::itemsize() const { return impl_->dtype.size; }
inline size_t array::offset() const { return impl_->byte_offset; }
inline size_t array::data_size() const { return impl_->data_size; }
inline const allocator::Buffer& array::buffer() const { return impl_->buf; }
inline std::shared_ptr<Primitive> array::primitive_ptr() const { return impl_->primitive; }
inline const std::vector<array>& array::inputs() const { return impl_->inputs; }

inline size_t array::size() const {
  size_t n = 1;
  for (int d : impl_->shape) n *= static_cast<size_t>(d);
  return n;
}
inline size_t array::nbytes() const { return size() * itemsize(); }

inline void array::set_data(allocator::Buffer buf) {
  if (impl_->owns_buf && impl_->buf.deleter) {
    impl_->buf.deleter(impl_->buf.mtl_buf ? impl_->buf.mtl_buf : impl_->buf.host_ptr);
  }
  impl_->buf = buf;
  impl_->byte_offset = 0;
  impl_->data_size = size();
  impl_->owns_buf = true;
  compute_row_strides();
}

template <typename T>
inline T* array::data() {
  if (!impl_->buf.raw_ptr()) return nullptr;
  return reinterpret_cast<T*>(static_cast<uint8_t*>(impl_->buf.raw_ptr()) + impl_->byte_offset);
}

template <typename T>
inline const T* array::data() const {
  if (!impl_->buf.raw_ptr()) return nullptr;
  return reinterpret_cast<const T*>(static_cast<const uint8_t*>(impl_->buf.raw_ptr()) + impl_->byte_offset);
}

inline void array::compute_row_strides() {
  impl_->strides.assign(impl_->shape.size(), 1);
  int64_t acc = 1;
  for (int i = static_cast<int>(impl_->shape.size()) - 1; i >= 0; --i) {
    impl_->strides[static_cast<size_t>(i)] = acc;
    acc *= static_cast<int64_t>(impl_->shape[static_cast<size_t>(i)]);
  }
}

}  // namespace mlx::core
""",
    "mlx/primitives.h": r"""
#pragma once
#include <ostream>
#include <vector>
#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core {

// Matches upstream ml-explore/mlx >= 0.24 Primitive virtual interface.
class Primitive {
 public:
  explicit Primitive(Stream s) : stream_(s) {}
  virtual ~Primitive() = default;
  Stream stream() const { return stream_; }

  virtual void eval_cpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) = 0;
  virtual void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) = 0;
  virtual std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) = 0;
  virtual std::vector<Shape> output_shapes(const std::vector<array>& inputs) = 0;
  virtual bool is_equivalent(const Primitive& other) const = 0;
  virtual const char* name() const = 0;

 private:
  Stream stream_;
};

}  // namespace mlx::core
""",
    "mlx/utils.h": r"""
#pragma once
#include "mlx/stream.h"
""",
    "mlx/backend/metal/device.h": r"""
#pragma once
#include "mlx/stream.h"

namespace mlx::core::metal {

// Matches upstream ml-explore/mlx metal::Device command buffer lifecycle API.
struct MockMetalDevice {
  int end_encoding_calls = 0;
  int commit_calls = 0;
  void* raw_mtl_dev = nullptr;
  void* raw_mtl_queue = nullptr;
  void* raw_mtl_cb = nullptr;
  void* last_committed_cb = nullptr;

  void* mtl_device() { return raw_mtl_dev; }
  void end_encoding(int) { ++end_encoding_calls; }
  void* get_command_buffer(int) { return raw_mtl_cb; }
  void* new_command_buffer(int);
  void commit_command_buffer(int);
};

MockMetalDevice& device(Device);

}  // namespace mlx::core::metal
""",
    "mlx/backend/cpu/encoder.h": r"""
#pragma once
#include <utility>
#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::cpu {

struct MockCpuEncoder {
  int dispatch_calls = 0;
  void set_input_array(const array&) {}
  void set_output_array(const array&) {}
  template <typename Fn>
  void dispatch(Fn&& fn) {
    ++dispatch_calls;
    fn();
  }
};

MockCpuEncoder& get_command_encoder(Stream);

}  // namespace mlx::core::cpu
""",
    "nanobind/nanobind.h": r"""
#pragma once
#include <string>
#include <tuple>
#include <utility>

namespace nanobind {
struct none_t {};
inline none_t none() { return {}; }

struct arg {
  const char* name;
  explicit arg(const char* n) : name(n) {}
  template <typename T>
  arg& operator=(T&&) { return *this; }
};

namespace literals {
inline arg operator""_a(const char* n, size_t) { return arg(n); }
}

struct dict_entry {
  template <typename T>
  dict_entry& operator=(T&&) { return *this; }
};

struct dict {
  dict_entry operator[](const char*) { return {}; }
};

template <typename... Args>
std::tuple<Args...> make_tuple(Args&&... args) {
  return std::make_tuple(std::forward<Args>(args)...);
}

struct module_ {
  std::string doc_str;
  std::string& doc() { return doc_str; }
  template <typename Fn, typename... Extra>
  module_& def(const char*, Fn&&, Extra&&...) {
    return *this;
  }
};

#define NB_MODULE(name, var) void _nb_init_##name(nanobind::module_& var)
}  // namespace nanobind
""",
    "nanobind/stl/optional.h": "#pragma once\n#include <optional>\n",
    "nanobind/stl/string.h": "#pragma once\n#include <string>\n",
    "nanobind/stl/variant.h": "#pragma once\n#include <variant>\n",
}


_HARNESS_DRIVER_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/metal/device.h"
#include "ozaki_mlx_primitive.h"

namespace mx = mlx::core;

namespace mlx::core::allocator {
static void release_mtl_buf(void* raw) {
  if (raw) {
    id<MTLBuffer> buf = (id<MTLBuffer>)CFBridgingRelease(raw);
    (void)buf;
  }
}

static void release_host_buf(void* raw) {
  std::free(raw);
}

Buffer malloc(size_t size) {
  @autoreleasepool {
    const size_t alloc_bytes = (size > 0 ? size : 8);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev != nil) {
      id<MTLBuffer> buf = [dev newBufferWithLength:alloc_bytes
                                           options:MTLResourceStorageModeShared];
      void* retained = (void*)CFBridgingRetain(buf);
      return Buffer{retained, buf.contents, &release_mtl_buf};
    }
    void* host = std::malloc(alloc_bytes);
    return Buffer{nullptr, host, &release_host_buf};
  }
}

void free(Buffer buf) {
  if (buf.deleter) {
    buf.deleter(buf.mtl_buf ? buf.mtl_buf : buf.host_ptr);
  }
}
}  // namespace mlx::core::allocator

namespace mlx::core::metal {
void* MockMetalDevice::new_command_buffer(int) {
  @autoreleasepool {
    if (!raw_mtl_queue) return nullptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)raw_mtl_queue;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (raw_mtl_cb) {
      CFRelease(raw_mtl_cb);
    }
    raw_mtl_cb = (void*)CFBridgingRetain(cb);
    return raw_mtl_cb;
  }
}

void MockMetalDevice::commit_command_buffer(int) {
  @autoreleasepool {
    ++commit_calls;
    if (raw_mtl_cb) {
      id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)CFBridgingRelease(raw_mtl_cb);
      raw_mtl_cb = nullptr;
      [cb commit];
      if (last_committed_cb) {
        CFRelease(last_committed_cb);
      }
      last_committed_cb = (void*)CFBridgingRetain(cb);
    }
  }
}

MockMetalDevice& device(Device) {
  static MockMetalDevice* d = new MockMetalDevice();
  if (!d->raw_mtl_dev) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev != nil) {
      d->raw_mtl_dev = (void*)CFBridgingRetain(dev);
      id<MTLCommandQueue> q = [dev newCommandQueue];
      d->raw_mtl_queue = (void*)CFBridgingRetain(q);
    }
  }
  return *d;
}
}  // namespace mlx::core::metal

namespace mlx::core::cpu {
MockCpuEncoder& get_command_encoder(Stream) {
  static MockCpuEncoder enc;
  return enc;
}
}  // namespace mlx::core::cpu

static mx::array eval_node(mx::array node, bool gpu) {
  auto prim = node.primitive_ptr();
  if (!prim) return node;
  std::vector<mx::array> eval_inputs;
  eval_inputs.reserve(node.inputs().size());
  for (const auto& inp : node.inputs()) {
    eval_inputs.push_back(eval_node(inp, gpu));
  }
  std::vector<mx::array> outs = {node};
  if (gpu) {
    prim->eval_gpu(eval_inputs, outs);
  } else {
    prim->eval_cpu(eval_inputs, outs);
  }
  return outs[0];
}

static mx::array make_f64_array(
    const mx::Shape& shape,
    const std::vector<double>& vals,
    size_t extra_head_bytes = 0,
    mx::Strides custom_strides = {}) {
  const size_t data_bytes = vals.size() * sizeof(double);
  auto buf = mx::allocator::malloc(extra_head_bytes + data_bytes);
  if (data_bytes > 0) {
    std::memcpy(static_cast<uint8_t*>(buf.raw_ptr()) + extra_head_bytes, vals.data(), data_bytes);
  }
  return mx::array(shape, mx::float64, buf, extra_head_bytes, std::move(custom_strides), true);
}

static mx::array make_u32pair_array(const mx::Shape& f64_shape, const std::vector<double>& vals) {
  mx::Shape u32_shape = f64_shape;
  u32_shape.push_back(2);
  const size_t data_bytes = vals.size() * sizeof(double);
  auto buf = mx::allocator::malloc(data_bytes);
  if (data_bytes > 0) {
    std::memcpy(buf.raw_ptr(), vals.data(), data_bytes);
  }
  return mx::array(u32_shape, mx::uint32, buf, 0, {}, true);
}

static std::vector<double> ref_matmul(
    int B, int M, int N, int K,
    const std::vector<double>& A, bool ta,
    const std::vector<double>& Bmat, bool tb) {
  std::vector<double> C(static_cast<size_t>(B) * M * N, 0.0);
  for (int b = 0; b < B; ++b) {
    const double* ap = A.data() + static_cast<size_t>(b) * M * K;
    const double* bp = Bmat.data() + static_cast<size_t>(b) * K * N;
    double* cp = C.data() + static_cast<size_t>(b) * M * N;
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          const double av = ta ? ap[k * M + i] : ap[i * K + k];
          const double bv = tb ? bp[j * K + k] : bp[k * N + j];
          acc += av * bv;
        }
        cp[i * N + j] = acc;
      }
    }
  }
  return C;
}

static double max_rel_err(const double* got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = got[i] - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

int main() {
  using namespace ozaki::mlx_ext;

  // 1. backend_info
  const BackendInfo info = get_backend_info();
  const bool run_gpu = info.metal_available;

  // 2. 2D float64 all 4 transpose combos + VJP + is_equivalent + print + output_shapes
  const int M = 17, K = 19, N = 13;
  std::vector<double> a_raw(M * K), b_raw(K * N);
  for (size_t i = 0; i < a_raw.size(); ++i) a_raw[i] = std::sin(0.13 * (double)(i + 1));
  for (size_t i = 0; i < b_raw.size(); ++i) b_raw[i] = std::cos(0.17 * (double)(i + 1));

  for (int ta_i = 0; ta_i < 2; ++ta_i) {
    for (int tb_i = 0; tb_i < 2; ++tb_i) {
      const bool ta = (ta_i != 0);
      const bool tb = (tb_i != 0);
      mx::Shape ash = ta ? mx::Shape{K, M} : mx::Shape{M, K};
      mx::Shape bsh = tb ? mx::Shape{N, K} : mx::Shape{K, N};
      mx::array a = make_f64_array(ash, a_raw, /*extra_head_bytes=*/64);
      mx::array b = make_f64_array(bsh, b_raw, /*extra_head_bytes=*/128);

      mx::array c_cpu = eval_node(
          fp64_matmul(a, b, 16, 0, ta, tb, mx::Device::cpu), false);
      const auto c_ref = ref_matmul(1, M, N, K, a_raw, ta, b_raw, tb);
      const double err_cpu = max_rel_err(c_cpu.data<double>(), c_ref);
      if (err_cpu > 1e-14) {
        std::cerr << "FAIL 2D CPU ta=" << ta << " tb=" << tb << " err_cpu=" << err_cpu << "\n";
        return 2;
      }

      mx::array c_active = c_cpu;
      if (run_gpu) {
        c_active = eval_node(fp64_matmul(a, b, 16, 0, ta, tb, mx::Device::gpu), true);
        const double err_gpu = max_rel_err(c_active.data<double>(), c_ref);
        if (err_gpu > 1e-14) {
          std::cerr << "FAIL 2D GPU ta=" << ta << " tb=" << tb << " err_gpu=" << err_gpu << "\n";
          return 2;
        }
      }

      // Check output_shapes, print, is_equivalent
      auto prim = c_active.primitive_ptr();
      auto shapes = prim->output_shapes({a, b});
      if (shapes.size() != 1 || shapes[0] != (mx::Shape{M, N})) {
        std::cerr << "FAIL output_shapes\n";
        return 3;
      }
      std::ostringstream oss;
      static_cast<ozaki::mlx_ext::OzakiFP64Matmul*>(prim.get())->print(oss);
      if (oss.str().find("OzakiFP64Matmul") == std::string::npos) {
        std::cerr << "FAIL print: " << oss.str() << "\n";
        return 4;
      }
      const mx::Stream eq_stream = run_gpu
          ? mx::Stream(0, mx::Device::gpu)
          : mx::Stream(0, mx::Device::cpu);
      OzakiFP64Matmul same_p(eq_stream, 16, 0, ta, tb);
      OzakiFP64Matmul diff_p(eq_stream, 14, 0, ta, tb);
      if (!prim->is_equivalent(same_p) || prim->is_equivalent(diff_p)) {
        std::cerr << "FAIL is_equivalent\n";
        return 5;
      }

      // Check VJP for argnums = {1, 0}
      std::vector<double> dc_vals(M * N);
      for (size_t i = 0; i < dc_vals.size(); ++i) dc_vals[i] = std::sin(0.29 * (double)(i + 1));
      mx::array dc = make_f64_array({M, N}, dc_vals);
      auto grads = prim->vjp({a, b}, {dc}, {1, 0}, {c_active});
      if (grads.size() != 2) {
        std::cerr << "FAIL vjp count\n";
        return 6;
      }
      mx::array gb = eval_node(grads[0], run_gpu);
      mx::array ga = eval_node(grads[1], run_gpu);

      const auto da_ref = ta
          ? ref_matmul(1, K, M, N, b_raw, tb, dc_vals, true)
          : ref_matmul(1, M, K, N, dc_vals, false, b_raw, !tb);
      const auto db_ref = tb
          ? ref_matmul(1, N, K, M, dc_vals, true, a_raw, ta)
          : ref_matmul(1, K, N, M, a_raw, !ta, dc_vals, false);
      if (max_rel_err(ga.data<double>(), da_ref) > 1e-14 ||
          max_rel_err(gb.data<double>(), db_ref) > 1e-14) {
        std::cerr << "FAIL VJP ta=" << ta << " tb=" << tb << "\n";
        return 7;
      }
    }
  }

  // 3. 3D batched float64 AND uint32[..., 2] raw IEEE-754 bit-view (CPU + GPU)
  const int B = 3, BM = 9, BK = 11, BN = 7;
  std::vector<double> a3(B * BM * BK), b3(B * BK * BN);
  for (size_t i = 0; i < a3.size(); ++i) a3[i] = std::sin(0.11 * (double)(i + 3));
  for (size_t i = 0; i < b3.size(); ++i) b3[i] = std::cos(0.19 * (double)(i + 5));
  const auto c3_ref = ref_matmul(B, BM, BN, BK, a3, false, b3, false);

  mx::array a3_f64 = make_f64_array({B, BM, BK}, a3);
  mx::array b3_f64 = make_f64_array({B, BK, BN}, b3);
  mx::array a3_u32 = make_u32pair_array({B, BM, BK}, a3);
  mx::array b3_u32 = make_u32pair_array({B, BK, BN}, b3);
  mx::array c3_u32_cpu = eval_node(fp64_matmul(a3_u32, b3_u32, 16, 0, false, false, mx::Device::cpu), false);
  if (c3_u32_cpu.shape() != (mx::Shape{B, BM, BN, 2}) ||
      max_rel_err(reinterpret_cast<const double*>(c3_u32_cpu.data<uint32_t>()), c3_ref) > 1e-14) {
    std::cerr << "FAIL 3D uint32[..., 2] CPU bit-view\n";
    return 9;
  }

  if (run_gpu) {
    mx::array c3_f64_gpu = eval_node(fp64_matmul(a3_f64, b3_f64, 16, 0, false, false, mx::Device::gpu), true);
    if (max_rel_err(c3_f64_gpu.data<double>(), c3_ref) > 1e-14) {
      std::cerr << "FAIL 3D float64 GPU\n";
      return 8;
    }

    mx::array c3_u32_gpu = eval_node(fp64_matmul(a3_u32, b3_u32, 16, 0, false, false, mx::Device::gpu), true);
    if (c3_u32_gpu.shape() != (mx::Shape{B, BM, BN, 2}) ||
        std::memcmp(c3_u32_gpu.data<uint32_t>(), c3_f64_gpu.data<double>(), c3_ref.size() * sizeof(double)) != 0) {
      std::cerr << "FAIL 3D uint32[..., 2] GPU bit-view\n";
      return 9;
    }

    // 4. Transposed-stride view (ColMajor zero-copy) and non-BLAS strided view (fallback pack)
    mx::array a_colview = make_f64_array({K, M}, a_raw, 0, {1, K});
    mx::array b_plain = make_f64_array({K, N}, b_raw);
    mx::array c_colview = eval_node(fp64_matmul(a_colview, b_plain, 16, 0, true, false, mx::Device::gpu), true);
    if (max_rel_err(c_colview.data<double>(), ref_matmul(1, M, N, K, a_raw, false, b_raw, false)) > 1e-14) {
      std::cerr << "FAIL ColMajor strided view\n";
      return 10;
    }

    std::vector<double> big(64), sub_a(16), sub_b(16);
    for (int i = 0; i < 64; ++i) big[i] = 0.25 * (double)(i - 30);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        sub_a[i * 4 + j] = big[(2 * i) * 8 + (2 * j)];
    for (int i = 0; i < 16; ++i) sub_b[i] = std::sin((double)(i + 1));
    mx::array a_nonblas = make_f64_array({4, 4}, big, 0, {16, 2});
    mx::array b_4 = make_f64_array({4, 4}, sub_b);
    mx::array c_nonblas = eval_node(fp64_matmul(a_nonblas, b_4, 16, 0, false, false, mx::Device::gpu), true);
    if (max_rel_err(c_nonblas.data<double>(), ref_matmul(1, 4, 4, 4, sub_a, false, sub_b, false)) > 1e-14) {
      std::cerr << "FAIL non-BLAS strided staging\n";
      return 11;
    }

    // Also test non-BLAS strided input on CPU path (pre-allocated scratch before dispatch)
    mx::array c_nonblas_cpu = eval_node(fp64_matmul(a_nonblas, b_4, 16, 0, false, false, mx::Device::cpu), false);
    if (max_rel_err(c_nonblas_cpu.data<double>(), ref_matmul(1, 4, 4, 4, sub_a, false, sub_b, false)) > 1e-14) {
      std::cerr << "FAIL non-BLAS strided CPU staging\n";
      return 16;
    }

    // Host-only (non-Metal) input buffer on GPU path falls back to shared staging cleanly
    void* host_mem = std::malloc(16 * sizeof(double));
    std::memcpy(host_mem, sub_a.data(), 16 * sizeof(double));
    mx::allocator::Buffer host_buf{nullptr, host_mem, [](void* p) { std::free(p); }};
    mx::array a_host_only({4, 4}, mx::float64, host_buf, 0, {}, true, 16);
    mx::array c_host_fallback = eval_node(
        fp64_matmul(a_host_only, b_4, 16, 0, false, false, mx::Device::gpu), true);
    if (max_rel_err(c_host_fallback.data<double>(), ref_matmul(1, 4, 4, 4, sub_a, false, sub_b, false)) > 1e-14) {
      std::cerr << "FAIL host-only input staging fallback on eval_gpu\n";
      return 17;
    }

    // 5. NaN propagation on GPU stream via automatic CPU fallback + K=0 zero fill
    std::vector<double> a_nan = sub_a;
    a_nan[5] = std::numeric_limits<double>::quiet_NaN();
    mx::array c_nan = eval_node(
        fp64_matmul(make_f64_array({4, 4}, a_nan), b_4, 16, 0, false, false, mx::Device::gpu), true);
    if (!std::isnan(c_nan.data<double>()[4])) {
      std::cerr << "FAIL NaN propagation\n";
      return 12;
    }

    mx::array c_k0 = eval_node(
        fp64_matmul(make_f64_array({3, 0}, {}), make_f64_array({0, 5}, {}), 16, 0, false, false, mx::Device::gpu),
        true);
    for (int i = 0; i < 15; ++i) {
      if (c_k0.data<double>()[i] != 0.0) {
        std::cerr << "FAIL K=0 zero fill\n";
        return 13;
      }
    }

    // Verify blocking Metal command-buffer sync completed (not async commit!)
    auto& mdev = mx::metal::device(mx::Device::gpu);
    if (mdev.end_encoding_calls <= 0 || mdev.commit_calls <= 0 || mdev.last_committed_cb == nullptr) {
      std::cerr << "FAIL Metal stream sync hook not invoked\n";
      return 14;
    }
    id<MTLCommandBuffer> last_cb = (__bridge id<MTLCommandBuffer>)mdev.last_committed_cb;
    if (last_cb.status != MTLCommandBufferStatusCompleted) {
      std::cerr << "FAIL Metal command buffer did not waitUntilCompleted (status="
                << static_cast<int>(last_cb.status) << ")\n";
      return 18;
    }

    // Verify outputs.size() != 1 throws std::invalid_argument on both eval_cpu and eval_gpu
    OzakiFP64Matmul check_p(mx::Stream(0, mx::Device::gpu), 16, 0, false, false);
    std::vector<mx::array> empty_outs;
    bool threw_cpu = false;
    bool threw_gpu = false;
    try {
      check_p.eval_cpu({b_4, b_4}, empty_outs);
    } catch (const std::invalid_argument&) {
      threw_cpu = true;
    }
    try {
      check_p.eval_gpu({b_4, b_4}, empty_outs);
    } catch (const std::invalid_argument&) {
      threw_gpu = true;
    }
    if (!threw_cpu || !threw_gpu) {
      std::cerr << "FAIL outputs.size()!=1 validation\n";
      return 19;
    }
  }

  if (mx::cpu::get_command_encoder(mx::Stream(0, mx::Device::cpu)).dispatch_calls <= 0) {
    std::cerr << "FAIL CPU encoder dispatch hook not invoked\n";
    return 15;
  }

  std::cout << "OZAKI_MLX_HARNESS_OK gpu=" << (run_gpu ? "1" : "0")
            << " device=" << (info.device_name.empty() ? "none" : info.device_name) << "\n";
  return 0;
}
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal + clang++ required")
def test_cpp_objcxx_compile_and_live_mtlbuffer_harness(tmp_path: Path) -> None:
    """Compile production .mm/.cpp with -Wall -Wextra -Werror and run live MTLBuffer GPU tests."""
    lib_metal = _build_dir() / "libmetal_ozaki.dylib"
    lib_core = _build_dir() / "libmetal_ozaki_core.dylib"
    if not lib_metal.is_file() or not lib_core.is_file():
        pytest.fail(f"Missing {lib_metal} or {lib_core}; run `make build-phase2` or set OZAKI_BUILD_DIR.")

    inc_dir = tmp_path / "mock_inc"
    for rel, content in _MOCK_MLX_HEADERS.items():
        dst = inc_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    prim_obj = tmp_path / "ozaki_mlx_primitive.o"
    bind_obj = tmp_path / "ozaki_mlx_bindings.o"
    drv_mm = tmp_path / "driver.mm"
    drv_mm.write_text(_HARNESS_DRIVER_MM, encoding="utf-8")
    drv_bin = tmp_path / "test_ozaki_mlx_harness"

    common_flags = [
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I", str(inc_dir),
        "-I", str(_EXT_DIR),
        "-I", str(_REPO_ROOT / "csrc" / "include"),
    ]

    # 1. Compile production ozaki_mlx_primitive.mm with ARC + -Werror
    res_prim = subprocess.run(
        ["clang++", *common_flags, "-fobjc-arc", "-c", str(_EXT_DIR / "ozaki_mlx_primitive.mm"), "-o", str(prim_obj)],
        capture_output=True, text=True, check=False,
    )
    assert res_prim.returncode == 0, f"ozaki_mlx_primitive.mm compile failed:\n{res_prim.stderr}"

    # 2. Compile production ozaki_mlx_bindings.cpp with -Werror
    res_bind = subprocess.run(
        ["clang++", *common_flags, "-c", str(_EXT_DIR / "ozaki_mlx_bindings.cpp"), "-o", str(bind_obj)],
        capture_output=True, text=True, check=False,
    )
    assert res_bind.returncode == 0, f"ozaki_mlx_bindings.cpp compile failed:\n{res_bind.stderr}"

    # 3. Link driver + ozaki_mlx_primitive.o against real libmetal_ozaki + libmetal_ozaki_core (0 Accelerate!)
    res_link = subprocess.run(
        [
            "clang++", *common_flags, "-fobjc-arc",
            str(drv_mm), str(prim_obj), str(lib_metal), str(lib_core),
            f"-Wl,-rpath,{lib_metal.parent}",
            "-framework", "Metal",
            "-framework", "Foundation",
            "-o", str(drv_bin),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_link.returncode == 0, f"Harness link failed:\n{res_link.stderr}"

    # 4. Verify ZERO Accelerate.framework linkage
    otool_out = subprocess.check_output(["otool", "-L", str(drv_bin)], text=True)
    assert "Accelerate" not in otool_out, f"Unexpected Accelerate linkage:\n{otool_out}"

    # 5. Run live Metal GPU MTLBuffer harness
    env = dict(os.environ)
    env["OZAKI_SHADER_DIR"] = str(_REPO_ROOT / "csrc" / "metal" / "shaders")
    run_res = subprocess.run([str(drv_bin)], env=env, capture_output=True, text=True, check=False)
    assert run_res.returncode == 0, f"Harness failed (rc={run_res.returncode}):\n{run_res.stdout}\n{run_res.stderr}"
    assert "OZAKI_MLX_HARNESS_OK" in run_res.stdout
    if mlx_ext.doctor()["metal_available"]:
        assert "gpu=1" in run_res.stdout, f"Expected live Metal GPU run, got: {run_res.stdout}"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS clang++ required")
@pytest.mark.parametrize(
    "bad_device_header,expected_err",
    [
        (
            """
#pragma once
#include "mlx/stream.h"
namespace mlx::core::metal {
struct UnsupportedDevice {};
UnsupportedDevice& device(Device);
}
""",
            "Unsupported MLX metal::Device synchronization API",
        ),
        (
            """
#pragma once
#include "mlx/stream.h"
namespace mlx::core::metal {
struct AsyncOnlyEncoder {
  void commit_commands_and_reset() {}
};
struct AsyncOnlyDevice {
  AsyncOnlyEncoder enc;
  AsyncOnlyEncoder& get_command_encoder(int) { return enc; }
};
AsyncOnlyDevice& device(Device);
}
""",
            "Unsupported MLX metal::CommandEncoder synchronization API",
        ),
        (
            """
#pragma once
#include "mlx/stream.h"
namespace mlx::core::metal {
struct AsyncOnlyFreeEncoder {
  void commit_commands_and_reset() {}
};
struct MinimalDevice {};
MinimalDevice& device(Device);
AsyncOnlyFreeEncoder& get_command_encoder(Stream);
}
""",
            "Unsupported MLX metal::CommandEncoder synchronization API",
        ),
    ],
)
def test_cpp_sync_unsupported_metal_device_hard_static_assert(
    tmp_path: Path, bad_device_header: str, expected_err: str
) -> None:
    """Unsupported or async-only metal::Device sync APIs must fail compile via static_assert."""
    inc_dir = tmp_path / "bad_inc"
    for rel, content in _MOCK_MLX_HEADERS.items():
        dst = inc_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(
            bad_device_header if rel == "mlx/backend/metal/device.h" else content,
            encoding="utf-8",
        )

    out_obj = tmp_path / "fail_sync.o"
    res = subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-fobjc-arc",
            "-I", str(inc_dir),
            "-I", str(_EXT_DIR),
            "-I", str(_REPO_ROOT / "csrc" / "include"),
            "-c", str(_EXT_DIR / "ozaki_mlx_primitive.mm"),
            "-o", str(out_obj),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0, "Expected static_assert compile failure for unsupported Metal sync API"
    assert expected_err in res.stderr, f"Expected {expected_err!r} in stderr:\n{res.stderr}"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal + clang++ required")
def test_cpp_mlx025_plus_native_cpu_encoder_gpu_dispatch(tmp_path: Path) -> None:
    """MLX >= 0.25 GPU-mode fp64_matmul must dispatch zero-copy Metal GPU work via cpu::CommandEncoder."""
    lib_metal = _build_dir() / "libmetal_ozaki.dylib"
    lib_core = _build_dir() / "libmetal_ozaki_core.dylib"
    if not lib_metal.is_file() or not lib_core.is_file():
        pytest.fail(f"Missing {lib_metal} or {lib_core}; run `make build` first.")

    inc_dir = tmp_path / "mlx025_inc"
    for rel, content in _MOCK_MLX_HEADERS.items():
        dst = inc_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "mlx/stream.h":
            content = content.replace(
                "}  // namespace mlx::core",
                """Stream default_stream(Device d);
}  // namespace mlx::core""",
            )
        elif rel == "mlx/backend/cpu/encoder.h":
            content = r"""#pragma once
#include <functional>
#include <vector>
#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::cpu {

struct MockDeferredCpuEncoder {
  int dispatch_calls = 0;
  std::vector<std::function<void()>> pending;
  void set_input_array(const array&) {}
  void set_output_array(array&) {}
  template <typename Fn>
  void dispatch(Fn&& fn) {
    ++dispatch_calls;
    pending.emplace_back(std::forward<Fn>(fn));
  }
  void run_all() {
    auto tasks = std::move(pending);
    pending.clear();
    for (auto& fn : tasks) {
      fn();
    }
  }
};

MockDeferredCpuEncoder& get_command_encoder(Stream);

}  // namespace mlx::core::cpu
"""
        elif rel == "mlx/backend/metal/device.h":
            content = r"""#pragma once
#include "mlx/stream.h"
namespace mlx::core::metal {
struct CommandEncoder {
  int sync_calls = 0;
  void synchronize() { ++sync_calls; }
};
struct Device {
  void* raw_mtl_dev = nullptr;
  void* mtl_device() { return raw_mtl_dev; }
};
Device& device(mlx::core::Device);
CommandEncoder& get_command_encoder(mlx::core::Stream);
}  // namespace mlx::core::metal
"""
        dst.write_text(content, encoding="utf-8")

    driver_mm = tmp_path / "cpu_orch_driver.mm"
    driver_mm.write_text(
        r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "ozaki_mlx_primitive.h"

namespace mx = mlx::core;

namespace mlx::core {
Stream default_stream(Device d) { return Stream(0, d); }
}

namespace mlx::core::allocator {
static void release_mtl(void* raw) { if (raw) { id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(raw); (void)b; } }
static void release_host(void* raw) { std::free(raw); }
Buffer malloc(size_t sz) {
  @autoreleasepool {
    const size_t n = sz > 0 ? sz : 8;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev != nil) {
      id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
      std::memset(b.contents, 0, n);
      return Buffer{(void*)CFBridgingRetain(b), b.contents, &release_mtl};
    }
    return Buffer{nullptr, std::calloc(1, n), &release_host};
  }
}
void free(Buffer b) { if (b.deleter) b.deleter(b.mtl_buf ? b.mtl_buf : b.host_ptr); }
}

namespace mlx::core::metal {
Device& device(mlx::core::Device) {
  static Device* d = new Device();
  if (!d->raw_mtl_dev) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev != nil) d->raw_mtl_dev = (void*)CFBridgingRetain(dev);
  }
  return *d;
}
CommandEncoder& get_command_encoder(mlx::core::Stream) {
  static CommandEncoder enc;
  return enc;
}
}

namespace mlx::core::cpu {
MockDeferredCpuEncoder& get_command_encoder(Stream) {
  static thread_local MockDeferredCpuEncoder enc;
  return enc;
}
}

int main() {
  mx::Stream s_gpu(0, mx::Device::gpu);
  mx::Stream s_cpu(0, mx::Device::cpu);
  mx::array a({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
  mx::array b({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
  double* pa = a.data<double>();
  double* pb = b.data<double>();
  pa[0] = 1.0; pa[1] = 2.0; pa[2] = 3.0; pa[3] = 4.0;
  pb[0] = 5.0; pb[1] = 6.0; pb[2] = 7.0; pb[3] = 8.0;

  // 1. GPU-requested fp64_matmul routes to default_stream(Device::cpu) with use_metal_gpu() == true.
  mx::array c_gpu = ozaki::mlx_ext::fp64_matmul(a, b, 16, 0, false, false, s_gpu);
  auto p_gpu = std::dynamic_pointer_cast<ozaki::mlx_ext::OzakiFP64Matmul>(c_gpu.primitive_ptr());
  if (!p_gpu || p_gpu->stream().device.type != mx::Device::cpu || !p_gpu->use_metal_gpu()) {
    std::fprintf(stderr, "FAIL: expected CPU-orchestrated Metal GPU primitive\n");
    return 1;
  }

  // 2. CPU-requested fp64_matmul routes to requested CPU stream with use_metal_gpu() == false,
  //    and is_equivalent distinguishes GPU vs CPU primitives.
  mx::array c_cpu = ozaki::mlx_ext::fp64_matmul(a, b, 16, 0, false, false, s_cpu);
  auto p_cpu = std::dynamic_pointer_cast<ozaki::mlx_ext::OzakiFP64Matmul>(c_cpu.primitive_ptr());
  if (!p_cpu || p_cpu->use_metal_gpu() || p_gpu->is_equivalent(*p_cpu)) {
    std::fprintf(stderr, "FAIL: expected distinct CPU vs Metal GPU primitives\n");
    return 2;
  }

  // 3. VJP of GPU-mode primitive preserves use_metal_gpu() == true on CPU orchestration stream.
  mx::array dc({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
  auto grads = p_gpu->vjp({a, b}, {dc}, {0, 1}, {c_gpu});
  if (grads.size() != 2) return 3;
  for (const auto& g : grads) {
    auto pg = std::dynamic_pointer_cast<ozaki::mlx_ext::OzakiFP64Matmul>(g.primitive_ptr());
    if (!pg || !pg->use_metal_gpu() || pg->stream().device.type != mx::Device::cpu) {
      std::fprintf(stderr, "FAIL: VJP lost use_metal_gpu() or CPU orchestration stream\n");
      return 4;
    }
  }

  // 4. Deferred-execution race test for strided staging:
  //    Create a non-BLAS strided input whose contents are initially 0.0 when
  //    eval_cpu() enqueues the task, then mutate contents BEFORE run_all()
  //    (simulating an upstream async GPU/CPU kernel finishing before MLX's
  //    Fence/Event releases the dispatched lambda).
  mx::array a_big({4, 4}, mx::float64, mx::allocator::malloc(16 * sizeof(double)));
  std::memset(a_big.data<double>(), 0, 16 * sizeof(double));
  mx::array a_strided({2, 2}, mx::float64, a_big.buffer(), 0, {8, 2}, false, 16);
  mx::array c_str = ozaki::mlx_ext::fp64_matmul(a_strided, b, 16, 0, false, false, s_gpu);
  auto& cpu_enc = mx::cpu::get_command_encoder(s_cpu);
  auto& metal_enc = mx::metal::get_command_encoder(s_gpu);
  const bool has_metal = (MTLCreateSystemDefaultDevice() != nil);
  std::vector<mx::array> outs_str = {c_str};
  try {
    c_str.primitive_ptr()->eval_cpu({a_strided, b}, outs_str);
    if (!has_metal) return 5;
    if (cpu_enc.dispatch_calls != 1 || metal_enc.sync_calls != 0) {
      std::fprintf(stderr, "FAIL: expected 1 CPU dispatch and 0 Metal sync calls\n");
      return 6;
    }
    // Simulate upstream producer writing into a_big AFTER eval_cpu() returned!
    double* ab = a_big.data<double>();
    ab[0] = 1.0; ab[2] = 2.0; ab[8] = 3.0; ab[10] = 4.0;
    cpu_enc.run_all();
    const double* outp = c_str.data<double>();
    const double expect[4] = {19.0, 22.0, 43.0, 50.0};
    for (int i = 0; i < 4; ++i) {
      if (std::fabs(outp[i] - expect[i]) > 1e-12) {
        std::fprintf(stderr, "FAIL: deferred strided pack read stale data [%d]=%g != %g\n",
                     i, outp[i], expect[i]);
        return 7;
      }
    }
  } catch (const std::runtime_error&) {
    if (has_metal) return 8;
  }

  // 5. Audit B P2-1 regression: OZAKI_BACKEND=metal and OZAKI_BACKEND=bogus
  //    MUST NOT hijack GPU-mode eval_cpu(metal) or corrupt finite rows/Inf into all-NaN!
  if (has_metal) {
    // 5a. Under OZAKI_BACKEND=metal, A=[[+inf, 1], [2, 3]] @ I_2 -> [[+inf, 1], [2, 3]] (NOT all-NaN!)
    setenv("OZAKI_BACKEND", "metal", 1);
    mx::array a_inf({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
    mx::array eye2({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
    double* pi = a_inf.data<double>();
    pi[0] = INFINITY; pi[1] = 1.0; pi[2] = 2.0; pi[3] = 3.0;
    double* pe = eye2.data<double>();
    pe[0] = 1.0; pe[1] = 0.0; pe[2] = 0.0; pe[3] = 1.0;
    mx::array c_inf = ozaki::mlx_ext::fp64_matmul(a_inf, eye2, 16, 0, false, false, s_gpu);
    std::vector<mx::array> outs_inf = {c_inf};
    c_inf.primitive_ptr()->eval_cpu({a_inf, eye2}, outs_inf);
    cpu_enc.run_all();
    const double* ci = c_inf.data<double>();
    if (!std::isinf(ci[0]) || !(ci[0] > 0.0) || !std::isnan(ci[1]) ||
        std::fabs(ci[2] - 2.0) > 1e-12 || std::fabs(ci[3] - 3.0) > 1e-12) {
      std::fprintf(stderr, "FAIL P2-1a OZAKI_BACKEND=metal Inf propagation: [%g, %g, %g, %g]\n",
                   ci[0], ci[1], ci[2], ci[3]);
      unsetenv("OZAKI_BACKEND");
      return 11;
    }

    // 5b. Under OZAKI_BACKEND=bogus, valid finite matmul still succeeds on Metal GPU!
    setenv("OZAKI_BACKEND", "bogus_invalid_backend", 1);
    mx::array c_bogus = ozaki::mlx_ext::fp64_matmul(a, b, 16, 0, false, false, s_gpu);
    std::vector<mx::array> outs_bogus = {c_bogus};
    c_bogus.primitive_ptr()->eval_cpu({a, b}, outs_bogus);
    cpu_enc.run_all();
    const double* cb = c_bogus.data<double>();
    if (std::fabs(cb[0] - 19.0) > 1e-12 || std::fabs(cb[3] - 50.0) > 1e-12) {
      std::fprintf(stderr, "FAIL P2-1b OZAKI_BACKEND=bogus corrupted finite matmul: [%g, %g]\n",
                   cb[0], cb[3]);
      unsetenv("OZAKI_BACKEND");
      return 12;
    }
    unsetenv("OZAKI_BACKEND");
  }

  // 6. Multi-threaded construction + CPU-encoder dispatch safety (zero extra streams).
  int worker_rc = 0;
  std::thread worker([&]() {
    mx::array ta({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
    mx::array tb({2, 2}, mx::float64, mx::allocator::malloc(4 * sizeof(double)));
    std::memcpy(ta.data<double>(), pa, 4 * sizeof(double));
    std::memcpy(tb.data<double>(), pb, 4 * sizeof(double));
    mx::array tc = ozaki::mlx_ext::fp64_matmul(ta, tb, 16, 0, false, false, s_gpu);
    auto pt = std::dynamic_pointer_cast<ozaki::mlx_ext::OzakiFP64Matmul>(tc.primitive_ptr());
    if (!pt || !pt->use_metal_gpu() || pt->stream().device.type != mx::Device::cpu) {
      worker_rc = 9;
      return;
    }
    if (has_metal) {
      std::vector<mx::array> wouts = {tc};
      tc.primitive_ptr()->eval_cpu({ta, tb}, wouts);
      mx::cpu::get_command_encoder(s_cpu).run_all();
      const double* wp = tc.data<double>();
      if (std::fabs(wp[0] - 19.0) > 1e-12 || std::fabs(wp[3] - 50.0) > 1e-12) {
        worker_rc = 10;
      }
    }
  });
  worker.join();
  if (worker_rc != 0) return worker_rc;

  std::printf("MLX025_CPU_ORCH_GPU_DISPATCH_OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )

    prim_obj = tmp_path / "prim.o"
    drv_bin = tmp_path / "cpu_orch_test"
    flags = [
        "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-fobjc-arc", "-I", str(inc_dir), "-I", str(_EXT_DIR), "-I", str(_REPO_ROOT / "csrc" / "include"),
    ]
    res1 = subprocess.run(
        ["clang++", *flags, "-c", str(_EXT_DIR / "ozaki_mlx_primitive.mm"), "-o", str(prim_obj)],
        capture_output=True, text=True, check=False,
    )
    assert res1.returncode == 0, f"Compile failed:\n{res1.stderr}"
    res2 = subprocess.run(
        [
            "clang++", *flags, str(driver_mm), str(prim_obj), str(lib_metal), str(lib_core),
            f"-Wl,-rpath,{lib_metal.parent}", "-framework", "Metal", "-framework", "Foundation",
            "-o", str(drv_bin),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res2.returncode == 0, f"Link failed:\n{res2.stderr}"
    env = dict(os.environ)
    env["OZAKI_SHADER_DIR"] = str(_REPO_ROOT / "csrc" / "metal" / "shaders")
    run_res = subprocess.run([str(drv_bin)], env=env, capture_output=True, text=True, check=False)
    assert run_res.returncode == 0, f"CPU-orchestrated GPU dispatch test failed:\n{run_res.stdout}\n{run_res.stderr}"
    assert "MLX025_CPU_ORCH_GPU_DISPATCH_OK" in run_res.stdout


# ---------------------------------------------------------------------------
# 5. Live MLX Integration Tests (run automatically when mlx is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not mlx_ext.is_mlx_installed(), reason="mlx is not installed")
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_live_mlx_float64_matmul_and_grad(transpose_a: bool, transpose_b: bool) -> None:
    """Live MLX float64 matmul (0-1 ULP vs NumPy) and mx.grad finite-difference check."""
    import mlx.core as mx  # type: ignore[import-not-found]

    rng = np.random.default_rng(700 + 2 * int(transpose_a) + int(transpose_b))
    M, K, N = 16, 20, 12
    a_np = rng.uniform(-1.0, 1.0, size=(K, M) if transpose_a else (M, K)).astype(np.float64)
    b_np = rng.uniform(-1.0, 1.0, size=(N, K) if transpose_b else (K, N)).astype(np.float64)
    op_a = a_np.T if transpose_a else a_np
    op_b = b_np.T if transpose_b else b_np
    c_ref = op_a @ op_b

    a_mx = mx.array(a_np, dtype=mx.float64)
    b_mx = mx.array(b_np, dtype=mx.float64)
    c_mx = mlx_ext.matmul(
        a_mx, b_mx, s=16, scale_mode="fast",
        transpose_a=transpose_a, transpose_b=transpose_b, backend="metal",
    )
    mx.eval(c_mx)
    c_got = np.asarray(c_mx, dtype=np.float64)
    assert c_got.shape == (M, N)
    rel_err = float(np.linalg.norm(c_got - c_ref) / np.linalg.norm(c_ref))
    assert rel_err <= 1e-14
    denom = np.abs(op_a) @ np.abs(op_b)
    err_elem = float(np.max(np.abs(c_got - c_ref) / denom))
    assert err_elem <= 2e-15

    # Well-conditioned positive matrices verify <= 2 ULP vs NumPy and <= 1 ULP vs exact Fraction
    a_pos_np = np.abs(a_np) + 0.5
    b_pos_np = np.abs(b_np) + 0.5
    c_pos_mx = mlx_ext.matmul(
        mx.array(a_pos_np, dtype=mx.float64),
        mx.array(b_pos_np, dtype=mx.float64),
        s=16, scale_mode="fast",
        transpose_a=transpose_a, transpose_b=transpose_b, backend="metal",
    )
    mx.eval(c_pos_mx)
    op_a_pos = a_pos_np.T if transpose_a else a_pos_np
    op_b_pos = b_pos_np.T if transpose_b else b_pos_np
    c_pos_ref = op_a_pos @ op_b_pos
    c_pos_got = np.asarray(c_pos_mx, dtype=np.float64)
    assert _max_ulp_diff(c_pos_got, c_pos_ref) <= 2

    # Live mx.grad check on CPU stream (since MLX reduction sum on float64 uses CPU)
    with mx.stream(mx.cpu):
        def loss_fn(x, y):
            out = mlx_ext.matmul(
                x, y, s=16, scale_mode="fast",
                transpose_a=transpose_a, transpose_b=transpose_b, backend="metal",
            )
            return mx.sum(out)

        ga_mx, gb_mx = mx.grad(loss_fn, argnums=(0, 1))(a_mx, b_mx)
        mx.eval(ga_mx, gb_mx)
    ga = np.asarray(ga_mx, dtype=np.float64)
    gb = np.asarray(gb_mx, dtype=np.float64)

    dc = np.ones((M, N), dtype=np.float64)
    da_ref = (op_b @ dc.T) if transpose_a else (dc @ op_b.T)
    db_ref = (dc.T @ op_a) if transpose_b else (op_a.T @ dc)
    np.testing.assert_allclose(ga, da_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gb, db_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not mlx_ext.is_mlx_installed(), reason="mlx is not installed")
@pytest.mark.parametrize(("packed", "compiled"), [(False, False), (True, False), (True, True)])
def test_live_fallback_explicit_cpu_stream_with_gpu_default(monkeypatch, packed, compiled) -> None:
    import mlx.core as mx

    if not mx.metal.is_available():
        pytest.skip("MLX GPU default requires Metal")
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    a_np = np.arange(1, 7, dtype=np.float64).reshape(2, 3)
    b_np = np.arange(1, 13, dtype=np.float64).reshape(4, 3)
    cpu_stream = mx.new_stream(mx.cpu)
    with mx.stream(mx.gpu):
        if packed:
            a, b = (mx.array(mlx_ext.pack_fp64_as_u32pair(x)) for x in (a_np, b_np))
        else:
            a, b = (mx.array(x, dtype=mx.float64) for x in (a_np, b_np))

        def run(a, b):
            return mlx_ext.matmul(a, b, stream=cpu_stream, transpose_b=True)

        out = (mx.compile(run) if compiled else run)(a, b)
        mx.eval(out)
    result = np.asarray(out)
    if packed:
        result = mlx_ext.unpack_u32pair_as_fp64(result)
    np.testing.assert_array_equal(result, a_np @ b_np.T)


@pytest.mark.skipif(not mlx_ext.is_mlx_installed(), reason="mlx is not installed")
def test_live_fallback_vjp_keeps_explicit_cpu_stream_with_gpu_default(monkeypatch) -> None:
    import mlx.core as mx

    if not mx.metal.is_available():
        pytest.skip("MLX GPU default requires Metal")
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)
    a_np = np.arange(1, 7, dtype=np.float64).reshape(2, 3)
    b_np = np.arange(1, 13, dtype=np.float64).reshape(4, 3)
    dc_np = np.arange(1, 9, dtype=np.float64).reshape(2, 4)
    cpu_stream = mx.new_stream(mx.cpu)
    with mx.stream(mx.gpu):
        a, b, dc = (mx.array(x, dtype=mx.float64) for x in (a_np, b_np, dc_np))

        def run(a, b):
            return mlx_ext.matmul(a, b, stream=cpu_stream, transpose_b=True)

        out, (da, db) = mx.vjp(run, [a, b], [dc])
        mx.eval(out, da, db)
    np.testing.assert_array_equal(np.asarray(out[0]), a_np @ b_np.T)
    np.testing.assert_array_equal(np.asarray(da), dc_np @ b_np)
    np.testing.assert_array_equal(np.asarray(db), dc_np.T @ a_np)


@pytest.mark.skipif(not mlx_ext.is_mlx_installed(), reason="mlx is not installed")
def test_live_mlx_batched_and_u32pair() -> None:
    """Live MLX 3D batched matmul on both float64 and uint32[..., 2] bit-views."""
    import mlx.core as mx  # type: ignore[import-not-found]

    rng = np.random.default_rng(2026)
    a_np = rng.uniform(0.5, 1.5, size=(3, 12, 16)).astype(np.float64)
    b_np = rng.uniform(0.5, 1.5, size=(3, 16, 10)).astype(np.float64)
    c_ref = np.matmul(a_np, b_np)

    a_f64 = mx.array(a_np, dtype=mx.float64)
    b_f64 = mx.array(b_np, dtype=mx.float64)
    c_f64 = mlx_ext.matmul(a_f64, b_f64, s=16, backend="metal")
    mx.eval(c_f64)
    assert _max_ulp_diff(np.asarray(c_f64, dtype=np.float64), c_ref) <= 2

    a_u32 = mlx_ext.pack_fp64_as_u32pair(a_f64)
    b_u32 = mlx_ext.pack_fp64_as_u32pair(b_f64)
    c_u32 = mlx_ext.matmul(a_u32, b_u32, s=16, backend="metal")
    mx.eval(c_u32)
    c_u32_f64 = np.asarray(mlx_ext.unpack_u32pair_as_fp64(c_u32), dtype=np.float64)
    assert _max_ulp_diff(c_u32_f64, c_ref) <= 2


@pytest.mark.skipif(not mlx_ext.is_native_ext_available(), reason="native _ozaki_mlx not built")
def test_live_native_ozaki_mlx_primitive_gpu_stream() -> None:
    """Verify compiled native _ozaki_mlx Primitive on explicit GPU stream."""
    import mlx.core as mx  # type: ignore[import-not-found]

    rep = mlx_ext.doctor()
    assert rep["mode"] == "native_primitive"
    assert isinstance(rep["native_backend_info"], dict)
    assert rep["native_backend_info"]["metal_available"] is True

    rng = np.random.default_rng(999)
    a_np = rng.uniform(0.5, 1.5, size=(32, 24)).astype(np.float64)
    b_np = rng.uniform(0.5, 1.5, size=(24, 28)).astype(np.float64)
    a_u32 = mlx_ext.pack_fp64_as_u32pair(mx.array(a_np, dtype=mx.float64))
    b_u32 = mlx_ext.pack_fp64_as_u32pair(mx.array(b_np, dtype=mx.float64))

    c_u32 = mlx_ext.matmul(a_u32, b_u32, s=16, backend="metal", stream=mx.gpu)
    mx.eval(c_u32)
    c_got = np.asarray(mlx_ext.unpack_u32pair_as_fp64(c_u32), dtype=np.float64)
    # Compare against exact Fraction ground truth (AGENTS.md Rule 5: NumPy's FP64
    # accumulation can drift 3+ ULPs while Ozaki-II s=16 is exact/1 ULP).
    from fractions import Fraction
    c_exact = np.empty_like(c_got)
    for i in range(a_np.shape[0]):
        row_a = [Fraction(float(v)) for v in a_np[i]]
        for j in range(b_np.shape[1]):
            acc = sum(row_a[k] * Fraction(float(b_np[k, j])) for k in range(a_np.shape[1]))
            c_exact[i, j] = float(acc)
    assert _max_ulp_diff(c_got, c_exact) <= 1, (
        f"Expected <= 1 ULP vs exact Fraction truth, got {_max_ulp_diff(c_got, c_exact)} ULP"
    )

    # Hostile cross-queue GPU sync test: heavy upstream MLX GPU kernel in the
    # same mx.eval() graph feeding OzakiFP64Matmul -> downstream MLX GPU kernel.
    rng2 = np.random.default_rng(1234)
    M, K, N = 64, 64, 64
    a2_np = rng2.uniform(1.0, 2.0, size=(M, K)).astype(np.float64)
    b2_np = rng2.uniform(1.0, 2.0, size=(K, N)).astype(np.float64)
    a2_raw = mx.array(a2_np.view(np.uint32).reshape(M, K, 2), dtype=mx.uint32)
    b2_raw = mx.array(b2_np.view(np.uint32).reshape(K, N, 2), dtype=mx.uint32)
    w_big = mx.ones((2048, 2048), dtype=mx.float32)
    mx.eval(a2_raw, b2_raw, w_big)

    heavy = mx.matmul(w_big, w_big, stream=mx.gpu)
    zero_u32 = mx.astype(mx.sum(heavy, stream=mx.gpu) * 0.0, mx.uint32, stream=mx.gpu)
    a2_gpu = mx.add(a2_raw, zero_u32, stream=mx.gpu)
    b2_gpu = mx.add(b2_raw, zero_u32, stream=mx.gpu)
    c2_gpu = mlx_ext.matmul(a2_gpu, b2_gpu, s=16, backend="metal", stream=mx.gpu)
    d2_gpu = mx.add(c2_gpu, mx.zeros_like(c2_gpu), stream=mx.gpu)
    mx.eval(d2_gpu)

    c2_got = np.asarray(d2_gpu, dtype=np.uint32).view(np.float64).reshape(M, N)
    ref2 = a2_np @ b2_np
    denom2 = np.abs(a2_np) @ np.abs(b2_np)
    err2 = float(np.max(np.abs(c2_got - ref2) / denom2))
    assert err2 <= 2e-15, f"Cross-queue GPU sync race detected: err_elem={err2:.3e}"

    # Hostile custom-stream GPU sync test: heavy upstream work on a dedicated
    # custom MLX GPU stream feeding default-stream OzakiFP64Matmul without
    # intermediate mx.eval() (inputs are detached by MLX before eval_gpu!).
    s_custom = mx.new_stream(mx.gpu)
    heavy_c = mx.matmul(w_big, w_big, stream=s_custom)
    zero_c = mx.astype(mx.sum(heavy_c, stream=s_custom) * 0.0, mx.uint32, stream=s_custom)
    a2_custom = mx.add(a2_raw, zero_c, stream=s_custom)
    c2_custom = mlx_ext.matmul(a2_custom, b2_raw, s=16, backend="metal", stream=mx.gpu)
    mx.eval(c2_custom)
    c2_custom_got = np.asarray(c2_custom, dtype=np.uint32).view(np.float64).reshape(M, N)
    err_custom = float(np.max(np.abs(c2_custom_got - ref2) / denom2))
    assert err_custom <= 2e-15, (
        f"Custom-stream cross-queue GPU sync race detected: err_elem={err_custom:.3e}"
    )

    # Hostile multi-stream GPU ping-pong test (s_custom -> default_gpu ->
    # s_custom -> Ozaki) with a fresh heavy GPU matmul on s_custom.
    heavy_pp = mx.matmul(w_big, w_big, stream=s_custom)
    zero_pp = mx.astype(mx.sum(heavy_pp, stream=s_custom) * 0.0, mx.uint32, stream=s_custom)
    pp1 = mx.add(a2_raw, zero_pp, stream=s_custom)
    pp2 = mx.add(pp1, mx.zeros_like(pp1), stream=mx.gpu)
    pp3 = mx.add(pp2, mx.zeros_like(pp2), stream=s_custom)
    c2_pp = mlx_ext.matmul(pp3, b2_raw, s=16, backend="metal", stream=mx.gpu)
    mx.eval(c2_pp)
    c2_pp_got = np.asarray(c2_pp, dtype=np.uint32).view(np.float64).reshape(M, N)
    err_pp = float(np.max(np.abs(c2_pp_got - ref2) / denom2))
    assert err_pp <= 2e-15, (
        f"Multi-stream GPU ping-pong sync race detected: err_elem={err_pp:.3e}"
    )

    # Hostile chained Ozaki(u32pair) -> default_gpu -> Ozaki(u32pair) in one
    # mx.eval(): orchestrated via MLX native Fence/Event scheduler (zero stream pool).
    u_stage1 = mlx_ext.matmul(a2_raw, b2_raw, s=16, backend="metal", stream=mx.gpu)
    u_mid = mx.add(u_stage1, mx.zeros_like(u_stage1), stream=mx.gpu)
    u_stage2 = mlx_ext.matmul(u_mid, b2_raw, s=16, backend="metal", stream=mx.gpu)
    mx.eval(u_stage2)
    ref_u2 = (a2_np @ b2_np) @ b2_np
    denom_u2 = np.abs(a2_np @ b2_np) @ np.abs(b2_np)
    err_u2 = float(np.max(np.abs(np.asarray(u_stage2, dtype=np.uint32).view(np.float64).reshape(M, N) - ref_u2) / denom_u2))
    assert err_u2 <= 2e-15, f"Chained u32pair Ozaki->GPU->Ozaki error: {err_u2:.3e}"

    # Hostile multi-output mx.eval(op_gpu(ozaki1), sib_y, ozaki2) separated by
    # intervening matmuls (Audit B S1/S1b/S4/S4b + sibling s_other) verifying
    # ALL evaluated outputs numerically.
    s_other = mx.new_stream(mx.gpu)
    mo_c1 = mlx_ext.matmul(a2_raw, b2_raw, s=16, backend="metal", stream=mx.gpu)
    mo_y1 = mx.add(mo_c1, mx.zeros_like(mo_c1), stream=mx.gpu)
    _unused_1 = mlx_ext.matmul(a2_raw, b2_raw, s=16, backend="metal", stream=mx.gpu)
    _unused_2 = mlx_ext.matmul(a2_raw, b2_raw, s=16, backend="metal", stream=mx.gpu)
    _unused_3 = mlx_ext.matmul(a2_raw, b2_raw, s=16, backend="metal", stream=mx.gpu)
    sib_t = mx.add(a2_raw, mx.zeros_like(a2_raw), stream=s_other)
    sib_y = mx.add(sib_t, mx.zeros_like(sib_t), stream=mx.gpu)
    mo_c2 = mlx_ext.matmul(a2_raw, b2_raw, s=16, backend="metal", stream=mx.gpu)
    mx.eval(mo_y1, sib_y, mo_c2)
    for tag, arr, exp_val, exp_den in (
        ("mo_y1", mo_y1, ref2, denom2),
        ("mo_c2", mo_c2, ref2, denom2),
    ):
        err_v = float(np.max(np.abs(np.asarray(arr, dtype=np.uint32).view(np.float64).reshape(M, N) - exp_val) / exp_den))
        assert err_v <= 2e-15, f"Multi-output {tag} error: {err_v:.3e}"
    np.testing.assert_array_equal(np.asarray(sib_y, dtype=np.uint32), np.asarray(a2_raw, dtype=np.uint32))

    # Hostile 4-branch fan-in single-output (Audit B S2) + 3-layer float64 MLP
    # mx.grad with single-output grad_norm (Audit B S3b): zero-pool Fence DAG
    # handles arbitrarily wide/deep graphs without stream-slot collisions!
    rng3 = np.random.default_rng(4321)
    a4_mx = mx.array(a2_np, dtype=mx.float64)
    b3_mx = mx.array(b2_np, dtype=mx.float64)
    mx.eval(a4_mx, b3_mx)
    branches = [
        mlx_ext.matmul(a4_mx, b3_mx, s=16, backend="metal", stream=mx.gpu)
        for _ in range(5)
    ]
    merged = mx.add(
        mx.add(mx.add(mx.add(branches[0], branches[1], stream=mx.cpu), branches[2], stream=mx.cpu), branches[3], stream=mx.cpu),
        branches[4],
        stream=mx.cpu,
    )
    fan_out = mlx_ext.matmul(merged, b3_mx, s=16, backend="metal", stream=mx.gpu)
    mx.eval(fan_out)
    ref_fan = (5.0 * (a2_np @ b2_np)) @ b2_np
    den_fan = (5.0 * np.abs(a2_np @ b2_np)) @ np.abs(b2_np)
    err_fan = float(np.max(np.abs(np.asarray(fan_out, dtype=np.float64) - ref_fan) / den_fan))
    assert err_fan <= 2e-15, f"5-branch fan-in error: {err_fan:.3e}"

    # 3-layer float64 MLP forward + mx.grad + single-output grad_norm (Audit B S3b)
    w1_np = rng3.uniform(-0.3, 0.3, size=(32, 32)).astype(np.float64)
    w2_np = rng3.uniform(-0.3, 0.3, size=(32, 32)).astype(np.float64)
    w3_np = rng3.uniform(-0.3, 0.3, size=(32, 32)).astype(np.float64)
    x_mlp_np = rng3.uniform(-0.5, 0.5, size=(16, 32)).astype(np.float64)
    t_mlp_np = rng3.uniform(-0.5, 0.5, size=(16, 32)).astype(np.float64)
    w1_mx, w2_mx, w3_mx = mx.array(w1_np, dtype=mx.float64), mx.array(w2_np, dtype=mx.float64), mx.array(w3_np, dtype=mx.float64)
    x_mlp_mx, t_mlp_mx = mx.array(x_mlp_np, dtype=mx.float64), mx.array(t_mlp_np, dtype=mx.float64)
    mx.eval(w1_mx, w2_mx, w3_mx, x_mlp_mx, t_mlp_mx)

    def mlp3_loss(w1, w2, w3):
        h1 = mlx_ext.matmul(x_mlp_mx, w1, s=16, backend="metal", stream=mx.gpu)
        h2 = mlx_ext.matmul(h1, w2, s=16, backend="metal", stream=mx.gpu)
        h3 = mlx_ext.matmul(h2, w3, s=16, backend="metal", stream=mx.gpu)
        diff = mx.subtract(h3, t_mlp_mx, stream=mx.cpu)
        return mx.sum(mx.multiply(diff, diff, stream=mx.cpu), stream=mx.cpu)

    gw1, gw2, gw3 = mx.grad(mlp3_loss, argnums=(0, 1, 2))(w1_mx, w2_mx, w3_mx)
    grad_norm = mx.add(
        mx.add(mx.sum(mx.multiply(gw1, gw1, stream=mx.cpu), stream=mx.cpu),
               mx.sum(mx.multiply(gw2, gw2, stream=mx.cpu), stream=mx.cpu), stream=mx.cpu),
        mx.sum(mx.multiply(gw3, gw3, stream=mx.cpu), stream=mx.cpu),
        stream=mx.cpu,
    )
    mx.eval(grad_norm)
    h1_r = x_mlp_np @ w1_np
    h2_r = h1_r @ w2_np
    h3_r = h2_r @ w3_np
    d3_r = 2.0 * (h3_r - t_mlp_np)
    gw3_r = h2_r.T @ d3_r
    d2_r = d3_r @ w3_np.T
    gw2_r = h1_r.T @ d2_r
    d1_r = d2_r @ w2_np.T
    gw1_r = x_mlp_np.T @ d1_r
    ref_gn = float(np.sum(gw1_r ** 2) + np.sum(gw2_r ** 2) + np.sum(gw3_r ** 2))
    np.testing.assert_allclose(float(grad_norm.item()), ref_gn, rtol=1e-12, atol=1e-12)

    # Native mx.async_eval (both Ozaki->async_eval->Ozaki and
    # heavy_custom_gpu_op->async_eval->Ozaki->eval) + mx.compile replay verification
    async_c1 = mlx_ext.matmul(a4_mx, b3_mx, s=16, backend="metal", stream=mx.gpu)
    mx.async_eval(async_c1)
    async_c2 = mlx_ext.matmul(async_c1, b3_mx, s=16, backend="metal", stream=mx.gpu)
    mx.eval(async_c2)
    err_async = float(np.max(np.abs(np.asarray(async_c2, dtype=np.float64) - ref_u2) / denom_u2))
    assert err_async <= 2e-15, f"mx.async_eval chain error: {err_async:.3e}"

    heavy_ae = mx.matmul(w_big, w_big, stream=s_custom)
    zero_ae = mx.astype(mx.sum(heavy_ae, stream=s_custom) * 0.0, mx.uint32, stream=s_custom)
    a_ae_gpu = mx.add(a2_raw, zero_ae, stream=s_custom)
    mx.async_eval(a_ae_gpu)
    c_ae_gpu = mlx_ext.matmul(a_ae_gpu, b2_raw, s=16, backend="metal", stream=mx.gpu)
    mx.eval(c_ae_gpu)
    err_ae_cross = float(
        np.max(np.abs(np.asarray(c_ae_gpu, dtype=np.uint32).view(np.float64).reshape(M, N) - ref2) / denom2)
    )
    assert err_ae_cross <= 2e-15, f"custom_gpu->async_eval->Ozaki error: {err_ae_cross:.3e}"

    # Audit B P2-1 live regression: OZAKI_BACKEND=metal must NOT corrupt finite
    # rows or Inf into all-NaN on live MLX GPU eval.
    prev_ozaki_be = os.environ.get("OZAKI_BACKEND")
    try:
        os.environ["OZAKI_BACKEND"] = "metal"
        a_inf_np = np.array([[np.inf, 1.0], [2.0, 3.0]], dtype=np.float64)
        eye_np = np.eye(2, dtype=np.float64)
        c_inf_mx = mlx_ext.matmul(
            mx.array(a_inf_np, dtype=mx.float64),
            mx.array(eye_np, dtype=mx.float64),
            s=16, backend="metal", stream=mx.gpu,
        )
        mx.eval(c_inf_mx)
        c_inf_got = np.asarray(c_inf_mx, dtype=np.float64)
        assert np.isposinf(c_inf_got[0, 0]) and np.isnan(c_inf_got[0, 1])
        assert abs(c_inf_got[1, 0] - 2.0) <= 1e-12 and abs(c_inf_got[1, 1] - 3.0) <= 1e-12
    finally:
        if prev_ozaki_be is None:
            os.environ.pop("OZAKI_BACKEND", None)
        else:
            os.environ["OZAKI_BACKEND"] = prev_ozaki_be

    @mx.compile
    def compiled_mm(x, y):
        return mlx_ext.matmul(x, y, s=16, backend="metal", stream=mx.gpu)

    for _ in range(3):
        cc = compiled_mm(a4_mx, b3_mx)
        mx.eval(cc)
        err_cc = float(np.max(np.abs(np.asarray(cc, dtype=np.float64) - ref2) / denom2))
        assert err_cc <= 2e-15, f"mx.compile replay error: {err_cc:.3e}"

    # Hostile async CPU-producer -> GPU Ozaki sync test: heavy unevaluated
    # float64 matmul (K=2048) on custom CPU stream feeding Ozaki on mx.gpu
    # without intermediate mx.eval().
    u_np = rng3.uniform(0.5, 1.5, size=(64, 2048)).astype(np.float64)
    v_np = rng3.uniform(0.5, 1.5, size=(2048, 64)).astype(np.float64)
    u_mx = mx.array(u_np, dtype=mx.float64)
    v_mx = mx.array(v_np, dtype=mx.float64)
    mx.eval(u_mx, v_mx)

    s_cpu_custom = mx.new_stream(mx.cpu)
    a3_cpu = mx.matmul(u_mx, v_mx, stream=s_cpu_custom)
    c3_gpu = mlx_ext.matmul(a3_cpu, b3_mx, s=16, backend="metal", stream=mx.gpu)
    mx.eval(c3_gpu)
    a3_ref = u_np @ v_np
    ref3 = a3_ref @ b2_np
    denom3 = np.abs(a3_ref) @ np.abs(b2_np)
    c3_got = np.asarray(c3_gpu, dtype=np.float64)
    err_cpu2gpu = float(np.max(np.abs(c3_got - ref3) / denom3))
    assert err_cpu2gpu <= 2e-15, (
        f"Async CPU->GPU stream sync race detected: err_elem={err_cpu2gpu:.3e}"
    )

    # Chained GPU Ozaki -> CPU float64 op -> GPU Ozaki in a single mx.eval().
    bias_np = rng3.uniform(0.1, 0.5, size=(M, N)).astype(np.float64)
    bias_mx = mx.array(bias_np, dtype=mx.float64)
    mx.eval(bias_mx)
    stage1 = mlx_ext.matmul(a4_mx, b3_mx, s=16, backend="metal", stream=mx.gpu)
    mid_cpu = mx.add(stage1, bias_mx, stream=mx.cpu)
    stage2 = mlx_ext.matmul(mid_cpu, b3_mx, s=16, backend="metal", stream=mx.gpu)
    mx.eval(stage2)
    ref_stage2 = (a2_np @ b2_np + bias_np) @ b2_np
    denom_stage2 = np.abs(a2_np @ b2_np + bias_np) @ np.abs(b2_np)
    err_chain = float(np.max(np.abs(np.asarray(stage2, dtype=np.float64) - ref_stage2) / denom_stage2))
    assert err_chain <= 2e-15, (
        f"Chained GPU->CPU->GPU sync race detected: err_elem={err_chain:.3e}"
    )

    # Non-trivial float64 mx.grad on GPU Ozaki matmul: squared L2 loss against
    # target matrix, checking analytical gradients dA and dB to machine precision.
    target_np = rng3.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64)
    target_mx = mx.array(target_np, dtype=mx.float64)

    def l2_loss(x, y):
        pred = mlx_ext.matmul(x, y, s=16, backend="metal", stream=mx.gpu)
        diff = mx.subtract(pred, target_mx, stream=mx.cpu)
        return mx.sum(mx.multiply(diff, diff, stream=mx.cpu), stream=mx.cpu)

    ga_mx, gb_mx = mx.grad(l2_loss, argnums=(0, 1))(a4_mx, b3_mx)
    mx.eval(ga_mx, gb_mx)
    diff_ref = (a2_np @ b2_np) - target_np
    da_ref = 2.0 * (diff_ref @ b2_np.T)
    db_ref = 2.0 * (a2_np.T @ diff_ref)
    np.testing.assert_allclose(np.asarray(ga_mx, dtype=np.float64), da_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gb_mx, dtype=np.float64), db_ref, rtol=1e-13, atol=1e-13)

    # Multi-threaded GPU eval test (4 concurrent threads, Audit B S1c + Pre-Existing P2).
    import threading
    thread_errors: list[BaseException] = []

    def _worker_fn(seed: int) -> None:
        try:
            r = np.random.default_rng(seed)
            ta_np = r.uniform(0.5, 1.5, size=(32, 32)).astype(np.float64)
            tb_np = r.uniform(0.5, 1.5, size=(32, 32)).astype(np.float64)
            ta_mx = mx.array(ta_np, dtype=mx.float64)
            tb_mx = mx.array(tb_np, dtype=mx.float64)
            tc1 = mlx_ext.matmul(ta_mx, tb_mx, s=16, backend="metal", stream=mx.gpu)
            ty1 = mx.add(tc1, mx.zeros_like(tc1, stream=mx.cpu), stream=mx.cpu)
            tc2 = mlx_ext.matmul(ta_mx, tb_mx, s=16, backend="metal", stream=mx.gpu)
            mx.eval(ty1, tc2)
            tref = ta_np @ tb_np
            tden = np.abs(ta_np) @ np.abs(tb_np)
            for out_t in (ty1, tc2):
                terr = float(np.max(np.abs(np.asarray(out_t, dtype=np.float64) - tref) / tden))
                if terr > 2e-15:
                    raise AssertionError(f"Worker seed={seed} err={terr:.3e}")
        except BaseException as exc:  # noqa: BLE001
            thread_errors.append(exc)

    threads = [threading.Thread(target=_worker_fn, args=(9000 + i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not thread_errors, f"Multi-threaded MLX GPU eval failed: {thread_errors!r}"


def test_audit_closeout_pack_scalar_stream_conflict_and_openblas_reg(monkeypatch) -> None:
    """Regressions: 0-D scalar pack_fp64_as_u32pair, backend='metal'+cpu stream conflict, OpenBLAS reg."""
    # 1. 0-D float64 scalar preserves shape () -> (2,) -> () bit-for-bit.
    scalar = np.array(-3.141592653589793, dtype=np.float64)
    packed = mlx_ext.pack_fp64_as_u32pair(scalar)
    assert packed.shape == (2,)
    assert packed.dtype == np.uint32
    unpacked = mlx_ext.unpack_u32pair_as_fp64(packed)
    assert unpacked.shape == ()
    assert unpacked.dtype == np.float64
    assert unpacked.tobytes() == scalar.tobytes()

    # 2. Explicit backend='metal' + CPU stream is rejected (no silent CPU execution).
    fake_mx = _build_mock_mlx()
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: fake_mx)
    a = fake_mx.array(np.eye(2, dtype=np.float64), dtype=fake_mx.float64)
    b = fake_mx.array(np.eye(2, dtype=np.float64), dtype=fake_mx.float64)
    with pytest.raises(ValueError, match="backend='metal'"):
        mlx_ext.matmul(a, b, backend="metal", stream=fake_mx.cpu)

    # 3. _load_native_ext invokes _ensure_openblas_registered before probing native modules.
    calls: list[str] = []
    mlx_ext._reset_native_cache_for_tests()
    monkeypatch.setattr(mlx_ext, "_ensure_openblas_registered", lambda: calls.append("reg"))
    monkeypatch.setattr(mlx_ext, "is_mlx_installed", lambda: False)
    try:
        assert mlx_ext._load_native_ext() is None
        assert calls == ["reg"]
    finally:
        mlx_ext._reset_native_cache_for_tests()


def test_audit_regression_v1_mlx_fallback_gpu_stream_float64_and_nonfinite(monkeypatch) -> None:
    """Regressions: P2-1 GPU-stream float64 fallback + NaN/Inf/OZAKI_BACKEND fallback parity."""
    from contextlib import contextmanager

    fake_mx = _build_mock_mlx()
    fake_mx.gpu = ("device", "gpu")
    active_stream = [fake_mx.gpu]

    @contextmanager
    def _stream_ctx(target):
        prev = active_stream[0]
        active_stream[0] = target
        try:
            yield
        finally:
            active_stream[0] = prev

    base_custom_fn = fake_mx.custom_function

    def _strict_gpu_custom_function(fn):
        wrapped = base_custom_fn(fn)

        def _checked(x, y):
            if (
                active_stream[0] == fake_mx.gpu
                and getattr(x, "dtype", None) == fake_mx.float64
            ):
                raise ValueError("float64 is not supported on the GPU")
            return wrapped(x, y)

        _checked.vjp = wrapped.vjp
        return _checked

    fake_mx.stream = _stream_ctx
    fake_mx.custom_function = _strict_gpu_custom_function

    monkeypatch.setenv("OZAKI_QUIET", "1")
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: fake_mx)
    monkeypatch.setattr(mlx_ext, "_load_native_ext", lambda: None)

    a = fake_mx.array(np.array([[2.0]], dtype=np.float64), dtype=fake_mx.float64)
    b = fake_mx.array(np.array([[3.0]], dtype=np.float64), dtype=fake_mx.float64)

    # P2-1: default GPU stream, explicit GPU stream, and explicit cpu_neon must all succeed.
    for be, st in (
        ("auto", None),
        ("metal", None),
        ("metal", fake_mx.gpu),
        ("cpu_neon", None),
    ):
        out = mlx_ext.matmul(a, b, s=16, backend=be, stream=st)
        np.testing.assert_allclose(np.asarray(out), np.array([[6.0]]), rtol=0.0, atol=1e-14)
        assert active_stream[0] == fake_mx.gpu

    # Non-finite NaN/Inf with backend="metal" + OZAKI_BACKEND=metal/bogus matches native CPU fallback parity.
    a_inf = fake_mx.array(np.array([[np.inf, 1.0], [2.0, 3.0]], dtype=np.float64), dtype=fake_mx.float64)
    eye = fake_mx.array(np.eye(2, dtype=np.float64), dtype=fake_mx.float64)
    for bad_env in ("metal", "bogus_env_backend"):
        monkeypatch.setenv("OZAKI_BACKEND", bad_env)
        c_inf = np.asarray(mlx_ext.matmul(a_inf, eye, s=16, backend="metal", stream=fake_mx.gpu))
        assert np.isposinf(c_inf[0, 0]) and np.isnan(c_inf[0, 1])
        assert abs(c_inf[1, 0] - 2.0) <= 1e-12 and abs(c_inf[1, 1] - 3.0) <= 1e-12

        c_auto = np.asarray(mlx_ext.matmul(a, b, s=16, backend="auto"))
        np.testing.assert_allclose(c_auto, np.array([[6.0]]), rtol=0.0, atol=1e-14)


def test_round2_ensure_openblas_registered_mirrors_to_distinct_native_core(
    monkeypatch, tmp_path: Path
) -> None:
    """_ensure_openblas_registered calls _discover_scipy_openblas_dylib and mirrors with fsencode."""
    import ctypes
    import shutil
    from metal_ozaki import _lib as _lib_mod

    primary_dir = tmp_path / "build"
    native_dir = tmp_path / "_native"
    primary_dir.mkdir()
    native_dir.mkdir()
    (primary_dir / "libmetal_ozaki_core.dylib").write_bytes(b"primary")
    native_core = native_dir / "libmetal_ozaki_core.dylib"
    native_core.write_bytes(b"native")

    fake_ob = "/tmp/scipy_openblas32/libscipy_openblas.dylib"
    load_calls: list[int] = []
    discover_calls: list[int] = []
    cdll_paths: list[str] = []
    registered_args: list[object] = []

    class _FakeSetPathFn:
        def __init__(self) -> None:
            self.argtypes = None
            self.restype = object()

        def __call__(self, arg) -> None:
            registered_args.append(arg)

    fake_fn = _FakeSetPathFn()
    fake_cdll = types.SimpleNamespace(ozaki_cpu_set_openblas_path=fake_fn)

    def _fake_discover() -> str:
        discover_calls.append(1)
        return fake_ob

    def _fake_cdll(path: str):
        cdll_paths.append(path)
        return fake_cdll

    # 1. Distinct _native/libmetal_ozaki_core.dylib triggers _discover_scipy_openblas_dylib + os.fsencode.
    with monkeypatch.context() as mp:
        mp.setattr(mlx_ext, "load_lib", lambda: load_calls.append(1))
        mp.setattr(_lib_mod, "_build_dir", lambda: primary_dir)
        mp.setattr(_lib_mod, "_native_dir", lambda: native_dir)
        mp.setattr(_lib_mod, "_discover_scipy_openblas_dylib", _fake_discover)
        mp.setattr(mlx_ext.ctypes, "CDLL", _fake_cdll)

        mlx_ext._ensure_openblas_registered()

        assert load_calls == [1]
        assert discover_calls == [1]
        assert cdll_paths == [str(native_core)]
        assert registered_args == [os.fsencode(fake_ob)]
        assert isinstance(registered_args[0], bytes)
        assert fake_fn.argtypes == [ctypes.c_char_p]
        assert fake_fn.restype is None

        # 2. Same resolved dylib skips redundant mirror registration.
        discover_calls.clear()
        cdll_paths.clear()
        registered_args.clear()
        mp.setattr(_lib_mod, "_build_dir", lambda: native_dir)

        mlx_ext._ensure_openblas_registered()

        assert discover_calls == []
        assert cdll_paths == []
        assert registered_args == []

    # 3. End-to-end mirror onto a real copied _native/libmetal_ozaki_core.dylib in a clean subprocess.
    real_primary = _build_dir() / "libmetal_ozaki_core.dylib"
    real_scipy_ob = _lib_mod._discover_scipy_openblas_dylib()
    if sys.platform == "darwin" and real_primary.is_file() and real_scipy_ob:
        real_native_dir = tmp_path / "real_native"
        real_native_dir.mkdir()
        copied_core = real_native_dir / "libmetal_ozaki_core.dylib"
        shutil.copy2(real_primary, copied_core)

        distinct_ob_dir = tmp_path / "distinct_ob"
        distinct_ob_dir.mkdir()
        distinct_ob = distinct_ob_dir / "libscipy_openblas_mirror_probe.dylib"
        distinct_ob.symlink_to(real_scipy_ob)

        snippet = f"""
import ctypes, json
from pathlib import Path
from metal_ozaki import _lib, mlx_ext

_lib._native_dir = lambda: Path({str(real_native_dir)!r})
_lib._discover_scipy_openblas_dylib = lambda: {str(distinct_ob)!r}
mlx_ext._ensure_openblas_registered()

copied = ctypes.CDLL({str(copied_core)!r})
copied.ozaki_cpu_openblas_resolved_path.argtypes = []
copied.ozaki_cpu_openblas_resolved_path.restype = ctypes.c_char_p
raw = copied.ozaki_cpu_openblas_resolved_path()
print(json.dumps({{"resolved": raw.decode("utf-8") if raw else None}}))
"""
        env = dict(os.environ)
        env.pop("OZAKI_OPENBLAS_DYLIB", None)
        env.pop("OPENBLAS_DYLIB", None)
        env["OZAKI_BUILD_DIR"] = str(real_primary.parent)
        py_dir = str(_REPO_ROOT / "wrappers" / "python")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{py_dir}:{existing_pp}" if existing_pp else py_dir
        proc = subprocess.run(
            [sys.executable, "-O", "-c", snippet],
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["resolved"] == str(distinct_ob)
