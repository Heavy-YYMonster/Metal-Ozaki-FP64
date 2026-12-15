"""MLX facade, real SDK views, native CPU and Metal graph evaluation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import types

import numpy as np
import pytest

import metal_ozaki as mo
from metal_ozaki import _abi as abi, mlx_ext
from py_oracle import fraction_matmul_f64

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXT_DIR = _REPO_ROOT / "extensions" / "mlx"
_FACADE_PATH = _REPO_ROOT / "wrappers" / "python" / "metal_ozaki" / "mlx_ext.py"
_OWNED_FILES = (
    _EXT_DIR / "CMakeLists.txt",
    _EXT_DIR / "ozaki_mlx_primitive.h",
    _EXT_DIR / "ozaki_mlx_primitive.mm",
    _EXT_DIR / "ozaki_mlx_bindings.cpp",
    _EXT_DIR / "ozaki_mlx_views.h",
    _FACADE_PATH,
    Path(__file__).with_name("mlx_views.mm"),
    Path(__file__).resolve(),
)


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
    """Build against the real SDK and keep the wheel relocatable."""
    cmake_txt = (_EXT_DIR / "CMakeLists.txt").read_text(encoding="utf-8")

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

    for manifest in (_REPO_ROOT / "MANIFEST.in", _REPO_ROOT / "release/overlay/MANIFEST.in"):
        if manifest.exists():
            assert "recursive-include extensions/mlx *" in manifest.read_text()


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
    with pytest.raises(ValueError):
        mlx_ext.unpack_u32pair_as_fp64(np.array(1, dtype=np.uint32))

    scalar = np.array(-3.141592653589793, dtype=np.float64)
    packed = mlx_ext.pack_fp64_as_u32pair(scalar)
    assert packed.shape == (2,)
    assert packed.dtype == np.uint32
    unpacked = mlx_ext.unpack_u32pair_as_fp64(packed)
    assert unpacked.shape == ()
    assert unpacked.dtype == np.float64
    assert unpacked.tobytes() == scalar.tobytes()


def test_missing_mlx_and_native(monkeypatch):
    def unavailable(name):
        raise ModuleNotFoundError(name, name=name)

    monkeypatch.setattr(mlx_ext, "importlib", types.SimpleNamespace(import_module=unavailable))
    with pytest.raises(ImportError, match="pip install"):
        mlx_ext._import_mlx()

    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: object())
    monkeypatch.setattr(mlx_ext, "_ensure_openblas_registered", lambda: None)
    monkeypatch.setattr(abi, "_ensure_shader_dir_env", lambda: None)
    mlx_ext._native.cache_clear()
    with pytest.raises(ImportError, match="OZAKI_BUILD_MLX=1"):
        mlx_ext._native()


def test_doctor_distinguishes_missing_library_and_device(monkeypatch):
    def missing():
        raise FileNotFoundError("libmetal_ozaki.dylib")

    monkeypatch.setattr(mlx_ext, "is_mlx_installed", lambda: False)
    monkeypatch.setattr(abi, "metal_lib", missing)
    report = mlx_ext.doctor()
    assert not report["metal_lib_loaded"] and not report["metal_available"]
    monkeypatch.setattr(abi, "metal_lib", lambda: types.SimpleNamespace(ozaki_metal_is_available=lambda: 0))
    report = mlx_ext.doctor()
    assert report["metal_lib_loaded"] and not report["metal_available"]


def test_facade_validates_metadata_before_loading_the_extension(monkeypatch):
    class Array:
        def __init__(self, shape=(2, 2), dtype=np.float64):
            self.shape, self.dtype = shape, dtype

    sdk = types.SimpleNamespace(array=Array, float64=np.float64, uint32=np.uint32, cpu="cpu", gpu="gpu")
    monkeypatch.setattr(mlx_ext, "_import_mlx", lambda: sdk)
    monkeypatch.setattr(mlx_ext, "_native", lambda: pytest.fail("called native code"))
    a = Array()
    for opt in (dict(transpose_a=1), dict(transpose_b=0), dict(s=np.bool_(1)), dict(backend=True),
                dict(stream=object()), dict(scale_mode=False), dict(s=16.0), dict(s="16"),
                dict(scale_mode=1.0), dict(backend=3.14), dict(transpose_b=None)):
        with pytest.raises(TypeError):
            mlx_ext.matmul(a, a, **opt)
    for opt in (dict(s=0), dict(s=25), dict(scale_mode=2), dict(backend=5), dict(backend="unknown"),
                dict(scale_mode="slow"), dict(stream="cpu", backend="metal"),
                dict(stream="gpu", backend="cpu_neon")):
        with pytest.raises(ValueError):
            mlx_ext.matmul(a, a, **opt)
    for b in (np.eye(2), Array(dtype=np.float32), Array((2, 2, 2), np.uint32)):
        with pytest.raises(TypeError):
            mlx_ext.matmul(a, b)
    for b in (Array(()), Array((1,)), Array((3, 2)), Array((1, 2, 2)), Array((2, 2**31)),
              Array((2, 2, 3), np.uint32)):
        with pytest.raises(ValueError):
            mlx_ext.matmul(a, b)


@pytest.fixture(scope="module")
def mx():
    modules = ("metal_ozaki._ozaki_mlx", "_ozaki_mlx")
    if os.environ.get("OZAKI_BUILD_MLX") != "1":
        if not mlx_ext.is_mlx_installed() or not any(importlib.util.find_spec(m) for m in modules):
            pytest.skip("optional native MLX primitive not built")
    import mlx.core as sdk

    ext = mlx_ext._native()
    assert "Accelerate.framework" not in subprocess.check_output(["otool", "-L", ext.__file__], text=True)
    return sdk


def test_shared_metal_buffer_identity_and_staging(mx, tmp_path):
    """Exercise the exact production view preparation with real shared MLX buffers."""
    import mlx

    sdk = next(Path(root) for root in mlx.__path__ if (Path(root) / "include/mlx/array.h").is_file())
    executable = tmp_path / "mlx_views"
    subprocess.run([
        "clang++", "-std=c++20", "-fobjc-arc", "-DNDEBUG", "-ffp-contract=off", "-Wall", "-Wextra",
        "-I", _EXT_DIR, "-I", _REPO_ROOT / "csrc/include",
        "-isystem", sdk / "include", "-isystem", sdk / "include/metal_cpp",
        Path(__file__).with_name("mlx_views.mm"), sdk / "lib/libmlx.dylib",
        "-Wl,-rpath," + str(sdk / "lib"), "-framework", "Metal", "-framework", "Foundation",
        "-o", executable,
    ], check=True)
    assert "Accelerate.framework" not in subprocess.check_output(["otool", "-L", executable], text=True)
    subprocess.run([executable], check=True, timeout=60)


@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_live_mlx_float64_matmul_and_grad(mx, transpose_a: bool, transpose_b: bool) -> None:
    """Live MLX float64 matmul and analytical gradients."""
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
    assert _max_ulp_diff(c_pos_got, fraction_matmul_f64(op_a_pos, op_b_pos)) <= 1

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


@pytest.mark.parametrize(("packed", "compiled"), [(False, False), (True, False), (True, True)])
def test_live_native_explicit_cpu_stream_with_gpu_default(mx, packed, compiled) -> None:
    if not mx.metal.is_available():
        pytest.skip("MLX GPU default requires Metal")
    a_np = np.arange(1, 7, dtype=np.float64).reshape(2, 3)
    b_np = np.arange(1, 13, dtype=np.float64).reshape(4, 3)
    cpu_stream = mx.new_stream(mx.cpu)
    with mx.stream(mx.gpu):
        if packed:
            a, b = (mx.array(mlx_ext.pack_fp64_as_u32pair(x)) for x in (a_np, b_np))
        else:
            a, b = (mx.array(x, dtype=mx.float64) for x in (a_np, b_np))

        def run(a, b):
            return mlx_ext.matmul(a, b, backend="cpu_neon", stream=cpu_stream, transpose_b=True)

        out = (mx.compile(run) if compiled else run)(a, b)
        mx.eval(out)
    result = np.asarray(out)
    if packed:
        result = mlx_ext.unpack_u32pair_as_fp64(result)
    np.testing.assert_array_equal(result, a_np @ b_np.T)


def test_live_native_vjp_keeps_explicit_cpu_stream_with_gpu_default(mx) -> None:
    if not mx.metal.is_available():
        pytest.skip("MLX GPU default requires Metal")
    a_np = np.arange(1, 7, dtype=np.float64).reshape(2, 3)
    b_np = np.arange(1, 13, dtype=np.float64).reshape(4, 3)
    dc_np = np.arange(1, 9, dtype=np.float64).reshape(2, 4)
    cpu_stream = mx.new_stream(mx.cpu)
    with mx.stream(mx.gpu):
        a, b, dc = (mx.array(x, dtype=mx.float64) for x in (a_np, b_np, dc_np))

        def run(a, b):
            return mlx_ext.matmul(a, b, backend="cpu_neon", stream=cpu_stream, transpose_b=True)

        out, (da, db) = mx.vjp(run, [a, b], [dc])
        mx.eval(out, da, db)
    np.testing.assert_array_equal(np.asarray(out[0]), a_np @ b_np.T)
    np.testing.assert_array_equal(np.asarray(da), dc_np @ b_np)
    np.testing.assert_array_equal(np.asarray(db), dc_np.T @ a_np)


def test_live_mlx_batched_and_u32pair(mx) -> None:
    """Live MLX 3D batched matmul on both float64 and uint32[..., 2] bit-views."""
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


def _f64(mx, array):
    return mx.array(array, dtype=mx.float64)


def _gpu(mx, a, b, **options):
    return mlx_ext.matmul(a, b, backend="metal", stream=mx.gpu, **options)


def _check_product(result, a, b):
    actual = np.asarray(result)
    if actual.dtype == np.uint32:
        actual = mlx_ext.unpack_u32pair_as_fp64(actual)
    assert actual.dtype == np.float64
    error = np.abs(actual - a @ b)
    assert np.all(error <= 2e-15 * (np.abs(a) @ np.abs(b)))


def test_metal_result_identifies_the_actual_execution_path(mx):
    """A low modulus count distinguishes this Metal computation from native FP64."""
    report = mlx_ext.doctor()
    assert report["mode"] == "native_primitive"
    assert report["native_backend_info"]["metal_available"]
    rng = np.random.default_rng(999)
    a = rng.uniform(0.5, 1.5, size=(32, 24))
    b = rng.uniform(0.5, 1.5, size=(24, 28))
    left, right = (_f64(mx, x) for x in (a, b))
    packed = _gpu(mx, *(mlx_ext.pack_fp64_as_u32pair(x) for x in (left, right)))
    reduced = _gpu(mx, left, right, s=8)
    cpu = mlx_ext.matmul(left, right, s=8, backend="cpu_neon")
    mx.eval(packed, reduced, cpu)
    exact = fraction_matmul_f64(a, b)
    assert _max_ulp_diff(mlx_ext.unpack_u32pair_as_fp64(np.asarray(packed)), exact) <= 1
    expected, info = mo.gemm(a, b, s=8, backend="metal", return_info=True)
    assert info["backend_name"] == "metal"
    np.testing.assert_array_equal(np.asarray(reduced).view(np.uint64), expected.view(np.uint64))
    assert _max_ulp_diff(np.asarray(cpu), expected) > 100
    _check_product(cpu, a, b)


@pytest.mark.parametrize("backend", ["cpu_neon", "metal"])
@pytest.mark.parametrize("packed", [False, True])
def test_native_views_with_offsets_irregular_strides_and_empty_k(mx, backend, packed):
    rng = np.random.default_rng(111)
    a = rng.uniform(0.5, 1.5, size=(3, 12, 12))
    b = rng.uniform(0.5, 1.5, size=(3, 12, 12))
    with mx.stream(mx.cpu):
        x, y = (_f64(mx, v) for v in (a, b))
        if packed:
            x, y = map(mlx_ext.pack_fp64_as_u32pair, (x, y))
        left, right = x[:, 1:9, 2:8], y[:, ::2, 1::2]
        product = mlx_ext.matmul(left, right, backend=backend)
        zero = mlx_ext.matmul(left[:, :, :0], right[:, :0, :], backend=backend)
        mx.eval(product, zero)
    _check_product(product, a[:, 1:9, 2:8], b[:, ::2, 1::2])
    np.testing.assert_array_equal(np.asarray(zero), 0)


def test_native_pair_scalar_bits_and_validation(mx):
    native = mlx_ext._native()
    for bits in (0, 0x8000000000000000, 0x7FF8000012345678):
        pair = np.array(bits, dtype=np.uint64).reshape(1).view(np.uint32)
        value = mlx_ext.unpack_u32pair_as_fp64(mx.array(pair, dtype=mx.uint32))
        assert tuple(value.shape) == ()
        restored = mlx_ext.pack_fp64_as_u32pair(value)
        mx.eval(restored)
        np.testing.assert_array_equal(np.asarray(restored), pair)
    x = _f64(mx, np.eye(3))
    for opts in (dict(s=0), dict(scale_mode=3), dict(backend=5), dict(backend=1, stream=mx.cpu),
                 dict(backend=2, stream=mx.gpu)):
        with pytest.raises(ValueError):
            native.fp64_matmul(x, x, **opts)
    for y in (_f64(mx, np.eye(2)), _f64(mx, np.ones((2, 3, 3))), mx.array([1], dtype=mx.uint32)):
        with pytest.raises(ValueError):
            native.fp64_matmul(x, y)


@pytest.mark.parametrize("provider", ["accelerate", "openblas", "sme_neon"])
def test_cpu_provider_selection(mx, provider):
    report = mo.doctor(False)
    a, b = np.arange(12.).reshape(3, 4), np.arange(8.).reshape(4, 2)
    left, right = (_f64(mx, x) for x in (a, b))
    if not report[f"{provider}_available"]:
        with pytest.raises(RuntimeError, match=provider):
            mlx_ext.matmul(left, right, backend=provider)
        return
    product = mlx_ext.matmul(left, right, backend=provider)
    mx.eval(product)
    np.testing.assert_array_equal(np.asarray(product), a @ b)


@pytest.fixture
def matrices():
    rng = np.random.default_rng(1234)
    return tuple(rng.uniform(1.0, 2.0, size=(64, 64)) for _ in range(2))


def test_cross_queue_producers_siblings_and_chains(mx, matrices):
    a, b = matrices
    left, right = (mx.array(mlx_ext.pack_fp64_as_u32pair(x)) for x in (a, b))
    weight = mx.ones((2048, 2048), dtype=mx.float32)
    mx.eval(left, right, weight)
    custom = mx.new_stream(mx.gpu)

    def fresh_dependency(stream):
        heavy = mx.matmul(weight, weight, stream=stream)
        return mx.astype(mx.sum(heavy, stream=stream) * 0.0, mx.uint32, stream=stream)

    def copy(data, stream):
        return mx.add(data, mx.zeros_like(data, stream=stream), stream=stream)

    # The CPU encoder must observe writes by both MLX GPU queues before
    # reading either operand. Keep each producer unevaluated until its consumer.
    zero = fresh_dependency(mx.gpu)
    product = _gpu(mx, mx.add(left, zero, stream=mx.gpu), mx.add(right, zero, stream=mx.gpu))
    result = copy(product, mx.gpu)
    mx.eval(result)
    _check_product(result, a, b)
    for route in ("custom", "ping_pong", "async"):
        producer = mx.add(left, fresh_dependency(custom), stream=custom)
        if route == "ping_pong":
            producer = copy(copy(producer, mx.gpu), custom)
        elif route == "async":
            mx.async_eval(producer)
        result = _gpu(mx, producer, right)
        mx.eval(result)
        _check_product(result, a, b)

    chain = _gpu(mx, copy(_gpu(mx, left, right), mx.gpu), right)
    mx.eval(chain)
    _check_product(chain, a @ b, b)

    first = copy(_gpu(mx, left, right), mx.gpu)
    pending = [_gpu(mx, left, right) for _ in range(3)]
    sibling = copy(copy(left, mx.new_stream(mx.gpu)), mx.gpu)
    second = _gpu(mx, left, right)
    mx.eval(first, sibling, second)
    np.testing.assert_array_equal(np.asarray(sibling), np.asarray(left))
    mx.eval(*pending)
    for output in (first, second, *pending):
        _check_product(output, a, b)


def test_native_float64_fan_in_async_and_compilation(mx, matrices):
    a, b = matrices
    left, right = (_f64(mx, x) for x in (a, b))
    branches = [_gpu(mx, left, right) for _ in range(5)]
    merged = branches[0]
    for branch in branches[1:]:
        merged = mx.add(merged, branch, stream=mx.cpu)
    out = _gpu(mx, merged, right)
    mx.eval(out)
    _check_product(out, 5 * (a @ b), b)

    first = _gpu(mx, left, right)
    mx.async_eval(first)
    second = _gpu(mx, first, right)
    mx.eval(second)
    _check_product(second, a @ b, b)

    @mx.compile
    def compiled(x, y):
        return _gpu(mx, x, y)

    for _ in range(3):
        out = compiled(left, right)
        mx.eval(out)
        _check_product(out, a, b)


def test_async_cpu_producer_and_double_metal_product(mx, matrices):
    rng = np.random.default_rng(4321)
    a, b = matrices
    left, right = (_f64(mx, x) for x in (a, b))
    x = rng.uniform(0.5, 1.5, size=(64, 2048))
    y = rng.uniform(0.5, 1.5, size=(2048, 64))
    producer = mx.matmul(_f64(mx, x), _f64(mx, y), stream=mx.new_stream(mx.cpu))
    mixed = _gpu(mx, producer, right)
    mx.eval(mixed)
    _check_product(mixed, x @ y, b)

    bias = rng.uniform(0.1, 0.5, size=a.shape)
    middle = mx.add(_gpu(mx, left, right), _f64(mx, bias), stream=mx.cpu)
    result = _gpu(mx, middle, right)
    mx.eval(result)
    _check_product(result, a @ b + bias, b)


def test_metal_nonfinite_input_preserves_finite_rows(mx, monkeypatch):
    monkeypatch.setenv("OZAKI_BACKEND", "metal")
    a = np.array([[np.inf, 1.0], [2.0, 3.0]])
    out = _gpu(mx, _f64(mx, a), _f64(mx, np.eye(2)))
    mx.eval(out)
    result = np.asarray(out)
    assert np.isposinf(result[0, 0]) and np.isnan(result[0, 1])
    np.testing.assert_array_equal(result[1], a[1])


def test_three_layer_grad_norm(mx):
    rng = np.random.default_rng(4321)
    w1, w2, w3 = (rng.uniform(-0.3, 0.3, size=(32, 32)) for _ in range(3))
    x, target = (rng.uniform(-0.5, 0.5, size=(16, 32)) for _ in range(2))
    inputs, truth = (_f64(mx, t) for t in (x, target))

    def loss(a, b, c):
        out = _gpu(mx, _gpu(mx, _gpu(mx, inputs, a), b), c)
        diff = mx.subtract(out, truth, stream=mx.cpu)
        return mx.sum(mx.multiply(diff, diff, stream=mx.cpu), stream=mx.cpu)

    with mx.stream(mx.cpu):
        grads = mx.grad(loss, argnums=(0, 1, 2))(*(_f64(mx, w) for w in (w1, w2, w3)))
        norm = sum(mx.sum(g * g) for g in grads)
        mx.eval(norm)
    h1 = x @ w1
    h2 = h1 @ w2
    d3 = 2.0 * (h2 @ w3 - target)
    d2 = d3 @ w3.T
    expected = sum(np.sum(g ** 2) for g in (h2.T @ d3, h1.T @ d2, x.T @ d2 @ w2.T))
    np.testing.assert_allclose(norm.item(), expected, rtol=1e-12, atol=1e-12)


def test_metal_l2_grad(mx, matrices):
    a, b = matrices
    target = np.random.default_rng(123).uniform(-1, 1, size=a.shape)
    truth = _f64(mx, target)

    def loss(x, y):
        diff = mx.subtract(_gpu(mx, x, y), truth, stream=mx.cpu)
        return mx.sum(mx.multiply(diff, diff, stream=mx.cpu), stream=mx.cpu)

    da, db = mx.grad(loss, argnums=(0, 1))(_f64(mx, a), _f64(mx, b))
    mx.eval(da, db)
    delta = 2 * (a @ b - target)
    np.testing.assert_allclose(np.asarray(da), delta @ b.T, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(db), a.T @ delta, rtol=1e-13, atol=1e-13)


def test_multiple_metal_graphs_on_four_threads(mx):
    def evaluate(seed):
        rng = np.random.default_rng(seed)
        a, b = (rng.uniform(0.5, 1.5, size=(32, 32)) for _ in range(2))
        left, right = (_f64(mx, x) for x in (a, b))
        first = mx.add(_gpu(mx, left, right), mx.zeros_like(left, stream=mx.cpu), stream=mx.cpu)
        second = _gpu(mx, left, right)
        mx.eval(first, second)
        for out in (first, second):
            _check_product(out, a, b)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(evaluate, range(9000, 9004)))


def test_ensure_openblas_registered_mirrors_to_distinct_native_core(
    monkeypatch, tmp_path: Path
) -> None:
    """_ensure_openblas_registered calls _discover_scipy_openblas_dylib and mirrors with fsencode."""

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
        mp.setattr(abi, "lib", lambda: load_calls.append(1))
        mp.setattr(abi, "_build_dir", lambda: primary_dir)
        mp.setattr(abi, "_native_dir", lambda: native_dir)
        mp.setattr(abi, "_discover_scipy_openblas_dylib", _fake_discover)
        mp.setattr(ctypes, "CDLL", _fake_cdll)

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
        mp.setattr(abi, "_build_dir", lambda: native_dir)

        mlx_ext._ensure_openblas_registered()

        assert discover_calls == []
        assert cdll_paths == []
        assert registered_args == []

    # 3. End-to-end mirror onto a real copied _native/libmetal_ozaki_core.dylib in a clean subprocess.
    real_primary = abi._build_dir() / "libmetal_ozaki_core.dylib"
    real_scipy_ob = abi._discover_scipy_openblas_dylib()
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
from metal_ozaki import _abi, mlx_ext

_abi._native_dir = lambda: Path({str(real_native_dir)!r})
_abi._discover_scipy_openblas_dylib = lambda: {str(distinct_ob)!r}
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
