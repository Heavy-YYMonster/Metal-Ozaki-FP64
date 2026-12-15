"""Public routing for the native FP64 SME/NEON backend."""

import ctypes as ct
import json
from types import SimpleNamespace

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki import _abi as abi, _validation as validation
from metal_ozaki._abi import OZAKI_NO_TRANS, OZAKI_ROW_MAJOR, lib as core_lib, metal_lib
from metal_ozaki.cli import main_doctor
from _solver_helpers import hybrid_cholesky_solve, hybrid_lu_solve


SME_BACKEND = metal_ozaki.OZAKI_BACKEND_CPU_SME_NEON


@pytest.fixture(autouse=True)
def clean_dispatch_environment(monkeypatch):
    for name in ("OZAKI_BACKEND", "OZAKI_AUTO_FALLBACK_CPU", "OZAKI_AUTO_MIN_FLOPS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def matrices():
    a = np.arange(1.0, 7.0).reshape(2, 3)
    b = np.arange(1.0, 13.0).reshape(3, 4)
    return a, b


@pytest.mark.parametrize("backend", ["sme_neon", SME_BACKEND])
@pytest.mark.parametrize("option", ["backend", "cpu_fallback"])
@pytest.mark.parametrize("route", ["pointer", "strided_batch", "pointer_batch", "prepared", "zpointer", "zprepared"])
def test_gemm_sme_routes(ctx, matrices, backend, option, route):
    a, b = matrices
    z = route.startswith("z")
    if z:
        a, b = a * (1 + 1j), b * (1 - 1j)
    batched = route in ("strided_batch", "pointer_batch")
    expected = a @ b
    if batched:
        expected = np.stack((expected, 2 * expected))
    output = np.full_like(expected, np.nan)
    original = output.view(np.uint64).copy()
    kwargs = {option: backend, "return_info": True}

    prepare = ctx.prepare_b_complex if z else ctx.prepare_b
    with prepare(b) as prepared:
        def call():
            if route == "zpointer":
                return ctx.zgemm(a, b, C=output, **kwargs)
            if route == "zprepared":
                return prepared.zgemm(a, C=output, **kwargs)
            if route == "pointer":
                return ctx.gemm(a, b, C=output, **kwargs)
            if route == "strided_batch":
                return ctx.gemm_batched(np.stack((a, 2 * a)), np.stack((b, b)), C_batch=output, **kwargs)
            if route == "pointer_batch":
                return ctx.gemm_batched([a, 2 * a], [b, b], C_batch=list(output), **kwargs)
            return ctx.gemm_prepared_b(a, prepared, C=output, **kwargs)

        if not metal_lib().ozaki_cpu_sme_neon_available():
            with pytest.raises(RuntimeError, match=rf"{option}='sme_neon'.*unavailable"):
                call()
            np.testing.assert_array_equal(output.view(np.uint64), original)
            return

        result, info = call()

    np.testing.assert_array_equal(result, expected)
    assert info["actual_backend"] == SME_BACKEND == 6
    assert info["backend_name"] == "sme_neon"
    assert info["precision_name"] == "native_fp64"
    assert info["actual_s"] == info.get("actual_zgemm_algo", 0) == 0


@pytest.mark.parametrize("z", [False, True])
def test_prepared_b_default_backend_and_scaling(ctx, matrices, z):
    a, b = matrices
    prepare = ctx.prepare_b_complex if z else ctx.prepare_b
    if not metal_lib().ozaki_cpu_sme_neon_available():
        with pytest.raises(RuntimeError, match="backend='sme_neon'.*unavailable"):
            prepare(b, backend="sme_neon")
        return

    with prepare(b, backend="sme_neon") as prepared:
        output = np.full((2, 4), np.nan, dtype=complex if z else float)
        gemm = prepared.zgemm if z else prepared.gemm
        result, info = gemm(np.full_like(a, np.nan), C=output, alpha=0.0, beta=-0.0, return_info=True)
    np.testing.assert_array_equal(result.view(np.uint64), 0)
    assert info["actual_backend"] == SME_BACKEND


def test_sme_environment_fallback(ctx, matrices, monkeypatch):
    a, b = matrices
    za, zb = a * (1 + 1j), b * (1 - 1j)
    _, real_baseline = ctx.gemm(a, b, return_info=True)
    _, complex_baseline = ctx.zgemm(za, zb, return_info=True)

    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "SmE_NeOn")
    real, real_info = ctx.gemm(a, b, return_info=True)
    complex_, complex_info = ctx.zgemm(za, zb, return_info=True)

    available = metal_lib().ozaki_cpu_sme_neon_available()
    assert real_info["actual_backend"] == (SME_BACKEND if available else real_baseline["actual_backend"])
    assert complex_info["actual_backend"] == (SME_BACKEND if available else complex_baseline["actual_backend"])
    np.testing.assert_array_equal(real, a @ b)
    np.testing.assert_array_equal(complex_, za @ zb)


def test_ozaki_backend_env_sme_neon(ctx, matrices, monkeypatch):
    a, b = matrices
    expected = a @ b
    output = np.full_like(expected, np.nan)
    original = output.view(np.uint64).copy()
    monkeypatch.setenv("OZAKI_BACKEND", "SmE_NeOn")
    available = metal_lib().ozaki_cpu_sme_neon_available()
    if not available:
        with pytest.raises(RuntimeError):
            ctx.gemm(a, b, C=output, return_info=True)
        np.testing.assert_array_equal(output.view(np.uint64), original)
        return
    result, info = ctx.gemm(a, b, C=output, return_info=True)
    np.testing.assert_array_equal(result, expected)
    assert info["actual_backend"] == SME_BACKEND == 6
    assert info["backend_name"] == "sme_neon"
    assert info["precision_name"] == "native_fp64"


@pytest.mark.parametrize("solve", [hybrid_lu_solve, hybrid_cholesky_solve])
def test_solver_sme_backend_and_cpu_override(solve, monkeypatch):
    a = np.diag(np.arange(2.0, 8.0)) + np.ones((6, 6))
    expected = np.arange(12.0).reshape(6, 2)
    rhs = a @ expected
    available = metal_lib().ozaki_cpu_sme_neon_available()
    options = {"nb": 2, "trailing_backend": "cpu_neon"}
    baseline = solve(None, a, rhs, **options)

    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "sme_neon")
    auto = solve(None, a, rhs, **options)
    assert auto["profile"]["actual_panel_backend"] == (
        SME_BACKEND if available else baseline["profile"]["actual_panel_backend"]
    )
    assert auto["info"] == 0
    np.testing.assert_allclose(auto["x"], expected, rtol=0, atol=1e-12)

    for kw, value in (("panel_backend", "sme_neon"), ("trailing_backend", SME_BACKEND)):
        requested = options | {"panel_backend": "cpu_neon", kw: value}
        if not available:
            with pytest.raises(RuntimeError, match=rf"{kw}='sme_neon'.*unavailable"):
                solve(None, a, rhs, **requested)
            continue
        result = solve(None, a, rhs, **requested)
        assert result["profile"][f"actual_{kw}"] == SME_BACKEND
        assert result["info"] == 0
        np.testing.assert_allclose(result["x"], expected, rtol=0, atol=1e-12)


def test_doctor_reports_runtime_sme_configuration(capsys):
    native = core_lib()
    svl, sme_threads, neon_threads = ct.c_int(), ct.c_int(), ct.c_int()
    available = native.ozaki_cpu_sme_neon_get_config(ct.byref(svl), ct.byref(sme_threads), ct.byref(neon_threads))
    assert available == native.ozaki_cpu_sme_neon_available()
    if available:
        assert svl.value == 64
        assert sme_threads.value + neon_threads.value > 0

    assert main_doctor(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sme_neon_available"] is bool(available)
    assert report["sme_neon_svl_bits"] == 8 * svl.value
    assert report["sme_neon_sme_threads"] == sme_threads.value
    assert report["sme_neon_neon_threads"] == neon_threads.value


def test_doctor_matches_live_cpu_neon_override(ctx, matrices, monkeypatch):
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "CpU_NeOn")
    a, b = matrices
    _, gemm_info = ctx.gemm(a, b, return_info=True)
    square = np.array([[3.0, 1.0], [1.0, 2.0]])
    solve = hybrid_lu_solve(ctx, square, square, nb=1, trailing_backend="cpu_neon")
    report = metal_ozaki.doctor(print_report=False)

    assert report["auto_cpu_backend_dgemm_name"] == gemm_info["backend_name"] == "cpu_neon"
    assert report["auto_cpu_backend_dgemm_available"] is True
    assert report["auto_cpu_backend_solver_name"] == solve["profile"]["actual_panel_backend_name"] == "cpu_neon"


@pytest.mark.parametrize(
    "override, openblas, lapack, accelerate, sme, new_solver, expected_dgemm, expected_ready, expected_solver",
    [
        ("accelerate", True, True, True, False, True, "accelerate", True, "accelerate"),
        ("accelerate", True, True, False, False, True, "accelerate", False, "openblas"),
        ("openblas", True, True, True, False, True, "openblas", True, "openblas"),
        ("openblas", True, False, True, False, True, "openblas", True, "accelerate"),
        ("openblas", False, False, True, False, True, "openblas", False, "accelerate"),
        ("sme_neon", True, True, True, False, True, "openblas", True, "openblas"),
        ("sme_neon", True, True, True, True, True, "sme_neon", True, "sme_neon"),
        ("cpu_neon", True, True, True, False, False, "cpu_neon", True, "openblas"),
    ],
)
def test_doctor_named_overrides(
    monkeypatch, override, openblas, lapack, accelerate, sme, new_solver,
    expected_dgemm, expected_ready, expected_solver,
):
    def sme_config(svl, _sme_threads, _neon_threads):
        ct.cast(svl, ct.POINTER(ct.c_int)).contents.value = 64 if sme else 0
        return int(sme)

    fake = SimpleNamespace(
        ozaki_metal_is_available=lambda: 1,
        ozaki_cpu_openblas_available=lambda: int(openblas),
        ozaki_cpu_openblas_has_lapack=lambda: int(lapack),
        ozaki_cpu_accelerate_available=lambda: int(accelerate),
    )
    if new_solver:
        fake.ozaki_cpu_sme_neon_get_config = sme_config
        fake.ozaki_dgetrs_with_backend = object()
        fake.ozaki_dpotrs_with_backend = object()

    monkeypatch.setattr(abi, "lib", lambda: fake)
    monkeypatch.setattr(abi, "metal_lib", lambda: fake)
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", override)
    report = metal_ozaki.doctor(print_report=False)
    assert report["auto_cpu_backend_dgemm_name"] == expected_dgemm
    assert report["auto_cpu_backend_dgemm_available"] is expected_ready
    assert report["auto_cpu_backend_solver_name"] == expected_solver


def test_direct_shared_mtlbuffer_sme_backend(ctx, matrices):
    lib = metal_lib()
    direct = lib.ozaki_metal_dgemm_mtl_buffers
    direct.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        ct.c_double, ct.c_void_p, ct.c_size_t, ct.c_int,
        ct.c_void_p, ct.c_size_t, ct.c_int,
        ct.c_double, ct.c_void_p, ct.c_size_t, ct.c_int,
        ct.POINTER(abi.GemmOptions), ct.POINTER(abi.GemmInfo),
    ]
    direct.restype = ct.c_int

    objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
    objc.sel_registerName.argtypes = [ct.c_char_p]
    objc.sel_registerName.restype = ct.c_void_p
    objc.objc_autoreleasePoolPush.restype = ct.c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [ct.c_void_p]
    objc.objc_autoreleasePoolPop.restype = None
    new_buffer = ct.CFUNCTYPE(ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t)(("objc_msgSend", objc))
    contents = ct.CFUNCTYPE(ct.c_void_p, ct.c_void_p, ct.c_void_p)(("objc_msgSend", objc))
    release = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p)(("objc_msgSend", objc))
    metal = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = ct.c_void_p

    a, b = matrices
    c = np.full((2, 4), 37.0)
    offset = 16
    pool = objc.objc_autoreleasePoolPush()
    buffers = []
    try:
        device = metal.MTLCreateSystemDefaultDevice()
        assert device
        for matrix in (a, b, c):
            buffer = new_buffer(device, objc.sel_registerName(b"newBufferWithLength:options:"), offset + matrix.nbytes, 0)
            assert buffer
            buffers.append(buffer)
            address = contents(buffer, objc.sel_registerName(b"contents")) + offset
            ct.memmove(address, matrix.ctypes.data, matrix.nbytes)

        opts, info = validation.setup_gemm_options(2, backend=SME_BACKEND)
        rc = direct(
            ctx._require_open(), OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 4, 3, 1.0,
            buffers[0], offset, 3, buffers[1], offset, 4, 0.0, buffers[2], offset, 4,
            ct.byref(opts), ct.byref(info),
        )
        c_address = contents(buffers[2], objc.sel_registerName(b"contents")) + offset
        out = np.ctypeslib.as_array((ct.c_double * c.size).from_address(c_address)).reshape(c.shape)
        if lib.ozaki_cpu_sme_neon_available():
            assert rc == 0
            assert info.actual_backend == SME_BACKEND
            assert info.precision_semantics == metal_ozaki.OZAKI_PRECISION_NATIVE_FP64
            np.testing.assert_array_equal(out, a @ b)
        else:
            assert rc == -1
            np.testing.assert_array_equal(out, c)
    finally:
        for buffer in buffers:
            release(buffer, objc.sel_registerName(b"release"))
        objc.objc_autoreleasePoolPop(pool)
