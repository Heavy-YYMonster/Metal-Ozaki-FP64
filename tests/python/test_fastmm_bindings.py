"""FastMM ctypes contracts and bitwise parity of the explicit Python entry point."""

from __future__ import annotations

import ast
import ctypes as ct
from fractions import Fraction
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki import _abi as abi, linalg
from metal_ozaki._abi import Complex64


def test_fastmm_abi_and_optional_symbols():
    def stub(*args):
        return 0

    names = (
        "ozaki_metal_dgemm_fastmm", "ozaki_metal_zgemm_2m_fastmm",
        "ozaki_smirnov_trim_workspace", "ozaki_fastmm_algo_name",
    )
    empty = SimpleNamespace()
    abi.bind_fastmm(empty)
    assert vars(empty) == {}

    lib = SimpleNamespace(**{name: (lambda *args: stub(*args)) for name in names})
    abi.bind_fastmm(lib)
    for name, dtype in zip(names, (ct.c_double, Complex64)):
        fn = getattr(lib, name)
        ptr = ct.POINTER(dtype)
        assert fn.argtypes == [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
            dtype, ptr, ct.c_int, ptr, ct.c_int,
            dtype, ptr, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(abi.SmirnovInfo),
        ]
        assert fn.restype is ct.c_int
    assert lib.ozaki_smirnov_trim_workspace.argtypes == [ct.c_void_p]
    assert lib.ozaki_smirnov_trim_workspace.restype is None
    assert lib.ozaki_fastmm_algo_name.argtypes == [ct.c_int]
    assert lib.ozaki_fastmm_algo_name.restype is ct.c_char_p

    info = abi.SmirnovInfo
    assert ct.sizeof(info) == 88
    assert [getattr(info, name).offset for name, _ in info._fields_] == [
        0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84,
    ]
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(inspect.getsource(linalg))))
    assert metal_ozaki.gemm_fastmm is linalg.gemm_fastmm
    assert inspect.signature(linalg.MetalContext.gemm_fastmm).parameters["s"].default == 0


@pytest.fixture
def mocked_library(mock_native):
    lib, context, lifecycle = mock_native
    calls = []
    lib.pointer = 123

    def record(name, args):
        calls.append((name, args))
        if args[-1] is not None:
            ct.cast(args[-1], ct.POINTER(abi.SmirnovInfo)).contents.algo_used = args[-2]
        return 0

    lib.ozaki_metal_dgemm_fastmm = lambda *args: record("real", args)
    lib.ozaki_metal_zgemm_2m_fastmm = lambda *args: record("complex", args)
    return lib, calls, lifecycle, lambda: context(123)


def test_old_dylib_reports_missing_symbol_before_context_creation(mocked_library):
    lib, calls, lifecycle, _ = mocked_library
    del lib.ozaki_metal_zgemm_2m_fastmm
    a = np.eye(2)
    with pytest.raises(NotImplementedError, match="ozaki_metal_zgemm_2m_fastmm"):
        linalg.gemm_fastmm(a, a, alpha=1j)
    assert calls == lifecycle == []
    out = linalg.gemm_fastmm(a, a)
    assert out.dtype == np.dtype(np.float64)
    assert lifecycle == ["create"]
    linalg.close_default_context()
    assert lifecycle == ["create", "close"]
    assert calls[0][0] == "real"


@pytest.mark.parametrize("name,dtype", [("real", np.float64), ("complex", np.complex128)])
def test_default_moduli_sent_to_native(mocked_library, name, dtype):
    _, calls, _, Context = mocked_library
    a = np.eye(2, dtype=dtype)
    linalg.gemm_fastmm(a, a, ctx=Context())
    called, args = calls.pop()
    assert called == name
    assert args[12] == 0


def test_context_closed_during_array_conversion_never_dispatches(monkeypatch):
    destroyed = []
    dispatched = []

    def dispatch(ptr, *args):
        dispatched.append(ptr)
        return 0

    library = SimpleNamespace(
        ozaki_metal_create=lambda *args: 123,
        ozaki_metal_destroy=destroyed.append,
        ozaki_metal_dgemm_fastmm=dispatch,
    )
    monkeypatch.setattr(abi, "metal_lib", lambda: library)
    ctx = linalg.MetalContext()

    class ClosesContext:
        def __array__(self, dtype=None, copy=None):
            ctx.close()
            return np.eye(2, dtype=dtype)

    with pytest.raises(RuntimeError, match="MetalContext is closed"):
        ctx.gemm_fastmm(ClosesContext(), np.eye(2))
    ctx.close()
    assert destroyed == [123]
    assert dispatched == []


@pytest.mark.parametrize("complex_source", ["A", "B", "alpha", "beta", "C"])
def test_complex_dispatch_includes_coefficients_and_c(mocked_library, complex_source):
    _, calls, lifecycle, Context = mocked_library
    a = np.eye(2)
    b = np.eye(2)
    opts = {"C": np.zeros((2, 2), dtype=np.complex128)}
    if complex_source == "A":
        a = a.astype(np.complex64)
        opts.clear()
    elif complex_source == "B":
        b = b.astype(np.complex64)
        opts.clear()
    elif complex_source == "alpha":
        opts = {"alpha": np.complex64(-0.125 + 0.25j)}
    elif complex_source == "beta":
        opts["beta"] = Complex64(0.25, -0.5)
    ctx = Context()
    result, info = linalg.gemm_fastmm(a, b, ctx=ctx, algo=" WINOGRAD ", s=22, return_info=True, **opts)
    assert result.dtype == np.dtype(np.complex128)
    assert info["algo_used"] == abi.OZAKI_FASTMM_ALGO_WINOGRAD
    assert info["algo_name"] == "winograd"
    assert lifecycle == ["create"] and not ctx.closed
    name, args = calls[0]
    assert name == "complex"
    assert args[0:4] == (123, 2, 2, 2)
    assert isinstance(args[4], Complex64) and isinstance(args[9], Complex64)
    if complex_source == "alpha":
        assert (args[4].re, args[4].im) == (-0.125, 0.25)
    if complex_source == "beta":
        assert (args[9].re, args[9].im) == (0.25, -0.5)
    assert args[12:14] == (22, abi.OZAKI_FASTMM_ALGO_WINOGRAD)


@pytest.mark.parametrize("bad", [
    [[True, 2]], [[1, np.bool_(False)]], np.array([[True]]), np.array([[1]], dtype=object),
    np.array([["1"]]), np.array([["2001-01-01"]], dtype="datetime64[D]"),
])
def test_invalid_input_dtype_never_dispatches(mocked_library, bad):
    _, calls, _, _ = mocked_library
    with pytest.raises(TypeError, match="A must"):
        linalg.gemm_fastmm(bad, np.eye(2))
    assert calls == []


@pytest.mark.parametrize("opts, error", [
    ({"alpha": True}, TypeError), ({"beta": np.bool_(False)}, TypeError),
    ({"s": np.bool_(True)}, TypeError), ({"algo": np.bool_(False)}, TypeError),
    ({"return_info": 1}, TypeError), ({"alpha": np.inf}, ValueError),
    ({"beta": complex(0.0, np.nan)}, ValueError), ({"s": 25}, ValueError),
    ({"s": 23, "alpha": 1j}, ValueError), ({"s": -1}, ValueError),
    ({"algo": "wino_smirnov"}, ValueError), ({"algo": 3}, ValueError),
    ({"algo": "standard"}, ValueError), ({"algo": 4}, ValueError),
    ({"beta": 0.25}, ValueError),
])
def test_invalid_options_never_dispatch(mocked_library, opts, error):
    _, calls, _, _ = mocked_library
    with pytest.raises(error):
        linalg.gemm_fastmm(np.eye(2), np.eye(2), **opts)
    assert calls == []


def test_original_alias_before_copy_and_shared_read_operands(mocked_library):
    _, calls, _, _ = mocked_library
    storage = np.arange(24.0).reshape(4, 6)
    c = storage[:, :4]
    before = storage.copy()
    with pytest.raises(RuntimeError, match="overlaps active input A"):
        linalg.gemm_fastmm(c[:, ::-1], np.eye(4), C=c)
    with pytest.raises(RuntimeError, match="overlaps active input B"):
        linalg.gemm_fastmm(np.eye(4), c[:, ::-1], C=c)
    np.testing.assert_array_equal(storage, before)
    assert calls == []

    out = linalg.gemm_fastmm(c, c, algo=np.int32(2), s=24)
    assert out.shape == (4, 4)
    name, args = calls.pop()
    assert name == "real"
    assert (args[6], args[8], args[11], args[12], args[13]) == (6, 6, 4, 24, 2)
    assert ct.cast(args[5], ct.c_void_p).value == ct.cast(args[7], ct.c_void_p).value

    assert linalg.gemm_fastmm(c, c, alpha=-0.0, C=c, s=0) is c
    assert calls[0][1][12] == 0
    assert calls[0][1][5] is None and calls[0][1][7] is None


def test_output_validation_preserves_c(mocked_library):
    _, calls, _, _ = mocked_library
    a = np.eye(2)
    for bad in (np.ones((2, 2), dtype=np.float32), np.ones((3, 2)), np.ones((4, 4))[::2, ::2]):
        snapshot = bad.tobytes()
        with pytest.raises(ValueError, match="C "):
            linalg.gemm_fastmm(a, a, C=bad)
        assert bad.tobytes() == snapshot
    readonly = np.zeros((2, 2))
    readonly.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        linalg.gemm_fastmm(a, a, C=readonly)
    with pytest.raises(ValueError, match="complex128"):
        linalg.gemm_fastmm(a, a, alpha=1j, C=np.zeros((2, 2)))
    assert calls == []


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint64)


@pytest.mark.parametrize("moduli", [16, 18])
def test_native_default_moduli_matches_explicit_bits(fastmm_ctx, moduli):
    rng = np.random.default_rng(953)
    a, b = rng.standard_normal((2, 35, 35))
    if moduli == 18:
        a = a + 1j * rng.standard_normal(a.shape)
        b = b + 1j * rng.standard_normal(b.shape)
    default = fastmm_ctx.gemm_fastmm(a, b)
    explicit = fastmm_ctx.gemm_fastmm(a, b, s=moduli)
    np.testing.assert_array_equal(_bits(default), _bits(explicit))


def _exact_entry(a, b, alpha, beta, c0, i, j):
    def pair(z):
        value = complex(z)
        return Fraction(value.real), Fraction(value.imag)

    dot_r, dot_i = Fraction(0), Fraction(0)
    for av, bv in zip(a[i, :], b[:, j]):
        ar, ai = pair(av)
        br, bi = pair(bv)
        dot_r += ar * br - ai * bi
        dot_i += ar * bi + ai * br
    ar, ai = pair(alpha)
    br, bi = pair(beta)
    cr, ci = pair(c0)
    return complex(float(ar * dot_r - ai * dot_i + br * cr - bi * ci),
                   float(ar * dot_i + ai * dot_r + br * ci + bi * cr))


@pytest.mark.parametrize("algo", ["auto", "winograd", "smirnov"])
@pytest.mark.parametrize("complex_problem", [False, True])
def test_native_fastmm_matches_standard_bits(fastmm_ctx, algo, complex_problem):
    rng = np.random.default_rng(121)
    m, k, n = 19, 23, 37

    def dyadic(shape):
        real = rng.integers(-7, 8, size=shape) / 16.0
        if complex_problem:
            return real + 1j * (rng.integers(-7, 8, size=shape) / 16.0)
        return real

    a = np.asfortranarray(dyadic((m, k)))[:, ::-1]
    b_store = dyadic((k, n + 3))
    b = b_store[:, :n]
    if algo == "smirnov":
        c_alloc = np.asfortranarray(dyadic((m + 5, n)))
        c, padding = c_alloc[:m, :], c_alloc[m:, :]
    else:
        c_alloc = dyadic((m, n + 5))
        c, padding = c_alloc[:, :n], c_alloc[:, n:]
    pad_before = padding.copy()
    reference = np.array(c, order="C")
    alpha, beta = (-0.75 + 0.375j, 0.5 - 0.125j) if complex_problem else (-0.75, 0.5)
    standard = fastmm_ctx.zgemm if complex_problem else fastmm_ctx.gemm
    opts = {"algo": "2m", "imbalance_delta_bits": 0} if complex_problem else {}
    sample = [(i, j, _exact_entry(a, b, alpha, beta, c[i, j], i, j))
              for i, j in ((0, 0), (m // 2, n // 2), (m - 1, n - 1))]
    standard(np.ascontiguousarray(a), b, alpha=alpha, beta=beta, C=reference, s=16, backend="metal", **opts)
    out, info = fastmm_ctx.gemm_fastmm(a, b, algo=algo, s=16, alpha=alpha, beta=beta, C=c, return_info=True)
    assert out is c
    assert info["tensor_rank"] in (7, 40)
    assert info["algo_name"] in ("winograd", "smirnov")
    for i, j, expected in sample:
        assert c[i, j] == expected
    np.testing.assert_array_equal(_bits(c), _bits(reference))
    np.testing.assert_array_equal(_bits(padding), _bits(pad_before))


@pytest.mark.parametrize("complex_problem", [False, True])
def test_native_signed_zero_beta_ignores_fortran_c(fastmm_ctx, monkeypatch, complex_problem):
    dtype = np.complex128 if complex_problem else np.float64
    a = np.array([[1, 2], [3, 4], [5, 6]], dtype=dtype)
    b = np.array([[0, 1, 2], [2, 3, 4]], dtype=dtype)
    c = np.asfortranarray(np.full((3, 3), np.nan, dtype=dtype))
    beta = complex(-0.0, -0.0) if complex_problem else -0.0
    original_array = linalg.np.array

    def array_spy(source, *args, **kwargs):
        assert source is not c, "zero beta must not stage the initial C contents"
        return original_array(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(linalg.np, "array", array_spy)
        assert linalg.gemm_fastmm(a, b, ctx=fastmm_ctx, beta=beta, C=c) is c
    expected = np.array([[4, 7, 10], [8, 15, 22], [12, 23, 34]], dtype=dtype)
    np.testing.assert_array_equal(_bits(c), _bits(expected))
    out = linalg.gemm_fastmm(a, b, ctx=fastmm_ctx, beta=beta)
    np.testing.assert_array_equal(_bits(c), _bits(out))


@pytest.mark.parametrize("complex_problem", [False, True])
@pytest.mark.parametrize("where", ["A", "B", "C"])
def test_native_nonfinite_errors_preserve_c(fastmm_ctx, complex_problem, where):
    dtype = np.complex128 if complex_problem else np.float64
    a = np.ones((3, 3), dtype=dtype)
    b = a.copy()
    c = np.full((3, 3), 7, dtype=dtype, order="F" if where == "C" else "C")
    {"A": a, "B": b, "C": c}[where][0, 1] = np.nan if where != "B" else np.inf
    before = _bits(c).copy()
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        linalg.gemm_fastmm(a, b, ctx=fastmm_ctx, C=c, beta=1.0)
    np.testing.assert_array_equal(_bits(c), before)


@pytest.mark.parametrize("fast", [False, True])
def test_complex_late_nonfinite_during_transpose(fastmm_ctx, fast):
    """Concurrent A/C validation must finish before B residues can affect C."""
    n = 1024
    a = np.full((n, n), 1.0 + 0.25j)
    b = np.full_like(a, -0.125 + 0.5j)
    c = np.full_like(a, 3.0 - 4.0j)
    for operand, invalid in ((a, np.nan), (c, np.inf), (b, -np.inf)):
        saved = operand[-1, -1]
        operand[-1, -1] = invalid
        before = _bits(c).copy()
        for _ in range(3):
            with pytest.raises(RuntimeError, match=r"rc=-1"):
                if fast:
                    linalg.gemm_fastmm(a, b, C=c, beta=1.0, ctx=fastmm_ctx, s=18, algo="winograd")
                else:
                    fastmm_ctx.zgemm(a, b, C=c, beta=1.0, backend="metal", s=18, algo="2m")
            np.testing.assert_array_equal(_bits(c), before)
        operand[-1, -1] = saved
