"""ABI, validation, and Metal round trips for the MxP bindings."""

import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest

from metal_ozaki import mxp
from metal_ozaki.metal import MetalContext, metal_lib
from metal_ozaki.zgemm import Complex64


class NativeFunction:
    def __init__(self, body=None):
        self.body = body

    def __call__(self, *args):
        if self.body is not None:
            return self.body(*args)


def test_package_exports_solve_mxp():
    from metal_ozaki import solve_mxp

    assert solve_mxp is mxp.solve_mxp


@pytest.mark.parametrize(
    "prefix,family,scalar,options,info,options_size,info_size,solver_offset",
    [
        ("d", "mxp", ct.c_double, mxp.MxpOptions, mxp.MxpInfo, 80, 112, 36),
        ("z", "zmxp", Complex64, mxp.ZMxpOptions, mxp.ZMxpInfo, 88, 120, 40),
    ],
)
def test_mxp_abi(prefix, family, scalar, options, info, options_size, info_size, solver_offset):
    assert ct.sizeof(options) == options_size
    assert ct.sizeof(info) == info_size
    assert options.target_hpl_err.offset == 24
    assert options.solver_opts.offset == solver_offset
    assert info.final_hpl_err.offset == 40
    assert info.stage1_prec_used.offset == 96
    if prefix == "z":
        assert options.zgemm_mode.offset == 36
        assert info.gpu_3m_calls.offset == 112
        assert info.gpu_4m_calls.offset == 116

    symbols = {
        f"ozaki_{family}_options_init": NativeFunction(),
        f"ozaki_{family}_trim_workspace": NativeFunction(),
        f"ozaki_metal_{prefix}gesv_mxp": NativeFunction(),
        f"ozaki_metal_{prefix}posv_mxp": NativeFunction(),
    }
    # Each signature is independent of all the other symbols.
    for name, fn in symbols.items():
        mxp.bind_mxp(SimpleNamespace(**{name: fn}))
    p = ct.POINTER
    c_int = ct.c_int
    for op in ("gesv", "posv"):
        fn = symbols[f"ozaki_metal_{prefix}{op}_mxp"]
        assert fn.argtypes == [
            ct.c_void_p, c_int, c_int, p(scalar), c_int,
            p(scalar), c_int, p(options), p(info),
        ]
        assert fn.restype is c_int
    init = symbols[f"ozaki_{family}_options_init"]
    trim = symbols[f"ozaki_{family}_trim_workspace"]
    assert init.argtypes == [p(options)]
    assert trim.argtypes == [ct.c_void_p]
    assert init.restype is None
    assert trim.restype is None
    mxp.bind_mxp(SimpleNamespace())


@pytest.fixture
def mock_native(monkeypatch):
    lifecycle = []

    class Context:
        def __init__(self, ptr=17):
            self.ptr = ptr
            lifecycle.append("create")

        def _require_open(self):
            if self.ptr is None:
                raise RuntimeError("MetalContext is closed")
            return self.ptr

        def __enter__(self):
            return self

        def __exit__(self, *_):
            lifecycle.append("close")
            self.ptr = None

    lib = SimpleNamespace()
    monkeypatch.setattr(mxp._metal_mod, "MetalContext", Context)
    monkeypatch.setattr(mxp._metal_mod, "metal_lib", lambda: lib)
    return lib, Context, lifecycle


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("profile,backend", [("performance", 1), ("balanced", 0), ("background", 0)])
def test_desktop_profile_permits_budget_fallback(mock_native, dtype, profile, backend):
    lib, Context, _ = mock_native
    ctx = Context()
    ctx.profile = profile
    family, prefix = ("zmxp", "z") if dtype == np.complex128 else ("mxp", "d")

    def init(opts_arg):
        opts_arg._obj.solver_opts.trailing_backend = 1

    def solve(*args):
        assert args[-2]._obj.solver_opts.trailing_backend == backend
        return 0

    setattr(lib, f"ozaki_{family}_options_init", NativeFunction(init))
    setattr(lib, f"ozaki_metal_{prefix}gesv_mxp", NativeFunction(solve))
    rhs = np.ones(2, dtype=dtype)
    np.testing.assert_array_equal(mxp.solve_mxp(np.eye(2, dtype=dtype), rhs, ctx=ctx), rhs)


@pytest.mark.parametrize(
    "a_dtype,b_dtype,sym_pos,vector",
    [
        (np.float32, np.int16, False, True),
        (np.int32, np.float32, True, False),
        (np.complex64, np.float32, False, False),
        (np.float64, np.complex64, True, True),
    ],
)
def test_dispatch_fp8_actual_info_and_private_rhs(mock_native, a_dtype, b_dtype, sym_pos, vector):
    lib, Context, lifecycle = mock_native
    complex_input = any(np.dtype(dtype).kind == "c" for dtype in (a_dtype, b_dtype))
    expected_dtype = np.dtype(np.complex128 if complex_input else np.float64)
    prefix, family = ("z", "zmxp") if complex_input else ("d", "mxp")
    a = np.diag(np.array([1, 2, 3], dtype=a_dtype))
    b = np.arange(3 if vector else 15, dtype=b_dtype)
    if not vector:
        b = b.reshape(3, 5)[:, ::-1]
    b.flags.writeable = False
    a_before, b_before = a.copy(), b.copy()

    def init(opts_arg):
        opts_arg._obj.stage2_s = 10

    def solve(ptr, n, nrhs, a_p, lda, b_p, ldb, opts_arg, info_arg):
        assert ptr == 17
        assert (n, nrhs, lda, ldb) == (3, 1 if vector else 5, 3, 3)
        assert opts_arg._obj.stage2_s == 10
        assert opts_arg._obj.stage1_prec == 6
        assert opts_arg._obj.target_hpl_err == 0.003
        if complex_input:
            raw_b = ct.cast(b_p, ct.POINTER(ct.c_double))
            work = np.ctypeslib.as_array(raw_b, shape=(2 * n * nrhs,)).view(np.complex128)
        else:
            work = np.ctypeslib.as_array(b_p, shape=(n * nrhs,))
        assert work.ctypes.data != b.ctypes.data
        np.testing.assert_array_equal(work, b_before.ravel(order="F"))
        work[:] += 3
        info_arg._obj.stage_used = 2
        info_arg._obj.stage1_prec_used = 1
        info_arg._obj.final_hpl_err = 0.001
        return 0

    setattr(lib, f"ozaki_{family}_options_init", NativeFunction(init))
    op = "posv" if sym_pos else "gesv"
    # An old dylib with just the requested route is sufficient for this call.
    setattr(lib, f"ozaki_metal_{prefix}{op}_mxp", NativeFunction(solve))
    context = None if vector else Context()
    x, info = mxp.solve_mxp(
        a, b, ctx=context, sym_pos=np.bool_(sym_pos), prec="FP8",
        target_hpl_err=np.float64(0.003), return_info=np.bool_(True),
    )
    assert lifecycle == (["create", "close"] if vector else ["create"])
    if context is not None:
        assert context._require_open() == 17
    assert x.shape == b.shape
    assert x.dtype == expected_dtype
    assert info["stage_used"] == 2
    assert info["stage1_prec_used"] == 1
    assert info["final_hpl_err"] == 0.001
    np.testing.assert_array_equal(x, b_before + 3)
    np.testing.assert_array_equal(a, a_before)
    np.testing.assert_array_equal(b, b_before)


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        ({"sym_pos": 1}, TypeError, "sym_pos"),
        ({"return_info": 0}, TypeError, "return_info"),
        ({"prec": True}, TypeError, "prec"),
        ({"prec": 6}, TypeError, "prec"),
        ({"prec": "fp128"}, ValueError, "prec"),
        ({"target_hpl_err": True}, TypeError, "target_hpl_err"),
        ({"target_hpl_err": np.bool_(False)}, TypeError, "target_hpl_err"),
        ({"target_hpl_err": "0.01"}, TypeError, "target_hpl_err"),
        ({"target_hpl_err": 0}, ValueError, "target_hpl_err"),
        ({"target_hpl_err": -0.1}, ValueError, "target_hpl_err"),
        ({"target_hpl_err": np.nan}, ValueError, "target_hpl_err"),
        ({"target_hpl_err": np.inf}, ValueError, "target_hpl_err"),
        ({"target_hpl_err": 10**1000}, ValueError, "target_hpl_err"),
        ({"ctx": object()}, TypeError, "ctx"),
    ],
)
def test_option_validation_precedes_native_calls(mock_native, kwargs, error, match):
    _, _, lifecycle = mock_native
    with pytest.raises(error, match=match):
        mxp.solve_mxp(np.eye(2), [1, 2], **kwargs)
    assert lifecycle == []


@pytest.mark.parametrize(
    "a,b,sym_pos,error",
    [
        (np.ones((2, 3)), [1, 2], False, ValueError),
        (np.eye(2), [1, 2, 3], False, ValueError),
        (np.eye(2), np.ones((2, 1, 1)), False, ValueError),
        ([[2, False], [0, 3]], [1, 2], False, TypeError),
        (np.eye(2), [1, np.bool_(True)], False, TypeError),
        (np.eye(2), np.array([True, False]), False, TypeError),
        (np.eye(2, dtype=object), [1, 2], False, TypeError),
        (np.eye(2), ["1", "2"], False, TypeError),
        ([[1, np.nan], [0, 1]], [1, 2], False, ValueError),
        ([[1, 0], [complex(0, np.inf), 1]], [1, 2], True, ValueError),
        ([[1, 0], [0, np.nan]], [1, 2], True, ValueError),
        (np.eye(2), [1, np.inf], True, ValueError),
    ],
)
def test_input_validation_precedes_native_calls(mock_native, a, b, sym_pos, error):
    _, _, lifecycle = mock_native
    with pytest.raises(error):
        mxp.solve_mxp(a, b, sym_pos=sym_pos)
    assert lifecycle == []


@pytest.mark.parametrize("sym_pos", [False, True])
def test_alias_rejected_before_dtype_and_fortran_copies(mock_native, sym_pos):
    _, _, lifecycle = mock_native
    a = np.eye(4, dtype=np.float32)[::-1, ::-1]
    with pytest.raises(ValueError, match="overlap|alias|share"):
        mxp.solve_mxp(a, a[:, 0], sym_pos=sym_pos)
    assert lifecycle == []


def test_rhs_int32_limit_precedes_native_call(mock_native):
    _, _, lifecycle = mock_native
    b = np.broadcast_to(np.uint8(1), (2, 1 << 31))
    with pytest.raises(ValueError, match="column count"):
        mxp.solve_mxp(np.eye(2), b)
    assert lifecycle == []


def test_closed_context_and_missing_symbols(mock_native):
    lib, Context, lifecycle = mock_native
    with pytest.raises(RuntimeError, match="closed"):
        mxp.solve_mxp(np.eye(1), [1], ctx=Context(None))
    with pytest.raises(NotImplementedError, match="ozaki_metal_zgesv_mxp"):
        mxp.solve_mxp(np.eye(1), [1j])
    lib.ozaki_metal_dgesv_mxp = NativeFunction()
    with pytest.raises(NotImplementedError, match="ozaki_mxp_options_init"):
        mxp.solve_mxp(np.eye(1), [1])
    assert lifecycle == ["create"]


@pytest.mark.parametrize(
    "sym_pos,rc,error,match",
    [
        (False, 2, np.linalg.LinAlgError, "pivot 2"),
        (True, 2, np.linalg.LinAlgError, "minor 2"),
        (False, -2, MemoryError, "workspace"),
        (False, -1, RuntimeError, "rc=-1"),
    ],
)
def test_native_error_closes_temporary_context_and_keeps_b(mock_native, sym_pos, rc, error, match):
    lib, _, lifecycle = mock_native
    lib.ozaki_mxp_options_init = NativeFunction()

    def solve(ptr, n, nrhs, a_p, lda, b_p, ldb, opts_arg, info_arg):
        b_p[0] = 42
        return rc

    op = "posv" if sym_pos else "gesv"
    setattr(lib, f"ozaki_metal_d{op}_mxp", NativeFunction(solve))
    b = np.array([1.0, 2.0])
    with pytest.raises(error, match=match):
        mxp.solve_mxp(np.eye(2), b, sym_pos=sym_pos)
    assert lifecycle == ["create", "close"]
    np.testing.assert_array_equal(b, [1.0, 2.0])


@pytest.fixture(scope="module")
def native_ctx():
    try:
        lib = metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Metal library unavailable: {exc}")
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")
    mxp.bind_mxp(lib)
    with MetalContext() as ctx:
        yield ctx, lib


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("sym_pos", [False, True])
@pytest.mark.parametrize("nrhs", [1, 5])
def test_native_m2_roundtrip(native_ctx, complex_input, sym_pos, nrhs):
    ctx, lib = native_ctx
    prefix = "z" if complex_input else "d"
    op = "posv" if sym_pos else "gesv"
    if not hasattr(lib, f"ozaki_metal_{prefix}{op}_mxp"):
        pytest.skip("native MxP symbol unavailable")

    lower = np.array([[4, 0, 0], [1, 3, 0], [0, -1, 5]], dtype=np.float64)
    if complex_input:
        lower = lower.astype(np.complex128)
        lower[2, 0] += 0.5j
        lower[1, 0] -= 1j
    if sym_pos:
        a = lower + np.tril(lower, k=-1).conj().T
        stored_a = a.copy()
        stored_a[np.triu_indices(3, k=1)] = np.nan
    else:
        a = lower.copy()
        a[0, 2] = -1
        stored_a = a
    stored_a.flags.writeable = False

    expected = np.arange(1, 1 + 3 * nrhs, dtype=np.float64).reshape(3, nrhs) / 8
    if complex_input:
        expected = expected + 0.25j * expected[::-1]
    if nrhs == 1:
        expected = expected[:, 0]
    b = a @ expected
    a_bytes, b_bytes = stored_a.tobytes(), b.tobytes()
    if nrhs == 1:
        x, info = mxp.solve_mxp(stored_a, b, ctx=ctx, sym_pos=sym_pos, prec="fp16", return_info=True)
    else:
        x, info = ctx.solve_mxp(stored_a, b, sym_pos=sym_pos, prec="fp16", return_info=True)
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-13)
    assert x.shape == b.shape
    assert x.dtype == expected.dtype
    assert info["stage_used"] == 1
    assert info["stage1_prec_used"] == 1
    # The native Stage 1 solver uses a 1 / N tolerance floor at this size.
    assert 0.0 <= info["final_hpl_err"] <= 1 / a.shape[0]
    assert stored_a.tobytes() == a_bytes
    assert b.tobytes() == b_bytes
    trim_name = "ozaki_zmxp_trim_workspace" if complex_input else "ozaki_mxp_trim_workspace"
    trim = getattr(lib, trim_name, None)
    if trim is not None:
        trim(ctx._require_open())


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("sym_pos", [False, True])
def test_native_singular_lapack_info(native_ctx, complex_input, sym_pos):
    ctx, lib = native_ctx
    prefix = "z" if complex_input else "d"
    op = "posv" if sym_pos else "gesv"
    if not hasattr(lib, f"ozaki_metal_{prefix}{op}_mxp"):
        pytest.skip("native MxP symbol unavailable")
    dtype = np.complex128 if complex_input else np.float64
    a = np.diag(np.array([1.0, 0.0], dtype=dtype))
    b = np.ones(2, dtype=dtype)
    with pytest.raises(np.linalg.LinAlgError, match="minor 2" if sym_pos else "pivot 2"):
        ctx.solve_mxp(a, b, sym_pos=sym_pos, prec="stage3")
    np.testing.assert_array_equal(b, [1, 1])
