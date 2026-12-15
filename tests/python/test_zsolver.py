"""ABI, validation, and native round trips for the complex solver bindings."""

import ctypes as ct

import numpy as np
import pytest

from _binding_checks import NativeFunction, check_signatures
from metal_ozaki import _abi as abi, _validation as validation, linalg
from metal_ozaki._abi import Complex64


def test_complex_solver_abi():
    options = abi.ZSolverOptions
    profile = abi.ZSolverProfile
    ir_options = abi.ZIROptions
    ir_info = abi.ZIRInfo
    assert tuple(map(ct.sizeof, (options, profile, ir_options, ir_info))) == (48, 88, 80, 152)
    assert options.pad0.offset == 44
    assert profile.trailing_gpu_calls.offset == 56
    assert profile.fell_back_4m_calls.offset == 80
    assert ir_options.s_factor.offset == 48
    assert ir_options.target_hpl_err.offset == 64
    assert ir_options.use_gpu_residual.offset == 72
    assert ir_info.final_hpl_err.offset == 40
    assert ir_info.iterations.offset == 48
    assert ir_info.factor_profile.offset == 64

    i = ct.c_int
    p = ct.POINTER
    ctx = ct.c_void_p
    matrix = (p(Complex64), i)
    signatures = {
        "ozaki_zsolver_options_init": ([p(options)], None),
        "ozaki_zir_options_init": ([p(ir_options)], None),
        "ozaki_metal_zgetrf": ([ctx, i, i, *matrix, p(i), p(options), p(i), p(profile)], i),
        "ozaki_metal_zgetrs": ([i, i, *matrix, p(i), *matrix], i),
        "ozaki_metal_zpotrf": ([ctx, i, *matrix, p(options), p(i), p(profile)], i),
        "ozaki_metal_zpotrs": ([i, i, *matrix, *matrix], i),
        "ozaki_metal_zgesv_ir": ([ctx, i, i, *matrix, *matrix, p(ir_options), p(ir_info)], i),
        "ozaki_metal_zposv_ir": ([ctx, i, i, *matrix, *matrix, p(ir_options), p(ir_info)], i),
    }
    check_signatures(abi.bind_solver, signatures)


@pytest.mark.parametrize(
    "a_dtype,b_dtype,vector,expected_dtype",
    [
        (">f4", ">i4", True, np.float64),
        (np.uint16, ">c8", False, np.complex128),
        (">c16", np.int32, True, np.complex128),
    ],
)
def test_solve_input_dtype_inference_and_private_rhs(a_dtype, b_dtype, vector, expected_dtype):
    a = np.array([[4, 1], [2, 3]], dtype=a_dtype)
    b = np.array([5, 6] if vector else [[5, 6], [7, 8]], dtype=b_dtype)
    a_f, b_f, vector_rhs = validation._prepare_solve_inputs(a, b, sym_pos=False)

    assert a_f.dtype == b_f.dtype == np.dtype(expected_dtype)
    assert a_f.flags.f_contiguous and b_f.flags.f_contiguous
    assert a_f.flags.aligned and b_f.flags.aligned
    assert not np.shares_memory(b_f, b)
    assert vector_rhs is vector
    np.testing.assert_array_equal(a_f, a)
    np.testing.assert_array_equal(b_f, b[:, None] if vector else b)


@pytest.mark.parametrize(
    "a,b,sym_pos,dtype,error,message",
    [
        ([[1, True], [1, 2]], [1, 2], False, None, TypeError, "A.*bool"),
        ([[1, 0], [0, 1]], [1, np.bool_(True)], False, None, TypeError, "b.*bool"),
        (np.ones((2, 2), dtype=bool), [1, 2], False, None, TypeError, "A.*bool"),
        (np.eye(2, dtype=object), [1, 2], False, None, TypeError, "A.*dtype"),
        (np.eye(2), bytearray(b"ab"), False, None, TypeError, "b.*numeric"),
        (np.eye(2, dtype=np.complex64), [1, 2], False, np.float64, TypeError, "A.*complex"),
        (np.eye(2), [1j, 2], False, np.float64, TypeError, "b.*complex"),
        (np.eye(2), [1, 2], 1, None, TypeError, "sym_pos.*bool"),
        (np.ones((2, 3)), [1, 2], False, None, ValueError, "square matrix"),
        (np.empty((0, 0)), [], False, None, ValueError, "A dimension"),
        (np.eye(2), [1], False, None, ValueError, "b row count"),
        (np.eye(2), np.empty((2, 0)), False, None, ValueError, "b column count"),
        (np.eye(2), np.ones((2, 1, 1)), False, None, ValueError, "1D or 2D"),
        (np.eye(2), [np.inf, 1], False, None, ValueError, "b.*finite"),
        ([[1, np.nan], [0, 1]], [1, 2], False, None, ValueError, "A.*finite"),
        ([[1, 0], [np.inf, 1]], [1, 2], True, None, ValueError, "A lower triangle.*finite"),
        ([[1j, 0], [0, 1]], [1, 2], True, None, ValueError, "real diagonal"),
        ([[np.nan, 0], [0, 1]], [1, 2], True, None, ValueError, "A lower triangle.*finite"),
    ],
)
def test_invalid_solve_inputs(a, b, sym_pos, dtype, error, message):
    with pytest.raises(error, match=message):
        validation._prepare_solve_inputs(a, b, sym_pos=sym_pos, dtype=dtype)


def test_alias_rejected_before_different_dtype_and_order_copies():
    memory = np.arange(20, dtype=np.int32)
    a = memory[:12].reshape(3, 4)[:, :3]
    b = memory[1:7:2].view(np.uint32)
    with pytest.raises(ValueError, match="must not overlap"):
        validation._prepare_solve_inputs(a, b, sym_pos=False, dtype=np.complex128)


def test_oversized_broadcast_solve_input_is_rejected_without_copy():
    large = np.iinfo(np.int32).max + 1
    with pytest.raises(ValueError, match="A dimension"):
        a = np.broadcast_to(np.uint8(1), (large, large))
        validation._prepare_solve_inputs(a, [], sym_pos=False)
    with pytest.raises(ValueError, match="b column count"):
        validation._prepare_solve_inputs(np.eye(1), np.broadcast_to(1, (1, large)), sym_pos=False)


@pytest.fixture
def fake_solver(mock_native):
    library, context, _ = mock_native
    library.ozaki_zsolver_options_init = NativeFunction()
    library.ozaki_zir_options_init = NativeFunction()
    return library, context


@pytest.mark.parametrize("solve", [linalg.zlu_factor, linalg.zcholesky, linalg.zsolve])
def test_invalid_context_is_rejected_before_preparing_input(fake_solver, solve):
    _, Context = fake_solver

    class UnreadableInput:
        def __array__(self, dtype=None, copy=None):
            pytest.fail("array inspected before context validation")

    args = (UnreadableInput(),)
    if solve is linalg.zsolve:
        args += ([1, 2],)
    with pytest.raises(TypeError, match="ctx must be a MetalContext"):
        solve(*args, ctx=object())
    with pytest.raises(RuntimeError, match="MetalContext is closed"):
        solve(*args, ctx=Context(None))


@pytest.mark.parametrize("target", [0, -1, np.inf, np.nan, 10**1000],
                         ids=["zero", "negative", "infinite", "nan", "overflow"])
def test_target_hpl_err_requires_finite_positive_value(fake_solver, target):
    lib, _ = fake_solver
    lib.ozaki_metal_zgesv_ir = NativeFunction(lambda *_: pytest.fail("called with invalid tolerance"))
    with pytest.raises(ValueError, match="target_hpl_err must be finite and positive"):
        linalg.zsolve(np.eye(2), [1, 2], target_hpl_err=target)


def test_lu_factor_marshals_private_input_and_positive_info(fake_solver):
    lib, context = fake_solver
    a = np.array([[0, 1j], [0, 3]], dtype=np.complex128, order="F")
    saved = a.copy()
    calls = []

    def getrf(ctx, m, n, ptr, lda, piv, opts, out_info, profile):
        calls.append(ctx)
        assert (m, n, lda) == (2, 2, 2)
        assert opts._obj.nb == 16
        assert opts._obj.scale_mode == 1
        assert opts._obj.zgemm_algo == 1
        assert ptr[2].im == 1
        ptr[2].im = 9
        piv[0], piv[1] = 1, 1
        out_info._obj.value = 1
        profile._obj.actual_s = 18
        return 1

    lib.ozaki_metal_zgetrf = NativeFunction(getrf)
    result = linalg.zlu_factor(a, ctx=context(23), nb=16, scale_mode=1, zgemm_algo="2m")
    assert calls == [23]
    assert set(result) == {"lu", "ipiv", "info", "profile"}
    assert result["info"] == 1
    assert result["lu"][0, 1] == 9j
    assert result["profile"]["actual_s"] == 18
    np.testing.assert_array_equal(result["ipiv"], [1, 1])
    np.testing.assert_array_equal(a, saved)

    with pytest.raises(RuntimeError, match="MetalContext is closed"):
        linalg.zlu_factor(a, ctx=context(None))
    assert calls == [23]


@pytest.mark.parametrize("sym_pos,vector", [(False, True), (True, False)])
def test_ir_dispatch_rhs_layout_info_and_errors(fake_solver, sym_pos, vector):
    lib, context = fake_solver
    a = np.array([[2, np.nan if sym_pos else 0], [1j, 3]], dtype=np.complex128, order="F")
    b = np.array([2j, 4] if vector else [[2j, 3], [4, 5]], dtype=np.complex128)
    saved = b.copy()
    points = [0]

    def solve(ctx, n, nrhs, matrix, lda, rhs, ldb, opts, info):
        assert (ctx, n, nrhs, lda, ldb) == (17, 2, 1 if vector else 2, 2, 2)
        assert matrix[1].im == 1
        if sym_pos:
            assert np.isnan(matrix[2].re)
        else:
            assert matrix[2].re == 0
        assert rhs[0].im == 2
        rhs[0].re = 7
        assert opts._obj.s_factor == 12
        assert opts._obj.s_fallback == 18
        assert opts._obj.max_iters == 5
        assert opts._obj.target_hpl_err == 0.002
        assert opts._obj.use_gpu_residual == 1
        info._obj.final_hpl_err = 0.0003
        info._obj.used_s_factor = 12
        info._obj.factor_profile.actual_panel_backend = 2
        return points[0]

    attr = "ozaki_metal_zposv_ir" if sym_pos else "ozaki_metal_zgesv_ir"
    setattr(lib, attr, NativeFunction(solve))
    kwargs = dict(ctx=context(17), sym_pos=sym_pos, s=12, s_fallback=18, max_iters=5,
                  target_hpl_err=0.002, use_gpu_residual=True, return_info=True)
    x, info = linalg.zsolve(a, b, **kwargs)
    assert x.shape == b.shape
    assert x.flat[0] == 7 + 2j
    assert info["final_hpl_err"] == 0.0003
    assert info["used_s_factor"] == 12
    assert info["factor_profile"]["actual_panel_backend_name"] == "cpu_neon"
    np.testing.assert_array_equal(b, saved)

    points[0] = 2
    with pytest.raises(np.linalg.LinAlgError, match="info=2"):
        linalg.zsolve(a, b, **kwargs)
    points[0] = -2
    with pytest.raises(RuntimeError, match="rc=-2"):
        linalg.zsolve(a, b, **kwargs)
    np.testing.assert_array_equal(b, saved)


def test_older_library_and_invalid_options(fake_solver):
    lib, _ = fake_solver
    a = np.eye(2)
    b = [1, 2]
    with pytest.raises(NotImplementedError, match="ozaki_metal_zgetrf"):
        linalg.zlu_factor(a)
    with pytest.raises(NotImplementedError, match="ozaki_metal_zposv_ir"):
        linalg.zsolve(a, b, sym_pos=True)
    lib.ozaki_metal_zgetrf = NativeFunction(lambda *_: pytest.fail("called with invalid options"))
    lib.ozaki_metal_zgesv_ir = lib.ozaki_metal_zgetrf
    with pytest.raises(TypeError, match="nb"):
        linalg.zlu_factor(a, nb=True)
    with pytest.raises(ValueError, match="panel_backend"):
        linalg.zlu_factor(a, panel_backend="openblas")
    with pytest.raises(ValueError, match="open MetalContext"):
        linalg.zlu_factor(a, trailing_backend="metal")
    with pytest.raises(ValueError, match="s_fallback"):
        linalg.zsolve(a, b, s_fallback=14)
    with pytest.raises(TypeError, match="s_factor"):
        linalg.zsolve(a, b, s_factor=np.bool_(True))
    with pytest.raises(ValueError, match="different moduli"):
        linalg.zsolve(a, b, s=10, s_factor=11)
    with pytest.raises(ValueError, match="target_hpl_err"):
        linalg.zsolve(a, b, target_hpl_err=np.inf)

    del lib.ozaki_zsolver_options_init
    with pytest.raises(NotImplementedError, match="ozaki_zsolver_options_init"):
        linalg.zlu_factor(a)


@pytest.fixture
def native_solver():
    try:
        lib = abi.metal_lib()
    except (RuntimeError, OSError) as exc:
        pytest.skip(str(exc))
    if not hasattr(lib, "ozaki_metal_zgesv_ir"):
        pytest.skip("Native library does not export the complex solver")
    abi.bind_solver(lib)
    return lib


@pytest.mark.parametrize("sym_pos", [False, True])
def test_native_factor_backsolve_and_iterative_refinement(native_solver, sym_pos):
    # Nontrivial complex pivots, and an unrelated Hermitian fixture with poisoned upper storage.
    if sym_pos:
        q = np.array([[2, 1j, 0], [1 + 2j, 2, -1j], [0, 1 - 1j, 1]])
        truth = q @ q.conj().T + 2 * np.eye(3)
        np.fill_diagonal(truth, truth.diagonal().real)
        a = np.array(truth, order="F")
        strict_upper = np.triu_indices(3, k=1)
        a[strict_upper] = [complex(np.nan, np.inf), complex(-np.inf, -0.0), complex(-0.0, np.nan)]
    else:
        truth = np.array([[0, 1 + 2j, 3], [8 - 1j, -1j, 1], [3 + 1j, 2, 1 - 2j]])
        a = np.array(truth, order="F")
    b = np.array([[1j, 2], [3, 4 - 1j], [5 + 2j, 6]], order="F")
    saved_a = a.tobytes(order="F")
    saved_b = b.tobytes(order="F")
    result = (linalg.zcholesky if sym_pos else linalg.zlu_factor)(
        a, panel_backend="cpu_neon", trailing_backend="cpu_neon",
    )
    assert result["info"] == 0
    assert result["profile"]["actual_panel_backend_name"] == "cpu_neon"

    rhs = b.copy(order="F")
    arg = rhs.ctypes.data_as(ct.POINTER(Complex64))
    if sym_pos:
        factor = result["L"]
        lower = np.tril(factor)
        np.testing.assert_allclose(lower @ lower.conj().T, truth, atol=5e-14, rtol=1e-14)
        assert factor[strict_upper].tobytes() == a[strict_upper].tobytes()
        rc = native_solver.ozaki_metal_zpotrs(3, 2, factor.ctypes.data_as(ct.POINTER(Complex64)),
                                             3, arg, 3)
    else:
        factor, piv = result["lu"], result["ipiv"]
        permuted = truth.copy()
        for row, pivot in enumerate(piv):
            permuted[[row, pivot], :] = permuted[[pivot, row], :]
        assert piv[0] == 1
        np.testing.assert_allclose((np.tril(factor, -1) + np.eye(3)) @ np.triu(factor),
                                   permuted, atol=5e-14, rtol=1e-14)
        rc = native_solver.ozaki_metal_zgetrs(3, 2, factor.ctypes.data_as(ct.POINTER(Complex64)),
                                             3, piv.ctypes.data_as(ct.POINTER(ct.c_int)), arg, 3)
    assert rc == 0
    np.testing.assert_allclose(truth @ rhs, b, atol=3e-14, rtol=1e-14)

    x, info = linalg.zsolve(a, b, sym_pos=sym_pos, return_info=True)
    assert x.shape == b.shape
    assert x.dtype == np.complex128 and x.flags.f_contiguous
    np.testing.assert_allclose(truth @ x, b, atol=3e-14, rtol=1e-14)

    options = abi.ZIROptions()
    native_solver.ozaki_zir_options_init(ct.byref(options))
    options.solver_opts.trailing_backend = 0
    native_info = abi.ZIRInfo()
    native_x = b.copy(order="F")
    ir = native_solver.ozaki_metal_zposv_ir if sym_pos else native_solver.ozaki_metal_zgesv_ir
    rc = ir(None, 3, 2, a.ctypes.data_as(ct.POINTER(Complex64)), 3,
            native_x.ctypes.data_as(ct.POINTER(Complex64)), 3,
            ct.byref(options), ct.byref(native_info))
    assert rc == 0
    assert x.tobytes(order="F") == native_x.tobytes(order="F")
    assert 0 <= info["final_hpl_err"] == native_info.final_hpl_err < 0.05

    v = linalg.zsolve(a, b[:, 0], sym_pos=sym_pos)
    assert v.shape == (3,)
    np.testing.assert_allclose(v, x[:, 0], atol=3e-14, rtol=1e-14)
    assert a.tobytes(order="F") == saved_a
    assert b.tobytes(order="F") == saved_b


@pytest.mark.parametrize("sym_pos", [False, True])
def test_native_factor_info_and_solve_errors(native_solver, sym_pos):
    a = np.diag([2, -1 if sym_pos else 0]).astype(np.complex128)
    b = np.array([1, 2j])
    factor = linalg.zcholesky if sym_pos else linalg.zlu_factor
    assert factor(a)["info"] == 2
    with pytest.raises(np.linalg.LinAlgError, match="info=2"):
        linalg.zsolve(a, b, sym_pos=sym_pos)


@pytest.mark.parametrize("value", [np.nan, -np.inf, -1.0, 0.0])
def test_complex_cholesky_preserves_one_based_pivot_info(native_solver, value):
    a = np.diag([1.0, value, 1.0]).astype(np.complex128)
    saved = a.tobytes()
    options = dict(panel_backend="cpu_neon", trailing_backend="cpu_neon")
    for factor in (linalg.cholesky, linalg.zcholesky):
        assert factor(a, **options)["info"] == 2
        assert a.tobytes() == saved
    if not np.isfinite(value):
        with pytest.raises(ValueError, match="lower triangle.*finite"):
            linalg.zsolve(a, np.ones(3), sym_pos=True, **options)


@pytest.mark.parametrize("where,value,message", [
    ((1, 1), complex(np.inf, 0), "positive infinity"),
    ((1, 1), 1 + 1j, "real diagonal"),
    ((1, 1), complex(-np.inf, np.nan), "real diagonal"),
    ((1, 0), complex(np.nan, 0), "lower triangle.*finite"),
    ((1, 0), complex(0, -np.inf), "lower triangle.*finite"),
])
def test_complex_cholesky_keeps_active_input_validation(native_solver, where, value, message):
    a = np.eye(2, dtype=np.complex128)
    a[where] = value
    with pytest.raises(ValueError, match=message):
        linalg.zcholesky(a, panel_backend="cpu_neon", trailing_backend="cpu_neon")
