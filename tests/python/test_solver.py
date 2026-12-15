"""Hybrid LU & Cholesky Python ABI, metrics, validation, and live solver tests."""

from __future__ import annotations

import ctypes as ct
import math
import os

import numpy as np
import pytest

from metal_ozaki._abi import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_CHOL_GPU_DSYRK,
    OZAKI_CRT_LIMB16,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    SolverOptions,
    SolverProfile,
    bind_solver,
    report_solver_profile,
)
from metal_ozaki import linalg as solver_mod
from metal_ozaki._validation import alloc_page_aligned_col_major
from _binding_checks import (
    check_layout, check_no_asserts, check_signatures, extract_struct,
    ptr_addr, recording_context, run_optimized,
)
from _solver_helpers import (
    cholesky_solve_metrics,
    hybrid_cholesky_factor,
    hybrid_cholesky_solve,
    hybrid_lu_factor,
    hybrid_lu_solve,
    lu_solve_metrics,
    make_lu_matrix,
    make_spd_matrix,
    solver_available,
)

requires_solver = pytest.mark.skipif(
    not solver_available(),
    reason="Missing real solver symbols or Metal device",
)


def _mock_solver_env(monkeypatch, *, with_solver=True, dgetrf_rc=0, dgetrs_rc=0,
                     dpotrf_rc=0, dpotrs_rc=0, hook=None):
    symbols = {
        "ozaki_metal_dgetrf": dgetrf_rc,
        "ozaki_dgetrs": dgetrs_rc,
        "ozaki_metal_dpotrf": dpotrf_rc,
        "ozaki_dpotrs": dpotrs_rc,
    } if with_solver else {}

    def bind(lib):
        if with_solver:
            lib.ozaki_solver_options_init = lambda opts: None
            lib.ozaki_dgetrs_with_backend = lambda *args: lib.ozaki_dgetrs(*args[:-1])
            lib.ozaki_dpotrs_with_backend = lambda *args: lib.ozaki_dpotrs(*args[:-1])
        bind_solver(lib)

    def initialize(name, args):
        if name == "ozaki_metal_dgetrf":
            for i in range(args[1]):
                args[4][i] = i
        if hook:
            hook(name, args)

    return recording_context(monkeypatch, symbols, pointer=0x13572468, bind=bind, hook=initialize)


def test_solver_options_and_profile_layout():
    check_layout(SolverOptions, 44, 4,
                 (4, "nb s scale_mode crt_mode panel_backend trailing_backend lookahead "
                     "chol_mode syrk_leaf gpu_min_trailing tile_swizzle_log2"))
    check_layout(SolverProfile, 80, 8,
                 (8, "total_ms cpu_panel_ms cpu_swap_ms cpu_trsm_ms gpu_trailing_ms "
                     "cpu_diag_syrk_ms lookahead_overlap_ms"),
                 (4, "trailing_gpu_calls trailing_cpu_calls effective_nb actual_panel_backend "
                     "actual_trailing_backend nocopy_active"))


def test_bind_solver_hasattr_guards_and_exact_signatures(monkeypatch):
    p, i, handle = ct.POINTER, ct.c_int, ct.c_void_p
    matrix = [p(ct.c_double), i]
    opts, profile = p(SolverOptions), p(SolverProfile)
    check_signatures(bind_solver, {
        "ozaki_solver_options_init": ([opts], None),
        "ozaki_metal_dgetrf": ([handle, i, *matrix, p(i), opts, profile], i),
        "ozaki_dgetrs": ([i, i, *matrix, p(i), *matrix], i),
        "ozaki_dgetrs_with_backend": ([i, i, *matrix, p(i), *matrix, i], i),
        "ozaki_metal_dpotrf": ([handle, i, *matrix, opts, profile], i),
        "ozaki_dpotrs": ([i, i, *matrix, *matrix], i),
        "ozaki_dpotrs_with_backend": ([i, i, *matrix, *matrix, i], i),
    })


def test_solver_availability(monkeypatch):
    # solver_available() handles missing library, missing symbols, and full symbols cleanly.
    with _mock_solver_env(monkeypatch, with_solver=False):
        assert solver_available() is False
    with _mock_solver_env(monkeypatch):
        assert solver_available() is True

    def _missing_lib():
        raise FileNotFoundError("no dylib")

    with monkeypatch.context() as mp:
        mp.setattr("metal_ozaki._abi.metal_lib", _missing_lib)
        assert solver_available() is False


def test_page_aligned_and_unaligned_col_major_allocator():
    ps = os.sysconf("SC_PAGESIZE")
    for n in (1, 17, 32, 64, 65, 193, 256, 385, 512):
        rng = np.random.default_rng(100 + n)
        A = rng.standard_normal((n, n))

        w_al, lda_al, raw_al = alloc_page_aligned_col_major(A, page_align=True)
        assert raw_al is not None
        assert lda_al >= n
        assert w_al.shape == (lda_al, n)
        assert w_al.strides == (8, lda_al * 8)
        assert w_al.ctypes.data % ps == 0
        span_al = lda_al * n * 8
        assert span_al >= ps and span_al % ps == 0
        assert np.array_equal(w_al[:n, :n], A)
        if lda_al > n:
            assert np.all(w_al[n:, :] == 0.0)
        if n in (64, 256, 512):
            assert lda_al == n

        w_un, lda_un, raw_un = alloc_page_aligned_col_major(A, page_align=False)
        assert raw_un is not None
        assert lda_un == n
        assert w_un.shape == (n, n)
        assert w_un.strides == (8, n * 8)
        assert w_un.ctypes.data % 8 == 0
        assert w_un.ctypes.data % ps != 0
        assert np.array_equal(w_un, A)

    # N == 0 edge case returns empty (0, 0) with lda == 1.
    w0, lda0, raw0 = alloc_page_aligned_col_major(np.empty((0, 0)), page_align=True)
    assert w0.shape == (0, 0) and lda0 == 1 and raw0 is None


@pytest.fixture
def recorded_solver(monkeypatch):
    page_size = os.sysconf("SC_PAGESIZE")

    def profile_for_factor(name, args):
        if name not in ("ozaki_metal_dgetrf", "ozaki_metal_dpotrf"):
            return
        p = extract_struct(args[-1], SolverProfile)
        p.total_ms, p.cpu_panel_ms, p.cpu_swap_ms, p.cpu_trsm_ms = 12.5, 2.0, 0.5, 1.0
        p.gpu_trailing_ms, p.cpu_diag_syrk_ms, p.lookahead_overlap_ms = 8.0, 0.75, 1.25
        p.trailing_gpu_calls, p.trailing_cpu_calls, p.effective_nb = 3, 1, 64
        p.actual_panel_backend = OZAKI_BACKEND_CPU_NEON
        p.actual_trailing_backend = OZAKI_BACKEND_METAL
        n, address, lda = args[1], ptr_addr(args[2]), args[3]
        span = lda * n * 8
        p.nocopy_active = int(n > 0 and address % page_size == 0 and
                              span >= page_size and span % page_size == 0)

    with _mock_solver_env(monkeypatch, hook=profile_for_factor) as (mock_ctx, _, calls):
        yield mock_ctx, calls


def test_lu_marshals_page_alignment_and_options(recorded_solver):
    mock_ctx, calls = recorded_solver
    ps = os.sysconf("SC_PAGESIZE")
    A = np.eye(5)
    result = hybrid_lu_factor(
        mock_ctx, A, nb=64, s=18, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
        panel_backend="accelerate", trailing_backend="metal", lookahead=False,
        gpu_min_trailing=32, tile_swizzle_log2=2, page_align=True,
    )
    assert result["info"] == 0
    assert result["lu"].shape == (5, 5)
    assert result["ipiv"].shape == (5,) and result["ipiv"].dtype == np.int32
    assert result["profile"]["nocopy_active"] == 1
    assert result["profile"]["actual_panel_backend_name"] == "cpu_neon"
    assert result["profile"]["actual_trailing_backend_name"] == "metal"
    assert len(calls) == 1 and calls[0][0] == "ozaki_metal_dgetrf"
    opts = extract_struct(calls[0][1][5], SolverOptions)
    assert opts.nb == 64 and opts.s == 18
    assert opts.scale_mode == OZAKI_SCALE_ACCU and opts.crt_mode == OZAKI_CRT_LIMB16
    assert opts.panel_backend == OZAKI_BACKEND_ACCELERATE
    assert opts.trailing_backend == OZAKI_BACKEND_METAL
    assert opts.lookahead == 0 and opts.gpu_min_trailing == 32 and opts.tile_swizzle_log2 == 2
    assert ptr_addr(calls[0][1][2]) % ps == 0

    # LU factor: page_align=False hits unaligned pointer, and default panel_backend is AUTO (0).
    calls.clear()
    res_lu_un = hybrid_lu_factor(mock_ctx, A, page_align=False)
    assert res_lu_un["profile"]["nocopy_active"] == 0
    assert ptr_addr(calls[0][1][2]) % ps != 0
    assert extract_struct(calls[0][1][5], SolverOptions).panel_backend == OZAKI_BACKEND_AUTO


def test_factor_panel_backend_aliases(recorded_solver):
    mock_ctx, calls = recorded_solver
    A = np.eye(5)
    for values, expected in (
        (("auto", "AUTO", OZAKI_BACKEND_AUTO, None), OZAKI_BACKEND_AUTO),
        (("openblas", "OPENBLAS", OZAKI_BACKEND_OPENBLAS), OZAKI_BACKEND_OPENBLAS),
    ):
        for value in values:
            for factor in (hybrid_lu_factor, hybrid_cholesky_factor):
                calls.clear()
                factor(mock_ctx, A, panel_backend=value)
                assert extract_struct(calls[0][1][-2], SolverOptions).panel_backend == expected


def test_backsolve_marshalling_and_lookahead(recorded_solver):
    mock_ctx, calls = recorded_solver
    A = np.eye(5)
    b1 = np.arange(1.0, 6.0)
    b2 = np.column_stack([b1, 2.0 * b1])
    # LU solve: 1D and 2D RHS marshalling (mock dgetrs leaves x_work == b, so for A=I residual is 0).
    calls.clear()
    res_s1 = hybrid_lu_solve(mock_ctx, A, b1, trailing_backend="cpu_neon")
    assert res_s1["info"] == 0 and res_s1["x"].shape == (5,)
    assert res_s1["metrics"]["rel_res_inf"] == 0.0
    assert [c[0] for c in calls] == ["ozaki_metal_dgetrf", "ozaki_dgetrs"]
    assert calls[1][1][0] == 5 and calls[1][1][1] == 1  # N=5, nrhs=1

    calls.clear()
    res_s2 = hybrid_lu_solve(None, A, b2, trailing_backend="cpu_neon")
    assert res_s2["info"] == 0 and res_s2["x"].shape == (5, 2)
    assert calls[0][1][0] is None  # ctx=None allowed for CPU trailing
    assert calls[1][1][1] == 2     # nrhs=2

    # Cholesky factor & solve marshalling.
    calls.clear()
    res_ch = hybrid_cholesky_factor(
        mock_ctx, A, nb=32, s=14, chol_mode="gpu_dsyrk", syrk_leaf=64,
        panel_backend="cpu_neon", trailing_backend="metal", page_align=True,
    )
    assert res_ch["info"] == 0 and res_ch["L"].shape == (5, 5)
    assert res_ch["profile"]["nocopy_active"] == 1
    ch_opts = extract_struct(calls[0][1][4], SolverOptions)
    assert ch_opts.chol_mode == OZAKI_CHOL_GPU_DSYRK and ch_opts.syrk_leaf == 64
    assert ch_opts.lookahead == 1

    calls.clear()
    res_chs = hybrid_cholesky_solve(mock_ctx, A, b2, lookahead=False)
    assert res_chs["info"] == 0 and res_chs["x"].shape == (5, 2)
    assert [c[0] for c in calls] == ["ozaki_metal_dpotrf", "ozaki_dpotrs"]
    assert extract_struct(calls[0][1][4], SolverOptions).lookahead == 0
    assert res_chs["metrics"]["rel_res_inf"] == 0.0
    assert res_chs["metrics"]["factor_res"] == 0.0
    with pytest.raises(TypeError, match="lookahead"):
        hybrid_cholesky_factor(mock_ctx, A, lookahead=1)
    with pytest.raises(TypeError, match="lookahead"):
        hybrid_cholesky_solve(mock_ctx, A, b2, lookahead=1)


def test_zero_panel_size_dimension_and_rhs(recorded_solver):
    mock_ctx, calls = recorded_solver
    A = np.eye(5)
    hybrid_lu_factor(mock_ctx, A, nb=0)
    hybrid_cholesky_factor(mock_ctx, A, nb=0)
    assert extract_struct(calls[0][1][5], SolverOptions).nb == 0
    assert extract_struct(calls[1][1][4], SolverOptions).nb == 0

    # N == 0 and nrhs == 0 edge cases pass valid lda >= 1, ldb >= 1.
    calls.clear()
    res_n0 = hybrid_lu_solve(mock_ctx, np.empty((0, 0)), np.empty((0,)))
    assert res_n0["info"] == 0 and res_n0["x"].shape == (0,)
    assert calls[0][1][1] == 0 and calls[0][1][3] == 1
    calls.clear()
    res_r0 = hybrid_cholesky_solve(mock_ctx, A, np.empty((5, 0)))
    assert res_r0["info"] == 0 and res_r0["x"].shape == (5, 0)
    assert res_r0["metrics"]["rel_res_inf"] == 0.0
    assert res_r0["metrics"]["factor_res"] == 0.0


def test_factor_failure_does_not_attempt_backsolve(monkeypatch):
    with _mock_solver_env(monkeypatch, dgetrf_rc=3, dpotrf_rc=2) as (mock_ctx, _, calls):
        for solve, info, symbol in (
            (hybrid_lu_solve, 3, "ozaki_metal_dgetrf"),
            (hybrid_cholesky_solve, 2, "ozaki_metal_dpotrf"),
        ):
            calls.clear()
            result = solve(mock_ctx, np.eye(4), np.ones(4))
            assert result["info"] == info and result["x"] is None and result["metrics"] is None
            assert [name for name, args in calls] == [symbol]


def test_negative_status_and_missing_solver_symbols(monkeypatch):
    with _mock_solver_env(monkeypatch, dgetrf_rc=-1, dpotrf_rc=-2) as (mock_ctx, _, _):
        with pytest.raises(RuntimeError, match="ozaki_metal_dgetrf failed"):
            hybrid_lu_factor(mock_ctx, np.eye(3))
        with pytest.raises(RuntimeError, match="ozaki_metal_dpotrf failed"):
            hybrid_cholesky_factor(mock_ctx, np.eye(3))

    with _mock_solver_env(monkeypatch, dgetrs_rc=-1, dpotrs_rc=-1) as (mock_ctx, _, _):
        with pytest.raises(RuntimeError, match="ozaki_dgetrs failed"):
            hybrid_lu_solve(mock_ctx, np.eye(3), np.ones(3))
        with pytest.raises(RuntimeError, match="ozaki_dpotrs failed"):
            hybrid_cholesky_solve(mock_ctx, np.eye(3), np.ones(3))

    with _mock_solver_env(monkeypatch, with_solver=False) as (old_ctx, _, _):
        with pytest.raises(NotImplementedError, match="ozaki_metal_dgetrf"):
            hybrid_lu_factor(old_ctx, np.eye(2))
        with pytest.raises(NotImplementedError, match="ozaki_metal_dgetrf"):
            hybrid_lu_solve(old_ctx, np.eye(2), np.ones(2))
        with pytest.raises(NotImplementedError, match="ozaki_metal_dpotrf"):
            hybrid_cholesky_factor(old_ctx, np.eye(2))
        with pytest.raises(NotImplementedError, match="ozaki_metal_dpotrf"):
            hybrid_cholesky_solve(old_ctx, np.eye(2), np.ones(2))

    with _mock_solver_env(monkeypatch) as (old_ctx, lib, calls):
        del lib.ozaki_solver_options_init
        with pytest.raises(NotImplementedError, match="ozaki_solver_options_init"):
            hybrid_lu_factor(old_ctx, np.eye(2))
        assert not calls


def test_profile_formats_unknown_cpu_and_gpu_backends():
    p_unk = SolverProfile()
    p_unk.actual_panel_backend = 77
    p_unk.actual_trailing_backend = 88
    rep_unk = report_solver_profile(p_unk)
    assert rep_unk["actual_panel_backend_name"] == "unknown(77)"
    assert rep_unk["actual_trailing_backend_name"] == "unknown(88)"


@pytest.fixture
def mock_solver(monkeypatch):
    with _mock_solver_env(monkeypatch) as (mock_ctx, _, calls):
        yield mock_ctx, calls


_FACTORS = (hybrid_lu_factor, hybrid_cholesky_factor)
_SOLVES = (hybrid_lu_solve, hybrid_cholesky_solve)
_METRICS = (lu_solve_metrics, cholesky_solve_metrics)


@pytest.mark.parametrize("factor,solve", list(zip(_FACTORS, _SOLVES)))
def test_solver_option_types(mock_solver, factor, solve):
    ctx, calls = mock_solver
    a, b = np.eye(3), np.ones(3)
    options = ["nb", "s", "scale_mode", "crt_mode", "panel_backend", "trailing_backend",
               "gpu_min_trailing", "tile_swizzle_log2"]
    if factor is hybrid_cholesky_factor:
        options.extend(["chol_mode", "syrk_leaf"])
    for name in options:
        for bad in (True, False, np.bool_(True), np.bool_(False)):
            with pytest.raises(TypeError):
                factor(ctx, a, **{name: bad})
            with pytest.raises(TypeError):
                solve(ctx, a, b, **{name: bad})

    for bad_flag in (0, 1, "yes", None):
        with pytest.raises(TypeError):
            factor(ctx, a, lookahead=bad_flag)
        with pytest.raises(TypeError):
            factor(ctx, a, page_align=bad_flag)
    assert not calls


@pytest.mark.parametrize("name,values", [
    ("nb", [-16]),
    ("s", [0, 25]),
    ("scale_mode", [-1, 2]),
    ("crt_mode", [-1, 5]),
    ("panel_backend", ["metal", "cuda", OZAKI_BACKEND_METAL, 5, 99]),
    ("trailing_backend", ["cuda", 5, 99]),
    ("gpu_min_trailing", [-1]),
    ("tile_swizzle_log2", [-1, 5]),
    ("chol_mode", ["invalid", 0, 1, "full_gemm", "blocked_syrk", 3, -1]),
    ("syrk_leaf", [-1]),
])
def test_solver_option_ranges(mock_solver, name, values):
    ctx, calls = mock_solver
    factors = (hybrid_cholesky_factor,) if name in ("chol_mode", "syrk_leaf") else _FACTORS
    for factor in factors:
        for value in values:
            with pytest.raises(ValueError):
                factor(ctx, np.eye(3), **{name: value})
    assert not calls


def test_trailing_backend_with_and_without_explicit_context(mock_solver):
    ctx, _ = mock_solver
    a = np.eye(3)
    assert OZAKI_CHOL_GPU_DSYRK == 2
    for backend in ("auto", OZAKI_BACKEND_AUTO, None):
        for owner, mode in ((ctx, "gpu_dsyrk"), (None, OZAKI_CHOL_GPU_DSYRK)):
            assert hybrid_lu_factor(owner, a, trailing_backend=backend)["info"] == 0
            assert hybrid_cholesky_factor(owner, a, trailing_backend=backend, chol_mode=mode)["info"] == 0
    for factor in _FACTORS:
        assert factor(None, a, trailing_backend="metal")["info"] == 0
    with pytest.raises(TypeError):
        hybrid_lu_factor("not_a_ctx", a, trailing_backend="cpu_neon")


def test_solver_and_metrics_reject_non_real_data(mock_solver):
    ctx, calls = mock_solver
    a, b = np.eye(3), np.ones(3)
    for bad_a in (
        np.ones((3, 3), dtype=np.bool_), np.eye(3, dtype=np.bool_).tolist(),
        np.ones((3, 3), dtype=np.complex128), np.ones((3, 3), dtype=np.complex64),
        np.full((3, 3), "1.0", dtype=object), np.full((3, 3), "1.0", dtype="<U4"),
        np.zeros((3, 3), dtype="datetime64[D]"),
    ):
        for factor in _FACTORS:
            with pytest.raises(TypeError):
                factor(ctx, bad_a)
        for metrics in _METRICS:
            with pytest.raises(TypeError):
                metrics(bad_a, b, b)

    for bad_b in (
        np.ones(3, dtype=np.bool_), [True, False, True],
        np.ones(3, dtype=np.complex128), np.array(["1", "2", "3"]),
    ):
        for solve in _SOLVES:
            with pytest.raises(TypeError):
                solve(ctx, a, bad_b)
        for metrics in _METRICS:
            with pytest.raises(TypeError):
                metrics(a, bad_b, b)
            with pytest.raises(TypeError):
                metrics(a, b, bad_b)
    assert not calls


def test_real_solver_casts_before_dispatch(mock_solver):
    ctx, _ = mock_solver
    for dt in (np.int32, np.uint8, np.float32, np.float16, np.dtype(">f8")):
        for solve in _SOLVES:
            assert solve(ctx, np.eye(3, dtype=dt), np.ones(3, dtype=dt))["info"] == 0


def test_solver_invalid_shapes_do_not_reach_native_code(mock_solver):
    ctx, calls = mock_solver
    for bad_a in (np.ones((3, 4)), np.ones(3), np.ones((2, 2, 2))):
        for factor in _FACTORS:
            with pytest.raises(ValueError):
                factor(ctx, bad_a)
    for bad_b in (np.ones(4), np.ones((4, 2)), np.ones((3, 2, 1))):
        for solve in _SOLVES:
            with pytest.raises(ValueError):
                solve(ctx, np.eye(3), bad_b)
    assert not calls


def test_missing_openblas_solver_install_hints(monkeypatch):
    A, b = np.eye(3), np.ones(3)
    with _mock_solver_env(monkeypatch) as (mock_ctx, fake_lib, _):
        fake_lib.ozaki_cpu_openblas_has_lapack = lambda: 0
        fake_lib.ozaki_cpu_openblas_available = lambda: 0
        for call in (
            lambda: hybrid_lu_factor(mock_ctx, A, panel_backend="openblas"),
            lambda: hybrid_lu_solve(mock_ctx, A, b, panel_backend="openblas"),
            lambda: hybrid_cholesky_factor(mock_ctx, A, panel_backend="openblas"),
            lambda: hybrid_cholesky_solve(mock_ctx, A, b, panel_backend="openblas"),
            lambda: hybrid_lu_factor(mock_ctx, A, trailing_backend="openblas"),
            lambda: hybrid_cholesky_factor(mock_ctx, A, trailing_backend="openblas"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                call()
            msg = str(exc_info.value)
            assert "brew install openblas" in msg
            assert "scipy-openblas32" in msg
            assert "OZAKI_OPENBLAS_DYLIB" in msg


def test_matrix_generator_validation():
    for size, options in ((True, {}), (4, {"seed": False}), (4, {"cond_boost": True})):
        with pytest.raises(TypeError):
            make_spd_matrix(size, **options)
    with pytest.raises(ValueError):
        make_spd_matrix(-1)
    for boost in (0.0, math.nan):
        with pytest.raises(ValueError):
            make_spd_matrix(4, cond_boost=boost)
    with pytest.raises(ValueError):
        make_lu_matrix(4, kind="bogus")
    with pytest.raises(TypeError):
        make_lu_matrix(4, kind=123)


def test_solver_module_has_zero_asserts_and_is_python_o_safe():
    check_no_asserts("linalg.py")
    output = run_optimized("""
        import ctypes as ct
        import numpy as np
        from metal_ozaki import _abi
        import _solver_helpers as solver

        if ct.sizeof(_abi.SolverOptions) != 44 or ct.sizeof(_abi.SolverProfile) != 80:
            raise SystemExit("Invalid solver ABI")
        A = solver.make_spd_matrix(8, seed=7)
        b = np.ones(8)
        x = np.linalg.solve(A, b)
        m = solver.cholesky_solve_metrics(A, b, x, L=np.linalg.cholesky(A))
        if not (m['hpl_backward_err'] < 4.0 and m['factor_res'] < 1e-14):
            raise SystemExit("Cholesky metrics outside tolerance")
        try:
            solver.hybrid_lu_factor(None, np.eye(2), nb=True)
        except TypeError:
            print("OK_PY_O")
        else:
            raise SystemExit("bool accepted as panel size")
    """)
    assert "OK_PY_O" in output


def test_lu_solve_metrics_handcrafted_exact_and_multi_rhs():
    eps = float(np.finfo(np.float64).eps)

    # The swaps (0, 2), then (1, 2) give PA = A[[2, 0, 1]] = L @ U exactly.
    L_true = np.array([
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [-0.25, 0.5, 1.0],
    ])
    U_true = np.array([
        [4.0, -2.0, 1.0],
        [0.0, 3.0, -1.0],
        [0.0, 0.0, 2.0],
    ])
    PA = L_true @ U_true
    ipiv = np.array([2, 2, 2], dtype=np.int32)
    A = PA[[1, 2, 0]]
    lu_packed = np.tril(L_true, k=-1) + np.triu(U_true)

    x_true = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    b = A @ x_true

    residuals = ("rel_res_inf", "rel_res_2", "hpl_backward_err")
    m_exact = lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=ipiv)
    for name in (*residuals, "factor_res"):
        assert m_exact[name] == 0.0, name

    # Known perturbation dx (exact binary fractions) -> exact closed-form verification.
    dx = np.array([2.0**-24, -(2.0**-23), 2.0**-25], dtype=np.float64)
    x_pert = x_true + dx
    r = A @ x_pert - b
    norm_a_inf = float(np.max(np.sum(np.abs(A), axis=1)))
    norm_a_fro = float(np.linalg.norm(A, ord="fro"))
    exp_rel_inf = float(np.max(np.abs(r))) / (
        norm_a_inf * float(np.max(np.abs(x_pert))) + float(np.max(np.abs(b)))
    )
    exp_rel_2 = float(np.linalg.norm(r, 2)) / (
        norm_a_fro * float(np.linalg.norm(x_pert, 2)) + float(np.linalg.norm(b, 2))
    )
    exp_hpl = exp_rel_inf / (3.0 * eps)

    def check_perturbation(metrics):
        for name, expected in zip(residuals, (exp_rel_inf, exp_rel_2, exp_hpl)):
            assert math.isclose(metrics[name], expected, rel_tol=1e-14), name

    m_pert = lu_solve_metrics(A, b, x_pert)
    assert m_pert["factor_res"] is None
    check_perturbation(m_pert)

    # The exact first column is 2**40 times larger. The worst per-column error
    # must still equal the known perturbation of the second column.
    X_true_2 = np.column_stack([(2.0**20) * x_true, (2.0**-20) * x_true])
    B_2 = A @ X_true_2
    X_bad_2 = X_true_2.copy()
    X_bad_2[:, 1] += (2.0**-20) * dx
    m_multi = lu_solve_metrics(A, B_2, X_bad_2, lu=lu_packed, ipiv=ipiv)
    check_perturbation(m_multi)
    assert m_multi["factor_res"] == 0.0

    m_zero = lu_solve_metrics(A, np.zeros(3), np.zeros(3))
    X_nan = X_true_2.copy()
    X_nan[1, 1] = math.nan
    m_nan = lu_solve_metrics(A, B_2, X_nan)
    for name in residuals:
        assert m_zero[name] == 0.0, name
        assert math.isnan(m_nan[name]), name

    for partial in (dict(lu=lu_packed), dict(ipiv=ipiv)):
        with pytest.raises(ValueError, match="both"):
            lu_solve_metrics(A, b, x_true, **partial)
    for invalid in ([0, 1, 3], [0, 1, 0]):
        with pytest.raises(ValueError, match="0-based"):
            lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=invalid)
    for boolean in (np.array([True, False, True]), [True, 1, 2]):
        with pytest.raises(TypeError):
            lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=boolean)


def _check_cholesky_metrics(metrics):
    for name in ("rel_res_inf", "rel_res_2", "hpl_backward_err", "factor_res"):
        limit = 4.0 if name == "hpl_backward_err" else 1e-14
        value = metrics[name]
        assert value is not None and math.isfinite(value) and value < limit, name


def test_cholesky_solve_metrics_and_matrix_generators():
    A = make_spd_matrix(32, seed=42)
    assert A.shape == (32, 32) and A.dtype == np.float64
    assert np.array_equal(A, A.T)
    eigs = np.linalg.eigvalsh(A)
    assert float(eigs[0]) >= 0.99

    rng = np.random.default_rng(123)
    b = rng.standard_normal((32, 3))
    x = np.linalg.solve(A, b)
    L = np.linalg.cholesky(A)

    # Only the lower triangles of both A and L supply the reference values.
    iu32 = np.triu_indices(32, k=1)
    L_with_upper_nan = L.copy()
    L_with_upper_nan[iu32] = math.nan
    m = cholesky_solve_metrics(A, b, x, L=L_with_upper_nan)
    _check_cholesky_metrics(m)
    for upper_val in (0.0, 999.0, math.nan, -math.inf):
        A_dirty = A.copy()
        A_dirty[iu32] = upper_val
        m_dirty = cholesky_solve_metrics(A_dirty, b, x, L=L_with_upper_nan)
        assert m_dirty == m

    # Hand-crafted 2x2 regression probe: lower [[4, _], [2, 3]] -> A_sym @ [1, 1] = [6, 5].
    b_2 = np.array([6.0, 5.0], dtype=np.float64)
    A_sym_2 = np.array([[4.0, 2.0], [2.0, 3.0]], dtype=np.float64)
    L_2 = np.linalg.cholesky(A_sym_2)
    x_2 = np.array([1.0, 1.0], dtype=np.float64)
    for upper_val in (0.0, 999.0, math.nan):
        A_2 = np.array([[4.0, upper_val], [2.0, 3.0]], dtype=np.float64)
        _check_cholesky_metrics(cholesky_solve_metrics(A_2, b_2, x_2, L=L_2))

    # Verify make_lu_matrix kinds (random, hpl, illcond).
    A_rand = make_lu_matrix(32, kind="random", seed=1)
    A_hpl = make_lu_matrix(32, kind="hpl", seed=2)
    A_ill = make_lu_matrix(32, kind="illcond", seed=3)
    assert A_rand.shape == (32, 32)
    assert np.all((A_hpl >= -0.5) & (A_hpl <= 0.5))
    cond_ill = float(np.linalg.cond(A_ill))
    assert 5e5 <= cond_ill <= 2e6
    assert make_spd_matrix(0).shape == (0, 0)
    assert make_lu_matrix(0, kind="illcond").shape == (0, 0)


@requires_solver
def test_live_solver_options_init_and_zero_dim_edge_cases(ctx):
    lib = solver_mod.abi.metal_lib()
    opts = SolverOptions()
    lib.ozaki_solver_options_init(ct.byref(opts))
    assert opts.nb == 256
    assert opts.s == 16
    assert opts.scale_mode == OZAKI_SCALE_FAST
    assert opts.crt_mode == OZAKI_CRT_LIMB16
    expected_panel_default = (
        OZAKI_BACKEND_AUTO
        if hasattr(lib, "ozaki_cpu_resolve_auto_backend")
        else OZAKI_BACKEND_CPU_NEON
    )
    assert opts.panel_backend == expected_panel_default
    assert opts.trailing_backend == OZAKI_BACKEND_METAL
    assert opts.lookahead == 1
    assert opts.chol_mode == OZAKI_CHOL_GPU_DSYRK
    assert opts.syrk_leaf == 0
    assert opts.gpu_min_trailing == 128
    assert opts.tile_swizzle_log2 == 0

    # N == 0 and nrhs == 0 edge cases must succeed cleanly without touching buffers.
    r0_lu = hybrid_lu_solve(ctx, np.empty((0, 0)), np.empty((0,)))
    assert r0_lu["info"] == 0 and r0_lu["x"].shape == (0,) and r0_lu["lu"].shape == (0, 0)
    r0_ch = hybrid_cholesky_solve(ctx, np.empty((0, 0)), np.empty((0, 2)))
    assert r0_ch["info"] == 0 and r0_ch["x"].shape == (0, 2) and r0_ch["L"].shape == (0, 0)
    A4 = make_spd_matrix(4, seed=4399)
    r_nrhs0 = hybrid_cholesky_solve(ctx, A4, np.empty((4, 0)))
    assert r_nrhs0["info"] == 0 and r_nrhs0["x"].shape == (4, 0)
    assert r_nrhs0["metrics"]["rel_res_inf"] == 0.0
    assert r_nrhs0["metrics"]["factor_res"] <= 1e-13


def _check_solve(result):
    assert result["info"] == 0
    assert result["metrics"]["hpl_backward_err"] <= 16.0
    assert result["metrics"]["factor_res"] <= 1e-13


def _size_options(n):
    return dict(nb=64 if n >= 193 else 32, gpu_min_trailing=64 if n >= 193 else 16,
                s=16, panel_backend="cpu_neon", trailing_backend="metal", page_align=True)


_SOLVER_SIZES = (1, 17, 65, 193, 385, 512)


@requires_solver
@pytest.mark.parametrize("n", _SOLVER_SIZES)
def test_live_hybrid_lu_sizes_lookahead_and_multi_rhs(ctx, n):
    A = make_lu_matrix(n, kind="hpl", seed=4400 + n)
    rng = np.random.default_rng(4500 + n)
    b1 = rng.standard_normal(n)
    b2 = rng.standard_normal((n, 3))
    A_orig, b1_orig = A.copy(), b1.copy()
    options = dict(**_size_options(n), scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16)

    serial = hybrid_lu_solve(ctx, A, b1, lookahead=False, **options)
    _check_solve(serial)
    assert serial["x"].shape == (n,)
    assert np.array_equal(A, A_orig)
    assert np.array_equal(b1, b1_orig)

    multi = hybrid_lu_solve(ctx, A, b2, lookahead=True, **options)
    _check_solve(multi)
    assert multi["x"].shape == (n, 3)
    assert multi["profile"]["lookahead_overlap_ms"] >= 0.0

    # Compare serial and lookahead on the same vector with the default scale and CRT.
    lookahead = hybrid_lu_solve(ctx, A, b1, lookahead=True, **_size_options(n))
    assert lookahead["info"] == 0
    assert np.allclose(lookahead["x"], serial["x"], rtol=1e-11, atol=1e-12)
    if n >= 193:
        assert serial["profile"]["trailing_gpu_calls"] > 0
    if n == 512:
        # The full active span is an exact page multiple.
        assert serial["profile"]["nocopy_active"] == 1
        assert multi["profile"]["nocopy_active"] == 1


@requires_solver
def test_live_hybrid_lu_backends_nb_sweep_illcond_nocopy_and_singular(ctx):
    n = 256
    A = make_lu_matrix(n, kind="random", seed=4601)
    rng = np.random.default_rng(4602)
    b = rng.standard_normal(n)
    common = dict(s=16, lookahead=True, gpu_min_trailing=64)

    for nb in (32, 64, 128):
        res = hybrid_lu_solve(ctx, A, b, nb=nb, page_align=True, **common)
        _check_solve(res)
        assert res["profile"]["nocopy_active"] == 1

    for panel in ("cpu_neon", "accelerate"):
        for trailing in ("metal", "cpu_neon", "accelerate"):
            result = hybrid_lu_solve(ctx, A, b, nb=64, panel_backend=panel,
                                     trailing_backend=trailing, page_align=True, **common)
            _check_solve(result)

    # Moderately ill-conditioned matrix (cond ~ 1e6): HPL backward error still O(1).
    A_ill = make_lu_matrix(193, kind="illcond", seed=4603)
    b_ill = rng.standard_normal(193)
    res_ill = hybrid_lu_solve(ctx, A_ill, b_ill, nb=64, page_align=True, **common)
    _check_solve(res_ill)
    assert res_ill["profile"]["nocopy_active"] in (0, 1)

    res_unaligned = hybrid_lu_solve(ctx, A, b, nb=64, page_align=False, **common)
    assert res_unaligned["info"] == 0
    assert res_unaligned["profile"]["nocopy_active"] == 0
    assert res_unaligned["metrics"]["hpl_backward_err"] <= 16.0


@requires_solver
def test_live_singular_lu_stops_before_backsolve(ctx):
    A_sing = make_lu_matrix(96, kind="random", seed=4604)
    A_sing[:, 40] = 0.0
    options = dict(nb=32, s=16, lookahead=True, gpu_min_trailing=32)
    factor = hybrid_lu_factor(ctx, A_sing, **options)
    assert factor["info"] > 0
    solve = hybrid_lu_solve(ctx, A_sing, np.ones(96), **options)
    assert solve["info"] > 0 and solve["x"] is None and solve["metrics"] is None


@requires_solver
def test_live_cholesky_panel_lookahead(ctx):
    n = 128
    A = make_spd_matrix(n, seed=5502)
    b = np.random.default_rng(5503).standard_normal(n)
    common = dict(nb=32, s=14, panel_backend="cpu_neon", gpu_min_trailing=1)
    baseline = hybrid_cholesky_factor(ctx, A, lookahead=False, **common)
    assert baseline["info"] == 0 and baseline["profile"]["trailing_gpu_calls"] == 3
    assert baseline["profile"]["lookahead_overlap_ms"] == 0.0
    factor = hybrid_cholesky_factor(ctx, A, **common)
    solve = hybrid_cholesky_solve(ctx, A, b, **common)
    for result in (factor, solve):
        assert result["info"] == 0
        assert result["profile"]["trailing_gpu_calls"] == 7
        assert result["profile"]["trailing_cpu_calls"] == 0
        assert result["profile"]["nocopy_active"] == 1
    np.testing.assert_array_equal(factor["L"].view(np.uint64), solve["L"].view(np.uint64))
    assert solve["metrics"]["hpl_backward_err"] <= 16.0
    assert solve["metrics"]["factor_res"] <= 1e-15


@requires_solver
@pytest.mark.parametrize("factor", [hybrid_lu_factor, hybrid_cholesky_factor])
def test_live_nb_zero_uses_fixed_default(ctx, factor):
    n = 513
    A = np.eye(n, dtype=np.float64) * 4.0
    indices = np.arange(n - 1)
    A[indices + 1, indices] = A[indices, indices + 1] = 0.75
    result = factor(ctx, A, nb=0, lookahead=False)
    assert result["info"] == 0
    assert result["profile"]["effective_nb"] == 256
    assert result["profile"]["trailing_gpu_calls"] == 1
    assert result["profile"]["trailing_cpu_calls"] == 1


@requires_solver
@pytest.mark.parametrize("n", _SOLVER_SIZES)
def test_live_hybrid_cholesky_sizes_and_multi_rhs(ctx, n):
    A = make_spd_matrix(n, seed=4700 + n)
    rng = np.random.default_rng(4800 + n)
    b1 = rng.standard_normal(n)
    b2 = rng.standard_normal((n, 3))
    options = dict(**_size_options(n), scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
                   chol_mode="gpu_dsyrk")

    single = hybrid_cholesky_solve(ctx, A, b1, **options)
    _check_solve(single)
    assert single["x"].shape == (n,)
    multi = hybrid_cholesky_solve(ctx, A, b2, **options)
    _check_solve(multi)
    assert multi["x"].shape == (n, 3)
    lower = np.tril(single["L"])
    np.testing.assert_array_equal(lower, np.tril(multi["L"]))
    np.testing.assert_allclose(lower @ lower.T, A, rtol=1e-11, atol=1e-12)
    if n == 512:
        assert single["profile"]["nocopy_active"] == 1
        assert multi["profile"]["nocopy_active"] == 1
        assert multi["profile"]["trailing_gpu_calls"] > 0


def _poison_upper(A, rng, *, bound=1e4, period=5):
    """Retain the expected bits separately so a write to the input cannot mask a failure."""
    poisoned = A.copy()
    indices = np.triu_indices(len(A), k=1)
    values = rng.uniform(-bound, bound, size=len(indices[0]))
    values[::period] = math.nan
    poisoned[indices] = values
    return poisoned, indices, values.view(np.uint64).copy()


@requires_solver
def test_live_hybrid_cholesky_backends_and_upper_untouched(ctx):
    n = 193
    A = make_spd_matrix(n, seed=4901)
    rng = np.random.default_rng(4902)
    b = rng.standard_normal(n)

    common = dict(nb=64, s=16, chol_mode="gpu_dsyrk", gpu_min_trailing=64)
    for panel in ("cpu_neon", "accelerate"):
        res = hybrid_cholesky_solve(ctx, A, b, panel_backend=panel, trailing_backend="metal",
                                    page_align=True, **common)
        _check_solve(res)
        assert res["profile"]["nocopy_active"] in (0, 1)

    # A page-multiple active span must use NoCopy when alignment is enabled.
    A256 = make_spd_matrix(256, seed=4905)
    b256 = rng.standard_normal(256)
    res_nc = hybrid_cholesky_solve(ctx, A256, b256, page_align=True, **common)
    assert res_nc["info"] == 0
    assert res_nc["profile"]["nocopy_active"] == 1
    assert res_nc["metrics"]["hpl_backward_err"] <= 16.0
    res_un = hybrid_cholesky_solve(ctx, A, b, page_align=False, **common)
    assert res_un["info"] == 0
    assert res_un["profile"]["nocopy_active"] == 0

    A_canary, iu, expected_upper_bits = _poison_upper(A, rng, bound=1e5, period=7)
    res_c = hybrid_cholesky_factor(ctx, A_canary, page_align=True, **common)
    assert res_c["info"] == 0
    np.testing.assert_array_equal(res_c["L"][iu].view(np.uint64), expected_upper_bits)
    # Reconstruct the SPD matrix from the lower triangle alone.
    m = cholesky_solve_metrics(A_canary, b, np.linalg.solve(A, b), L=res_c["L"])
    assert m["factor_res"] <= 1e-13


@requires_solver
def test_live_cholesky_solve_ignores_strict_upper(ctx):
    b_2 = np.array([6.0, 5.0], dtype=np.float64)
    for upper_val in (0.0, 999.0, math.nan):
        A_2 = np.array([[4.0, upper_val], [2.0, 3.0]], dtype=np.float64)
        for trailing_be, c_arg in (("cpu_neon", None), ("metal", ctx)):
            res_u = hybrid_cholesky_solve(c_arg, A_2, b_2, trailing_backend=trailing_be)
            assert res_u["info"] == 0
            assert np.allclose(res_u["x"], [1.0, 1.0], rtol=0.0, atol=3e-15)
            _check_cholesky_metrics(res_u["metrics"])


@requires_solver
@pytest.mark.parametrize("seed,idx,value,solve_too", [
    (4903, 10, -1.0, False), (4903, 69, -1.0, True),
    (4904, 10, math.nan, False), (4904, 49, math.nan, False),
])
def test_live_cholesky_bad_diagonal_reports_one_based_index(ctx, seed, idx, value, solve_too):
    # Failures in the first and a trailing panel must report the global pivot.
    A = make_spd_matrix(96, seed=seed)
    A[idx, idx] = value
    options = dict(nb=32, s=16, chol_mode="gpu_dsyrk", gpu_min_trailing=32)
    factor = hybrid_cholesky_factor(ctx, A, **options)
    assert factor["info"] == idx + 1
    if solve_too:
        solve = hybrid_cholesky_solve(ctx, A, np.ones(96), **options)
        assert solve["info"] == idx + 1
        assert solve["x"] is None and solve["metrics"] is None


def _backend_matrices(seed):
    n = 193
    A_lu = make_lu_matrix(n, kind="hpl", seed=seed)
    A_spd = make_spd_matrix(n, seed=seed + 1)
    rng = np.random.default_rng(seed + 2)
    b = rng.standard_normal(n)
    return A_lu, A_spd, b, _poison_upper(A_spd, rng)


@requires_solver
def test_live_hybrid_solvers_panel_backend_auto_and_openblas(ctx):
    A_lu, A_spd, b, (A_canary, iu, upper) = _backend_matrices(5101)
    common = dict(nb=64, s=16, gpu_min_trailing=64, page_align=True)
    cpu_backends = (OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_OPENBLAS)

    def check_lu(panel, trailing, lookahead, allowed):
        lu = hybrid_lu_solve(ctx, A_lu, b, panel_backend=panel, trailing_backend=trailing,
                             lookahead=lookahead, **common)
        _check_solve(lu)
        assert lu["profile"]["actual_panel_backend"] in allowed

    def check_cholesky(panel, allowed):
        options = dict(**common, panel_backend=panel, trailing_backend="metal", chol_mode="gpu_dsyrk")
        chol = hybrid_cholesky_solve(ctx, A_spd, b, **options)
        _check_solve(chol)
        assert chol["profile"]["actual_panel_backend"] in allowed
        factor = hybrid_cholesky_factor(ctx, A_canary, **options)
        assert factor["info"] == 0
        np.testing.assert_array_equal(factor["L"][iu].view(np.uint64), upper)

    for backend in ("auto", 0, None):
        check_lu(backend, "metal", True, cpu_backends)
        check_cholesky(backend, cpu_backends)

    def check_bad_pivot(matrix, nb, panel, **options):
        result = hybrid_cholesky_factor(ctx, matrix, nb=nb, s=16, panel_backend=panel,
                                        gpu_min_trailing=1, **options)
        assert result["info"] == 2
        assert result["L"][0, 1] == 999.0

    non_spd = np.array([[4.0, 999.0], [2.0, 0.5]], dtype=np.float64)
    check_bad_pivot(non_spd, 1, "auto")

    lib = solver_mod.abi.metal_lib()
    if hasattr(lib, "ozaki_cpu_openblas_has_lapack") and lib.ozaki_cpu_openblas_has_lapack():
        for lookahead in (False, True):
            for trailing in ("metal", "openblas"):
                check_lu("openblas", trailing, lookahead, (OZAKI_BACKEND_OPENBLAS,))
        check_cholesky("openblas", (OZAKI_BACKEND_OPENBLAS,))

        # Both a nonpositive pivot and an overflow in TRSM must preserve the upper triangle.
        overflow = np.array([[1e-300, 999.0], [1e200, 1.0]], dtype=np.float64)
        for bad in (non_spd, overflow):
            for nb in (1, 32):
                check_bad_pivot(bad, nb, "openblas", trailing_backend="metal", chol_mode="gpu_dsyrk")


@requires_solver
def test_live_hybrid_solvers_trailing_backend_auto(ctx):
    A_lu, _, b, (A_canary, iu, expected_upper_bits) = _backend_matrices(5201)
    # At n=193 the automatic trailing backend should stay on the panel CPU backend.
    for owner in (ctx, None):
        for backend in ("auto", OZAKI_BACKEND_AUTO, None):
            options = dict(nb=64, trailing_backend=backend, gpu_min_trailing=64)
            lu = hybrid_lu_solve(owner, A_lu, b, **options)
            chol = hybrid_cholesky_solve(owner, A_canary, b, chol_mode="gpu_dsyrk", **options)
            for result in (lu, chol):
                _check_solve(result)
                profile = result["profile"]
                assert profile["trailing_gpu_calls"] == 0
                assert profile["actual_trailing_backend"] == profile["actual_panel_backend"]
            assert np.array_equal(chol["L"][iu].view(np.uint64), expected_upper_bits)


def test_solver_rejects_bool_in_custom_sequence_and_memoryview():
    from collections.abc import Sequence

    class _CustomSeq(Sequence):
        def __init__(self, items):
            self._items = items

        def __getitem__(self, idx):
            return self._items[idx]

        def __len__(self):
            return len(self._items)

    bool_row = np.array([True, False], dtype=np.bool_)
    nested_mv = [memoryview(bool_row), [0, 1]]
    custom_seq = _CustomSeq([[True, 2], [3, 4]])
    for bad_a in (nested_mv, custom_seq):
        for solve in _SOLVES:
            with pytest.raises(TypeError):
                solve(None, bad_a, [1.0, 2.0], trailing_backend="cpu_neon")
    with pytest.raises(TypeError):
        hybrid_lu_solve(None, np.eye(2), memoryview(bool_row), trailing_backend="cpu_neon")
    with pytest.raises(TypeError):
        hybrid_cholesky_solve(None, np.eye(2), _CustomSeq([True, 1]), trailing_backend="cpu_neon")


@requires_solver
def test_live_solver_explicit_metal_gpu_min_trailing_monotonicity(ctx):
    """Explicit trailing_backend='metal' honors gpu_min_trailing monotonically (incl. 0)."""
    n = 256
    A_lu = make_lu_matrix(n, kind="hpl", seed=5301)
    A_spd = make_spd_matrix(n, seed=5302)
    expected = ((0, 3), (1, 3), (64, 3), (128, 2), (129, 1), (192, 1), (193, 0))
    lu_calls, chol_calls = [], []
    for threshold, count in expected:
        options = dict(nb=64, s=16, trailing_backend="metal", lookahead=False,
                       gpu_min_trailing=threshold, page_align=True)
        for factor, matrix, extra, calls in (
            (hybrid_lu_factor, A_lu, {}, lu_calls),
            (hybrid_cholesky_factor, A_spd, {"chol_mode": "gpu_dsyrk"}, chol_calls),
        ):
            result = factor(ctx, matrix, **options, **extra)
            assert result["info"] == 0
            actual = result["profile"]["trailing_gpu_calls"]
            assert actual == count, (factor.__name__, threshold)
            calls.append(actual)

    for calls in (lu_calls, chol_calls):
        assert calls == sorted(calls, reverse=True)
