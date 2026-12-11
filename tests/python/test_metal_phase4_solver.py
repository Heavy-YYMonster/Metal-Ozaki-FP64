"""Phase 4 Milestone 4.4 Hybrid LU & Cholesky Python ABI, metrics, validation, and live solver tests."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import ctypes as ct
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from metal_ozaki._lib import (
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
)
from metal_ozaki._metal_profile import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
)
from metal_ozaki.metal import MetalContext
from metal_ozaki import solver as solver_mod
from metal_ozaki.solver import (
    OZAKI_CHOL_BLOCKED_SYRK,
    OZAKI_CHOL_FULL_GEMM,
    OZAKI_CHOL_GPU_DSYRK,
    SolverOptions,
    SolverProfile,
    alloc_page_aligned_col_major,
    bind_solver,
    cholesky_solve_metrics,
    hybrid_cholesky_factor,
    hybrid_cholesky_solve,
    hybrid_lu_factor,
    hybrid_lu_solve,
    lu_solve_metrics,
    make_lu_matrix,
    make_spd_matrix,
    report_solver_profile,
    solver_available,
)

requires_phase4_solver = pytest.mark.skipif(
    not solver_available(),
    reason="libmetal_ozaki.dylib does not yet export Phase 4 Milestone 4.4 solver symbols or Metal is unavailable",
)


@pytest.fixture(scope="module")
def ctx():
    with MetalContext() as c:
        yield c


def _extract_struct(arg, cls):
    obj = getattr(arg, "_obj", arg)
    if not isinstance(obj, cls):
        raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
    return obj


def _ptr_addr(arg) -> int:
    return ct.cast(arg, ct.c_void_p).value or 0


@contextmanager
def _mock_solver_env(
    monkeypatch,
    *,
    with_solver: bool = True,
    dgetrf_rc: int = 0,
    dgetrs_rc: int = 0,
    dpotrf_rc: int = 0,
    dpotrs_rc: int = 0,
    hook=None,
):
    """Build a mock MetalContext + fake CDLL for standalone ctypes marshalling tests."""
    calls: list[tuple[str, tuple]] = []

    class _FakeFn:
        def __init__(self, name: str, rc: int = 0):
            self.name = name
            self.rc = rc
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            calls.append((self.name, args))
            if hook is not None:
                ret = hook(self.name, args)
                if ret is not None:
                    return ret
            return self.rc

    class _FakeLib:
        def __init__(self):
            self.ozaki_metal_is_available = lambda: 1
            self.ozaki_metal_create = lambda preset, buf, cap: 0x13572468
            self.ozaki_metal_destroy = lambda ptr: None
            if with_solver:
                self.ozaki_solver_options_init = _FakeFn("ozaki_solver_options_init", 0)
                self.ozaki_metal_dgetrf = _FakeFn("ozaki_metal_dgetrf", dgetrf_rc)
                self.ozaki_dgetrs = _FakeFn("ozaki_dgetrs", dgetrs_rc)
                self.ozaki_metal_dpotrf = _FakeFn("ozaki_metal_dpotrf", dpotrf_rc)
                self.ozaki_dpotrs = _FakeFn("ozaki_dpotrs", dpotrs_rc)

    fake_lib = _FakeLib()
    with monkeypatch.context() as mp:
        mp.setattr("metal_ozaki.metal.metal_lib", lambda: fake_lib)
        mp.setattr("metal_ozaki.solver._BOUND_LIB_REF", None)
        ctx_obj = MetalContext()
        try:
            yield ctx_obj, fake_lib, calls
        finally:
            ctx_obj.close()


# ---------------------------------------------------------------------------
# 1. Standalone C ABI struct layout, bind_solver guards, and option marshalling
# ---------------------------------------------------------------------------


def test_solver_constants_and_ctypes_abi_exact_layout():
    assert OZAKI_CHOL_FULL_GEMM == 0
    assert OZAKI_CHOL_BLOCKED_SYRK == 1

    # SolverOptions: 11 c_int fields = 44 bytes exact, zero implicit padding.
    assert ct.sizeof(SolverOptions) == 44
    assert ct.alignment(SolverOptions) == 4
    expected_opt_fields = [
        ("nb", 0, 4),
        ("s", 4, 4),
        ("scale_mode", 8, 4),
        ("crt_mode", 12, 4),
        ("panel_backend", 16, 4),
        ("trailing_backend", 20, 4),
        ("lookahead", 24, 4),
        ("chol_mode", 28, 4),
        ("syrk_leaf", 32, 4),
        ("gpu_min_trailing", 36, 4),
        ("tile_swizzle_log2", 40, 4),
    ]
    assert [name for name, _ in SolverOptions._fields_] == [n for n, _, _ in expected_opt_fields]
    total_opt_bytes = 0
    for name, off, sz in expected_opt_fields:
        desc = getattr(SolverOptions, name)
        assert desc.offset == off, f"SolverOptions.{name} offset {desc.offset} != {off}"
        assert desc.size == sz, f"SolverOptions.{name} size {desc.size} != {sz}"
        total_opt_bytes += desc.size
    assert total_opt_bytes == ct.sizeof(SolverOptions) == 44

    # SolverProfile: 7 c_double (56B) + 6 c_int (24B) = 80 bytes exact, zero implicit padding.
    assert ct.sizeof(SolverProfile) == 80
    assert ct.alignment(SolverProfile) == 8
    expected_prof_fields = [
        ("total_ms", 0, 8),
        ("cpu_panel_ms", 8, 8),
        ("cpu_swap_ms", 16, 8),
        ("cpu_trsm_ms", 24, 8),
        ("gpu_trailing_ms", 32, 8),
        ("cpu_diag_syrk_ms", 40, 8),
        ("lookahead_overlap_ms", 48, 8),
        ("trailing_gpu_calls", 56, 4),
        ("trailing_cpu_calls", 60, 4),
        ("effective_nb", 64, 4),
        ("actual_panel_backend", 68, 4),
        ("actual_trailing_backend", 72, 4),
        ("nocopy_active", 76, 4),
    ]
    assert [name for name, _ in SolverProfile._fields_] == [n for n, _, _ in expected_prof_fields]
    total_prof_bytes = 0
    for name, off, sz in expected_prof_fields:
        desc = getattr(SolverProfile, name)
        assert desc.offset == off, f"SolverProfile.{name} offset {desc.offset} != {off}"
        assert desc.size == sz, f"SolverProfile.{name} size {desc.size} != {sz}"
        total_prof_bytes += desc.size
    assert total_prof_bytes == ct.sizeof(SolverProfile) == 80


def test_bind_solver_hasattr_guards_and_exact_signatures(monkeypatch):
    # Pre-M4.4 dylib without solver symbols must bind cleanly as a no-op.
    class _EmptyLib:
        pass

    bind_solver(_EmptyLib())

    # Full dylib with all 5 solver symbols must bind exact argtypes and restypes.
    class _Sym:
        argtypes = None
        restype = None

    class _FullLib:
        def __init__(self):
            self.ozaki_solver_options_init = _Sym()
            self.ozaki_metal_dgetrf = _Sym()
            self.ozaki_dgetrs = _Sym()
            self.ozaki_metal_dpotrf = _Sym()
            self.ozaki_dpotrs = _Sym()

    full = _FullLib()
    bind_solver(full)

    f64_p = ct.POINTER(ct.c_double)
    i32_p = ct.POINTER(ct.c_int)
    opts_p = ct.POINTER(SolverOptions)
    prof_p = ct.POINTER(SolverProfile)

    assert full.ozaki_solver_options_init.argtypes == [opts_p]
    assert full.ozaki_solver_options_init.restype is None

    assert full.ozaki_metal_dgetrf.argtypes == [
        ct.c_void_p, ct.c_int, f64_p, ct.c_int, i32_p, opts_p, prof_p,
    ]
    assert full.ozaki_metal_dgetrf.restype is ct.c_int

    assert full.ozaki_dgetrs.argtypes == [
        ct.c_int, ct.c_int, f64_p, ct.c_int, i32_p, f64_p, ct.c_int,
    ]
    assert full.ozaki_dgetrs.restype is ct.c_int

    assert full.ozaki_metal_dpotrf.argtypes == [
        ct.c_void_p, ct.c_int, f64_p, ct.c_int, opts_p, prof_p,
    ]
    assert full.ozaki_metal_dpotrf.restype is ct.c_int

    assert full.ozaki_dpotrs.argtypes == [
        ct.c_int, ct.c_int, f64_p, ct.c_int, f64_p, ct.c_int,
    ]
    assert full.ozaki_dpotrs.restype is ct.c_int

    # solver_available() handles missing library, missing symbols, and full symbols cleanly.
    with _mock_solver_env(monkeypatch, with_solver=False):
        assert solver_available() is False
    with _mock_solver_env(monkeypatch, with_solver=True):
        assert solver_available() is True

    def _missing_lib():
        raise FileNotFoundError("no dylib")

    with monkeypatch.context() as mp:
        mp.setattr("metal_ozaki.metal.metal_lib", _missing_lib)
        mp.setattr("metal_ozaki.solver._BOUND_LIB_REF", None)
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


def test_solver_profile_report_and_mock_marshalling(monkeypatch):
    ps = os.sysconf("SC_PAGESIZE")

    def _hook(name, args):
        if name in ("ozaki_metal_dgetrf", "ozaki_metal_dpotrf"):
            prof = _extract_struct(args[-1], SolverProfile)
            prof.total_ms = 12.5
            prof.cpu_panel_ms = 2.0
            prof.cpu_swap_ms = 0.5
            prof.cpu_trsm_ms = 1.0
            prof.gpu_trailing_ms = 8.0
            prof.cpu_diag_syrk_ms = 0.75
            prof.lookahead_overlap_ms = 1.25
            prof.trailing_gpu_calls = 3
            prof.trailing_cpu_calls = 1
            prof.effective_nb = 64
            prof.actual_panel_backend = OZAKI_BACKEND_CPU_NEON
            prof.actual_trailing_backend = OZAKI_BACKEND_METAL
            a_addr = _ptr_addr(args[2])
            lda = int(args[3])
            n = int(args[1])
            span = lda * n * 8
            prof.nocopy_active = 1 if (n > 0 and a_addr % ps == 0 and span >= ps and span % ps == 0) else 0

    with _mock_solver_env(monkeypatch, with_solver=True, hook=_hook) as (mock_ctx, _, calls):
        A = np.eye(5, dtype=np.float64)
        b1 = np.arange(1.0, 6.0, dtype=np.float64)
        b2 = np.column_stack([b1, 2.0 * b1])

        # LU factor: page_align=True hits page alignment + zero-copy span.
        res_lu = hybrid_lu_factor(
            mock_ctx,
            A,
            nb=64,
            s=18,
            scale_mode=OZAKI_SCALE_ACCU,
            crt_mode=OZAKI_CRT_FIXED_MOD1_128,
            panel_backend="accelerate",
            trailing_backend="metal",
            lookahead=False,
            gpu_min_trailing=32,
            tile_swizzle_log2=2,
            page_align=True,
        )
        assert res_lu["info"] == 0
        assert res_lu["lu"].shape == (5, 5)
        assert res_lu["ipiv"].shape == (5,) and res_lu["ipiv"].dtype == np.int32
        assert res_lu["profile"]["nocopy_active"] == 1
        assert res_lu["profile"]["actual_panel_backend_name"] == "cpu_neon"
        assert res_lu["profile"]["actual_trailing_backend_name"] == "metal"
        assert len(calls) == 1 and calls[0][0] == "ozaki_metal_dgetrf"
        opts = _extract_struct(calls[0][1][5], SolverOptions)
        assert opts.nb == 64 and opts.s == 18
        assert opts.scale_mode == OZAKI_SCALE_ACCU and opts.crt_mode == OZAKI_CRT_FIXED_MOD1_128
        assert opts.panel_backend == OZAKI_BACKEND_ACCELERATE
        assert opts.trailing_backend == OZAKI_BACKEND_METAL
        assert opts.lookahead == 0 and opts.gpu_min_trailing == 32 and opts.tile_swizzle_log2 == 2
        assert _ptr_addr(calls[0][1][2]) % ps == 0

        # LU factor: page_align=False hits unaligned pointer, and default panel_backend is AUTO (0).
        calls.clear()
        res_lu_un = hybrid_lu_factor(mock_ctx, A, page_align=False)
        assert res_lu_un["profile"]["nocopy_active"] == 0
        assert _ptr_addr(calls[0][1][2]) % ps != 0
        assert _extract_struct(calls[0][1][5], SolverOptions).panel_backend == OZAKI_BACKEND_AUTO

        # Panel backend "auto" / 0 / None and "openblas" / 4 marshal cleanly for LU & Cholesky.
        for p_val, expected_p in (
            ("auto", OZAKI_BACKEND_AUTO),
            ("AUTO", OZAKI_BACKEND_AUTO),
            (OZAKI_BACKEND_AUTO, OZAKI_BACKEND_AUTO),
            (None, OZAKI_BACKEND_AUTO),
            ("openblas", OZAKI_BACKEND_OPENBLAS),
            ("OPENBLAS", OZAKI_BACKEND_OPENBLAS),
            (OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_OPENBLAS),
        ):
            calls.clear()
            hybrid_lu_factor(mock_ctx, A, panel_backend=p_val)
            assert _extract_struct(calls[0][1][5], SolverOptions).panel_backend == expected_p
            calls.clear()
            hybrid_cholesky_factor(mock_ctx, A, panel_backend=p_val)
            assert _extract_struct(calls[0][1][4], SolverOptions).panel_backend == expected_p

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
            mock_ctx,
            A,
            nb=32,
            s=14,
            chol_mode="full_gemm",
            syrk_leaf=64,
            panel_backend="cpu_neon",
            trailing_backend="metal",
            page_align=True,
        )
        assert res_ch["info"] == 0 and res_ch["L"].shape == (5, 5)
        assert res_ch["profile"]["nocopy_active"] == 1
        ch_opts = _extract_struct(calls[0][1][4], SolverOptions)
        assert ch_opts.chol_mode == OZAKI_CHOL_FULL_GEMM and ch_opts.syrk_leaf == 64
        assert ch_opts.lookahead == 1

        calls.clear()
        res_chs = hybrid_cholesky_solve(mock_ctx, A, b2, lookahead=False)
        assert res_chs["info"] == 0 and res_chs["x"].shape == (5, 2)
        assert [c[0] for c in calls] == ["ozaki_metal_dpotrf", "ozaki_dpotrs"]
        assert _extract_struct(calls[0][1][4], SolverOptions).lookahead == 0
        assert res_chs["metrics"]["rel_res_inf"] == 0.0
        assert res_chs["metrics"]["factor_res"] == 0.0
        with pytest.raises(TypeError, match="lookahead"):
            hybrid_cholesky_factor(mock_ctx, A, lookahead=1)
        with pytest.raises(TypeError, match="lookahead"):
            hybrid_cholesky_solve(mock_ctx, A, b2, lookahead=1)

        calls.clear()
        hybrid_lu_factor(mock_ctx, A, nb=0)
        hybrid_cholesky_factor(mock_ctx, A, nb=0)
        assert _extract_struct(calls[0][1][5], SolverOptions).nb == 0
        assert _extract_struct(calls[1][1][4], SolverOptions).nb == 0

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

    # Singular LU (info > 0) and non-SPD Cholesky (info > 0) return info > 0 cleanly without calling dgetrs/dpotrs.
    with _mock_solver_env(monkeypatch, with_solver=True, dgetrf_rc=3, dpotrf_rc=2) as (mock_ctx, _, calls):
        A = np.eye(4)
        b = np.ones(4)
        r_lu = hybrid_lu_solve(mock_ctx, A, b)
        assert r_lu["info"] == 3 and r_lu["x"] is None and r_lu["metrics"] is None
        assert [c[0] for c in calls] == ["ozaki_metal_dgetrf"]

        calls.clear()
        r_ch = hybrid_cholesky_solve(mock_ctx, A, b)
        assert r_ch["info"] == 2 and r_ch["x"] is None and r_ch["metrics"] is None
        assert [c[0] for c in calls] == ["ozaki_metal_dpotrf"]

    # Negative C return codes raise RuntimeError; missing symbols raise NotImplementedError.
    with _mock_solver_env(monkeypatch, with_solver=True, dgetrf_rc=-1, dpotrf_rc=-2) as (mock_ctx, _, _):
        with pytest.raises(RuntimeError, match="ozaki_metal_dgetrf failed"):
            hybrid_lu_factor(mock_ctx, np.eye(3))
        with pytest.raises(RuntimeError, match="ozaki_metal_dpotrf failed"):
            hybrid_cholesky_factor(mock_ctx, np.eye(3))

    with _mock_solver_env(monkeypatch, with_solver=True, dgetrs_rc=-1, dpotrs_rc=-1) as (mock_ctx, _, _):
        with pytest.raises(RuntimeError, match="ozaki_dgetrs failed"):
            hybrid_lu_solve(mock_ctx, np.eye(3), np.ones(3))
        with pytest.raises(RuntimeError, match="ozaki_dpotrs failed"):
            hybrid_cholesky_solve(mock_ctx, np.eye(3), np.ones(3))

    with _mock_solver_env(monkeypatch, with_solver=False) as (old_ctx, _, _):
        with pytest.raises(NotImplementedError, match="ozaki_metal_dgetrf"):
            hybrid_lu_factor(old_ctx, np.eye(2))
        with pytest.raises(NotImplementedError, match="ozaki_dgetrs"):
            hybrid_lu_solve(old_ctx, np.eye(2), np.ones(2))
        with pytest.raises(NotImplementedError, match="ozaki_metal_dpotrf"):
            hybrid_cholesky_factor(old_ctx, np.eye(2))
        with pytest.raises(NotImplementedError, match="ozaki_dpotrs"):
            hybrid_cholesky_solve(old_ctx, np.eye(2), np.ones(2))

    # Unknown backend enum values format safely in report_solver_profile.
    p_unk = SolverProfile()
    p_unk.actual_panel_backend = 77
    p_unk.actual_trailing_backend = 88
    rep_unk = report_solver_profile(p_unk)
    assert rep_unk["actual_panel_backend_name"] == "unknown(77)"
    assert rep_unk["actual_trailing_backend_name"] == "unknown(88)"


# ---------------------------------------------------------------------------
# 2. Strict input validation & python -O safety
# ---------------------------------------------------------------------------


def test_solver_strict_validation_bool_dtypes_shapes_and_options(monkeypatch):
    A = np.eye(3, dtype=np.float64)
    b = np.ones(3, dtype=np.float64)

    with _mock_solver_env(monkeypatch, with_solver=True) as (mock_ctx, _, _):
        # 1) Strict bool rejection on all non-bool option parameters.
        for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
            for kw in (
                {"nb": bad_bool},
                {"s": bad_bool},
                {"scale_mode": bad_bool},
                {"crt_mode": bad_bool},
                {"panel_backend": bad_bool},
                {"trailing_backend": bad_bool},
                {"gpu_min_trailing": bad_bool},
                {"tile_swizzle_log2": bad_bool},
            ):
                with pytest.raises(TypeError):
                    hybrid_lu_factor(mock_ctx, A, **kw)
                with pytest.raises(TypeError):
                    hybrid_lu_solve(mock_ctx, A, b, **kw)
                with pytest.raises(TypeError):
                    hybrid_cholesky_factor(mock_ctx, A, **kw)
                with pytest.raises(TypeError):
                    hybrid_cholesky_solve(mock_ctx, A, b, **kw)

            for kw_ch in ({"chol_mode": bad_bool}, {"syrk_leaf": bad_bool}):
                with pytest.raises(TypeError):
                    hybrid_cholesky_factor(mock_ctx, A, **kw_ch)
                with pytest.raises(TypeError):
                    hybrid_cholesky_solve(mock_ctx, A, b, **kw_ch)

        # Non-bool lookahead / page_align rejected with TypeError.
        for bad_flag in (0, 1, "yes", None):
            with pytest.raises(TypeError):
                hybrid_lu_factor(mock_ctx, A, lookahead=bad_flag)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                hybrid_lu_factor(mock_ctx, A, page_align=bad_flag)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                hybrid_cholesky_factor(mock_ctx, A, page_align=bad_flag)  # type: ignore[arg-type]

        # 2) Invalid option ranges & backend / chol_mode enums rejected with ValueError.
        for kw in (
            {"nb": -16},
            {"s": 0},
            {"s": 25},
            {"scale_mode": -1},
            {"scale_mode": 2},
            {"crt_mode": -1},
            {"crt_mode": 5},
            {"panel_backend": "metal"},
            {"panel_backend": "cuda"},
            {"panel_backend": OZAKI_BACKEND_METAL},
            {"panel_backend": 5},
            {"panel_backend": 99},
            {"trailing_backend": "cuda"},
            {"trailing_backend": 5},
            {"trailing_backend": 99},
            {"gpu_min_trailing": -1},
            {"tile_swizzle_log2": -1},
            {"tile_swizzle_log2": 5},
        ):
            with pytest.raises(ValueError):
                hybrid_lu_factor(mock_ctx, A, **kw)
            with pytest.raises(ValueError):
                hybrid_cholesky_factor(mock_ctx, A, **kw)

        for kw_ch in (
            {"chol_mode": "invalid"},
            {"chol_mode": 3},
            {"chol_mode": -1},
            {"syrk_leaf": -1},
        ):
            with pytest.raises(ValueError):
                hybrid_cholesky_factor(mock_ctx, A, **kw_ch)

        # Valid Phase 5 options: trailing_backend="auto"/0/None (with or without ctx) & chol_mode="gpu_dsyrk"/2.
        assert OZAKI_CHOL_GPU_DSYRK == 2
        for tb_auto in ("auto", OZAKI_BACKEND_AUTO, None):
            assert hybrid_lu_factor(mock_ctx, A, trailing_backend=tb_auto)["info"] == 0
            assert hybrid_lu_factor(None, A, trailing_backend=tb_auto)["info"] == 0
            assert hybrid_cholesky_factor(mock_ctx, A, trailing_backend=tb_auto, chol_mode="gpu_dsyrk")["info"] == 0
            assert hybrid_cholesky_factor(None, A, trailing_backend=tb_auto, chol_mode=OZAKI_CHOL_GPU_DSYRK)["info"] == 0

        # 3) Invalid ctx handling.
        with pytest.raises(ValueError, match="MetalContext"):
            hybrid_lu_factor(None, A, trailing_backend="metal")
        with pytest.raises(ValueError, match="MetalContext"):
            hybrid_cholesky_factor(None, A, trailing_backend="metal")
        with pytest.raises(TypeError):
            hybrid_lu_factor("not_a_ctx", A, trailing_backend="cpu_neon")

        # 4) Strict real-numeric allowlist: reject bool, complex, str, object, datetime64.
        bad_arrays = [
            np.ones((3, 3), dtype=np.bool_),
            [[True, False, False], [False, True, False], [False, False, True]],
            np.ones((3, 3), dtype=np.complex128),
            np.ones((3, 3), dtype=np.complex64),
            np.full((3, 3), "1.0", dtype=object),
            np.full((3, 3), "1.0", dtype="<U4"),
            np.zeros((3, 3), dtype="datetime64[D]"),
        ]
        for bad_a in bad_arrays:
            with pytest.raises(TypeError):
                hybrid_lu_factor(mock_ctx, bad_a)
            with pytest.raises(TypeError):
                hybrid_cholesky_factor(mock_ctx, bad_a)
            with pytest.raises(TypeError):
                lu_solve_metrics(bad_a, b, b)
            with pytest.raises(TypeError):
                cholesky_solve_metrics(bad_a, b, b)

        for bad_b in (
            np.ones(3, dtype=np.bool_),
            [True, False, True],
            np.ones(3, dtype=np.complex128),
            np.array(["1", "2", "3"]),
        ):
            with pytest.raises(TypeError):
                hybrid_lu_solve(mock_ctx, A, bad_b)
            with pytest.raises(TypeError):
                hybrid_cholesky_solve(mock_ctx, A, bad_b)
            with pytest.raises(TypeError):
                lu_solve_metrics(A, bad_b, b)
            with pytest.raises(TypeError):
                cholesky_solve_metrics(A, b, bad_b)

        # Real numeric non-f64 dtypes (int32, uint8, float32, float16, big-endian >f8) accepted.
        for ok_dt in (np.int32, np.uint8, np.float32, np.float16, np.dtype(">f8")):
            A_ok = np.eye(3, dtype=ok_dt)
            b_ok = np.ones(3, dtype=ok_dt)
            assert hybrid_lu_solve(mock_ctx, A_ok, b_ok)["info"] == 0
            assert hybrid_cholesky_solve(mock_ctx, A_ok, b_ok)["info"] == 0

        # 5) Non-square A, wrong ndim, and mismatched b rejected BEFORE C calls.
        for bad_shape_a in (np.ones((3, 4)), np.ones((3,)), np.ones((2, 2, 2))):
            with pytest.raises(ValueError):
                hybrid_lu_factor(mock_ctx, bad_shape_a)
            with pytest.raises(ValueError):
                hybrid_cholesky_factor(mock_ctx, bad_shape_a)

        for bad_shape_b in (np.ones(4), np.ones((4, 2)), np.ones((3, 2, 1))):
            with pytest.raises(ValueError):
                hybrid_lu_solve(mock_ctx, A, bad_shape_b)
            with pytest.raises(ValueError):
                hybrid_cholesky_solve(mock_ctx, A, bad_shape_b)

    # 6) Missing OpenBLAS LAPACK raises clear RuntimeError with install guidance.
    with _mock_solver_env(monkeypatch, with_solver=True) as (mock_ctx, fake_lib, _):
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

    # 7) Matrix helper validation.
    with pytest.raises(TypeError):
        make_spd_matrix(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        make_spd_matrix(4, seed=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        make_spd_matrix(4, cond_boost=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_spd_matrix(-1)
    with pytest.raises(ValueError):
        make_spd_matrix(4, cond_boost=0.0)
    with pytest.raises(ValueError):
        make_spd_matrix(4, cond_boost=math.nan)
    with pytest.raises(ValueError):
        make_lu_matrix(4, kind="bogus")
    with pytest.raises(TypeError):
        make_lu_matrix(4, kind=123)  # type: ignore[arg-type]


def test_solver_module_has_zero_asserts_and_is_python_o_safe():
    solver_path = Path(solver_mod.__file__).resolve()
    tree = ast.parse(solver_path.read_text(encoding="utf-8"), filename=str(solver_path))
    assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_lines == [], f"solver.py must contain zero assert statements (found at lines {assert_lines})"

    repo_root = solver_path.parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "wrappers" / "python")
    script = (
        "import ctypes as ct, numpy as np\n"
        "from metal_ozaki import solver\n"
        "if ct.sizeof(solver.SolverOptions) != 44 or ct.sizeof(solver.SolverProfile) != 80:\n"
        "    raise SystemExit(2)\n"
        "A = solver.make_spd_matrix(8, seed=7)\n"
        "b = np.ones(8)\n"
        "x = np.linalg.solve(A, b)\n"
        "L = np.linalg.cholesky(A)\n"
        "m = solver.cholesky_solve_metrics(A, b, x, L=L)\n"
        "if not (m['hpl_backward_err'] < 4.0 and m['factor_res'] < 1e-14):\n"
        "    raise SystemExit(3)\n"
        "try:\n"
        "    solver.hybrid_lu_factor(None, np.eye(2), nb=True)\n"
        "    raise SystemExit(4)\n"
        "except TypeError:\n"
        "    pass\n"
        "print('OK_PY_O')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -O check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert "OK_PY_O" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Pure-NumPy metric helpers & matrix generator exactness tests
# ---------------------------------------------------------------------------


def test_lu_solve_metrics_handcrafted_exact_and_multi_rhs():
    eps = float(np.finfo(np.float64).eps)

    # Hand-crafted 3x3 system requiring two sequential row swaps:
    # Step 0: swap row 0 <-> row 2; Step 1: swap row 1 <-> row 2.
    # Resulting PA = L * U exactly!
    L_true = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [-0.25, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
    U_true = np.array(
        [
            [4.0, -2.0, 1.0],
            [0.0, 3.0, -1.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    PA = L_true @ U_true
    ipiv = np.array([2, 2, 2], dtype=np.int32)
    # Inverse permutation of [swap(0,2), swap(1,2)]: perm = [2, 0, 1], so PA[0]=A[2], PA[1]=A[0], PA[2]=A[1].
    A = np.empty_like(PA)
    A[2] = PA[0]
    A[0] = PA[1]
    A[1] = PA[2]
    lu_packed = np.tril(L_true, k=-1) + np.triu(U_true)

    x_true = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    b = A @ x_true

    # Exact solution -> identically 0.0 for all metrics.
    m_exact = lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=ipiv)
    assert m_exact["rel_res_inf"] == 0.0
    assert m_exact["rel_res_2"] == 0.0
    assert m_exact["hpl_backward_err"] == 0.0
    assert m_exact["factor_res"] == 0.0

    # Known perturbation dx (exact binary fractions) -> exact closed-form verification.
    dx = np.array([2.0**-24, -(2.0**-23), 2.0**-25], dtype=np.float64)
    x_pert = x_true + dx
    r = A @ x_pert - b
    norm_a_inf = float(np.max(np.sum(np.abs(A), axis=1)))
    norm_a_fro = float(np.linalg.norm(A, ord="fro"))
    exp_rel_inf = float(np.max(np.abs(r))) / (norm_a_inf * float(np.max(np.abs(x_pert))) + float(np.max(np.abs(b))))
    exp_rel_2 = float(np.linalg.norm(r, 2)) / (norm_a_fro * float(np.linalg.norm(x_pert, 2)) + float(np.linalg.norm(b, 2)))
    exp_hpl = exp_rel_inf / (3.0 * eps)

    m_pert = lu_solve_metrics(A, b, x_pert)
    assert m_pert["factor_res"] is None
    assert math.isclose(m_pert["rel_res_inf"], exp_rel_inf, rel_tol=1e-14)
    assert math.isclose(m_pert["rel_res_2"], exp_rel_2, rel_tol=1e-14)
    assert math.isclose(m_pert["hpl_backward_err"], exp_hpl, rel_tol=1e-14)

    # Multi-RHS 2D: column 0 exact (large scale 2^20), column 1 perturbed (tiny scale 2^-20).
    # Exact power-of-two scaling preserves mantissa bits, and per-column max MUST detect
    # column 1's error instead of masking it with column 0's norm!
    X_true_2 = np.column_stack([(2.0**20) * x_true, (2.0**-20) * x_true])
    B_2 = A @ X_true_2
    X_bad_2 = X_true_2.copy()
    X_bad_2[:, 1] += (2.0**-20) * dx
    m_multi = lu_solve_metrics(A, B_2, X_bad_2, lu=lu_packed, ipiv=ipiv)
    assert math.isclose(m_multi["rel_res_inf"], exp_rel_inf, rel_tol=1e-14)
    assert math.isclose(m_multi["rel_res_2"], exp_rel_2, rel_tol=1e-14)
    assert math.isclose(m_multi["hpl_backward_err"], exp_hpl, rel_tol=1e-14)
    assert m_multi["factor_res"] == 0.0

    # Zero RHS / zero solution and NaN propagation.
    m_zero = lu_solve_metrics(A, np.zeros(3), np.zeros(3))
    assert m_zero["rel_res_inf"] == 0.0 and m_zero["rel_res_2"] == 0.0 and m_zero["hpl_backward_err"] == 0.0
    X_nan = X_true_2.copy()
    X_nan[1, 1] = math.nan
    m_nan = lu_solve_metrics(A, B_2, X_nan)
    assert math.isnan(m_nan["rel_res_inf"]) and math.isnan(m_nan["rel_res_2"]) and math.isnan(m_nan["hpl_backward_err"])

    # Validation on partial (lu without ipiv), out-of-range ipiv, bool ipiv.
    with pytest.raises(ValueError, match="both"):
        lu_solve_metrics(A, b, x_true, lu=lu_packed)
    with pytest.raises(ValueError, match="both"):
        lu_solve_metrics(A, b, x_true, ipiv=ipiv)
    with pytest.raises(ValueError, match="0-based"):
        lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=[0, 1, 3])
    with pytest.raises(TypeError):
        lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=np.array([True, False, True]))
    with pytest.raises(TypeError):
        lu_solve_metrics(A, b, x_true, lu=lu_packed, ipiv=[True, 1, 2])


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

    # Inject NaN canaries into strict upper triangle of L -> cholesky_solve_metrics MUST ignore them!
    L_with_upper_nan = L.copy()
    L_with_upper_nan[np.triu_indices(32, k=1)] = math.nan
    m = cholesky_solve_metrics(A, b, x, L=L_with_upper_nan)
    assert m["rel_res_inf"] < 1e-14
    assert m["rel_res_2"] < 1e-14
    assert m["hpl_backward_err"] < 4.0
    assert m["factor_res"] is not None and m["factor_res"] < 1e-14

    # Inject 0, 999, and NaN into the unread strict upper triangle of A itself:
    # cholesky_solve_metrics MUST reconstruct A_sym from the active lower triangle and match exactly!
    iu32 = np.triu_indices(32, k=1)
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
        m_2 = cholesky_solve_metrics(A_2, b_2, x_2, L=L_2)
        assert math.isfinite(m_2["rel_res_inf"]) and m_2["rel_res_inf"] < 1e-14
        assert math.isfinite(m_2["rel_res_2"]) and m_2["rel_res_2"] < 1e-14
        assert math.isfinite(m_2["hpl_backward_err"]) and m_2["hpl_backward_err"] < 4.0
        assert m_2["factor_res"] is not None and math.isfinite(m_2["factor_res"]) and m_2["factor_res"] < 1e-14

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


# ---------------------------------------------------------------------------
# 4. Live Hybrid LU & Cholesky Solver Tests (run automatically once M4.4 C lands)
# ---------------------------------------------------------------------------


@requires_phase4_solver
def test_live_solver_options_init_and_zero_dim_edge_cases(ctx):
    lib = solver_mod._solver_lib()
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


@requires_phase4_solver
@pytest.mark.parametrize("n", [1, 17, 65, 193, 385, 512])
def test_live_hybrid_lu_sizes_lookahead_and_multi_rhs(ctx, n):
    A = make_lu_matrix(n, kind="hpl", seed=4400 + n)
    A_orig = A.copy()
    rng = np.random.default_rng(4500 + n)
    b1 = rng.standard_normal(n)
    b1_orig = b1.copy()
    b2 = rng.standard_normal((n, 3))
    nb = 64 if n >= 193 else 32
    gpu_min = 64 if n >= 193 else 16

    res_ser = hybrid_lu_solve(
        ctx,
        A,
        b1,
        nb=nb,
        s=16,
        scale_mode=OZAKI_SCALE_FAST,
        crt_mode=OZAKI_CRT_LIMB16,
        panel_backend="cpu_neon",
        trailing_backend="metal",
        lookahead=False,
        gpu_min_trailing=gpu_min,
        page_align=True,
    )
    assert res_ser["info"] == 0
    assert res_ser["x"].shape == (n,)
    assert np.array_equal(A, A_orig)
    assert np.array_equal(b1, b1_orig)
    assert res_ser["metrics"]["hpl_backward_err"] <= 16.0
    assert res_ser["metrics"]["factor_res"] <= 1e-13

    res_la = hybrid_lu_solve(
        ctx,
        A,
        b2,
        nb=nb,
        s=16,
        scale_mode=OZAKI_SCALE_FAST,
        crt_mode=OZAKI_CRT_LIMB16,
        panel_backend="cpu_neon",
        trailing_backend="metal",
        lookahead=True,
        gpu_min_trailing=gpu_min,
        page_align=True,
    )
    assert res_la["info"] == 0
    assert res_la["x"].shape == (n, 3)
    assert res_la["metrics"]["hpl_backward_err"] <= 16.0
    assert res_la["metrics"]["factor_res"] <= 1e-13
    assert res_la["profile"]["lookahead_overlap_ms"] >= 0.0

    # Serial vs lookahead parity on the same 1D RHS.
    res_la_1d = hybrid_lu_solve(
        ctx,
        A,
        b1,
        nb=nb,
        s=16,
        panel_backend="cpu_neon",
        trailing_backend="metal",
        lookahead=True,
        gpu_min_trailing=gpu_min,
        page_align=True,
    )
    assert res_la_1d["info"] == 0
    assert np.allclose(res_la_1d["x"], res_ser["x"], rtol=1e-11, atol=1e-12)
    if n >= 193:
        assert res_ser["profile"]["trailing_gpu_calls"] > 0
    if n == 512:
        # Exact ColMajor active span ((n - 1) * lda + n) * 8 is a guaranteed page multiple.
        assert res_ser["profile"]["nocopy_active"] == 1
        assert res_la["profile"]["nocopy_active"] == 1


@requires_phase4_solver
def test_live_hybrid_lu_backends_nb_sweep_illcond_nocopy_and_singular(ctx):
    # Backends & nb sweep at N=256.
    n = 256
    A = make_lu_matrix(n, kind="random", seed=4601)
    rng = np.random.default_rng(4602)
    b = rng.standard_normal(n)

    for nb in (32, 64, 128):
        res = hybrid_lu_solve(
            ctx, A, b, nb=nb, s=16, lookahead=True, gpu_min_trailing=64, page_align=True
        )
        assert res["info"] == 0
        assert res["metrics"]["hpl_backward_err"] <= 16.0
        assert res["metrics"]["factor_res"] <= 1e-13
        assert res["profile"]["nocopy_active"] == 1

    for panel_be in ("cpu_neon", "accelerate"):
        for trailing_be in ("metal", "cpu_neon", "accelerate"):
            res = hybrid_lu_solve(
                ctx,
                A,
                b,
                nb=64,
                s=16,
                panel_backend=panel_be,
                trailing_backend=trailing_be,
                lookahead=True,
                gpu_min_trailing=64,
                page_align=True,
            )
            assert res["info"] == 0
            assert res["metrics"]["hpl_backward_err"] <= 16.0
            assert res["metrics"]["factor_res"] <= 1e-13

    # Moderately ill-conditioned matrix (cond ~ 1e6): HPL backward error still O(1).
    A_ill = make_lu_matrix(193, kind="illcond", seed=4603)
    b_ill = rng.standard_normal(193)
    res_ill = hybrid_lu_solve(
        ctx, A_ill, b_ill, nb=64, s=16, lookahead=True, gpu_min_trailing=64, page_align=True
    )
    assert res_ill["info"] == 0
    assert res_ill["metrics"]["hpl_backward_err"] <= 16.0
    assert res_ill["metrics"]["factor_res"] <= 1e-13
    assert res_ill["profile"]["nocopy_active"] in (0, 1)

    # Unaligned page_align=False path runs cleanly and reports nocopy_active == 0.
    res_unaligned = hybrid_lu_solve(
        ctx, A, b, nb=64, s=16, lookahead=True, gpu_min_trailing=64, page_align=False
    )
    assert res_unaligned["info"] == 0
    assert res_unaligned["profile"]["nocopy_active"] == 0
    assert res_unaligned["metrics"]["hpl_backward_err"] <= 16.0

    # Singular matrix returns info > 0 without raising (both factor and solve).
    A_sing = make_lu_matrix(96, kind="random", seed=4604)
    A_sing[:, 40] = 0.0
    res_sf = hybrid_lu_factor(ctx, A_sing, nb=32, s=16, lookahead=True, gpu_min_trailing=32)
    assert res_sf["info"] > 0
    res_ss = hybrid_lu_solve(ctx, A_sing, np.ones(96), nb=32, s=16, lookahead=True, gpu_min_trailing=32)
    assert res_ss["info"] > 0 and res_ss["x"] is None and res_ss["metrics"] is None


@requires_phase4_solver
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


@requires_phase4_solver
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


@requires_phase4_solver
@pytest.mark.parametrize("n", [1, 17, 65, 193, 385, 512])
def test_live_hybrid_cholesky_sizes_modes_and_multi_rhs(ctx, n):
    A = make_spd_matrix(n, seed=4700 + n)
    rng = np.random.default_rng(4800 + n)
    b1 = rng.standard_normal(n)
    b2 = rng.standard_normal((n, 3))
    nb = 64 if n >= 193 else 32
    gpu_min = 64 if n >= 193 else 16

    res_syrk = hybrid_cholesky_solve(
        ctx,
        A,
        b1,
        nb=nb,
        s=16,
        scale_mode=OZAKI_SCALE_FAST,
        crt_mode=OZAKI_CRT_LIMB16,
        panel_backend="cpu_neon",
        trailing_backend="metal",
        chol_mode="blocked_syrk",
        gpu_min_trailing=gpu_min,
        page_align=True,
    )
    assert res_syrk["info"] == 0
    assert res_syrk["x"].shape == (n,)
    assert res_syrk["metrics"]["hpl_backward_err"] <= 16.0
    assert res_syrk["metrics"]["factor_res"] <= 1e-13

    res_full = hybrid_cholesky_solve(
        ctx,
        A,
        b2,
        nb=nb,
        s=16,
        scale_mode=OZAKI_SCALE_FAST,
        crt_mode=OZAKI_CRT_LIMB16,
        panel_backend="cpu_neon",
        trailing_backend="metal",
        chol_mode="full_gemm",
        gpu_min_trailing=gpu_min,
        page_align=True,
    )
    assert res_full["info"] == 0
    assert res_full["x"].shape == (n, 3)
    assert res_full["metrics"]["hpl_backward_err"] <= 16.0
    assert res_full["metrics"]["factor_res"] <= 1e-13

    res_dsyrk = hybrid_cholesky_solve(
        ctx,
        A,
        b2,
        nb=nb,
        s=16,
        scale_mode=OZAKI_SCALE_FAST,
        crt_mode=OZAKI_CRT_LIMB16,
        panel_backend="cpu_neon",
        trailing_backend="metal",
        chol_mode="gpu_dsyrk",
        gpu_min_trailing=gpu_min,
        page_align=True,
    )
    assert res_dsyrk["info"] == 0
    assert res_dsyrk["x"].shape == (n, 3)
    assert res_dsyrk["metrics"]["hpl_backward_err"] <= 16.0
    assert res_dsyrk["metrics"]["factor_res"] <= 1e-13

    # blocked_syrk vs full_gemm vs gpu_dsyrk lower-triangle parity.
    L_syrk = np.tril(res_syrk["L"])
    L_full = np.tril(res_full["L"])
    L_dsyrk = np.tril(res_dsyrk["L"])
    assert np.allclose(L_syrk, L_full, rtol=1e-11, atol=1e-12)
    norm_l = float(np.max(np.abs(L_full))) if n > 0 else 1.0
    assert float(np.max(np.abs(L_dsyrk - L_full))) / max(norm_l, 1e-30) <= 1e-15
    assert float(np.max(np.abs(L_dsyrk - L_syrk))) / max(norm_l, 1e-30) <= 1e-15
    if n == 512:
        # Exact ColMajor active span ((n - 1) * lda + n) * 8 is a guaranteed page multiple.
        assert res_syrk["profile"]["nocopy_active"] == 1
        assert res_full["profile"]["nocopy_active"] == 1
        assert res_dsyrk["profile"]["nocopy_active"] == 1
        assert res_dsyrk["profile"]["trailing_gpu_calls"] > 0


@requires_phase4_solver
def test_live_hybrid_cholesky_backends_upper_untouched_and_non_spd(ctx):
    n = 193
    A = make_spd_matrix(n, seed=4901)
    rng = np.random.default_rng(4902)
    b = rng.standard_normal(n)

    # Panel backends & unaligned path.
    for panel_be in ("cpu_neon", "accelerate"):
        for chol_mode in ("blocked_syrk", "full_gemm", "gpu_dsyrk"):
            res = hybrid_cholesky_solve(
                ctx,
                A,
                b,
                nb=64,
                s=16,
                panel_backend=panel_be,
                trailing_backend="metal",
                chol_mode=chol_mode,
                gpu_min_trailing=64,
                page_align=True,
            )
            assert res["info"] == 0
            assert res["metrics"]["hpl_backward_err"] <= 16.0
            assert res["metrics"]["factor_res"] <= 1e-13
            assert res["profile"]["nocopy_active"] in (0, 1)

    # Page-multiple square dimension (N=256, active span 512 KiB) must activate NoCopy; page_align=False must not.
    A256 = make_spd_matrix(256, seed=4905)
    b256 = rng.standard_normal(256)
    res_nc = hybrid_cholesky_solve(
        ctx, A256, b256, nb=64, s=16, chol_mode="gpu_dsyrk", gpu_min_trailing=64, page_align=True
    )
    assert res_nc["info"] == 0
    assert res_nc["profile"]["nocopy_active"] == 1
    assert res_nc["metrics"]["hpl_backward_err"] <= 16.0

    res_un = hybrid_cholesky_solve(
        ctx, A, b, nb=64, s=16, chol_mode="gpu_dsyrk", gpu_min_trailing=64, page_align=False
    )
    assert res_un["info"] == 0
    assert res_un["profile"]["nocopy_active"] == 0

    # Strict upper triangle MUST remain bit-for-bit untouched (including NaN canaries!) in ALL 3 modes.
    A_canary = A.copy()
    iu = np.triu_indices(n, k=1)
    canary_vals = rng.uniform(-1e5, 1e5, size=iu[0].size)
    canary_vals[::7] = math.nan
    A_canary[iu] = canary_vals
    expected_upper_bits = A_canary[iu].view(np.uint64).copy()

    for chol_mode in ("blocked_syrk", "full_gemm", "gpu_dsyrk"):
        res_c = hybrid_cholesky_factor(
            ctx, A_canary, nb=64, s=16, chol_mode=chol_mode, gpu_min_trailing=64, page_align=True
        )
        assert res_c["info"] == 0
        got_upper_bits = res_c["L"][iu].view(np.uint64)
        assert np.array_equal(got_upper_bits, expected_upper_bits)
        # Verify lower factor reconstructs original SPD matrix A even when passing A_canary directly!
        m = cholesky_solve_metrics(A_canary, b, np.linalg.solve(A, b), L=res_c["L"])
        assert m["factor_res"] <= 1e-13

    # Live hybrid_cholesky_solve with strict upper triangle set to 0, 999, NaN (CPU + Metal).
    b_2 = np.array([6.0, 5.0], dtype=np.float64)
    for upper_val in (0.0, 999.0, math.nan):
        A_2 = np.array([[4.0, upper_val], [2.0, 3.0]], dtype=np.float64)
        for trailing_be, c_arg in (("cpu_neon", None), ("metal", ctx)):
            res_u = hybrid_cholesky_solve(c_arg, A_2, b_2, trailing_backend=trailing_be)
            assert res_u["info"] == 0
            assert np.allclose(res_u["x"], [1.0, 1.0], rtol=0.0, atol=3e-15)
            assert math.isfinite(res_u["metrics"]["hpl_backward_err"]) and res_u["metrics"]["hpl_backward_err"] < 4.0
            assert math.isfinite(res_u["metrics"]["rel_res_inf"]) and res_u["metrics"]["rel_res_inf"] < 1e-14
            assert math.isfinite(res_u["metrics"]["factor_res"]) and res_u["metrics"]["factor_res"] < 1e-14

    # Non-SPD matrices (panel 0 and trailing panel) return exact 1-based info > 0.
    A_neg0 = make_spd_matrix(96, seed=4903)
    A_neg0[10, 10] = -1.0
    A_neg1 = make_spd_matrix(96, seed=4903)
    A_neg1[69, 69] = -1.0
    for chol_mode in ("blocked_syrk", "full_gemm", "gpu_dsyrk"):
        assert hybrid_cholesky_factor(ctx, A_neg0, nb=32, s=16, chol_mode=chol_mode, gpu_min_trailing=32)["info"] == 11
        res_neg_f = hybrid_cholesky_factor(ctx, A_neg1, nb=32, s=16, chol_mode=chol_mode, gpu_min_trailing=32)
        assert res_neg_f["info"] == 70
        res_neg_s = hybrid_cholesky_solve(ctx, A_neg1, np.ones(96), nb=32, s=16, chol_mode=chol_mode, gpu_min_trailing=32)
        assert res_neg_s["info"] == 70 and res_neg_s["x"] is None and res_neg_s["metrics"] is None

    # NaN diagonal (both panel 0 and trailing panel) returns exact 1-based info > 0.
    A_nan0 = make_spd_matrix(96, seed=4904)
    A_nan0[10, 10] = math.nan
    A_nan1 = make_spd_matrix(96, seed=4904)
    A_nan1[49, 49] = math.nan
    for chol_mode in ("blocked_syrk", "full_gemm", "gpu_dsyrk"):
        assert hybrid_cholesky_factor(ctx, A_nan0, nb=32, s=16, chol_mode=chol_mode, gpu_min_trailing=32)["info"] == 11
        res_nan = hybrid_cholesky_factor(ctx, A_nan1, nb=32, s=16, chol_mode=chol_mode, gpu_min_trailing=32)
        assert res_nan["info"] == 50


@requires_phase4_solver
def test_live_hybrid_solvers_panel_backend_auto_and_openblas(ctx):
    n = 193
    A_lu = make_lu_matrix(n, kind="hpl", seed=5101)
    A_spd = make_spd_matrix(n, seed=5102)
    rng = np.random.default_rng(5103)
    b = rng.standard_normal(n)

    # Strict upper-triangle canary matrix (including NaN sentinels).
    A_canary = A_spd.copy()
    iu = np.triu_indices(n, k=1)
    canary_vals = rng.uniform(-1e4, 1e4, size=iu[0].size)
    canary_vals[::5] = math.nan
    A_canary[iu] = canary_vals
    expected_upper_bits = A_canary[iu].view(np.uint64).copy()

    # 1) panel_backend="auto" (default / 0 / None) resolves to a concrete CPU backend for LU & Cholesky.
    for p_auto in ("auto", 0, None):
        res_lu = hybrid_lu_solve(
            ctx, A_lu, b, nb=64, s=16, panel_backend=p_auto, trailing_backend="metal",
            lookahead=True, gpu_min_trailing=64, page_align=True,
        )
        assert res_lu["info"] == 0
        assert res_lu["metrics"]["hpl_backward_err"] <= 16.0
        assert res_lu["metrics"]["factor_res"] <= 1e-13
        assert res_lu["profile"]["actual_panel_backend"] in (
            OZAKI_BACKEND_CPU_NEON,
            OZAKI_BACKEND_ACCELERATE,
            OZAKI_BACKEND_OPENBLAS,
        )

        for chol_mode in ("blocked_syrk", "full_gemm", "gpu_dsyrk"):
            res_ch = hybrid_cholesky_solve(
                ctx, A_spd, b, nb=64, s=16, panel_backend=p_auto, trailing_backend="metal",
                chol_mode=chol_mode, gpu_min_trailing=64, page_align=True,
            )
            assert res_ch["info"] == 0
            assert res_ch["metrics"]["hpl_backward_err"] <= 16.0
            assert res_ch["metrics"]["factor_res"] <= 1e-13
            assert res_ch["profile"]["actual_panel_backend"] in (
                OZAKI_BACKEND_CPU_NEON,
                OZAKI_BACKEND_ACCELERATE,
                OZAKI_BACKEND_OPENBLAS,
            )

            res_cf = hybrid_cholesky_factor(
                ctx, A_canary, nb=64, s=16, panel_backend=p_auto, trailing_backend="metal",
                chol_mode=chol_mode, gpu_min_trailing=64, page_align=True,
            )
            assert res_cf["info"] == 0
            assert np.array_equal(res_cf["L"][iu].view(np.uint64), expected_upper_bits)

    # Non-SPD index 2 (1-based info == 2) with default panel_backend="auto".
    A_nonspd2 = np.array([[4.0, 999.0], [2.0, 0.5]], dtype=np.float64)
    res_auto_info2 = hybrid_cholesky_factor(ctx, A_nonspd2, nb=1, s=16, panel_backend="auto", gpu_min_trailing=1)
    assert res_auto_info2["info"] == 2
    assert res_auto_info2["L"][0, 1] == 999.0

    # 2) Explicit panel_backend="openblas" (runs whenever libmetal_ozaki.dylib exports OpenBLAS LAPACK).
    lib = solver_mod._solver_lib()
    has_ob_lapack = (
        hasattr(lib, "ozaki_cpu_openblas_has_lapack") and bool(lib.ozaki_cpu_openblas_has_lapack())
    )
    if has_ob_lapack:
        for lookahead in (False, True):
            for trailing_be in ("metal", "openblas"):
                res_lu_ob = hybrid_lu_solve(
                    ctx, A_lu, b, nb=64, s=16, panel_backend="openblas", trailing_backend=trailing_be,
                    lookahead=lookahead, gpu_min_trailing=64, page_align=True,
                )
                assert res_lu_ob["info"] == 0
                assert res_lu_ob["metrics"]["hpl_backward_err"] <= 16.0
                assert res_lu_ob["metrics"]["factor_res"] <= 1e-13
                assert res_lu_ob["profile"]["actual_panel_backend"] == OZAKI_BACKEND_OPENBLAS

        for chol_mode in ("blocked_syrk", "full_gemm", "gpu_dsyrk"):
            res_ch_ob = hybrid_cholesky_solve(
                ctx, A_spd, b, nb=64, s=16, panel_backend="openblas", trailing_backend="metal",
                chol_mode=chol_mode, gpu_min_trailing=64, page_align=True,
            )
            assert res_ch_ob["info"] == 0
            assert res_ch_ob["metrics"]["hpl_backward_err"] <= 16.0
            assert res_ch_ob["metrics"]["factor_res"] <= 1e-13
            assert res_ch_ob["profile"]["actual_panel_backend"] == OZAKI_BACKEND_OPENBLAS

            # Strict upper-triangle bit-for-bit preservation (including NaN canaries).
            res_cf_ob = hybrid_cholesky_factor(
                ctx, A_canary, nb=64, s=16, panel_backend="openblas", trailing_backend="metal",
                chol_mode=chol_mode, gpu_min_trailing=64, page_align=True,
            )
            assert res_cf_ob["info"] == 0
            assert np.array_equal(res_cf_ob["L"][iu].view(np.uint64), expected_upper_bits)

            # Exact info == 2 on non-SPD and TRSM overflow matrices, preserving strict upper triangle.
            A_ovf = np.array([[1e-300, 999.0], [1e200, 1.0]], dtype=np.float64)
            for bad_mat in (A_nonspd2, A_ovf):
                for nb_try in (1, 32):
                    r_bad = hybrid_cholesky_factor(
                        ctx, bad_mat, nb=nb_try, s=16, panel_backend="openblas",
                        trailing_backend="metal", chol_mode=chol_mode, gpu_min_trailing=1,
                    )
                    assert r_bad["info"] == 2
                    assert r_bad["L"][0, 1] == 999.0


@requires_phase4_solver
def test_live_hybrid_solvers_trailing_backend_auto(ctx):
    n = 193
    A_lu = make_lu_matrix(n, kind="hpl", seed=5201)
    A_spd = make_spd_matrix(n, seed=5202)
    rng = np.random.default_rng(5203)
    b = rng.standard_normal(n)

    A_canary = A_spd.copy()
    iu = np.triu_indices(n, k=1)
    canary_vals = rng.uniform(-1e4, 1e4, size=iu[0].size)
    canary_vals[::5] = math.nan
    A_canary[iu] = canary_vals
    expected_upper_bits = A_canary[iu].view(np.uint64).copy()

    # Small N=193 with trailing_backend="auto"/0/None routes to CPU panel backend with or without ctx.
    for c_arg in (ctx, None):
        for tb_auto in ("auto", OZAKI_BACKEND_AUTO, None):
            r_lu = hybrid_lu_solve(c_arg, A_lu, b, nb=64, trailing_backend=tb_auto, gpu_min_trailing=64)
            assert r_lu["info"] == 0
            assert r_lu["metrics"]["hpl_backward_err"] <= 16.0
            assert r_lu["metrics"]["factor_res"] <= 1e-13
            assert r_lu["profile"]["trailing_gpu_calls"] == 0
            assert r_lu["profile"]["actual_trailing_backend"] == r_lu["profile"]["actual_panel_backend"]

            r_ch = hybrid_cholesky_solve(
                c_arg, A_canary, b, nb=64, trailing_backend=tb_auto, chol_mode="gpu_dsyrk", gpu_min_trailing=64
            )
            assert r_ch["info"] == 0
            assert r_ch["metrics"]["hpl_backward_err"] <= 16.0
            assert r_ch["metrics"]["factor_res"] <= 1e-13
            assert r_ch["profile"]["trailing_gpu_calls"] == 0
            assert r_ch["profile"]["actual_trailing_backend"] == r_ch["profile"]["actual_panel_backend"]
            assert np.array_equal(r_ch["L"][iu].view(np.uint64), expected_upper_bits)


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
        with pytest.raises(TypeError):
            hybrid_lu_solve(None, bad_a, [1.0, 2.0], trailing_backend="cpu_neon")
        with pytest.raises(TypeError):
            hybrid_cholesky_solve(None, bad_a, [1.0, 2.0], trailing_backend="cpu_neon")
    with pytest.raises(TypeError):
        hybrid_lu_solve(None, np.eye(2), memoryview(bool_row), trailing_backend="cpu_neon")
    with pytest.raises(TypeError):
        hybrid_cholesky_solve(None, np.eye(2), _CustomSeq([True, 1]), trailing_backend="cpu_neon")


@requires_phase4_solver
def test_live_solver_explicit_metal_gpu_min_trailing_monotonicity(ctx):
    """[P1-3] Explicit trailing_backend='metal' honors gpu_min_trailing monotonically (incl. 0)."""
    n = 256
    A_lu = make_lu_matrix(n, kind="hpl", seed=5301)
    A_spd = make_spd_matrix(n, seed=5302)
    gmts = (0, 1, 64, 128, 129, 192, 193)
    expected_calls = (3, 3, 3, 2, 1, 1, 0)

    lu_calls = []
    chol_calls = []
    for gmt, exp in zip(gmts, expected_calls):
        r_lu = hybrid_lu_factor(
            ctx, A_lu, nb=64, s=16, trailing_backend="metal",
            lookahead=False, gpu_min_trailing=gmt, page_align=True,
        )
        assert r_lu["info"] == 0
        assert r_lu["profile"]["trailing_gpu_calls"] == exp
        lu_calls.append(r_lu["profile"]["trailing_gpu_calls"])

        r_ch = hybrid_cholesky_factor(
            ctx, A_spd, nb=64, s=16, trailing_backend="metal",
            chol_mode="gpu_dsyrk", lookahead=False, gpu_min_trailing=gmt, page_align=True,
        )
        assert r_ch["info"] == 0
        assert r_ch["profile"]["trailing_gpu_calls"] == exp
        chol_calls.append(r_ch["profile"]["trailing_gpu_calls"])

    assert lu_calls == sorted(lu_calls, reverse=True)
    assert chol_calls == sorted(chol_calls, reverse=True)
