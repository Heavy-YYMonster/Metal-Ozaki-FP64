"""Phase 4 Metal BLAS / Batched ABI, validation, and live operator verification suite."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import gc
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki import _metal_profile as profile_abi
from metal_ozaki._lib import (
    OZAKI_COL_MAJOR,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
)
from metal_ozaki.metal import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64,
    OZAKI_PRECISION_NONE,
    MetalContext,
    metal_has_phase4_blas,
)
from py_oracle import STANDARD_MODULI, f64_bits, ozaki_blas_exact_python
from run_phase4 import alloc_page_aligned

POS_ZERO_BITS = 0x0000000000000000
NEG_ZERO_BITS = 0x8000000000000000

requires_phase4_metal_blas = pytest.mark.skipif(
    not metal_has_phase4_blas(),
    reason="libmetal_ozaki.dylib does not yet export Phase 4 Metal BLAS symbols or Metal is unavailable",
)


@requires_phase4_metal_blas
def test_fused_timeline_keeps_fast_dgemm_pipeline():
    n = 1024
    a = alloc_page_aligned((n, n))
    b = alloc_page_aligned((n, n))
    c = alloc_page_aligned((n, n))
    a.fill(1.25)
    b.fill(0.75)
    with MetalContext() as ctx:
        opts = dict(backend="metal", C=c, return_info=True)
        off, _ = ctx.gemm(a, b, **opts)
        off_bits = off.view(np.uint64).copy()
        fused, info = ctx.gemm(a, b, profile="fused", **opts)
    np.testing.assert_array_equal(fused.view(np.uint64), off_bits)
    np.testing.assert_array_equal(fused, n * 1.25 * 0.75)

    gpu_events = [event for event in info["profile"]["events"] if event["source"] != "cpu_wall"]
    assert len(gpu_events) >= 3
    assert gpu_events[0]["stage"] == "gpu_panel"
    assert gpu_events[-1]["stage"] == "crt"
    assert all(event["end_ms"] > event["start_ms"] for event in gpu_events)


@pytest.fixture(scope="module")
def ctx():
    with MetalContext() as c:
        yield c


@contextmanager
def _mock_context(monkeypatch, *, with_phase4: bool = True, rc: int = 0, info_hook=None):
    """Build a MetalContext backed by a fake CDLL to test ctypes marshalling standalone."""
    calls: list[tuple[str, tuple]] = []

    class _FakeFn:
        def __init__(self, name: str):
            self.name = name
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            calls.append((self.name, args))
            if info_hook is not None and args:
                info_hook(self.name, args)
            return rc

    class _FakeLib:
        def __init__(self):
            self.ozaki_metal_is_available = lambda: 1
            self.ozaki_metal_create = lambda preset, buf, cap: 0x12345678
            self.ozaki_metal_destroy = lambda ptr: None
            if with_phase4:
                self.ozaki_metal_gemm_options_init = _FakeFn("ozaki_metal_gemm_options_init")
                self.ozaki_metal_dgemm_blas = _FakeFn("ozaki_metal_dgemm_blas")
                self.ozaki_metal_dgemm_strided_batched = _FakeFn("ozaki_metal_dgemm_strided_batched")
                self.ozaki_metal_dgemm_batch = _FakeFn("ozaki_metal_dgemm_batch")

    fake_lib = _FakeLib()
    if with_phase4:
        profile_abi.bind_phase4(fake_lib)
    with monkeypatch.context() as mp:
        mp.setattr("metal_ozaki.metal.metal_lib", lambda: fake_lib)
        ctx_obj = MetalContext()
        try:
            yield ctx_obj, fake_lib, calls
        finally:
            ctx_obj.close()


def _extract_struct(arg, cls):
    """Extract a ctypes Structure passed via ctypes.byref(...) in a Python mock call."""
    obj = getattr(arg, "_obj", arg)
    if not isinstance(obj, cls):
        raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
    return obj


def _ptr_addr(arg) -> int:
    return ctypes.cast(arg, ctypes.c_void_p).value or 0


# ---------------------------------------------------------------------------
# 1. Standalone ABI, ctypes struct layout, constants, and option validation
# ---------------------------------------------------------------------------


def test_phase4_backend_and_precision_constants_exported():
    expected = {
        "OZAKI_BACKEND_AUTO": 0,
        "OZAKI_BACKEND_METAL": 1,
        "OZAKI_BACKEND_CPU_NEON": 2,
        "OZAKI_BACKEND_ACCELERATE": 3,
        "OZAKI_BACKEND_OPENBLAS": 4,
        "OZAKI_PRECISION_NONE": 0,
        "OZAKI_PRECISION_EMULATED_INT8": 1,
        "OZAKI_PRECISION_NATIVE_FP64": 2,
    }
    for name, val in expected.items():
        assert getattr(metal_ozaki, name) == val
        assert getattr(metal_ozaki.metal, name) == val
        assert getattr(profile_abi, name) == val
        assert name in metal_ozaki.__all__


def test_phase4_gemm_options_and_info_ctypes_abi_layout():
    opts_cls = profile_abi.GemmOptions
    info_cls = profile_abi.GemmInfo
    prof_cls = profile_abi.Profile

    # GemmOptions: 12 c_int (48B) + 1 c_uint64 (8B) = 56 bytes exact, zero implicit padding.
    assert ctypes.sizeof(opts_cls) == 56
    assert ctypes.alignment(opts_cls) == 8
    expected_opt_fields = [
        ("s", 0, 4),
        ("scale_mode", 4, 4),
        ("crt_mode", 8, 4),
        ("backend", 12, 4),
        ("cpu_fallback_backend", 16, 4),
        ("schedule", 20, 4),
        ("panel_rows", 24, 4),
        ("scale_backend", 28, 4),
        ("encode_backend", 32, 4),
        ("k_block_size", 36, 4),
        ("tile_swizzle_log2", 40, 4),
        ("collect_timeline", 44, 4),
        ("auto_min_flops", 48, 8),
    ]
    assert [name for name, _ in opts_cls._fields_] == [n for n, _, _ in expected_opt_fields]
    total_field_bytes = 0
    for name, off, sz in expected_opt_fields:
        desc = getattr(opts_cls, name)
        assert desc.offset == off, f"GemmOptions.{name} offset {desc.offset} != {off}"
        assert desc.size == sz, f"GemmOptions.{name} size {desc.size} != {sz}"
        total_field_bytes += desc.size
    assert total_field_bytes == ctypes.sizeof(opts_cls) == 56

    # GemmInfo: Profile + 8 c_int (32B), zero implicit trailing padding.
    prof_size = ctypes.sizeof(prof_cls)
    assert prof_size % 8 == 0
    assert ctypes.sizeof(info_cls) == prof_size + 32
    assert info_cls.profile.offset == 0
    assert info_cls.profile.size == prof_size
    tail_names = (
        "actual_backend",
        "precision_semantics",
        "actual_s",
        "fell_back_nonfinite",
        "packed_a",
        "packed_b",
        "packed_c",
        "pad0",
    )
    assert [name for name, _ in info_cls._fields_] == ["profile", *tail_names]
    for idx, name in enumerate(tail_names):
        desc = getattr(info_cls, name)
        assert desc.offset == prof_size + 4 * idx
        assert desc.size == 4


def test_bind_phase4_hasattr_guards_and_exact_signatures():
    # Pre-Phase-4 dylib without Phase 4 symbols must bind cleanly as a no-op.
    class _EmptyLib:
        pass

    profile_abi.bind_phase4(_EmptyLib())

    # Full dylib with all 4 Phase 4 symbols must bind exact argtypes & restype.
    class _Sym:
        argtypes = None
        restype = None

    class _FullLib:
        def __init__(self):
            self.ozaki_metal_gemm_options_init = _Sym()
            self.ozaki_metal_dgemm_blas = _Sym()
            self.ozaki_metal_dgemm_strided_batched = _Sym()
            self.ozaki_metal_dgemm_batch = _Sym()

    full = _FullLib()
    profile_abi.bind_phase4(full)

    f64_p = ctypes.POINTER(ctypes.c_double)
    f64_pp = ctypes.POINTER(f64_p)
    opts_p = ctypes.POINTER(profile_abi.GemmOptions)
    info_p = ctypes.POINTER(profile_abi.GemmInfo)

    assert full.ozaki_metal_gemm_options_init.argtypes == [opts_p]
    assert full.ozaki_metal_gemm_options_init.restype is None

    assert full.ozaki_metal_dgemm_blas.argtypes == [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, f64_p, ctypes.c_int,
        f64_p, ctypes.c_int,
        ctypes.c_double, f64_p, ctypes.c_int,
        opts_p, info_p,
    ]
    assert full.ozaki_metal_dgemm_blas.restype is ctypes.c_int

    assert full.ozaki_metal_dgemm_strided_batched.argtypes == [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, f64_p, ctypes.c_int, ctypes.c_int64,
        f64_p, ctypes.c_int, ctypes.c_int64,
        ctypes.c_double, f64_p, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, opts_p, info_p,
    ]
    assert full.ozaki_metal_dgemm_strided_batched.restype is ctypes.c_int

    assert full.ozaki_metal_dgemm_batch.argtypes == [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, f64_pp, ctypes.c_int,
        f64_pp, ctypes.c_int,
        ctypes.c_double, f64_pp, ctypes.c_int,
        ctypes.c_int, opts_p, info_p,
    ]
    assert full.ozaki_metal_dgemm_batch.restype is ctypes.c_int


def test_setup_gemm_options_report_info_and_timeline_gc_safety():
    # Default options & uint64 auto_min_flops (> INT32_MAX).
    big_flops = 2 * (4096**3)
    opts, info = profile_abi.setup_gemm_options(
        64,
        s=16,
        scale_mode=OZAKI_SCALE_ACCU,
        crt_mode=OZAKI_CRT_FIXED_MOD1_128,
        backend="METAL",
        cpu_fallback=OZAKI_BACKEND_ACCELERATE,
        panel_rows=16,
        slots=2,
        scale_backend="cpu",
        encode_backend="gpu",
        k_block_size=1024,
        tile_swizzle_log2=3,
        auto_min_flops=big_flops,
        profile="fused",
        batch_count=3,
    )
    assert opts.s == 16
    assert opts.scale_mode == OZAKI_SCALE_ACCU
    assert opts.crt_mode == OZAKI_CRT_FIXED_MOD1_128
    assert opts.backend == OZAKI_BACKEND_METAL
    assert opts.cpu_fallback_backend == OZAKI_BACKEND_ACCELERATE
    assert opts.schedule == 2
    assert opts.panel_rows == 16
    assert opts.scale_backend == 0
    assert opts.encode_backend == 1
    assert opts.k_block_size == 1024
    assert opts.tile_swizzle_log2 == 3
    assert opts.collect_timeline == 2
    assert opts.auto_min_flops == big_flops
    assert info.profile.event_capacity == 32 * (4 + 1) * 3

    # GC must NOT reclaim the event buffer anchored on GemmInfo.
    gc.collect()
    gc.collect()
    info.actual_backend = OZAKI_BACKEND_METAL
    info.precision_semantics = OZAKI_PRECISION_EMULATED_INT8
    info.actual_s = 16
    info.fell_back_nonfinite = 0
    info.packed_a = 1
    info.packed_b = 0
    info.packed_c = 1
    info.profile.native_total_ms = 2.5
    info.profile.event_count = 1
    info.profile.events[0] = profile_abi.Event(
        stage=8, source=1, panel=0, slot=1, row_begin=0, rows=16, rows_pad=32, start_ms=0.25, end_ms=1.75
    )

    rep = profile_abi.report_gemm_info(info)
    assert rep["actual_backend"] == OZAKI_BACKEND_METAL
    assert rep["backend_name"] == "metal"
    assert rep["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
    assert rep["precision_name"] == "emulated_int8"
    assert rep["actual_s"] == 16
    assert rep["fell_back_nonfinite"] is False
    assert rep["packed_a"] is True
    assert rep["packed_b"] is False
    assert rep["packed_c"] is True
    assert rep["profile"]["native_total_ms"] == 2.5
    assert len(rep["profile"]["events"]) == 1
    assert rep["profile"]["events_total"] == 1
    assert rep["profile"]["events_capacity"] == 32 * (4 + 1) * 3
    assert rep["profile"]["events_truncated"] is False
    assert rep["profile"]["events"][0]["stage"] == "crt"
    assert rep["profile"]["events"][0]["source"] == "gpu_command_buffer"

    # Max uint64 auto_min_flops accepted; overflow rejected.
    opts_u64, _ = profile_abi.setup_gemm_options(0, auto_min_flops=(1 << 64) - 1, profile=True)
    assert opts_u64.s == 16
    assert opts_u64.auto_min_flops == (1 << 64) - 1

    # Unknown backend/precision enum codes format safely without crashing.
    info_unk = profile_abi.GemmInfo()
    info_unk.actual_backend = 99
    info_unk.precision_semantics = 77
    rep_unk = profile_abi.report_gemm_info(info_unk)
    assert rep_unk["backend_name"] == "unknown(99)"
    assert rep_unk["precision_name"] == "unknown(77)"

    # Timeline truncation MUST NOT raise after native GEMM succeeds; return bounded events + metadata.
    info_trunc = profile_abi.GemmInfo()
    trunc_buf = (profile_abi.Event * 2)()
    trunc_buf[0] = profile_abi.Event(
        stage=8, source=1, panel=0, slot=0, row_begin=0, rows=64, rows_pad=64, start_ms=0.1, end_ms=0.5
    )
    trunc_buf[1] = profile_abi.Event(
        stage=10, source=2, panel=1, slot=0, row_begin=64, rows=64, rows_pad=64, start_ms=0.5, end_ms=1.1
    )
    info_trunc.profile.events = trunc_buf
    info_trunc.profile.event_capacity = 2
    info_trunc.profile.event_count = 5
    rep_trunc = profile_abi.report_gemm_info(info_trunc)
    assert rep_trunc["profile"]["events_truncated"] is True
    assert rep_trunc["profile"]["events_total"] == 5
    assert rep_trunc["profile"]["events_capacity"] == 2
    assert len(rep_trunc["profile"]["events"]) == 2
    assert [e["stage"] for e in rep_trunc["profile"]["events"]] == ["crt", "gpu_panel"]

    # NULL event pointer with non-zero event_count also reports truncation without crashing.
    info_null = profile_abi.GemmInfo()
    info_null.profile.event_capacity = 2
    info_null.profile.event_count = 5
    rep_null = profile_abi.report_gemm_info(info_null)
    assert rep_null["profile"]["events"] == []
    assert rep_null["profile"]["events_truncated"] is True
    assert rep_null["profile"]["events_total"] == 5
    assert rep_null["profile"]["events_capacity"] == 2


def test_timeline_env_parsers_ignore_huge_digit_strings(monkeypatch: pytest.MonkeyPatch):
    """Python 3.11+ >4300-digit env strings must not raise ValueError during timeline sizing."""
    from metal_ozaki import zgemm as zgemm_abi

    huge = "9" * 5000
    overflow_i64 = "9" * 30
    for bad_val in (huge, overflow_i64, "not-an-int", "-64"):
        monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", bad_val)
        monkeypatch.setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", bad_val)
        monkeypatch.setenv("OZAKI_Z2M_PANEL_ROWS", bad_val)

        opts, info = profile_abi.setup_gemm_options(128, n=128, k=128, profile="fused")
        assert opts.collect_timeline == 2
        assert info.profile.event_capacity == 256

        zopts, zinfo = zgemm_abi.setup_zgemm_options(128, n=128, k=128, profile="fused")
        assert zopts.collect_timeline == 2
        assert zinfo.profile.event_capacity == 256

    # Also verify batched docstring documents partial-update semantics on late -2 / -3.
    batched_doc = metal_ozaki.MetalContext.gemm_batched.__doc__ or ""
    assert "rc == -2" in batched_doc
    assert "beta != 0" in batched_doc


def test_gemm_and_gemm_batched_marshalling_zero_copy_with_mock_lib(monkeypatch):
    def _populate_info(name, args):
        info = _extract_struct(args[-1], profile_abi.GemmInfo)
        info.actual_backend = OZAKI_BACKEND_METAL
        info.precision_semantics = OZAKI_PRECISION_EMULATED_INT8
        info.actual_s = 14

    big_c = np.arange(10 * 12, dtype=np.float64).reshape(10, 12)
    big_f = np.asfortranarray(big_c)

    with _mock_context(monkeypatch, with_phase4=True, rc=0, info_hook=_populate_info) as (mock_ctx, _, calls):
        # All 8 (RowMajor|ColMajor) x (NN|NT|TN|TT) with padded submatrix views -> ZERO COPY.
        for order_str, expected_order in (("C", OZAKI_ROW_MAJOR), ("F", OZAKI_COL_MAJOR)):
            parent = big_c if order_str == "C" else big_f
            expected_ld = 12 if order_str == "C" else 10
            for ta in (False, True):
                for tb in (False, True):
                    calls.clear()
                    A_sub = parent[1:5, 2:5] if ta else parent[1:4, 2:6]  # op(A) is (3, 4)
                    B_sub = parent[2:7, 3:7] if tb else parent[2:6, 3:8]  # op(B) is (4, 5)
                    C_sub = parent[3:6, 4:9]                              # C is (3, 5)

                    out, info = mock_ctx.gemm(
                        A_sub, B_sub,
                        alpha=1.5, beta=-0.25, C=C_sub,
                        trans_a=ta, trans_b=tb, order=order_str,
                        s=14, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
                        backend="metal", cpu_fallback="accelerate",
                        panel_rows=2, slots=2, k_block_size=512,
                        tile_swizzle_log2=2, auto_min_flops=123456789012,
                        return_info=True,
                    )
                    assert out is C_sub
                    assert info["actual_backend"] == OZAKI_BACKEND_METAL
                    assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
                    assert len(calls) == 1
                    fn_name, args = calls[0]
                    assert fn_name == "ozaki_metal_dgemm_blas"
                    (
                        _ptr, c_ord, c_ta, c_tb, M, N, K,
                        alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc,
                        opts_ref, _info_ref,
                    ) = args
                    assert c_ord == expected_order
                    assert c_ta == (OZAKI_TRANS if ta else OZAKI_NO_TRANS)
                    assert c_tb == (OZAKI_TRANS if tb else OZAKI_NO_TRANS)
                    assert (M, N, K) == (3, 5, 4)
                    assert alpha == 1.5 and beta == -0.25
                    assert _ptr_addr(a_ptr) == A_sub.ctypes.data
                    assert _ptr_addr(b_ptr) == B_sub.ctypes.data
                    assert _ptr_addr(c_ptr) == C_sub.ctypes.data
                    assert (lda, ldb, ldc) == (expected_ld, expected_ld, expected_ld)
                    opts = _extract_struct(opts_ref, profile_abi.GemmOptions)
                    assert opts.s == 14
                    assert opts.scale_mode == OZAKI_SCALE_ACCU
                    assert opts.backend == OZAKI_BACKEND_METAL
                    assert opts.cpu_fallback_backend == OZAKI_BACKEND_ACCELERATE
                    assert opts.schedule == 2 and opts.panel_rows == 2
                    assert opts.k_block_size == 512 and opts.tile_swizzle_log2 == 2
                    assert opts.auto_min_flops == 123456789012

        # order=None auto-detects ColMajor from F-order C (zero copy), and default cpu_fallback is AUTO (0).
        calls.clear()
        C_f = big_f[1:4, 2:7]
        out_auto = mock_ctx.gemm(big_f[0:3, 0:4], big_f[0:4, 0:5], C=C_f, beta=1.0)
        assert out_auto is C_f
        assert calls[0][1][1] == OZAKI_COL_MAJOR
        assert calls[0][1][14] == 10
        default_opts = _extract_struct(calls[0][1][15], profile_abi.GemmOptions)
        assert default_opts.s == 16
        assert default_opts.backend == OZAKI_BACKEND_AUTO
        assert default_opts.cpu_fallback_backend == OZAKI_BACKEND_AUTO

        # Explicit cpu_fallback="auto", 0, and None all marshal OZAKI_BACKEND_AUTO (0).
        for fb_auto in ("auto", "AUTO", OZAKI_BACKEND_AUTO, None):
            calls.clear()
            mock_ctx.gemm(big_c[:2, :3], big_c[:3, :2], cpu_fallback=fb_auto)
            fb_opts = _extract_struct(calls[0][1][15], profile_abi.GemmOptions)
            assert fb_opts.cpu_fallback_backend == OZAKI_BACKEND_AUTO
            calls.clear()
            mock_ctx.gemm_batched(np.ones((2, 2, 3)), np.ones((2, 3, 2)), cpu_fallback=fb_auto)
            fb_b_opts = _extract_struct(calls[0][1][19], profile_abi.GemmOptions)
            assert fb_b_opts.cpu_fallback_backend == OZAKI_BACKEND_AUTO

        # Zero-dimension (M=0, N=0, K=0) calls pass valid req_ld >= 1 and return exact empty shape.
        for shape_a, shape_b, exp_c in (((0, 4), (4, 5), (0, 5)), ((3, 4), (4, 0), (3, 0)), ((3, 0), (0, 5), (3, 5))):
            calls.clear()
            out_empty = mock_ctx.gemm(np.empty(shape_a), np.empty(shape_b), beta=1.0 if 0 in exp_c else 0.0)
            assert out_empty.shape == exp_c
            assert len(calls) == 1
            assert calls[0][1][9] >= 1 and calls[0][1][11] >= 1 and calls[0][1][14] >= 1

        # Strided 3D gemm_batched: padded RowMajor + broadcast B (stride_b=0) + ColMajor C_batch=None.
        calls.clear()
        A3_big = np.zeros((4, 6, 8), dtype=np.float64)
        A3_sub = A3_big[:, 1:4, 2:6]  # (4, 3, 4), stride_a=48, lda=8
        B2_shared = np.zeros((4, 5), dtype=np.float64)
        B3_bcast = np.broadcast_to(B2_shared, (4, 4, 5))  # stride_b=0, ldb=5
        C3 = mock_ctx.gemm_batched(A3_sub, B3_bcast, alpha=2.0, beta=0.0, backend="metal")
        assert isinstance(C3, np.ndarray) and C3.shape == (4, 3, 5)
        assert calls[0][0] == "ozaki_metal_dgemm_strided_batched"
        s_args = calls[0][1]
        assert (s_args[4], s_args[5], s_args[6]) == (3, 5, 4)
        assert _ptr_addr(s_args[8]) == A3_sub.ctypes.data and s_args[9] == 8 and s_args[10] == 48
        assert _ptr_addr(s_args[11]) == B2_shared.ctypes.data and s_args[12] == 5 and s_args[13] == 0
        assert s_args[16] == 5 and s_args[17] == 15 and s_args[18] == 4
        assert _extract_struct(s_args[19], profile_abi.GemmOptions).s == 16

        # Strided 3D with order='F' and C_batch=None allocates F-contiguous 2D slices!
        calls.clear()
        C3_f = mock_ctx.gemm_batched(np.zeros((3, 4, 5)), np.zeros((3, 5, 6)), order="F")
        assert C3_f.shape == (3, 4, 6)
        assert C3_f.strides == (24 * 8, 8, 4 * 8)
        assert calls[0][1][1] == OZAKI_COL_MAJOR
        assert calls[0][1][16] == 4 and calls[0][1][17] == 24

        # Strided 3D with batch_count=0 (both C_batch=None and explicit empty C_batch).
        calls.clear()
        C3_zero = mock_ctx.gemm_batched(np.empty((0, 3, 4)), np.empty((0, 4, 5)), beta=1.0)
        assert C3_zero.shape == (0, 3, 5)
        assert calls[0][1][18] == 0
        C3_zero_in = np.empty((0, 3, 5), dtype=np.float64)
        out_zero_in = mock_ctx.gemm_batched(np.empty((0, 3, 4)), np.empty((0, 4, 5)), C_batch=C3_zero_in, beta=1.0)
        assert out_zero_in is C3_zero_in

        # Pointer-list gemm_batched: exact pointer array marshalling + C_batch=None & in-place & empty.
        calls.clear()
        A_list = [big_c[i : i + 3, 1:5] for i in range(3)]
        B_list = [big_c[i : i + 4, 2:7] for i in range(3)]
        C_list = [big_c[i * 3 : i * 3 + 3, 5:10] for i in range(3)]  # disjoint row bands (0..2, 3..5, 6..8)
        out_list, info_list = mock_ctx.gemm_batched(A_list, B_list, C_batch=C_list, beta=1.0, return_info=True)
        assert out_list is C_list
        assert info_list["actual_backend"] == OZAKI_BACKEND_METAL
        assert calls[0][0] == "ozaki_metal_dgemm_batch"
        b_args = calls[0][1]
        assert (b_args[4], b_args[5], b_args[6]) == (3, 5, 4)
        assert (b_args[9], b_args[11], b_args[14], b_args[15]) == (12, 12, 12, 3)
        for i in range(3):
            assert _ptr_addr(b_args[8][i]) == A_list[i].ctypes.data
            assert _ptr_addr(b_args[10][i]) == B_list[i].ctypes.data
            assert _ptr_addr(b_args[13][i]) == C_list[i].ctypes.data

        out_alloc = mock_ctx.gemm_batched(A_list, B_list)
        assert isinstance(out_alloc, list) and len(out_alloc) == 3
        assert all(arr.shape == (3, 5) and arr.dtype == np.float64 for arr in out_alloc)

        out_empty_list = mock_ctx.gemm_batched([], [], beta=1.0)
        assert out_empty_list == []

    # Non-zero C return code raises RuntimeError.
    with _mock_context(monkeypatch, with_phase4=True, rc=-1) as (err_ctx, _, _):
        with pytest.raises(RuntimeError, match="ozaki_metal_dgemm_blas failed"):
            err_ctx.gemm(np.ones((2, 2)), np.ones((2, 2)))
        with pytest.raises(RuntimeError, match="ozaki_metal_dgemm_strided_batched failed"):
            err_ctx.gemm_batched(np.ones((2, 2, 2)), np.ones((2, 2, 2)))
        with pytest.raises(RuntimeError, match="ozaki_metal_dgemm_batch failed"):
            err_ctx.gemm_batched([np.ones((2, 2))], [np.ones((2, 2))])

    # Missing Phase 4 C symbols raise NotImplementedError cleanly after Python validation.
    with _mock_context(monkeypatch, with_phase4=False) as (old_ctx, _, _):
        with pytest.raises(NotImplementedError, match="ozaki_metal_dgemm_blas"):
            old_ctx.gemm(np.ones((2, 2)), np.ones((2, 2)))
        with pytest.raises(NotImplementedError, match="ozaki_metal_dgemm_strided_batched"):
            old_ctx.gemm_batched(np.ones((2, 2, 2)), np.ones((2, 2, 2)))
        with pytest.raises(NotImplementedError, match="ozaki_metal_dgemm_batch"):
            old_ctx.gemm_batched([np.ones((2, 2))], [np.ones((2, 2))])


def test_gemm_strict_validation_bool_dtypes_views_and_python_o(monkeypatch):
    A = np.ones((2, 3), dtype=np.float64)
    B = np.ones((3, 2), dtype=np.float64)
    A3 = np.ones((2, 2, 3), dtype=np.float64)
    B3 = np.ones((2, 3, 2), dtype=np.float64)

    with _mock_context(monkeypatch, with_phase4=True, rc=0) as (mock_ctx, _, _):
        # 1) Strict bool rejection on all non-bool scalar/enum/option parameters.
        for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
            for kw in (
                {"alpha": bad_bool},
                {"beta": bad_bool},
                {"order": bad_bool},
                {"s": bad_bool},
                {"scale_mode": bad_bool},
                {"crt_mode": bad_bool},
                {"backend": bad_bool},
                {"cpu_fallback": bad_bool},
                {"panel_rows": bad_bool},
                {"slots": bad_bool},
                {"scale_backend": bad_bool},
                {"encode_backend": bad_bool},
                {"k_block_size": bad_bool},
                {"tile_swizzle_log2": bad_bool},
                {"auto_min_flops": bad_bool},
            ):
                with pytest.raises(TypeError):
                    mock_ctx.gemm(A, B, **kw)
                with pytest.raises(TypeError):
                    mock_ctx.gemm_batched(A3, B3, **kw)

        # Non-bool return_info / profile rejected with TypeError.
        for bad_flag in (0, 1, "yes", None):
            with pytest.raises(TypeError):
                mock_ctx.gemm(A, B, return_info=bad_flag)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                mock_ctx.gemm_batched(A3, B3, return_info=bad_flag)  # type: ignore[arg-type]
        for bad_prof in (0, 1, 1.0, None):
            with pytest.raises(TypeError):
                mock_ctx.gemm(A, B, profile=bad_prof)  # type: ignore[arg-type]

        # 2) Invalid enum / range / option values rejected with ValueError.
        for kw in (
            {"backend": "cuda"},
            {"backend": 99},
            {"cpu_fallback": "metal"},
            {"cpu_fallback": "cuda"},
            {"cpu_fallback": OZAKI_BACKEND_METAL},
            {"cpu_fallback": 99},
            {"order": "X"},
            {"order": 100},
            {"trans_a": 1},
            {"trans_b": 0},
            {"s": 0},
            {"s": 25},
            {"scale_mode": 2},
            {"crt_mode": 5},
            {"panel_rows": -1},
            {"slots": 3},
            {"panel_rows": 0, "slots": 2},
            {"scale_backend": "metal"},
            {"encode_backend": "cpu_neon"},
            {"k_block_size": -1},
            {"tile_swizzle_log2": -1},
            {"tile_swizzle_log2": 5},
            {"auto_min_flops": -1},
            {"auto_min_flops": 1 << 64},
            {"profile": "unknown"},
        ):
            with pytest.raises(ValueError):
                mock_ctx.gemm(A, B, **kw)

        # 3) Strict real-numeric dtype allowlist (reject bool, complex, object, str, bytes, datetime, timedelta).
        non_real_2d = [
            np.ones((2, 2), dtype=np.bool_),
            np.ones((2, 2), dtype=np.complex128),
            np.array([[True, False], [False, True]], dtype=object),
            np.array([[1.0, 2.0], [3.0, 4.0]], dtype=object),
            np.array([["1.0", "2.0"], ["3.0", "4.0"]]),
            np.array([[b"1.0", b"2.0"], [b"3.0", b"4.0"]]),
            np.array([["2026-01-01", "2026-01-02"], ["2026-01-03", "2026-01-04"]], dtype="datetime64[D]"),
            np.array([[1, 2], [3, 4]], dtype="timedelta64[s]"),
        ]
        eye2 = np.eye(2, dtype=np.float64)
        eye3 = np.broadcast_to(eye2, (2, 2, 2)).copy()
        for bad_2d in non_real_2d:
            with pytest.raises(TypeError):
                mock_ctx.gemm(bad_2d, eye2)
            with pytest.raises(TypeError):
                mock_ctx.gemm(eye2, bad_2d)
            bad_3d = np.stack([bad_2d, bad_2d], axis=0)
            with pytest.raises(TypeError):
                mock_ctx.gemm_batched(bad_3d, eye3)
            with pytest.raises(TypeError):
                mock_ctx.gemm_batched(eye3, bad_3d)
            with pytest.raises(TypeError):
                mock_ctx.gemm_batched([bad_2d], [eye2])

        # Real numeric non-f64 dtypes (int32, uint8, float32, float16, >f8) are accepted for A/B.
        for ok_dtype in (np.int32, np.uint8, np.float32, np.float16, np.dtype(">f8")):
            arr2 = np.ones((2, 2), dtype=ok_dtype)
            mock_ctx.gemm(arr2, eye2)
            mock_ctx.gemm_batched(np.ones((2, 2, 2), dtype=ok_dtype), eye3)

        # 4) Reject invalid views, read-only C, wrong dtype C, mismatched order, overlapping 3D C_batch, bad batches.
        big = np.zeros((8, 8), dtype=np.float64)
        for bad_c in (
            big[::-1, :2],               # negative row stride
            big[:2, ::-1],               # negative col stride
            big[:4:2, :4:2],             # non-unit inner stride
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 2), dtype=">f8"),
            np.zeros((2, 2), dtype=np.bool_),
            np.frombuffer(bytearray(100), dtype=np.float64, count=4, offset=1).reshape(2, 2),
        ):
            with pytest.raises(ValueError):
                mock_ctx.gemm(eye2, eye2, C=bad_c)

        ro_c = np.zeros((2, 2), dtype=np.float64)
        ro_c.setflags(write=False)
        with pytest.raises(ValueError, match="writeable"):
            mock_ctx.gemm(eye2, eye2, C=ro_c)
        with pytest.raises(TypeError):
            mock_ctx.gemm(eye2, eye2, C=[[0.0, 0.0], [0.0, 0.0]])  # type: ignore[arg-type]
        for nonzero_beta in (1.0, -1.0, math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="beta != 0.0"):
                mock_ctx.gemm(eye2, eye2, beta=nonzero_beta)
            with pytest.raises(ValueError, match="beta != 0.0"):
                mock_ctx.gemm_batched(eye3, eye3, beta=nonzero_beta)
            with pytest.raises(ValueError, match="beta != 0.0"):
                mock_ctx.gemm_batched([eye2, eye2], [eye2, eye2], beta=nonzero_beta)
        for zero_beta in (0.0, -0.0):
            mock_ctx.gemm(eye2, eye2, beta=zero_beta)
            mock_ctx.gemm_batched(eye3, eye3, beta=zero_beta)
            mock_ctx.gemm_batched([eye2, eye2], [eye2, eye2], beta=zero_beta)
        with pytest.raises(ValueError):
            mock_ctx.gemm(eye2, eye2, C=np.asfortranarray(np.zeros((2, 2))), order="C")
        with pytest.raises(ValueError):
            mock_ctx.gemm(eye2, eye2, C=np.zeros((2, 2), order="C"), order="F")

        # 3D C_batch validation: negative batch stride, overlapping slices, read-only, F-order 3D (non-unit matrix stride).
        raw3 = np.zeros((4, 4, 4), dtype=np.float64)
        overlap_c3 = np.lib.stride_tricks.as_strided(raw3, shape=(3, 2, 2), strides=(16, 16, 8))
        with pytest.raises(ValueError, match="overlapping"):
            mock_ctx.gemm_batched(np.ones((3, 2, 2)), np.ones((3, 2, 2)), C_batch=overlap_c3)
        with pytest.raises(ValueError, match="negative"):
            mock_ctx.gemm_batched(eye3[::-1], eye3)
        with pytest.raises(ValueError):
            mock_ctx.gemm_batched(eye3, eye3, C_batch=np.zeros((2, 2, 2), order="F"))
        ro_c3 = np.zeros((2, 2, 2), dtype=np.float64)
        ro_c3.setflags(write=False)
        with pytest.raises(ValueError, match="writeable"):
            mock_ctx.gemm_batched(eye3, eye3, C_batch=ro_c3)
        with pytest.raises(ValueError, match="beta != 0.0"):
            mock_ctx.gemm_batched(eye3, eye3, beta=1.0)
        with pytest.raises(ValueError, match="batch counts"):
            mock_ctx.gemm_batched(eye3, np.ones((3, 2, 2)))
        with pytest.raises(ValueError, match="3D"):
            mock_ctx.gemm_batched(eye2, eye2)
        with pytest.raises(TypeError):
            mock_ctx.gemm_batched("bad", "bad")

        # Pointer-list & mixed-mode overlap and mismatch checks.
        with pytest.raises(ValueError):
            mock_ctx.gemm_batched([np.ones((2, 2)), np.ones((3, 2))], [eye2, eye2])
        with pytest.raises(ValueError):
            mock_ctx.gemm_batched([big[:2, :2], np.ones((2, 2))], [eye2, eye2])  # lda=8 vs lda=2
        with pytest.raises(ValueError):
            mock_ctx.gemm_batched([eye2, eye2], [eye2])
        with pytest.raises(ValueError):
            mock_ctx.gemm_batched([eye2, eye2], [eye2, eye2], C_batch=[big[:2, :2], np.zeros((2, 2))])

        # Duplicate C_batch, partially overlapping C_batch slices, and mixed 3D overlapping C_batch rejected.
        c_dup = np.zeros((2, 2), dtype=np.float64)
        with pytest.raises(ValueError, match="overlapping"):
            mock_ctx.gemm_batched([eye2, eye2], [eye2, eye2], C_batch=[c_dup, c_dup])
        with pytest.raises(ValueError, match="overlapping"):
            mock_ctx.gemm_batched([np.ones((3, 3))] * 2, [np.ones((3, 3))] * 2, C_batch=[big[:3, :3], big[1:4, 1:4]])
        with pytest.raises(ValueError, match="overlapping"):
            mock_ctx.gemm_batched([eye2] * 3, [eye2] * 3, C_batch=overlap_c3)

        # Disjoint interleaved strided C_batch views (active offsets {0,4} vs {1,5}) MUST be accepted!
        interleaved_buf = np.zeros(8, dtype=np.float64)
        disjoint_c3 = np.ndarray((2, 2, 1), dtype=np.float64, buffer=interleaved_buf, strides=(8, 32, 8))
        out_disj_3d = mock_ctx.gemm_batched(np.ones((2, 2, 1)), np.ones((2, 1, 1)), C_batch=disjoint_c3, order="C")
        assert out_disj_3d is disjoint_c3
        disj_c_list = [disjoint_c3[0], disjoint_c3[1]]
        out_disj_list = mock_ctx.gemm_batched(
            [np.ones((2, 1)), np.ones((2, 1))],
            [np.ones((1, 1)), np.ones((1, 1))],
            C_batch=disj_c_list,
            order="C",
        )
        assert out_disj_list is disj_c_list

        # 4 interleaved slices {0,4}, {1,5}, {2,6}, {3,7} are disjoint; adding 5th {4,8} collides with slice 0!
        buf12 = np.zeros(12, dtype=np.float64)
        disj4 = np.ndarray((4, 2, 1), dtype=np.float64, buffer=buf12, strides=(8, 32, 8))
        assert mock_ctx.gemm_batched(np.ones((4, 2, 1)), np.ones((4, 1, 1)), C_batch=disj4, order="C") is disj4
        coll5 = np.ndarray((5, 2, 1), dtype=np.float64, buffer=buf12, strides=(8, 32, 8))
        with pytest.raises(ValueError, match="overlapping"):
            mock_ctx.gemm_batched(np.ones((5, 2, 1)), np.ones((5, 1, 1)), C_batch=coll5, order="C")
        # Non-adjacent collision in pointer list ({0,4}, {1,5}, {4,8}): adjacent pairs disjoint, 0 vs 2 overlaps!
        with pytest.raises(ValueError, match="overlapping"):
            mock_ctx.gemm_batched(
                [np.ones((2, 1))] * 3,
                [np.ones((1, 1))] * 3,
                C_batch=[coll5[0], coll5[1], coll5[4]],
                order="C",
            )

        # Mixed Python bool/int nested sequences MUST be rejected before NumPy upcasting!
        for bad_seq in (
            [[True, 2]],
            [[np.bool_(False), 1.5]],
            [[1, 2], [3, True]],
            [np.array([True, False]), np.array([1, 2])],
        ):
            with pytest.raises(TypeError):
                mock_ctx.gemm(bad_seq, np.ones((2, 1)))
            with pytest.raises(TypeError):
                mock_ctx.gemm(np.ones((1, len(bad_seq))), bad_seq)
            with pytest.raises(TypeError):
                mock_ctx.gemm_batched([bad_seq], [np.ones((2, 1))])

        # Mixed-mode batch_count==0 must still validate 3D ndarray strides (negative / misaligned).
        base_3d = np.zeros((2, 3, 4), dtype=np.float64)
        empty_neg_batch = np.lib.stride_tricks.as_strided(base_3d, shape=(0, 3, 4), strides=(-96, 32, 8))
        empty_neg_row = base_3d[:, ::-1, :][:0]
        assert empty_neg_batch.shape == (0, 3, 4) and empty_neg_batch.strides[0] < 0
        assert empty_neg_row.shape == (0, 3, 4) and empty_neg_row.strides[1] < 0
        for empty_neg in (empty_neg_batch, empty_neg_row):
            with pytest.raises(ValueError, match="negative"):
                mock_ctx.gemm_batched(empty_neg, [])
            with pytest.raises(ValueError, match="negative"):
                mock_ctx.gemm_batched([], empty_neg)
            with pytest.raises(ValueError, match="negative"):
                mock_ctx.gemm_batched([], [], C_batch=empty_neg)
        bad_stride_raw = np.frombuffer(bytearray(256), dtype=np.uint8)
        empty_misaligned = np.lib.stride_tricks.as_strided(
            bad_stride_raw.view(np.float64)[:1], shape=(0, 2, 2), strides=(3, 16, 8)
        )
        with pytest.raises(ValueError, match="8-byte-aligned"):
            mock_ctx.gemm_batched(empty_misaligned, [])
        with pytest.raises(ValueError, match="8-byte-aligned"):
            mock_ctx.gemm_batched([], [], C_batch=empty_misaligned)

        # Closed context raises RuntimeError.
        mock_ctx.close()
        with pytest.raises(RuntimeError, match="closed"):
            mock_ctx.gemm(eye2, eye2)
        with pytest.raises(RuntimeError, match="closed"):
            mock_ctx.gemm_batched(eye3, eye3)

    # 5) Verify validation remains active under `python -O` (ZERO assert-based validation).
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(metal_ozaki.__file__))
    code = (
        "import numpy as np\n"
        "from metal_ozaki import _metal_profile as mp\n"
        "from metal_ozaki import metal as m\n"
        "class FakeLib:\n"
        "    ozaki_metal_is_available = staticmethod(lambda: 1)\n"
        "    ozaki_metal_create = staticmethod(lambda p, b, c: 1)\n"
        "    ozaki_metal_destroy = staticmethod(lambda ptr: None)\n"
        "    ozaki_metal_dgemm_blas = staticmethod(lambda *a: 0)\n"
        "    ozaki_metal_dgemm_strided_batched = staticmethod(lambda *a: 0)\n"
        "    ozaki_metal_dgemm_batch = staticmethod(lambda *a: 0)\n"
        "m.metal_lib = lambda: FakeLib()\n"
        "ctx = m.MetalContext()\n"
        "A = np.ones((2, 2), dtype=np.float64)\n"
        "B = np.ones((2, 2), dtype=np.float64)\n"
        "A3 = np.ones((2, 2, 2), dtype=np.float64)\n"
        "B3 = np.ones((2, 2, 2), dtype=np.float64)\n"
        "for fn in (\n"
        "    lambda: ctx.gemm(A, B, s=True),\n"
        "    lambda: ctx.gemm(A, B, backend='bogus'),\n"
        "    lambda: ctx.gemm(A, B, cpu_fallback='metal'),\n"
        "    lambda: ctx.gemm(A, B, cpu_fallback=1),\n"
        "    lambda: ctx.gemm(A, B, cpu_fallback=True),\n"
        "    lambda: ctx.gemm(A, B, tile_swizzle_log2=5),\n"
        "    lambda: ctx.gemm(np.ones((2, 2), dtype=np.bool_), B),\n"
        "    lambda: ctx.gemm([[True, 2]], [[3], [4]]),\n"
        "    lambda: ctx.gemm(A[::-1, :], B),\n"
        "    lambda: ctx.gemm(A, B, beta=1.0),\n"
        "    lambda: ctx.gemm(A, B, beta=float('nan')),\n"
        "    lambda: ctx.gemm(A, B, beta=float('inf')),\n"
        "    lambda: ctx.gemm_batched(A3[::-1], B3),\n"
        "    lambda: ctx.gemm_batched([A, A], [B, B], C_batch=[A, A]),\n"
        "    lambda: mp.setup_gemm_options(4, auto_min_flops=-1),\n"
        "):\n"
        "    try:\n"
        "        fn()\n"
        "    except (TypeError, ValueError):\n"
        "        continue\n"
        "    raise SystemExit('validation bypassed under python -O')\n"
        "for ok_fb in ('auto', 0, None):\n"
        "    ctx.gemm(A, B, cpu_fallback=ok_fb)\n"
        "ctx.close()\n"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_openblas_discovery_autoregister_doctor_and_missing_hints(monkeypatch, capsys, tmp_path):
    import ast
    from pathlib import Path
    from metal_ozaki import _lib as lib_mod

    # 1) All wrapper modules contain ZERO bare assert statements (python -O safe).
    wrapper_dir = Path(metal_ozaki.__file__).resolve().parent
    for fname in ("__init__.py", "_lib.py", "_metal_profile.py", "metal.py", "solver.py"):
        fpath = wrapper_dir / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert assert_lines == [], f"{fname} contains bare assert(s) at lines {assert_lines}"

    # 2) doctor is exported in metal_ozaki.__all__ and rejects non-bool print_report.
    assert "doctor" in metal_ozaki.__all__
    assert metal_ozaki.doctor is lib_mod.doctor
    for bad_flag in (0, 1, "yes", None):
        with pytest.raises(TypeError):
            metal_ozaki.doctor(print_report=bad_flag)  # type: ignore[arg-type]

    # 3) _discover_openblas_dylib priority & ILP64 (openblas64) rejection.
    f_env1 = tmp_path / "env1_openblas.dylib"
    f_env2 = tmp_path / "env2_openblas.dylib"
    f_ilp64 = tmp_path / "libOpenBLAS64_custom.dylib"
    f_scipy = tmp_path / "scipy_openblas.dylib"
    f_brew = tmp_path / "brew_openblas.dylib"
    for p in (f_env1, f_env2, f_ilp64, f_scipy, f_brew):
        p.write_bytes(b"")

    with monkeypatch.context() as mp:
        mp.setenv("OZAKI_OPENBLAS_DYLIB", str(f_env1))
        mp.setenv("OPENBLAS_DYLIB", str(f_env2))
        mp.setattr(lib_mod, "_discover_scipy_openblas_dylib", lambda: str(f_scipy))
        mp.setattr(lib_mod, "_HOMEBREW_OPENBLAS_CANDIDATES", (str(f_brew),))
        assert lib_mod._discover_openblas_dylib() == str(f_env1)

        # ILP64 path (direct or via symlink) in OZAKI_OPENBLAS_DYLIB is skipped (case-insensitive).
        mp.setenv("OZAKI_OPENBLAS_DYLIB", str(f_ilp64))
        assert lib_mod._discover_openblas_dylib() == str(f_env2)
        f_ilp64_link = tmp_path / "libopenblas_alias.dylib"
        f_ilp64_link.symlink_to(f_ilp64)
        mp.setenv("OZAKI_OPENBLAS_DYLIB", str(f_ilp64_link))
        assert lib_mod._discover_openblas_dylib() == str(f_env2)

        mp.delenv("OZAKI_OPENBLAS_DYLIB", raising=False)
        assert lib_mod._discover_openblas_dylib() == str(f_env2)

        mp.delenv("OPENBLAS_DYLIB", raising=False)
        assert lib_mod._discover_openblas_dylib() == str(f_scipy)

        mp.setattr(lib_mod, "_discover_scipy_openblas_dylib", lambda: None)
        assert lib_mod._discover_openblas_dylib() == str(f_brew)

        mp.setattr(lib_mod, "_HOMEBREW_OPENBLAS_CANDIDATES", (str(f_ilp64), str(tmp_path / "missing.dylib")))
        assert lib_mod._discover_openblas_dylib() is None

    # 4) _bind_cpu_blas_symbols & _autoregister_scipy_openblas.
    class _Sym:
        argtypes = None
        restype = None

        def __init__(self):
            self.calls = []

        def __call__(self, *args):
            self.calls.append(args)

    class _CpuLib:
        def __init__(self):
            self.ozaki_cpu_set_openblas_path = _Sym()
            self.ozaki_cpu_openblas_resolved_path = _Sym()
            self.ozaki_cpu_openblas_available = _Sym()
            self.ozaki_cpu_openblas_has_lapack = _Sym()
            self.ozaki_cpu_accelerate_available = _Sym()
            self.ozaki_cpu_resolve_auto_backend = _Sym()

    # Empty object binding is a safe no-op.
    lib_mod._bind_cpu_blas_symbols(object())
    cpu_lib = _CpuLib()
    lib_mod._bind_cpu_blas_symbols(cpu_lib)
    assert cpu_lib.ozaki_cpu_set_openblas_path.argtypes == [ctypes.c_char_p]
    assert cpu_lib.ozaki_cpu_set_openblas_path.restype is None
    assert cpu_lib.ozaki_cpu_openblas_resolved_path.argtypes == []
    assert cpu_lib.ozaki_cpu_openblas_resolved_path.restype is ctypes.c_char_p
    assert cpu_lib.ozaki_cpu_openblas_available.restype is ctypes.c_int
    assert cpu_lib.ozaki_cpu_openblas_has_lapack.restype is ctypes.c_int
    assert cpu_lib.ozaki_cpu_accelerate_available.restype is ctypes.c_int
    assert cpu_lib.ozaki_cpu_resolve_auto_backend.argtypes == [ctypes.c_int]
    assert cpu_lib.ozaki_cpu_resolve_auto_backend.restype is ctypes.c_int

    with monkeypatch.context() as mp:
        mp.delenv("OZAKI_OPENBLAS_DYLIB", raising=False)
        mp.delenv("OPENBLAS_DYLIB", raising=False)
        mp.setattr(lib_mod, "_discover_scipy_openblas_dylib", lambda: str(f_scipy))
        lib_mod._autoregister_scipy_openblas(cpu_lib)
        assert cpu_lib.ozaki_cpu_set_openblas_path.calls == [(os.fsencode(str(f_scipy)),)]

        # Env var set -> STILL registers scipy_openblas32 as fallback (C checks env vars first).
        cpu_lib.ozaki_cpu_set_openblas_path.calls.clear()
        mp.setenv("OZAKI_OPENBLAS_DYLIB", str(f_env1))
        lib_mod._autoregister_scipy_openblas(cpu_lib)
        assert cpu_lib.ozaki_cpu_set_openblas_path.calls == [(os.fsencode(str(f_scipy)),)]

    # 5) doctor() output with missing OpenBLAS vs available OpenBLAS & silent print_report=False.
    class _DoctorMockLib:
        def __init__(self, *, has_ob: bool, has_lapack: bool, has_accel: bool = True, path: bytes | None = None):
            self.resolve_calls = 0
            self.ozaki_metal_is_available = lambda: 1
            self.ozaki_cpu_openblas_available = lambda: 1 if has_ob else 0
            self.ozaki_cpu_openblas_has_lapack = lambda: 1 if has_lapack else 0
            self.ozaki_cpu_openblas_resolved_path = lambda: path
            self.ozaki_cpu_accelerate_available = lambda: 1 if has_accel else 0

        def ozaki_cpu_resolve_auto_backend(self, _need_lapack: int) -> int:
            self.resolve_calls += 1
            raise AssertionError("doctor() must not call ozaki_cpu_resolve_auto_backend (stderr side effect)")

    with monkeypatch.context() as mp:
        missing_lib = _DoctorMockLib(has_ob=False, has_lapack=False, has_accel=True, path=None)
        mp.setattr("metal_ozaki.api.lib", lambda: missing_lib)
        mp.setattr("metal_ozaki.metal.metal_lib", lambda: missing_lib)
        mp.setattr(lib_mod, "_discover_openblas_dylib", lambda: None)
        rep_miss = metal_ozaki.doctor(print_report=True)
        captured_miss = capsys.readouterr()
        out_miss = captured_miss.out
        assert captured_miss.err == ""
        assert missing_lib.resolve_calls == 0
        assert rep_miss["metal_available"] is True
        assert rep_miss["openblas_available"] is False
        assert rep_miss["openblas_has_lapack"] is False
        assert rep_miss["openblas_resolved_path"] is None
        assert rep_miss["accelerate_available"] is True
        assert rep_miss["auto_cpu_backend_dgemm"] == OZAKI_BACKEND_ACCELERATE
        assert rep_miss["auto_cpu_backend_dgemm_name"] == "accelerate"
        assert rep_miss["auto_cpu_backend_solver"] == OZAKI_BACKEND_ACCELERATE
        assert rep_miss["auto_cpu_backend_solver_name"] == "accelerate"
        assert any("brew install openblas" in h for h in rep_miss["install_hints"])
        assert any("scipy-openblas32" in h for h in rep_miss["install_hints"])
        assert any("OZAKI_OPENBLAS_DYLIB" in h for h in rep_miss["install_hints"])
        assert "brew install openblas" in out_miss
        assert "uv pip install scipy-openblas32" in out_miss
        assert "OZAKI_OPENBLAS_DYLIB" in out_miss

        # Neither OpenBLAS nor Accelerate available -> doctor(print_report=False) stays 100% silent.
        neon_only_lib = _DoctorMockLib(has_ob=False, has_lapack=False, has_accel=False, path=None)
        mp.setattr("metal_ozaki.api.lib", lambda: neon_only_lib)
        mp.setattr("metal_ozaki.metal.metal_lib", lambda: neon_only_lib)
        rep_neon = metal_ozaki.doctor(print_report=False)
        captured_neon = capsys.readouterr()
        assert captured_neon.out == ""
        assert captured_neon.err == ""
        assert neon_only_lib.resolve_calls == 0
        assert rep_neon["auto_cpu_backend_dgemm"] == OZAKI_BACKEND_CPU_NEON
        assert rep_neon["auto_cpu_backend_solver"] == OZAKI_BACKEND_CPU_NEON

        ok_lib = _DoctorMockLib(has_ob=True, has_lapack=True, path=b"/opt/homebrew/opt/openblas/lib/libopenblas.dylib")
        mp.setattr("metal_ozaki.api.lib", lambda: ok_lib)
        mp.setattr("metal_ozaki.metal.metal_lib", lambda: ok_lib)
        rep_ok = metal_ozaki.doctor(print_report=False)
        captured_ok = capsys.readouterr()
        assert captured_ok.out == ""
        assert captured_ok.err == ""
        assert ok_lib.resolve_calls == 0
        assert rep_ok["openblas_available"] is True
        assert rep_ok["openblas_has_lapack"] is True
        assert rep_ok["openblas_resolved_path"] == "/opt/homebrew/opt/openblas/lib/libopenblas.dylib"
        assert rep_ok["auto_cpu_backend_dgemm"] == OZAKI_BACKEND_OPENBLAS
        assert rep_ok["auto_cpu_backend_solver"] == OZAKI_BACKEND_OPENBLAS
        assert rep_ok["install_hints"] == []

    # 6) Explicit backend='openblas' raises hints; cpu_fallback='openblas' does NOT eagerly reject
    #    when Metal / 0-dim / GPU-routed AUTO succeeds, and Metal failures are never misattributed!
    with _mock_context(monkeypatch, with_phase4=True, rc=0) as (mock_ctx, fake_lib, _):
        fake_lib.ozaki_cpu_openblas_available = lambda: 0
        A2 = np.ones((2, 2), dtype=np.float64)
        A3 = np.ones((2, 2, 2), dtype=np.float64)
        A0 = np.empty((0, 2), dtype=np.float64)
        for call in (
            lambda: mock_ctx.gemm(A2, A2, backend="openblas"),
            lambda: mock_ctx.gemm_batched(A3, A3, backend="openblas"),
            lambda: mock_ctx.gemm_batched([A2], [A2], backend="openblas"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                call()
            msg = str(exc_info.value)
            assert "brew install openblas" in msg
            assert "scipy-openblas32" in msg
            assert "OZAKI_OPENBLAS_DYLIB" in msg

        # Non-eager cpu_fallback='openblas': backend='metal', M==0, and rc==0 AUTO calls MUST succeed!
        mock_ctx.gemm(A2, A2, backend="metal", cpu_fallback="openblas")
        mock_ctx.gemm(A0, A2, backend="auto", cpu_fallback="openblas")
        mock_ctx.gemm(A2, A2, backend="auto", cpu_fallback="openblas")
        mock_ctx.gemm_batched(A3, A3, backend="metal", cpu_fallback="openblas")
        mock_ctx.gemm_batched([A2], [A2], backend="auto", cpu_fallback="openblas")

    with _mock_context(monkeypatch, with_phase4=True, rc=-1) as (mock_ctx, fake_lib, _):
        fake_lib.ozaki_cpu_openblas_available = lambda: 0
        A2 = np.ones((2, 2), dtype=np.float64)
        A3 = np.ones((2, 2, 2), dtype=np.float64)
        with monkeypatch.context() as mp:
            mp.delenv("OZAKI_BACKEND", raising=False)
            mp.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)
            # AUTO falling back to unavailable cpu_fallback='openblas' reports OpenBLAS install hints.
            for call in (
                lambda: mock_ctx.gemm(A2, A2, backend="auto", cpu_fallback="openblas"),
                lambda: mock_ctx.gemm_batched(A3, A3, backend="auto", cpu_fallback="openblas"),
                lambda: mock_ctx.gemm_batched([A2], [A2], backend="auto", cpu_fallback="openblas"),
            ):
                with pytest.raises(RuntimeError) as exc_info:
                    call()
                msg = str(exc_info.value)
                assert "OpenBLAS backend is unavailable" in msg
                assert "brew install openblas" in msg

            # Explicit backend='metal' failure (e.g. NaN) must NEVER be misattributed to OpenBLAS
            # even when OZAKI_AUTO_FALLBACK_CPU=openblas or cpu_fallback='openblas'!
            mp.setenv("OZAKI_AUTO_FALLBACK_CPU", "openblas")
            for call in (
                lambda: mock_ctx.gemm(A2, A2, backend="metal"),
                lambda: mock_ctx.gemm(A2, A2, backend="metal", cpu_fallback="openblas"),
                lambda: mock_ctx.gemm_batched(A3, A3, backend="metal"),
            ):
                with pytest.raises(RuntimeError) as exc_info:
                    call()
                msg = str(exc_info.value)
                assert "OpenBLAS" not in msg
                assert "brew install openblas" not in msg

            # backend='auto' overridden by OZAKI_BACKEND=metal must also NOT blame OpenBLAS!
            mp.setenv("OZAKI_BACKEND", "metal")
            with pytest.raises(RuntimeError) as exc_info:
                mock_ctx.gemm(A2, A2, backend="auto", cpu_fallback="auto")
            assert "OpenBLAS" not in str(exc_info.value)

            # Non-(-1) error codes (e.g. rc=-2 OOM / rc=-3 shader) and whitespace-only OZAKI_BACKEND
            # must NOT be attributed to missing OpenBLAS.
            from metal_ozaki import metal as metal_mod
            mp.delenv("OZAKI_BACKEND", raising=False)
            assert "OpenBLAS" not in metal_mod._format_gemm_failure(
                fake_lib, "ozaki_metal_dgemm_blas", -2, OZAKI_BACKEND_AUTO, OZAKI_BACKEND_OPENBLAS
            )
            mp.setenv("OZAKI_BACKEND", " ")
            assert "OpenBLAS" not in metal_mod._format_gemm_failure(
                fake_lib, "ozaki_metal_dgemm_blas", -1, OZAKI_BACKEND_AUTO, OZAKI_BACKEND_OPENBLAS
            )


def test_strided_batch_overlap_exact_matches_bruteforce_fuzz():
    from metal_ozaki.metal import _same_ld_slices_overlap, _strided_batch_slices_overlap

    rng = np.random.default_rng(4242)
    for _ in range(500):
        batch = int(rng.integers(1, 8))
        outer = int(rng.integers(1, 6))
        inner = int(rng.integers(1, 5))
        ld = int(rng.integers(inner, inner + 8))
        eb = int(rng.integers(0, outer * ld + 3))

        seen: set[int] = set()
        expected = False
        for b in range(batch):
            base = b * eb
            for r in range(outer):
                for c in range(inner):
                    off = base + r * ld + c
                    if off in seen:
                        expected = True
                        break
                    seen.add(off)
                if expected:
                    break
            if expected:
                break

        got = _strided_batch_slices_overlap(batch, outer, inner, ld, eb)
        assert got is expected, f"Mismatch for batch={batch}, outer={outer}, inner={inner}, ld={ld}, eb={eb}"

        # Also cross-check pairwise _same_ld_slices_overlap for slice 0 vs slice 1 when batch >= 2.
        if batch >= 2:
            s0 = {r * ld + c for r in range(outer) for c in range(inner)}
            s1 = {eb + r * ld + c for r in range(outer) for c in range(inner)}
            assert _same_ld_slices_overlap(0, eb * 8, outer, inner, ld) is bool(s0 & s1)


# ---------------------------------------------------------------------------
# 2. Live Metal Phase 4 BLAS tests (run live once m42-host integrates!)
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("alpha", [0.0, 1.0, -1.0, 0.5, -2.0, 1.5, 0.1, 1e-300, 1e300])
@pytest.mark.parametrize("beta", [0.0, 1.0, -1.0, 0.25, 0.1, -0.0])
def test_live_metal_blas_alpha_beta_sweep_matches_c11_and_oracle(ctx, alpha, beta):
    rng = np.random.default_rng(4100)
    M, N, K, s = 5, 4, 7, 16
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    C0 = rng.standard_normal((M, N))

    if abs(alpha) == 1e-300:
        # Exercise normal (~1e-300), subnormal (~1e-315), and signed-zero underflow (~1e-330).
        A[1, :] *= 1e-15
        A[2, :] *= 1e-30
        C0 = C0 * 1e-300
    elif abs(alpha) == 1e300:
        # Exercise finite near-DBL_MAX (~1e300) and overflow-to-Inf (~1e310) in one matrix.
        A[1, :] *= 1e10
        C0 = C0 * 1e10

    C_gpu = C0.copy()
    out, info = ctx.gemm(
        A, B,
        alpha=alpha, beta=beta, C=C_gpu,
        s=s, scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", return_info=True,
    )
    assert out is C_gpu

    C_ref = C0.copy()
    metal_ozaki.dgemm_blas_ref(
        A, B,
        alpha=alpha, beta=beta, C=C_ref,
        s=s, scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT,
    )
    assert np.array_equal(C_gpu.view(np.uint64), C_ref.view(np.uint64))

    if alpha == 0.0:
        oracle = ozaki_blas_exact_python(A, B, C0, alpha, beta, (), [], [])
    else:
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
        _, tr = metal_ozaki.dgemm_ref(A, B, s=s, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
        oracle = ozaki_blas_exact_python(
            A, B, C0, alpha, beta, STANDARD_MODULI[:s], tr["mu_A"].tolist(), tr["nu_B"].tolist()
        )
        assert oracle["range_violations"] == 0
    assert np.array_equal(C_gpu.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))


@requires_phase4_metal_blas
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_live_metal_blas_all_8_layouts_and_padded_views(ctx, order, trans_a, trans_b, scale_mode):
    rng = np.random.default_rng(4200 + int(trans_a) * 4 + int(trans_b) * 2 + scale_mode)
    M, N, K, s = 9, 7, 11, 14

    opA = rng.standard_normal((M, K))
    opB = rng.standard_normal((K, N))
    C0_base = rng.standard_normal((M, N))
    _, tr = metal_ozaki.dgemm_ref(opA, opB, s=s, scale_mode=scale_mode, return_trace=True)
    mu, nu = tr["mu_A"].tolist(), tr["nu_B"].tolist()

    # Embed A, B, and C inside larger padded parent arrays with NaN canaries in the padding!
    a_phys_shape = (K, M) if trans_a else (M, K)
    b_phys_shape = (N, K) if trans_b else (K, N)
    pad_a = np.full((a_phys_shape[0] + 5, a_phys_shape[1] + 7), math.nan, dtype=np.float64, order=order)
    pad_b = np.full((b_phys_shape[0] + 4, b_phys_shape[1] + 6), math.nan, dtype=np.float64, order=order)
    A_view = pad_a[2 : 2 + a_phys_shape[0], 3 : 3 + a_phys_shape[1]]
    B_view = pad_b[1 : 1 + b_phys_shape[0], 2 : 2 + b_phys_shape[1]]
    A_view[:, :] = opA.T if trans_a else opA
    B_view[:, :] = opB.T if trans_b else opB

    for alpha, beta, explicit_order in ((1.0, 0.0, order), (-1.25, 0.75, order), (0.5, -1.0, None)):
        sentinel = 12345.6789
        pad_c = np.full((M + 5, N + 6), sentinel, dtype=np.float64, order=order)
        # Put NaN canaries in the outer corners of pad_c to verify pre-write C0 scan ignores padding.
        pad_c[0, 0] = math.nan
        pad_c[-1, -1] = math.inf
        C_view = pad_c[2 : 2 + M, 3 : 3 + N]
        C_view[:, :] = C0_base

        got, info = ctx.gemm(
            A_view, B_view,
            alpha=alpha, beta=beta, C=C_view,
            trans_a=trans_a, trans_b=trans_b, order=explicit_order,
            s=s, scale_mode=scale_mode, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal", return_info=True,
        )
        assert got is C_view
        assert got.ctypes.data == C_view.ctypes.data
        assert info["actual_backend"] == OZAKI_BACKEND_METAL

        C_ref = C0_base.copy(order=order)
        metal_ozaki.dgemm_blas_ref(
            A_view, B_view,
            alpha=alpha, beta=beta, C=C_ref,
            trans_a=trans_a, trans_b=trans_b, order=order,
            s=s, scale_mode=scale_mode, crt_mode=OZAKI_CRT_EXACT_INT,
        )
        assert np.array_equal(got.view(np.uint64), C_ref.view(np.uint64))

        oracle = ozaki_blas_exact_python(
            A_view, B_view, C0_base, alpha, beta, STANDARD_MODULI[:s], mu, nu,
            trans_a=trans_a, trans_b=trans_b,
        )
        assert oracle["range_violations"] == 0
        assert np.array_equal(got.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))

        # Verify padding around C_view is 100% untouched.
        mask = np.ones_like(pad_c, dtype=bool)
        mask[2 : 2 + M, 3 : 3 + N] = False
        mask[0, 0] = False
        mask[-1, -1] = False
        assert np.all(pad_c[mask] == sentinel)
        assert math.isnan(pad_c[0, 0]) and math.isinf(pad_c[-1, -1])


@requires_phase4_metal_blas
@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_live_metal_blas_nontile_kblock_panels_crt_and_swizzle(ctx, scale_mode):
    rng = np.random.default_rng(4300 + scale_mode)

    # 1) Non-tile dims (37 x 53 x 71) + tile_swizzle_log2 in {0, 1, 2, 3}.
    A_nt = rng.uniform(-2.0, 2.0, size=(37, 71))
    B_nt = rng.uniform(-2.0, 2.0, size=(71, 53))
    C0_nt = rng.uniform(-1.0, 1.0, size=(37, 53))
    ref_nt = C0_nt.copy()
    metal_ozaki.dgemm_blas_ref(
        A_nt, B_nt, alpha=1.5, beta=-0.25, C=ref_nt, s=14,
        scale_mode=scale_mode, crt_mode=OZAKI_CRT_EXACT_INT,
    )
    for swizzle in (0, 1, 2, 3):
        c_got = C0_nt.copy()
        ctx.gemm(
            A_nt, B_nt, alpha=1.5, beta=-0.25, C=c_got, s=14,
            scale_mode=scale_mode, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal", tile_swizzle_log2=swizzle,
        )
        assert np.array_equal(c_got.view(np.uint64), ref_nt.view(np.uint64))

    # 2) Cross-K-block (K=1025) + tail panels (panel_rows=11, slots=2).
    M, N, K = 23, 35, 1025
    A_kb = rng.integers(-512, 513, size=(M, K)).astype(np.float64) / 512.0
    B_kb = rng.integers(-512, 513, size=(K, N)).astype(np.float64) / 512.0
    A_kb[0, :1024] = B_kb[:1024, 0] = math.nextafter(2.0, 0.0)
    A_kb[0, 1024] = B_kb[1024, 0] = 2.0**-8
    C0_kb = rng.uniform(-1.0, 1.0, size=(M, N))

    ref_kb = C0_kb.copy()
    metal_ozaki.dgemm_blas_ref(
        A_kb, B_kb, alpha=-1.0, beta=1.0, C=ref_kb, s=14,
        scale_mode=scale_mode, crt_mode=OZAKI_CRT_EXACT_INT, k_block_size=1024,
    )
    for panel_rows, slots in ((0, 1), (11, 2)):
        c_kb = C0_kb.copy()
        _, info_kb = ctx.gemm(
            A_kb, B_kb, alpha=-1.0, beta=1.0, C=c_kb, s=14,
            scale_mode=scale_mode, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal", panel_rows=panel_rows, slots=slots,
            k_block_size=1024, return_info=True,
        )
        assert info_kb["actual_backend"] == OZAKI_BACKEND_METAL
        assert info_kb["profile"]["k_block_count"] == 2
        if panel_rows:
            assert info_kb["profile"]["panel_count"] == 3
        assert np.array_equal(c_kb.view(np.uint64), ref_kb.view(np.uint64))

    # 3) CRT modes: LIMB16, FIXED_MOD1_96 (s=10 native & s=12 fallback), FIXED_MOD1_128 (s=14 native & s=16 fallback).
    A_crt = rng.uniform(-1.0, 1.0, size=(19, 29))
    B_crt = rng.uniform(-1.0, 1.0, size=(29, 23))
    C0_crt = rng.uniform(-1.0, 1.0, size=(19, 23))
    for s_val, crt_mode in (
        (10, OZAKI_CRT_FIXED_MOD1_96),
        (12, OZAKI_CRT_FIXED_MOD1_96),
        (14, OZAKI_CRT_FIXED_MOD1_128),
        (16, OZAKI_CRT_FIXED_MOD1_128),
        (16, OZAKI_CRT_LIMB16),
    ):
        ref_crt = C0_crt.copy()
        metal_ozaki.dgemm_blas_ref(
            A_crt, B_crt, alpha=0.75, beta=-0.5, C=ref_crt, s=s_val,
            scale_mode=scale_mode, crt_mode=crt_mode,
        )
        c_crt = C0_crt.copy()
        ctx.gemm(
            A_crt, B_crt, alpha=0.75, beta=-0.5, C=c_crt, s=s_val,
            scale_mode=scale_mode, crt_mode=crt_mode, backend="metal",
        )
        assert np.array_equal(c_crt.view(np.uint64), ref_crt.view(np.uint64))


@requires_phase4_metal_blas
def test_live_metal_blas_single_vs_double_rounding_and_staged_epilogue(ctx):
    # 1a) Low-dynamic-range single-vs-double rounding discriminator valid at s=10, 14, 16:
    #     Q = (2^27 + 2) * (2^27 + 1) = 2^54 + 3*2^27 + 2 (exact tie at 2^54 -> RNE(Q) rounds down).
    #     With alpha=1.5: RNE(1.5 * Q) = 0x4358000009000001 != RNE(1.5 * RNE(Q)) = 0x4358000009000000.
    A_low = np.array([[float((1 << 27) + 2)]], dtype=np.float64)
    B_low = np.array([[float((1 << 27) + 1)]], dtype=np.float64)
    for s_val, crt_mode in (
        (10, OZAKI_CRT_FIXED_MOD1_96),
        (14, OZAKI_CRT_LIMB16),
        (14, OZAKI_CRT_FIXED_MOD1_128),
        (16, OZAKI_CRT_LIMB16),
    ):
        _, tr = metal_ozaki.dgemm_ref(A_low, B_low, s=s_val, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
        oracle = ozaki_blas_exact_python(
            A_low, B_low, None, alpha=1.5, beta=0.0, moduli=STANDARD_MODULI[:s_val],
            mu=tr["mu_A"].tolist(), nu=tr["nu_B"].tolist(),
        )
        assert oracle["range_violations"] == 0
        p_single = oracle["P_single_round"][0, 0]
        p_double = oracle["P_double_round"][0, 0]
        assert f64_bits(p_single) != f64_bits(p_double)
        got = ctx.gemm(A_low, B_low, alpha=1.5, beta=0.0, s=s_val, crt_mode=crt_mode, backend="metal")
        assert f64_bits(got[0, 0]) == f64_bits(p_single)

    # 1b) Multi-term high-dynamic-range discriminator (exact for s >= 14): Q = 2^54 + 2, alpha = 1.5.
    A_hi_dr = np.array([[float(1 << 52), 1.0]], dtype=np.float64)
    B_hi_dr = np.array([[4.0], [2.0]], dtype=np.float64)
    for s_val, crt_mode in (
        (14, OZAKI_CRT_LIMB16),
        (14, OZAKI_CRT_FIXED_MOD1_128),
        (16, OZAKI_CRT_LIMB16),
    ):
        _, tr = metal_ozaki.dgemm_ref(A_hi_dr, B_hi_dr, s=s_val, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
        oracle = ozaki_blas_exact_python(
            A_hi_dr, B_hi_dr, None, alpha=1.5, beta=0.0, moduli=STANDARD_MODULI[:s_val],
            mu=tr["mu_A"].tolist(), nu=tr["nu_B"].tolist(),
        )
        assert oracle["range_violations"] == 0
        p_single = oracle["P_single_round"][0, 0]
        p_double = oracle["P_double_round"][0, 0]
        assert f64_bits(p_single) != f64_bits(p_double)
        got = ctx.gemm(A_hi_dr, B_hi_dr, alpha=1.5, beta=0.0, s=s_val, crt_mode=crt_mode, backend="metal")
        assert f64_bits(got[0, 0]) == f64_bits(p_single)

    # 2) Intermediate overflow rescue: Q = 2^1024 overflows f64, alpha = 0.5 rescues to 2^1023.
    A_hi = np.array([[math.ldexp(1.0, 512)]], dtype=np.float64)
    B_hi = np.array([[math.ldexp(1.0, 512)]], dtype=np.float64)
    got_hi = ctx.gemm(A_hi, B_hi, alpha=0.5, beta=0.0, s=14, backend="metal")
    assert f64_bits(got_hi[0, 0]) == f64_bits(math.ldexp(1.0, 1023))

    # 3) Intermediate underflow rescue: Q = 2^-1075 ties to 0.0, alpha = 4.0 rescues to 2^-1073.
    A_lo = np.array([[math.ldexp(1.0, -537)]], dtype=np.float64)
    B_lo = np.array([[math.ldexp(1.0, -538)]], dtype=np.float64)
    got_lo = ctx.gemm(A_lo, B_lo, alpha=4.0, beta=0.0, s=14, backend="metal")
    assert f64_bits(got_lo[0, 0]) == f64_bits(math.ldexp(1.0, -1073))

    # 4) Staged epilogue vs fused cancellation discriminator:
    #    alpha * Q = 1 + 2^-53 + 2^-54 -> P = 1 + 2^-52; C0 = -1, beta = 1 -> staged = 2^-52.
    A_st = np.array([[1.0, math.ldexp(3.0, -54)]], dtype=np.float64)
    B_st = np.array([[1.0], [1.0]], dtype=np.float64)
    C_st = np.array([[-1.0]], dtype=np.float64)
    ctx.gemm(A_st, B_st, alpha=1.0, beta=1.0, C=C_st, s=14, scale_mode=OZAKI_SCALE_ACCU, backend="metal")
    assert f64_bits(C_st[0, 0]) == f64_bits(math.ldexp(1.0, -52))


@requires_phase4_metal_blas
def test_live_metal_blas_zero_dims_alpha0_k0_beta0_and_overlap(ctx):
    # 1) M=0 / N=0 no-op without failing.
    for shape_a, shape_b, exp_c in (((0, 3), (3, 4), (0, 4)), ((3, 4), (4, 0), (3, 0)), ((0, 3), (3, 0), (0, 0))):
        out = ctx.gemm(np.empty(shape_a), np.empty(shape_b), alpha=1.0, beta=1.0, backend="metal")
        assert out.shape == exp_c

    # 2) alpha=0 (and -0.0) & K=0 skip NaN-poisoned A/B and apply exact C <- beta * C0.
    A_nan = np.full((2, 3), math.nan, dtype=np.float64)
    B_nan = np.full((3, 2), math.inf, dtype=np.float64)
    for a_zero in (0.0, -0.0):
        # beta == 0 zeroes NaN-poisoned C0 without reading it.
        C_p = np.full((2, 2), math.nan, dtype=np.float64)
        ctx.gemm(A_nan, B_nan, alpha=a_zero, beta=0.0, C=C_p, backend="metal")
        assert np.all(C_p.view(np.uint64) == POS_ZERO_BITS)

        # beta == 1 is an exact no-op preserving -0.0.
        C_neg0 = np.array([[-0.0, 2.5], [0.0, -3.5]], dtype=np.float64)
        snap = C_neg0.copy()
        ctx.gemm(A_nan, B_nan, alpha=a_zero, beta=1.0, C=C_neg0, backend="metal")
        assert np.array_equal(C_neg0.view(np.uint64), snap.view(np.uint64))

        # general beta scales C0 bit-exact vs C11 ref.
        C_sc = np.array([[0.0, -0.0], [1.5, -2.25]], dtype=np.float64)
        C_sc_ref = C_sc.copy()
        ctx.gemm(A_nan, B_nan, alpha=a_zero, beta=-0.5, C=C_sc, backend="metal")
        metal_ozaki.dgemm_blas_ref(A_nan, B_nan, alpha=a_zero, beta=-0.5, C=C_sc_ref)
        assert np.array_equal(C_sc.view(np.uint64), C_sc_ref.view(np.uint64))

    C_k0 = np.array([[-0.0, 3.0], [-4.0, 0.0]], dtype=np.float64)
    C_k0_ref = C_k0.copy()
    ctx.gemm(np.empty((2, 0)), np.empty((0, 2)), alpha=5.0, beta=-0.25, C=C_k0, backend="metal")
    metal_ozaki.dgemm_blas_ref(np.empty((2, 0)), np.empty((0, 2)), alpha=5.0, beta=-0.25, C=C_k0_ref)
    assert np.array_equal(C_k0.view(np.uint64), C_k0_ref.view(np.uint64))

    # 3) beta == 0 (and -0.0) ignores NaN-poisoned C0.
    for b_zero in (0.0, -0.0):
        C_nan = np.full((3, 3), math.nan, dtype=np.float64)
        A_ok = np.eye(3, dtype=np.float64) * 2.0
        B_ok = np.eye(3, dtype=np.float64) * 3.0
        ctx.gemm(A_ok, B_ok, alpha=1.5, beta=b_zero, C=C_nan, backend="metal")
        assert np.array_equal(C_nan, np.eye(3, dtype=np.float64) * 9.0)

    # 4) C overlapping A or B (full or partial overlap) rejected, leaving C untouched.
    buf = np.arange(36, dtype=np.float64).reshape(6, 6)
    eye = np.eye(4, dtype=np.float64)
    for A_ov, B_ov, C_ov in (
        (buf[:4, :4], eye, buf[:4, :4]),    # exact C == A
        (eye, buf[:4, :4], buf[:4, :4]),    # exact C == B
        (buf[:4, :4], eye, buf[2:6, 2:6]),  # partial overlap C with A
        (eye, buf[:4, :4], buf[2:6, 2:6]),  # partial overlap C with B
    ):
        snap = C_ov.copy()
        with pytest.raises(RuntimeError):
            ctx.gemm(A_ov, B_ov, alpha=1.0, beta=0.0, C=C_ov, backend="metal")
        assert np.array_equal(C_ov.view(np.uint64), snap.view(np.uint64))


@requires_phase4_metal_blas
@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("source", ["A", "B", "C0", "alpha", "beta"])
def test_live_metal_blas_nonfinite_metal_reject_vs_auto_fallback(ctx, bad_val, source):
    rng = np.random.default_rng(4400)
    M, N, K = 8, 7, 9
    A = rng.uniform(-1.0, 1.0, size=(M, K))
    B = rng.uniform(-1.0, 1.0, size=(K, N))
    C0 = rng.uniform(-1.0, 1.0, size=(M, N))
    alpha, beta = 1.0, 1.0

    if source == "A":
        A[-1, -1] = bad_val
    elif source == "B":
        B[-1, -1] = bad_val
    elif source == "C0":
        C0[-1, -1] = bad_val
    elif source == "alpha":
        alpha = bad_val
    elif source == "beta":
        beta = bad_val

    # Explicit backend="metal" MUST reject cleanly and leave C bit-for-bit untouched.
    C_metal = C0.copy()
    with pytest.raises(RuntimeError):
        ctx.gemm(A, B, alpha=alpha, beta=beta, C=C_metal, s=14, backend="metal")
    assert np.array_equal(C_metal.view(np.uint64), C0.view(np.uint64))

    # backend="auto" with auto_min_flops=1 attempts Metal, detects non-finite, and falls back
    # to CPU to propagate IEEE-754 NaN/Inf with fell_back_nonfinite=1!
    C_auto = C0.copy()
    _, info = ctx.gemm(
        A, B, alpha=alpha, beta=beta, C=C_auto, s=14,
        backend="auto", auto_min_flops=1, return_info=True,
    )
    assert info["fell_back_nonfinite"] is True
    assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
    assert info["actual_backend"] in (OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_OPENBLAS)
    with np.errstate(invalid="ignore", over="ignore"):
        expected = alpha * (A @ B) + beta * C0
    assert np.array_equal(np.isnan(C_auto), np.isnan(expected))
    assert np.array_equal(np.isposinf(C_auto), np.isposinf(expected))
    assert np.array_equal(np.isneginf(C_auto), np.isneginf(expected))
    finite_mask = np.isfinite(expected)
    assert np.allclose(C_auto[finite_mask], expected[finite_mask], rtol=1e-12, atol=1e-12)
    assert not np.all(np.isfinite(C_auto))


def _find_openblas_dylib() -> str | None:
    from metal_ozaki._lib import _discover_openblas_dylib

    return _discover_openblas_dylib()


@requires_phase4_metal_blas
def test_live_metal_blas_backend_dispatch_telemetry_and_env_override(ctx, monkeypatch):
    rng = np.random.default_rng(4500)
    M, N, K = 16, 14, 18
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    C0 = rng.standard_normal((M, N))
    expected_fp64 = 1.25 * (A @ B) - 0.5 * C0

    # Ensure OZAKI_BACKEND does not interfere with explicit dispatch checks.
    monkeypatch.delenv("OZAKI_BACKEND", raising=False)

    # 1) Explicit METAL (explicit s=14 + default s=16)
    c_mtl, info_mtl = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(), s=14,
        backend="metal", profile="fused", return_info=True,
    )
    assert info_mtl["actual_backend"] == OZAKI_BACKEND_METAL
    assert info_mtl["backend_name"] == "metal"
    assert info_mtl["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
    assert info_mtl["precision_name"] == "emulated_int8"
    assert info_mtl["actual_s"] == 14
    assert info_mtl["fell_back_nonfinite"] is False
    assert info_mtl["profile"]["native_total_ms"] >= 0.0
    assert np.allclose(c_mtl, expected_fp64, rtol=1e-12, atol=1e-12)

    c_mtl_def, info_mtl_def = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend="metal", return_info=True,
    )
    assert info_mtl_def["actual_backend"] == OZAKI_BACKEND_METAL
    assert info_mtl_def["actual_s"] == 16
    assert np.allclose(c_mtl_def, expected_fp64, rtol=1e-14, atol=1e-14)

    # 2) Explicit CPU_NEON
    c_neon, info_neon = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend=OZAKI_BACKEND_CPU_NEON, return_info=True,
    )
    assert info_neon["actual_backend"] == OZAKI_BACKEND_CPU_NEON
    assert info_neon["backend_name"] == "cpu_neon"
    assert info_neon["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
    assert info_neon["precision_name"] == "native_fp64"
    assert np.allclose(c_neon, expected_fp64, rtol=1e-13, atol=1e-13)

    # 3) Explicit ACCELERATE
    c_acc, info_acc = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend="accelerate", return_info=True,
    )
    assert info_acc["actual_backend"] == OZAKI_BACKEND_ACCELERATE
    assert info_acc["backend_name"] == "accelerate"
    assert info_acc["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
    assert np.allclose(c_acc, expected_fp64, rtol=1e-13, atol=1e-13)

    # 4) Explicit OPENBLAS (when scipy_openblas32 or OZAKI_OPENBLAS_DYLIB is present)
    openblas_path = _find_openblas_dylib()
    if openblas_path is not None:
        monkeypatch.setenv("OZAKI_OPENBLAS_DYLIB", openblas_path)
        c_ob, info_ob = ctx.gemm(
            A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
            backend="openblas", return_info=True,
        )
        assert info_ob["actual_backend"] == OZAKI_BACKEND_OPENBLAS
        assert info_ob["backend_name"] == "openblas"
        assert info_ob["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
        assert np.allclose(c_ob, expected_fp64, rtol=1e-13, atol=1e-13)

    # 5) AUTO + auto_min_flops override (low -> Metal, huge -> cpu_fallback)
    _, info_auto_gpu = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(), s=14,
        backend="auto", auto_min_flops=1, return_info=True,
    )
    assert info_auto_gpu["actual_backend"] == OZAKI_BACKEND_METAL
    assert info_auto_gpu["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8

    _, info_auto_neon = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend="auto", cpu_fallback="cpu_neon", auto_min_flops=10**18, return_info=True,
    )
    assert info_auto_neon["actual_backend"] == OZAKI_BACKEND_CPU_NEON
    assert info_auto_neon["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64

    _, info_auto_acc = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend="auto", cpu_fallback="accelerate", auto_min_flops=10**18, return_info=True,
    )
    assert info_auto_acc["actual_backend"] == OZAKI_BACKEND_ACCELERATE
    assert info_auto_acc["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64

    # 6) OZAKI_AUTO_FALLBACK_CPU env var honored under default cpu_fallback="auto" / 0 / None
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "accelerate")
    _, info_fb_acc = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend="auto", auto_min_flops=10**18, return_info=True,
    )
    assert info_fb_acc["actual_backend"] == OZAKI_BACKEND_ACCELERATE

    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "cpu_neon")
    _, info_fb_neon = ctx.gemm(
        A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
        backend="auto", cpu_fallback=None, auto_min_flops=10**18, return_info=True,
    )
    assert info_fb_neon["actual_backend"] == OZAKI_BACKEND_CPU_NEON

    if openblas_path is not None:
        monkeypatch.setenv("OZAKI_OPENBLAS_DYLIB", openblas_path)
        monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "openblas")
        _, info_fb_ob = ctx.gemm(
            A, B, alpha=1.25, beta=-0.5, C=C0.copy(),
            backend="auto", cpu_fallback=0, auto_min_flops=10**18, return_info=True,
        )
        assert info_fb_ob["actual_backend"] == OZAKI_BACKEND_OPENBLAS
    monkeypatch.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)

    # 7) Environment variable OZAKI_BACKEND override under backend="auto"
    monkeypatch.setenv("OZAKI_BACKEND", "metal")
    _, info_env_mtl = ctx.gemm(A, B, backend="auto", auto_min_flops=10**18, return_info=True)
    assert info_env_mtl["actual_backend"] == OZAKI_BACKEND_METAL

    monkeypatch.setenv("OZAKI_BACKEND", "cpu_neon")
    _, info_env_cpu = ctx.gemm(A, B, backend="auto", auto_min_flops=1, return_info=True)
    assert info_env_cpu["actual_backend"] == OZAKI_BACKEND_CPU_NEON


@requires_phase4_metal_blas
def test_live_metal_blas_batched_strided_and_pointer_list_parity_and_recovery(ctx):
    rng = np.random.default_rng(4600)
    batch, M, N, K, s = 5, 11, 9, 13, 14

    # 1) Strided 3D batch parity vs sequential ctx.gemm (RowMajor + ColMajor + NT/TN + broadcast B).
    A3 = rng.standard_normal((batch, M, K))
    B3 = rng.standard_normal((batch, K, N))
    C3_init = rng.standard_normal((batch, M, N))

    seq_c = np.empty_like(C3_init)
    for b in range(batch):
        tmp = C3_init[b].copy()
        ctx.gemm(A3[b], B3[b], alpha=-1.25, beta=0.75, C=tmp, s=s, backend="metal")
        seq_c[b] = tmp

    C3_got = C3_init.copy()
    out3, info3 = ctx.gemm_batched(
        A3, B3, alpha=-1.25, beta=0.75, C_batch=C3_got, s=s, backend="metal", return_info=True
    )
    assert out3 is C3_got
    assert info3["actual_backend"] == OZAKI_BACKEND_METAL
    assert np.array_equal(C3_got.view(np.uint64), seq_c.view(np.uint64))

    # Strided 3D with broadcast B (stride_b == 0) and trans_b=True, ColMajor slices.
    B_shared_nt = rng.standard_normal((N, K))
    B3_bcast = np.broadcast_to(B_shared_nt, (batch, N, K))
    A3_f = np.ascontiguousarray(A3.transpose(0, 2, 1)).transpose(0, 2, 1)  # ColMajor 2D slices
    C3_bcast = ctx.gemm_batched(A3_f, B3_bcast, alpha=0.5, beta=0.0, trans_b=True, order="F", s=s, backend="metal")
    assert C3_bcast.shape == (batch, M, N)
    for b in range(batch):
        seq_b = ctx.gemm(A3_f[b], B_shared_nt, alpha=0.5, beta=0.0, trans_b=True, order="F", s=s, backend="metal")
        assert np.array_equal(C3_bcast[b].view(np.uint64), seq_b.view(np.uint64))

    # 2) Pointer-list batch parity vs sequential ctx.gemm (padded 2D views + guard sentinels).
    sentinel = -9876.5
    pad_a_list = [np.full((M + 3, K + 4), math.nan, dtype=np.float64) for _ in range(batch)]
    pad_b_list = [np.full((K + 2, N + 5), math.nan, dtype=np.float64) for _ in range(batch)]
    pad_c_list = [np.full((M + 4, N + 3), sentinel, dtype=np.float64) for _ in range(batch)]
    A_views = []
    B_views = []
    C_views = []
    for b in range(batch):
        av = pad_a_list[b][1 : 1 + M, 2 : 2 + K]
        bv = pad_b_list[b][1 : 1 + K, 1 : 1 + N]
        cv = pad_c_list[b][2 : 2 + M, 1 : 1 + N]
        av[:, :] = A3[b]
        bv[:, :] = B3[b]
        cv[:, :] = C3_init[b]
        A_views.append(av)
        B_views.append(bv)
        C_views.append(cv)

    out_list, info_list = ctx.gemm_batched(
        A_views, B_views, alpha=-1.25, beta=0.75, C_batch=C_views, s=s, backend="metal", return_info=True
    )
    assert out_list is C_views
    assert info_list["actual_backend"] == OZAKI_BACKEND_METAL
    for b in range(batch):
        assert np.array_equal(C_views[b].view(np.uint64), seq_c[b].view(np.uint64))
        mask = np.ones_like(pad_c_list[b], dtype=bool)
        mask[2 : 2 + M, 1 : 1 + N] = False
        assert np.all(pad_c_list[b][mask] == sentinel)

    # C_batch=None in pointer-list mode returns a list of newly allocated 2D arrays.
    alloc_list = ctx.gemm_batched(A_views, B_views, alpha=1.5, beta=0.0, s=s, backend="metal")
    assert isinstance(alloc_list, list) and len(alloc_list) == batch
    for b in range(batch):
        seq_b = ctx.gemm(A_views[b], B_views[b], alpha=1.5, beta=0.0, s=s, backend="metal")
        assert np.array_equal(alloc_list[b].view(np.uint64), seq_b.view(np.uint64))

    # 3) Empty batch & zero-dim batch edge cases.
    assert ctx.gemm_batched(np.empty((0, M, K)), np.empty((0, K, N)), backend="metal").shape == (0, M, N)
    assert ctx.gemm_batched([], [], backend="metal") == []
    assert ctx.gemm_batched(np.empty((batch, 0, K)), np.empty((batch, K, N)), backend="metal").shape == (batch, 0, N)

    # 4) Failure recovery & context reuse after mid-batch non-finite rejection under backend="metal".
    A3_bad = A3.copy()
    A3_bad[batch // 2, 0, 0] = math.nan
    with pytest.raises(RuntimeError):
        ctx.gemm_batched(A3_bad, B3, alpha=1.0, beta=0.0, s=s, backend="metal")

    A_bad_list = [a.copy() for a in A_views]
    A_bad_list[batch // 2][-1, -1] = math.inf
    with pytest.raises(RuntimeError):
        ctx.gemm_batched(A_bad_list, B_views, alpha=1.0, beta=0.0, s=s, backend="metal")

    # Context MUST remain completely clean and bit-exact on subsequent single & batched calls!
    c_after_single = ctx.gemm(A3[0], B3[0], alpha=-1.25, beta=0.75, C=C3_init[0].copy(), s=s, backend="metal")
    assert np.array_equal(c_after_single.view(np.uint64), seq_c[0].view(np.uint64))

    c_after_batch = ctx.gemm_batched(A3, B3, alpha=-1.25, beta=0.75, C_batch=C3_init.copy(), s=s, backend="metal")
    assert np.array_equal(c_after_batch.view(np.uint64), seq_c.view(np.uint64))

    # 5) Live disjoint interleaved strided C_batch ({0,4} vs {1,5}) in strided 3D and pointer-list modes!
    A_int = rng.standard_normal((2, 2, 3))
    B_int = rng.standard_normal((2, 3, 1))
    sentinel_int = -777.25
    buf_3d = np.full(8, sentinel_int, dtype=np.float64)
    C_disj_3d = np.ndarray((2, 2, 1), dtype=np.float64, buffer=buf_3d, strides=(8, 32, 8))
    C_disj_3d[0] = [[1.0], [2.0]]
    C_disj_3d[1] = [[3.0], [4.0]]
    exp_0 = ctx.gemm(A_int[0], B_int[0], alpha=1.5, beta=-0.5, C=C_disj_3d[0].copy(), s=s, backend="metal")
    exp_1 = ctx.gemm(A_int[1], B_int[1], alpha=1.5, beta=-0.5, C=C_disj_3d[1].copy(), s=s, backend="metal")
    ctx.gemm_batched(A_int, B_int, alpha=1.5, beta=-0.5, C_batch=C_disj_3d, order="C", s=s, backend="metal")
    assert np.array_equal(C_disj_3d[0].view(np.uint64), exp_0.view(np.uint64))
    assert np.array_equal(C_disj_3d[1].view(np.uint64), exp_1.view(np.uint64))
    # Untouched gaps at indices 2, 3, 6, 7 MUST retain sentinel bit-for-bit!
    assert np.all(buf_3d[[2, 3, 6, 7]] == sentinel_int)

    buf_ptr = np.full(8, sentinel_int, dtype=np.float64)
    C_disj_ptr = np.ndarray((2, 2, 1), dtype=np.float64, buffer=buf_ptr, strides=(8, 32, 8))
    C_disj_ptr[0] = [[1.0], [2.0]]
    C_disj_ptr[1] = [[3.0], [4.0]]
    ctx.gemm_batched(
        [A_int[0], A_int[1]],
        [B_int[0], B_int[1]],
        alpha=1.5,
        beta=-0.5,
        C_batch=[C_disj_ptr[0], C_disj_ptr[1]],
        order="C",
        s=s,
        backend="metal",
    )
    assert np.array_equal(C_disj_ptr[0].view(np.uint64), exp_0.view(np.uint64))
    assert np.array_equal(C_disj_ptr[1].view(np.uint64), exp_1.view(np.uint64))
    assert np.all(buf_ptr[[2, 3, 6, 7]] == sentinel_int)


def test_legacy_wrappers_reject_bool_sequences_and_memoryviews():
    from metal_ozaki import api

    bool_row = np.array([True, False], dtype=np.bool_)
    nested_mv = [memoryview(bool_row), [0, 1]]
    mixed_bool = [[True, 2]]
    for bad_a, good_b in ((mixed_bool, [[3], [4]]), (nested_mv, np.eye(2))):
        with pytest.raises(TypeError):
            api.dgemm_ref(bad_a, good_b)
        with pytest.raises(TypeError):
            api.dgemm_blas_ref(bad_a, good_b)


@requires_phase4_metal_blas
def test_live_legacy_metal_wrappers_reject_bool_and_report_pso(ctx):
    bool_row = np.array([True, False], dtype=np.bool_)
    nested_mv = [memoryview(bool_row), [0, 1]]
    for bad_a, good_b in (([[True, 2]], [[3], [4]]), (nested_mv, np.eye(2))):
        with pytest.raises(TypeError):
            ctx.dgemm(bad_a, good_b)
        with pytest.raises(TypeError):
            ctx.dgemm_phase3(bad_a, good_b)

    # Verify ctx.last_gemm_pso_name tracks Metal GEMM dispatches and clears on CPU dispatch
    A = np.ones((64, 64), dtype=np.float64)
    B = np.ones((64, 64), dtype=np.float64)
    ctx.gemm(A, B, backend="metal", s=14)
    assert ctx.last_gemm_pso_name.startswith("mpp_int8_gemm_mod_u8")
    # CPU fallback clears last_gemm_pso_name
    ctx.gemm(A, B, backend="cpu_neon")
    assert ctx.last_gemm_pso_name == ""


@requires_phase4_metal_blas
def test_live_doctor_runtime_report():
    from metal_ozaki.metal import metal_lib

    rep = metal_ozaki.doctor(print_report=False)
    assert rep["metal_available"] is True
    assert isinstance(rep["openblas_available"], bool)
    assert isinstance(rep["openblas_has_lapack"], bool)
    assert isinstance(rep["accelerate_available"], bool)
    assert rep["auto_cpu_backend_dgemm_name"] in ("openblas", "accelerate", "cpu_neon")
    assert rep["auto_cpu_backend_solver_name"] in ("openblas", "accelerate", "cpu_neon")
    mlib = metal_lib()
    if hasattr(mlib, "ozaki_cpu_set_openblas_path") and _find_openblas_dylib() is not None:
        assert rep["openblas_available"] is True
        assert rep["openblas_resolved_path"] is not None


def test_live_openblas_boost_round1_regressions(tmp_path):
    """Subprocess regressions for P2-2, P2-3, P2-4, and P3-2 on real built dylibs."""
    from metal_ozaki._lib import _build_dir, _discover_scipy_openblas_dylib

    build_dir = _build_dir()
    core_dylib = build_dir / "libmetal_ozaki_core.dylib"
    metal_dylib = build_dir / "libmetal_ozaki.dylib"
    assert core_dylib.exists() and metal_dylib.exists()

    real_ob = _discover_scipy_openblas_dylib() or _find_openblas_dylib()
    assert real_ob is not None and os.path.isfile(real_ob)

    sym_env = tmp_path / "env_override_openblas.dylib"
    sym_shared = tmp_path / "shared_state_openblas.dylib"
    sym_rel = tmp_path / "rel_openblas.dylib"
    for link in (sym_env, sym_shared, sym_rel):
        link.symlink_to(real_ob)

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "OZAKI_OPENBLAS_DYLIB",
            "OPENBLAS_DYLIB",
            "OPENBLAS_NUM_THREADS",
            "GOTO_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    }
    base_env["OZAKI_BUILD_DIR"] = str(build_dir)
    base_env["PYTHONPATH"] = os.path.dirname(os.path.dirname(metal_ozaki.__file__))

    def _run_py(code: str, *, extra_env: dict[str, str] | None = None, cwd: str | None = None) -> None:
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=cwd, capture_output=True, text=True)
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # 1) P2-2: OZAKI_OPENBLAS_DYLIB overrides auto-registered scipy_openblas32.
    _run_py(
        "import os, metal_ozaki\n"
        "clib = metal_ozaki.api.lib()\n"
        "assert clib.ozaki_cpu_openblas_available() == 1\n"
        "got = clib.ozaki_cpu_openblas_resolved_path().decode()\n"
        f"assert got == {str(sym_env)!r}, got\n",
        extra_env={"OZAKI_OPENBLAS_DYLIB": str(sym_env)},
    )

    # 2) P2-2: Non-sticky autoregister — env set to bad path at import, then cleared before first load.
    _run_py(
        "import os, metal_ozaki\n"
        "clib = metal_ozaki.api.lib()\n"
        "os.environ.pop('OZAKI_OPENBLAS_DYLIB', None)\n"
        "assert clib.ozaki_cpu_openblas_available() == 1\n"
        "got = clib.ozaki_cpu_openblas_resolved_path().decode()\n"
        f"assert os.path.realpath(got) == os.path.realpath({real_ob!r}), got\n",
        extra_env={"OZAKI_OPENBLAS_DYLIB": "/nonexistent/bad_openblas.dylib"},
    )

    # 3) P2-3: OMP_NUM_THREADS=1 and GOTO_NUM_THREADS=1 leave OpenBLAS at 1 thread (cap-only).
    for nt_var in ("OMP_NUM_THREADS", "GOTO_NUM_THREADS"):
        _run_py(
            "import ctypes, metal_ozaki\n"
            "clib = metal_ozaki.api.lib()\n"
            "assert clib.ozaki_cpu_openblas_available() == 1\n"
            "p = clib.ozaki_cpu_openblas_resolved_path().decode()\n"
            "ob = ctypes.CDLL(p)\n"
            "get_nt = getattr(ob, 'scipy_openblas_get_num_threads', None) or getattr(ob, 'openblas_get_num_threads')\n"
            "get_nt.restype = ctypes.c_int\n"
            "assert get_nt() == 1, f'expected 1 thread, got {get_nt()}'\n",
            extra_env={nt_var: "1"},
        )

    # 4) P2-3: Programmatic set_num_threads(1) BEFORE Ozaki loads OpenBLAS is NEVER raised to pcores.
    _run_py(
        "import ctypes, metal_ozaki\n"
        f"ob = ctypes.CDLL({real_ob!r})\n"
        "set_nt = getattr(ob, 'scipy_openblas_set_num_threads', None) or getattr(ob, 'openblas_set_num_threads')\n"
        "get_nt = getattr(ob, 'scipy_openblas_get_num_threads', None) or getattr(ob, 'openblas_get_num_threads')\n"
        "set_nt.argtypes = [ctypes.c_int]\n"
        "get_nt.restype = ctypes.c_int\n"
        "set_nt(1)\n"
        "assert get_nt() == 1\n"
        "clib = metal_ozaki.api.lib()\n"
        "assert clib.ozaki_cpu_openblas_available() == 1\n"
        "assert get_nt() == 1, f'cap raised programmatic thread limit to {get_nt()}'\n",
    )

    # 5) P2-4: Single shared static state across libmetal_ozaki_core.dylib and libmetal_ozaki.dylib + re-exported symbols.
    _run_py(
        "import ctypes, os, metal_ozaki\n"
        "from metal_ozaki import metal as metal_mod\n"
        f"raw_mlib = ctypes.CDLL({str(metal_dylib)!r})\n"
        "for sym in ('ozaki_cpu_set_openblas_path', 'ozaki_cpu_openblas_resolved_path',\n"
        "            'ozaki_cpu_openblas_available', 'ozaki_cpu_openblas_has_lapack',\n"
        "            'ozaki_cpu_accelerate_available', 'ozaki_cpu_resolve_auto_backend'):\n"
        "    assert hasattr(raw_mlib, sym), f'missing re-exported symbol {sym}'\n"
        "clib = metal_ozaki.api.lib()\n"
        f"clib.ozaki_cpu_set_openblas_path(os.fsencode({str(sym_shared)!r}))\n"
        "mlib = metal_mod.metal_lib()\n"
        "assert mlib.ozaki_cpu_openblas_available() == 1\n"
        "m_path = mlib.ozaki_cpu_openblas_resolved_path().decode()\n"
        "c_path = clib.ozaki_cpu_openblas_resolved_path().decode()\n"
        f"assert m_path == {str(sym_shared)!r} and c_path == {str(sym_shared)!r}, (c_path, m_path)\n",
    )

    # 6) P3-2: Relative path in OZAKI_OPENBLAS_DYLIB loads cleanly and resolves to canonical realpath.
    _run_py(
        "import os, metal_ozaki\n"
        "clib = metal_ozaki.api.lib()\n"
        "assert clib.ozaki_cpu_openblas_available() == 1\n"
        "got = clib.ozaki_cpu_openblas_resolved_path().decode()\n"
        f"assert os.path.realpath(got) == os.path.realpath({real_ob!r}), got\n",
        extra_env={"OZAKI_OPENBLAS_DYLIB": sym_rel.name},
        cwd=str(tmp_path),
    )


@requires_phase4_metal_blas
def test_large_3d_blocked_dgemm_bit_exact_and_prewrite_nonfinite(monkeypatch) -> None:
    """3D modular outer blocking is bit-identical to unblocked Metal DGEMM and guards late-tile NaN."""
    rng = np.random.default_rng(20261207)
    A = rng.uniform(-1.0, 1.0, size=(300, 270)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(270, 250)).astype(np.float64)
    C0 = rng.uniform(-0.5, 0.5, size=(300, 250)).astype(np.float64)

    with metal_ozaki.MetalContext() as ctx:
        for alpha, beta in ((1.0, 0.0), (0.1, -2.5)):
            monkeypatch.delenv("OZAKI_METAL_LARGE_BLOCK_DIM", raising=False)
            c_ref = C0.copy()
            _, info_ref = ctx.gemm(
                A, B, alpha=alpha, beta=beta, C=c_ref, s=16, backend="metal", return_info=True
            )

            monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128")
            c_blk = C0.copy()
            _, info_blk = ctx.gemm(
                A, B, alpha=alpha, beta=beta, C=c_blk, s=16, backend="metal", return_info=True
            )

            assert info_ref["profile"]["panel_count"] == 1
            assert info_blk["profile"]["panel_count"] == 6
            assert np.array_equal(c_ref.view(np.uint64), c_blk.view(np.uint64))

        # Pre-write non-finite contract: late-tile NaN in C0 (beta != 0) leaves C bit-for-bit untouched.
        monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128")
        c_nan = C0.copy()
        c_nan[-1, -1] = np.nan
        c_snap = c_nan.copy()
        with pytest.raises(RuntimeError):
            ctx.gemm(A, B, alpha=1.0, beta=0.5, C=c_nan, s=16, backend="metal")
        assert np.array_equal(c_nan.view(np.uint64), c_snap.view(np.uint64))

        # AUTO falls back cleanly on late-tile NaN in A.
        a_nan = A.copy()
        a_nan[-1, -1] = np.nan
        c_auto = C0.copy()
        _, info_auto = ctx.gemm(
            a_nan, B, alpha=1.0, beta=0.5, C=c_auto, s=16, backend="auto",
            auto_min_flops=1, return_info=True
        )
        assert info_auto["fell_back_nonfinite"] is True
        assert np.isnan(c_auto[-1, 0])


@requires_phase4_metal_blas
def test_large_3d_blocked_dgemm_fused_timeline_no_throw_and_truncation_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FUSED profile on >64-event 3D-blocked DGEMM with beta!=0 never raises after writing C."""
    monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64")
    n_dim = 257
    A = np.full((n_dim, n_dim), 2.0, dtype=np.float64)
    B = np.ones((n_dim, n_dim), dtype=np.float64)
    C0 = np.full((n_dim, n_dim), 3.0, dtype=np.float64)
    expected = np.full((n_dim, n_dim), 2.0 * n_dim + 0.5 * 3.0, dtype=np.float64)

    with metal_ozaki.MetalContext() as ctx:
        assert "rc == -3" in (ctx.gemm.__doc__ or "")

        # 1. Dynamic pre-call capacity sizing captures all >64 events with zero truncation.
        c_full = C0.copy()
        out_full, info_full = ctx.gemm(
            A, B, alpha=1.0, beta=0.5, C=c_full, s=16,
            backend="metal", profile="fused", return_info=True,
        )
        assert out_full is c_full
        assert np.array_equal(c_full.view(np.uint64), expected.view(np.uint64))
        prof = info_full["profile"]
        assert prof["events_total"] > 64
        assert prof["events_truncated"] is False
        assert prof["events_capacity"] >= prof["events_total"]
        assert len(prof["events"]) == prof["events_total"]

        # 2. Forced capacity truncation returns bounded prefix + metadata without raising after write.
        monkeypatch.setattr(profile_abi, "estimate_timeline_capacity", lambda *args, **kwargs: 8)
        c_trunc = C0.copy()
        out_trunc, info_trunc = ctx.gemm(
            A, B, alpha=1.0, beta=0.5, C=c_trunc, s=16,
            backend="metal", profile="fused", return_info=True,
        )
        assert out_trunc is c_trunc
        assert np.array_equal(c_trunc.view(np.uint64), expected.view(np.uint64))
        prof_t = info_trunc["profile"]
        assert prof_t["events_truncated"] is True
        assert prof_t["events_capacity"] == 8
        assert prof_t["events_total"] > 64
        assert len(prof_t["events"]) == 8
        assert [(e["stage"], e["panel"], e["row_begin"], e["rows"]) for e in prof_t["events"]] == [
            (e["stage"], e["panel"], e["row_begin"], e["rows"]) for e in prof["events"][:8]
        ]


@requires_phase4_metal_blas
def test_background_profile_3d_blocking_dgemm_parity_and_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background profile (threshold 2048) triggers 3D blocking at N=4096 with 0 bit diffs and ~4x lower workspace."""
    monkeypatch.delenv("OZAKI_METAL_LARGE_BLOCK_DIM", raising=False)
    monkeypatch.delenv("OZAKI_METAL_PANEL_TILED", raising=False)

    n_dim = 4096
    rng = np.random.default_rng(20261210)
    A = alloc_page_aligned((n_dim, n_dim))
    B = alloc_page_aligned((n_dim, n_dim))
    C_perf = alloc_page_aligned((n_dim, n_dim))
    C_bg = alloc_page_aligned((n_dim, n_dim))
    A[:] = rng.uniform(-1.0, 1.0, size=(n_dim, n_dim))
    B[:] = rng.uniform(-1.0, 1.0, size=(n_dim, n_dim))
    C_perf[:] = rng.uniform(-0.5, 0.5, size=(n_dim, n_dim))
    C_bg[:] = C_perf

    with metal_ozaki.MetalContext(profile="performance") as perf_ctx:
        _, info_perf = perf_ctx.gemm(
            A, B, alpha=-0.75, beta=0.25, C=C_perf, s=16,
            backend="metal", profile="fused", return_info=True,
        )

    with metal_ozaki.MetalContext(profile="background") as bg_ctx:
        _, info_bg = bg_ctx.gemm(
            A, B, alpha=-0.75, beta=0.25, C=C_bg, s=16,
            backend="metal", profile="fused", return_info=True,
        )

    prof_perf = info_perf["profile"]
    prof_bg = info_bg["profile"]
    assert prof_perf["panel_count"] == 1
    assert prof_bg["panel_rows"] == 2048
    assert prof_bg["panel_count"] == 4
    assert prof_bg["events_truncated"] is False
    assert prof_bg["events_total"] >= 8
    assert len(prof_bg["events"]) == prof_bg["events_total"]
    assert prof_bg["workspace_bytes"] < prof_perf["workspace_bytes"] * 0.5
    assert np.array_equal(C_bg.view(np.uint64), C_perf.view(np.uint64))
