"""Real GEMM, batched GEMM, and CPU backend selection."""

from __future__ import annotations

import ctypes as ct
import gc
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import _oracle as c_oracle
from _binding_checks import (
    check_blocked_timeline, check_layout, check_no_asserts, check_signatures,
    extract_struct, ptr_addr, recording_context, run_optimized,
)
from _gemm_checks import check_background_workspace, check_bits, check_nonfinite
import metal_ozaki
from metal_ozaki import MetalContext, _abi as abi, _validation as validation, metal_is_available
from metal_ozaki._abi import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_COL_MAJOR,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_LIMB16,
    OZAKI_NO_TRANS,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
)
from acceptance_arrays import alloc_page_aligned
from py_oracle import STANDARD_MODULI, f64_bits, ozaki_blas_exact_python

POS_ZERO_BITS = 0x0000000000000000
NEG_ZERO_BITS = 0x8000000000000000

requires_metal = pytest.mark.skipif(not metal_is_available(), reason="No Metal device or library")


@requires_metal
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


def _gemm_signatures():
    p, i, d = ct.POINTER, ct.c_int, ct.c_double
    header = [ct.c_void_p, i, i, i, i, i, i]  # context, layout, transposes, M, N, K
    options, info = p(abi.GemmOptions), p(abi.GemmInfo)
    matrix = [p(d), i]
    strided = [p(d), i, ct.c_int64]
    pointers = [p(p(d)), i]
    return {
        "ozaki_metal_gemm_options_init": ([options], None),
        "ozaki_metal_dgemm_blas": (
            [*header, d, *matrix, *matrix, d, *matrix, options, info], i),
        "ozaki_metal_dgemm_strided_batched": (
            [*header, d, *strided, *strided, d, *strided, i, options, info], i),
        "ozaki_metal_dgemm_batch": (
            [*header, d, *pointers, *pointers, d, *pointers, i, options, info], i),
    }


def _mock_context(monkeypatch, *, available=True, rc=0, info_hook=None):
    symbols = dict.fromkeys(_gemm_signatures(), rc) if available else {}
    return recording_context(monkeypatch, symbols, pointer=0x12345678, bind=abi.bind_gemm, hook=info_hook)


def test_backend_and_precision_constants_exported():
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
        assert getattr(abi, name) == val
        assert name in metal_ozaki.__all__


def test_gemm_options_and_info_ctypes_abi_layout():
    assert ct.sizeof(abi.Profile) == 152
    check_layout(abi.GemmOptions, 56, 8,
                 (4, "s scale_mode crt_mode backend cpu_fallback_backend schedule panel_rows "
                     "scale_backend encode_backend k_block_size tile_swizzle_log2 collect_timeline"),
                 (8, "auto_min_flops"))
    check_layout(abi.GemmInfo, 184, 8, (152, "profile"),
                 (4, "actual_backend precision_semantics actual_s fell_back_nonfinite "
                     "packed_a packed_b packed_c pad0"))


def test_bind_hasattr_guards_and_exact_signatures():
    check_signatures(abi.bind_gemm, _gemm_signatures())


def test_fused_gemm_options_and_event_buffer_survive_gc():
    # Default options & uint64 auto_min_flops (> INT32_MAX).
    big_flops = 2 * (4096**3)
    opts, info = validation.setup_gemm_options(
        64,
        s=16,
        scale_mode=OZAKI_SCALE_ACCU,
        crt_mode=OZAKI_CRT_LIMB16,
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
    assert opts.crt_mode == OZAKI_CRT_LIMB16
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
    info.profile.events[0] = abi.Event(
        stage=8, source=1, panel=0, slot=1, row_begin=0, rows=16, rows_pad=32, start_ms=0.25, end_ms=1.75
    )

    rep = abi.report_gemm_info(info)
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


def test_maximum_threshold_and_unknown_enums():
    opts, _ = validation.setup_gemm_options(0, auto_min_flops=(1 << 64) - 1, profile=True)
    assert opts.s == 16
    assert opts.auto_min_flops == (1 << 64) - 1
    rep = abi.report_gemm_info(abi.GemmInfo(actual_backend=99, precision_semantics=77))
    assert rep["backend_name"] == "unknown(99)"
    assert rep["precision_name"] == "unknown(77)"


@pytest.mark.parametrize("with_buffer", [True, False])
def test_timeline_truncation_is_reported_after_success(with_buffer):
    info = abi.GemmInfo()
    if with_buffer:
        info.profile.events = (abi.Event * 2)(
            abi.Event(stage=8, source=1, panel=0, slot=0, row_begin=0, rows=64,
                      rows_pad=64, start_ms=0.1, end_ms=0.5),
            abi.Event(stage=10, source=2, panel=1, slot=0, row_begin=64, rows=64,
                      rows_pad=64, start_ms=0.5, end_ms=1.1),
        )
    info.profile.event_capacity = 2
    info.profile.event_count = 5
    profile = abi.report_gemm_info(info)["profile"]
    assert profile["events_truncated"] is True
    assert profile["events_total"] == 5
    assert profile["events_capacity"] == 2
    expected = ["crt", "gpu_panel"] if with_buffer else []
    assert [e["stage"] for e in profile["events"]] == expected


def test_timeline_env_parsers_ignore_huge_digit_strings(monkeypatch: pytest.MonkeyPatch):
    """Python 3.11+ >4300-digit env strings must not raise ValueError during timeline sizing."""
    huge = "9" * 5000
    overflow_i64 = "9" * 30
    for bad_val in (huge, overflow_i64, "not-an-int", "-64"):
        monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", bad_val)
        monkeypatch.setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", bad_val)

        opts, info = validation.setup_gemm_options(128, n=128, k=128, profile="fused")
        assert opts.collect_timeline == 2
        assert info.profile.event_capacity == 256

        zopts, zinfo = validation.setup_zgemm_options(128, n=128, k=128, profile="fused")
        assert zopts.collect_timeline == 2
        assert zinfo.profile.event_capacity == 256


def test_batched_doc_describes_partial_updates():
    batched_doc = metal_ozaki.MetalContext.gemm_batched.__doc__ or ""
    assert "rc == -2" in batched_doc
    assert "beta != 0" in batched_doc


@pytest.fixture
def recorded_gemm(monkeypatch):
    def populate_info(name, args):
        info = extract_struct(args[-1], abi.GemmInfo)
        info.actual_backend = OZAKI_BACKEND_METAL
        info.precision_semantics = OZAKI_PRECISION_EMULATED_INT8
        info.actual_s = 14

    with _mock_context(monkeypatch, info_hook=populate_info) as (mock_ctx, _, calls):
        yield mock_ctx, calls


@pytest.mark.parametrize("order_str,expected_order,expected_ld", [
    ("C", OZAKI_ROW_MAJOR, 12), ("F", OZAKI_COL_MAJOR, 10),
])
@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_padded_views_are_passed_without_copies(recorded_gemm, order_str, expected_order, expected_ld, ta, tb):
    mock_ctx, calls = recorded_gemm
    parent = np.array(np.arange(120, dtype=np.float64).reshape(10, 12), order=order_str)
    A_sub = parent[1:5, 2:5] if ta else parent[1:4, 2:6]  # op(A) is (3, 4)
    B_sub = parent[2:7, 3:7] if tb else parent[2:6, 3:8]  # op(B) is (4, 5)
    C_sub = parent.copy(order="K")[3:6, 4:9]                              # C is (3, 5)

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
    assert ptr_addr(a_ptr) == A_sub.ctypes.data
    assert ptr_addr(b_ptr) == B_sub.ctypes.data
    assert ptr_addr(c_ptr) == C_sub.ctypes.data
    assert (lda, ldb, ldc) == (expected_ld, expected_ld, expected_ld)
    opts = extract_struct(opts_ref, abi.GemmOptions)
    assert opts.s == 14
    assert opts.scale_mode == OZAKI_SCALE_ACCU
    assert opts.backend == OZAKI_BACKEND_METAL
    assert opts.cpu_fallback_backend == OZAKI_BACKEND_ACCELERATE
    assert opts.schedule == 2 and opts.panel_rows == 2
    assert opts.k_block_size == 512 and opts.tile_swizzle_log2 == 2
    assert opts.auto_min_flops == 123456789012


def test_gemm_layout_and_backend_defaults(recorded_gemm):
    mock_ctx, calls = recorded_gemm
    big_c = np.arange(120, dtype=np.float64).reshape(10, 12)
    big_f = np.asfortranarray(big_c)
    C_f = big_f.copy(order="F")[1:4, 2:7]
    out_auto = mock_ctx.gemm(big_f[0:3, 0:4], big_f[0:4, 0:5], C=C_f, beta=1.0)
    assert out_auto is C_f
    assert calls[0][1][1] == OZAKI_COL_MAJOR
    assert calls[0][1][14] == 10
    default_opts = extract_struct(calls[0][1][15], abi.GemmOptions)
    assert default_opts.s == 16
    assert default_opts.backend == OZAKI_BACKEND_AUTO
    assert default_opts.cpu_fallback_backend == OZAKI_BACKEND_AUTO

    # Explicit cpu_fallback="auto", 0, and None all marshal OZAKI_BACKEND_AUTO (0).
    for fb_auto in ("auto", "AUTO", OZAKI_BACKEND_AUTO, None):
        calls.clear()
        mock_ctx.gemm(big_c[:2, :3], big_c[:3, :2], cpu_fallback=fb_auto)
        fb_opts = extract_struct(calls[0][1][15], abi.GemmOptions)
        assert fb_opts.cpu_fallback_backend == OZAKI_BACKEND_AUTO
        calls.clear()
        mock_ctx.gemm_batched(np.ones((2, 2, 3)), np.ones((2, 3, 2)), cpu_fallback=fb_auto)
        fb_b_opts = extract_struct(calls[0][1][19], abi.GemmOptions)
        assert fb_b_opts.cpu_fallback_backend == OZAKI_BACKEND_AUTO

    # Zero-dimension (M=0, N=0, K=0) calls pass valid req_ld >= 1 and return exact empty shape.
    for shape_a, shape_b, exp_c in (((0, 4), (4, 5), (0, 5)), ((3, 4), (4, 0), (3, 0)), ((3, 0), (0, 5), (3, 5))):
        calls.clear()
        out_empty = mock_ctx.gemm(np.empty(shape_a), np.empty(shape_b), beta=1.0 if 0 in exp_c else 0.0)
        assert out_empty.shape == exp_c
        assert len(calls) == 1
        assert calls[0][1][9] >= 1 and calls[0][1][11] >= 1 and calls[0][1][14] >= 1


def test_strided_batch_layout_broadcast_and_empty_outputs(recorded_gemm):
    mock_ctx, calls = recorded_gemm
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
    assert ptr_addr(s_args[8]) == A3_sub.ctypes.data and s_args[9] == 8 and s_args[10] == 48
    assert ptr_addr(s_args[11]) == B2_shared.ctypes.data and s_args[12] == 5 and s_args[13] == 0
    assert s_args[16] == 5 and s_args[17] == 15 and s_args[18] == 4
    assert extract_struct(s_args[19], abi.GemmOptions).s == 16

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


def test_pointer_list_layout_and_outputs(recorded_gemm):
    mock_ctx, calls = recorded_gemm
    big_c = np.arange(120, dtype=np.float64).reshape(10, 12)
    A_list = [big_c[i : i + 3, 1:5] for i in range(3)]
    B_list = [big_c[i : i + 4, 2:7] for i in range(3)]
    output_parent = np.empty_like(big_c)
    C_list = [output_parent[i * 3 : i * 3 + 3, 5:10] for i in range(3)]  # disjoint row bands (0..2, 3..5, 6..8)
    out_list, info_list = mock_ctx.gemm_batched(A_list, B_list, C_batch=C_list, beta=1.0, return_info=True)
    assert out_list is C_list
    assert info_list["actual_backend"] == OZAKI_BACKEND_METAL
    assert calls[0][0] == "ozaki_metal_dgemm_batch"
    b_args = calls[0][1]
    assert (b_args[4], b_args[5], b_args[6]) == (3, 5, 4)
    assert (b_args[9], b_args[11], b_args[14], b_args[15]) == (12, 12, 12, 3)
    for i in range(3):
        assert ptr_addr(b_args[8][i]) == A_list[i].ctypes.data
        assert ptr_addr(b_args[10][i]) == B_list[i].ctypes.data
        assert ptr_addr(b_args[13][i]) == C_list[i].ctypes.data

    out_alloc = mock_ctx.gemm_batched(A_list, B_list)
    assert isinstance(out_alloc, list) and len(out_alloc) == 3
    assert all(arr.shape == (3, 5) and arr.dtype == np.float64 for arr in out_alloc)

    out_empty_list = mock_ctx.gemm_batched([], [], beta=1.0)
    assert out_empty_list == []


@pytest.mark.parametrize("available,error,suffix", [
    (True, RuntimeError, " failed"), (False, NotImplementedError, ""),
])
def test_missing_or_failed_gemm_entry_points(monkeypatch, available, error, suffix):
    with _mock_context(monkeypatch, available=available, rc=-1) as (mock_ctx, _, _):
        a = np.ones((2, 2))
        batch = np.ones((2, 2, 2))
        for call, left, right, name in (
            (mock_ctx.gemm, a, a.copy(), "blas"),
            (mock_ctx.gemm_batched, batch, batch.copy(), "strided_batched"),
            (mock_ctx.gemm_batched, [a], [a.copy()], "batch"),
        ):
            with pytest.raises(error, match="ozaki_metal_dgemm_" + name + suffix):
                call(left, right)


@pytest.fixture
def mock_gemm(monkeypatch):
    with _mock_context(monkeypatch) as (mock_ctx, _, _):
        yield mock_ctx


@pytest.mark.parametrize("batched", [False, True])
def test_gemm_option_types(mock_gemm, batched):
    call = mock_gemm.gemm_batched if batched else mock_gemm.gemm
    shape = (2,) if batched else ()
    a, b = np.ones((*shape, 2, 3)), np.ones((*shape, 3, 2))
    for name in (
        "alpha", "beta", "order", "s", "scale_mode", "crt_mode", "backend", "cpu_fallback",
        "panel_rows", "slots", "scale_backend", "encode_backend", "k_block_size",
        "tile_swizzle_log2", "auto_min_flops",
    ):
        for bad in (True, False, np.bool_(True), np.bool_(False)):
            with pytest.raises(TypeError):
                call(a, b, **{name: bad})
    for flag in (0, 1, "yes", None):
        with pytest.raises(TypeError):
            call(a, b, return_info=flag)
    for profile in (0, 1, 1.0, None):
        with pytest.raises(TypeError):
            call(a, b, profile=profile)


@pytest.mark.parametrize("name,values", [
    ("backend", ["cuda", 99]),
    ("cpu_fallback", ["metal", "cuda", OZAKI_BACKEND_METAL, 99]),
    ("order", ["X", 100]),
    ("trans_a", [1]),
    ("trans_b", [0]),
    ("s", [0, 25]),
    ("scale_mode", [2]),
    ("crt_mode", [5]),
    ("panel_rows", [-1]),
    ("slots", [3]),
    ("scale_backend", ["metal"]),
    ("encode_backend", ["cpu_neon"]),
    ("k_block_size", [-1]),
    ("tile_swizzle_log2", [-1, 5]),
    ("auto_min_flops", [-1, 1 << 64]),
    ("profile", ["unknown"]),
])
def test_gemm_option_ranges(mock_gemm, name, values):
    for value in values:
        with pytest.raises(ValueError):
            mock_gemm.gemm(np.ones((2, 3)), np.ones((3, 2)), **{name: value})


def test_gemm_two_slots_require_panel_rows(mock_gemm):
    with pytest.raises(ValueError):
        mock_gemm.gemm(np.ones((2, 3)), np.ones((3, 2)), panel_rows=0, slots=2)


def test_gemm_input_dtypes(mock_gemm):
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
            mock_gemm.gemm(bad_2d, eye2)
        with pytest.raises(TypeError):
            mock_gemm.gemm(eye2, bad_2d)
        bad_3d = np.stack([bad_2d, bad_2d], axis=0)
        with pytest.raises(TypeError):
            mock_gemm.gemm_batched(bad_3d, eye3)
        with pytest.raises(TypeError):
            mock_gemm.gemm_batched(eye3, bad_3d)
        with pytest.raises(TypeError):
            mock_gemm.gemm_batched([bad_2d], [eye2])

    # Real numeric non-f64 dtypes (int32, uint8, float32, float16, >f8) are accepted for A/B.
    for ok_dtype in (np.int32, np.uint8, np.float32, np.float16, np.dtype(">f8")):
        arr2 = np.ones((2, 2), dtype=ok_dtype)
        mock_gemm.gemm(arr2, eye2)
        mock_gemm.gemm_batched(np.ones((2, 2, 2), dtype=ok_dtype), eye3)


def test_gemm_output_views(mock_gemm):
    eye2 = np.eye(2)
    big = np.zeros((8, 8), dtype=np.float64)
    for bad_c in (
        big[1::-1, :2], big[:2, 1::-1],  # correct shape with a negative stride
        big[::-1, :2],               # negative row stride
        big[:2, ::-1],               # negative col stride
        big[:4:2, :4:2],             # non-unit inner stride
        np.zeros((2, 2), dtype=np.float32),
        np.zeros((2, 2), dtype=">f8"),
        np.zeros((2, 2), dtype=np.bool_),
        np.frombuffer(bytearray(100), dtype=np.float64, count=4, offset=1).reshape(2, 2),
    ):
        with pytest.raises(ValueError):
            mock_gemm.gemm(eye2, eye2, C=bad_c)

    ro_c = np.zeros((2, 2), dtype=np.float64)
    ro_c.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        mock_gemm.gemm(eye2, eye2, C=ro_c)
    with pytest.raises(TypeError):
        mock_gemm.gemm(eye2, eye2, C=[[0.0, 0.0], [0.0, 0.0]])
    for order, wrong in (("C", "F"), ("F", "C")):
        with pytest.raises(ValueError):
            mock_gemm.gemm(eye2, eye2, C=np.zeros((2, 2), order=wrong), order=order)


def test_missing_output_requires_zero_beta(mock_gemm):
    eye2 = np.eye(2)
    for call, operand in (
        (mock_gemm.gemm, eye2),
        (mock_gemm.gemm_batched, np.stack([eye2, eye2])),
        (mock_gemm.gemm_batched, [eye2, eye2]),
    ):
        for beta in (1.0, -1.0, math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="beta != 0.0"):
                call(operand, operand, beta=beta)
        for beta in (0.0, -0.0):
            call(operand, operand, beta=beta)


def test_batch_shapes_strides_and_output_overlap(mock_gemm):
    eye2 = np.eye(2)
    eye3 = np.stack([eye2, eye2])
    big = np.zeros((8, 8))
    # 3D C_batch validation: negative batch stride, overlapping slices, read-only, F-order 3D (non-unit matrix stride).
    raw3 = np.zeros((4, 4, 4), dtype=np.float64)
    overlap_c3 = np.lib.stride_tricks.as_strided(raw3, shape=(3, 2, 2), strides=(16, 16, 8))
    with pytest.raises(ValueError, match="overlapping"):
        mock_gemm.gemm_batched(np.ones((3, 2, 2)), np.ones((3, 2, 2)), C_batch=overlap_c3)
    with pytest.raises(ValueError, match="negative"):
        mock_gemm.gemm_batched(eye3[::-1], eye3)
    with pytest.raises(ValueError):
        mock_gemm.gemm_batched(eye3, eye3, C_batch=np.zeros((2, 2, 2), order="F"))
    ro_c3 = np.zeros((2, 2, 2), dtype=np.float64)
    ro_c3.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        mock_gemm.gemm_batched(eye3, eye3, C_batch=ro_c3)
    with pytest.raises(ValueError, match="beta != 0.0"):
        mock_gemm.gemm_batched(eye3, eye3, beta=1.0)
    with pytest.raises(ValueError, match="batch counts"):
        mock_gemm.gemm_batched(eye3, np.ones((3, 2, 2)))
    with pytest.raises(ValueError, match="3D"):
        mock_gemm.gemm_batched(eye2, eye2)
    with pytest.raises(TypeError):
        mock_gemm.gemm_batched("bad", "bad")

    # Pointer-list & mixed-mode overlap and mismatch checks.
    with pytest.raises(ValueError):
        mock_gemm.gemm_batched([np.ones((2, 2)), np.ones((3, 2))], [eye2, eye2])
    with pytest.raises(ValueError):
        mock_gemm.gemm_batched([big[:2, :2], np.ones((2, 2))], [eye2, eye2])  # lda=8 vs lda=2
    with pytest.raises(ValueError):
        mock_gemm.gemm_batched([eye2, eye2], [eye2])
    with pytest.raises(ValueError):
        mock_gemm.gemm_batched([eye2, eye2], [eye2, eye2], C_batch=[big[:2, :2], np.zeros((2, 2))])

    # Duplicate C_batch, partially overlapping C_batch slices, and mixed 3D overlapping C_batch rejected.
    c_dup = np.zeros((2, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="overlapping"):
        mock_gemm.gemm_batched([eye2, eye2], [eye2, eye2], C_batch=[c_dup, c_dup])
    with pytest.raises(ValueError, match="overlapping"):
        mock_gemm.gemm_batched([np.ones((3, 3))] * 2, [np.ones((3, 3))] * 2, C_batch=[big[:3, :3], big[1:4, 1:4]])
    with pytest.raises(ValueError, match="overlapping"):
        mock_gemm.gemm_batched([eye2] * 3, [eye2] * 3, C_batch=overlap_c3)


def test_only_active_offsets_count_for_interleaved_batches(mock_gemm):
    # Disjoint interleaved strided C_batch views (active offsets {0,4} vs {1,5}) MUST be accepted!
    interleaved_buf = np.zeros(8, dtype=np.float64)
    disjoint_c3 = np.ndarray((2, 2, 1), dtype=np.float64, buffer=interleaved_buf, strides=(8, 32, 8))
    out_disj_3d = mock_gemm.gemm_batched(np.ones((2, 2, 1)), np.ones((2, 1, 1)), C_batch=disjoint_c3, order="C")
    assert out_disj_3d is disjoint_c3
    disj_c_list = [disjoint_c3[0], disjoint_c3[1]]
    out_disj_list = mock_gemm.gemm_batched(
        [np.ones((2, 1)), np.ones((2, 1))],
        [np.ones((1, 1)), np.ones((1, 1))],
        C_batch=disj_c_list,
        order="C",
    )
    assert out_disj_list is disj_c_list

    # 4 interleaved slices {0,4}, {1,5}, {2,6}, {3,7} are disjoint; adding 5th {4,8} collides with slice 0!
    buf12 = np.zeros(12, dtype=np.float64)
    disj4 = np.ndarray((4, 2, 1), dtype=np.float64, buffer=buf12, strides=(8, 32, 8))
    assert mock_gemm.gemm_batched(np.ones((4, 2, 1)), np.ones((4, 1, 1)), C_batch=disj4, order="C") is disj4
    coll5 = np.ndarray((5, 2, 1), dtype=np.float64, buffer=buf12, strides=(8, 32, 8))
    with pytest.raises(ValueError, match="overlapping"):
        mock_gemm.gemm_batched(np.ones((5, 2, 1)), np.ones((5, 1, 1)), C_batch=coll5, order="C")
    # Non-adjacent collision in pointer list ({0,4}, {1,5}, {4,8}): adjacent pairs disjoint, 0 vs 2 overlaps!
    with pytest.raises(ValueError, match="overlapping"):
        mock_gemm.gemm_batched(
            [np.ones((2, 1))] * 3,
            [np.ones((1, 1))] * 3,
            C_batch=[coll5[0], coll5[1], coll5[4]],
            order="C",
        )


def test_nested_bool_rejected_before_numpy_promotion(mock_gemm):
    for bad_seq in (
        [[True, 2]],
        [[np.bool_(False), 1.5]],
        [[1, 2], [3, True]],
        [np.array([True, False]), np.array([1, 2])],
    ):
        with pytest.raises(TypeError):
            mock_gemm.gemm(bad_seq, np.ones((2, 1)))
        with pytest.raises(TypeError):
            mock_gemm.gemm(np.ones((1, len(bad_seq))), bad_seq)
        with pytest.raises(TypeError):
            mock_gemm.gemm_batched([bad_seq], [np.ones((2, 1))])


def test_empty_mixed_batches_still_validate_strides(mock_gemm):
    base_3d = np.zeros((2, 3, 4), dtype=np.float64)
    empty_neg_batch = np.lib.stride_tricks.as_strided(base_3d, shape=(0, 3, 4), strides=(-96, 32, 8))
    empty_neg_row = base_3d[:, ::-1, :][:0]
    assert empty_neg_batch.shape == (0, 3, 4) and empty_neg_batch.strides[0] < 0
    assert empty_neg_row.shape == (0, 3, 4) and empty_neg_row.strides[1] < 0
    for empty_neg in (empty_neg_batch, empty_neg_row):
        with pytest.raises(ValueError, match="negative"):
            mock_gemm.gemm_batched(empty_neg, [])
        with pytest.raises(ValueError, match="negative"):
            mock_gemm.gemm_batched([], empty_neg)
        with pytest.raises(ValueError, match="negative"):
            mock_gemm.gemm_batched([], [], C_batch=empty_neg)
    bad_stride_raw = np.frombuffer(bytearray(256), dtype=np.uint8)
    empty_misaligned = np.lib.stride_tricks.as_strided(
        bad_stride_raw.view(np.float64)[:1], shape=(0, 2, 2), strides=(3, 16, 8)
    )
    with pytest.raises(ValueError, match="8-byte-aligned"):
        mock_gemm.gemm_batched(empty_misaligned, [])
    with pytest.raises(ValueError, match="8-byte-aligned"):
        mock_gemm.gemm_batched([], [], C_batch=empty_misaligned)


def test_gemm_rejects_closed_context(mock_gemm):
    eye2 = np.eye(2)
    eye3 = np.stack([eye2, eye2])
    mock_gemm.close()
    with pytest.raises(RuntimeError, match="closed"):
        mock_gemm.gemm(eye2, eye2)
    with pytest.raises(RuntimeError, match="closed"):
        mock_gemm.gemm_batched(eye3, eye3)


def test_gemm_validation_in_optimized_python():
    run_optimized("""
        import numpy as np
        from metal_ozaki import _validation as mp
        from metal_ozaki import linalg as m
        class FakeLib:
            ozaki_metal_is_available = staticmethod(lambda: 1)
            ozaki_metal_create = staticmethod(lambda p, b, c: 1)
            ozaki_metal_destroy = staticmethod(lambda ptr: None)
            ozaki_metal_dgemm_blas = staticmethod(lambda *a: 0)
            ozaki_metal_dgemm_strided_batched = staticmethod(lambda *a: 0)
            ozaki_metal_dgemm_batch = staticmethod(lambda *a: 0)
        m.abi.metal_lib = lambda: FakeLib()
        ctx = m.MetalContext()
        A = np.ones((2, 2), dtype=np.float64)
        B = np.ones((2, 2), dtype=np.float64)
        A3 = np.ones((2, 2, 2), dtype=np.float64)
        B3 = np.ones((2, 2, 2), dtype=np.float64)
        for fn in (
            lambda: ctx.gemm(A, B, s=True),
            lambda: ctx.gemm(A, B, backend='bogus'),
            lambda: ctx.gemm(A, B, cpu_fallback='metal'),
            lambda: ctx.gemm(A, B, cpu_fallback=1),
            lambda: ctx.gemm(A, B, cpu_fallback=True),
            lambda: ctx.gemm(A, B, tile_swizzle_log2=5),
            lambda: ctx.gemm(np.ones((2, 2), dtype=np.bool_), B),
            lambda: ctx.gemm([[True, 2]], [[3], [4]]),
            lambda: ctx.gemm(A[::-1, :], B),
            lambda: ctx.gemm(A, B, beta=1.0),
            lambda: ctx.gemm(A, B, beta=float('nan')),
            lambda: ctx.gemm(A, B, beta=float('inf')),
            lambda: ctx.gemm_batched(A3[::-1], B3),
            lambda: ctx.gemm_batched([A, A], [B, B], C_batch=[A, A]),
            lambda: mp.setup_gemm_options(4, auto_min_flops=-1),
        ):
            try:
                fn()
            except (TypeError, ValueError):
                continue
            raise SystemExit('validation bypassed under python -O')
        for ok_fb in ('auto', 0, None):
            ctx.gemm(A, B, cpu_fallback=ok_fb)
        ctx.close()
    """)


def test_gemm_wrapper_validation_has_no_asserts():
    check_no_asserts("__init__.py", "_abi.py", "_validation.py", "linalg.py")


def test_doctor_requires_boolean_print_report():
    assert "doctor" in metal_ozaki.__all__
    assert metal_ozaki.doctor is abi.doctor
    for bad_flag in (0, 1, "yes", None):
        with pytest.raises(TypeError):
            metal_ozaki.doctor(print_report=bad_flag)


def test_openblas_search_priority_and_ilp64_rejection(monkeypatch, tmp_path):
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
        mp.setattr(abi, "_discover_scipy_openblas_dylib", lambda: str(f_scipy))
        mp.setattr(abi, "_HOMEBREW_OPENBLAS_CANDIDATES", (str(f_brew),))
        assert abi._discover_openblas_dylib() == str(f_env1)

        # ILP64 path (direct or via symlink) in OZAKI_OPENBLAS_DYLIB is skipped (case-insensitive).
        mp.setenv("OZAKI_OPENBLAS_DYLIB", str(f_ilp64))
        assert abi._discover_openblas_dylib() == str(f_env2)
        f_ilp64_link = tmp_path / "libopenblas_alias.dylib"
        f_ilp64_link.symlink_to(f_ilp64)
        mp.setenv("OZAKI_OPENBLAS_DYLIB", str(f_ilp64_link))
        assert abi._discover_openblas_dylib() == str(f_env2)

        mp.delenv("OZAKI_OPENBLAS_DYLIB", raising=False)
        assert abi._discover_openblas_dylib() == str(f_env2)

        mp.delenv("OPENBLAS_DYLIB", raising=False)
        assert abi._discover_openblas_dylib() == str(f_scipy)

        mp.setattr(abi, "_discover_scipy_openblas_dylib", lambda: None)
        assert abi._discover_openblas_dylib() == str(f_brew)

        mp.setattr(abi, "_HOMEBREW_OPENBLAS_CANDIDATES", (str(f_ilp64), str(tmp_path / "missing.dylib")))
        assert abi._discover_openblas_dylib() is None


def test_openblas_registration_uses_scipy_as_fallback(monkeypatch, tmp_path):
    f_env1 = tmp_path / "env1_openblas.dylib"
    f_scipy = tmp_path / "scipy_openblas.dylib"
    f_env1.touch()
    f_scipy.touch()
    i, path = ct.c_int, ct.c_char_p
    lib = check_signatures(abi._bind_cpu_blas_symbols, {
        "ozaki_cpu_set_openblas_path": ([path], None),
        "ozaki_cpu_openblas_resolved_path": ([], path),
        "ozaki_cpu_openblas_available": ([], i),
        "ozaki_cpu_openblas_has_lapack": ([], i),
        "ozaki_cpu_accelerate_available": ([], i),
        "ozaki_cpu_resolve_auto_backend": ([i], i),
    })
    calls = []
    lib.ozaki_cpu_set_openblas_path.body = calls.append
    monkeypatch.delenv("OZAKI_OPENBLAS_DYLIB", raising=False)
    monkeypatch.delenv("OPENBLAS_DYLIB", raising=False)
    monkeypatch.setattr(abi, "_discover_scipy_openblas_dylib", lambda: str(f_scipy))
    abi._autoregister_scipy_openblas(lib)
    assert calls == [os.fsencode(f_scipy)]
    calls.clear()
    monkeypatch.setenv("OZAKI_OPENBLAS_DYLIB", str(f_env1))
    abi._autoregister_scipy_openblas(lib)
    assert calls == [os.fsencode(f_scipy)]


@pytest.mark.parametrize("openblas,lapack,accelerate,verbose,backend", [
    (False, False, True, True, OZAKI_BACKEND_ACCELERATE),
    (False, False, False, False, OZAKI_BACKEND_CPU_NEON),
    (True, True, True, False, OZAKI_BACKEND_OPENBLAS),
])
def test_doctor_cpu_fallback_and_silent_mode(monkeypatch, capsys, openblas, lapack, accelerate, verbose, backend):
    path = "/opt/homebrew/opt/openblas/lib/libopenblas.dylib" if openblas else None
    lib = SimpleNamespace(
        ozaki_metal_is_available=lambda: 1,
        ozaki_cpu_openblas_available=lambda: int(openblas),
        ozaki_cpu_openblas_has_lapack=lambda: int(lapack),
        ozaki_cpu_openblas_resolved_path=lambda: os.fsencode(path) if path else None,
        ozaki_cpu_accelerate_available=lambda: int(accelerate),
        ozaki_cpu_resolve_auto_backend=lambda _: pytest.fail("doctor must not call the noisy resolver"),
    )
    monkeypatch.setattr(abi, "lib", lambda: lib)
    monkeypatch.setattr(abi, "metal_lib", lambda: lib)
    monkeypatch.setattr(abi, "_discover_openblas_dylib", lambda: None)
    report = metal_ozaki.doctor(print_report=verbose)
    captured = capsys.readouterr()
    assert captured.err == ""
    assert report["metal_available"] is True
    assert report["openblas_available"] is openblas
    assert report["openblas_has_lapack"] is lapack
    assert report["openblas_resolved_path"] == path
    assert report["accelerate_available"] is accelerate
    assert report["auto_cpu_backend_dgemm"] == report["auto_cpu_backend_solver"] == backend
    if verbose:
        assert report["auto_cpu_backend_dgemm_name"] == report["auto_cpu_backend_solver_name"] == "accelerate"
        for hint in ("brew install openblas", "scipy-openblas32", "OZAKI_OPENBLAS_DYLIB"):
            assert any(hint in line for line in report["install_hints"])
            assert hint in captured.out
        assert "uv pip install scipy-openblas32" in captured.out
    else:
        assert captured.out == ""
    if openblas:
        assert report["install_hints"] == []


def test_openblas_fallback_is_lazy(monkeypatch):
    # Explicit backend='openblas' raises hints; cpu_fallback='openblas' does NOT eagerly reject
    #    when Metal / 0-dim / GPU-routed AUTO succeeds, and Metal failures are never misattributed!
    with _mock_context(monkeypatch) as (mock_ctx, fake_lib, _):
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


def test_metal_errors_never_blame_openblas(monkeypatch):
    with _mock_context(monkeypatch, rc=-1) as (mock_ctx, fake_lib, _):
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
            from metal_ozaki import linalg as metal_mod
            mp.delenv("OZAKI_BACKEND", raising=False)
            opts = abi.GemmOptions(backend=OZAKI_BACKEND_AUTO, cpu_fallback_backend=OZAKI_BACKEND_OPENBLAS)
            with pytest.raises(RuntimeError) as error:
                metal_mod._gemm_status(fake_lib, "ozaki_metal_dgemm_blas", -2, opts)
            assert "OpenBLAS" not in str(error.value)
            mp.setenv("OZAKI_BACKEND", " ")
            opts = abi.GemmOptions(backend=OZAKI_BACKEND_AUTO, cpu_fallback_backend=OZAKI_BACKEND_OPENBLAS)
            with pytest.raises(RuntimeError) as error:
                metal_mod._gemm_status(fake_lib, "ozaki_metal_dgemm_blas", -1, opts)
            assert "OpenBLAS" not in str(error.value)


def test_strided_batch_overlap_exact_matches_bruteforce_fuzz():
    from metal_ozaki._validation import _same_ld_slices_overlap, _strided_batch_slices_overlap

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


@requires_metal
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

    options = dict(alpha=alpha, beta=beta, s=s, scale_mode=OZAKI_SCALE_FAST)
    C_gpu = C0.copy()
    out, info = ctx.gemm(A, B, C=C_gpu, crt_mode=OZAKI_CRT_LIMB16,
                         backend="metal", return_info=True, **options)
    assert out is C_gpu
    C_ref = C0.copy()
    c_oracle.dgemm_blas_ref(A, B, C=C_ref, crt_mode=OZAKI_CRT_EXACT_INT, **options)
    check_bits(C_gpu, C_ref)

    if alpha == 0.0:
        oracle = ozaki_blas_exact_python(A, B, C0, alpha, beta, (), [], [])
    else:
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
        _, tr = c_oracle.dgemm_ref(A, B, s=s, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
        oracle = ozaki_blas_exact_python(
            A, B, C0, alpha, beta, STANDARD_MODULI[:s], tr["mu_A"].tolist(), tr["nu_B"].tolist()
        )
        assert oracle["range_violations"] == 0
    check_bits(C_gpu, oracle["C_quant_staged"])


def _padded_view(values, *, offset, extra, order="C", fill=math.nan):
    """Keep the parent for checking the guards around a non-contiguous submatrix."""
    m, n = values.shape
    i, j = offset
    parent = np.full((m + extra[0], n + extra[1]), fill, dtype=values.dtype, order=order)
    view = parent[i:i + m, j:j + n]
    view[:] = values
    return parent, view


@requires_metal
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
    _, tr = c_oracle.dgemm_ref(opA, opB, s=s, scale_mode=scale_mode, return_trace=True)
    mu, nu = tr["mu_A"].tolist(), tr["nu_B"].tolist()

    _, A_view = _padded_view(opA.T if trans_a else opA, offset=(2, 3), extra=(5, 7), order=order)
    _, B_view = _padded_view(opB.T if trans_b else opB, offset=(1, 2), extra=(4, 6), order=order)

    for alpha, beta, explicit_order in ((1.0, 0.0, order), (-1.25, 0.75, order), (0.5, -1.0, None)):
        pad_c, C_view = _padded_view(C0_base, offset=(2, 3), extra=(5, 6), order=order, fill=12345.6789)
        # The pre-write scan must ignore nonfinite values in padding, even for beta != 0.
        pad_c[0, 0], pad_c[-1, -1] = math.nan, math.inf
        before = pad_c.copy()
        options = dict(alpha=alpha, beta=beta, trans_a=trans_a, trans_b=trans_b, s=s, scale_mode=scale_mode)
        got, info = ctx.gemm(A_view, B_view, C=C_view, order=explicit_order, crt_mode=OZAKI_CRT_LIMB16,
                             backend="metal", return_info=True, **options)
        assert got is C_view
        assert got.ctypes.data == C_view.ctypes.data
        assert info["actual_backend"] == OZAKI_BACKEND_METAL

        C_ref = C0_base.copy(order=order)
        c_oracle.dgemm_blas_ref(A_view, B_view, C=C_ref, order=order, crt_mode=OZAKI_CRT_EXACT_INT, **options)
        check_bits(got, C_ref)
        oracle = ozaki_blas_exact_python(
            A_view, B_view, C0_base, alpha, beta, STANDARD_MODULI[:s], mu, nu,
            trans_a=trans_a, trans_b=trans_b,
        )
        assert oracle["range_violations"] == 0
        check_bits(got, oracle["C_quant_staged"])

        mask = np.ones_like(pad_c, dtype=bool)
        mask[2:2 + M, 3:3 + N] = False
        check_bits(pad_c[mask], before[mask])


@requires_metal
@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_live_metal_blas_nontile_kblock_panels_crt_and_swizzle(ctx, scale_mode):
    rng = np.random.default_rng(4300 + scale_mode)

    # Non-tile dimensions with all four swizzles.
    A = rng.uniform(-2.0, 2.0, size=(37, 71))
    B = rng.uniform(-2.0, 2.0, size=(71, 53))
    C0 = rng.uniform(-1.0, 1.0, size=(37, 53))
    options = dict(alpha=1.5, beta=-0.25, s=14, scale_mode=scale_mode)
    ref = C0.copy()
    c_oracle.dgemm_blas_ref(A, B, C=ref, crt_mode=OZAKI_CRT_EXACT_INT, **options)
    for swizzle in (0, 1, 2, 3):
        out = C0.copy()
        ctx.gemm(A, B, C=out, crt_mode=OZAKI_CRT_LIMB16, backend="metal", tile_swizzle_log2=swizzle, **options)
        check_bits(out, ref)

    # The extra K element forces a second block. The last panel has only one row.
    M, N, K = 23, 35, 1025
    A = rng.integers(-512, 513, size=(M, K)).astype(np.float64) / 512.0
    B = rng.integers(-512, 513, size=(K, N)).astype(np.float64) / 512.0
    A[0, :1024] = B[:1024, 0] = math.nextafter(2.0, 0.0)
    A[0, 1024] = B[1024, 0] = 2.0**-8
    C0 = rng.uniform(-1.0, 1.0, size=(M, N))
    options = dict(alpha=-1.0, beta=1.0, s=14, scale_mode=scale_mode, k_block_size=1024)
    ref = C0.copy()
    c_oracle.dgemm_blas_ref(A, B, C=ref, crt_mode=OZAKI_CRT_EXACT_INT, **options)
    for panel_rows, slots in ((0, 1), (11, 2)):
        out = C0.copy()
        _, info = ctx.gemm(
            A, B, C=out, crt_mode=OZAKI_CRT_LIMB16, backend="metal",
            panel_rows=panel_rows, slots=slots, return_info=True, **options,
        )
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["profile"]["k_block_count"] == 2
        if panel_rows:
            assert info["profile"]["panel_count"] == 3
        check_bits(out, ref)

    # Check the same rounding path at all four modulus counts.
    A = rng.uniform(-1.0, 1.0, size=(19, 29))
    B = rng.uniform(-1.0, 1.0, size=(29, 23))
    C0 = rng.uniform(-1.0, 1.0, size=(19, 23))
    for s in (10, 12, 14, 16):
        options = dict(alpha=0.75, beta=-0.5, s=s, scale_mode=scale_mode, crt_mode=OZAKI_CRT_LIMB16)
        ref, out = C0.copy(), C0.copy()
        c_oracle.dgemm_blas_ref(A, B, C=ref, **options)
        ctx.gemm(A, B, C=out, backend="metal", **options)
        check_bits(out, ref)


@requires_metal
def test_live_metal_blas_single_vs_double_rounding_and_staged_epilogue(ctx):
    # 1a) Low-dynamic-range single-vs-double rounding discriminator valid at s=10, 14, 16:
    #     Q = (2^27 + 2) * (2^27 + 1) = 2^54 + 3*2^27 + 2 (exact tie at 2^54 -> RNE(Q) rounds down).
    #     With alpha=1.5: RNE(1.5 * Q) = 0x4358000009000001 != RNE(1.5 * RNE(Q)) = 0x4358000009000000.
    A_low = np.array([[float((1 << 27) + 2)]], dtype=np.float64)
    B_low = np.array([[float((1 << 27) + 1)]], dtype=np.float64)
    for s_val, crt_mode in (
        (10, OZAKI_CRT_LIMB16),
        (14, OZAKI_CRT_LIMB16),
        (16, OZAKI_CRT_LIMB16),
    ):
        _, tr = c_oracle.dgemm_ref(A_low, B_low, s=s_val, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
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
        (16, OZAKI_CRT_LIMB16),
    ):
        _, tr = c_oracle.dgemm_ref(A_hi_dr, B_hi_dr, s=s_val, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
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


@requires_metal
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
        check_bits(C_neg0, snap)

        # general beta scales C0 bit-exact vs C11 ref.
        C_sc = np.array([[0.0, -0.0], [1.5, -2.25]], dtype=np.float64)
        C_sc_ref = C_sc.copy()
        ctx.gemm(A_nan, B_nan, alpha=a_zero, beta=-0.5, C=C_sc, backend="metal")
        c_oracle.dgemm_blas_ref(A_nan, B_nan, alpha=a_zero, beta=-0.5, C=C_sc_ref)
        check_bits(C_sc, C_sc_ref)

    C_k0 = np.array([[-0.0, 3.0], [-4.0, 0.0]], dtype=np.float64)
    C_k0_ref = C_k0.copy()
    ctx.gemm(np.empty((2, 0)), np.empty((0, 2)), alpha=5.0, beta=-0.25, C=C_k0, backend="metal")
    c_oracle.dgemm_blas_ref(np.empty((2, 0)), np.empty((0, 2)), alpha=5.0, beta=-0.25, C=C_k0_ref)
    check_bits(C_k0, C_k0_ref)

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
        check_bits(C_ov, snap)


@requires_metal
@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("source", ["A", "B", "C0", "alpha", "beta"])
def test_live_metal_blas_nonfinite_metal_reject_vs_auto_fallback(ctx, bad_val, source):
    rng = np.random.default_rng(4400)
    M, N, K = 8, 7, 9
    A = rng.uniform(-1.0, 1.0, size=(M, K))
    B = rng.uniform(-1.0, 1.0, size=(K, N))
    C0 = rng.uniform(-1.0, 1.0, size=(M, N))
    alpha, beta = 1.0, 1.0

    if source == "alpha":
        alpha = bad_val
    elif source == "beta":
        beta = bad_val
    else:
        {"A": A, "B": B, "C0": C0}[source][-1, -1] = bad_val
    check_nonfinite(ctx, A, B, C0, alpha=alpha, beta=beta, s=14)


@requires_metal
def test_live_backend_selection_precision_and_overrides(ctx, monkeypatch):
    rng = np.random.default_rng(4500)
    A = rng.standard_normal((16, 18))
    B = rng.standard_normal((18, 14))
    C = rng.standard_normal((16, 14))
    expected = 1.25 * (A @ B) - 0.5 * C
    monkeypatch.delenv("OZAKI_BACKEND", raising=False)

    def run(backend, **options):
        return ctx.gemm(
            A, B, alpha=1.25, beta=-0.5, C=C.copy(), backend=backend, return_info=True, **options,
        )

    # Explicit Metal at the throughput setting and at the default precision.
    out, info = run("metal", s=14, profile="fused")
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["backend_name"] == "metal"
    assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
    assert info["precision_name"] == "emulated_int8"
    assert info["actual_s"] == 14
    assert info["fell_back_nonfinite"] is False
    assert info["profile"]["native_total_ms"] >= 0.0
    assert np.allclose(out, expected, rtol=1e-12, atol=1e-12)

    out, info = run("metal")
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["actual_s"] == 16
    assert np.allclose(out, expected, rtol=1e-14, atol=1e-14)

    def check_cpu(backend, code, name):
        out, info = run(backend)
        assert info["actual_backend"] == code
        assert info["backend_name"] == name
        assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
        assert info["precision_name"] == "native_fp64"
        assert np.allclose(out, expected, rtol=1e-13, atol=1e-13)

    check_cpu(OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_CPU_NEON, "cpu_neon")
    check_cpu("accelerate", OZAKI_BACKEND_ACCELERATE, "accelerate")
    openblas_path = abi._discover_openblas_dylib()
    if openblas_path is not None:
        monkeypatch.setenv("OZAKI_OPENBLAS_DYLIB", openblas_path)
        check_cpu("openblas", OZAKI_BACKEND_OPENBLAS, "openblas")

    # auto_min_flops can force either side of the dispatch threshold.
    _, info = run("auto", s=14, auto_min_flops=1)
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
    for fallback, code in (("cpu_neon", OZAKI_BACKEND_CPU_NEON), ("accelerate", OZAKI_BACKEND_ACCELERATE)):
        _, info = run("auto", cpu_fallback=fallback, auto_min_flops=10**18)
        assert info["actual_backend"] == code
        assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64

    # The default, None and 0 all request the configured CPU fallback.
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "accelerate")
    _, info = run("auto", auto_min_flops=10**18)
    assert info["actual_backend"] == OZAKI_BACKEND_ACCELERATE
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "cpu_neon")
    _, info = run("auto", cpu_fallback=None, auto_min_flops=10**18)
    assert info["actual_backend"] == OZAKI_BACKEND_CPU_NEON
    if openblas_path is not None:
        monkeypatch.setenv("OZAKI_OPENBLAS_DYLIB", openblas_path)
        monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "openblas")
        _, info = run("auto", cpu_fallback=0, auto_min_flops=10**18)
        assert info["actual_backend"] == OZAKI_BACKEND_OPENBLAS
    monkeypatch.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)

    # OZAKI_BACKEND overrides the threshold.
    for name, threshold, code in (("metal", 10**18, OZAKI_BACKEND_METAL), ("cpu_neon", 1, OZAKI_BACKEND_CPU_NEON)):
        monkeypatch.setenv("OZAKI_BACKEND", name)
        _, info = ctx.gemm(A, B, backend="auto", auto_min_flops=threshold, return_info=True)
        assert info["actual_backend"] == code


@requires_metal
def test_live_metal_blas_batched_strided_and_pointer_list_parity_and_recovery(ctx):
    rng = np.random.default_rng(4600)
    batch, M, N, K, s = 5, 11, 9, 13, 14

    # Compare strided and broadcast layouts with sequential calls.
    A3 = rng.standard_normal((batch, M, K))
    B3 = rng.standard_normal((batch, K, N))
    C3_init = rng.standard_normal((batch, M, N))

    options = dict(alpha=-1.25, beta=0.75, s=s, backend="metal")
    seq_c = np.empty_like(C3_init)
    for b in range(batch):
        tmp = C3_init[b].copy()
        ctx.gemm(A3[b], B3[b], C=tmp, **options)
        seq_c[b] = tmp

    def check_batch(a, b, dest):
        out, info = ctx.gemm_batched(a, b, C_batch=dest, return_info=True, **options)
        assert out is dest
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        if isinstance(dest, list):
            assert len(dest) == batch
            for i, result in enumerate(dest):
                check_bits(result, seq_c[i])
        else:
            check_bits(dest, seq_c)

    check_batch(A3, B3, C3_init.copy())

    # Broadcast B with stride zero and column-major slices of A.
    B_shared = rng.standard_normal((N, K))
    B3_bcast = np.broadcast_to(B_shared, (batch, N, K))
    A3_f = np.ascontiguousarray(A3.transpose(0, 2, 1)).transpose(0, 2, 1)
    broadcast = dict(alpha=0.5, beta=0.0, trans_b=True, order="F", s=s, backend="metal")
    C3_bcast = ctx.gemm_batched(A3_f, B3_bcast, **broadcast)
    assert C3_bcast.shape == (batch, M, N)
    for b in range(batch):
        check_bits(C3_bcast[b], ctx.gemm(A3_f[b], B_shared, **broadcast))

    # Pointer lists use the same data with guard rows and columns around every slice.
    sentinel = -9876.5
    A_views = [_padded_view(a, offset=(1, 2), extra=(3, 4))[1] for a in A3]
    B_views = [_padded_view(b, offset=(1, 1), extra=(2, 5))[1] for b in B3]
    padded = [_padded_view(c, offset=(2, 1), extra=(4, 3), fill=sentinel) for c in C3_init]
    C_views = [view for _, view in padded]
    check_batch(A_views, B_views, C_views)
    for parent, _ in padded:
        mask = np.ones_like(parent, dtype=bool)
        mask[2:2 + M, 1:1 + N] = False
        assert np.all(parent[mask] == sentinel)

    # Omitting C_batch should return a new list of 2D arrays.
    allocate = dict(alpha=1.5, beta=0.0, s=s, backend="metal")
    alloc_list = ctx.gemm_batched(A_views, B_views, **allocate)
    assert isinstance(alloc_list, list) and len(alloc_list) == batch
    for b in range(batch):
        check_bits(alloc_list[b], ctx.gemm(A_views[b], B_views[b], **allocate))

    # Empty batches and empty matrices.
    assert ctx.gemm_batched(np.empty((0, M, K)), np.empty((0, K, N)), backend="metal").shape == (0, M, N)
    assert ctx.gemm_batched([], [], backend="metal") == []
    assert ctx.gemm_batched(np.empty((batch, 0, K)), np.empty((batch, K, N)), backend="metal").shape == (batch, 0, N)

    # Reject a non-finite value in the middle of either batch representation.
    A3_bad = A3.copy()
    A3_bad[batch // 2, 0, 0] = math.nan
    with pytest.raises(RuntimeError):
        ctx.gemm_batched(A3_bad, B3, alpha=1.0, beta=0.0, s=s, backend="metal")

    A_bad_list = [a.copy() for a in A_views]
    A_bad_list[batch // 2][-1, -1] = math.inf
    with pytest.raises(RuntimeError):
        ctx.gemm_batched(A_bad_list, B_views, alpha=1.0, beta=0.0, s=s, backend="metal")

    # Reuse the context and check both single and batched results bit for bit.
    check_bits(ctx.gemm(A3[0], B3[0], C=C3_init[0].copy(), **options), seq_c[0])
    check_bits(ctx.gemm_batched(A3, B3, C_batch=C3_init.copy(), **options), seq_c)

    _check_disjoint_batch_outputs(ctx, rng, s)


def _check_disjoint_batch_outputs(ctx, rng, s):
    """Each output writes {0, 4} or {1, 5} with the gaps left untouched."""
    A = rng.standard_normal((2, 2, 3))
    B = rng.standard_normal((2, 3, 1))
    options = dict(alpha=1.5, beta=-0.5, s=s, backend="metal")
    sentinel = -777.25
    initial = np.array([[[1.0], [2.0]], [[3.0], [4.0]]])
    expected = [ctx.gemm(A[i], B[i], C=initial[i].copy(), **options) for i in range(2)]
    for pointer_list in (False, True):
        buf = np.full(8, sentinel, dtype=np.float64)
        C = np.ndarray((2, 2, 1), dtype=np.float64, buffer=buf, strides=(8, 32, 8))
        C[:] = initial
        a, b, c = (list(A), list(B), list(C)) if pointer_list else (A, B, C)
        ctx.gemm_batched(a, b, C_batch=c, order="C", **options)
        for i in range(2):
            check_bits(C[i], expected[i])
        assert np.all(buf[[2, 3, 6, 7]] == sentinel)


def test_wrappers_reject_bool_sequences_and_memoryviews():
    bool_row = np.array([True, False], dtype=np.bool_)
    nested_mv = [memoryview(bool_row), [0, 1]]
    mixed_bool = [[True, 2]]
    for bad_a, good_b in ((mixed_bool, [[3], [4]]), (nested_mv, np.eye(2))):
        with pytest.raises(TypeError):
            c_oracle.dgemm_ref(bad_a, good_b)
        with pytest.raises(TypeError):
            c_oracle.dgemm_blas_ref(bad_a, good_b)


@requires_metal
def test_live_metal_wrappers_reject_bool_and_report_pso(ctx):
    bool_row = np.array([True, False], dtype=np.bool_)
    nested_mv = [memoryview(bool_row), [0, 1]]
    for bad_a, good_b in (([[True, 2]], [[3], [4]]), (nested_mv, np.eye(2))):
        with pytest.raises(TypeError):
            ctx.dgemm(bad_a, good_b)
        with pytest.raises(TypeError):
            ctx.gemm(bad_a, good_b)

    # Verify ctx.last_gemm_pso_name tracks Metal GEMM dispatches and clears on CPU dispatch
    A = np.ones((64, 64), dtype=np.float64)
    B = np.ones((64, 64), dtype=np.float64)
    ctx.gemm(A, B, backend="metal", s=14)
    assert ctx.last_gemm_pso_name.startswith("mpp_int8_gemm_mod_u8")
    # CPU fallback clears last_gemm_pso_name
    ctx.gemm(A, B, backend="cpu_neon")
    assert ctx.last_gemm_pso_name == ""


@requires_metal
def test_live_doctor_runtime_report():
    from metal_ozaki._abi import metal_lib

    rep = metal_ozaki.doctor(print_report=False)
    assert rep["metal_available"] is True
    assert isinstance(rep["openblas_available"], bool)
    assert isinstance(rep["openblas_has_lapack"], bool)
    assert isinstance(rep["accelerate_available"], bool)
    assert rep["auto_cpu_backend_dgemm_name"] in ("openblas", "accelerate", "cpu_neon")
    assert rep["auto_cpu_backend_solver_name"] in ("openblas", "accelerate", "cpu_neon")
    mlib = metal_lib()
    if hasattr(mlib, "ozaki_cpu_set_openblas_path") and abi._discover_openblas_dylib() is not None:
        assert rep["openblas_available"] is True
        assert rep["openblas_resolved_path"] is not None


def test_openblas_precedence_thread_limits_and_shared_state(tmp_path):
    """Run each loader configuration in a fresh interpreter."""
    from pathlib import Path

    build = abi._build_dir()
    for name in ("libmetal_ozaki_core.dylib", "libmetal_ozaki.dylib"):
        assert (build / name).is_file()
    library = abi._discover_scipy_openblas_dylib() or abi._discover_openblas_dylib()
    assert library and os.path.isfile(library)

    override, shared, relative = (tmp_path / f"{name}_openblas.dylib" for name in ("env", "shared", "relative"))
    for link in (override, shared, relative):
        link.symlink_to(library)

    env = os.environ.copy()
    for key in ("OZAKI_OPENBLAS_DYLIB", "OPENBLAS_DYLIB", "OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"):
        env.pop(key, None)
    env.update(OZAKI_BUILD_DIR=str(build), PYTHONPATH=str(Path(metal_ozaki.__file__).parents[1]),
               PYTHONOPTIMIZE=str(sys.flags.optimize))
    probe = Path(__file__).with_name("_openblas_probe.py")

    def run(case, expected=library, *, cwd=None, **settings):
        proc = subprocess.run([sys.executable, probe, case, expected], env={**env, **settings},
                              cwd=cwd, capture_output=True, text=True)
        assert proc.returncode == 0, f"{case} {settings}\n{proc.stdout}\n{proc.stderr}"

    run("override", override, OZAKI_OPENBLAS_DYLIB=str(override))
    run("clear", OZAKI_OPENBLAS_DYLIB="/nonexistent/bad_openblas.dylib")
    run("threads", OMP_NUM_THREADS="1")
    run("threads", GOTO_NUM_THREADS="1")
    run("programmatic")
    run("shared", shared)
    run("relative", cwd=tmp_path, OZAKI_OPENBLAS_DYLIB=relative.name)


@requires_metal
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
            check_bits(c_ref, c_blk)

        # Pre-write non-finite contract: late-tile NaN in C0 (beta != 0) leaves C bit-for-bit untouched.
        monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128")
        c_nan = C0.copy()
        c_nan[-1, -1] = np.nan
        c_snap = c_nan.copy()
        with pytest.raises(RuntimeError):
            ctx.gemm(A, B, alpha=1.0, beta=0.5, C=c_nan, s=16, backend="metal")
        check_bits(c_nan, c_snap)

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


@requires_metal
def test_blocked_dgemm_fused_timeline_truncation(monkeypatch):
    monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64")
    with MetalContext() as ctx:
        assert "rc == -3" in (ctx.gemm.__doc__ or "")
        check_blocked_timeline(monkeypatch, ctx.gemm, np.float64, s=16)


@requires_metal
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

    def run(profile, target):
        with MetalContext(profile=profile) as ctx:
            out, info = ctx.gemm(
                A, B, alpha=-0.75, beta=0.25, C=target, s=16,
                backend="metal", profile="fused", return_info=True,
            )
            assert out is target
            return info["profile"]

    perf = run("performance", C_perf)
    background = run("background", C_bg)
    check_background_workspace(perf, background, limit=0.5)
    check_bits(C_bg, C_perf)
