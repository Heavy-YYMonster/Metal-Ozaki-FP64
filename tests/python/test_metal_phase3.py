"""Independent Phase 3 scaling, panel invariance, and CRT dispatch regressions."""

from fractions import Fraction
import ctypes
import math
import os

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki import _metal_profile as profile_abi
from metal_ozaki._lib import (
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
)
from metal_ozaki.metal import MetalContext, metal_is_available, metal_lib
from py_oracle import STANDARD_MODULI, f64_bits


pytestmark = pytest.mark.skipif(not metal_is_available(), reason="Metal GPU unavailable")


@pytest.fixture(scope="module")
def ctx():
    return MetalContext()


def assert_independent_points(a, b, c, samples, points, s):
    moduli = STANDARD_MODULI[:s]
    p = math.prod(moduli)
    weights = [p // m * pow(p // m, -1, m) for m in moduli]
    for sample_index, (i, j) in enumerate(points):
        mu = samples["mu"][sample_index]
        nu = samples["nu"][sample_index]
        sa, sb = Fraction(2)**mu, Fraction(2)**nu
        ai = [int(Fraction(float(value)) * sa) for value in a[i]]
        bi = [int(Fraction(float(value)) * sb) for value in b[:, j]]
        terms = [x * y for x, y in zip(ai, bi, strict=True)]
        z = sum(terms)
        assert 2 * sum(abs(term) for term in terms) < p

        rem = samples["remainders"][sample_index]
        assert rem == [z % m for m in moduli]
        residue_integer = sum(r * w for r, w in zip(rem, weights, strict=True)) % p
        assert (residue_integer if 2 * residue_integer < p else residue_integer - p) == z
        try:
            rounded = float(Fraction(z) / (sa * sb))
        except OverflowError:
            rounded = math.inf if z > 0 else -math.inf
        assert f64_bits(c[i, j]) == f64_bits(rounded)


@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_phase3_scale_and_panel_slot_reuse(ctx, scale_mode):
    h, n, k, s = 11, 65, 1025, 14
    m = 2 * h + 1
    rng = np.random.default_rng(20261126)
    a = rng.integers(-1024, 1025, size=(m, k)).astype(np.float64) / 1024
    b = rng.integers(-1024, 1025, size=(k, n)).astype(np.float64) / 1024
    # Every coarse product in the first K block is 128**2, and the tail contributes 1.
    a[0, :1024] = b[:1024, 0] = math.nextafter(2.0, 0.0)
    a[0, 1024] = b[1024, 0] = 2.0**-8
    a[h, :] = -0.0
    b[:, h] = 0.0
    points = [(0, 0), (h - 1, n - 1), (h, 0), (h + 1, h), (2 * h - 1, 7), (m - 1, n - 1)]
    ref, trace = metal_ozaki.dgemm_ref(a, b, s=s, scale_mode=scale_mode,
                                  crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True)

    # Alternate schedules and host/device encoders on one context, including the
    # last panel reusing slot 0 after the first panel is consumed.
    for panel_rows, slots, encode_backend in [(0, 1, "gpu"), (h, 1, "gpu"),
                                        (h, 2, "cpu"), (h, 2, "gpu"), (0, 1, "gpu")]:
        c, info = ctx.dgemm_phase3(a, b, s=s, scale_mode=scale_mode, panel_rows=panel_rows,
                                  slots=slots, scale_backend="gpu", encode_backend=encode_backend,
                                  k_block_size=1024, points=points)
        assert info["actual_scale_backend"] == 1
        assert info["panel_count"] == (3 if panel_rows else 1)
        assert info["k_block_count"] == 2
        assert np.array_equal(c.view(np.uint64), ref.view(np.uint64))
        samples = info["samples"]
        assert samples["mu"] == [trace["mu_A"][i] for i, _ in points]
        assert samples["nu"] == [trace["nu_B"][j] for _, j in points]
        assert_independent_points(a, b, c, samples, points, s)


def test_phase3_fast_preserves_wide_exponents_and_floor_boundary(ctx):
    s = 14
    tiny = math.ldexp(1.0, -1074)
    largest = float(np.finfo(np.float64).max)
    p_half = math.prod(STANDARD_MODULI[:s]) // 2
    boundary = math.sqrt(float(p_half) * (1.0 - 1e-9))
    a = np.array([
        [math.nextafter(boundary, 0.0), 0.0, 0.0],
        [math.nextafter(boundary, math.inf), 0.0, 0.0],
        [tiny, -2 * tiny, 0.0],
        [largest, tiny, 0.0],
        [-0.0, 0.0, -0.0],
        [-tiny, 0.0, 0.0],
    ])
    b = np.array([[0.5, tiny, 2.0], [0.0, largest, -1.0], [0.0, 0.0, 0.0]])
    points = [(i, j) for i in range(a.shape[0]) for j in range(b.shape[1])]
    c, info = ctx.dgemm_phase3(a, b, s=s, panel_rows=2, slots=2, scale_backend="gpu", points=points)
    ref, trace = metal_ozaki.dgemm_ref(a, b, s=s, crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True)
    assert info["actual_scale_backend"] == 1
    assert 0 < info["fast_host_vectors"] < a.shape[0] + b.shape[1]
    assert np.array_equal(c.view(np.uint64), ref.view(np.uint64))
    assert info["samples"]["mu"] == [trace["mu_A"][i] for i, _ in points]
    assert info["samples"]["nu"] == [trace["nu_B"][j] for _, j in points]
    assert_independent_points(a, b, c, info["samples"], points, s)
    assert f64_bits(c[-1, 0]) == 0x8000000000000000


def test_phase3_accu_rounds_nonzero_coarse_subnormal_up(ctx):
    a = np.array([[np.finfo(np.float64).max, math.ldexp(1.0, -1074)]])
    b = np.array([[0.0], [1.0]])
    c, info = ctx.dgemm_phase3(a, b, s=2, scale_mode=OZAKI_SCALE_ACCU,
                              scale_backend="gpu", points=[(0, 0)])
    assert info["actual_scale_backend"] == 1
    # The coarse operands are [128,1] and [0,64], with U=64.
    assert info["samples"]["mu"] == [-1013]
    assert info["samples"]["nu"] == [10]
    assert_independent_points(a, b, c, info["samples"], [(0, 0)], 2)


def test_phase3_accu_wide_sum_past_uint32(ctx):
    k = 2**18 + 1
    almost_two = math.nextafter(2.0, 0.0)
    a, b = np.full((1, k), almost_two), np.full((k, 1), almost_two)
    a[0, -1] = b[-1, 0] = 2.0**-8
    points = [(0, 0)]
    c, info = ctx.dgemm_phase3(a, b, s=2, scale_mode=OZAKI_SCALE_ACCU,
                              scale_backend="gpu", points=points)
    assert info["actual_scale_backend"] == 1
    # The accumulated bound is 2**32 + 1, requiring a wide accumulator.
    assert info["samples"]["mu"] == [-3]
    assert info["samples"]["nu"] == [-3]
    assert info["samples"]["remainders"] == [[0, 0]]
    assert f64_bits(c[0, 0]) == 0


@pytest.mark.parametrize(("s", "requested", "effective", "exponent"), [
    (10, OZAKI_CRT_FIXED_MOD1_96, OZAKI_CRT_FIXED_MOD1_96, -35),
    (11, OZAKI_CRT_FIXED_MOD1_96, OZAKI_CRT_LIMB16, -35),
    (14, OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_FIXED_MOD1_128, -50),
    (15, OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_LIMB16, -50),
])
def test_phase3_fixed_point_modes_cross_the_actual_safety_bound(ctx, s, requested, effective, exponent):
    t = math.ldexp(1.0, exponent)
    a, b = np.array([[1.0, t, 0.0]]), np.array([[0.0], [t], [1.0]])
    c, info = ctx.dgemm_phase3(a, b, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=requested,
                              scale_backend="gpu", points=[(0, 0)])
    assert info["actual_scale_backend"] == 1
    assert info["actual_crt_mode"] == effective
    assert f64_bits(c[0, 0]) == f64_bits(math.ldexp(1.0, 2 * exponent))
    assert_independent_points(a, b, c, info["samples"], [(0, 0)], s)


def test_phase3_context_reusable_after_rejected_input(ctx):
    a = np.array([[1.25, -3.5], [7.0, 13.0], [0.0, -2.0]])
    b = np.array([[3.0, 3.5, 1.0], [6.5, 0.0, 5.0]])
    options = {"panel_rows": 1, "slots": 2, "scale_backend": "gpu"}
    before, _ = ctx.dgemm_phase3(a, b, **options)
    invalid = a.copy()
    invalid[-1, -1] = np.inf
    with pytest.raises(RuntimeError):
        ctx.dgemm_phase3(invalid, b, **options)
    after, _ = ctx.dgemm_phase3(a, b, **options)
    assert np.array_equal(before.view(np.uint64), after.view(np.uint64))


def test_materialized_and_fused_replays_keep_block_tail_and_residues(ctx):
    rng = np.random.default_rng(31)
    a = rng.integers(-128, 128, (2, 23, 1025), dtype=np.int8)
    b = rng.integers(-128, 128, (2, 49, 1025), dtype=np.int8)
    a[0, 0], b[0, 0] = -128, -128
    a[0, 0, -1], b[0, 0, -1] = 1, 1
    moduli = (255, 251)
    expected = (a.astype(np.int64) @ b.astype(np.int64).transpose(0, 2, 1))
    expected %= np.asarray(moduli)[:, None, None]
    for kind in ("mod_i32", "mod_u8"):
        actual, stats = ctx.phase3_baseline(a, b, moduli, kind=kind, panel_rows=11, slots=2,
                                             k_block_size=1024, return_remainders=True)
        assert stats["k_block_count"] == 2
        assert stats["panel_count"] == 3
        assert np.array_equal(actual, expected)

    # The two slots may execute simultaneously. Reconstruct the time occupied
    # by GEMM from all device intervals, independent of retirement order.
    _, stats = ctx.phase3_baseline(a, b, moduli, panel_rows=3, slots=2, profile="fused")
    if stats["gpu_timestamps_available"]:
        intervals = sorted((e["start_ms"], e["end_ms"]) for e in stats["events"]
                           if e["stage"] == "gemm_raw" and e["source"] == "gpu_command_buffer")
        assert len(intervals) == stats["panel_count"]
        end_seen = float("-inf")
        occupied = 0
        for begin, end in intervals:
            occupied += max(0, end - max(end_seen, begin))
            end_seen = max(end, end_seen)
        assert stats["gemm_gpu_ms"] == pytest.approx(occupied, abs=1e-5)
        assert stats["gemm_gpu_sum_ms"] == pytest.approx(sum(end - begin for begin, end in intervals), abs=1e-5)


@pytest.mark.parametrize("distribution", ["hpl", "wide", "cancellation"])
def test_small_distributions_every_element(ctx, distribution):
    m, n, k, s = 7, 9, 32, 16
    if distribution == "cancellation":
        a, b = metal_ozaki.generate_cancel_pair(m, n, k, seed=37)
    else:
        phi = 0.5 if distribution == "hpl" else 4.0
        a = metal_ozaki.generate_matrix(m, k, metal_ozaki.OZAKI_DIST_PHI, phi, seed=37)
        b = metal_ozaki.generate_matrix(k, n, metal_ozaki.OZAKI_DIST_PHI, phi, seed=41)
    points = list(np.ndindex(m, n))
    c, info = ctx.dgemm_phase3(a, b, s=s, scale_backend="gpu", scale_mode=OZAKI_SCALE_ACCU,
                               panel_rows=3, slots=2, points=points)
    reference = metal_ozaki.dgemm_ref(a, b, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_EXACT_INT)
    assert np.array_equal(c.view(np.uint64), reference.view(np.uint64))
    assert_independent_points(a, b, c, info["samples"], points, s)


def _alloc_aligned_and_unaligned(shape, *, page_size=None):
    """Return (aligned_view, unaligned_view, backing_refs) for float64 arrays."""
    ps = page_size or os.sysconf("SC_PAGESIZE")
    nbytes = int(np.prod(shape)) * 8
    raw_al = np.empty(nbytes + ps, dtype=np.uint8)
    off_al = (-raw_al.ctypes.data) % ps
    aligned = raw_al[off_al : off_al + nbytes].view(np.float64).reshape(shape)

    raw_un = np.empty(nbytes + ps + 8, dtype=np.uint8)
    off_un = ((-raw_un.ctypes.data) % ps) + 8
    unaligned = raw_un[off_un : off_un + nbytes].view(np.float64).reshape(shape)

    assert aligned.ctypes.data % ps == 0
    assert unaligned.ctypes.data % ps != 0
    return aligned, unaligned, (raw_al, raw_un)


def test_phase3_nocopy_page_aligned_unaligned_and_overlap():
    page_size = os.sysconf("SC_PAGESIZE")
    # 64x64 float64 = 32768 B (exact multiple of 16 KiB and 4 KiB page sizes).
    m, n, k, s = 64, 64, 64, 14
    assert (m * k * 8) % page_size == 0
    a_al, a_un, _ra = _alloc_aligned_and_unaligned((m, k), page_size=page_size)
    b_al, b_un, _rb = _alloc_aligned_and_unaligned((k, n), page_size=page_size)
    c_al, c_un, _rc = _alloc_aligned_and_unaligned((m, n), page_size=page_size)
    rng = np.random.default_rng(20261127)
    a_src = rng.uniform(-2.0, 2.0, size=(m, k))
    b_src = rng.uniform(-2.0, 2.0, size=(k, n))
    a_al[:] = a_src
    a_un[:] = a_src
    b_al[:] = b_src
    b_un[:] = b_src
    ref = metal_ozaki.dgemm_ref(a_src, b_src, s=s, scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT)

    with MetalContext() as local_ctx:
        ptr = ctypes.POINTER(ctypes.c_double)
        for panel_rows, slots in ((0, 1), (17, 2)):
            for scale_backend in ("gpu", "cpu"):
                opts, timing_al = profile_abi.setup(m, panel_rows, slots, scale_backend, "gpu", 0, False)
                c_al.fill(np.nan)
                rc_al = metal_lib().ozaki_metal_dgemm_profile(
                    local_ctx._ptr, m, n, k,
                    a_al.ctypes.data_as(ptr), b_al.ctypes.data_as(ptr), c_al.ctypes.data_as(ptr),
                    s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, ctypes.byref(opts), None, None,
                    ctypes.byref(timing_al),
                )
                assert rc_al == 0
                assert np.array_equal(c_al.view(np.uint64), ref.view(np.uint64))

                opts_u, timing_un = profile_abi.setup(m, panel_rows, slots, scale_backend, "gpu", 0, False)
                c_un.fill(np.nan)
                rc_un = metal_lib().ozaki_metal_dgemm_profile(
                    local_ctx._ptr, m, n, k,
                    a_un.ctypes.data_as(ptr), b_un.ctypes.data_as(ptr), c_un.ctypes.data_as(ptr),
                    s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, ctypes.byref(opts_u), None, None,
                    ctypes.byref(timing_un),
                )
                assert rc_un == 0
                assert np.array_equal(c_un.view(np.uint64), ref.view(np.uint64))
                # Page-aligned NoCopy avoids allocating A/B/C staging buffers.
                assert timing_al.workspace_bytes < timing_un.workspace_bytes

        # Overlapping C == A on page-aligned buffers must fall back safely from NoCopy C.
        for panel_rows, slots in ((0, 1), (17, 2)):
            a_inplace, _, _ri = _alloc_aligned_and_unaligned((m, k), page_size=page_size)
            a_inplace[:] = a_src
            opts, timing = profile_abi.setup(m, panel_rows, slots, "gpu", "gpu", 0, False)
            rc = metal_lib().ozaki_metal_dgemm_profile(
                local_ctx._ptr, m, n, k,
                a_inplace.ctypes.data_as(ptr), b_al.ctypes.data_as(ptr), a_inplace.ctypes.data_as(ptr),
                s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, ctypes.byref(opts), None, None,
                ctypes.byref(timing),
            )
            assert rc == 0
            assert np.array_equal(a_inplace.view(np.uint64), ref.view(np.uint64))


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
@pytest.mark.parametrize("schedule", [(0, 1), (17, 2)])
def test_phase3_gpu_scaling_nonfinite_rejection(ctx, bad_val, scale_mode, schedule):
    panel_rows, slots = schedule
    # Test both page-aligned (NoCopy) 64x64 and unaligned small shapes.
    m, n, k = 64, 64, 64
    a_al, _, _ra = _alloc_aligned_and_unaligned((m, k))
    b_al, _, _rb = _alloc_aligned_and_unaligned((k, n))
    c_al, _, _rc = _alloc_aligned_and_unaligned((m, n))
    rng = np.random.default_rng(1234)
    a_base = rng.uniform(-1.0, 1.0, size=(m, k))
    b_base = rng.uniform(-1.0, 1.0, size=(k, n))
    sentinel = np.full((m, n), 42.25, dtype=np.float64)
    ptr = ctypes.POINTER(ctypes.c_double)

    for target, pos in (("A", (0, 0)), ("A", (m - 1, k - 1)), ("B", (0, 0)), ("B", (k - 1, n - 1))):
        a_al[:] = a_base
        b_al[:] = b_base
        if target == "A":
            a_al[pos] = bad_val
        else:
            b_al[pos] = bad_val

        # Python API rejects identically to metal_ozaki.dgemm_ref.
        with pytest.raises(RuntimeError):
            metal_ozaki.dgemm_ref(a_al, b_al, s=14, scale_mode=scale_mode)
        with pytest.raises(RuntimeError):
            ctx.dgemm_phase3(a_al, b_al, s=14, scale_mode=scale_mode,
                             panel_rows=panel_rows, slots=slots, scale_backend="gpu")

        # Direct C call verifies rc == -1 and C is completely untouched before returning.
        c_al[:] = sentinel
        opts, timing = profile_abi.setup(m, panel_rows, slots, "gpu", "gpu", 0, False)
        rc = metal_lib().ozaki_metal_dgemm_profile(
            ctx._ptr, m, n, k,
            a_al.ctypes.data_as(ptr), b_al.ctypes.data_as(ptr), c_al.ctypes.data_as(ptr),
            14, scale_mode, OZAKI_CRT_LIMB16, ctypes.byref(opts), None, None,
            ctypes.byref(timing),
        )
        assert rc == -1
        assert np.array_equal(c_al.view(np.uint64), sentinel.view(np.uint64))

    # Also verify unaligned small shapes (non-NoCopy fallback path) under GPU scaling.
    a_sm, b_sm = rng.uniform(-1.0, 1.0, size=(23, 29)), rng.uniform(-1.0, 1.0, size=(29, 19))
    for target in ("A", "B"):
        a_bad, b_bad = a_sm.copy(), b_sm.copy()
        if target == "A":
            a_bad[-1, -1] = bad_val
        else:
            b_bad[-1, -1] = bad_val
        with pytest.raises(RuntimeError):
            ctx.dgemm_phase3(a_bad, b_bad, s=14, scale_mode=scale_mode,
                             panel_rows=panel_rows, slots=slots, scale_backend="gpu")

    # Context remains clean and produces bit-exact output on subsequent valid input.
    c_ok, info = ctx.dgemm_phase3(a_base, b_base, s=14, scale_mode=scale_mode,
                                  panel_rows=panel_rows, slots=slots, scale_backend="gpu")
    ref = metal_ozaki.dgemm_ref(a_base, b_base, s=14, scale_mode=scale_mode, crt_mode=OZAKI_CRT_EXACT_INT)
    assert info["actual_scale_backend"] == 1
    assert np.array_equal(c_ok.view(np.uint64), ref.view(np.uint64))


def test_phase3_trim_workspace_and_context_manager():
    rng = np.random.default_rng(77)
    a_big = rng.uniform(-1.0, 1.0, size=(129, 129))
    b_big = rng.uniform(-1.0, 1.0, size=(129, 129))
    a_small = rng.uniform(-1.0, 1.0, size=(4, 4))
    b_small = rng.uniform(-1.0, 1.0, size=(4, 4))

    with MetalContext() as local_ctx:
        _, stats_big = local_ctx.dgemm_phase3(
            a_big, b_big, s=14, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu"
        )
        assert stats_big["workspace_reserved_bytes"] > 0
        local_ctx.trim_workspace()
        c_small, stats_small = local_ctx.dgemm_phase3(
            a_small, b_small, s=14, scale_mode=OZAKI_SCALE_FAST, scale_backend="gpu"
        )
        ref_small = metal_ozaki.dgemm_ref(a_small, b_small, s=14, crt_mode=OZAKI_CRT_EXACT_INT)
        assert np.array_equal(c_small.view(np.uint64), ref_small.view(np.uint64))
        assert 0 < stats_small["workspace_reserved_bytes"] < stats_big["workspace_reserved_bytes"]

    # After context-manager exit, close() is idempotent and calls raise RuntimeError.
    local_ctx.close()
    with pytest.raises(RuntimeError, match="closed"):
        local_ctx.trim_workspace()
    with pytest.raises(RuntimeError, match="closed"):
        local_ctx.dgemm(a_small, b_small, s=14)
    with pytest.raises(RuntimeError, match="closed"):
        local_ctx.dgemm_phase3(a_small, b_small, s=14)


def test_phase3_slots2_wall_union_and_split_stage_serialization(ctx):
    rng = np.random.default_rng(99)
    a_mod = rng.integers(-64, 64, size=(4, 96, 128), dtype=np.int8)
    b_mod = rng.integers(-64, 64, size=(4, 96, 128), dtype=np.int8)
    _, base_stats = ctx.phase3_baseline(
        a_mod, b_mod, (256, 255, 253, 251), kind="mod_u8", panel_rows=16, slots=2, profile="fused"
    )
    assert base_stats["panel_count"] == 6
    assert base_stats["slot_count"] == 2
    assert base_stats["gemm_wall_ms"] <= base_stats["native_total_ms"]

    a = rng.uniform(-1.0, 1.0, size=(96, 128))
    b = rng.uniform(-1.0, 1.0, size=(128, 96))
    c, stage_stats = ctx.dgemm_phase3(
        a, b, s=14, panel_rows=16, slots=2, scale_backend="gpu", profile="stages"
    )
    ref = metal_ozaki.dgemm_ref(a, b, s=14, crt_mode=OZAKI_CRT_EXACT_INT)
    assert np.array_equal(c.view(np.uint64), ref.view(np.uint64))
    assert stage_stats["gemm_wall_ms"] <= stage_stats["native_total_ms"]
    if stage_stats["gpu_timestamps_available"]:
        gpu_events = [
            e for e in stage_stats["events"] if e["source"] == "gpu_command_buffer"
        ]
        assert len(gpu_events) > 0
        for prev, cur in zip(gpu_events, gpu_events[1:]):
            assert prev["end_ms"] <= cur["start_ms"] + 1e-3


def test_phase3_rejects_bool_parameters(ctx):
    for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(TypeError):
            profile_abi.bounded_int(bad_bool, "s", 0, 24)

    a = np.ones((2, 2), dtype=np.float64)
    b = np.ones((2, 2), dtype=np.float64)
    for kw in (
        {"s": True},
        {"scale_mode": True},
        {"crt_mode": False},
        {"panel_rows": True},
        {"slots": True},
        {"k_block_size": True},
    ):
        with pytest.raises(TypeError):
            ctx.dgemm_phase3(a, b, **kw)

    for kw in (
        {"s": True},
        {"scale_mode": False},
        {"crt_mode": True},
        {"pipe_mode": True},
        {"k_block_size": False},
    ):
        with pytest.raises(TypeError):
            ctx.dgemm(a, b, **kw)

    a_mod = np.ones((1, 2, 2), dtype=np.int8)
    b_mod = np.ones((1, 2, 2), dtype=np.int8)
    for kw in ({"panel_rows": True}, {"slots": True}, {"k_block_size": True}):
        with pytest.raises(TypeError):
            ctx.phase3_baseline(a_mod, b_mod, (255,), **kw)

    # Audit regression-v1 regressions: numeric-bool timeline equality, bool points, non-bool return_remainders
    for bad_mode in (0, 1, 0.0, 1.0, 1 + 0j):
        with pytest.raises(ValueError):
            profile_abi.setup(4, 0, 1, "cpu", "gpu", 0, bad_mode)
    with pytest.raises(ValueError):
        profile_abi.sample_buffers([[True, 0]], 4, 4, 16)
    with pytest.raises(ValueError):
        profile_abi.sample_buffers(np.array([[True, False]], dtype=np.bool_), 4, 4, 16)
    with pytest.raises(TypeError):
        ctx.phase3_baseline(a_mod, b_mod, (255,), kind="mod_u8", return_remainders="false")  # type: ignore[arg-type]
