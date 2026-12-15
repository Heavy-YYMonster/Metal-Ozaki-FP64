"""End-to-end quantization, panel reuse and command-buffer boundaries."""

import math

import numpy as np
import pytest

import _oracle as c_oracle
import metal_ozaki as mo
from acceptance_arrays import alloc_page_aligned, page_size
from metal_ozaki import metal_is_available
from py_oracle import STANDARD_MODULI, f64_bits, ozaki_blas_exact_python

pytestmark = pytest.mark.skipif(not metal_is_available(), reason="Metal is unavailable")
FAST, ACCU = mo.OZAKI_SCALE_FAST, mo.OZAKI_SCALE_ACCU


def check_reference(ctx, a, b, *, s, scale=FAST, points=(), **options):
    ref, trace = c_oracle.dgemm_ref(a, b, s=s, scale_mode=scale, crt_mode=mo.OZAKI_CRT_EXACT_INT,
                              return_trace=True)
    c, info = ctx.dgemm(a, b, s=s, scale_mode=scale, backend="metal", return_info=True, **options)
    np.testing.assert_array_equal(c.view(np.uint64), ref.view(np.uint64))
    if points:
        rows, cols = map(sorted, map(set, zip(*points)))
        exact = ozaki_blas_exact_python(a[rows], b[:, cols], None, 1., 0., STANDARD_MODULI[:s],
                                        trace["mu_A"][rows], trace["nu_B"][cols])
        assert exact["range_violations"] == 0
        np.testing.assert_array_equal(c[np.ix_(rows, cols)].view(np.uint64),
                                      exact["C_quant_staged"].view(np.uint64))
    return c, info["profile"]


@pytest.mark.parametrize("shape", [(19, 23, 17), (37, 53, 71), (64, 64, 64)])
@pytest.mark.parametrize("s", [14, 16, 24])
@pytest.mark.parametrize("encoder", ["cpu", "gpu"])
def test_odd_and_aligned_shapes(ctx, shape, s, encoder):
    m, n, k = shape
    a = c_oracle.generate_matrix(m, k, c_oracle.OZAKI_DIST_PHI, 1., seed=31 + m + s)
    b = c_oracle.generate_matrix(k, n, c_oracle.OZAKI_DIST_PHI, 1., seed=47 + n + s)
    check_reference(ctx, a, b, s=s, scale=ACCU, encode_backend=encoder)


@pytest.mark.parametrize("scale", [FAST, ACCU])
def test_panel_slot_reuse(ctx, scale):
    rng = np.random.default_rng(20261126)
    a = rng.integers(-1024, 1025, size=(23, 1025)) / 1024
    b = rng.integers(-1024, 1025, size=(1025, 65)) / 1024
    a[0, :1024] = b[:1024, 0] = math.nextafter(2., 0.)
    a[0, 1024] = b[1024, 0] = 2.**-8
    a[11] = -0.
    b[:, 11] = 0.
    points = [(0, 0), (10, 64), (11, 0), (12, 11), (21, 7), (22, 64)]
    for rows, slots, encoder in [(0, 1, "gpu"), (11, 1, "gpu"), (11, 2, "cpu"), (11, 2, "gpu"), (0, 1, "gpu")]:
        _, p = check_reference(ctx, a, b, s=14, scale=scale, panel_rows=rows, slots=slots,
                                encode_backend=encoder, k_block_size=1024, points=points)
        assert p["actual_scale_backend"] == 1 and p["k_block_count"] == 2
        assert p["panel_count"] == (3 if rows else 1)


def test_subnormal_sign_and_floor_boundary(ctx):
    tiny = math.ulp(0.)
    large = np.finfo(np.float64).max
    edge = math.sqrt(float(math.prod(STANDARD_MODULI[:14]) // 2) * (1. - 1e-9))
    a = np.array([[math.nextafter(edge, 0.), 0., 0.], [math.nextafter(edge, math.inf), 0., 0.],
                  [tiny, -2 * tiny, 0.], [large, tiny, 0.], [-0., 0., -0.], [-tiny, 0., 0.]])
    b = np.array([[.5, tiny, 2.], [0., large, -1.], [0., 0., 0.]])
    c, p = check_reference(ctx, a, b, s=14, panel_rows=2, slots=2)
    assert 0 < p["fast_host_vectors"] < len(a) + b.shape[1]
    assert f64_bits(c[-1, 0]) == 1 << 63
    check_reference(ctx, np.array([[large, tiny]]), np.array([[0.], [1.]]), s=2, scale=ACCU)


@pytest.mark.parametrize("borrowed", [False, True])
def test_accu_wide_sum(ctx, borrowed):
    # Both paths must preserve a 2**32 + 1 coarse bound. Only a page-sized
    # view allows the 3D blocked path to perform scaling on device.
    k = 2**18 + (page_size() // 8 if borrowed else 1)
    a, b = alloc_page_aligned((1, k)), alloc_page_aligned((k, 1))
    a.fill(0.)
    a[0, :2**18] = math.nextafter(2., 0.)
    a[0, 2**18] = 2.**-8
    b[:] = a.T
    c, p = check_reference(ctx, a, b, s=2, scale=ACCU)
    assert p["actual_scale_backend"] == int(borrowed)
    assert f64_bits(c[0, 0]) == 0


@pytest.mark.parametrize(("s", "exponent"), [(10, -35), (11, -35), (14, -50), (15, -50)])
def test_sparse_overlap(ctx, s, exponent):
    t = math.ldexp(1., exponent)
    c, _ = check_reference(ctx, np.array([[1., t, 0.]]), np.array([[0.], [t], [1.]]), s=s, scale=ACCU)
    assert c[0, 0] == t * t


@pytest.mark.parametrize("phi", [0.5, 4., None])
def test_small_distributions(ctx, phi):
    if phi is None:
        a, b = c_oracle.generate_cancel_pair(7, 9, 32, seed=37)
    else:
        a = c_oracle.generate_matrix(7, 32, c_oracle.OZAKI_DIST_PHI, phi, seed=37)
        b = c_oracle.generate_matrix(32, 9, c_oracle.OZAKI_DIST_PHI, phi, seed=41)
    check_reference(ctx, a, b, s=16, scale=ACCU, panel_rows=3, slots=2, points=list(np.ndindex(7, 9)))


@pytest.mark.parametrize("scale", [FAST, ACCU])
@pytest.mark.parametrize("rows,slots", [(0, 1), (17, 2)])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_before_write_and_recovery(ctx, scale, rows, slots, bad):
    rng = np.random.default_rng(1234)
    for shape in ((64, 64), (33, 33)):
        a, b, c = [alloc_page_aligned(shape) for _ in range(3)]
        a[:], b[:] = rng.uniform(-1., 1., (2, *shape))
        c.fill(42.25)
        for operand in (a, b):
            for pos in (0, -1):
                held = operand.flat[pos]
                operand.flat[pos] = bad
                with pytest.raises(RuntimeError):
                    ctx.gemm(a, b, C=c, scale_mode=scale, backend="metal", panel_rows=rows, slots=slots)
                assert np.all(c == 42.25)
                operand.flat[pos] = held
        check_reference(ctx, a, b, s=16, scale=scale, panel_rows=rows, slots=slots)


@pytest.mark.parametrize("rows,slots", [(0, 1), (17, 2)])
@pytest.mark.parametrize("scale_backend", ["cpu", "gpu"])
def test_aligned_views_and_alias_rejection(ctx, rows, slots, scale_backend):
    rng = np.random.default_rng(72)
    x, y = rng.uniform(-1., 1., (2, 64, 64))
    sizes = []
    for offset in (0, 1):
        a, b, c = [alloc_page_aligned((4097,))[offset:offset + 4096].reshape(64, 64) for _ in range(3)]
        a[:], b[:] = x, y
        c.fill(np.nan)
        _, p = check_reference(ctx, a, b, s=14, C=c, panel_rows=rows, slots=slots, scale_backend=scale_backend)
        sizes.append(p["workspace_bytes"])
        with pytest.raises((RuntimeError, ValueError)):
            ctx.gemm(a, b, C=a, backend="metal", panel_rows=rows, slots=slots, scale_backend=scale_backend)
        np.testing.assert_array_equal(a.view(np.uint64), x.view(np.uint64))
    assert sizes[0] < sizes[1]


def test_stage_serialization_trim_and_close():
    rng = np.random.default_rng(99)
    a = rng.uniform(-1., 1., size=(96, 128))
    b = rng.uniform(-1., 1., size=(128, 96))
    with mo.MetalContext() as ctx:
        for mode in ("fused", "stages"):
            _, p = check_reference(ctx, a, b, s=14, panel_rows=16, slots=2, profile=mode)
            assert p["panel_count"] == 6 and p["slot_count"] == 2
            assert p["gemm_wall_ms"] <= p["native_total_ms"]
            if mode == "stages" and p["gpu_timestamps_available"]:
                events = [e for e in p["events"] if e["source"] == "gpu_command_buffer"]
                assert events and all(x["end_ms"] <= y["start_ms"] + .001 for x, y in zip(events, events[1:]))
        ctx.trim_workspace()
        _, small = check_reference(ctx, a[:4, :4], b[:4, :4], s=14)
        assert 0 < small["workspace_reserved_bytes"] < p["workspace_reserved_bytes"]
    ctx.close()
    with pytest.raises(RuntimeError, match="closed"):
        ctx.trim_workspace()
    with pytest.raises(RuntimeError, match="closed"):
        ctx.gemm(a, b)
