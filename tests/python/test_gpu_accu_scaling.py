"""GPU ACCU scaling (single-CB, standalone, 3D blocked, multi-K-block u64, and CPU fallback) tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

import _oracle as c_oracle
from _gemm_checks import check_bits, check_nonfinite
from acceptance_numerics import ulp_distance
from metal_ozaki._abi import (
    OZAKI_BACKEND_METAL,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_LIMB16,
    OZAKI_SCALE_ACCU,
)
from metal_ozaki import MetalContext, metal_is_available
from acceptance_arrays import alloc_page_aligned
from py_oracle import STANDARD_MODULI, ozaki_blas_exact_python

pytestmark = pytest.mark.skipif(
    not metal_is_available(),
    reason="libmetal_ozaki.dylib Metal BLAS unavailable",
)


def _make_distribution(
    dist: str,
    m: int,
    n: int,
    k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        A = rng.uniform(-1.0, 1.0, size=(m, k))
        B = rng.uniform(-1.0, 1.0, size=(k, n))
    elif dist == "hpl":
        # HPL-style uniform [-0.5, 0.5] with diagonally prominent entries
        A = rng.uniform(-0.5, 0.5, size=(m, k))
        B = rng.uniform(-0.5, 0.5, size=(k, n))
        d = min(m, k)
        for i in range(d):
            A[i, i] += 2.0
    elif dist == "wide_phi4":
        # Wide dynamic range (phi = 4.0 -> log2 exponent spread ~ 4*N(0,1))
        ea = rng.normal(0.0, 4.0, size=(m, k))
        eb = rng.normal(0.0, 4.0, size=(k, n))
        A = rng.uniform(-1.0, 1.0, size=(m, k)) * np.exp2(np.clip(ea, -40.0, 40.0))
        B = rng.uniform(-1.0, 1.0, size=(k, n)) * np.exp2(np.clip(eb, -40.0, 40.0))
    elif dist == "cancel":
        # Near-cancelling pairs stressing full CRT precision
        base = rng.uniform(-1.0, 1.0, size=(m, k))
        B = rng.uniform(-1.0, 1.0, size=(k, n))
        A = base.copy()
        if k >= 2:
            half = k // 2
            A[:, :half] = 1.0 + rng.uniform(-1e-8, 1e-8, size=(m, half))
            A[:, half : 2 * half] = -(1.0 + rng.uniform(-1e-8, 1e-8, size=(m, half)))
            B[:half, :] = 1.0 + rng.uniform(-1e-8, 1e-8, size=(half, n))
            B[half : 2 * half, :] = 1.0 + rng.uniform(-1e-8, 1e-8, size=(half, n))
    else:
        raise ValueError(f"Unknown dist {dist!r}")
    C0 = rng.uniform(-1.0, 1.0, size=(m, n))
    return A, B, C0


def _trace(a, b, s):
    """Compute reference shifts with the C11 exact-integer path."""
    return c_oracle.dgemm_ref(
        a, b, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True
    )


def _check_fraction(a, b, c0, got, alpha, beta, s, trace, *extra):
    """Check corners, center and boundary samples against exact quantized arithmetic."""
    m, n = c0.shape
    points = [(0, 0), (0, n - 1), (m - 1, 0), (m - 1, n - 1), (m // 2, n // 2), *extra]
    rows = sorted({i for i, _ in points})
    cols = sorted({j for _, j in points})
    moduli = STANDARD_MODULI[:s]
    oracle = ozaki_blas_exact_python(
        np.ascontiguousarray(a[rows, :]), np.ascontiguousarray(b[:, cols]),
        np.ascontiguousarray(c0[np.ix_(rows, cols)]), alpha, beta, moduli,
        [int(trace["mu_A"][i]) for i in rows], [int(trace["nu_B"][j]) for j in cols],
    )
    assert oracle["range_violations"] == 0
    modulus = math.prod(moduli)
    for i, j in points:
        cell = rows.index(i), cols.index(j)
        assert 2 * abs(oracle["Z_mat"][cell]) < modulus, f"CRT wrap at ({i}, {j})"
        expected = oracle["C_quant_staged"][cell]
        assert ulp_distance(got[i, j], expected) == 0, f"at ({i}, {j})"


def _gpu_events(profile):
    return [ev for ev in profile["events"] if ev["source"] != "cpu_wall"]


def _check_gpu(ctx, a, b, dest, reference, *, s, **options):
    """Check the supplied output buffer as well as the chosen scale backend."""
    if dest is not None:
        options["C"] = dest
    out, info = ctx.gemm(a, b, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu",
                         backend="metal", return_info=True, **options)
    assert dest is None or out is dest
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
    assert info["actual_s"] == s
    assert info["profile"]["actual_scale_backend"] == 1
    check_bits(out, reference)
    return info["profile"]


def _check_product(ctx, a, b, c0, s, trace, alpha, beta, *extra, fused=False, standalone=False):
    reference = c0.copy()
    c_oracle.dgemm_blas_ref(a, b, C=reference, s=s, alpha=alpha, beta=beta,
                            scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16)
    dest = c0.copy()
    options = {"profile": "fused"} if fused else {}
    profile = _check_gpu(ctx, a, b, dest, reference, s=s, alpha=alpha, beta=beta, **options)
    if fused:
        assert [ev["stage"] for ev in _gpu_events(profile)] == ["gpu_panel"]
    _check_fraction(a, b, c0, dest, alpha, beta, s, trace, *extra)
    if standalone:
        _check_gpu(ctx, a, b, c0.copy(), reference, s=s, alpha=alpha, beta=beta, profile="stages")
    return dest


def _check_standalone(ctx, a, b, s):
    """The stages profile forces scaling into a separate command buffer."""
    reference, trace = _trace(a, b, s)
    _check_gpu(ctx, a, b, None, reference, s=s, profile="stages")
    return trace


@pytest.mark.parametrize("dist", ["uniform", "hpl", "wide_phi4", "cancel"])
@pytest.mark.parametrize("shape", [(19, 23, 29), (37, 53, 71), (64, 48, 96)])
def test_gpu_accu_single_cb_and_standalone_parity(ctx, dist, shape):
    m, n, k = shape
    a, b, c0 = _make_distribution(dist, m, n, k, seed=9100 + m * 31 + n * 7 + k)
    trace = _check_standalone(ctx, a, b, 16)
    for alpha, beta in [(1.0, 0.0), (-1.0, 1.0), (0.1, 0.3)]:
        _check_product(ctx, a, b, c0, 16, trace, alpha, beta, (3, 5), fused=True, standalone=True)


def _check_blocked(ctx, monkeypatch, a, b, c0, s, trace):
    """Use page-aligned NoCopy buffers and force four 64-row panels."""
    pa, pb, pc = [alloc_page_aligned(x.shape) for x in (a, b, c0)]
    pa[:], pb[:], pc[:] = a, b, c0
    reference = c0.copy()
    alpha, beta = -0.375, 1.25
    c_oracle.dgemm_blas_ref(a, b, C=reference, alpha=alpha, beta=beta, s=s,
                            scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16)
    if ctx is None:
        monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64")
        with MetalContext(profile="background") as background:
            assert background.profile == "background"
            profile = _check_gpu(background, pa, pb, pc, reference, s=s, alpha=alpha, beta=beta)
    else:
        with monkeypatch.context() as patch:
            patch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64")
            profile = _check_gpu(ctx, pa, pb, pc, reference, s=s, alpha=alpha, beta=beta)
    assert profile["panel_rows"] == 64
    assert profile["panel_count"] == 4
    _check_fraction(a, b, c0, pc, alpha, beta, s, trace, (63, 64))


@pytest.mark.parametrize("dist", ["uniform", "wide_phi4"])
def test_gpu_accu_3d_blocked_parity(ctx, monkeypatch, dist):
    a, b, c0 = _make_distribution(dist, 128, 128, 128, seed=9400 + (1 if dist == "uniform" else 2))
    _, trace = _trace(a, b, 16)
    _check_blocked(ctx, monkeypatch, a, b, c0, 16, trace)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_gpu_accu_all_8_layouts_single_cb(ctx, order, trans_a, trans_b):
    a, b, c0 = _make_distribution("wide_phi4", 27, 35, 43, seed=7701)
    pa = (a.T if trans_a else a).copy(order=order)
    pb = (b.T if trans_b else b).copy(order=order)
    dest, reference = c0.copy(order=order), c0.copy(order=order)
    alpha, beta = -0.375, 0.625
    options = dict(alpha=alpha, beta=beta, trans_a=trans_a, trans_b=trans_b, order=order, s=16)
    c_oracle.dgemm_blas_ref(pa, pb, C=reference, scale_mode=OZAKI_SCALE_ACCU,
                            crt_mode=OZAKI_CRT_LIMB16, **options)
    _check_gpu(ctx, pa, pb, dest, reference, **options)
    _, trace = _trace(a, b, 16)
    _check_fraction(a, b, c0, dest, alpha, beta, 16, trace)


@pytest.mark.parametrize("k", [1025, 1536, 2050])
def test_gpu_accu_multi_k_block_uint64_path(ctx, k):
    """K exceeds the 1024 safe block size on M2."""
    a, b, c0 = _make_distribution("wide_phi4", 37, 51, k, seed=5500 + k)
    trace = _check_standalone(ctx, a, b, 16)
    for alpha, beta in [(1.0, 0.0), (0.1, -0.5)]:
        _check_product(ctx, a, b, c0, 16, trace, alpha, beta)


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("source", ["A", "B", "C0"])
@pytest.mark.parametrize("k", [64, 1536])
@pytest.mark.parametrize("order", ["C", "F"])
def test_gpu_accu_prewrite_nonfinite_contract(ctx, bad_val, source, k, order):
    m, n = 17, 21
    rng = np.random.default_rng(6600 + k)
    a, b, c0 = [rng.uniform(-1.0, 1.0, shape).copy(order=order)
                for shape in ((m, k), (k, n), (m, n))]
    {"A": a, "B": b, "C0": c0}[source][-1, -1] = bad_val
    check_nonfinite(ctx, a, b, c0, alpha=0.25, beta=-0.5, s=14,
                    scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu")


def test_gpu_accu_beta_zero_ignores_nan_in_c0(ctx):
    """Both signs of zero beta ignore nonfinite C."""
    a, b, _ = _make_distribution("uniform", 24, 28, 64, seed=7100)
    ref = c_oracle.dgemm_ref(a, b, s=16, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16)
    bad_a = a.copy()
    bad_a[-1, -1] = math.inf
    for beta in (0.0, -0.0):
        dest = np.full((24, 28), math.nan)
        dest[0, 0], dest[-1, -1] = math.inf, -math.inf
        check_nonfinite(ctx, bad_a, b, dest, alpha=1.0, beta=beta, s=16,
                        scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu")
        _check_gpu(ctx, a, b, dest, ref, s=16, alpha=1.0, beta=beta)


def test_optimized_cpu_accu_fallback_and_edge_cases(ctx):
    """Verify optimized row-major ozaki_accu_shifts_from_bound (including heap path M,N > 512,
    constant-matrix ties, and zero rows/columns) is bit-identical to GPU ACCU."""
    s = 16
    # 1. Heap path (M=540, N=530 > 512 stack threshold) + constant + sparse zeros
    rng = np.random.default_rng(8201)
    M, N, K = 540, 530, 32
    A = rng.uniform(-1.0, 1.0, size=(M, K))
    B = rng.uniform(-1.0, 1.0, size=(K, N))
    # Constant block to stress tie-skip path + zero rows/columns
    A[10:20, :] = 1.25
    B[:, 15:25] = -0.75
    A[0, :] = 0.0
    A[M - 1, :] = -0.0
    B[:, 0] = 0.0
    B[:, N - 1] = -0.0

    c_cpu = np.zeros((M, N), dtype=np.float64)
    c_gpu = np.zeros((M, N), dtype=np.float64)
    _, info_cpu = ctx.gemm(
        A, B, C=c_cpu, s=s, scale_mode=OZAKI_SCALE_ACCU,
        scale_backend="cpu", backend="metal", return_info=True,
    )
    _, info_gpu = ctx.gemm(
        A, B, C=c_gpu, s=s, scale_mode=OZAKI_SCALE_ACCU,
        scale_backend="gpu", backend="metal", return_info=True,
    )
    assert info_cpu["profile"]["actual_scale_backend"] == 0
    assert info_gpu["profile"]["actual_scale_backend"] == 1
    check_bits(c_gpu, c_cpu)

    # 2. All-zero operands (max_U == 0)
    zA = np.zeros((17, 19), dtype=np.float64)
    zB = np.zeros((19, 23), dtype=np.float64)
    c_z_gpu = np.ones((17, 23), dtype=np.float64)
    c_z_cpu = np.ones((17, 23), dtype=np.float64)
    ctx.gemm(zA, zB, alpha=1.5, beta=0.5, C=c_z_gpu, s=s,
             scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal")
    ctx.gemm(zA, zB, alpha=1.5, beta=0.5, C=c_z_cpu, s=s,
             scale_mode=OZAKI_SCALE_ACCU, scale_backend="cpu", backend="metal")
    check_bits(c_z_gpu, c_z_cpu)
    assert np.all(c_z_gpu == 0.5)


def test_high_s_gpu_accu_and_3d_blocking(monkeypatch):
    """Compare both CRT vector widths, then force 3D blocking under the background profile."""
    a, b, c0 = _make_distribution("wide_phi4", 128, 128, 128, seed=9920)
    _, trace = _trace(a, b, 20)
    monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
    monkeypatch.delenv("OZAKI_METAL_LARGE_BLOCK_DIM", raising=False)
    with MetalContext() as ctx:
        assert ctx.profile == "balanced"
        monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
        default = _check_product(ctx, a, b, c0, 20, trace, 1.0, 0.0, (63, 64), fused=True)
        snapshot = default.copy()
        monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")
        vec4 = _check_product(ctx, a, b, c0, 20, trace, 1.0, 0.0, (63, 64), fused=True)
        check_bits(vec4, snapshot)
        monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
        _check_product(ctx, a, b, c0, 20, trace, -0.375, 1.25, (63, 64), fused=True)
    _check_blocked(None, monkeypatch, a, b, c0, 20, trace)


def _fill_exact_coarse_u(A: np.ndarray, B: np.ndarray, target_u: int) -> None:
    """Populate A[0, :] and B[:, 0] so the coarse ACCU dot product U[0, 0] == target_u."""
    A.fill(0.0)
    B.fill(0.0)
    k = A.shape[1]
    two_m = math.nextafter(2.0, 0.0)  # coarse q = 128 when max = two_m
    one_q = math.ldexp(1.0, -7)       # coarse q = 1 when max = two_m
    A[0, 0] = two_m
    B[0, 0] = two_m
    rem = max(0, target_u - 16384)
    r_mod = rem % 128
    A[0, 1] = (r_mod / 64.0) if r_mod > 0 else 0.0
    B[1, 0] = one_q
    blocks = rem // 128
    idx = 2
    while idx < k and blocks > 0:
        qa = min(128, blocks)
        A[0, idx] = two_m if qa == 128 else (qa / 64.0)
        B[idx, 0] = two_m
        blocks -= qa
        idx += 1
    if blocks != 0:
        raise ValueError(f"target_u={target_u} exceeded capacity for K={k}")


def _replay_workspace(ctx, m, n, k, profile, *, full_reference):
    """Measure the extra live storage for exact replay at an ambiguous scale boundary."""
    half = float(math.prod(STANDARD_MODULI[:16]) // 2)
    log_bound = math.log2(half * (1.0 - 1e-9))
    even_shift = math.floor(log_bound - 21.5) & ~1
    ambiguous = round(2.0 ** (log_bound - even_shift))
    safe = round(2.0 ** (log_bound - even_shift + 0.7))

    # Reuse A/B to keep alignment and NoCopy identical. The large heap cases
    # also reuse C. Their only nonzero output is (0, 0), checked separately.
    a, b = np.zeros((m, k)), np.zeros((k, n))
    dest = np.zeros((m, n))
    options = dict(profile=profile)
    if full_reference:
        options["k_block_size"] = ctx.max_safe_k_block
    second = np.zeros_like(dest) if full_reference else dest

    def measure(target, c):
        _fill_exact_coarse_u(a, b, target)
        ra, rb = (a, b) if full_reference else (a[:1], b[:, :1])
        oracle = np.zeros((ra.shape[0], rb.shape[1]))
        c_oracle.dgemm_blas_ref(ra, rb, C=oracle, s=16, scale_mode=OZAKI_SCALE_ACCU,
                                crt_mode=OZAKI_CRT_LIMB16)
        reference = np.zeros_like(c)
        reference[:ra.shape[0], :rb.shape[1]] = oracle
        return _check_gpu(ctx, a, b, c, reference, s=16, **options)

    normal = measure(safe, dest)
    replay = measure(ambiguous, second)
    if profile == "fused":
        assert len(_gpu_events(normal)) == 1
        assert len(_gpu_events(replay)) > 1
    return replay["workspace_bytes"] - normal["workspace_bytes"]


@pytest.mark.parametrize("use_u64", [False, True])
@pytest.mark.parametrize("prof_mode", ["fused", "stages"])
def test_gpu_accu_exact_replay_accounts_for_shared_blit_buffer(ctx, use_u64, prof_mode):
    """Private-to-Shared staging covers the i32 or multi-K-block u64 output."""
    k = ctx.max_safe_k_block + 1 if use_u64 else 1024
    delta = _replay_workspace(ctx, 16, 16, k, prof_mode, full_reference=True)
    assert delta == 16 * 16 * (8 if use_u64 else 4)


@pytest.mark.parametrize("m,n,expected_cpu_heap", [
    (4, 512, 0),
    (4, 513, 513 * 32),
    (512, 4, 0),
    (513, 4, 513 * 4),
    (513, 513, 513 * 4 + 513 * 32),
])
@pytest.mark.parametrize("prof_mode", ["fused", "stages"])
def test_gpu_accu_exact_replay_accounts_for_concurrent_cpu_heap(ctx, m, n, expected_cpu_heap, prof_mode):
    """Both CPU heap arrays live concurrently with the shared staging buffer."""
    delta = _replay_workspace(ctx, m, n, 1024, prof_mode, full_reference=False)
    assert delta == 4 * m * n + expected_cpu_heap
