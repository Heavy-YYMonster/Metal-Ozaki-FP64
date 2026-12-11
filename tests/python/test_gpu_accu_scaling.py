"""GPU ACCU scaling (single-CB, standalone, 3D blocked, multi-K-block u64, and CPU fallback) tests."""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki._lib import (
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_LIMB16,
    OZAKI_SCALE_ACCU,
)
from metal_ozaki.metal import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_PRECISION_NATIVE_FP64,
    MetalContext,
    metal_has_phase4_blas,
)
from py_oracle import STANDARD_MODULI, f64_bits, ozaki_blas_exact_python
from run_phase4 import alloc_page_aligned

pytestmark = pytest.mark.skipif(
    not metal_has_phase4_blas(),
    reason="libmetal_ozaki.dylib Phase 4 Metal BLAS unavailable",
)


@pytest.fixture(scope="module")
def ctx():
    with MetalContext() as c:
        yield c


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


def _ulp_diff(a: float, b: float) -> int:
    ba = f64_bits(a)
    bb = f64_bits(b)
    if ba == bb:
        return 0
    if (ba ^ bb) == 0x8000000000000000 and a == 0.0 and b == 0.0:
        return 0
    sa = (ba >> 63) & 1
    sb = (bb >> 63) & 1
    ma = ba & 0x7FFFFFFFFFFFFFFF
    mb = bb & 0x7FFFFFFFFFFFFFFF
    if sa == sb:
        return abs(ma - mb)
    return ma + mb


def _verify_fraction_oracle_points(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None,
    C_got: np.ndarray,
    alpha: float,
    beta: float,
    s: int,
    mu: list[int],
    nu: list[int],
    points: list[tuple[int, int]],
    *,
    trans_a: bool = False,
    trans_b: bool = False,
) -> None:
    """Verify exact Fraction quantized parity (0 ULP), 0 range violations, and 0 CRT wraps."""
    op_a = A.T if trans_a else A
    op_b = B.T if trans_b else B
    moduli = STANDARD_MODULI[:s]
    M_prod = math.prod(moduli)

    rows = sorted({i for i, _ in points})
    cols = sorted({j for _, j in points})
    a_sub = np.ascontiguousarray(op_a[rows, :])
    b_sub = np.ascontiguousarray(op_b[:, cols])
    c0_sub = None if C0 is None else np.ascontiguousarray(C0[np.ix_(rows, cols)])
    mu_sub = [mu[i] for i in rows]
    nu_sub = [nu[j] for j in cols]

    oracle = ozaki_blas_exact_python(
        a_sub,
        b_sub,
        c0_sub,
        alpha,
        beta,
        moduli,
        mu_sub,
        nu_sub,
    )
    assert oracle["range_violations"] == 0

    row_pos = {r: idx for idx, r in enumerate(rows)}
    col_pos = {c: idx for idx, c in enumerate(cols)}
    crt_wrap_violations = 0
    max_ulp = 0
    for i, j in points:
        ri, cj = row_pos[i], col_pos[j]
        z_exact = oracle["Z_mat"][ri, cj]
        if 2 * abs(z_exact) >= M_prod:
            crt_wrap_violations += 1
        ulp = _ulp_diff(float(C_got[i, j]), float(oracle["C_quant_staged"][ri, cj]))
        if ulp > max_ulp:
            max_ulp = ulp
    assert crt_wrap_violations == 0
    assert max_ulp == 0


def _pack_operand(logical: np.ndarray, trans: bool, order: str) -> np.ndarray:
    phys = logical.T if trans else logical
    return np.array(phys, dtype=np.float64, order=order, copy=True)


@pytest.mark.parametrize("dist", ["uniform", "hpl", "wide_phi4", "cancel"])
@pytest.mark.parametrize("shape", [(19, 23, 29), (37, 53, 71), (64, 48, 96)])
def test_gpu_accu_single_cb_and_standalone_parity(ctx, dist, shape):
    """Verify GPU ACCU (single-CB and standalone split-stages) matches CPU ACCU
    mu/nu and exact Fraction oracle with 0 ULP, 0 range violations, 0 CRT wraps."""
    m, n, k = shape
    s = 16
    A, B, C0 = _make_distribution(dist, m, n, k, seed=9100 + m * 31 + n * 7 + k)
    points = [
        (0, 0),
        (0, n - 1),
        (m - 1, 0),
        (m - 1, n - 1),
        (m // 2, n // 2),
        (min(3, m - 1), min(5, n - 1)),
    ]

    # CPU ACCU reference + exact mu/nu trace
    ref_ab, trace = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True
    )
    ref_mu = [int(v) for v in trace["mu_A"]]
    ref_nu = [int(v) for v in trace["nu_B"]]

    # Standalone GPU ACCU via dgemm_phase3 with points -> verify bit-exact mu/nu on GPU!
    c_p3, info_p3 = ctx.dgemm_phase3(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", points=points
    )
    assert info_p3["actual_scale_backend"] == 1
    assert info_p3["samples"]["mu"] == [ref_mu[i] for i, _ in points]
    assert info_p3["samples"]["nu"] == [ref_nu[j] for _, j in points]
    assert np.array_equal(c_p3.view(np.uint64), ref_ab.view(np.uint64))

    # Single-CB GPU ACCU (alpha=1, beta=0 and general alpha/beta)
    for alpha, beta in [(1.0, 0.0), (-1.0, 1.0), (0.1, 0.3)]:
        c_ref = C0.copy()
        metal_ozaki.dgemm_blas_ref(
            A, B, alpha=alpha, beta=beta, C=c_ref, s=s,
            scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
        )

        # Single-CB path (profile="fused" captures single gpu_panel CB)
        c_scb = C0.copy()
        _, info_scb = ctx.gemm(
            A, B, alpha=alpha, beta=beta, C=c_scb, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
            profile="fused", return_info=True,
        )
        assert info_scb["profile"]["actual_scale_backend"] == 1
        gpu_events = [
            ev for ev in info_scb["profile"]["events"] if ev["source"] != "cpu_wall"
        ]
        assert len(gpu_events) == 1
        assert gpu_events[0]["stage"] == "gpu_panel"
        assert np.array_equal(c_scb.view(np.uint64), c_ref.view(np.uint64))
        _verify_fraction_oracle_points(
            A, B, C0, c_scb, alpha, beta, s, ref_mu, ref_nu, points
        )

        # Standalone scaling path (profile="stages" disables single-CB -> gpu_accu_shifts)
        c_st = C0.copy()
        _, info_st = ctx.gemm(
            A, B, alpha=alpha, beta=beta, C=c_st, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
            profile="stages", return_info=True,
        )
        assert info_st["profile"]["actual_scale_backend"] == 1
        assert np.array_equal(c_st.view(np.uint64), c_ref.view(np.uint64))


@pytest.mark.parametrize("dist", ["uniform", "wide_phi4"])
def test_gpu_accu_3d_blocked_parity(ctx, monkeypatch, dist):
    """3D outer-blocked GPU ACCU path (128^3, block_dim=64 on page-aligned NoCopy buffers)
    triggers 4 panels on GPU scaling and matches CPU ACCU & exact Fraction oracle."""
    m = n = k = 128
    s = 16
    A, B, C0 = _make_distribution(dist, m, n, k, seed=9400 + (1 if dist == "uniform" else 2))
    points = [(0, 0), (0, n - 1), (m - 1, 0), (m - 1, n - 1), (m // 2, n // 2), (63, 64)]

    _, trace = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True
    )
    ref_mu = [int(v) for v in trace["mu_A"]]
    ref_nu = [int(v) for v in trace["nu_B"]]

    pa = alloc_page_aligned((m, k))
    pb = alloc_page_aligned((k, n))
    pc = alloc_page_aligned((m, n))
    pa[:] = A
    pb[:] = B
    pc[:] = C0
    c_ref3d = C0.copy()
    metal_ozaki.dgemm_blas_ref(
        A, B, alpha=-0.375, beta=1.25, C=c_ref3d, s=s,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
    )
    monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64")
    try:
        _, info_3d = ctx.gemm(
            pa, pb, alpha=-0.375, beta=1.25, C=pc, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
            return_info=True,
        )
    finally:
        monkeypatch.delenv("OZAKI_METAL_LARGE_BLOCK_DIM", raising=False)
    assert info_3d["profile"]["actual_scale_backend"] == 1
    assert info_3d["profile"]["panel_rows"] == 64
    assert info_3d["profile"]["panel_count"] == 4
    assert np.array_equal(pc.view(np.uint64), c_ref3d.view(np.uint64))
    _verify_fraction_oracle_points(
        A, B, C0, pc, -0.375, 1.25, s, ref_mu, ref_nu, points
    )


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_gpu_accu_all_8_layouts_single_cb(ctx, order, trans_a, trans_b):
    """Single-CB GPU ACCU matches CPU ACCU & exact Fraction oracle across all 8 layouts."""
    m, n, k, s = 27, 35, 43, 16
    A_log, B_log, C0_log = _make_distribution("wide_phi4", m, n, k, seed=7701)
    A_in = _pack_operand(A_log, trans_a, order)
    B_in = _pack_operand(B_log, trans_b, order)
    C_gpu = np.array(C0_log, dtype=np.float64, order=order, copy=True)
    C_ref = np.array(C0_log, dtype=np.float64, order=order, copy=True)
    alpha, beta = -0.375, 0.625

    metal_ozaki.dgemm_blas_ref(
        A_in, B_in, alpha=alpha, beta=beta, C=C_ref,
        trans_a=trans_a, trans_b=trans_b, order=order, s=s,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
    )
    _, info = ctx.gemm(
        A_in, B_in, alpha=alpha, beta=beta, C=C_gpu,
        trans_a=trans_a, trans_b=trans_b, order=order, s=s,
        scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
        return_info=True,
    )
    assert info["profile"]["actual_scale_backend"] == 1
    assert np.array_equal(C_gpu.view(np.uint64), C_ref.view(np.uint64))

    _, trace = metal_ozaki.dgemm_ref(
        A_log, B_log, s=s, scale_mode=OZAKI_SCALE_ACCU,
        crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True,
    )
    points = [(0, 0), (0, n - 1), (m - 1, 0), (m - 1, n - 1), (m // 2, n // 2)]
    _verify_fraction_oracle_points(
        A_log, B_log, C0_log, C_gpu, alpha, beta, s,
        [int(v) for v in trace["mu_A"]],
        [int(v) for v in trace["nu_B"]],
        points,
    )


@pytest.mark.parametrize("k", [1025, 1536, 2050])
def test_gpu_accu_multi_k_block_uint64_path(ctx, k):
    """Multi-K-block uint64 path (K > max_safe_k_block on M2 where kb=1024) matches CPU & Fraction."""
    m, n, s = 37, 51, 16
    A, B, C0 = _make_distribution("wide_phi4", m, n, k, seed=5500 + k)
    points = [(0, 0), (0, n - 1), (m - 1, 0), (m - 1, n - 1), (m // 2, n // 2)]

    ref_ab, trace = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU,
        crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True,
    )
    ref_mu = [int(v) for v in trace["mu_A"]]
    ref_nu = [int(v) for v in trace["nu_B"]]

    # Standalone phase3 check (also exercises mu/nu equality directly)
    c_p3, info_p3 = ctx.dgemm_phase3(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", points=points,
    )
    assert info_p3["actual_scale_backend"] == 1
    assert info_p3["samples"]["mu"] == [ref_mu[i] for i, _ in points]
    assert info_p3["samples"]["nu"] == [ref_nu[j] for _, j in points]
    assert np.array_equal(c_p3.view(np.uint64), ref_ab.view(np.uint64))

    # Single-CB BLAS check (both alpha=1, beta=0 and alpha=0.1, beta=-0.5)
    for alpha, beta in [(1.0, 0.0), (0.1, -0.5)]:
        c_ref = C0.copy()
        metal_ozaki.dgemm_blas_ref(
            A, B, alpha=alpha, beta=beta, C=c_ref, s=s,
            scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
        )
        c_gpu = C0.copy()
        _, info = ctx.gemm(
            A, B, alpha=alpha, beta=beta, C=c_gpu, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
            return_info=True,
        )
        assert info["profile"]["actual_scale_backend"] == 1
        assert np.array_equal(c_gpu.view(np.uint64), c_ref.view(np.uint64))
        _verify_fraction_oracle_points(
            A, B, C0, c_gpu, alpha, beta, s, ref_mu, ref_nu, points
        )


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("source", ["A", "B", "C0"])
@pytest.mark.parametrize("k", [64, 1536])
@pytest.mark.parametrize("order", ["C", "F"])
def test_gpu_accu_prewrite_nonfinite_contract(ctx, bad_val, source, k, order):
    """Active NaN/Inf in A, B, or C (beta != 0) leaves C bit-for-bit untouched in explicit
    METAL mode (both i32 fast path & multi-K-block u64 path) and falls back cleanly in AUTO."""
    m, n, s = 17, 21, 14
    rng = np.random.default_rng(6600 + k)
    A = np.array(rng.uniform(-1.0, 1.0, size=(m, k)), dtype=np.float64, order=order)
    B = np.array(rng.uniform(-1.0, 1.0, size=(k, n)), dtype=np.float64, order=order)
    C0 = np.array(rng.uniform(-1.0, 1.0, size=(m, n)), dtype=np.float64, order=order)

    if source == "A":
        A[-1, -1] = bad_val
    elif source == "B":
        B[-1, -1] = bad_val
    else:
        C0[-1, -1] = bad_val

    alpha, beta = 0.25, -0.5

    # Explicit METAL MUST fail and leave C bit-for-bit identical.
    C_metal = C0.copy(order=order)
    with pytest.raises(RuntimeError):
        ctx.gemm(
            A, B, alpha=alpha, beta=beta, C=C_metal, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
        )
    assert np.array_equal(C_metal.view(np.uint64), C0.view(np.uint64))

    # AUTO (forced onto Metal via auto_min_flops=1) MUST detect non-finite and fall back to CPU.
    C_auto = C0.copy(order=order)
    _, info = ctx.gemm(
        A, B, alpha=alpha, beta=beta, C=C_auto, s=s,
        scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu",
        backend="auto", auto_min_flops=1, return_info=True,
    )
    assert info["fell_back_nonfinite"] is True
    assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
    assert info["actual_backend"] in (
        OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_OPENBLAS
    )
    with np.errstate(invalid="ignore", over="ignore"):
        expected = alpha * (A @ B) + beta * C0
    assert np.array_equal(np.isnan(C_auto), np.isnan(expected))
    assert np.array_equal(np.isposinf(C_auto), np.isposinf(expected))
    assert np.array_equal(np.isneginf(C_auto), np.isneginf(expected))


def test_gpu_accu_beta_zero_ignores_nan_in_c0(ctx):
    """When beta == 0.0 (including -0.0), single-CB ACCU never reads NaN/Inf in C0."""
    m, n, k, s = 24, 28, 64, 16
    A, B, _ = _make_distribution("uniform", m, n, k, seed=7100)
    ref = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16
    )
    for b_zero in (0.0, -0.0):
        C_nan = np.full((m, n), math.nan, dtype=np.float64)
        C_nan[0, 0] = math.inf
        C_nan[-1, -1] = -math.inf
        _, info = ctx.gemm(
            A, B, alpha=1.0, beta=b_zero, C=C_nan, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
            return_info=True,
        )
        assert info["profile"]["actual_scale_backend"] == 1
        assert np.array_equal(C_nan.view(np.uint64), ref.view(np.uint64))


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
    assert np.array_equal(c_gpu.view(np.uint64), c_cpu.view(np.uint64))

    # 2. All-zero operands (max_U == 0)
    zA = np.zeros((17, 19), dtype=np.float64)
    zB = np.zeros((19, 23), dtype=np.float64)
    c_z_gpu = np.ones((17, 23), dtype=np.float64)
    c_z_cpu = np.ones((17, 23), dtype=np.float64)
    ctx.gemm(zA, zB, alpha=1.5, beta=0.5, C=c_z_gpu, s=s,
             scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal")
    ctx.gemm(zA, zB, alpha=1.5, beta=0.5, C=c_z_cpu, s=s,
             scale_mode=OZAKI_SCALE_ACCU, scale_backend="cpu", backend="metal")
    assert np.array_equal(c_z_gpu.view(np.uint64), c_z_cpu.view(np.uint64))
    assert np.all(c_z_gpu == 0.5)


def test_cross_phase_high_s_gpu_accu_and_3d_blocking(monkeypatch):
    """Cross-phase integration: Phase 1 (balanced default & background 3D blocking) +
    Phase 2 (s=20 const CRT vec4/vec2 & encode) + Phase 3 (single-CB & 3D-blocked GPU ACCU)
    match CPU ACCU bit-for-bit and exact Fraction oracle with 0 ULP on wide_phi4."""
    m = n = k = 128
    s = 20
    A, B, C0 = _make_distribution("wide_phi4", m, n, k, seed=9920)
    points = [
        (0, 0),
        (0, n - 1),
        (m - 1, 0),
        (m - 1, n - 1),
        (m // 2, n // 2),
        (63, 64),
    ]

    _, trace = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=OZAKI_SCALE_ACCU,
        crt_mode=OZAKI_CRT_EXACT_INT, return_trace=True,
    )
    ref_mu = [int(v) for v in trace["mu_A"]]
    ref_nu = [int(v) for v in trace["nu_B"]]

    # 1. Single-CB GPU ACCU + s=20 under default balanced profile (both default vec2 &
    #    explicit OZAKI_CRT_HIGH_S_VEC2=0 vec4 fast CRT for alpha=1,beta=0 and general
    #    epilogue for alpha=-0.375,beta=1.25).
    monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
    monkeypatch.delenv("OZAKI_METAL_LARGE_BLOCK_DIM", raising=False)
    with MetalContext() as balanced_ctx:
        assert balanced_ctx.profile == "balanced"
        c_fast_default = None
        for alpha, beta, vec2_flag in [
            (1.0, 0.0, None),
            (1.0, 0.0, "0"),
            (-0.375, 1.25, None),
        ]:
            if vec2_flag is None:
                monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
            else:
                monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", vec2_flag)
            c_ref = C0.copy()
            metal_ozaki.dgemm_blas_ref(
                A, B, alpha=alpha, beta=beta, C=c_ref, s=s,
                scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
            )
            c_scb = C0.copy()
            _, info_scb = balanced_ctx.gemm(
                A, B, alpha=alpha, beta=beta, C=c_scb, s=s,
                scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
                profile="fused", return_info=True,
            )
            assert info_scb["actual_s"] == s
            assert info_scb["profile"]["actual_scale_backend"] == 1
            gpu_events = [
                ev for ev in info_scb["profile"]["events"] if ev["source"] != "cpu_wall"
            ]
            assert len(gpu_events) == 1
            assert gpu_events[0]["stage"] == "gpu_panel"
            assert np.array_equal(c_scb.view(np.uint64), c_ref.view(np.uint64))
            if alpha == 1.0 and beta == 0.0:
                if vec2_flag is None:
                    c_fast_default = c_scb.copy()
                else:
                    assert c_fast_default is not None
                    assert np.array_equal(c_scb.view(np.uint64), c_fast_default.view(np.uint64))
            _verify_fraction_oracle_points(
                A, B, C0, c_scb, alpha, beta, s, ref_mu, ref_nu, points
            )
        monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)

    # 2. 3D-blocked GPU ACCU + s=20 under background profile with OZAKI_METAL_LARGE_BLOCK_DIM=64.
    pa = alloc_page_aligned((m, k))
    pb = alloc_page_aligned((k, n))
    pc = alloc_page_aligned((m, n))
    pa[:] = A
    pb[:] = B
    pc[:] = C0
    c_ref_3d = C0.copy()
    metal_ozaki.dgemm_blas_ref(
        A, B, alpha=-0.375, beta=1.25, C=c_ref_3d, s=s,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
    )
    monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64")
    with MetalContext(profile="background") as bg_ctx:
        assert bg_ctx.profile == "background"
        _, info_3d = bg_ctx.gemm(
            pa, pb, alpha=-0.375, beta=1.25, C=pc, s=s,
            scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", backend="metal",
            return_info=True,
        )
    assert info_3d["actual_s"] == s
    assert info_3d["profile"]["actual_scale_backend"] == 1
    assert info_3d["profile"]["panel_rows"] == 64
    assert info_3d["profile"]["panel_count"] == 4
    assert np.array_equal(pc.view(np.uint64), c_ref_3d.view(np.uint64))
    _verify_fraction_oracle_points(
        A, B, C0, pc, -0.375, 1.25, s, ref_mu, ref_nu, points
    )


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


@pytest.mark.parametrize("use_u64", [False, True])
@pytest.mark.parametrize("prof_mode", ["fused", "stages"])
def test_gpu_accu_exact_replay_accounts_for_shared_blit_buffer(ctx, use_u64, prof_mode):
    """P2-3 regression: when flag & 4u triggers Private->Shared exact replay (both i32 fast
    path and multi-K-block u64 path, single-CB fused and standalone stages), reported
    workspace_bytes must include the transient Shared blit staging buffer (>= 4*M*N / 8*M*N)."""
    m, n, s = 16, 16, 16
    k = (ctx.max_safe_k_block + 1) if use_u64 else 1024
    expected_blit_bytes = m * n * (8 if use_u64 else 4)

    m_half = float(math.prod(STANDARD_MODULI[:s]) // 2)
    l2b = math.log2(m_half * (1.0 - 1e-9))
    two_m_even = int(math.floor(l2b - 21.5)) & ~1
    target_k0 = int(round(2.0 ** (l2b - float(two_m_even))))
    target_safe = int(round(2.0 ** (l2b - float(two_m_even) + 0.7)))

    # Reuse the exact same arrays so alignment/NoCopy and base workspace are identical.
    A = np.zeros((m, k), dtype=np.float64)
    B = np.zeros((k, n), dtype=np.float64)
    C_safe = np.zeros((m, n), dtype=np.float64)
    C_ambig = np.zeros((m, n), dtype=np.float64)

    _fill_exact_coarse_u(A, B, target_safe)
    ref_safe = np.zeros((m, n), dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(
        A, B, C=ref_safe, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16
    )
    _, info_safe = ctx.gemm(
        A, B, C=C_safe, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu",
        backend="metal", k_block_size=ctx.max_safe_k_block,
        profile=prof_mode, return_info=True,
    )
    assert info_safe["profile"]["actual_scale_backend"] == 1
    assert np.array_equal(C_safe.view(np.uint64), ref_safe.view(np.uint64))

    _fill_exact_coarse_u(A, B, target_k0)
    ref_ambig = np.zeros((m, n), dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(
        A, B, C=ref_ambig, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16
    )
    _, info_ambig = ctx.gemm(
        A, B, C=C_ambig, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu",
        backend="metal", k_block_size=ctx.max_safe_k_block,
        profile=prof_mode, return_info=True,
    )
    assert info_ambig["profile"]["actual_scale_backend"] == 1
    assert np.array_equal(C_ambig.view(np.uint64), ref_ambig.view(np.uint64))

    if prof_mode == "fused":
        ev_safe = [ev for ev in info_safe["profile"]["events"] if ev["source"] != "cpu_wall"]
        ev_ambig = [ev for ev in info_ambig["profile"]["events"] if ev["source"] != "cpu_wall"]
        assert len(ev_safe) == 1
        assert len(ev_ambig) > 1

    ws_safe = info_safe["profile"]["workspace_bytes"]
    ws_ambig = info_ambig["profile"]["workspace_bytes"]
    assert ws_ambig - ws_safe == expected_blit_bytes


@pytest.mark.parametrize(
    "m,n,expected_cpu_heap",
    [
        (4, 512, 0),
        (4, 513, 513 * 32),
        (512, 4, 0),
        (513, 4, 513 * 4),
        (513, 513, 513 * 4 + 513 * 32),
    ],
)
@pytest.mark.parametrize("prof_mode", ["fused", "stages"])
def test_gpu_accu_exact_replay_accounts_for_concurrent_cpu_heap(
    ctx, m, n, expected_cpu_heap, prof_mode
):
    """P2 regression: GPU ACCU exact host replay (flag & 4u) must include both the
    transient Shared blit staging buffer AND the concurrently live CPU heap arrays
    allocated by ozaki_accu_shifts_from_bound_i32 when M > 512 or N > 512."""
    k, s = 1024, 16
    expected_delta = 4 * m * n + expected_cpu_heap

    m_half = float(math.prod(STANDARD_MODULI[:s]) // 2)
    l2b = math.log2(m_half * (1.0 - 1e-9))
    two_m_even = int(math.floor(l2b - 21.5)) & ~1
    target_k0 = int(round(2.0 ** (l2b - float(two_m_even))))
    target_safe = int(round(2.0 ** (l2b - float(two_m_even) + 0.7)))

    # Reuse the exact same A/B/C arrays so alignment/NoCopy and base workspace match.
    A = np.zeros((m, k), dtype=np.float64)
    B = np.zeros((k, n), dtype=np.float64)
    C = np.zeros((m, n), dtype=np.float64)

    _fill_exact_coarse_u(A, B, target_safe)
    ref00_safe = np.zeros((1, 1), dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(
        A[:1, :], B[:, :1], C=ref00_safe, s=s,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
    )
    _, info_safe = ctx.gemm(
        A, B, C=C, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu",
        backend="metal", profile=prof_mode, return_info=True,
    )
    assert info_safe["profile"]["actual_scale_backend"] == 1
    assert C.view(np.uint64)[0, 0] == ref00_safe.view(np.uint64)[0, 0]
    assert np.all(C.view(np.uint64)[1:, :] == 0)
    assert np.all(C.view(np.uint64)[:, 1:] == 0)

    _fill_exact_coarse_u(A, B, target_k0)
    ref00_ambig = np.zeros((1, 1), dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(
        A[:1, :], B[:, :1], C=ref00_ambig, s=s,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
    )
    _, info_ambig = ctx.gemm(
        A, B, C=C, s=s, scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu",
        backend="metal", profile=prof_mode, return_info=True,
    )
    assert info_ambig["profile"]["actual_scale_backend"] == 1
    assert C.view(np.uint64)[0, 0] == ref00_ambig.view(np.uint64)[0, 0]
    assert np.all(C.view(np.uint64)[1:, :] == 0)
    assert np.all(C.view(np.uint64)[:, 1:] == 0)

    if prof_mode == "fused":
        ev_safe = [ev for ev in info_safe["profile"]["events"] if ev["source"] != "cpu_wall"]
        ev_ambig = [ev for ev in info_ambig["profile"]["events"] if ev["source"] != "cpu_wall"]
        assert len(ev_safe) == 1
        assert len(ev_ambig) > 1

    ws_safe = info_safe["profile"]["workspace_bytes"]
    ws_ambig = info_ambig["profile"]["workspace_bytes"]
    assert ws_ambig - ws_safe == expected_delta
