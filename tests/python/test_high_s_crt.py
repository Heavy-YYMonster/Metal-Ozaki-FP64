"""Phase 2 High-s (s in {19, 20, 21, 22, 23, 24}) Metal CRT & encode verification suite.

Verifies 64-point exact fractions.Fraction 0-ULP quantized parity and native-FP64
accuracy across s in {19..24} for:
  - Fast path (alpha=1, beta=0, RowMajor) in both default vec2 (OZAKI_CRT_HIGH_S_VEC2
    unset/empty) and explicit OZAKI_CRT_HIGH_S_VEC2=0 (vec4), plus auto-selected vec2
    (N % 4 == 2) and odd-N scalar fallback,
  - Pow2 epilogue (alpha=-1, beta=1) in RowMajor and ColMajor (both swapped square and
    unswapped tall-skinny M > 2*N exercising const_colmajor_ep_pow2),
  - General epilogue (alpha=0.1, beta=0.3) and single-vs-double rounding discriminator,
  - High-s GPU encode shift regimes (12 <= total_shift < 64 fast path and total_shift >= 64),
  - wide_phi4 exponent-spread inputs where s=20 beats FP64 machine epsilon,
  - Pre-write non-finite contract (NaN/Inf in A, B, C leaves C bit-for-bit untouched in
    explicit Metal mode for both default vec2 and explicit OZAKI_CRT_HIGH_S_VEC2=0 vec4),
  - Lazy ozaki_crt_high_s.metal loading safety after chdir("/"),
  - Batched fallback (s=19..24) and upper-triangular GPU DSYRK Cholesky (s=19..24).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki._lib import (
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_LIMB16,
    OZAKI_DIST_PHI,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
)
from metal_ozaki.metal import (
    OZAKI_BACKEND_ACCELERATE,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_BACKEND_OPENBLAS,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64,
    MetalContext,
    metal_has_phase4_blas,
)
from metal_ozaki.solver import hybrid_cholesky_factor
from py_oracle import (
    STANDARD_MODULI,
    exact_f64_add,
    exact_f64_mul,
    f64_bits,
    fraction_blas_f64,
    ozaki_blas_exact_python,
)

HIGH_S_VALUES = (19, 20, 21, 22, 23, 24)
FP64_EPS = float(np.finfo(np.float64).eps)

requires_phase4_metal_blas = pytest.mark.skipif(
    not metal_has_phase4_blas(),
    reason="libmetal_ozaki.dylib does not export Phase 4 Metal BLAS symbols or Metal is unavailable",
)


@pytest.fixture(scope="module")
def ctx():
    with MetalContext() as c:
        yield c


def _ulp_distance(a: float, b: float) -> int:
    """Exact IEEE-754 binary64 ULP distance between two finite floats."""
    ba = f64_bits(float(a))
    bb = f64_bits(float(b))
    ia = -(ba & 0x7FFFFFFFFFFFFFFF) if (ba >> 63) else ba
    ib = -(bb & 0x7FFFFFFFFFFFFFFF) if (bb >> 63) else bb
    return abs(ia - ib)


def _max_ulp(got: np.ndarray, ref: np.ndarray) -> int:
    return max(_ulp_distance(x, y) for x, y in zip(got.ravel(), ref.ravel()))


def _componentwise_rel_err(
    got: np.ndarray,
    exact: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    C0: np.ndarray | None = None,
) -> float:
    denom = abs(alpha) * (np.abs(A) @ np.abs(B))
    if beta != 0.0 and C0 is not None:
        denom = denom + abs(beta) * np.abs(C0)
    diff = np.abs(got - exact)
    mask = denom > 0.0
    if not np.any(mask):
        return float(np.max(diff))
    return float(np.max(diff[mask] / denom[mask]))


def _unquant_staged_blas(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Exact unquantized staged BLAS reference: RNE(RNE(alpha * exact(A@B)) + RNE(beta * C0))."""
    p_exact = fraction_blas_f64(A, B, None, alpha, 0.0)
    if beta == 0.0 or C0 is None:
        return p_exact
    out = np.empty_like(p_exact)
    for i in range(p_exact.shape[0]):
        for j in range(p_exact.shape[1]):
            d = exact_f64_mul(beta, float(C0[i, j]))
            out[i, j] = exact_f64_add(float(p_exact[i, j]), d)
    return out


def _run_fraction_oracle(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None,
    alpha: float,
    beta: float,
    s: int,
    scale_mode: int = OZAKI_SCALE_FAST,
) -> dict:
    _, tr = metal_ozaki.dgemm_ref(A, B, s=s, scale_mode=scale_mode, return_trace=True)
    oracle = ozaki_blas_exact_python(
        A,
        B,
        C0,
        alpha,
        beta,
        STANDARD_MODULI[:s],
        tr["mu_A"].tolist(),
        tr["nu_B"].tolist(),
    )
    assert oracle["range_violations"] == 0
    return oracle


# ---------------------------------------------------------------------------
# 1. Fast path (alpha=1, beta=0, RowMajor): 64-pt Fraction 0-ULP + vec4 vs vec2
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_fast_path_64pt_fraction_vec4_and_vec2(ctx, monkeypatch, s):
    rng = np.random.default_rng(7100 + s)
    M, N, K = 8, 8, 64  # 64 exact output points; N % 4 == 0 hits const_vec4 / const_vec2
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))

    oracle = _run_fraction_oracle(A, B, None, 1.0, 0.0, s, OZAKI_SCALE_FAST)
    expected_quant = oracle["C_quant_staged"]
    expected_unquant = oracle["C_unquant_exact"]

    # Default low-register-pressure vec2 constant CRT path (OZAKI_CRT_HIGH_S_VEC2 unset).
    monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
    c_vec2, info_v2 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", return_info=True,
    )
    assert info_v2["actual_backend"] == OZAKI_BACKEND_METAL
    assert info_v2["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
    assert info_v2["actual_s"] == s
    assert np.array_equal(c_vec2.view(np.uint64), expected_quant.view(np.uint64))
    assert _max_ulp(c_vec2, expected_unquant) == 0

    # Explicit vec4 diagnostic path (OZAKI_CRT_HIGH_S_VEC2=0).
    monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")
    c_vec4, info_v4 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", return_info=True,
    )
    assert info_v4["actual_backend"] == OZAKI_BACKEND_METAL
    assert info_v4["actual_s"] == s
    assert np.array_equal(c_vec4.view(np.uint64), c_vec2.view(np.uint64))
    assert np.array_equal(c_vec4.view(np.uint64), expected_quant.view(np.uint64))
    assert _max_ulp(c_vec4, expected_unquant) == 0

    # Empty string stays on default vec2; explicit 'n'/'f' select vec4 cleanly.
    for val in ("", "n", "F"):
        monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", val)
        c_chk = ctx.gemm(
            A, B, alpha=1.0, beta=0.0, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal",
        )
        assert np.array_equal(c_chk.view(np.uint64), c_vec2.view(np.uint64))

    # Cross-check against C11 exact-integer reference.
    c_ref = np.zeros((M, N), dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(
        A, B, alpha=1.0, beta=0.0, C=c_ref, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT,
    )
    assert np.array_equal(c_vec2.view(np.uint64), c_ref.view(np.uint64))


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize("N", [10, 7])
def test_high_s_fast_path_auto_vec2_and_odd_scalar(ctx, monkeypatch, s, N):
    """N=10 (N%4==2) auto-selects const_vec2 even with vec2 disabled; N=7 uses odd scalar fallback."""
    monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")
    rng = np.random.default_rng(7150 + s * 13 + N)
    M, K = 6, 48
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))

    oracle = _run_fraction_oracle(A, B, None, 1.0, 0.0, s, OZAKI_SCALE_FAST)
    got = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(got.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))
    assert _max_ulp(got, oracle["C_unquant_exact"]) == 0


# ---------------------------------------------------------------------------
# 2. Pow2 epilogue (alpha=-1, beta=1): RowMajor + ColMajor (swapped & unswapped)
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize(
    ("order", "M", "N"),
    [
        ("C", 8, 8),   # 64-pt RowMajor -> crt_limb16_const_vec4_ep_pow2_s{S}
        ("F", 8, 8),   # 64-pt square ColMajor -> swapped RowMajor const_vec4_ep_pow2
        ("F", 16, 4),  # 64-pt tall-skinny ColMajor (M > 2*N) -> crt_limb16_const_colmajor_ep_pow2_s{S}
    ],
)
def test_high_s_pow2_epilogue_64pt_fraction_rowmajor_and_colmajor(ctx, s, order, M, N):
    rng = np.random.default_rng(7200 + s * 17 + M)
    K = 48
    A = np.array(rng.standard_normal((M, K)), dtype=np.float64, order=order)
    B = np.array(rng.standard_normal((K, N)), dtype=np.float64, order=order)
    C0 = np.array(rng.standard_normal((M, N)), dtype=np.float64, order=order)

    oracle = _run_fraction_oracle(A, B, C0, -1.0, 1.0, s, OZAKI_SCALE_FAST)

    C_gpu = C0.copy(order=order)
    _, info = ctx.gemm(
        A, B, alpha=-1.0, beta=1.0, C=C_gpu, order=order, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", return_info=True,
    )
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["actual_s"] == s
    assert np.array_equal(C_gpu.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))
    assert _max_ulp(C_gpu, _unquant_staged_blas(A, B, C0, -1.0, 1.0)) == 0
    assert _componentwise_rel_err(C_gpu, oracle["C_unquant_exact"], A, B, alpha=-1.0, beta=1.0, C0=C0) < FP64_EPS

    # Also verify non-unit power-of-2 alpha=0.5, beta=-1.0 on the same kernel family.
    oracle_p2 = _run_fraction_oracle(A, B, C0, 0.5, -1.0, s, OZAKI_SCALE_FAST)
    C_gpu2 = C0.copy(order=order)
    ctx.gemm(
        A, B, alpha=0.5, beta=-1.0, C=C_gpu2, order=order, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(C_gpu2.view(np.uint64), oracle_p2["C_quant_staged"].view(np.uint64))
    assert _max_ulp(C_gpu2, _unquant_staged_blas(A, B, C0, 0.5, -1.0)) == 0
    assert _componentwise_rel_err(C_gpu2, oracle_p2["C_unquant_exact"], A, B, alpha=0.5, beta=-1.0, C0=C0) < FP64_EPS


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_colmajor_ep_pow2_multi_tile_parity(ctx, s):
    """M=68, N=16 (M > 2*N) spans multiple 32x16 shared-mem tiles in colmajor_ep_pow2."""
    rng = np.random.default_rng(7250 + s)
    M, N, K = 68, 16, 48
    A = np.array(rng.standard_normal((M, K)), dtype=np.float64, order="F")
    B = np.array(rng.standard_normal((K, N)), dtype=np.float64, order="F")
    C0 = np.array(rng.standard_normal((M, N)), dtype=np.float64, order="F")

    C_gpu = C0.copy(order="F")
    ctx.gemm(
        A, B, alpha=-1.0, beta=1.0, C=C_gpu, order="F", s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    C_ref = C0.copy(order="F")
    metal_ozaki.dgemm_blas_ref(
        A, B, alpha=-1.0, beta=1.0, C=C_ref, order="F", s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT,
    )
    assert np.array_equal(C_gpu.view(np.uint64), C_ref.view(np.uint64))


# ---------------------------------------------------------------------------
# 3. General epilogue (alpha=0.1, beta=0.3) & single-rounding discriminator
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize("order", ["C", "F"])
def test_high_s_general_epilogue_64pt_fraction(ctx, s, order):
    rng = np.random.default_rng(7300 + s)
    M, N, K = 8, 8, 48  # 64 exact output points
    A = np.array(rng.standard_normal((M, K)), dtype=np.float64, order=order)
    B = np.array(rng.standard_normal((K, N)), dtype=np.float64, order=order)
    C0 = np.array(rng.standard_normal((M, N)), dtype=np.float64, order=order)

    oracle = _run_fraction_oracle(A, B, C0, 0.1, 0.3, s, OZAKI_SCALE_FAST)

    C_gpu = C0.copy(order=order)
    _, info = ctx.gemm(
        A, B, alpha=0.1, beta=0.3, C=C_gpu, order=order, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", return_info=True,
    )
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["actual_s"] == s
    assert np.array_equal(C_gpu.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))
    assert _max_ulp(C_gpu, _unquant_staged_blas(A, B, C0, 0.1, 0.3)) == 0
    assert _componentwise_rel_err(C_gpu, oracle["C_unquant_exact"], A, B, alpha=0.1, beta=0.3, C0=C0) < FP64_EPS

    C_ref = C0.copy(order=order)
    metal_ozaki.dgemm_blas_ref(
        A, B, alpha=0.1, beta=0.3, C=C_ref, order=order, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT,
    )
    assert np.array_equal(C_gpu.view(np.uint64), C_ref.view(np.uint64))


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_single_vs_double_rounding_alpha(ctx, s):
    """Verify single-rounding u32x5/u32x6_mul_alpha_to_f64_rne_u2 on vec4 general epilogue."""
    # Q = 2^54 + 2 on all 4 columns (N=4 exercises const_vec4_epilogue); alpha=1.5 distinguishes single vs double RNE.
    A = np.tile(np.array([[float(1 << 52), 1.0]], dtype=np.float64), (4, 1))
    B = np.tile(np.array([[4.0], [2.0]], dtype=np.float64), (1, 4))
    oracle = _run_fraction_oracle(A, B, None, 1.5, 0.0, s, OZAKI_SCALE_FAST)
    p_single = oracle["P_single_round"]
    p_double = oracle["P_double_round"]
    assert f64_bits(p_single[0, 0]) != f64_bits(p_double[0, 0])

    got = ctx.gemm(
        A, B, alpha=1.5, beta=0.0, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(got.view(np.uint64), p_single.view(np.uint64))


# ---------------------------------------------------------------------------
# 4. Large-tile encode (std_mod_tag=19..24, shifted & >=64 shift) + vec4 vs vec2
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_encode_shift_regimes_and_vec2_parity(ctx, monkeypatch, s):
    """Exercises GPU encode_std_fast<19..24> with both 12<=shift<64 and shift>=64, plus vec4 vs vec2."""
    rng = np.random.default_rng(7400 + s)
    M, N, K = 64, 64, 64
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    # Mix large and tiny entries within the same row/col to force both 12<=total_shift<64
    # (emit_enc4_std_shift_fast) and total_shift>=64 (emit_enc4_to_planes fallback) in one call.
    A[0, 0] = 1e6
    A[0, 1:5] = np.array([1e-18, -2.5e-16, 3.0e-12, 1.0], dtype=np.float64)
    B[0, 0] = -1e5
    B[1:5, 0] = np.array([1e-17, 5.0e-14, -7.0e-10, 2.0], dtype=np.float64)

    c_ref = np.zeros((M, N), dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(
        A, B, alpha=1.0, beta=0.0, C=c_ref, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT,
    )

    # Default vec2 path (OZAKI_CRT_HIGH_S_VEC2 unset).
    monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
    c_v2 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(c_v2.view(np.uint64), c_ref.view(np.uint64))

    # Explicit vec4 path (OZAKI_CRT_HIGH_S_VEC2=0).
    monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")
    c_v4 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(c_v4.view(np.uint64), c_v2.view(np.uint64))


# ---------------------------------------------------------------------------
# 5. wide_phi4 exponent-spread inputs: s=20 beats FP64 eps!
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
def test_high_s_wide_phi4_s20_beats_fp64_eps(ctx, monkeypatch):
    """On wide_phi4 (exp(4 * randn)), s=20 beats FP64 eps and matches exact Fraction."""
    M, N, K = 8, 8, 64  # 64 exact Fraction points
    A = metal_ozaki.generate_matrix(M, K, OZAKI_DIST_PHI, 4.0, seed=5041)
    B = metal_ozaki.generate_matrix(K, N, OZAKI_DIST_PHI, 4.0, seed=5042)

    exact_unquant = fraction_blas_f64(A, B, None, 1.0, 0.0)

    c_s16 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=16,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    err_s16 = _componentwise_rel_err(c_s16, exact_unquant, A, B)

    # Verify s=20 in both default vec2 and explicit OZAKI_CRT_HIGH_S_VEC2=0 (vec4) beats FP64 eps!
    oracle_s20 = _run_fraction_oracle(A, B, None, 1.0, 0.0, 20, OZAKI_SCALE_ACCU)
    monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
    c_s20_v2 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=20,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")
    c_s20_v4 = ctx.gemm(
        A, B, alpha=1.0, beta=0.0, s=20,
        scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(c_s20_v2.view(np.uint64), oracle_s20["C_quant_staged"].view(np.uint64))
    assert np.array_equal(c_s20_v4.view(np.uint64), c_s20_v2.view(np.uint64))

    err_s20 = _componentwise_rel_err(c_s20_v2, exact_unquant, A, B)
    assert err_s20 < FP64_EPS, f"Expected s=20 wide_phi4 rel err < {FP64_EPS:.3e}, got {err_s20:.3e}"
    assert err_s20 < err_s16

    # Also verify FAST scaling across all s in {19..24} has 0-ULP quantized parity on wide_phi4.
    monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
    for s in HIGH_S_VALUES:
        oracle_f = _run_fraction_oracle(A, B, None, 1.0, 0.0, s, OZAKI_SCALE_FAST)
        c_got = ctx.gemm(
            A, B, alpha=1.0, beta=0.0, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal",
        )
        assert np.array_equal(c_got.view(np.uint64), oracle_f["C_quant_staged"].view(np.uint64))
        if s >= 20:
            err_fast = _componentwise_rel_err(c_got, exact_unquant, A, B)
            assert err_fast < FP64_EPS, f"s={s} FAST wide_phi4 err {err_fast:.3e} >= {FP64_EPS:.3e}"


# ---------------------------------------------------------------------------
# 6. Pre-write non-finite contract (A, B, C) across s=19..24 (vec4 & vec2)
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize("use_vec2", [True, False])
def test_high_s_prewrite_nonfinite_leaves_c_untouched(ctx, monkeypatch, s, use_vec2):
    if use_vec2:
        monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
    else:
        monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")

    rng = np.random.default_rng(7600 + s)
    M, N, K = 8, 8, 16
    A_base = rng.uniform(-1.0, 1.0, size=(M, K))
    B_base = rng.uniform(-1.0, 1.0, size=(K, N))
    C_base = rng.uniform(-1.0, 1.0, size=(M, N))

    cases = (
        ("A", math.nan, 1.0, 0.0),
        ("A", math.inf, -1.0, 1.0),
        ("B", -math.inf, 1.0, 0.0),
        ("B", math.nan, 0.1, 0.3),
        ("C", math.nan, -1.0, 1.0),
        ("C", math.inf, 0.1, 0.3),
    )
    for source, bad_val, alpha, beta in cases:
        A = A_base.copy()
        B = B_base.copy()
        C0 = C_base.copy()
        if source == "A":
            A[-1, -1] = bad_val
        elif source == "B":
            B[-1, -1] = bad_val
        else:
            C0[-1, -1] = bad_val

        # Explicit backend="metal" MUST reject and leave C bit-for-bit untouched.
        C_metal = C0.copy()
        with pytest.raises(RuntimeError):
            ctx.gemm(
                A, B, alpha=alpha, beta=beta, C=C_metal, s=s,
                scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
                backend="metal",
            )
        assert np.array_equal(C_metal.view(np.uint64), C0.view(np.uint64))

        # backend="auto" with auto_min_flops=1 attempts Metal and falls back cleanly.
        C_auto = C0.copy()
        _, info = ctx.gemm(
            A, B, alpha=alpha, beta=beta, C=C_auto, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="auto", auto_min_flops=1, return_info=True,
        )
        assert info["fell_back_nonfinite"] is True
        assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
        assert info["actual_backend"] in (
            OZAKI_BACKEND_CPU_NEON,
            OZAKI_BACKEND_ACCELERATE,
            OZAKI_BACKEND_OPENBLAS,
        )
        assert not np.all(np.isfinite(C_auto))

    # beta == 0.0 MUST NEVER read NaN-poisoned C0 (both vec4 and vec2).
    C_poison = np.full((M, N), math.nan, dtype=np.float64)
    oracle = _run_fraction_oracle(A_base, B_base, None, 1.0, 0.0, s, OZAKI_SCALE_FAST)
    ctx.gemm(
        A_base, B_base, alpha=1.0, beta=0.0, C=C_poison, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal",
    )
    assert np.array_equal(C_poison.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))


# ---------------------------------------------------------------------------
# 7. High-s batched DGEMM fallback & GPU DSYRK Cholesky (upper CRT)
# ---------------------------------------------------------------------------


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_batched_dgemm_parity(ctx, s):
    """s=19..24 batched calls cleanly bypass batched.lib (s<=18) to per-item Metal DGEMM."""
    rng = np.random.default_rng(7700 + s)
    batch, M, N, K = 3, 12, 12, 24
    A3 = rng.standard_normal((batch, M, K))
    B3 = rng.standard_normal((batch, K, N))
    C3_init = rng.standard_normal((batch, M, N))

    C3_got = C3_init.copy()
    _, info = ctx.gemm_batched(
        A3, B3, alpha=-1.0, beta=1.0, C_batch=C3_got, s=s,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", return_info=True,
    )
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    assert info["actual_s"] == s

    for b in range(batch):
        seq = C3_init[b].copy()
        ctx.gemm(
            A3[b], B3[b], alpha=-1.0, beta=1.0, C=seq, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal",
        )
        assert np.array_equal(C3_got[b].view(np.uint64), seq.view(np.uint64))


@requires_phase4_metal_blas
@pytest.mark.parametrize("s", (19, 20, 22, 24))
def test_high_s_cholesky_gpu_dsyrk_upper_crt(ctx, s):
    """Hybrid Cholesky GPU_DSYRK exercises crt_limb16_const_vec4_ep_pow2_upper_s{S}."""
    rng = np.random.default_rng(7800 + s)
    N = 160
    G = rng.standard_normal((N, N))
    A = (G @ G.T) / N + float(N) * np.eye(N, dtype=np.float64)
    # Poison strict upper triangle with distinct sentinel values to verify bit-exact preservation.
    A_in = A.copy()
    iu = np.triu_indices(N, k=1)
    A_in[iu] = 12345.0 + np.arange(len(iu[0]), dtype=np.float64) * 1e-3

    res = hybrid_cholesky_factor(
        ctx, A_in, nb=32, s=s, chol_mode="gpu_dsyrk",
        gpu_min_trailing=32, trailing_backend="metal",
    )
    assert res["info"] == 0
    L_out = res["L"]
    # Strict upper triangle preserved bit-for-bit.
    assert np.array_equal(L_out[iu].view(np.uint64), A_in[iu].view(np.uint64))

    L_lower = np.tril(L_out)
    rel_err = float(np.linalg.norm(L_lower @ L_lower.T - A, ord=np.inf) / np.linalg.norm(A, ord=np.inf))
    assert rel_err < 1e-14


@requires_phase4_metal_blas
def test_high_s_lazy_shader_load_survives_chdir_root(monkeypatch):
    """Fresh MetalContext compiles only s<=18 at create(); lazy ozaki_crt_high_s.metal
    loading for s=20 (default vec2, explicit vec4, and epilogue) succeeds after chdir('/')."""
    rng = np.random.default_rng(7920)
    M, N, K, s = 8, 8, 48, 20
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    C0 = rng.standard_normal((M, N))

    oracle_fast = _run_fraction_oracle(A, B, None, 1.0, 0.0, s, OZAKI_SCALE_FAST)
    oracle_ep = _run_fraction_oracle(A, B, C0, 0.1, 0.3, s, OZAKI_SCALE_FAST)

    with MetalContext() as fresh_ctx:
        monkeypatch.chdir("/")
        # 1. Default vec2 path triggers lazy compile of ozaki_crt_high_s.metal from cached shader_dir.
        monkeypatch.delenv("OZAKI_CRT_HIGH_S_VEC2", raising=False)
        c_v2, info_v2 = fresh_ctx.gemm(
            A, B, alpha=1.0, beta=0.0, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal", return_info=True,
        )
        assert info_v2["actual_backend"] == OZAKI_BACKEND_METAL
        assert info_v2["actual_s"] == s
        assert np.array_equal(c_v2.view(np.uint64), oracle_fast["C_quant_staged"].view(np.uint64))

        # 2. Explicit vec4 diagnostic path (OZAKI_CRT_HIGH_S_VEC2=0) bit-exact vs default vec2.
        monkeypatch.setenv("OZAKI_CRT_HIGH_S_VEC2", "0")
        c_v4 = fresh_ctx.gemm(
            A, B, alpha=1.0, beta=0.0, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal",
        )
        assert np.array_equal(c_v4.view(np.uint64), c_v2.view(np.uint64))

        # 3. General epilogue path from ozaki_crt_high_s.metal under chdir("/").
        c_ep = C0.copy()
        fresh_ctx.gemm(
            A, B, alpha=0.1, beta=0.3, C=c_ep, s=s,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal",
        )
        assert np.array_equal(c_ep.view(np.uint64), oracle_ep["C_quant_staged"].view(np.uint64))
