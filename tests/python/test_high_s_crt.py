"""CRT widths, epilogues, encoding shifts and pre-write guards for s=19..24."""

from __future__ import annotations

import math

import numpy as np
import pytest

import _oracle as c_oracle
from _gemm_checks import check_bits, check_nonfinite
from acceptance_numerics import ulp_distance
from metal_ozaki._abi import (
    OZAKI_BACKEND_METAL,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_LIMB16,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
)
from _oracle import OZAKI_DIST_PHI
from metal_ozaki import MetalContext, metal_is_available
from _solver_helpers import hybrid_cholesky_factor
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

VEC2 = "OZAKI_CRT_HIGH_S_VEC2"

pytestmark = pytest.mark.skipif(
    not metal_is_available(),
    reason="libmetal_ozaki.dylib does not export Metal BLAS symbols or Metal is unavailable",
)


def _check_zero_ulp(actual, expected):
    assert actual.shape == expected.shape
    for index in np.ndindex(actual.shape):
        assert ulp_distance(actual[index], expected[index]) == 0, f"at {index}"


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


def _run_fraction_oracle(a, b, c0, alpha, beta, s, scale_mode=OZAKI_SCALE_FAST):
    _, trace = c_oracle.dgemm_ref(a, b, s=s, scale_mode=scale_mode, return_trace=True)
    oracle = ozaki_blas_exact_python(
        a, b, c0, alpha, beta, STANDARD_MODULI[:s], trace["mu_A"].tolist(), trace["nu_B"].tolist()
    )
    assert oracle["range_violations"] == 0
    return oracle


def _product(ctx, a, b, s, *, alpha=1.0, scale_mode=OZAKI_SCALE_FAST, **options):
    return ctx.gemm(a, b, alpha=alpha, beta=0.0, s=s, scale_mode=scale_mode,
                    crt_mode=OZAKI_CRT_LIMB16, backend="metal", **options)


def _normal_matrices(seed, m, n, k, order):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(shape).copy(order=order) for shape in ((m, k), (k, n), (m, n))]


@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_fast_path_64pt_fraction_vec4_and_vec2(ctx, monkeypatch, s):
    rng = np.random.default_rng(7100 + s)
    a = rng.standard_normal((8, 64))
    b = rng.standard_normal((64, 8))
    oracle = _run_fraction_oracle(a, b, None, 1.0, 0.0, s)

    def check_width():
        got, info = _product(ctx, a, b, s, return_info=True)
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8
        assert info["actual_s"] == s
        check_bits(got, oracle["C_quant_staged"])
        _check_zero_ulp(got, oracle["C_unquant_exact"])
        return got

    monkeypatch.delenv(VEC2, raising=False)
    default = check_width()
    monkeypatch.setenv(VEC2, "0")
    check_bits(check_width(), default)
    # Empty selects the default vec2 and the two false spellings select vec4.
    for value in ("", "n", "F"):
        monkeypatch.setenv(VEC2, value)
        check_bits(_product(ctx, a, b, s), default)

    ref = np.zeros((8, 8))
    c_oracle.dgemm_blas_ref(a, b, alpha=1.0, beta=0.0, C=ref, s=s,
                            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT)
    check_bits(default, ref)


@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize("N", [10, 7])
def test_high_s_fast_path_auto_vec2_and_odd_scalar(ctx, monkeypatch, s, N):
    """N=10 forces vec2 even when disabled. Odd N=7 uses the scalar path."""
    monkeypatch.setenv(VEC2, "0")
    rng = np.random.default_rng(7150 + s * 13 + N)
    a = rng.standard_normal((6, 48))
    b = rng.standard_normal((48, N))
    oracle = _run_fraction_oracle(a, b, None, 1.0, 0.0, s)
    got = _product(ctx, a, b, s)
    check_bits(got, oracle["C_quant_staged"])
    _check_zero_ulp(got, oracle["C_unquant_exact"])


def _check_epilogue(ctx, a, b, c0, alpha, beta, s, order, *, report=True):
    """Compare quantized bits, staged FP64 rounding and the unquantized exact error."""
    oracle = _run_fraction_oracle(a, b, c0, alpha, beta, s)
    got = c0.copy(order=order)
    options = dict(alpha=alpha, beta=beta, C=got, order=order, s=s, scale_mode=OZAKI_SCALE_FAST,
                   crt_mode=OZAKI_CRT_LIMB16, backend="metal")
    if report:
        _, info = ctx.gemm(a, b, return_info=True, **options)
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["actual_s"] == s
    else:
        ctx.gemm(a, b, **options)
    check_bits(got, oracle["C_quant_staged"])
    _check_zero_ulp(got, _unquant_staged_blas(a, b, c0, alpha, beta))
    error = _componentwise_rel_err(got, oracle["C_unquant_exact"], a, b, alpha=alpha, beta=beta, C0=c0)
    assert error < FP64_EPS
    return got


@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize(("order", "M", "N"), [
    ("C", 8, 8),   # row major
    ("F", 8, 8),   # column major with swapped operands
    ("F", 16, 4),  # M > 2*N uses the direct column-major epilogue
])
def test_high_s_pow2_epilogue_64pt_fraction_rowmajor_and_colmajor(ctx, s, order, M, N):
    a, b, c0 = _normal_matrices(7200 + s * 17 + M, M, N, 48, order)
    _check_epilogue(ctx, a, b, c0, -1.0, 1.0, s, order)
    _check_epilogue(ctx, a, b, c0, 0.5, -1.0, s, order, report=False)


@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_colmajor_ep_pow2_multi_tile_parity(ctx, s):
    """M=68, N=16 spans multiple 32x16 shared-memory tiles."""
    a, b, c0 = _normal_matrices(7250 + s, 68, 16, 48, "F")
    options = dict(alpha=-1.0, beta=1.0, order="F", s=s, scale_mode=OZAKI_SCALE_FAST)
    got = c0.copy(order="F")
    ctx.gemm(a, b, C=got, crt_mode=OZAKI_CRT_LIMB16, backend="metal", **options)
    ref = c0.copy(order="F")
    c_oracle.dgemm_blas_ref(a, b, C=ref, crt_mode=OZAKI_CRT_EXACT_INT, **options)
    check_bits(got, ref)


@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize("order", ["C", "F"])
def test_high_s_general_epilogue_64pt_fraction(ctx, s, order):
    a, b, c0 = _normal_matrices(7300 + s, 8, 8, 48, order)
    got = _check_epilogue(ctx, a, b, c0, 0.1, 0.3, s, order)
    ref = c0.copy(order=order)
    c_oracle.dgemm_blas_ref(a, b, alpha=0.1, beta=0.3, C=ref, order=order, s=s,
                            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT)
    check_bits(got, ref)


@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_single_vs_double_rounding_alpha(ctx, s):
    """Q=2^54+2 and alpha=1.5 distinguish single and double rounding on all four lanes."""
    a = np.tile(np.array([[float(1 << 52), 1.0]]), (4, 1))
    b = np.tile(np.array([[4.0], [2.0]]), (1, 4))
    oracle = _run_fraction_oracle(a, b, None, 1.5, 0.0, s)
    single = oracle["P_single_round"]
    assert f64_bits(single[0, 0]) != f64_bits(oracle["P_double_round"][0, 0])
    check_bits(_product(ctx, a, b, s, alpha=1.5), single)


@pytest.mark.parametrize("s", HIGH_S_VALUES)
def test_high_s_encode_shift_regimes_and_vec2_parity(ctx, monkeypatch, s):
    """Mix 12 <= shift < 64 and shift >= 64 in one row and column."""
    rng = np.random.default_rng(7400 + s)
    a = rng.standard_normal((64, 64))
    b = rng.standard_normal((64, 64))
    a[0, :5] = [1e6, 1e-18, -2.5e-16, 3.0e-12, 1.0]
    b[:5, 0] = [-1e5, 1e-17, 5.0e-14, -7.0e-10, 2.0]
    ref = np.zeros((64, 64))
    c_oracle.dgemm_blas_ref(a, b, alpha=1.0, beta=0.0, C=ref, s=s,
                            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_EXACT_INT)
    monkeypatch.delenv(VEC2, raising=False)
    default = _product(ctx, a, b, s)
    check_bits(default, ref)
    monkeypatch.setenv(VEC2, "0")
    check_bits(_product(ctx, a, b, s), default)


def test_high_s_wide_phi4_s20_beats_fp64_eps(ctx, monkeypatch):
    """Wide exponent spread makes s=20 more accurate than s=16."""
    a = c_oracle.generate_matrix(8, 64, OZAKI_DIST_PHI, 4.0, seed=5041)
    b = c_oracle.generate_matrix(64, 8, OZAKI_DIST_PHI, 4.0, seed=5042)
    exact = fraction_blas_f64(a, b, None, 1.0, 0.0)
    c16 = _product(ctx, a, b, 16, scale_mode=OZAKI_SCALE_ACCU)
    err16 = _componentwise_rel_err(c16, exact, a, b)

    oracle = _run_fraction_oracle(a, b, None, 1.0, 0.0, 20, OZAKI_SCALE_ACCU)
    monkeypatch.delenv(VEC2, raising=False)
    default = _product(ctx, a, b, 20, scale_mode=OZAKI_SCALE_ACCU)
    monkeypatch.setenv(VEC2, "0")
    vec4 = _product(ctx, a, b, 20, scale_mode=OZAKI_SCALE_ACCU)
    check_bits(default, oracle["C_quant_staged"])
    check_bits(vec4, default)
    err20 = _componentwise_rel_err(default, exact, a, b)
    assert err20 < FP64_EPS
    assert err20 < err16

    monkeypatch.delenv(VEC2, raising=False)
    for s in HIGH_S_VALUES:
        fast = _run_fraction_oracle(a, b, None, 1.0, 0.0, s)
        got = _product(ctx, a, b, s)
        check_bits(got, fast["C_quant_staged"])
        if s >= 20:
            assert _componentwise_rel_err(got, exact, a, b) < FP64_EPS, f"s={s}"


@pytest.mark.parametrize("s", HIGH_S_VALUES)
@pytest.mark.parametrize("use_vec2", [True, False])
def test_high_s_prewrite_nonfinite_leaves_c_untouched(ctx, monkeypatch, s, use_vec2):
    if use_vec2:
        monkeypatch.delenv(VEC2, raising=False)
    else:
        monkeypatch.setenv(VEC2, "0")
    rng = np.random.default_rng(7600 + s)
    a = rng.uniform(-1.0, 1.0, size=(8, 16))
    b = rng.uniform(-1.0, 1.0, size=(16, 8))
    c0 = rng.uniform(-1.0, 1.0, size=(8, 8))
    for source, bad_val, alpha, beta in (
        ("A", math.nan, 1.0, 0.0),
        ("A", math.inf, -1.0, 1.0),
        ("B", -math.inf, 1.0, 0.0),
        ("B", math.nan, 0.1, 0.3),
        ("C", math.nan, -1.0, 1.0),
        ("C", math.inf, 0.1, 0.3),
    ):
        x, y, z = a.copy(), b.copy(), c0.copy()
        {"A": x, "B": y, "C": z}[source][-1, -1] = bad_val
        check_nonfinite(ctx, x, y, z, alpha=alpha, beta=beta, s=s,
                        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16)

    # A poisoned C is inactive for beta=0.
    dest = np.full((8, 8), math.nan)
    oracle = _run_fraction_oracle(a, b, None, 1.0, 0.0, s)
    _product(ctx, a, b, s, C=dest)
    check_bits(dest, oracle["C_quant_staged"])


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
        check_bits(C3_got[b], seq)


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
    check_bits(L_out[iu], A_in[iu])

    L_lower = np.tril(L_out)
    rel_err = float(np.linalg.norm(L_lower @ L_lower.T - A, ord=np.inf) / np.linalg.norm(A, ord=np.inf))
    assert rel_err < 1e-14


def test_high_s_lazy_shader_load_survives_chdir_root(monkeypatch):
    """Exercise lazy shader lookup from the cached directory after chdir('/')."""
    a, b, c0 = _normal_matrices(7920, 8, 8, 48, "C")
    fast = _run_fraction_oracle(a, b, None, 1.0, 0.0, 20)
    epilogue = _run_fraction_oracle(a, b, c0, 0.1, 0.3, 20)
    with MetalContext() as fresh:
        monkeypatch.chdir("/")
        monkeypatch.delenv(VEC2, raising=False)
        default, info = _product(fresh, a, b, 20, return_info=True)
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["actual_s"] == 20
        check_bits(default, fast["C_quant_staged"])
        monkeypatch.setenv(VEC2, "0")
        check_bits(_product(fresh, a, b, 20), default)
        dest = c0.copy()
        fresh.gemm(a, b, alpha=0.1, beta=0.3, C=dest, s=20, scale_mode=OZAKI_SCALE_FAST,
                   crt_mode=OZAKI_CRT_LIMB16, backend="metal")
        check_bits(dest, epilogue["C_quant_staged"])
