"""Phase 5 Metal ZGEMM (2M + 4M) and Prepared-B (real & complex) test suite."""

from __future__ import annotations

import ast
import ctypes
from pathlib import Path

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki import _metal_profile as profile_abi
from metal_ozaki import zgemm as zgemm_mod
from metal_ozaki._lib import (
    OZAKI_COL_MAJOR,
    OZAKI_CRT_LIMB16,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
)
from metal_ozaki.metal import (
    OZAKI_BACKEND_AUTO,
    OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_METAL,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64,
    MetalContext,
    metal_has_phase5_zgemm,
    metal_has_prepare_b_dgemm,
)
from py_oracle import ozaki_zgemm_exact_python
from metal_ozaki.zgemm import (
    OZAKI_CONJ_TRANS,
    OZAKI_Z2M_MAX_MODULI,
    OZAKI_ZGEMM_ALGO_2M,
    OZAKI_ZGEMM_ALGO_4M,
    OZAKI_ZGEMM_ALGO_AUTO,
    Complex64,
    PreparedB,
    PreparedBComplex,
    ZgemmInfo,
    ZgemmOptions,
)

requires_phase5_zgemm = pytest.mark.skipif(
    not metal_has_phase5_zgemm(),
    reason="libmetal_ozaki.dylib does not export Phase 5 Metal ZGEMM symbols or Metal is unavailable",
)

requires_prepare_b_dgemm = pytest.mark.skipif(
    not metal_has_prepare_b_dgemm(),
    reason="libmetal_ozaki.dylib does not export Phase 5 real-DGEMM prepare_b symbols or Metal is unavailable",
)


@pytest.fixture(scope="module")
def ctx():
    with MetalContext() as c:
        yield c


def _c128_bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    au = np.ascontiguousarray(a, dtype=np.complex128).view(np.uint64)
    bu = np.ascontiguousarray(b, dtype=np.complex128).view(np.uint64)
    return bool(np.array_equal(au, bu))


def _f64_bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    au = np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)
    bu = np.ascontiguousarray(b, dtype=np.float64).view(np.uint64)
    return bool(np.array_equal(au, bu))


# ---------------------------------------------------------------------------
# 1. ABI Layout, Constants, Validation, and Zero-Bare-Assert Audit
# ---------------------------------------------------------------------------


def test_zgemm_constants_and_abi_sizes():
    assert metal_ozaki.OZAKI_CONJ_TRANS == 113
    assert metal_ozaki.OZAKI_Z2M_MAX_MODULI == 22
    assert metal_ozaki.OZAKI_ZGEMM_ALGO_AUTO == 0
    assert metal_ozaki.OZAKI_ZGEMM_ALGO_2M == 1
    assert metal_ozaki.OZAKI_ZGEMM_ALGO_4M == 2
    for sym in (
        "OZAKI_CONJ_TRANS",
        "OZAKI_Z2M_MAX_MODULI",
        "OZAKI_ZGEMM_ALGO_AUTO",
        "OZAKI_ZGEMM_ALGO_2M",
        "OZAKI_ZGEMM_ALGO_4M",
        "PreparedB",
        "PreparedBComplex",
    ):
        assert sym in metal_ozaki.__all__

    assert ctypes.sizeof(Complex64) == 16
    assert ctypes.sizeof(ZgemmOptions) == 48
    assert ctypes.sizeof(ZgemmInfo) == 192
    assert ZgemmOptions.auto_min_flops.offset == 40
    assert ZgemmOptions.auto_min_flops.size == 8

    prof_sz = ctypes.sizeof(profile_abi.Profile)
    assert prof_sz == 152
    assert ZgemmInfo.profile.offset == 0
    tail_fields = (
        "actual_backend",
        "precision_semantics",
        "actual_s",
        "actual_zgemm_algo",
        "fell_back_nonfinite",
        "fell_back_imbalance",
        "packed_a",
        "packed_b",
        "packed_c",
        "pad0",
    )
    for idx, fname in enumerate(tail_fields):
        desc = getattr(ZgemmInfo, fname)
        assert desc.offset == prof_sz + 4 * idx
        assert desc.size == 4


def test_zero_bare_asserts_in_zgemm_and_metal_wrappers():
    wrapper_dir = Path(zgemm_mod.__file__).resolve().parent
    for fname in ("zgemm.py", "metal.py", "__init__.py"):
        src = (wrapper_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert bare_asserts == [], f"Found bare assert in {fname} at lines {bare_asserts}"


def test_zgemm_option_and_input_validation_strict():
    with pytest.raises(TypeError):
        zgemm_mod.validate_complex_scalar(True, "alpha")
    with pytest.raises(TypeError):
        zgemm_mod.validate_complex_scalar("1+2j", "alpha")
    with pytest.raises(TypeError):
        zgemm_mod.parse_zgemm_algo(True)
    with pytest.raises(ValueError):
        zgemm_mod.parse_zgemm_algo("3m")
    with pytest.raises(ValueError):
        zgemm_mod.parse_complex_trans_conj("C", True, "trans_a", "conj_a")
    with pytest.raises(TypeError):
        zgemm_mod.parse_complex_trans_conj("N", 1, "trans_a", "conj_a")
    with pytest.raises(ValueError):
        zgemm_mod.setup_zgemm_options(4, s=23, algo="2m")
    with pytest.raises(TypeError):
        zgemm_mod.prepare_complex_input_operand(np.ones((2, 2), dtype=bool), False, False, OZAKI_ROW_MAJOR, "A")
    with pytest.raises(TypeError):
        zgemm_mod.prepare_complex_input_operand([[True, False], [False, True]], False, False, OZAKI_ROW_MAJOR, "A")
    with pytest.raises(ValueError):
        zgemm_mod.prepare_complex_output_c(None, 2, 2, Complex64(0.0, 1.0), OZAKI_ROW_MAJOR)


# ---------------------------------------------------------------------------
# 2. Live GPU ZGEMM: 2M (s=15,18,22) & 4M (s=14,16,24) vs Exact Fraction Oracle
# ---------------------------------------------------------------------------


@requires_phase5_zgemm
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_a", ["N", "T", "C"])
@pytest.mark.parametrize("trans_b", ["N", "T", "C"])
def test_zgemm_all_18_layouts_2m_and_4m_vs_fraction_oracle(ctx, order, trans_a, trans_b):
    rng = np.random.default_rng(100 + ord(order) + 7 * ord(trans_a) + 13 * ord(trans_b))
    M, N, K = 7, 6, 9

    a_shape = (M, K) if trans_a == "N" else (K, M)
    b_shape = (K, N) if trans_b == "N" else (N, K)

    # Padded views to exercise non-tight leading dimensions
    a_pad = np.full((a_shape[0] + 2, a_shape[1] + 3), np.nan + 1j * np.nan, dtype=np.complex128, order=order)
    b_pad = np.full((b_shape[0] + 3, b_shape[1] + 2), np.nan + 1j * np.nan, dtype=np.complex128, order=order)
    c_pad = np.full((M + 2, N + 3), np.nan + 1j * np.nan, dtype=np.complex128, order=order)

    A = a_pad[: a_shape[0], : a_shape[1]]
    B = b_pad[: b_shape[0], : b_shape[1]]
    A[...] = rng.uniform(-1.0, 1.0, a_shape) + 1j * rng.uniform(-1.0, 1.0, a_shape)
    B[...] = rng.uniform(-1.0, 1.0, b_shape) + 1j * rng.uniform(-1.0, 1.0, b_shape)

    alpha = 0.25 - 0.75j
    beta = 0.0 + 0.0j if (trans_a == "N" and trans_b == "N") else (-0.5 + 0.25j)

    C0_active = None
    if beta != 0:
        C0_active = rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N))
    oracle = ozaki_zgemm_exact_python(
        A, B, C0_active, alpha, beta, trans_a=trans_a, trans_b=trans_b
    )["C_unquant_exact"]

    for algo, s_val in (("2m", 18), ("4m", 16)):
        c_buf = c_pad.copy(order=order)
        C_view = c_buf[:M, :N]
        if beta != 0:
            C_view[...] = C0_active
        else:
            # Poison active C0 with NaN when beta == 0 to verify write-only contract
            C_view[...] = np.nan + 1j * np.nan

        out, info = ctx.zgemm(
            A, B,
            alpha=alpha, beta=beta, C=C_view,
            trans_a=trans_a, trans_b=trans_b,
            order=order, s=s_val, algo=algo, backend="metal",
            return_info=True,
        )
        assert out is C_view
        assert info["actual_backend"] == OZAKI_BACKEND_METAL
        assert info["actual_s"] == s_val
        assert info["algo_name"] == algo
        assert info["precision_semantics"] == OZAKI_PRECISION_EMULATED_INT8

        # Padding elements must remain NaN untouched
        assert np.all(np.isnan(c_buf[M:, :].real))
        assert np.all(np.isnan(c_buf[:, N:].real))

        rel = np.max(np.abs(out - oracle) / (np.abs(oracle) + 1.0))
        assert rel <= 1e-14, f"order={order} ta={trans_a} tb={trans_b} algo={algo}: rel={rel:.3e}"


@requires_phase5_zgemm
@pytest.mark.parametrize("algo,s_val,tol", [
    ("2m", 15, 5e-13),
    ("2m", 18, 1e-14),
    ("2m", 22, 1e-14),
    ("4m", 14, 5e-13),
    ("4m", 16, 1e-14),
    ("4m", 24, 1e-14),
])
def test_zgemm_moduli_spectrum_and_conj_notrans(ctx, algo, s_val, tol):
    rng = np.random.default_rng(2025 + s_val)
    M, N, K = 11, 9, 13
    A = rng.uniform(-1.0, 1.0, (M, K)) + 1j * rng.uniform(-1.0, 1.0, (M, K))
    B = rng.uniform(-1.0, 1.0, (K, N)) + 1j * rng.uniform(-1.0, 1.0, (K, N))
    C0 = rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N))
    alpha = 0.1 - 0.3j
    beta = 0.5 - 0.25j

    oracle = ozaki_zgemm_exact_python(A, B, C0, alpha, beta)["C_unquant_exact"]
    C_out, info = ctx.zgemm(
        A, B, alpha=alpha, beta=beta, C=C0.copy(),
        s=s_val, algo=algo, backend="metal", return_info=True,
    )
    assert info["actual_s"] == s_val
    assert info["algo_name"] == algo
    rel = np.max(np.abs(C_out - oracle) / (np.abs(oracle) + 1.0))
    assert rel <= tol, f"algo={algo} s={s_val} rel={rel:.3e} > {tol:.3e}"

    # Verify conj_a=True without transpose (trans_a=False, conj_a=True)
    C_conj = ctx.zgemm(A, B, conj_a=True, s=s_val, algo=algo, backend="metal")
    expected_conj = np.conj(A) @ B
    rel_conj = np.max(np.abs(C_conj - expected_conj) / (np.abs(expected_conj) + 1.0))
    assert rel_conj <= tol


@requires_phase5_zgemm
@pytest.mark.parametrize("algo,s_val", [("2m", 18), ("4m", 16)])
def test_zgemm_hermitian_preservation(ctx, algo, s_val):
    rng = np.random.default_rng(777)
    M, K = 20, 29
    A = rng.uniform(-1.0, 1.0, (M, K)) + 1j * rng.uniform(-1.0, 1.0, (M, K))

    H, info = ctx.zgemm(
        A, A, trans_b=True, conj_b=True, s=s_val, algo=algo, backend="metal", return_info=True
    )
    assert info["algo_name"] == algo
    assert np.all(np.diag(H).imag == 0.0), f"Nonzero imaginary diagonal in {algo}: {np.diag(H).imag}"
    asym = np.max(np.abs(H - H.conj().T))
    assert asym <= 1e-14, f"Hermitian asymmetry {asym:.3e} > 1e-14"


@requires_phase5_zgemm
def test_zgemm_scale_imbalance_fallback_to_4m_and_componentwise_im_accuracy(ctx):
    rng = np.random.default_rng(4242)
    M, N, K = 12, 10, 16
    A = rng.uniform(0.5, 1.5, (M, K)) + 1j * (rng.uniform(0.5, 1.5, (M, K)) * 1e-12)
    B = rng.uniform(0.5, 1.5, (K, N)) + 1j * (rng.uniform(0.5, 1.5, (K, N)) * 1e-12)
    C0 = rng.uniform(-1.0, 1.0, (M, N)) + 1j * (rng.uniform(-1.0, 1.0, (M, N)) * 1e-12)

    oracle = ozaki_zgemm_exact_python(A, B, C0, alpha=1.0 + 0.0j, beta=1.0 + 0.0j)["C_unquant_exact"]

    # AUTO detects Re/Im imbalance (~40 bits > 12), aborts 2M without touching C0, replays via 4M
    C_auto = C0.copy()
    out, info = ctx.zgemm(
        A, B, alpha=1.0, beta=1.0, C=C_auto,
        s=18, algo="auto", imbalance_delta_bits=12, backend="metal", return_info=True,
    )
    assert out is C_auto
    assert info["fell_back_imbalance"] is True
    assert info["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_4M
    assert info["algo_name"] == "4m"
    assert info["actual_s"] == 16

    rel_re = np.max(np.abs(out.real - oracle.real) / (np.abs(oracle.real) + 1e-30))
    rel_im = np.max(np.abs(out.imag - oracle.imag) / (np.abs(oracle.imag) + 1e-30))
    assert rel_re <= 1e-14, f"Imbalance 4M Re rel_err={rel_re:.3e}"
    assert rel_im <= 1e-14, f"Imbalance 4M Im rel_err={rel_im:.3e} (must not degrade by 33 bits!)"

    # Disabling imbalance detection (delta=0) keeps 2M
    _, info_no_fb = ctx.zgemm(
        A, B, s=18, algo="auto", imbalance_delta_bits=0, backend="metal", return_info=True
    )
    assert info_no_fb["fell_back_imbalance"] is False
    assert info_no_fb["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_2M


@requires_phase5_zgemm
@pytest.mark.parametrize("algo", ["auto", "2m", "4m"])
def test_zgemm_nonfinite_prewrite_metal_vs_auto(ctx, algo):
    rng = np.random.default_rng(999)
    M, N, K = 8, 8, 8
    A = rng.uniform(-1.0, 1.0, (M, K)) + 1j * rng.uniform(-1.0, 1.0, (M, K))
    B = rng.uniform(-1.0, 1.0, (K, N)) + 1j * rng.uniform(-1.0, 1.0, (K, N))
    C0 = rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N))

    # 1. NaN in A under explicit METAL -> RuntimeError, C untouched bit-for-bit
    A_nan = A.copy()
    A_nan[2, 3] = complex(1.0, np.nan)
    C_guard = C0.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A_nan, B, C=C_guard, algo=algo, backend="metal")
    assert _c128_bits_equal(C_guard, C0)

    # 2. Inf in C0 with beta != 0 under explicit METAL -> RuntimeError, C untouched
    C_inf = C0.copy()
    C_inf[1, 2] = complex(np.inf, 0.0)
    C_inf_snap = C_inf.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, beta=1.0 + 0.0j, C=C_inf, algo=algo, backend="metal")
    assert _c128_bits_equal(C_inf, C_inf_snap)

    # 3. AUTO with auto_min_flops=1 tries Metal, sees NaN in A, falls back cleanly to CPU
    C_auto, info = ctx.zgemm(
        A_nan, B, C=C0.copy(), algo=algo, backend="auto", auto_min_flops=1, return_info=True
    )
    assert info["fell_back_nonfinite"] is True
    assert info["actual_backend"] != OZAKI_BACKEND_METAL
    assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
    assert np.any(np.isnan(C_auto))


@requires_phase5_zgemm
def test_zgemm_swizzle_and_overlap_rejection(ctx):
    rng = np.random.default_rng(31415)
    A = rng.uniform(-1.0, 1.0, (24, 24)) + 1j * rng.uniform(-1.0, 1.0, (24, 24))
    B = rng.uniform(-1.0, 1.0, (24, 24)) + 1j * rng.uniform(-1.0, 1.0, (24, 24))

    c0 = ctx.zgemm(A, B, s=18, algo="2m", backend="metal", tile_swizzle_log2=0)
    c2 = ctx.zgemm(A, B, s=18, algo="2m", backend="metal", tile_swizzle_log2=2)
    c3 = ctx.zgemm(A, B, s=18, algo="2m", backend="metal", tile_swizzle_log2=3)
    assert _c128_bits_equal(c0, c2)
    assert _c128_bits_equal(c0, c3)

    # Overlap C == A must raise RuntimeError and leave A untouched
    snap = A.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, C=A, backend="metal")
    assert _c128_bits_equal(A, snap)


# ---------------------------------------------------------------------------
# 3. Prepared-B Tests: Real DGEMM (ctx.prepare_b) & Complex ZGEMM (ctx.prepare_b_complex)
# ---------------------------------------------------------------------------


@requires_prepare_b_dgemm
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_b", [False, True])
def test_prepare_b_dgemm_bit_exact_after_poisoning_b(ctx, order, trans_b):
    rng = np.random.default_rng(500 + ord(order) + int(trans_b))
    M, N, K = 17, 15, 21
    b_shape = (K, N) if not trans_b else (N, K)
    B_orig = np.array(rng.uniform(-1.0, 1.0, b_shape), dtype=np.float64, order=order)
    B_mut = B_orig.copy(order=order)

    # Default prepare_b s must be true-FP64 s=16.
    with ctx.prepare_b(B_mut, trans_b=trans_b, order=order, backend="metal") as pb:
        assert isinstance(pb, PreparedB)
        assert not pb.closed
        assert pb.shape == (K, N)
        assert pb.s == 16

        # Poison original B buffer completely!
        B_mut[...] = np.nan

        for trans_a in (False, True):
            a_shape = (M, K) if not trans_a else (K, M)
            A = np.array(rng.uniform(-1.0, 1.0, a_shape), dtype=np.float64, order=order)
            C0 = np.array(rng.uniform(-1.0, 1.0, (M, N)), dtype=np.float64, order=order)
            alpha = -0.35
            beta = 0.0 if not trans_a else 0.75

            C_pb, info_pb = pb.gemm(
                A, alpha=alpha, beta=beta,
                C=C0.copy(order=order) if beta != 0 else None,
                trans_a=trans_a, return_info=True,
            )
            C_un = ctx.gemm(
                A, B_orig, alpha=alpha, beta=beta,
                C=C0.copy(order=order) if beta != 0 else None,
                trans_a=trans_a, trans_b=trans_b, order=order, s=16, backend="metal",
            )
            assert info_pb["packed_b"] is False
            assert info_pb["actual_backend"] == OZAKI_BACKEND_METAL
            assert _f64_bits_equal(C_pb, C_un)

    assert pb.closed
    with pytest.raises(RuntimeError):
        pb.gemm(np.ones((M, K), dtype=np.float64, order=order))


@requires_phase5_zgemm
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_b", ["N", "T", "C"])
@pytest.mark.parametrize("algo,s_val", [("auto", 18), ("4m", 16)])
def test_prepare_b_complex_bit_exact_after_poisoning_b(ctx, order, trans_b, algo, s_val):
    rng = np.random.default_rng(800 + ord(order) + 3 * ord(trans_b) + s_val)
    M, N, K = 13, 11, 17
    b_shape = (K, N) if trans_b == "N" else (N, K)
    B_orig = np.array(
        rng.uniform(-1.0, 1.0, b_shape) + 1j * rng.uniform(-1.0, 1.0, b_shape),
        dtype=np.complex128, order=order,
    )
    B_mut = B_orig.copy(order=order)

    with ctx.prepare_b_complex(
        B_mut, trans_b=trans_b, order=order, s=s_val, algo=algo, backend="metal"
    ) as pbc:
        assert isinstance(pbc, PreparedBComplex)
        assert not pbc.closed
        assert pbc.shape == (K, N)

        # Poison original B buffer completely!
        B_mut[...] = np.nan + 1j * np.nan

        for trans_a in ("N", "T", "C"):
            a_shape = (M, K) if trans_a == "N" else (K, M)
            A = np.array(
                rng.uniform(-1.0, 1.0, a_shape) + 1j * rng.uniform(-1.0, 1.0, a_shape),
                dtype=np.complex128, order=order,
            )
            C0 = np.array(
                rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N)),
                dtype=np.complex128, order=order,
            )
            alpha = 0.2 - 0.6j
            beta = 0.0j if trans_a == "N" else (-0.4 + 0.3j)

            C_pb, info_pb = pbc.zgemm(
                A, alpha=alpha, beta=beta,
                C=C0.copy(order=order) if beta != 0 else None,
                trans_a=trans_a, return_info=True,
            )
            C_un = ctx.zgemm(
                A, B_orig, alpha=alpha, beta=beta,
                C=C0.copy(order=order) if beta != 0 else None,
                trans_a=trans_a, trans_b=trans_b, order=order,
                s=s_val, algo=algo, backend="metal",
            )
            assert info_pb["packed_b"] is False
            assert info_pb["actual_backend"] == OZAKI_BACKEND_METAL
            assert _c128_bits_equal(C_pb, C_un)

    assert pbc.closed
    with pytest.raises(RuntimeError):
        pbc.zgemm(np.ones((M, K), dtype=np.complex128, order=order))


@requires_phase5_zgemm
def test_prepare_b_complex_imbalance_fallback_after_poisoning_b(ctx):
    rng = np.random.default_rng(9090)
    M, N, K = 10, 9, 12
    B_orig = rng.uniform(0.5, 1.5, (K, N)) + 1j * (rng.uniform(0.5, 1.5, (K, N)) * 1e-12)
    A_imb = rng.uniform(0.5, 1.5, (M, K)) + 1j * (rng.uniform(0.5, 1.5, (M, K)) * 1e-12)
    oracle = ozaki_zgemm_exact_python(A_imb, B_orig)["C_unquant_exact"]

    B_mut = B_orig.copy()
    with ctx.prepare_b_complex(B_mut, s=18, algo="auto", backend="metal") as pbc:
        B_mut[...] = np.nan + 1j * np.nan
        C_out, info = pbc.zgemm(A_imb, return_info=True)
        assert info["fell_back_imbalance"] is True
        assert info["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_4M
        rel_im = np.max(np.abs(C_out.imag - oracle.imag) / (np.abs(oracle.imag) + 1e-30))
        assert rel_im <= 1e-14, f"Prepared-B complex imbalance Im rel_err={rel_im:.3e}"

    # Non-finite B rejected at prepare time
    B_bad = B_orig.copy()
    B_bad[0, 0] = complex(np.nan, 0.0)
    with pytest.raises(RuntimeError):
        ctx.prepare_b_complex(B_bad, s=18, algo="auto", backend="metal")

    # ACCU rejected at prepare time
    with pytest.raises(ValueError):
        ctx.prepare_b_complex(B_orig, s=18, scale_mode=OZAKI_SCALE_ACCU)


@requires_phase5_zgemm
def test_prepare_b_complex_2m_only_auto_imbalance_fallback(ctx):
    """[P1-1] 2M-only PreparedBComplex + algo='auto' must route imbalanced A or B cleanly to 4M."""
    rng = np.random.default_rng(9191)
    M, N, K = 10, 9, 12

    # (a) 2M-only pb (s=18, balanced B) + AUTO + imbalanced A=(1, 1e-6), beta=1.0
    B_bal = rng.uniform(0.5, 1.5, (K, N)) + 1j * rng.uniform(0.5, 1.5, (K, N))
    A_imb = rng.uniform(0.5, 1.5, (M, K)) + 1j * (rng.uniform(0.5, 1.5, (M, K)) * 1e-6)
    C0 = rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N))
    oracle_a = ozaki_zgemm_exact_python(A_imb, B_bal, C0, alpha=1.0 + 0.0j, beta=1.0 + 0.0j)[
        "C_unquant_exact"
    ]

    B_mut = B_bal.copy()
    with ctx.prepare_b_complex(B_mut, s=18, algo="2m", backend="metal") as pbc:
        B_mut[...] = np.nan + 1j * np.nan
        C_out, info = pbc.zgemm(A_imb, beta=1.0, C=C0.copy(), algo="auto", return_info=True)
        assert info["fell_back_imbalance"] is True
        assert info["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_4M
        assert info["algo_name"] == "4m"
        assert info["actual_s"] == 16
        rel = np.max(np.abs(C_out - oracle_a) / (np.abs(oracle_a) + 1.0))
        assert rel <= 1e-14, f"2M-only pb + AUTO + imbalanced A rel_err={rel:.3e}"

    # (b) 2M-only pb (s=14, imbalanced B=(1, 1e-10)) + AUTO + balanced real A (no B bypass!)
    B_imb = rng.uniform(0.5, 1.5, (K, N)) + 1j * (rng.uniform(0.5, 1.5, (K, N)) * 1e-10)
    A_bal = rng.uniform(0.5, 1.5, (M, K)).astype(np.complex128)
    oracle_b = ozaki_zgemm_exact_python(A_bal, B_imb)["C_unquant_exact"]

    B_mut2 = B_imb.copy()
    with ctx.prepare_b_complex(B_mut2, s=14, algo="2m", backend="metal") as pbc14:
        B_mut2[...] = np.nan + 1j * np.nan
        C_out, info = pbc14.zgemm(A_bal, algo="auto", return_info=True)
        assert info["fell_back_imbalance"] is True
        assert info["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_4M
        assert info["algo_name"] == "4m"
        assert info["actual_s"] == 16
        rel_re = np.max(np.abs(C_out.real - oracle_b.real) / (np.abs(oracle_b.real) + 1e-30))
        rel_im = np.max(np.abs(C_out.imag - oracle_b.imag) / (np.abs(oracle_b.imag) + 1e-30))
        assert rel_re <= 1e-14, f"2M-only pb(s=14) + AUTO + imbalanced B rel_re={rel_re:.3e}"
        assert rel_im <= 1e-14, f"2M-only pb(s=14) + AUTO + imbalanced B rel_im={rel_im:.3e}"


@requires_phase5_zgemm
def test_zgemm_8byte_aligned_non16byte_complex_views(ctx):
    """[Audit B P3-2] Accept 8B-aligned non-16B-aligned complex128 views (alignof==8); reject 4B."""
    rng = np.random.default_rng(7070)
    M, N, K = 8, 7, 9

    def _make_8b_only_view(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        nbytes = int(np.prod(shape)) * 16
        raw = np.empty(nbytes + 32, dtype=np.uint8)
        off = ((-raw.ctypes.data) % 16) + 8
        view = raw[off : off + nbytes].view(np.complex128).reshape(shape)
        assert view.ctypes.data % 8 == 0
        assert view.ctypes.data % 16 == 8
        return view, raw

    A, _ra = _make_8b_only_view((M, K))
    B, _rb = _make_8b_only_view((K, N))
    C0, _rc = _make_8b_only_view((M, N))
    A[...] = rng.uniform(-1.0, 1.0, (M, K)) + 1j * rng.uniform(-1.0, 1.0, (M, K))
    B[...] = rng.uniform(-1.0, 1.0, (K, N)) + 1j * rng.uniform(-1.0, 1.0, (K, N))
    C0[...] = rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N))

    oracle = ozaki_zgemm_exact_python(A, B, C0, alpha=0.5 - 0.25j, beta=0.25 + 0.5j)["C_unquant_exact"]

    for backend, algo, s_val in (
        ("metal", "2m", 18),
        ("metal", "4m", 16),
        ("cpu_neon", "auto", 18),
    ):
        C_view, _rc_run = _make_8b_only_view((M, N))
        C_view[...] = C0
        out = ctx.zgemm(
            A, B, alpha=0.5 - 0.25j, beta=0.25 + 0.5j, C=C_view,
            s=s_val, algo=algo, backend=backend,
        )
        assert out is C_view
        rel = np.max(np.abs(out - oracle) / (np.abs(oracle) + 1.0))
        assert rel <= 1e-14, f"8B-aligned view backend={backend} algo={algo} rel={rel:.3e}"

    # 4-byte-aligned (non-8B-aligned) complex128 view must still be rejected.
    raw4 = np.empty(4 * 16 + 32, dtype=np.uint8)
    off4 = ((-raw4.ctypes.data) % 8) + 4
    bad4 = raw4[off4 : off4 + 4 * 16].view(np.complex128).reshape((2, 2))
    assert bad4.ctypes.data % 8 == 4
    with pytest.raises(ValueError, match="8-byte aligned"):
        zgemm_mod.validate_complex_blas_view_strides(bad4, "A")


def test_prepared_b_and_context_close_clears_ptr_before_destroy():
    """[Audit B P3-4] close() clears self._ptr = None BEFORE invoking C destroy."""
    observed: list[tuple[str, bool]] = []

    class _FakeLib:
        def ozaki_metal_prepared_b_destroy(self, ptr):
            observed.append(("real", pb.closed))
            raise RuntimeError("boom")

        def ozaki_metal_prepared_b_zgemm_destroy(self, ptr):
            observed.append(("complex", pbc.closed))
            raise RuntimeError("boom")

    fake_lib = _FakeLib()
    pb = PreparedB(
        None, fake_lib, 0x1234,
        order=OZAKI_ROW_MAJOR, trans_b=OZAKI_NO_TRANS, K=2, N=2, s=16,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", cpu_fallback="auto", tile_swizzle_log2=0, auto_min_flops=0,
    )
    with pytest.raises(RuntimeError, match="boom"):
        pb.close()
    assert pb.closed is True
    assert observed[-1] == ("real", True)
    pb.close()  # Idempotent: must NOT call destroy a second time!
    assert len(observed) == 1

    pbc = PreparedBComplex(
        None, fake_lib, 0x5678,
        order=OZAKI_ROW_MAJOR, trans_b=OZAKI_NO_TRANS, K=2, N=2, s=18,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", cpu_fallback="auto", algo="auto",
        imbalance_delta_bits=12, tile_swizzle_log2=0, auto_min_flops=0,
    )
    with pytest.raises(RuntimeError, match="boom"):
        pbc.close()
    assert pbc.closed is True
    assert observed[-1] == ("complex", True)
    pbc.close()  # Idempotent: must NOT call destroy a second time!
    assert len(observed) == 2


@requires_phase5_zgemm
def test_audit_closeout_env_whitespace_and_sme_neon_mixed_zgemm(ctx, monkeypatch):
    """Regressions: leading-space negative env rejection, unused fallback env, OZAKI_BACKEND=sme_neon on ZGEMM."""
    rng = np.random.default_rng(808)
    A = rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float64)
    Za = (rng.uniform(-1.0, 1.0, (16, 16)) + 1j * rng.uniform(-1.0, 1.0, (16, 16))).astype(np.complex128)
    Zb = (rng.uniform(-1.0, 1.0, (16, 16)) + 1j * rng.uniform(-1.0, 1.0, (16, 16))).astype(np.complex128)

    # 1. Leading whitespace + negative sign in OZAKI_AUTO_MIN_FLOPS must be rejected (no UINT64_MAX wrap).
    monkeypatch.delenv("OZAKI_BACKEND", raising=False)
    monkeypatch.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)
    monkeypatch.setenv("OZAKI_AUTO_MIN_FLOPS", " -1")
    with pytest.raises(RuntimeError):
        ctx.gemm(A, B, backend="auto")
    with pytest.raises(RuntimeError):
        ctx.zgemm(Za, Zb, backend="auto")

    # 2. Unused OZAKI_AUTO_FALLBACK_CPU is ignored when OZAKI_BACKEND=metal is explicit.
    monkeypatch.delenv("OZAKI_AUTO_MIN_FLOPS", raising=False)
    monkeypatch.setenv("OZAKI_BACKEND", "metal")
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "bogus_unused")
    c_real, info_real = ctx.gemm(A, B, s=16, backend="auto", return_info=True)
    assert info_real["backend_name"] == "metal"
    assert np.allclose(c_real, A @ B, rtol=1e-13, atol=1e-13)
    c_z, info_z = ctx.zgemm(Za, Zb, s=18, backend="auto", return_info=True)
    assert info_z["backend_name"] == "metal"
    assert np.allclose(c_z, Za @ Zb, rtol=1e-13, atol=1e-13)

    # 3. Real-only OZAKI_BACKEND=sme_neon does not break ZGEMM or prepare_b_complex.
    monkeypatch.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)
    monkeypatch.setenv("OZAKI_BACKEND", "sme_neon")
    c_z2, info_z2 = ctx.zgemm(Za, Zb, s=18, backend="auto", return_info=True)
    assert info_z2["backend_name"] in ("metal", "openblas", "accelerate", "cpu_neon")
    assert np.allclose(c_z2, Za @ Zb, rtol=1e-13, atol=1e-13)
    with ctx.prepare_b_complex(Zb, s=18, backend="auto") as pb:
        c_pb = pb.zgemm(Za)
        assert np.allclose(c_pb, Za @ Zb, rtol=1e-13, atol=1e-13)


@requires_phase5_zgemm
def test_audit_regression_v1_zgemm_mpfr_overlap_and_prepared_b_4m(ctx):
    """Regressions: zgemm_mpfr P2-3/Inf/overlap/prec, conj-copy C overlap, PreparedBComplex s=18 -> algo='4m'."""
    from metal_ozaki import zgemm as zmod

    # 1. zgemm_mpfr P2-3 extreme cancellation + pure-real beta=(1,0) Inf non-poisoning + overlap + prec floor
    if bool(metal_ozaki.lib().ozaki_has_mpfr()):
        A1 = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        B1 = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        C1 = np.array([[-1.0 - 1j * (2.0**-500)]], dtype=np.complex128)
        got = zmod.zgemm_mpfr(A1, B1, alpha=2.0**500, beta=(2.0**500) + 1j, C=C1.copy(), prec_bits=512)
        assert got[0, 0].real == 2.0**-500 and got[0, 0].imag == -2.0

        C_inf = np.array([[complex(float("inf"), 0.0)]], dtype=np.complex128)
        got_inf = zmod.zgemm_mpfr(A1, B1, alpha=0.0, beta=1.0, C=C_inf.copy(), prec_bits=512)
        assert np.isposinf(got_inf[0, 0].real) and got_inf[0, 0].imag == 0.0

        with pytest.raises(ValueError):
            zmod.zgemm_mpfr(A1, B1, alpha=0.0, beta=1.0, C=np.array([[1.25 + 1.75j]]), prec_bits=1)

        rng = np.random.default_rng(95)
        Za = (rng.uniform(-1.0, 1.0, (4, 4)) + 1j * rng.uniform(-1.0, 1.0, (4, 4))).astype(np.complex128)
        Zb = (rng.uniform(-1.0, 1.0, (4, 4)) + 1j * rng.uniform(-1.0, 1.0, (4, 4))).astype(np.complex128)
        snap = Za.copy()
        with pytest.raises(RuntimeError):
            zmod.zgemm_mpfr(Za, Zb, C=Za)
        assert _c128_bits_equal(Za, snap)

    # 2. zgemm_ref rejects OZAKI_CRT_DF32 (4)
    Za4 = np.ones((2, 2), dtype=np.complex128)
    Zb4 = np.ones((2, 2), dtype=np.complex128)
    with pytest.raises(ValueError):
        zmod.zgemm_ref(Za4, Zb4, crt_mode=4)

    # 3. Conjugation copy path must still reject C overlapping original A or B
    rng = np.random.default_rng(950)
    A = (rng.uniform(-1.0, 1.0, (8, 8)) + 1j * rng.uniform(-1.0, 1.0, (8, 8))).astype(np.complex128)
    B = (rng.uniform(-1.0, 1.0, (8, 8)) + 1j * rng.uniform(-1.0, 1.0, (8, 8))).astype(np.complex128)
    snap_a = A.copy()
    snap_b = B.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, C=A, conj_a=True, order="C", backend="metal")
    assert _c128_bits_equal(A, snap_a)
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, C=B, conj_b=True, order="C", backend="metal")
    assert _c128_bits_equal(B, snap_b)
    with ctx.prepare_b_complex(B, s=18, algo="auto", backend="metal") as pbc:
        with pytest.raises(RuntimeError):
            pbc.zgemm(A, C=A, conj_a=True)
        assert _c128_bits_equal(A, snap_a)

        # 4. PreparedBComplex prepared with algo="auto", s=18 must support explicit algo="4m" override
        c_4m, info_4m = pbc.zgemm(A, algo="4m", return_info=True)
        assert info_4m["algo_name"] == "4m"
        assert info_4m["actual_s"] == 16
        assert np.allclose(c_4m, A @ B, rtol=1e-13, atol=1e-13)


@requires_phase5_zgemm
def test_zgemm_2m_3d_outer_blocking_parity_and_guards(ctx, monkeypatch):
    """3D modular outer blocking for ZGEMM 2M preserves 0-bit parity, pre-write NaN & 4M escalation."""
    rng = np.random.default_rng(20261207)
    M, N, K = 260, 210, 230
    A = (rng.uniform(-1.0, 1.0, (M, K)) + 1j * rng.uniform(-1.0, 1.0, (M, K))).astype(np.complex128)
    B = (rng.uniform(-1.0, 1.0, (K, N)) + 1j * rng.uniform(-1.0, 1.0, (K, N))).astype(np.complex128)
    C0 = (rng.uniform(-1.0, 1.0, (M, N)) + 1j * rng.uniform(-1.0, 1.0, (M, N))).astype(np.complex128)

    monkeypatch.delenv("OZAKI_Z2M_PANEL_ROWS", raising=False)
    monkeypatch.delenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", raising=False)
    alpha = 0.3 - 0.7j
    beta = -0.25 + 0.5j
    c_ref = ctx.zgemm(A, B, alpha=alpha, beta=beta, C=C0.copy(), s=18, algo="2m", backend="metal")

    monkeypatch.setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128")
    c_blk, info = ctx.zgemm(
        A, B, alpha=alpha, beta=beta, C=C0.copy(), s=18, algo="2m", backend="metal", return_info=True
    )
    assert info["algo_name"] == "2m"
    assert info["profile"]["panel_rows"] == 128
    assert info["profile"]["panel_count"] == 6
    assert info["profile"]["slot_count"] == 1
    assert _c128_bits_equal(c_blk, c_ref)

    # ColMajor + ConjTrans + beta=-0.0-0.0j (must ignore NaN in C0)
    Af_t = np.asfortranarray(A.T)
    Bf_t = np.asfortranarray(B.T)
    C_nan = np.full((M, N), np.nan + 1j * np.nan, dtype=np.complex128, order="F")
    monkeypatch.delenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", raising=False)
    c_ref_f = ctx.zgemm(
        Af_t, Bf_t, trans_a="C", trans_b="C", alpha=1.0 + 0.0j, beta=-0.0 - 0.0j,
        C=C_nan.copy(order="F"), order="F", s=18, algo="2m", backend="metal",
    )
    monkeypatch.setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128")
    c_blk_f = ctx.zgemm(
        Af_t, Bf_t, trans_a="C", trans_b="C", alpha=1.0 + 0.0j, beta=-0.0 - 0.0j,
        C=C_nan.copy(order="F"), order="F", s=18, algo="2m", backend="metal",
    )
    assert _c128_bits_equal(c_blk_f, c_ref_f)

    # Late-tile NaN in C0 with beta != 0 leaves C 100% bit-for-bit untouched
    C_bad = C0.copy()
    C_bad[-1, -1] = np.nan + 0.0j
    C_snap = C_bad.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, alpha=1.0, beta=0.5, C=C_bad, s=18, algo="2m", backend="metal")
    assert _c128_bits_equal(C_bad, C_snap)

    # Late-tile imbalance in B last column under AUTO escalates cleanly to 4M without corrupting C
    B_imb = B.copy()
    B_imb[:, -1] = B_imb[:, -1].real + 1j * (B_imb[:, -1].imag * 1e-12)
    c_imb, info_imb = ctx.zgemm(
        A, B_imb, alpha=1.0, beta=1.0, C=C0.copy(), s=18, algo="auto", backend="metal", return_info=True
    )
    assert info_imb["algo_name"] == "4m"
    assert info_imb["fell_back_imbalance"] is True
    assert np.allclose(c_imb, A @ B_imb + C0, rtol=1e-13, atol=1e-13)


@requires_phase5_zgemm
def test_zgemm_2m_3d_blocked_fused_timeline_no_throw_and_truncation_safety(ctx, monkeypatch):
    """FUSED profile on >64-event 3D-blocked ZGEMM with beta!=0 never raises after writing C."""
    from metal_ozaki import _metal_profile as profile_abi

    monkeypatch.delenv("OZAKI_Z2M_PANEL_ROWS", raising=False)
    monkeypatch.setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "64")
    n_dim = 257
    A = np.full((n_dim, n_dim), 2.0 + 0.0j, dtype=np.complex128)
    B = np.full((n_dim, n_dim), 1.0 + 0.0j, dtype=np.complex128)
    C0 = np.full((n_dim, n_dim), 3.0 + 0.0j, dtype=np.complex128)
    expected = np.full((n_dim, n_dim), 2.0 * n_dim + 0.5 * 3.0 + 0.0j, dtype=np.complex128)

    assert "rc == -3" in (ctx.zgemm.__doc__ or "")
    assert "rc == -3" in (zgemm_mod.PreparedBComplex.zgemm.__doc__ or "")

    # 1. Dynamic pre-call capacity sizing captures all >64 events with zero truncation.
    c_full = C0.copy()
    out_full, info_full = ctx.zgemm(
        A, B, alpha=1.0, beta=0.5, C=c_full, s=18, algo="2m",
        backend="metal", profile="fused", return_info=True,
    )
    assert out_full is c_full
    assert _c128_bits_equal(c_full, expected)
    prof = info_full["profile"]
    assert prof["events_total"] > 64
    assert prof["events_truncated"] is False
    assert prof["events_capacity"] >= prof["events_total"]
    assert len(prof["events"]) == prof["events_total"]

    # 2. Forced capacity truncation returns bounded prefix + metadata without raising after write.
    monkeypatch.setattr(profile_abi, "estimate_timeline_capacity", lambda *args, **kwargs: 8)
    c_trunc = C0.copy()
    out_trunc, info_trunc = ctx.zgemm(
        A, B, alpha=1.0, beta=0.5, C=c_trunc, s=18, algo="2m",
        backend="metal", profile="fused", return_info=True,
    )
    assert out_trunc is c_trunc
    assert _c128_bits_equal(c_trunc, expected)
    prof_t = info_trunc["profile"]
    assert prof_t["events_truncated"] is True
    assert prof_t["events_capacity"] == 8
    assert prof_t["events_total"] > 64
    assert len(prof_t["events"]) == 8
    assert [(e["stage"], e["panel"], e["row_begin"], e["rows"]) for e in prof_t["events"]] == [
        (e["stage"], e["panel"], e["row_begin"], e["rows"]) for e in prof["events"][:8]
    ]


@requires_phase5_zgemm
def test_background_profile_3d_blocking_zgemm_parity_and_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background profile (threshold 2048) triggers 3D blocking at N=2560 ZGEMM with 0 bit diffs and lower workspace."""
    monkeypatch.delenv("OZAKI_Z2M_PANEL_ROWS", raising=False)
    monkeypatch.delenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", raising=False)

    n_dim = 2560
    rng = np.random.default_rng(20261210)
    A = (rng.uniform(-1.0, 1.0, (n_dim, n_dim)) + 1j * rng.uniform(-1.0, 1.0, (n_dim, n_dim))).astype(np.complex128)
    B = (rng.uniform(-1.0, 1.0, (n_dim, n_dim)) + 1j * rng.uniform(-1.0, 1.0, (n_dim, n_dim))).astype(np.complex128)
    C0 = (rng.uniform(-0.5, 0.5, (n_dim, n_dim)) + 1j * rng.uniform(-0.5, 0.5, (n_dim, n_dim))).astype(np.complex128)
    alpha = 0.3 - 0.7j
    beta = -0.25 + 0.5j

    with MetalContext(profile="performance") as perf_ctx:
        c_perf, info_perf = perf_ctx.zgemm(
            A, B, alpha=alpha, beta=beta, C=C0.copy(), s=18, algo="2m",
            backend="metal", profile="fused", return_info=True,
        )

    with MetalContext(profile="background") as bg_ctx:
        c_bg, info_bg = bg_ctx.zgemm(
            A, B, alpha=alpha, beta=beta, C=C0.copy(), s=18, algo="2m",
            backend="metal", profile="fused", return_info=True,
        )

    prof_perf = info_perf["profile"]
    prof_bg = info_bg["profile"]
    assert info_bg["algo_name"] == "2m"
    assert prof_perf["panel_count"] == 1
    assert prof_bg["panel_rows"] == 2048
    assert prof_bg["panel_count"] == 4
    assert prof_bg["slot_count"] == 1
    assert prof_bg["events_truncated"] is False
    assert prof_bg["events_total"] >= 8
    assert len(prof_bg["events"]) == prof_bg["events_total"]
    assert prof_bg["workspace_bytes"] < prof_perf["workspace_bytes"] * 0.75
    assert _c128_bits_equal(c_bg, c_perf)
