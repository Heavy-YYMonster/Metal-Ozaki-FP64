"""Metal ZGEMM (2M + 4M) and Prepared-B (real & complex) test suite."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import _oracle as c_oracle
import metal_ozaki
from metal_ozaki import (
    MetalContext,
    PreparedB,
    PreparedBComplex,
    _abi as abi,
    _validation as validation,
    metal_is_available,
)
from metal_ozaki._abi import (
    Complex64,
    OZAKI_BACKEND_METAL,
    OZAKI_CRT_LIMB16,
    OZAKI_NO_TRANS,
    OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    OZAKI_ZGEMM_ALGO_2M,
    OZAKI_ZGEMM_ALGO_4M,
    ZgemmInfo,
    ZgemmOptions,
)
from _binding_checks import check_blocked_timeline, check_layout, check_no_asserts
from _gemm_checks import check_background_workspace, check_bits
from py_oracle import ozaki_zgemm_exact_python

requires_metal = pytest.mark.skipif(not metal_is_available(), reason="No Metal device or library")


def _uniform_complex(rng, shape, *, bounds=(-1.0, 1.0), imag_scale=1.0, order="C"):
    """Draw real and imaginary parts separately in a stable order."""
    real = rng.uniform(*bounds, size=shape)
    imag = rng.uniform(*bounds, size=shape)
    if imag_scale != 1.0:
        imag *= imag_scale
    return np.asarray(real + 1j * imag, order=order)


def _check_4m_fallback(info):
    assert info["fell_back_imbalance"] is True
    assert info["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_4M
    assert info["algo_name"] == "4m"
    assert info["actual_s"] == 16


def _check_components(result, oracle):
    """The large real component must not mask a loss of precision in the imaginary part."""
    for lane in ("real", "imag"):
        actual, expected = getattr(result, lane), getattr(oracle, lane)
        rel = np.max(np.abs(actual - expected) / (np.abs(expected) + 1e-30))
        assert rel <= 1e-14, f"4M imbalance {lane} relative error {rel:.3e}"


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
    assert ctypes.sizeof(abi.Profile) == 152
    check_layout(ZgemmOptions, 48, 8,
                 (4, "s scale_mode crt_mode backend cpu_fallback_backend zgemm_algo "
                     "imbalance_delta_bits tile_swizzle_log2 collect_timeline pad0"),
                 (8, "auto_min_flops"))
    check_layout(ZgemmInfo, 192, 8, (152, "profile"),
                 (4, "actual_backend precision_semantics actual_s actual_zgemm_algo "
                     "fell_back_nonfinite fell_back_imbalance packed_a packed_b packed_c pad0"))


def test_runtime_modules_have_no_bare_asserts():
    check_no_asserts("_abi.py", "_validation.py", "linalg.py", "cli.py", "mlx_ext.py", "__init__.py")


def test_zgemm_option_and_input_validation_strict():
    with pytest.raises(TypeError):
        validation.validate_complex_scalar(True, "alpha")
    with pytest.raises(TypeError):
        validation.validate_complex_scalar("1+2j", "alpha")
    with pytest.raises(TypeError):
        validation.parse_zgemm_algo(True)
    with pytest.raises(ValueError):
        validation.parse_zgemm_algo("3m")
    with pytest.raises(ValueError):
        validation.parse_complex_trans_conj("C", True, "trans_a", "conj_a")
    with pytest.raises(TypeError):
        validation.parse_complex_trans_conj("N", 1, "trans_a", "conj_a")
    with pytest.raises(ValueError):
        validation.setup_zgemm_options(4, s=23, algo="2m")
    with pytest.raises(TypeError):
        validation._prepare_input_operand(np.ones((2, 2), dtype=bool), False, OZAKI_ROW_MAJOR, "A", dtype=np.dtype("=c16"))
    with pytest.raises(TypeError):
        validation._prepare_input_operand([[True, False], [False, True]], False, OZAKI_ROW_MAJOR, "A", dtype=np.dtype("=c16"))
    with pytest.raises(ValueError):
        validation._prepare_output_c(None, 2, 2, Complex64(0.0, 1.0), OZAKI_ROW_MAJOR, dtype=np.dtype("=c16"))


@requires_metal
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
    A[...] = _uniform_complex(rng, a_shape)
    B[...] = _uniform_complex(rng, b_shape)

    alpha = 0.25 - 0.75j
    beta = 0.0 + 0.0j if (trans_a == "N" and trans_b == "N") else (-0.5 + 0.25j)

    C0_active = None
    if beta != 0:
        C0_active = _uniform_complex(rng, (M, N))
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

        # Check both components and the NaN payloads around the active submatrix.
        check_bits(c_buf[M:, :], c_pad[M:, :])
        check_bits(c_buf[:, N:], c_pad[:, N:])

        rel = np.max(np.abs(out - oracle) / (np.abs(oracle) + 1.0))
        assert rel <= 1e-14, f"order={order} ta={trans_a} tb={trans_b} algo={algo}: rel={rel:.3e}"


@requires_metal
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
    A = _uniform_complex(rng, (M, K))
    B = _uniform_complex(rng, (K, N))
    C0 = _uniform_complex(rng, (M, N))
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


@requires_metal
@pytest.mark.parametrize("algo,s_val", [("2m", 18), ("4m", 16)])
def test_zgemm_hermitian_preservation(ctx, algo, s_val):
    rng = np.random.default_rng(777)
    M, K = 20, 29
    A = _uniform_complex(rng, (M, K))

    H, info = ctx.zgemm(
        A, A, trans_b=True, conj_b=True, s=s_val, algo=algo, backend="metal", return_info=True
    )
    assert info["algo_name"] == algo
    assert np.all(np.diag(H).imag == 0.0), f"Nonzero imaginary diagonal in {algo}: {np.diag(H).imag}"
    asym = np.max(np.abs(H - H.conj().T))
    assert asym <= 1e-14, f"Hermitian asymmetry {asym:.3e} > 1e-14"


@requires_metal
def test_zgemm_scale_imbalance_fallback_to_4m_and_componentwise_im_accuracy(ctx):
    rng = np.random.default_rng(4242)
    M, N, K = 12, 10, 16
    A = _uniform_complex(rng, (M, K), bounds=(0.5, 1.5), imag_scale=1e-12)
    B = _uniform_complex(rng, (K, N), bounds=(0.5, 1.5), imag_scale=1e-12)
    C0 = _uniform_complex(rng, (M, N), imag_scale=1e-12)

    oracle = ozaki_zgemm_exact_python(A, B, C0, alpha=1.0 + 0.0j, beta=1.0 + 0.0j)["C_unquant_exact"]

    # AUTO detects Re/Im imbalance (~40 bits > 12), aborts 2M without touching C0, replays via 4M
    C_auto = C0.copy()
    out, info = ctx.zgemm(
        A, B, alpha=1.0, beta=1.0, C=C_auto,
        s=18, algo="auto", imbalance_delta_bits=12, backend="metal", return_info=True,
    )
    assert out is C_auto
    _check_4m_fallback(info)
    _check_components(out, oracle)

    # Disabling imbalance detection (delta=0) keeps 2M
    _, info_no_fb = ctx.zgemm(
        A, B, s=18, algo="auto", imbalance_delta_bits=0, backend="metal", return_info=True
    )
    assert info_no_fb["fell_back_imbalance"] is False
    assert info_no_fb["actual_zgemm_algo"] == OZAKI_ZGEMM_ALGO_2M


@requires_metal
@pytest.mark.parametrize("algo", ["auto", "2m", "4m"])
def test_zgemm_nonfinite_prewrite_metal_vs_auto(ctx, algo):
    rng = np.random.default_rng(999)
    M, N, K = 8, 8, 8
    A = _uniform_complex(rng, (M, K))
    B = _uniform_complex(rng, (K, N))
    C0 = _uniform_complex(rng, (M, N))

    # 1. NaN in A under explicit METAL -> RuntimeError, C untouched bit-for-bit
    A_nan = A.copy()
    A_nan[2, 3] = complex(1.0, np.nan)
    C_guard = C0.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A_nan, B, C=C_guard, algo=algo, backend="metal")
    check_bits(C_guard, C0)

    # 2. Inf in C0 with beta != 0 under explicit METAL -> RuntimeError, C untouched
    C_inf = C0.copy()
    C_inf[1, 2] = complex(np.inf, 0.0)
    C_inf_snap = C_inf.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, beta=1.0 + 0.0j, C=C_inf, algo=algo, backend="metal")
    check_bits(C_inf, C_inf_snap)

    # 3. AUTO with auto_min_flops=1 tries Metal, sees NaN in A, falls back cleanly to CPU
    C_auto, info = ctx.zgemm(
        A_nan, B, C=C0.copy(), algo=algo, backend="auto", auto_min_flops=1, return_info=True
    )
    assert info["fell_back_nonfinite"] is True
    assert info["actual_backend"] != OZAKI_BACKEND_METAL
    assert info["precision_semantics"] == OZAKI_PRECISION_NATIVE_FP64
    assert np.any(np.isnan(C_auto))
    with np.errstate(invalid="ignore"):
        expected = A_nan @ B
    np.testing.assert_array_equal(np.isnan(C_auto), np.isnan(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(C_auto[finite], expected[finite], rtol=1e-12, atol=1e-12)


@requires_metal
def test_zgemm_swizzle_and_overlap_rejection(ctx):
    rng = np.random.default_rng(31415)
    A = _uniform_complex(rng, (24, 24))
    B = _uniform_complex(rng, (24, 24))

    options = dict(s=18, algo="2m", backend="metal")
    baseline = ctx.zgemm(A, B, tile_swizzle_log2=0, **options)
    for swizzle in (2, 3):
        check_bits(ctx.zgemm(A, B, tile_swizzle_log2=swizzle, **options), baseline)

    # Overlap C == A must raise RuntimeError and leave A untouched
    snap = A.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, C=A, backend="metal")
    check_bits(A, snap)


def _check_prepared_product(prepared, direct, A, B, C0, *, alpha, beta, trans_a, trans_b, order, **options):
    """Use independent C buffers and the original, unpoisoned B for the direct call."""
    def output():
        return C0.copy(order=order) if beta != 0 else None

    common = dict(alpha=alpha, beta=beta, trans_a=trans_a)
    result, info = prepared(A, C=output(), return_info=True, **common)
    expected = direct(A, B, C=output(), trans_b=trans_b, order=order, backend="metal", **common, **options)
    assert info["packed_b"] is False
    assert info["actual_backend"] == OZAKI_BACKEND_METAL
    check_bits(result, expected)


@requires_metal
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

        # Reusing a prepared operand must not read the original buffer.
        B_mut[...] = np.nan

        for trans_a in (False, True):
            a_shape = (M, K) if not trans_a else (K, M)
            A = np.array(rng.uniform(-1.0, 1.0, a_shape), dtype=np.float64, order=order)
            C0 = np.array(rng.uniform(-1.0, 1.0, (M, N)), dtype=np.float64, order=order)
            _check_prepared_product(
                pb.gemm, ctx.gemm, A, B_orig, C0, alpha=-0.35, beta=0.75 if trans_a else 0.0,
                trans_a=trans_a, trans_b=trans_b, order=order, s=16,
            )

    assert pb.closed
    with pytest.raises(RuntimeError):
        pb.gemm(np.ones((M, K), dtype=np.float64, order=order))


@requires_metal
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_b", ["N", "T", "C"])
@pytest.mark.parametrize("algo,s_val", [("auto", 18), ("4m", 16)])
def test_prepare_b_complex_bit_exact_after_poisoning_b(ctx, order, trans_b, algo, s_val):
    rng = np.random.default_rng(800 + ord(order) + 3 * ord(trans_b) + s_val)
    M, N, K = 13, 11, 17
    b_shape = (K, N) if trans_b == "N" else (N, K)
    B_orig = _uniform_complex(rng, b_shape, order=order)
    B_mut = B_orig.copy(order=order)

    with ctx.prepare_b_complex(
        B_mut, trans_b=trans_b, order=order, s=s_val, algo=algo, backend="metal"
    ) as pbc:
        assert isinstance(pbc, PreparedBComplex)
        assert not pbc.closed
        assert pbc.shape == (K, N)

        # Reusing a prepared operand must not read the original buffer.
        B_mut[...] = np.nan + 1j * np.nan

        for trans_a in ("N", "T", "C"):
            a_shape = (M, K) if trans_a == "N" else (K, M)
            A = _uniform_complex(rng, a_shape, order=order)
            C0 = _uniform_complex(rng, (M, N), order=order)
            _check_prepared_product(
                pbc.zgemm, ctx.zgemm, A, B_orig, C0, alpha=0.2 - 0.6j,
                beta=0.0j if trans_a == "N" else -0.4 + 0.3j,
                trans_a=trans_a, trans_b=trans_b, order=order, s=s_val, algo=algo,
            )

    assert pbc.closed
    with pytest.raises(RuntimeError):
        pbc.zgemm(np.ones((M, K), dtype=np.complex128, order=order))


@requires_metal
def test_prepare_b_complex_imbalance_fallback_after_poisoning_b(ctx):
    rng = np.random.default_rng(9090)
    M, N, K = 10, 9, 12
    B_orig = _uniform_complex(rng, (K, N), bounds=(0.5, 1.5), imag_scale=1e-12)
    A_imb = _uniform_complex(rng, (M, K), bounds=(0.5, 1.5), imag_scale=1e-12)
    oracle = ozaki_zgemm_exact_python(A_imb, B_orig)["C_unquant_exact"]

    B_mut = B_orig.copy()
    with ctx.prepare_b_complex(B_mut, s=18, algo="auto", backend="metal") as pbc:
        B_mut[...] = np.nan + 1j * np.nan
        C_out, info = pbc.zgemm(A_imb, return_info=True)
        _check_4m_fallback(info)
        _check_components(C_out, oracle)

    # Non-finite B rejected at prepare time
    B_bad = B_orig.copy()
    B_bad[0, 0] = complex(np.nan, 0.0)
    with pytest.raises(RuntimeError):
        ctx.prepare_b_complex(B_bad, s=18, algo="auto", backend="metal")

    # ACCU rejected at prepare time
    with pytest.raises(ValueError):
        ctx.prepare_b_complex(B_orig, s=18, scale_mode=OZAKI_SCALE_ACCU)


@requires_metal
def test_prepare_b_complex_2m_only_auto_imbalance_fallback(ctx):
    """2M-only PreparedBComplex + algo='auto' must route imbalanced A or B cleanly to 4M."""
    rng = np.random.default_rng(9191)
    M, N, K = 10, 9, 12

    # (a) 2M-only pb (s=18, balanced B) + AUTO + imbalanced A=(1, 1e-6), beta=1.0
    B_bal = _uniform_complex(rng, (K, N), bounds=(0.5, 1.5))
    A_imb = _uniform_complex(rng, (M, K), bounds=(0.5, 1.5), imag_scale=1e-6)
    C0 = _uniform_complex(rng, (M, N))
    oracle_a = ozaki_zgemm_exact_python(A_imb, B_bal, C0, alpha=1.0 + 0.0j, beta=1.0 + 0.0j)[
        "C_unquant_exact"
    ]

    B_mut = B_bal.copy()
    with ctx.prepare_b_complex(B_mut, s=18, algo="2m", backend="metal") as pbc:
        B_mut[...] = np.nan + 1j * np.nan
        C_out, info = pbc.zgemm(A_imb, beta=1.0, C=C0.copy(), algo="auto", return_info=True)
        _check_4m_fallback(info)
        rel = np.max(np.abs(C_out - oracle_a) / (np.abs(oracle_a) + 1.0))
        assert rel <= 1e-14, f"2M-only pb + AUTO + imbalanced A rel_err={rel:.3e}"

    # (b) 2M-only pb (s=14, imbalanced B=(1, 1e-10)) + AUTO + balanced real A (no B bypass!)
    B_imb = _uniform_complex(rng, (K, N), bounds=(0.5, 1.5), imag_scale=1e-10)
    A_bal = rng.uniform(0.5, 1.5, (M, K)).astype(np.complex128)
    oracle_b = ozaki_zgemm_exact_python(A_bal, B_imb)["C_unquant_exact"]

    B_mut2 = B_imb.copy()
    with ctx.prepare_b_complex(B_mut2, s=14, algo="2m", backend="metal") as pbc14:
        B_mut2[...] = np.nan + 1j * np.nan
        C_out, info = pbc14.zgemm(A_bal, algo="auto", return_info=True)
        _check_4m_fallback(info)
        _check_components(C_out, oracle_b)


@requires_metal
def test_zgemm_8byte_aligned_non16byte_complex_views(ctx):
    """Accept 8B-aligned non-16B-aligned complex128 views (alignof==8); reject 4B."""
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
    A[...] = _uniform_complex(rng, (M, K))
    B[...] = _uniform_complex(rng, (K, N))
    C0[...] = _uniform_complex(rng, (M, N))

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
        validation._strides(bad4, "A")


def test_prepared_b_and_context_close_clears_ptr_before_destroy():
    """close() clears self._ptr = None BEFORE invoking C destroy."""
    observed: list[tuple[str, bool]] = []

    class _FakeLib:
        def ozaki_metal_prepared_b_destroy(self, ptr):
            observed.append(("real", pb.closed))
            raise RuntimeError("boom")

        def ozaki_metal_prepared_b_zgemm_destroy(self, ptr):
            observed.append(("complex", pbc.closed))
            raise RuntimeError("boom")

    fake_lib = _FakeLib()
    common = dict(
        order=OZAKI_ROW_MAJOR, trans_b=OZAKI_NO_TRANS, K=2, N=2,
        scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
        backend="metal", cpu_fallback="auto", tile_swizzle_log2=0, auto_min_flops=0,
    )

    def check_close(owner, kind, expected_count):
        with pytest.raises(RuntimeError, match="boom"):
            owner.close()
        assert owner.closed is True
        assert observed[-1] == (kind, True)
        owner.close()
        assert len(observed) == expected_count

    pb = PreparedB(None, fake_lib, 0x1234, s=16, **common)
    check_close(pb, "real", 1)
    pbc = PreparedBComplex(None, fake_lib, 0x5678, s=18, algo="auto", imbalance_delta_bits=12, **common)
    check_close(pbc, "complex", 2)


@requires_metal
def test_env_whitespace_and_sme_neon_mixed_zgemm(ctx, monkeypatch):
    """Regressions: leading-space negative env rejection, unused fallback env, OZAKI_BACKEND=sme_neon on ZGEMM."""
    rng = np.random.default_rng(808)
    A = rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float64)
    Za = _uniform_complex(rng, (16, 16))
    Zb = _uniform_complex(rng, (16, 16))

    # Leading whitespace + negative sign in OZAKI_AUTO_MIN_FLOPS must be rejected (no UINT64_MAX wrap).
    monkeypatch.delenv("OZAKI_BACKEND", raising=False)
    monkeypatch.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)
    monkeypatch.setenv("OZAKI_AUTO_MIN_FLOPS", " -1")
    products = ((ctx.gemm, A, B, 16), (ctx.zgemm, Za, Zb, 18))
    for gemm, left, right, _ in products:
        with pytest.raises(RuntimeError):
            gemm(left, right, backend="auto")

    # Unused CPU fallback settings are ignored with an explicit Metal override.
    monkeypatch.delenv("OZAKI_AUTO_MIN_FLOPS", raising=False)
    monkeypatch.setenv("OZAKI_BACKEND", "metal")
    monkeypatch.setenv("OZAKI_AUTO_FALLBACK_CPU", "bogus_unused")
    for gemm, left, right, s in products:
        result, info = gemm(left, right, s=s, backend="auto", return_info=True)
        assert info["backend_name"] == "metal"
        assert np.allclose(result, left @ right, rtol=1e-13, atol=1e-13)

    # The explicit environment request has the same hardware gate as DGEMM.
    monkeypatch.delenv("OZAKI_AUTO_FALLBACK_CPU", raising=False)
    monkeypatch.setenv("OZAKI_BACKEND", "sme_neon")
    if not abi.metal_lib().ozaki_cpu_sme_neon_available():
        c = Za.copy()
        with pytest.raises(RuntimeError):
            ctx.zgemm(Za, Zb, C=c)
        check_bits(c, Za)
        with pytest.raises(RuntimeError):
            ctx.prepare_b_complex(Zb)
        return
    c_z2, info_z2 = ctx.zgemm(Za, Zb, s=18, backend="auto", return_info=True)
    assert info_z2["backend_name"] == "sme_neon"
    assert np.allclose(c_z2, Za @ Zb, rtol=1e-13, atol=1e-13)
    with ctx.prepare_b_complex(Zb, s=18, backend="auto") as pb:
        c_pb = pb.zgemm(Za)
        assert np.allclose(c_pb, Za @ Zb, rtol=1e-13, atol=1e-13)


def test_zgemm_mpfr_cancellation_inf_overlap_and_precision():
    if not c_oracle.lib().ozaki_has_mpfr():
        pytest.skip("MPFR disabled")
    A1 = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    B1 = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    C1 = np.array([[-1.0 - 1j * (2.0**-500)]], dtype=np.complex128)
    got = c_oracle.zgemm_mpfr(A1, B1, alpha=2.0**500, beta=(2.0**500) + 1j, C=C1.copy(), prec_bits=512)
    assert got[0, 0].real == 2.0**-500 and got[0, 0].imag == -2.0

    C_inf = np.array([[complex(float("inf"), 0.0)]], dtype=np.complex128)
    got_inf = c_oracle.zgemm_mpfr(A1, B1, alpha=0.0, beta=1.0, C=C_inf.copy(), prec_bits=512)
    assert np.isposinf(got_inf[0, 0].real) and got_inf[0, 0].imag == 0.0

    with pytest.raises(ValueError):
        c_oracle.zgemm_mpfr(A1, B1, alpha=0.0, beta=1.0, C=np.array([[1.25 + 1.75j]]), prec_bits=1)

    rng = np.random.default_rng(95)
    Za = _uniform_complex(rng, (4, 4))
    Zb = _uniform_complex(rng, (4, 4))
    snap = Za.copy()
    with pytest.raises(RuntimeError):
        c_oracle.zgemm_mpfr(Za, Zb, C=Za)
    check_bits(Za, snap)


def test_zgemm_reference_rejects_df32():
    Za4 = np.ones((2, 2), dtype=np.complex128)
    Zb4 = np.ones((2, 2), dtype=np.complex128)
    with pytest.raises(ValueError):
        c_oracle.zgemm_ref(Za4, Zb4, crt_mode=4)


@requires_metal
def test_zgemm_conjugate_overlap_and_prepared_b_4m(ctx):
    # A conjugation copy must not mask overlap with the original input.
    rng = np.random.default_rng(950)
    A = _uniform_complex(rng, (8, 8))
    B = _uniform_complex(rng, (8, 8))
    snap_a = A.copy()
    snap_b = B.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, C=A, conj_a=True, order="C", backend="metal")
    check_bits(A, snap_a)
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, C=B, conj_b=True, order="C", backend="metal")
    check_bits(B, snap_b)
    with ctx.prepare_b_complex(B, s=18, algo="auto", backend="metal") as pbc:
        with pytest.raises(RuntimeError):
            pbc.zgemm(A, C=A, conj_a=True)
        check_bits(A, snap_a)

        # A prepared auto operand at s=18 still allows an explicit 4M override.
        c_4m, info_4m = pbc.zgemm(A, algo="4m", return_info=True)
        assert info_4m["algo_name"] == "4m"
        assert info_4m["actual_s"] == 16
        assert np.allclose(c_4m, A @ B, rtol=1e-13, atol=1e-13)


@requires_metal
def test_zgemm_2m_3d_outer_blocking_parity_and_guards(ctx, monkeypatch):
    """3D modular outer blocking for ZGEMM 2M preserves 0-bit parity, pre-write NaN & 4M escalation."""
    rng = np.random.default_rng(20261207)
    M, N, K = 260, 210, 230
    A = _uniform_complex(rng, (M, K))
    B = _uniform_complex(rng, (K, N))
    C0 = _uniform_complex(rng, (M, N))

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
    check_bits(c_blk, c_ref)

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
    check_bits(c_blk_f, c_ref_f)

    # Late-tile NaN in C0 with beta != 0 leaves C 100% bit-for-bit untouched
    C_bad = C0.copy()
    C_bad[-1, -1] = np.nan + 0.0j
    C_snap = C_bad.copy()
    with pytest.raises(RuntimeError):
        ctx.zgemm(A, B, alpha=1.0, beta=0.5, C=C_bad, s=18, algo="2m", backend="metal")
    check_bits(C_bad, C_snap)

    # Late-tile imbalance in B last column under AUTO escalates cleanly to 4M without corrupting C
    B_imb = B.copy()
    B_imb[:, -1] = B_imb[:, -1].real + 1j * (B_imb[:, -1].imag * 1e-12)
    c_imb, info_imb = ctx.zgemm(
        A, B_imb, alpha=1.0, beta=1.0, C=C0.copy(), s=18, algo="auto", backend="metal", return_info=True
    )
    assert info_imb["algo_name"] == "4m"
    assert info_imb["fell_back_imbalance"] is True
    assert np.allclose(c_imb, A @ B_imb + C0, rtol=1e-13, atol=1e-13)


@requires_metal
def test_blocked_zgemm_2m_fused_timeline_truncation(ctx, monkeypatch):
    monkeypatch.setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "64")
    assert "rc == -3" in (ctx.zgemm.__doc__ or "")
    assert "rc == -3" in (PreparedBComplex.zgemm.__doc__ or "")
    check_blocked_timeline(monkeypatch, ctx.zgemm, np.complex128, s=18, algo="2m")


@requires_metal
def test_background_profile_3d_blocking_zgemm_parity_and_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background profile (threshold 2048) triggers 3D blocking at N=2560 ZGEMM with 0 bit diffs and lower workspace."""
    monkeypatch.delenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", raising=False)

    n_dim = 2560
    rng = np.random.default_rng(20261210)
    A = _uniform_complex(rng, (n_dim, n_dim))
    B = _uniform_complex(rng, (n_dim, n_dim))
    C0 = _uniform_complex(rng, (n_dim, n_dim), bounds=(-0.5, 0.5))
    alpha = 0.3 - 0.7j
    beta = -0.25 + 0.5j

    def run(profile):
        with MetalContext(profile=profile) as ctx:
            return ctx.zgemm(
                A, B, alpha=alpha, beta=beta, C=C0.copy(), s=18, algo="2m",
                backend="metal", profile="fused", return_info=True,
            )

    c_perf, info_perf = run("performance")
    c_bg, info_bg = run("background")
    assert info_bg["algo_name"] == "2m"
    assert info_bg["profile"]["slot_count"] == 1
    check_background_workspace(info_perf["profile"], info_bg["profile"], limit=0.75)
    check_bits(c_bg, c_perf)
