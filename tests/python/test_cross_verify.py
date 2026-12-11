"""Cross-verification pytest suite: C11 libmetal_ozaki_core.dylib vs independent Python Fraction oracle."""

from __future__ import annotations

import ctypes
import math
import numpy as np
import pytest

import metal_ozaki
from metal_ozaki._lib import (
    OZAKI_CRT_DF32,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_DIST_PHI,
    OZAKI_DIST_UNIFORM,
    OZAKI_ENCODE_NATIVE_F64,
    OZAKI_ENCODE_U32_BITOPS,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    ModuliTable,
)
from py_oracle import (
    STANDARD_MODULI,
    f64_bits,
    fraction_matmul_f64,
    ozaki_exact_python,
)


def test_moduli_table_matches_python():
    tbl = metal_ozaki.moduli_table(24)
    got_m = tuple(tbl.m[i] for i in range(24))
    assert got_m == STANDARD_MODULI
    for i in range(24):
        for j in range(i + 1, 24):
            assert math.gcd(got_m[i], got_m[j]) == 1


def test_hand_calc_and_missing_modulus_via_ctypes():
    c_lib = metal_ozaki.lib()
    A = np.array([[1.5, -0.5]], dtype=np.float64)
    B = np.array([[2.25], [0.75]], dtype=np.float64)

    # 1. {5, 7, 11} -> mod 11 is -9, output is 3.0
    mods3 = (ctypes.c_uint16 * 3)(5, 7, 11)
    tbl3 = ModuliTable()
    assert c_lib.ozaki_init_custom_moduli_table(3, mods3, ctypes.byref(tbl3)) == 0
    tr3 = c_lib.ozaki_trace_alloc(1, 1, 2, 3)
    try:
        tr3.contents.mu_A[0] = 1
        tr3.contents.nu_B[0] = 2
        C = np.zeros((1, 1), dtype=np.float64)
        rc = c_lib.ozaki_dgemm_custom_moduli(
            1, 1, 2,
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(tbl3),
            OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 65536, 1, tr3,
        )
        assert rc == 0
        assert tr3.contents.range_violations == 0
        assert tr3.contents.Z_exact_i64[0] == 24
        assert C[0, 0] == 3.0
        # Verify Python oracle matches bit-for-bit
        c_l2, c_l3, z_mat, viol = ozaki_exact_python(A, B, (5, 7, 11), [1], [2])
        assert viol == 0
        assert z_mat[0, 0] == 24
        assert f64_bits(c_l3[0, 0]) == f64_bits(C[0, 0])
    finally:
        c_lib.ozaki_trace_free(tr3)

    # 2. {5, 7} missing modulus -> violation + -1.375
    mods2 = (ctypes.c_uint16 * 2)(5, 7)
    tbl2 = ModuliTable()
    assert c_lib.ozaki_init_custom_moduli_table(2, mods2, ctypes.byref(tbl2)) == 0
    tr2 = c_lib.ozaki_trace_alloc(1, 1, 2, 2)
    try:
        tr2.contents.mu_A[0] = 1
        tr2.contents.nu_B[0] = 2
        C2 = np.zeros((1, 1), dtype=np.float64)
        rc = c_lib.ozaki_dgemm_custom_moduli(
            1, 1, 2,
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            C2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(tbl2),
            OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 65536, 1, tr2,
        )
        assert rc == 0
        assert tr2.contents.range_violations == 1
        assert C2[0, 0] == -1.375
        _, c_l3_2, _, viol2 = ozaki_exact_python(A, B, (5, 7), [1], [2])
        assert viol2 == 1
        assert f64_bits(c_l3_2[0, 0]) == f64_bits(C2[0, 0])
    finally:
        c_lib.ozaki_trace_free(tr2)


def test_k_overflow_boundary():
    for m in (256, 255, 253, 191):
        r0 = metal_ozaki.kblock_test(131071, m)
        assert r0.unblocked_overflow == 0
        assert r0.blocked_exact == 1

        r1 = metal_ozaki.kblock_test(131072, m)
        assert r1.unblocked_overflow == 1
        assert r1.blocked_exact == 1

        r2 = metal_ozaki.kblock_test(131073, m)
        assert r2.unblocked_overflow == 1
        assert r2.blocked_exact == 1


@pytest.mark.parametrize("s", [14, 16, 20, 24])
@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_c_matches_python_fraction_and_int_oracle(s, scale_mode):
    A = metal_ozaki.generate_matrix(8, 12, OZAKI_DIST_PHI, 1.5, seed=100 + s)
    B = metal_ozaki.generate_matrix(12, 7, OZAKI_DIST_PHI, 1.5, seed=200 + s)

    # Layer 1: Python Fraction vs C MPFR (if available)
    C_frac = fraction_matmul_f64(A, B)
    if metal_ozaki.lib().ozaki_has_mpfr():
        C_mpfr = metal_ozaki.dgemm_mpfr(A, B, prec_bits=512)
        assert np.array_equal(C_mpfr.view(np.uint64), C_frac.view(np.uint64))

    # Layer 2 & Layer 3: C EXACT_INT & LIMB16 vs independent Python integer oracle
    C_exact, tr = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=scale_mode, crt_mode=OZAKI_CRT_EXACT_INT,
        enc_mode=OZAKI_ENCODE_U32_BITOPS, return_trace=True,
    )
    assert tr["range_violations"] == 0

    C_limb16 = metal_ozaki.dgemm_ref(
        A, B, s=s, scale_mode=scale_mode, crt_mode=OZAKI_CRT_LIMB16,
        enc_mode=OZAKI_ENCODE_NATIVE_F64,
    )

    py_l2, py_l3, _, py_viol = ozaki_exact_python(
        A, B, STANDARD_MODULI[:s], tr["mu_A"].tolist(), tr["nu_B"].tolist()
    )
    assert py_viol == 0
    assert np.array_equal(tr["C_layer2"].view(np.uint64), py_l2.view(np.uint64))
    assert np.array_equal(C_exact.view(np.uint64), py_l3.view(np.uint64))
    assert np.array_equal(C_limb16.view(np.uint64), C_exact.view(np.uint64))


def test_crt_variants_accuracy_and_df32_floor():
    A = metal_ozaki.generate_matrix(16, 16, OZAKI_DIST_UNIFORM, 0.0, seed=7)
    B = metal_ozaki.generate_matrix(16, 16, OZAKI_DIST_UNIFORM, 0.0, seed=8)
    C_ref = fraction_matmul_f64(A, B)

    # s=16: fixed_mod1_96 & fixed_mod1_128 reach FP64 precision; df32 hits ~1e-11 floor
    C_96 = metal_ozaki.dgemm_ref(A, B, s=16, crt_mode=OZAKI_CRT_FIXED_MOD1_96)
    C_128 = metal_ozaki.dgemm_ref(A, B, s=16, crt_mode=OZAKI_CRT_FIXED_MOD1_128)
    C_df32 = metal_ozaki.dgemm_ref(A, B, s=24, crt_mode=OZAKI_CRT_DF32)

    m96 = metal_ozaki.compute_metrics(A, B, C_96, C_ref)
    m128 = metal_ozaki.compute_metrics(A, B, C_128, C_ref)
    mdf32 = metal_ozaki.compute_metrics(A, B, C_df32, C_ref)

    assert m96["err_elem"] <= 1e-15
    assert m128["err_elem"] <= 1e-15
    assert mdf32["err_elem"] > 1e-12


def test_fixed_mod1_safety_and_sparse_overlap():
    c_lib = metal_ozaki.lib()
    for s in range(2, 25):
        tbl = metal_ozaki.moduli_table(s)
        assert c_lib.ozaki_fixed_mod1_is_exact_safe(ctypes.byref(tbl), 3) == (1 if s <= 10 else 0)
        assert c_lib.ozaki_fixed_mod1_is_exact_safe(ctypes.byref(tbl), 4) == (1 if s <= 14 else 0)

    # Counterexample: t = 2^-50 at s=14, ACCU
    t50 = math.ldexp(1.0, -50)
    A50 = np.array([[1.0, t50, 0.0]], dtype=np.float64)
    B50 = np.array([[0.0], [t50], [1.0]], dtype=np.float64)
    exact50 = fraction_matmul_f64(A50, B50)
    for mode in (OZAKI_CRT_EXACT_INT, OZAKI_CRT_LIMB16, OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_FIXED_MOD1_96):
        c_hat = metal_ozaki.dgemm_ref(A50, B50, s=14, scale_mode=OZAKI_SCALE_ACCU, crt_mode=mode)
        assert f64_bits(c_hat[0, 0]) == f64_bits(exact50[0, 0])

    # Native FIXED_MOD1_96 at s=10 (within provable s<=10)
    t35 = math.ldexp(1.0, -35)
    A35 = np.array([[1.0, t35, 0.0]], dtype=np.float64)
    B35 = np.array([[0.0], [t35], [1.0]], dtype=np.float64)
    exact35 = fraction_matmul_f64(A35, B35)
    c_m96_10 = metal_ozaki.dgemm_ref(A35, B35, s=10, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_FIXED_MOD1_96)
    assert f64_bits(c_m96_10[0, 0]) == f64_bits(exact35[0, 0])


def test_metrics_scaling_and_mpfr_wide_span():
    a_lo = np.array([[math.ldexp(1.0, -600)]], dtype=np.float64)
    b_lo = np.array([[1.0]], dtype=np.float64)
    c_ref_lo = a_lo.copy()
    c_hat_lo = np.array([[math.ldexp(1.0, -600) + math.ldexp(1.0, -652)]], dtype=np.float64)
    m_lo = metal_ozaki.compute_metrics(a_lo, b_lo, c_hat_lo, c_ref_lo)
    assert 0.9 * math.ldexp(1.0, -52) < m_lo["err_norm"] < 1.1 * math.ldexp(1.0, -52)

    a_hi = np.array([[math.ldexp(1.0, 600)]], dtype=np.float64)
    c_ref_hi = a_hi.copy()
    c_hat_hi = np.array([[math.ldexp(1.0, 600) + math.ldexp(1.0, 548)]], dtype=np.float64)
    m_hi = metal_ozaki.compute_metrics(a_hi, b_lo, c_hat_hi, c_ref_hi)
    assert math.isfinite(m_hi["err_norm"])
    assert 0.9 * math.ldexp(1.0, -52) < m_hi["err_norm"] < 1.1 * math.ldexp(1.0, -52)

    if metal_ozaki.lib().ozaki_has_mpfr():
        big = math.ldexp(1.0, 600)
        A = np.array([[big, 1.0, -big]], dtype=np.float64)
        B = np.array([[1.0], [1.0], [1.0]], dtype=np.float64)
        c_mpfr = metal_ozaki.dgemm_mpfr(A, B, prec_bits=512)
        assert c_mpfr[0, 0] == 1.0


def test_spectrum_no_mpfr_policy(monkeypatch, tmp_path):
    import spectrum as spectrum_mod

    class FakeLib:
        @staticmethod
        def ozaki_has_mpfr():
            return 0

    monkeypatch.setattr(spectrum_mod, "lib", lambda: FakeLib())
    with pytest.raises(RuntimeError, match="refusing to fall back to FP64"):
        spectrum_mod.run_spectrum(n=4, s_list=[14], out_dir=tmp_path, no_mpfr_policy="error")

    res = spectrum_mod.run_spectrum(n=4, s_list=[14, 16], out_dir=tmp_path, no_mpfr_policy="fraction")
    assert res["has_mpfr"] is False
    assert "Fraction" in res["ground_truth"]
    # Native FP64 vs exact Fraction must NOT be identical 0 (unlike self-comparison A @ B)
    assert res["distributions"]["uniform"]["native_fp64"]["max_ulp_diff"] >= 1
    assert res["distributions"]["cancel_1e-12"]["native_fp64"]["err_elem"] > 0.0


def test_metrics_extreme_exponents_and_ulp_via_ctypes():
    x = math.ldexp(1.0, 1023)
    A = np.array([[x, x]], dtype=np.float64)
    B = np.array([[1.0], [-1.0]], dtype=np.float64)
    m = metal_ozaki.compute_metrics(A, B, np.array([[x]]), np.array([[0.0]]))
    assert m["err_elem"] == 0.5
    assert m["err_norm"] == 0.5

    y = math.ldexp(1.0, -1024)
    Ay = np.array([[y], [y]], dtype=np.float64)
    By = np.array([[1.0]], dtype=np.float64)
    my = metal_ozaki.compute_metrics(Ay, By, np.array([[1.0], [0.0]]), np.array([[y], [y]]))
    exp_y = math.ldexp(1.0 / math.sqrt(2.0), 1024)
    assert math.isfinite(my["err_norm"])
    assert abs(my["err_norm"] - exp_y) / exp_y < 1e-12

    m_ulp = metal_ozaki.compute_metrics(
        np.array([[1.0]]), np.array([[1.0]]),
        np.array([[x]]), np.array([[-x]]),
    )
    assert m_ulp["max_ulp_diff"] == 18428729675200069632


def test_c11_nonfinite_and_api_validation():
    for bad in (float("nan"), float("inf"), float("-inf")):
        for sm in (OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU):
            with pytest.raises(RuntimeError):
                metal_ozaki.dgemm_ref(np.array([[bad, 1.0]]), np.array([[1.0], [1.0]]), s=14, scale_mode=sm)
            with pytest.raises(RuntimeError):
                metal_ozaki.dgemm_ref(np.array([[1.0, 1.0]]), np.array([[bad], [1.0]]), s=14, scale_mode=sm)

    with pytest.raises(ValueError):
        metal_ozaki.dgemm_ref(np.zeros((2, 3)), np.zeros((4, 2)))
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_ref(np.zeros((2,)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_mpfr(np.zeros((2, 3)), np.zeros((4, 2)))
    with pytest.raises(ValueError):
        metal_ozaki.compute_metrics(np.zeros((2, 3)), np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((2, 2)))


def test_legacy_phase0_markdown_rendering_uses_na():
    from run_phase0 import render_phase0_markdown

    legacy = {
        "fingerprint": {"cpu_brand": "Apple M2"},
        "slc_handoff": {
            "records": [{
                "size_mb": 0.5,
                "gpu_read_after_cpu_write_ms": 0.2436,
                "gpu_read_gbps": 2.15,
                "cpu_read_after_gpu_write_ms": 0.0101,
                "cpu_read_gbps": 51.99,
            }]
        },
        "agx_alu": {
            "records": [{
                "op": "fp32_fma",
                "median_ms": 6.619,
                "gops": 1520.91,
                "rel_to_fp32_fma": 1.0,
            }]
        },
    }
    md = render_phase0_markdown(legacy)
    assert "| 0.5 | N/A (legacy wall: 0.2436 / 2.15) | N/A | 0.0101 / 51.99 | N/A |" in md
    assert "| `fp32_fma` | 6.619 | 1520.91 | N/A | 1.000x |" in md


def test_audit_closeout_api_bool_and_complex_validation():
    ok = np.ones((2, 2), dtype=np.float64)
    bad_bool = np.ones((2, 2), dtype=np.bool_)
    bad_cplx = np.ones((2, 2), dtype=np.complex128)
    for bad in (bad_bool, bad_cplx):
        with pytest.raises(TypeError):
            metal_ozaki.compute_metrics(bad, ok, ok, ok)
        with pytest.raises(TypeError):
            metal_ozaki.compute_metrics(ok, bad, ok, ok)
        with pytest.raises(TypeError):
            metal_ozaki.compute_metrics(ok, ok, bad, ok)
        with pytest.raises(TypeError):
            metal_ozaki.compute_metrics(ok, ok, ok, bad)

    with pytest.raises(TypeError):
        metal_ozaki.moduli_table(True)
    with pytest.raises(TypeError):
        metal_ozaki.kblock_test(True, 255)
    with pytest.raises(TypeError):
        metal_ozaki.kblock_test(16, True)
    with pytest.raises(TypeError):
        metal_ozaki.kblock_test(16, 255, k_block_size=True)


def test_audit_regression_v1_api_scalar_enum_and_bounds_validation():
    """Regressions for P2-4 (dgemm_ref) and api.py dgemm_mpfr/generate_* strict validation."""
    a = np.array([[2.0]], dtype=np.float64)
    b = np.array([[3.0]], dtype=np.float64)

    # P2-4: dgemm_ref rejects invalid crt_mode, enc_mode, bools, and 32-bit wraparound s.
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_ref(a, b, crt_mode=99)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_ref(a, b, enc_mode=99)
    with pytest.raises(TypeError):
        metal_ozaki.dgemm_ref(a, b, s=True)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_ref(a, b, s=(1 << 32) + 16)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_ref(a, b, k_block_size=-1)
    with pytest.raises(TypeError):
        metal_ozaki.dgemm_ref(a, b, return_trace=1)  # type: ignore[arg-type]

    # dgemm_mpfr prec_bits validation
    with pytest.raises(TypeError):
        metal_ozaki.dgemm_mpfr(a, b, prec_bits=True)
    for bad_prec in (-1, 1, 52, (1 << 32) + 512):
        with pytest.raises(ValueError):
            metal_ozaki.dgemm_mpfr(a, b, prec_bits=bad_prec)

    # generate_matrix / generate_cancel_pair validation
    for bad_kind in (99, -1, 2, (1 << 32) + 1):
        with pytest.raises(ValueError):
            metal_ozaki.generate_matrix(2, 2, kind=bad_kind)
    with pytest.raises(TypeError):
        metal_ozaki.generate_matrix(2, 2, kind=True)
    with pytest.raises(TypeError):
        metal_ozaki.generate_matrix(2, 2, kind=0, param=True)
    with pytest.raises(TypeError):
        metal_ozaki.generate_matrix(2, 2, kind=0, seed=True)
    with pytest.raises(ValueError):
        metal_ozaki.generate_matrix(2, 2, kind=0, seed=-1)
    with pytest.raises(ValueError):
        metal_ozaki.generate_matrix(2, 2, kind=0, seed=1 << 64)
    with pytest.raises(ValueError):
        metal_ozaki.generate_matrix(1 << 31, 1, kind=0)
    with pytest.raises(ValueError):
        metal_ozaki.generate_matrix(2, 2, kind=0, param=float("nan"))

    with pytest.raises(TypeError):
        metal_ozaki.generate_cancel_pair(2, 2, 2, cancel_scale=True)
    with pytest.raises(TypeError):
        metal_ozaki.generate_cancel_pair(2, 2, 2, seed=True)
    with pytest.raises(ValueError):
        metal_ozaki.generate_cancel_pair(2, 2, 2, seed=-1)
    with pytest.raises(ValueError):
        metal_ozaki.generate_cancel_pair(1 << 31, 1, 1)
