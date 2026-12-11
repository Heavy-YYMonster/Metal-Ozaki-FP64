"""Phase 4 Milestone 4.1 tests: pure-Python Fraction BLAS oracle, ABI/view validation, and C11 cross-verification."""

from __future__ import annotations

import ctypes
from fractions import Fraction
import math
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki._lib import (
    OZAKI_ALPHA_GENERAL,
    OZAKI_ALPHA_ONE,
    OZAKI_ALPHA_POW2,
    OZAKI_ALPHA_ZERO,
    OZAKI_COL_MAJOR,
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_ENCODE_U32_BITOPS,
    OZAKI_NO_TRANS,
    OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    OZAKI_TRANS,
    AlphaDecomp,
    U32Pair,
)
from metal_ozaki.api import _prepare_input_operand, _prepare_output_c
import py_oracle
from py_oracle import (
    STANDARD_MODULI,
    exact_f64_add,
    exact_f64_mul,
    exact_f64_rne,
    f64_bits,
    fraction_blas_f64,
    ozaki_blas_exact_python,
)

POS_ZERO_BITS = 0x0000000000000000
NEG_ZERO_BITS = 0x8000000000000000
POS_INF_BITS = 0x7FF0000000000000
NEG_INF_BITS = 0xFFF0000000000000
DBL_MAX_BITS = 0x7FEFFFFFFFFFFFFF
MIN_SUBNORMAL_BITS = 0x0000000000000001
NEG_MIN_SUBNORMAL_BITS = 0x8000000000000001
MIN_NORMAL_BITS = 0x0010000000000000
MAX_SUBNORMAL_BITS = 0x000FFFFFFFFFFFFF


def _c11_has_phase4() -> bool:
    try:
        c_lib = metal_ozaki.lib()
    except (FileNotFoundError, OSError):
        return False
    required = (
        "ozaki_dgemm_blas_ref",
        "ozaki_soft_f64_mul",
        "ozaki_soft_f64_add",
        "ozaki_decompose_alpha",
    )
    return all(hasattr(c_lib, name) for name in required)


requires_phase4_c11 = pytest.mark.skipif(
    not _c11_has_phase4(),
    reason="libmetal_ozaki_core.dylib does not yet export Phase 4 Milestone 4.1 C11 symbols",
)


# ---------------------------------------------------------------------------
# 1. Pure-Python exact_f64_rne / exact_f64_mul / exact_f64_add self-tests
# ---------------------------------------------------------------------------


def test_exact_f64_rne_zero_overflow_underflow_and_ties():
    # Exact zero rules
    assert f64_bits(exact_f64_rne(Fraction(0))) == POS_ZERO_BITS
    assert f64_bits(exact_f64_rne(Fraction(0), underflow_sign=0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_rne(Fraction(0), underflow_sign=1)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_rne(Fraction(0), underflow_sign=-1)) == NEG_ZERO_BITS

    # Overflow boundary: DBL_MAX = (2^53 - 1) * 2^971, ULP = 2^971, half-ULP = 2^970.
    # Exact tie (2^54 - 1) * 2^970 rounds to even -> overflows to +-inf.
    overflow_tie = Fraction((1 << 54) - 1, 1) * (1 << 970)
    assert f64_bits(exact_f64_rne(overflow_tie - 1)) == DBL_MAX_BITS
    assert f64_bits(exact_f64_rne(overflow_tie)) == POS_INF_BITS
    assert f64_bits(exact_f64_rne(-overflow_tie)) == NEG_INF_BITS
    assert f64_bits(exact_f64_rne(Fraction(10**400))) == POS_INF_BITS
    assert f64_bits(exact_f64_rne(Fraction(-(10**400)))) == NEG_INF_BITS

    # Underflow preserving negative zero (and exact min-subnormal tie to even)
    half_min_sub = Fraction(1, 1 << 1075)
    assert f64_bits(exact_f64_rne(half_min_sub)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_rne(-half_min_sub)) == NEG_ZERO_BITS
    assert f64_bits(exact_f64_rne(half_min_sub + Fraction(1, 1 << 1500))) == MIN_SUBNORMAL_BITS
    assert f64_bits(exact_f64_rne(-half_min_sub - Fraction(1, 1 << 1500))) == NEG_MIN_SUBNORMAL_BITS
    assert f64_bits(exact_f64_rne(Fraction(3, 1 << 1075))) == 2
    assert f64_bits(exact_f64_rne(Fraction(-1, 10**400))) == NEG_ZERO_BITS
    assert f64_bits(exact_f64_rne(Fraction(1, 10**400))) == POS_ZERO_BITS

    # Subnormal-to-normal rounding carry: 2^-1022 - 2^-1075 is exact tie between
    # MAX_SUBNORMAL (odd LSB) and MIN_NORMAL (even LSB) -> rounds up to MIN_NORMAL.
    sub_norm_tie = Fraction(1, 1 << 1022) - Fraction(1, 1 << 1075)
    assert f64_bits(exact_f64_rne(sub_norm_tie)) == MIN_NORMAL_BITS
    assert f64_bits(exact_f64_rne(sub_norm_tie - Fraction(1, 1 << 1200))) == MAX_SUBNORMAL_BITS

    # Normal ties-to-even at 1.0
    assert f64_bits(exact_f64_rne(Fraction(1) + Fraction(1, 1 << 53))) == f64_bits(1.0)
    assert f64_bits(exact_f64_rne(Fraction(1) + Fraction(3, 1 << 53))) == f64_bits(1.0 + math.ldexp(1.0, -51))
    assert f64_bits(exact_f64_rne(Fraction(1) + Fraction(1, 1 << 53) + Fraction(1, 1 << 100))) == f64_bits(
        1.0 + math.ldexp(1.0, -52)
    )

    # Reject bools and non-Fraction floats
    for bad in (True, False, np.bool_(True), 1.5, "1/2"):
        with pytest.raises(TypeError):
            exact_f64_rne(bad)  # type: ignore[arg-type]
    for bad_sign in (True, False, np.bool_(False), 1.0):
        with pytest.raises(TypeError):
            exact_f64_rne(Fraction(0), underflow_sign=bad_sign)  # type: ignore[arg-type]


def test_exact_f64_signed_zero_and_ieee_arithmetic():
    # Signed-zero addition rules
    assert f64_bits(exact_f64_add(0.0, 0.0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_add(0.0, -0.0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_add(-0.0, 0.0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_add(-0.0, -0.0)) == NEG_ZERO_BITS

    # Exact cancellation x + (-x) == +0.0 under RNE
    for x in (1.0, -1.0, 0.1, math.ldexp(1.0, -1074), math.ldexp(1.0, -1022), sys.float_info.max):
        assert f64_bits(exact_f64_add(x, -x)) == POS_ZERO_BITS
        assert f64_bits(exact_f64_add(-x, x)) == POS_ZERO_BITS

    # Signed-zero multiplication rules
    assert f64_bits(exact_f64_mul(0.0, 0.0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_mul(0.0, -0.0)) == NEG_ZERO_BITS
    assert f64_bits(exact_f64_mul(-0.0, 0.0)) == NEG_ZERO_BITS
    assert f64_bits(exact_f64_mul(-0.0, -0.0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_mul(-1.0, 0.0)) == NEG_ZERO_BITS
    assert f64_bits(exact_f64_mul(-1.0, -0.0)) == POS_ZERO_BITS
    assert f64_bits(exact_f64_mul(2.0, -0.0)) == NEG_ZERO_BITS

    # Inf and NaN
    assert f64_bits(exact_f64_add(math.inf, math.inf)) == POS_INF_BITS
    assert f64_bits(exact_f64_add(-math.inf, -math.inf)) == NEG_INF_BITS
    assert math.isnan(exact_f64_add(math.inf, -math.inf))
    assert math.isnan(exact_f64_mul(math.inf, 0.0))
    assert f64_bits(exact_f64_mul(-math.inf, 2.0)) == NEG_INF_BITS

    # Bit-for-bit parity against IEEE-754 float ops across boundary values
    vals = [
        0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 0.1, -0.3,
        math.ldexp(1.0, -1074), -math.ldexp(1.0, -1074),
        math.ldexp(1.0, -1022), -math.ldexp(1.0, -1022),
        struct.unpack("<d", struct.pack("<Q", MAX_SUBNORMAL_BITS))[0],
        sys.float_info.max, -sys.float_info.max,
        1.0 + math.ldexp(1.0, -52), math.ldexp(1.0, -53), math.ldexp(3.0, -54),
    ]
    for a in vals:
        for b in vals:
            assert f64_bits(exact_f64_mul(a, b)) == f64_bits(a * b)
            assert f64_bits(exact_f64_add(a, b)) == f64_bits(a + b)


# ---------------------------------------------------------------------------
# 2. Pure-Python ozaki_blas_exact_python & fraction_blas_f64 self-tests
# ---------------------------------------------------------------------------


def test_ozaki_blas_exact_hand_calculated_and_violations():
    # A = [[1.5, -0.5]], B = [[2.25], [0.75]], mu=[1], nu=[2]
    # A_int = [[3, -1]], B_int = [[9], [3]], Z = 27 - 3 = 24, Q = 24 * 2^-3 = 3.0.
    A = np.array([[1.5, -0.5]], dtype=np.float64)
    B = np.array([[2.25], [0.75]], dtype=np.float64)
    C0 = np.array([[0.5]], dtype=np.float64)

    # Moduli (5, 7, 11): M = 385, 2 * (27 + 3) = 60 < 385 -> 0 violations
    res = ozaki_blas_exact_python(A, B, C0, alpha=2.5, beta=-0.25, moduli=(5, 7, 11), mu=[1], nu=[2])
    assert res["range_violations"] == 0
    assert res["Z_mat"][0, 0] == 24
    # alpha * Q = 2.5 * 3.0 = 7.5; beta * C0 = -0.125; sum = 7.375
    assert f64_bits(res["P_single_round"][0, 0]) == f64_bits(7.5)
    assert f64_bits(res["P_double_round"][0, 0]) == f64_bits(7.5)
    assert f64_bits(res["C_quant_staged"][0, 0]) == f64_bits(7.375)
    assert f64_bits(res["C_quant_fused"][0, 0]) == f64_bits(7.375)
    assert f64_bits(res["C_unquant_exact"][0, 0]) == f64_bits(7.375)

    # Moduli (5, 7): M = 35, 24 -> -11 (mod 35), Q_crt = -11 / 8 = -1.375
    res2 = ozaki_blas_exact_python(A, B, C0, alpha=2.0, beta=1.0, moduli=(5, 7), mu=[1], nu=[2])
    assert res2["range_violations"] == 1
    assert res2["Z_mat"][0, 0] == 24
    assert f64_bits(res2["P_single_round"][0, 0]) == f64_bits(-2.75)
    assert f64_bits(res2["C_quant_staged"][0, 0]) == f64_bits(-2.25)
    assert f64_bits(res2["C_unquant_exact"][0, 0]) == f64_bits(6.5)


def test_single_vs_double_rounding_discriminators():
    # 1) 1-ULP tie discriminator:
    # Q = 2^54 + 2 (exact tie between 2^54 [even] and 2^54 + 4 [odd]).
    # RNE(Q) = 2^54; alpha = 1.5 -> RNE(1.5 * RNE(Q)) = 3 * 2^53.
    # Single rounding: 1.5 * (2^54 + 2) = 3 * 2^53 + 3 -> rounds to 3 * 2^53 + 4!
    A = np.array([[float(1 << 52), 1.0]], dtype=np.float64)
    B = np.array([[4.0], [2.0]], dtype=np.float64)
    res = ozaki_blas_exact_python(A, B, None, alpha=1.5, beta=0.0, moduli=STANDARD_MODULI[:10], mu=[0], nu=[0])
    assert res["range_violations"] == 0
    assert res["Z_mat"][0, 0] == (1 << 54) + 2
    p_single = res["P_single_round"][0, 0]
    p_double = res["P_double_round"][0, 0]
    assert f64_bits(p_single) != f64_bits(p_double)
    assert f64_bits(p_single) - f64_bits(p_double) == 1
    assert f64_bits(p_single) == f64_bits(3.0 * (1 << 53) + 4.0)
    assert f64_bits(p_double) == f64_bits(3.0 * (1 << 53))
    assert f64_bits(res["C_quant_staged"][0, 0]) == f64_bits(p_single)

    # 2) Intermediate overflow rescue: Q = 2^1024 overflows binary64, alpha = 0.5 rescues to 2^1023
    A_hi = np.array([[math.ldexp(1.0, 512)]], dtype=np.float64)
    B_hi = np.array([[math.ldexp(1.0, 512)]], dtype=np.float64)
    res_hi = ozaki_blas_exact_python(A_hi, B_hi, None, alpha=0.5, beta=0.0, moduli=STANDARD_MODULI[:4], mu=[-512], nu=[-512])
    assert f64_bits(res_hi["P_single_round"][0, 0]) == f64_bits(math.ldexp(1.0, 1023))
    assert f64_bits(res_hi["P_double_round"][0, 0]) == POS_INF_BITS

    # 3) Intermediate underflow rescue: Q = 2^-1075 ties to 0.0, alpha = 4.0 rescues to 2^-1073
    A_lo = np.array([[math.ldexp(1.0, -537)]], dtype=np.float64)
    B_lo = np.array([[math.ldexp(1.0, -538)]], dtype=np.float64)
    res_lo = ozaki_blas_exact_python(A_lo, B_lo, None, alpha=4.0, beta=0.0, moduli=STANDARD_MODULI[:4], mu=[537], nu=[538])
    assert f64_bits(res_lo["P_single_round"][0, 0]) == f64_bits(math.ldexp(1.0, -1073))
    assert f64_bits(res_lo["P_double_round"][0, 0]) == POS_ZERO_BITS


def test_staged_vs_fused_cancellation_discriminator():
    # alpha * Q = 1 + 2^-53 + 2^-54 -> rounds to P = 1 + 2^-52.
    # C0 = -1.0, beta = 1.0:
    #   staged = RNE((1 + 2^-52) - 1) = 2^-52
    #   fused  = RNE((1 + 2^-53 + 2^-54) - 1) = 3 * 2^-54
    A = np.array([[1.0, math.ldexp(3.0, -54)]], dtype=np.float64)
    B = np.array([[1.0], [1.0]], dtype=np.float64)
    C0 = np.array([[-1.0]], dtype=np.float64)
    res = ozaki_blas_exact_python(A, B, C0, alpha=1.0, beta=1.0, moduli=STANDARD_MODULI[:10], mu=[54], nu=[0])
    assert res["range_violations"] == 0
    assert f64_bits(res["C_quant_staged"][0, 0]) == f64_bits(math.ldexp(1.0, -52))
    assert f64_bits(res["C_quant_fused"][0, 0]) == f64_bits(math.ldexp(3.0, -54))
    assert f64_bits(res["C_unquant_exact"][0, 0]) == f64_bits(math.ldexp(3.0, -54))


def test_oracle_signed_zero_beta0_alpha0_k0_and_transposes():
    # Z == 0 with negative alpha -> P = +0.0 (not -0.0)
    A_zero = np.array([[0.0, 1.0]], dtype=np.float64)
    B_zero = np.array([[1.0], [0.0]], dtype=np.float64)
    res_z0 = ozaki_blas_exact_python(A_zero, B_zero, None, alpha=-1.0, beta=0.0, moduli=STANDARD_MODULI[:4], mu=[0], nu=[0])
    assert f64_bits(res_z0["P_single_round"][0, 0]) == POS_ZERO_BITS
    assert f64_bits(res_z0["C_quant_staged"][0, 0]) == POS_ZERO_BITS

    # Z == 0 (P = +0.0) + beta * (-0.0) = (+0.0) + (-0.0) = +0.0
    C_neg0 = np.array([[-0.0]], dtype=np.float64)
    res_z0_c = ozaki_blas_exact_python(A_zero, B_zero, C_neg0, alpha=-1.0, beta=1.0, moduli=STANDARD_MODULI[:4], mu=[0], nu=[0])
    assert f64_bits(res_z0_c["C_quant_staged"][0, 0]) == POS_ZERO_BITS

    # Nonzero negative alpha * Q underflowing to -0.0, plus (-0.0) -> -0.0!
    A_tiny = np.array([[math.ldexp(1.0, -537)]], dtype=np.float64)
    B_tiny = np.array([[math.ldexp(1.0, -538)]], dtype=np.float64)
    res_uf = ozaki_blas_exact_python(A_tiny, B_tiny, C_neg0, alpha=-1.0, beta=1.0, moduli=STANDARD_MODULI[:4], mu=[537], nu=[538])
    assert f64_bits(res_uf["P_single_round"][0, 0]) == NEG_ZERO_BITS
    assert f64_bits(res_uf["C_quant_staged"][0, 0]) == NEG_ZERO_BITS
    assert f64_bits(res_uf["C_quant_fused"][0, 0]) == NEG_ZERO_BITS

    # beta == 0 (and -0.0) ignores NaN-poisoned C0
    C_nan = np.array([[math.nan]], dtype=np.float64)
    for b_zero in (0.0, -0.0):
        res_b0 = ozaki_blas_exact_python(
            np.array([[2.0]]), np.array([[3.0]]), C_nan,
            alpha=1.5, beta=b_zero, moduli=STANDARD_MODULI[:4], mu=[0], nu=[0],
        )
        assert f64_bits(res_b0["C_quant_staged"][0, 0]) == f64_bits(9.0)
        assert f64_bits(res_b0["C_unquant_exact"][0, 0]) == f64_bits(9.0)

    # alpha == 0 (and -0.0) ignores NaN-poisoned A and B and preserves signed-zero C0 scaling
    A_nan = np.array([[math.nan, math.inf]], dtype=np.float64)
    B_nan = np.array([[math.nan], [-math.inf]], dtype=np.float64)
    for a_zero in (0.0, -0.0):
        res_a0_b1 = ozaki_blas_exact_python(A_nan, B_nan, C_neg0, alpha=a_zero, beta=1.0, moduli=(), mu=[], nu=[])
        assert f64_bits(res_a0_b1["C_quant_staged"][0, 0]) == NEG_ZERO_BITS
        res_a0_b0 = ozaki_blas_exact_python(A_nan, B_nan, C_nan, alpha=a_zero, beta=0.0, moduli=(), mu=[], nu=[])
        assert f64_bits(res_a0_b0["C_quant_staged"][0, 0]) == POS_ZERO_BITS
        res_a0_bm2 = ozaki_blas_exact_python(
            A_nan, B_nan, np.array([[0.0]]), alpha=a_zero, beta=-2.0, moduli=(), mu=[], nu=[]
        )
        assert f64_bits(res_a0_bm2["C_quant_staged"][0, 0]) == NEG_ZERO_BITS

    # K == 0 skips A and B and scales C0
    A_k0 = np.empty((2, 0), dtype=np.float64)
    B_k0 = np.empty((0, 3), dtype=np.float64)
    C0_23 = np.array([[-0.0, 2.0, -3.0], [0.0, -4.0, 5.0]], dtype=np.float64)
    res_k0 = ozaki_blas_exact_python(A_k0, B_k0, C0_23, alpha=7.0, beta=1.0, moduli=(), mu=[], nu=[])
    assert np.array_equal(res_k0["C_quant_staged"].view(np.uint64), C0_23.view(np.uint64))

    # M == 0 / N == 0 return empty shapes cleanly
    res_m0 = ozaki_blas_exact_python(np.empty((0, 2)), np.empty((2, 3)), None, alpha=1.0, beta=1.0, moduli=(), mu=[], nu=[])
    assert res_m0["C_quant_staged"].shape == (0, 3)

    # All 4 transpose combinations match explicit transposed inputs bit-for-bit
    rng = np.random.default_rng(42)
    opA = rng.standard_normal((3, 4))
    opB = rng.standard_normal((4, 2))
    C0_32 = rng.standard_normal((3, 2))
    mu = [20, 20, 20]
    nu = [20, 20]
    base = ozaki_blas_exact_python(opA, opB, C0_32, alpha=-1.25, beta=0.75, moduli=STANDARD_MODULI[:14], mu=mu, nu=nu)
    for ta in (False, True):
        for tb in (False, True):
            Ain = opA.T.copy() if ta else opA
            Bin = opB.T.copy() if tb else opB
            got = ozaki_blas_exact_python(
                Ain, Bin, C0_32, alpha=-1.25, beta=0.75, moduli=STANDARD_MODULI[:14], mu=mu, nu=nu,
                trans_a=ta, trans_b=tb,
            )
            for key in ("C_quant_staged", "C_quant_fused", "C_unquant_exact", "P_single_round", "P_double_round"):
                assert np.array_equal(got[key].view(np.uint64), base[key].view(np.uint64))
            ref_unq = fraction_blas_f64(Ain, Bin, C0_32, alpha=-1.25, beta=0.75, trans_a=ta, trans_b=tb)
            assert np.array_equal(ref_unq.view(np.uint64), base["C_unquant_exact"].view(np.uint64))


# ---------------------------------------------------------------------------
# 3. ABI layout, view stride validation, strict bool rejection, & python -O
# ---------------------------------------------------------------------------


def test_phase4_constants_and_ctypes_abi_layout():
    assert metal_ozaki.OZAKI_ROW_MAJOR == 101
    assert metal_ozaki.OZAKI_COL_MAJOR == 102
    assert metal_ozaki.OZAKI_NO_TRANS == 111
    assert metal_ozaki.OZAKI_TRANS == 112
    assert metal_ozaki.OZAKI_ALPHA_ZERO == 0
    assert metal_ozaki.OZAKI_ALPHA_ONE == 1
    assert metal_ozaki.OZAKI_ALPHA_POW2 == 2
    assert metal_ozaki.OZAKI_ALPHA_GENERAL == 3

    assert ctypes.sizeof(U32Pair) == 8
    assert ctypes.sizeof(AlphaDecomp) == 24
    assert AlphaDecomp.kind.offset == 0
    assert AlphaDecomp.sign.offset == 4
    assert AlphaDecomp.exp2_shift.offset == 8
    assert AlphaDecomp.mant_nlimbs.offset == 12
    assert AlphaDecomp.mant_limbs.offset == 16


def test_zero_copy_view_resolution_and_stride_validation():
    big_c = np.arange(10 * 12, dtype=np.float64).reshape(10, 12)
    big_f = np.asfortranarray(big_c)

    # Padded C-order submatrix view -> ZERO COPY!
    sub_c = big_c[1:4, 2:7]  # shape (3, 5), strides (12*8, 8)
    view, shape, c_trans, ld = _prepare_input_operand(sub_c, False, OZAKI_ROW_MAJOR, "A")
    assert view.ctypes.data == sub_c.ctypes.data
    assert shape == (3, 5)
    assert c_trans == OZAKI_NO_TRANS
    assert ld == 12

    # Same C-order submatrix used under COL_MAJOR -> ZERO COPY via OZAKI_TRANS!
    view_f, shape_f, c_trans_f, ld_f = _prepare_input_operand(sub_c, False, OZAKI_COL_MAJOR, "A")
    assert view_f.ctypes.data == sub_c.ctypes.data
    assert shape_f == (3, 5)
    assert c_trans_f == OZAKI_TRANS
    assert ld_f == 12

    # Transposed view sub_c.T (ColMajor!) used under ROW_MAJOR -> ZERO COPY via OZAKI_TRANS!
    view_t, shape_t, c_trans_t, ld_t = _prepare_input_operand(sub_c.T, False, OZAKI_ROW_MAJOR, "A")
    assert view_t.ctypes.data == sub_c.ctypes.data
    assert shape_t == (5, 3)
    assert c_trans_t == OZAKI_TRANS
    assert ld_t == 12

    # Padded F-order submatrix view -> ZERO COPY under COL_MAJOR!
    sub_f = big_f[2:6, 1:4]  # shape (4, 3), strides (8, 10*8)
    vf, sf, tf, ldf = _prepare_input_operand(sub_f, False, OZAKI_COL_MAJOR, "A")
    assert vf.ctypes.data == sub_f.ctypes.data
    assert sf == (4, 3)
    assert tf == OZAKI_NO_TRANS
    assert ldf == 10

    # Padded C output views (RowMajor and ColMajor) -> ZERO COPY!
    c_out_c, ldc_c = _prepare_output_c(sub_c, 3, 5, 1.0, OZAKI_ROW_MAJOR)
    assert c_out_c is sub_c and ldc_c == 12
    c_out_f, ldc_f = _prepare_output_c(sub_f, 4, 3, 1.0, OZAKI_COL_MAJOR)
    assert c_out_f is sub_f and ldc_f == 10

    # Reject C layout mismatching requested order
    with pytest.raises(ValueError):
        _prepare_output_c(sub_f, 4, 3, 1.0, OZAKI_ROW_MAJOR)
    with pytest.raises(ValueError):
        _prepare_output_c(sub_c, 3, 5, 1.0, OZAKI_COL_MAJOR)

    # Reject negative strides, non-unit inner strides, broadcast zero strides, overlapping rows
    bad_views = [
        big_c[::-1, :4],              # negative row stride
        big_c[:4, ::-1],              # negative col stride
        big_c[::2, ::2],              # non-unit in both axes
        np.broadcast_to(big_c[0:1, :4], (3, 4)),  # zero row stride
        np.lib.stride_tricks.as_strided(big_c, shape=(4, 4), strides=(24, 8)),  # overlapping rows (e0=3 < 4)
        np.lib.stride_tricks.as_strided(big_c, shape=(1, 4), strides=(8, 0)),   # zero col stride on 1x4
        np.lib.stride_tricks.as_strided(big_c, shape=(4, 1), strides=(0, 8)),   # zero row stride on 4x1
    ]
    for bad in bad_views:
        with pytest.raises(ValueError):
            _prepare_input_operand(bad, False, OZAKI_ROW_MAJOR, "A")
        with pytest.raises(ValueError):
            _prepare_input_operand(bad, False, OZAKI_COL_MAJOR, "A")

    # Reject read-only C, wrong dtype C, non-ndarray C, unaligned buffer, and C=None with beta!=0
    unaligned = np.frombuffer(bytearray(100), dtype=np.float64, count=4, offset=1).reshape(2, 2)
    with pytest.raises(ValueError):
        _prepare_input_operand(unaligned, False, OZAKI_ROW_MAJOR, "A")
    with pytest.raises(ValueError):
        _prepare_output_c(unaligned, 2, 2, 0.0, OZAKI_ROW_MAJOR)

    ro = big_c[:3, :4].copy()
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        _prepare_output_c(ro, 3, 4, 0.0, OZAKI_ROW_MAJOR)
    with pytest.raises(ValueError):
        _prepare_output_c(np.zeros((3, 4), dtype=np.float32), 3, 4, 0.0, OZAKI_ROW_MAJOR)
    with pytest.raises(ValueError):
        _prepare_output_c(np.zeros((3, 4), dtype=">f8"), 3, 4, 0.0, OZAKI_ROW_MAJOR)
    with pytest.raises(TypeError):
        _prepare_output_c([[0.0, 0.0]], 1, 2, 0.0, OZAKI_ROW_MAJOR)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _prepare_output_c(None, 3, 4, 1.0, OZAKI_ROW_MAJOR)


def test_dgemm_blas_ref_strict_validation_and_python_o_safety():
    A = np.ones((2, 3), dtype=np.float64)
    B = np.ones((3, 2), dtype=np.float64)

    # Strict bool rejection on numeric / enum / order args
    for bad_bool in (True, False, np.bool_(True)):
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, s=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, scale_mode=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, crt_mode=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, enc_mode=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, k_block_size=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, alpha=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, beta=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(A, B, order=bad_bool)  # type: ignore[arg-type]

    # Invalid transpose / order / bounds / shapes / bad strides
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, B, trans_a=1)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, B, trans_b=0)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, B, order="X")
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, B, order=100)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, B, s=0)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, B, s=25)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A, np.ones((4, 2)))
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(A[::-1, :], B)
    with pytest.raises(ValueError):
        metal_ozaki.dgemm_blas_ref(np.ones((4, 4))[::2, ::2], np.ones((2, 2)))

    # Strict real-numeric dtype allowlist (reject bool, complex, object-bool, str, bytes, datetime64, timedelta64)
    non_real_arrays = [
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
    for bad_arr in non_real_arrays:
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(bad_arr, eye2)
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(eye2, bad_arr)
        with pytest.raises(TypeError):
            ozaki_blas_exact_python(bad_arr, eye2, None, 1.0, 0.0, STANDARD_MODULI[:4], [0, 0], [0, 0])
        with pytest.raises(TypeError):
            fraction_blas_f64(bad_arr, eye2, None, 1.0, 0.0)
        with pytest.raises(TypeError):
            ozaki_blas_exact_python(eye2, eye2, bad_arr, 1.0, 1.0, STANDARD_MODULI[:4], [0, 0], [0, 0])

    # Mixed Python bool/int nested sequences MUST be rejected before NumPy upcasts them to int64/float64!
    mixed_bool_seqs = [
        [[True, 2]],
        [[np.bool_(False), 2.5]],
        ((1, False), (3, 4)),
        [np.array([True, False]), np.array([1, 2])],
    ]
    for bad_seq in mixed_bool_seqs:
        rhs = np.ones((2, 1), dtype=np.float64)
        with pytest.raises(TypeError):
            metal_ozaki.dgemm_blas_ref(bad_seq, rhs)
        with pytest.raises(TypeError):
            py_oracle.fraction_matmul_f64(bad_seq, rhs)
        with pytest.raises(TypeError):
            fraction_blas_f64(bad_seq, rhs, None, 1.0, 0.0)
        with pytest.raises(TypeError):
            ozaki_blas_exact_python(bad_seq, rhs, None, 1.0, 0.0, STANDARD_MODULI[:4], [0] * len(bad_seq), [0])

    # Shape mismatches in fraction_matmul_f64 and ozaki_exact_python raise ValueError (not AssertionError).
    with pytest.raises(ValueError):
        py_oracle.fraction_matmul_f64(np.array([[2.0]]), np.array([[3.0], [5.0]]))
    with pytest.raises(ValueError):
        py_oracle.ozaki_exact_python(np.array([[2.0]]), np.array([[3.0], [5.0]]), STANDARD_MODULI[:4], [0], [0])

    # Zero runtime assert statements across the entire wrappers/python/metal_ozaki/ tree!
    import ast
    from pathlib import Path
    pkg_dir = Path(metal_ozaki.__file__).resolve().parent
    found_asserts = []
    for py_path in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                found_asserts.append(f"{py_path.name}:{node.lineno}")
    assert found_asserts == [], f"Found assert statements in wrappers/python/metal_ozaki: {found_asserts}"

    # Verify validation remains active under `python -O` (no assert-based validation)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(pkg_dir.parent), str(Path(py_oracle.__file__).resolve().parent)))
    code = (
        "import numpy as np, metal_ozaki\n"
        "from py_oracle import exact_f64_rne, fraction_matmul_f64, ozaki_blas_exact_python, ozaki_exact_python\n"
        "A = np.ones((2, 3), dtype=np.float64)\n"
        "B = np.ones((3, 2), dtype=np.float64)\n"
        "for fn in (\n"
        "    lambda: metal_ozaki.dgemm_blas_ref(A, B, s=True),\n"
        "    lambda: metal_ozaki.dgemm_blas_ref(A, B, alpha=False),\n"
        "    lambda: metal_ozaki.dgemm_blas_ref([[True, 2]], [[3], [4]]),\n"
        "    lambda: metal_ozaki.dgemm_blas_ref(A[::-1, :], B),\n"
        "    lambda: fraction_matmul_f64(np.array([[2.0]]), np.array([[3.0], [5.0]])),\n"
        "    lambda: ozaki_exact_python(np.array([[2.0]]), np.array([[3.0], [5.0]]), (5, 7), [0], [0]),\n"
        "    lambda: ozaki_blas_exact_python(A, B, None, 1.0, 1.0, (5, 7), [0, 0], [0, 0]),\n"
        "    lambda: exact_f64_rne(True),\n"
        "):\n"
        "    try:\n"
        "        fn()\n"
        "    except (TypeError, ValueError):\n"
        "        continue\n"
        "    raise SystemExit('validation bypassed under python -O')\n"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 4. Cross-verification against C11 Phase 4 Milestone 4.1 (runs when built)
# ---------------------------------------------------------------------------


@requires_phase4_c11
def test_c11_decompose_alpha_and_soft_f64_parity():
    d0 = metal_ozaki.decompose_alpha(0.0)
    assert d0.kind == OZAKI_ALPHA_ZERO
    dm0 = metal_ozaki.decompose_alpha(-0.0)
    assert dm0.kind == OZAKI_ALPHA_ZERO

    d1 = metal_ozaki.decompose_alpha(1.0)
    assert d1.kind == OZAKI_ALPHA_ONE and d1.sign == 0 and d1.exp2_shift == 0

    dm1 = metal_ozaki.decompose_alpha(-1.0)
    assert dm1.kind == OZAKI_ALPHA_POW2 and dm1.sign == 1 and dm1.exp2_shift == 0 and dm1.mant_nlimbs == 1
    assert dm1.mant_limbs[0] == 1

    dp2 = metal_ozaki.decompose_alpha(-math.ldexp(1.0, -1074))
    assert dp2.kind == OZAKI_ALPHA_POW2 and dp2.sign == 1 and dp2.exp2_shift == -1074 and dp2.mant_limbs[0] == 1

    dg = metal_ozaki.decompose_alpha(1.5)
    assert dg.kind == OZAKI_ALPHA_GENERAL and dg.sign == 0 and dg.exp2_shift == -1 and dg.mant_limbs[0] == 3

    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(RuntimeError):
            metal_ozaki.decompose_alpha(bad)

    # Bit-exact parity between C11 soft_f64_mul/add and Python Fraction oracle
    vals = [
        0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 0.1, -0.3,
        math.ldexp(1.0, -1074), -math.ldexp(1.0, -1074),
        math.ldexp(1.0, -1022), -math.ldexp(1.0, -1022),
        struct.unpack("<d", struct.pack("<Q", MAX_SUBNORMAL_BITS))[0],
        sys.float_info.max, -sys.float_info.max,
        1.0 + math.ldexp(1.0, -52), math.ldexp(1.0, -53), math.ldexp(3.0, -54),
    ]
    for a in vals:
        for b in vals:
            assert f64_bits(metal_ozaki.soft_f64_mul(a, b)) == f64_bits(exact_f64_mul(a, b))
            assert f64_bits(metal_ozaki.soft_f64_add(a, b)) == f64_bits(exact_f64_add(a, b))


@requires_phase4_c11
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_c11_dgemm_blas_ref_matches_oracle_all_8_layouts(order, trans_a, trans_b, scale_mode):
    rng = np.random.default_rng(1234 + int(trans_a) * 2 + int(trans_b))
    M, N, K = 5, 4, 7
    s = 16

    opA = rng.standard_normal((M, K))
    opB = rng.standard_normal((K, N))
    C0_base = rng.standard_normal((M, N))

    _, tr = metal_ozaki.dgemm_ref(opA, opB, s=s, scale_mode=scale_mode, return_trace=True)
    mu = tr["mu_A"].tolist()
    nu = tr["nu_B"].tolist()

    np_ord = order
    A_phys = np.array(opA.T if trans_a else opA, dtype=np.float64, order=np_ord)
    B_phys = np.array(opB.T if trans_b else opB, dtype=np.float64, order=np_ord)

    for alpha, beta in ((1.0, 0.0), (-1.0, 1.0), (0.5, -1.0), (1.5, 0.25), (0.1, 0.1)):
        # Test padded submatrix views with guard sentinels around C to confirm zero-copy & no OOB writes
        pad_c = np.full((M + 3, N + 4), 12345.6789, dtype=np.float64, order=np_ord)
        C_view = pad_c[1 : 1 + M, 2 : 2 + N]
        C_view[:, :] = C0_base

        got = metal_ozaki.dgemm_blas_ref(
            A_phys, B_phys,
            alpha=alpha, beta=beta, C=C_view,
            trans_a=trans_a, trans_b=trans_b, order=order,
            s=s, scale_mode=scale_mode, crt_mode=OZAKI_CRT_EXACT_INT,
            enc_mode=OZAKI_ENCODE_U32_BITOPS,
        )
        assert got is C_view
        assert got.ctypes.data == C_view.ctypes.data

        oracle = ozaki_blas_exact_python(
            A_phys, B_phys, C0_base, alpha, beta, STANDARD_MODULI[:s], mu, nu,
            trans_a=trans_a, trans_b=trans_b,
        )
        assert oracle["range_violations"] == 0
        assert np.array_equal(got.view(np.uint64), oracle["C_quant_staged"].view(np.uint64))

        # Guard padding around C_view must be completely untouched
        mask = np.ones_like(pad_c, dtype=bool)
        mask[1 : 1 + M, 2 : 2 + N] = False
        assert np.all(pad_c[mask] == 12345.6789)


@requires_phase4_c11
def test_c11_dgemm_blas_ref_single_rounding_and_edge_cases():
    # Single-vs-double rounding discriminator: C11 MUST match single rounding!
    A = np.array([[float(1 << 52), 1.0]], dtype=np.float64)
    B = np.array([[4.0], [2.0]], dtype=np.float64)
    _, tr = metal_ozaki.dgemm_ref(A, B, s=14, scale_mode=OZAKI_SCALE_FAST, return_trace=True)
    oracle = ozaki_blas_exact_python(
        A, B, None, alpha=1.5, beta=0.0, moduli=STANDARD_MODULI[:14],
        mu=tr["mu_A"].tolist(), nu=tr["nu_B"].tolist(),
    )
    assert f64_bits(oracle["P_single_round"][0, 0]) != f64_bits(oracle["P_double_round"][0, 0])
    for crt_mode in (OZAKI_CRT_EXACT_INT, OZAKI_CRT_LIMB16, OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_FIXED_MOD1_96):
        c_got = metal_ozaki.dgemm_blas_ref(A, B, alpha=1.5, beta=0.0, s=14, crt_mode=crt_mode)
        assert f64_bits(c_got[0, 0]) == f64_bits(oracle["P_single_round"][0, 0])
    c_got_s16 = metal_ozaki.dgemm_blas_ref(A, B, alpha=1.5, beta=0.0, s=16, crt_mode=OZAKI_CRT_LIMB16)
    assert f64_bits(c_got_s16[0, 0]) == f64_bits(oracle["P_single_round"][0, 0])

    # beta == 0 ignores NaN-poisoned C0
    C_nan = np.full((1, 1), math.nan, dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(np.array([[2.0]]), np.array([[3.0]]), alpha=1.5, beta=0.0, C=C_nan, s=14)
    assert f64_bits(C_nan[0, 0]) == f64_bits(9.0)

    # alpha == 0 and K == 0 ignore NaN-poisoned A/B and preserve -0.0 when beta == 1
    A_nan = np.array([[math.nan, math.inf]], dtype=np.float64)
    B_nan = np.array([[math.nan], [-math.inf]], dtype=np.float64)
    C_neg0 = np.array([[-0.0]], dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(A_nan, B_nan, alpha=0.0, beta=1.0, C=C_neg0, s=14)
    assert f64_bits(C_neg0[0, 0]) == NEG_ZERO_BITS

    C_k0 = np.array([[-0.0, 2.0]], dtype=np.float64)
    metal_ozaki.dgemm_blas_ref(np.empty((1, 0)), np.empty((0, 2)), alpha=3.0, beta=1.0, C=C_k0, s=14)
    assert f64_bits(C_k0[0, 0]) == NEG_ZERO_BITS
    assert f64_bits(C_k0[0, 1]) == f64_bits(2.0)

    # M == 0 / N == 0 no-op
    out_m0 = metal_ozaki.dgemm_blas_ref(np.empty((0, 3)), np.empty((3, 2)), alpha=1.0, beta=0.0, s=14)
    assert out_m0.shape == (0, 2)

    # Overlap rejection (C == A) leaves C untouched
    buf = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    snap = buf.copy()
    with pytest.raises(RuntimeError):
        metal_ozaki.dgemm_blas_ref(buf, np.eye(2, dtype=np.float64), alpha=1.0, beta=0.0, C=buf, s=14)
    assert np.array_equal(buf.view(np.uint64), snap.view(np.uint64))

    # Non-finite active operand leaves C untouched
    C_guard = np.array([[42.0]], dtype=np.float64)
    for bad_call in (
        lambda: metal_ozaki.dgemm_blas_ref(np.array([[math.nan]]), np.array([[1.0]]), alpha=1.0, beta=0.0, C=C_guard, s=14),
        lambda: metal_ozaki.dgemm_blas_ref(np.array([[1.0]]), np.array([[math.inf]]), alpha=1.0, beta=0.0, C=C_guard, s=14),
        lambda: metal_ozaki.dgemm_blas_ref(np.array([[1.0]]), np.array([[1.0]]), alpha=math.nan, beta=0.0, C=C_guard, s=14),
        lambda: metal_ozaki.dgemm_blas_ref(np.array([[1.0]]), np.array([[1.0]]), alpha=1.0, beta=math.inf, C=C_guard, s=14),
    ):
        with pytest.raises(RuntimeError):
            bad_call()
        assert f64_bits(C_guard[0, 0]) == f64_bits(42.0)

    C_bad = np.array([[math.nan]], dtype=np.float64)
    with pytest.raises(RuntimeError):
        metal_ozaki.dgemm_blas_ref(np.array([[1.0]]), np.array([[1.0]]), alpha=1.0, beta=1.0, C=C_bad, s=14)
    assert math.isnan(C_bad[0, 0])
