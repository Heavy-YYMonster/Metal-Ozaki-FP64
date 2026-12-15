"""Reference routines linked only into the C test oracle."""

from __future__ import annotations

import ctypes as ct
from functools import cache
import math
import struct

import numpy as np

from metal_ozaki import _abi as abi, _validation as v
from metal_ozaki._abi import (
    Complex64, OZAKI_CRT_EXACT_INT, OZAKI_CRT_LIMB16, OZAKI_MAX_MODULI, OZAKI_SCALE_FAST, _bind,
)
from metal_ozaki._validation import _validate_real_scalar, bounded_int
from metal_ozaki.linalg import _data


OZAKI_MAX_LIMBS = 24
OZAKI_ENCODE_NATIVE_F64 = 0
OZAKI_ENCODE_U32_BITOPS = 1

OZAKI_DIST_UNIFORM = 0
OZAKI_DIST_PHI = 1
OZAKI_DIST_CANCEL = 2

OZAKI_ALPHA_ZERO = 0
OZAKI_ALPHA_ONE = 1
OZAKI_ALPHA_POW2 = 2
OZAKI_ALPHA_GENERAL = 3


class U32Pair(ct.Structure):
    _fields_ = [("lo", ct.c_uint32), ("hi", ct.c_uint32)]


class AlphaDecomp(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int),
        ("sign", ct.c_int),
        ("exp2_shift", ct.c_int),
        ("mant_nlimbs", ct.c_int),
        ("mant_limbs", ct.c_uint16 * 4),
    ]


class ModuliTable(ct.Structure):
    _fields_ = [
        ("s", ct.c_int),
        ("custom", ct.c_int),
        ("m", ct.c_uint16 * OZAKI_MAX_MODULI),
        ("y_inv", ct.c_uint16 * OZAKI_MAX_MODULI),
        ("q_weight_f32", ct.c_float * OZAKI_MAX_MODULI),
        ("inv_m_f32", ct.c_float * OZAKI_MAX_MODULI),
        ("M_limbs", ct.c_uint16 * OZAKI_MAX_LIMBS),
        ("M_nlimbs", ct.c_int),
        ("M_half_limbs", ct.c_uint16 * OZAKI_MAX_LIMBS),
        ("M_half_nlimbs", ct.c_int),
        ("Mi_yi_limbs", (ct.c_uint16 * OZAKI_MAX_LIMBS) * OZAKI_MAX_MODULI),
        ("Mi_yi_nlimbs", ct.c_int * OZAKI_MAX_MODULI),
        ("fixed96_w", (ct.c_uint32 * 3) * OZAKI_MAX_MODULI),
        ("fixed128_w", (ct.c_uint32 * 4) * OZAKI_MAX_MODULI),
        ("df32_w_hi", ct.c_float * OZAKI_MAX_MODULI),
        ("df32_w_lo", ct.c_float * OZAKI_MAX_MODULI),
        ("barrett_recip", ct.c_uint64 * OZAKI_MAX_MODULI),
        ("log2_M", ct.c_double),
    ]


class OzakiTrace(ct.Structure):
    _fields_ = [
        ("A_mod", ct.POINTER(ct.c_int8)),
        ("B_mod", ct.POINTER(ct.c_int8)),
        ("C_rem", ct.POINTER(ct.c_uint8)),
        ("Z_exact_i64", ct.POINTER(ct.c_int64)),
        ("Z_exact_overflow", ct.c_int),
        ("C_layer2", ct.POINTER(ct.c_double)),
        ("C_layer3", ct.POINTER(ct.c_double)),
        ("mu_A", ct.POINTER(ct.c_int32)),
        ("nu_B", ct.POINTER(ct.c_int32)),
        ("range_violations", ct.c_int64),
        ("M", ct.c_int),
        ("N", ct.c_int),
        ("K", ct.c_int),
        ("s", ct.c_int),
    ]


class OzakiMetrics(ct.Structure):
    _fields_ = [
        ("err_elem", ct.c_double),
        ("err_norm", ct.c_double),
        ("max_abs_err", ct.c_double),
        ("zero_denom_count", ct.c_uint64),
        ("zero_denom_max_abs_err", ct.c_double),
        ("max_ulp_diff", ct.c_uint64),
        ("total_elements", ct.c_uint64),
    ]


class KBlockReport(ct.Structure):
    _fields_ = [
        ("k_req", ct.c_int),
        ("unblocked_overflow", ct.c_int),
        ("blocked_exact", ct.c_int),
        ("unblocked_val", ct.c_int32),
        ("blocked_res", ct.c_uint8),
        ("exact_res", ct.c_uint8),
    ]


@cache
def lib():
    library = ct.CDLL(str(abi._build_dir() / "libmetal_ozaki_oracle.dylib"))
    abi._bind_cpu_blas_symbols(library)
    ptr, i, d = ct.POINTER, ct.c_int, ct.c_double
    dp, u16, trace = ptr(d), ptr(ct.c_uint16), ptr(OzakiTrace)
    dims = [i, i, i]
    _bind(library, "ozaki_has_mpfr", i)
    _bind(library, "ozaki_init_moduli_table", i, i, ptr(ModuliTable))
    _bind(library, "ozaki_init_custom_moduli_table", i, i, u16, ptr(ModuliTable))
    _bind(library, "ozaki_dgemm_mpfr", i, *dims, dp, dp, dp, i)
    _bind(library, "ozaki_dgemm_ref", i, *dims, dp, dp, dp, i, i, i, i, i, trace)
    _bind(library, "ozaki_dgemm_custom_moduli", i, *dims, dp, dp, dp, ptr(ModuliTable), i, i, i, i, i, trace)
    _bind(library, "ozaki_trace_alloc", trace, *dims, i)
    _bind(library, "ozaki_trace_free", None, trace)
    _bind(library, "ozaki_int8_gemm_kblock_test", i, i, ct.c_uint16, i, ct.c_int8, ct.c_int8, ptr(KBlockReport))
    _bind(library, "ozaki_compute_metrics", None, *dims, dp, dp, dp, dp, ptr(OzakiMetrics))
    _bind(library, "ozaki_generate_matrix", None, *dims, d, ct.c_uint64, dp)
    _bind(library, "ozaki_generate_cancel_pair", None, *dims, d, ct.c_uint64, dp, dp)
    _bind(library, "ozaki_f64_to_u32pair", U32Pair, d)
    _bind(library, "ozaki_u32pair_to_f64", d, U32Pair)
    _bind(library, "ozaki_decompose_alpha", i, d, ptr(AlphaDecomp))
    _bind(library, "ozaki_limbs_mul_alpha_to_f64_rne", U32Pair, i, u16, i, i, ptr(AlphaDecomp))
    _bind(library, "ozaki_soft_f64_mul", U32Pair, U32Pair, U32Pair)
    _bind(library, "ozaki_soft_f64_add", U32Pair, U32Pair, U32Pair)
    for name, scalar, options in (
        ("ozaki_dgemm_blas_ref", d, [i, i, i, i, i]),
        ("ozaki_zgemm_ref", Complex64, [i, i, i, i]),
        ("ozaki_zgemm_mpfr", Complex64, [i]),
    ):
        matrix = [ptr(scalar), i]
        _bind(library, name, i, i, i, i, *dims, scalar, *matrix, *matrix, scalar, *matrix, *options)
    return library


def _as_contiguous_real_f64_2d(raw, name):
    arr = v._as_numeric_array(raw, name, real=True)
    if arr.ndim != 2 or max(arr.shape) >= 2**31:
        raise ValueError(f"{name} must be a 2D matrix with int32 dimensions")
    return np.require(arr, dtype=np.float64, requirements=("C", "ALIGNED"))


def dgemm_mpfr(A: np.ndarray, B: np.ndarray, prec_bits: int = 512) -> np.ndarray:
    a = _as_contiguous_real_f64_2d(A, "A")
    b = _as_contiguous_real_f64_2d(B, "B")
    M, K = a.shape
    K2, N = b.shape
    if K != K2 or M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Incompatible dgemm_mpfr shapes: A={a.shape}, B={b.shape}")
    if max(M, N, K) >= 2**31:
        raise ValueError("dgemm_mpfr dimensions must fit in int32")
    prec_i = bounded_int(prec_bits, "prec_bits", 0)
    if prec_i != 0 and prec_i < 53:
        raise ValueError(f"prec_bits must be 0 (auto) or >= 53, got {prec_i}")
    c = np.zeros((M, N), dtype=np.float64)
    rc = lib().ozaki_dgemm_mpfr(
        M, N, K,
        _data(a),
        _data(b),
        _data(c),
        prec_i,
    )
    if rc != 0:
        raise RuntimeError(f"ozaki_dgemm_mpfr failed (rc={rc}, has_mpfr={lib().ozaki_has_mpfr()})")
    return c


def dgemm_ref(
    A: np.ndarray,
    B: np.ndarray,
    s: int = 16,
    scale_mode: int = OZAKI_SCALE_FAST,
    crt_mode: int = OZAKI_CRT_EXACT_INT,
    enc_mode: int = OZAKI_ENCODE_U32_BITOPS,
    k_block_size: int = 65536,
    return_trace: bool = False,
):
    a = _as_contiguous_real_f64_2d(A, "A")
    b = _as_contiguous_real_f64_2d(B, "B")
    M, K = a.shape
    K2, N = b.shape
    if K != K2 or M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Incompatible dgemm_ref shapes: A={a.shape}, B={b.shape}")
    if max(M, N, K) >= 2**31:
        raise ValueError("dgemm_ref dimensions must fit in int32")
    s_i = bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    scale_i = bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = bounded_int(crt_mode, "crt_mode", 0, 1)
    enc_i = bounded_int(enc_mode, "enc_mode", 0, 1)
    kb_i = bounded_int(k_block_size, "k_block_size", 0)
    if not isinstance(return_trace, bool):
        raise TypeError(f"return_trace must be bool, got {type(return_trace).__name__}")
    c = np.zeros((M, N), dtype=np.float64)

    tr_ptr = lib().ozaki_trace_alloc(M, N, K, s_i) if return_trace else None
    if return_trace and not tr_ptr:
        raise MemoryError(f"ozaki_trace_alloc failed for shape ({M}, {N}, {K}, s={s_i})")
    try:
        rc = lib().ozaki_dgemm_ref(
            M, N, K,
            _data(a),
            _data(b),
            _data(c),
            s_i, scale_i, crt_i, enc_i, kb_i, tr_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"ozaki_dgemm_ref failed (rc={rc})")
        if not return_trace:
            return c
        tr = tr_ptr.contents
        info = {
            "range_violations": int(tr.range_violations),
            "Z_exact_overflow": int(tr.Z_exact_overflow),
            "mu_A": np.ctypeslib.as_array(tr.mu_A, shape=(M,)).copy(),
            "nu_B": np.ctypeslib.as_array(tr.nu_B, shape=(N,)).copy(),
            "C_layer2": np.ctypeslib.as_array(tr.C_layer2, shape=(M, N)).copy(),
            "C_rem": np.ctypeslib.as_array(tr.C_rem, shape=(s_i, M, N)).copy(),
        }
        return c, info
    finally:
        if tr_ptr:
            lib().ozaki_trace_free(tr_ptr)


def compute_metrics(A: np.ndarray, B: np.ndarray, C_hat: np.ndarray, C_ref: np.ndarray) -> dict:
    a = _as_contiguous_real_f64_2d(A, "A")
    b = _as_contiguous_real_f64_2d(B, "B")
    ch = _as_contiguous_real_f64_2d(C_hat, "C_hat")
    cr = _as_contiguous_real_f64_2d(C_ref, "C_ref")
    M, K = a.shape
    K2, N = b.shape
    if K != K2 or ch.shape != (M, N) or cr.shape != (M, N) or M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Incompatible compute_metrics shapes: A={a.shape}, B={b.shape}, C_hat={ch.shape}, C_ref={cr.shape}")
    if max(M, N, K) >= 2**31:
        raise ValueError("compute_metrics dimensions must fit in int32")
    out = OzakiMetrics()
    lib().ozaki_compute_metrics(
        M, N, K,
        _data(a),
        _data(b),
        _data(ch),
        _data(cr),
        ct.byref(out),
    )
    return {
        "err_elem": float(out.err_elem),
        "err_norm": float(out.err_norm),
        "max_abs_err": float(out.max_abs_err),
        "zero_denom_count": int(out.zero_denom_count),
        "zero_denom_max_abs_err": float(out.zero_denom_max_abs_err),
        "max_ulp_diff": int(out.max_ulp_diff),
        "total_elements": int(out.total_elements),
    }


def generate_matrix(rows: int, cols: int, kind: int, param: float = 0.0, seed: int = 1) -> np.ndarray:
    rows_i = bounded_int(rows, "rows", 1)
    cols_i = bounded_int(cols, "cols", 1)
    kind_i = bounded_int(kind, "kind", 0, 1)
    param_f = _validate_real_scalar(param, "param")
    if not math.isfinite(param_f):
        raise ValueError(f"param must be finite, got {param_f!r}")
    seed_u = bounded_int(seed, "seed", 0, 2**64 - 1)
    out = np.empty((rows_i, cols_i), dtype=np.float64)
    lib().ozaki_generate_matrix(
        rows_i, cols_i, kind_i, param_f, seed_u, _data(out)
    )
    return out


def generate_cancel_pair(M: int, N: int, K: int, cancel_scale: float = 1e-12, seed: int = 1):
    m_i = bounded_int(M, "M", 1)
    n_i = bounded_int(N, "N", 1)
    k_i = bounded_int(K, "K", 1)
    scale_f = _validate_real_scalar(cancel_scale, "cancel_scale")
    if not math.isfinite(scale_f):
        raise ValueError(f"cancel_scale must be finite, got {scale_f!r}")
    seed_u = bounded_int(seed, "seed", 0, 2**64 - 1)
    A = np.empty((m_i, k_i), dtype=np.float64)
    B = np.empty((k_i, n_i), dtype=np.float64)
    lib().ozaki_generate_cancel_pair(
        m_i, n_i, k_i, scale_f, seed_u,
        _data(A),
        _data(B),
    )
    return A, B


def moduli_table(s: int) -> ModuliTable:
    s = bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    tbl = ModuliTable()
    rc = lib().ozaki_init_moduli_table(s, ct.byref(tbl))
    if rc != 0:
        raise RuntimeError(f"ozaki_init_moduli_table failed for s={s}")
    return tbl


def kblock_test(K: int, modulus: int, k_block_size: int = 65536, val_a: int = -128, val_b: int = -128) -> KBlockReport:
    K = bounded_int(K, "K", 1)
    modulus = bounded_int(modulus, "modulus", 2, 256)
    k_block_size = bounded_int(k_block_size, "k_block_size", 1)
    val_a = bounded_int(val_a, "val_a", -128, 127)
    val_b = bounded_int(val_b, "val_b", -128, 127)
    rep = KBlockReport()
    rc = lib().ozaki_int8_gemm_kblock_test(K, modulus, k_block_size, val_a, val_b, ct.byref(rep))
    if rc != 0:
        raise RuntimeError("ozaki_int8_gemm_kblock_test failed")
    return rep


def _f64_to_u32pair(x: float) -> U32Pair:
    bits = struct.unpack("<Q", struct.pack("<d", float(x)))[0]
    return U32Pair(bits & 0xFFFFFFFF, (bits >> 32) & 0xFFFFFFFF)


def _u32pair_to_f64(p: U32Pair) -> float:
    bits = (int(p.hi) << 32) | int(p.lo)
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def decompose_alpha(alpha: float) -> AlphaDecomp:
    """Decompose a finite binary64 alpha via C11 ozaki_decompose_alpha."""
    a_val = _validate_real_scalar(alpha, "alpha")
    fn = lib().ozaki_decompose_alpha
    out = AlphaDecomp()
    rc = fn(a_val, ct.byref(out))
    if rc != 0:
        raise RuntimeError(f"ozaki_decompose_alpha failed (rc={rc}) for alpha={a_val!r}")
    return out


def soft_f64_mul(a: float, b: float) -> float:
    """Multiply two binary64 values via C11 bit-exact integer ozaki_soft_f64_mul."""
    fa = _validate_real_scalar(a, "a")
    fb = _validate_real_scalar(b, "b")
    fn = lib().ozaki_soft_f64_mul
    return _u32pair_to_f64(fn(_f64_to_u32pair(fa), _f64_to_u32pair(fb)))


def soft_f64_add(a: float, b: float) -> float:
    """Add two binary64 values via C11 bit-exact integer ozaki_soft_f64_add."""
    fa = _validate_real_scalar(a, "a")
    fb = _validate_real_scalar(b, "b")
    fn = lib().ozaki_soft_f64_add
    return _u32pair_to_f64(fn(_f64_to_u32pair(fa), _f64_to_u32pair(fb)))


def _blas(name, A, B, alpha, beta, C, trans_a, trans_b, order, options, *, conj_a=False, conj_b=False):
    if name.startswith("ozaki_z"):
        dtype = v._NATIVE_C128
        ta, conj_a = v.parse_complex_trans_conj(trans_a, conj_a, "trans_a", "conj_a")
        tb, conj_b = v.parse_complex_trans_conj(trans_b, conj_b, "trans_b", "conj_b")
        alpha = v.validate_complex_scalar(alpha, "alpha")
        beta = v.validate_complex_scalar(beta, "beta")
    else:
        dtype = v._NATIVE_F64
        ta, tb = v._parse_trans(trans_a, "trans_a"), v._parse_trans(trans_b, "trans_b")
        alpha = v._validate_real_scalar(alpha, "alpha")
        beta = v._validate_real_scalar(beta, "beta")
    order = v._parse_order(order)
    source_a, a, (m, k), ta, lda = v._prepare_input_operand(A, ta, order, "A", dtype=dtype, conj=conj_a)
    source_b, b, (k2, n), tb, ldb = v._prepare_input_operand(B, tb, order, "B", dtype=dtype, conj=conj_b)
    if k != k2:
        raise ValueError(f"Incompatible {name} shapes: op(A)={(m, k)}, op(B)={(k2, n)}")
    c, ldc = v._prepare_output_c(C, m, n, beta, order, dtype=dtype)
    if k and not v.is_zero(alpha):
        v.check_overlap(c, source_a, "A")
        v.check_overlap(c, source_b, "B")
    fn = getattr(lib(), name)
    rc = fn(order, ta, tb, m, n, k, alpha, _data(a), lda, _data(b), ldb, beta, _data(c), ldc, *options)
    if rc:
        raise RuntimeError(f"{name} failed (rc={rc})")
    return c


def dgemm_blas_ref(A, B, *, alpha=1.0, beta=0.0, C=None, trans_a=False, trans_b=False, order="C",
                   s=16, scale_mode=0, crt_mode=OZAKI_CRT_EXACT_INT, enc_mode=1, k_block_size=65536):
    options = (
        bounded_int(s, "s", 1, OZAKI_MAX_MODULI),
        bounded_int(scale_mode, "scale_mode", 0, 1),
        bounded_int(crt_mode, "crt_mode", 0, 1),
        bounded_int(enc_mode, "enc_mode", 0, 1),
        bounded_int(k_block_size, "k_block_size", 0),
    )
    return _blas("ozaki_dgemm_blas_ref", A, B, alpha, beta, C, trans_a, trans_b, order, options)


def zgemm_mpfr(A, B, *, alpha=1, beta=0, C=None, trans_a=False, trans_b=False, conj_a=False,
               conj_b=False, order="C", prec_bits=512):
    bits = bounded_int(prec_bits, "prec_bits", 0)
    if 0 < bits < 53:
        raise ValueError("prec_bits must be 0 (auto) or >= 53")
    return _blas("ozaki_zgemm_mpfr", A, B, alpha, beta, C, trans_a, trans_b, order,
                 [bits], conj_a=conj_a, conj_b=conj_b)


def zgemm_ref(A, B, *, alpha=1, beta=0, C=None, trans_a=False, trans_b=False, conj_a=False,
              conj_b=False, order="C", s=18, scale_mode=0, crt_mode=OZAKI_CRT_LIMB16, k_block_size=65536):
    options = (
        bounded_int(s, "s", 1, abi.OZAKI_Z2M_MAX_MODULI),
        bounded_int(scale_mode, "scale_mode", 0, 1),
        bounded_int(crt_mode, "crt_mode", 0, 1),
        bounded_int(k_block_size, "k_block_size", 0),
    )
    return _blas("ozaki_zgemm_ref", A, B, alpha, beta, C, trans_a, trans_b, order, options,
                 conj_a=conj_a, conj_b=conj_b)
