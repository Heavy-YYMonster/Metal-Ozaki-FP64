"""Independent pure-Python reference oracle (fractions.Fraction + arbitrary-int CRT)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
import math
import struct
import numpy as np

STANDARD_MODULI = (
    256, 255, 253, 251, 247, 239, 233, 229,
    227, 223, 217, 211, 199, 197, 193, 191,
    181, 179, 173, 167, 163, 157, 151, 149,
)


def f64_to_fraction(x: float) -> Fraction:
    return Fraction(float(x))


def fraction_matmul_f64(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a_arr = _as_2d_f64(A, "A")
    b_arr = _as_2d_f64(B, "B")
    M, K = a_arr.shape
    K2, N = b_arr.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes for A={a_arr.shape}, B={b_arr.shape}")
    af = [[Fraction(float(a_arr[i, k])) for k in range(K)] for i in range(M)]
    bf = [[Fraction(float(b_arr[k, j])) for j in range(N)] for k in range(K)]
    out = np.zeros((M, N), dtype=np.float64)
    for i in range(M):
        for j in range(N):
            acc = Fraction(0)
            for k in range(K):
                acc += af[i][k] * bf[k][j]
            out[i, j] = float(acc)
    return out


def matmul_ground_truth(
    mpfr_matmul: Callable[..., np.ndarray] | None,
    no_mpfr_policy: str = "fraction",
) -> tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], str]:
    """Select an independent reference and the label written to acceptance reports."""
    if mpfr_matmul is not None:
        return partial(mpfr_matmul, prec_bits=512), "MPFR (>=512-bit dynamic)"
    if no_mpfr_policy == "error":
        raise RuntimeError(
            "MPFR is unavailable in the test oracle, refusing to fall back to FP64 (A @ B). "
            "Rebuild the test oracle with MPFR/GMP or select Fraction."
        )
    return fraction_matmul_f64, "Python Fraction (exact)"


def center_mod(val: int, m: int) -> int:
    r = val % m
    if r >= (m + 1) // 2:
        r -= m
    return r


def trunc_scaled_int(x: float, shift: int) -> int:
    if x == 0.0:
        return 0
    neg = x < 0.0
    ax = -x if neg else x
    mant, exp = math.frexp(ax)
    sig53 = int(math.ldexp(mant, 53))
    total_shift = exp - 53 + shift
    if total_shift <= -53:
        return 0
    mag = (sig53 << total_shift) if total_shift >= 0 else (sig53 >> (-total_shift))
    return -mag if neg else mag


def ozaki_exact_python(
    A: np.ndarray,
    B: np.ndarray,
    moduli: tuple[int, ...],
    mu: list[int],
    nu: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (C_layer2, C_layer3, Z_exact, range_violations) using pure Python ints."""
    a_arr = _as_2d_f64(A, "A")
    b_arr = _as_2d_f64(B, "B")
    M, K = a_arr.shape
    K2, N = b_arr.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes for A={a_arr.shape}, B={b_arr.shape}")
    if len(mu) != M:
        raise ValueError(f"mu length ({len(mu)}) must equal M ({M})")
    if len(nu) != N:
        raise ValueError(f"nu length ({len(nu)}) must equal N ({N})")
    A = a_arr
    B = b_arr
    s = len(moduli)
    M_prod = 1
    for m in moduli:
        M_prod *= m

    Mi_yi = []
    for m in moduli:
        Mi = M_prod // m
        yi = pow(Mi, -1, m)
        Mi_yi.append(Mi * yi)

    A_int = [[trunc_scaled_int(float(A[i, k]), mu[i]) for k in range(K)] for i in range(M)]
    B_int = [[trunc_scaled_int(float(B[k, j]), nu[j]) for k in range(K)] for j in range(N)]

    C_l2 = np.zeros((M, N), dtype=np.float64)
    C_l3 = np.zeros((M, N), dtype=np.float64)
    Z_mat = np.zeros((M, N), dtype=object)
    violations = 0

    for i in range(M):
        for j in range(N):
            z = sum(A_int[i][k] * B_int[j][k] for k in range(K))
            abs_z = sum(abs(A_int[i][k]) * abs(B_int[j][k]) for k in range(K))
            if 2 * abs_z >= M_prod:
                violations += 1
            Z_mat[i, j] = z
            scale = Fraction(1, 1) * (Fraction(2) ** (-(mu[i] + nu[j])))
            C_l2[i, j] = float(Fraction(z) * scale)

            y = 0
            for t, m in enumerate(moduli):
                r = (sum(center_mod(A_int[i][k], m) * center_mod(B_int[j][k], m) for k in range(K))) % m
                y += r * Mi_yi[t]
            x_rec = y % M_prod
            if x_rec > M_prod // 2:
                x_rec -= M_prod
            C_l3[i, j] = float(Fraction(x_rec) * scale)

    return C_l2, C_l3, Z_mat, violations


def f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def ordered_f64_bits(value: float) -> int:
    """Return a monotone IEEE-754 bit index with both signed zeros at the same index."""
    bits = f64_bits(value)
    sign = 1 << 63
    return sign - (bits & (sign - 1)) if bits & sign else sign + bits


def _pow2_fraction(exp: int) -> Fraction:
    if exp >= 0:
        return Fraction(1 << exp, 1)
    return Fraction(1, 1 << (-exp))


def _validate_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _validate_finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f!r}")
    return f


def _validate_int_list(values, name: str, expected_len: int | None = None, min_val: int | None = None) -> list[int]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of integers")
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} ndarray must be 1D integer, got shape={values.shape}, dtype={values.dtype}")
        raw = values.tolist()
    else:
        try:
            raw = list(values)
        except TypeError as exc:
            raise TypeError(f"{name} must be a sequence of integers") from exc
    if expected_len is not None and len(raw) != expected_len:
        raise ValueError(f"{name} length ({len(raw)}) must equal {expected_len}")
    out: list[int] = []
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise TypeError(f"{name} entries must be integers, got {type(item).__name__}")
        iv = int(item)
        if min_val is not None and iv < min_val:
            raise ValueError(f"{name} entry {iv} must be >= {min_val}")
        out.append(iv)
    return out


def _contains_bool_in_sequence(obj) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == object:
            return any(_contains_bool_in_sequence(item) for item in obj.flat)
        return False
    if isinstance(obj, memoryview):
        return obj.format == "?"
    if isinstance(obj, (str, bytes, bytearray, range)):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool_in_sequence(item) for item in obj)
    return False


def _is_real_numeric_dtype(dtype: np.dtype) -> bool:
    return dtype.kind in ("i", "u", "f")


def _as_2d_f64(arr, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        if _contains_bool_in_sequence(arr):
            raise TypeError(f"{name} must contain real numeric values, not bool")
    a = np.asarray(arr)
    if not _is_real_numeric_dtype(a.dtype):
        raise TypeError(f"{name} must have real numeric dtype, got {a.dtype}")
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {a.shape}")
    return a


def _require_all_finite(arr: np.ndarray, name: str) -> None:
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")


def exact_f64_rne(frac: Fraction, underflow_sign: int = 0) -> float:
    """Convert an exact Fraction to IEEE-754 binary64 with strict RNE.

    - Returns +-inf on OverflowError (past the binary64 overflow threshold).
    - Preserves -0.0 when a nonzero negative Fraction underflows to zero.
    - Returns +0.0 when frac == 0 by default (underflow_sign >= 0), or -0.0 if
      underflow_sign < 0 is explicitly requested.
    """
    if isinstance(underflow_sign, (bool, np.bool_)) or not isinstance(underflow_sign, (int, np.integer)):
        raise TypeError(f"underflow_sign must be an integer, got {type(underflow_sign).__name__}")
    usign = int(underflow_sign)

    if isinstance(frac, (bool, np.bool_)):
        raise TypeError("frac must be a Fraction, not bool")
    if not isinstance(frac, Fraction):
        if isinstance(frac, (int, np.integer)):
            frac = Fraction(int(frac))
        else:
            raise TypeError(f"frac must be a Fraction, got {type(frac).__name__}")

    if frac == 0:
        return -0.0 if usign < 0 else 0.0

    try:
        val = float(frac)
    except OverflowError:
        return -math.inf if frac < 0 else math.inf

    if val == 0.0:
        return -0.0 if frac < 0 else 0.0
    return val


def _validate_any_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def exact_f64_mul(a: float, b: float) -> float:
    """Independent IEEE-754 binary64 RNE multiplication using exact Fraction."""
    fa = _validate_any_real(a, "a")
    fb = _validate_any_real(b, "b")
    sign_a = 1 if math.copysign(1.0, fa) < 0.0 else 0
    sign_b = 1 if math.copysign(1.0, fb) < 0.0 else 0
    res_sign = sign_a ^ sign_b

    if math.isnan(fa) or math.isnan(fb):
        return math.nan
    if (math.isinf(fa) and fb == 0.0) or (math.isinf(fb) and fa == 0.0):
        return math.nan
    if math.isinf(fa) or math.isinf(fb):
        return -math.inf if res_sign else math.inf
    if fa == 0.0 or fb == 0.0:
        return -0.0 if res_sign else 0.0
    return exact_f64_rne(Fraction(fa) * Fraction(fb))


def exact_f64_add(a: float, b: float) -> float:
    """Independent IEEE-754 binary64 RNE addition using exact Fraction."""
    fa = _validate_any_real(a, "a")
    fb = _validate_any_real(b, "b")
    sign_a = 1 if math.copysign(1.0, fa) < 0.0 else 0
    sign_b = 1 if math.copysign(1.0, fb) < 0.0 else 0

    if math.isnan(fa) or math.isnan(fb):
        return math.nan
    if math.isinf(fa) and math.isinf(fb):
        if sign_a != sign_b:
            return math.nan
        return fa
    if math.isinf(fa):
        return fa
    if math.isinf(fb):
        return fb
    if fa == 0.0 and fb == 0.0:
        return -0.0 if (sign_a and sign_b) else 0.0
    if fa == 0.0:
        return fb
    if fb == 0.0:
        return fa
    total = Fraction(fa) + Fraction(fb)
    if total == 0:
        return 0.0
    return exact_f64_rne(total)


def fraction_blas_f64(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None,
    alpha: float,
    beta: float,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
) -> np.ndarray:
    """Exact unquantized BLAS ground truth: RNE(alpha * (op(A) @ op(B)) + beta * C0)."""
    ta = _validate_bool(trans_a, "trans_a")
    tb = _validate_bool(trans_b, "trans_b")
    a_val = _validate_finite_real(alpha, "alpha")
    b_val = _validate_finite_real(beta, "beta")

    a_arr = _as_2d_f64(A, "A")
    b_arr = _as_2d_f64(B, "B")
    op_a = a_arr.T if ta else a_arr
    op_b = b_arr.T if tb else b_arr
    M, K = op_a.shape
    K2, N = op_b.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes for op(A)={op_a.shape}, op(B)={op_b.shape}")

    c0_arr: np.ndarray | None = None
    if C0 is not None:
        c0_arr = _as_2d_f64(C0, "C0")
        if c0_arr.shape != (M, N):
            raise ValueError(f"C0 must have shape {(M, N)}, got {c0_arr.shape}")

    out = np.zeros((M, N), dtype=np.float64)
    if M == 0 or N == 0:
        return out

    if b_val != 0.0 and c0_arr is None:
        raise ValueError("C0 must be provided when beta != 0.0")

    if a_val == 0.0 or K == 0:
        if b_val == 0.0:
            return out
        if c0_arr is None:
            raise ValueError("C0 must be provided when beta != 0.0")
        _require_all_finite(c0_arr, "C0")
        for i in range(M):
            for j in range(N):
                out[i, j] = exact_f64_mul(b_val, float(c0_arr[i, j]))
        return out

    _require_all_finite(op_a, "A")
    _require_all_finite(op_b, "B")
    if b_val != 0.0:
        if c0_arr is None:
            raise ValueError("C0 must be provided when beta != 0.0")
        _require_all_finite(c0_arr, "C0")

    alpha_f = Fraction(a_val)
    beta_f = Fraction(b_val)
    af = [[Fraction(float(op_a[i, k])) for k in range(K)] for i in range(M)]
    bf = [[Fraction(float(op_b[k, j])) for j in range(N)] for k in range(K)]

    for i in range(M):
        for j in range(N):
            dot = Fraction(0)
            for k in range(K):
                dot += af[i][k] * bf[k][j]
            total = alpha_f * dot
            if b_val != 0.0 and c0_arr is not None:
                total += beta_f * Fraction(float(c0_arr[i, j]))
            out[i, j] = exact_f64_rne(total)
    return out


def ozaki_blas_exact_python(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None,
    alpha: float,
    beta: float,
    moduli: tuple[int, ...] | list[int],
    mu: list[int] | np.ndarray,
    nu: list[int] | np.ndarray,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
) -> dict:
    """Independent pure-Python Ozaki-II BLAS oracle using exact Fraction and Python ints.

    Returns a dict with:
      - C_quant_staged: exact staged BLAS contract P = RNE(alpha * Q),
        D = RNE(beta * C0) (skipped when beta == 0), RNE(P + D).
      - C_quant_fused: exact single-rounded RNE(alpha * Q + beta * C0).
      - C_unquant_exact: exact unquantized RNE(alpha * (op(A) @ op(B)) + beta * C0).
      - P_single_round: single-rounded P = RNE(alpha * Q).
      - P_double_round: double-rounded RNE(alpha * RNE(Q)).
      - Z_mat: object array of exact Python integer scaled dot products.
      - range_violations: count of entries with 2 * sum(|a_ik| * |b_kj|) >= M_prod.
    """
    ta = _validate_bool(trans_a, "trans_a")
    tb = _validate_bool(trans_b, "trans_b")
    a_val = _validate_finite_real(alpha, "alpha")
    b_val = _validate_finite_real(beta, "beta")

    a_arr = _as_2d_f64(A, "A")
    b_arr = _as_2d_f64(B, "B")
    op_a = a_arr.T if ta else a_arr
    op_b = b_arr.T if tb else b_arr
    M, K = op_a.shape
    K2, N = op_b.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes for op(A)={op_a.shape}, op(B)={op_b.shape}")

    c0_arr: np.ndarray | None = None
    if C0 is not None:
        c0_arr = _as_2d_f64(C0, "C0")
        if c0_arr.shape != (M, N):
            raise ValueError(f"C0 must have shape {(M, N)}, got {c0_arr.shape}")

    c_staged = np.zeros((M, N), dtype=np.float64)
    c_fused = np.zeros((M, N), dtype=np.float64)
    p_single_mat = np.zeros((M, N), dtype=np.float64)
    p_double_mat = np.zeros((M, N), dtype=np.float64)
    z_mat = np.empty((M, N), dtype=object)
    for i in range(M):
        for j in range(N):
            z_mat[i, j] = 0

    if M == 0 or N == 0:
        return {
            "C_quant_staged": c_staged,
            "C_quant_fused": c_fused,
            "C_unquant_exact": np.zeros((M, N), dtype=np.float64),
            "P_single_round": p_single_mat,
            "P_double_round": p_double_mat,
            "Z_mat": z_mat,
            "range_violations": 0,
        }

    if b_val != 0.0 and c0_arr is None:
        raise ValueError("C0 must be provided when beta != 0.0")

    if a_val == 0.0 or K == 0:
        c_unquant = fraction_blas_f64(a_arr, b_arr, c0_arr, a_val, b_val, trans_a=ta, trans_b=tb)
        return {
            "C_quant_staged": c_unquant.copy(),
            "C_quant_fused": c_unquant.copy(),
            "C_unquant_exact": c_unquant,
            "P_single_round": p_single_mat,
            "P_double_round": p_double_mat,
            "Z_mat": z_mat,
            "range_violations": 0,
        }

    mod_list = _validate_int_list(moduli, "moduli", min_val=2)
    if len(mod_list) == 0:
        raise ValueError("moduli must be non-empty")
    mu_list = _validate_int_list(mu, "mu", expected_len=M)
    nu_list = _validate_int_list(nu, "nu", expected_len=N)

    c_unquant = fraction_blas_f64(a_arr, b_arr, c0_arr, a_val, b_val, trans_a=ta, trans_b=tb)

    M_prod = 1
    for m in mod_list:
        M_prod *= m

    Mi_yi: list[int] = []
    for m in mod_list:
        Mi = M_prod // m
        try:
            yi = pow(Mi, -1, m)
        except ValueError as exc:
            raise ValueError(f"moduli must be pairwise coprime, failed at modulus {m}") from exc
        Mi_yi.append(Mi * yi)

    A_int = [[trunc_scaled_int(float(op_a[i, k]), mu_list[i]) for k in range(K)] for i in range(M)]
    B_int = [[trunc_scaled_int(float(op_b[k, j]), nu_list[j]) for k in range(K)] for j in range(N)]

    alpha_f = Fraction(a_val)
    beta_f = Fraction(b_val)
    violations = 0

    for i in range(M):
        for j in range(N):
            z = sum(A_int[i][k] * B_int[j][k] for k in range(K))
            abs_z = sum(abs(A_int[i][k]) * abs(B_int[j][k]) for k in range(K))
            if 2 * abs_z >= M_prod:
                violations += 1
            z_mat[i, j] = z

            y = 0
            for t, m in enumerate(mod_list):
                r = sum(center_mod(A_int[i][k], m) * center_mod(B_int[j][k], m) for k in range(K)) % m
                y += r * Mi_yi[t]
            x_rec = y % M_prod
            if x_rec > M_prod // 2:
                x_rec -= M_prod

            if x_rec == 0:
                q_frac = Fraction(0)
                p_single = 0.0
                p_double = 0.0
            else:
                scale = _pow2_fraction(-(mu_list[i] + nu_list[j]))
                q_frac = Fraction(x_rec) * scale
                p_single = exact_f64_rne(alpha_f * q_frac)
                q_f64 = exact_f64_rne(q_frac)
                p_double = exact_f64_mul(a_val, q_f64)

            p_single_mat[i, j] = p_single
            p_double_mat[i, j] = p_double

            if b_val == 0.0 or c0_arr is None:
                c_staged[i, j] = p_single
                c_fused[i, j] = p_single
            else:
                c0_val = float(c0_arr[i, j])
                d_val = exact_f64_mul(b_val, c0_val)
                c_staged[i, j] = exact_f64_add(p_single, d_val)
                c_fused[i, j] = exact_f64_rne(alpha_f * q_frac + beta_f * Fraction(c0_val))

    return {
        "C_quant_staged": c_staged,
        "C_quant_fused": c_fused,
        "C_unquant_exact": c_unquant,
        "P_single_round": p_single_mat,
        "P_double_round": p_double_mat,
        "Z_mat": z_mat,
        "range_violations": violations,
    }


Z2M_MODULI = (
    241, 233, 229, 221, 205, 197, 193, 181,
    173, 157, 149, 137, 113, 109, 101, 97,
    89, 73, 61, 53, 37, 29,
)


def _is_complex_or_real_numeric_dtype(dtype: np.dtype) -> bool:
    return dtype.kind in ("i", "u", "f", "c")


def _as_2d_c128(arr, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        if _contains_bool_in_sequence(arr):
            raise TypeError(f"{name} must contain real or complex numeric values, not bool")
    a = np.asarray(arr)
    if not _is_complex_or_real_numeric_dtype(a.dtype):
        raise TypeError(f"{name} must have real or complex numeric dtype, got {a.dtype}")
    a = np.asarray(a, dtype=np.complex128)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {a.shape}")
    return a


def _validate_finite_complex(value, name: str) -> tuple[float, float]:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real or complex number, got {type(value).__name__}")
    if isinstance(value, (int, float, np.integer, np.floating)):
        re, im = float(value), 0.0
    elif isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        re, im = float(c.real), float(c.imag)
    else:
        raise TypeError(f"{name} must be a real or complex number, got {type(value).__name__}")
    if not (math.isfinite(re) and math.isfinite(im)):
        raise ValueError(f"{name} must be finite, got ({re!r}, {im!r})")
    return re, im


def _normalize_zgemm_trans(value, name: str) -> str:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be 'N'/'T'/'C' or 111/112/113, not bool")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv == 111:
            return "N"
        if iv == 112:
            return "T"
        if iv == 113:
            return "C"
        raise ValueError(f"{name} integer code must be 111, 112, or 113, got {iv}")
    if isinstance(value, str):
        s = value.strip().upper()
        if s in ("N", "NO_TRANS", "NOTRANS"):
            return "N"
        if s in ("T", "TRANS"):
            return "T"
        if s in ("C", "H", "CONJ_TRANS", "CONJTRANS"):
            return "C"
        raise ValueError(f"{name} string must be 'N', 'T', or 'C', got {value!r}")
    raise TypeError(f"{name} must be 'N'/'T'/'C' or 111/112/113, got {type(value).__name__}")


def _apply_complex_op(arr: np.ndarray, trans: str) -> np.ndarray:
    if trans == "N":
        return arr
    if trans == "T":
        return arr.T
    return np.conj(arr.T)


def _require_all_finite_complex(arr: np.ndarray, name: str) -> None:
    if arr.size > 0 and not (np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag))):
        raise ValueError(f"{name} contains non-finite values")


def _exact_complex_beta_mul_staged(
    beta_re: float, beta_im: float, c0_re: float, c0_im: float
) -> tuple[float, float]:
    if beta_im == 0.0:
        if beta_re == 1.0:
            return c0_re, c0_im
        if beta_re == -1.0:
            return -c0_re, -c0_im
        return exact_f64_mul(beta_re, c0_re), exact_f64_mul(beta_re, c0_im)
    d_re = exact_f64_add(
        exact_f64_mul(beta_re, c0_re),
        -exact_f64_mul(beta_im, c0_im),
    )
    d_im = exact_f64_add(
        exact_f64_mul(beta_re, c0_im),
        exact_f64_mul(beta_im, c0_re),
    )
    return d_re, d_im


def _find_z2m_root(m: int) -> int:
    if m < 5 or (m % 2) == 0:
        raise ValueError(f"2M modulus must be an odd integer >= 5, got {m}")
    for r in range(1, m):
        if (r * r + 1) % m == 0:
            return r
    raise ValueError(f"Modulus {m} has no square root of -1 (requires prime factors === 1 mod 4)")


def fraction_zgemm_c128(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None = None,
    alpha: complex | float = 1.0 + 0.0j,
    beta: complex | float = 0.0 + 0.0j,
    *,
    trans_a: str | int = "N",
    trans_b: str | int = "N",
) -> np.ndarray:
    """Exact unquantized complex BLAS ground truth via Python fractions.Fraction.

    Computes RNE(alpha * (op(A) @ op(B)) + beta * C0) independently on Re and Im.
    When beta == 0, C0 is never read.
    """
    ta = _normalize_zgemm_trans(trans_a, "trans_a")
    tb = _normalize_zgemm_trans(trans_b, "trans_b")
    ar_val, ai_val = _validate_finite_complex(alpha, "alpha")
    br_val, bi_val = _validate_finite_complex(beta, "beta")

    a_arr = _as_2d_c128(A, "A")
    b_arr = _as_2d_c128(B, "B")
    op_a = _apply_complex_op(a_arr, ta)
    op_b = _apply_complex_op(b_arr, tb)
    M, K = op_a.shape
    K2, N = op_b.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes for op(A)={op_a.shape}, op(B)={op_b.shape}")

    c0_arr: np.ndarray | None = None
    if C0 is not None:
        c0_arr = _as_2d_c128(C0, "C0")
        if c0_arr.shape != (M, N):
            raise ValueError(f"C0 must have shape {(M, N)}, got {c0_arr.shape}")

    out = np.zeros((M, N), dtype=np.complex128)
    if M == 0 or N == 0:
        return out

    alpha_zero = (ar_val == 0.0 and ai_val == 0.0)
    beta_zero = (br_val == 0.0 and bi_val == 0.0)
    if not beta_zero and c0_arr is None:
        raise ValueError("C0 must be provided when beta != 0")

    if alpha_zero or K == 0:
        if beta_zero or c0_arr is None:
            return out
        _require_all_finite_complex(c0_arr, "C0")
        br_f = Fraction(br_val)
        bi_f = Fraction(bi_val)
        for i in range(M):
            for j in range(N):
                cr_f = Fraction(float(c0_arr[i, j].real))
                ci_f = Fraction(float(c0_arr[i, j].imag))
                out[i, j] = complex(
                    exact_f64_rne(br_f * cr_f - bi_f * ci_f),
                    exact_f64_rne(br_f * ci_f + bi_f * cr_f),
                )
        return out

    _require_all_finite_complex(op_a, "A")
    _require_all_finite_complex(op_b, "B")
    if not beta_zero and c0_arr is not None:
        _require_all_finite_complex(c0_arr, "C0")

    ar_f = Fraction(ar_val)
    ai_f = Fraction(ai_val)
    br_f = Fraction(br_val)
    bi_f = Fraction(bi_val)

    af_r = [[Fraction(float(op_a[i, k].real)) for k in range(K)] for i in range(M)]
    af_i = [[Fraction(float(op_a[i, k].imag)) for k in range(K)] for i in range(M)]
    bf_r = [[Fraction(float(op_b[k, j].real)) for j in range(N)] for k in range(K)]
    bf_i = [[Fraction(float(op_b[k, j].imag)) for j in range(N)] for k in range(K)]

    for i in range(M):
        for j in range(N):
            dot_r = Fraction(0)
            dot_i = Fraction(0)
            for k in range(K):
                dot_r += af_r[i][k] * bf_r[k][j] - af_i[i][k] * bf_i[k][j]
                dot_i += af_r[i][k] * bf_i[k][j] + af_i[i][k] * bf_r[k][j]
            tot_r = ar_f * dot_r - ai_f * dot_i
            tot_i = ar_f * dot_i + ai_f * dot_r
            if not beta_zero and c0_arr is not None:
                c0_r = Fraction(float(c0_arr[i, j].real))
                c0_i = Fraction(float(c0_arr[i, j].imag))
                tot_r += br_f * c0_r - bi_f * c0_i
                tot_i += br_f * c0_i + bi_f * c0_r
            out[i, j] = complex(exact_f64_rne(tot_r), exact_f64_rne(tot_i))
    return out


def ozaki_zgemm_exact_python(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray | None = None,
    alpha: complex | float = 1.0 + 0.0j,
    beta: complex | float = 0.0 + 0.0j,
    *,
    trans_a: str | int = "N",
    trans_b: str | int = "N",
    moduli: tuple[int, ...] | list[int] | None = None,
    mu: list[int] | np.ndarray | None = None,
    nu: list[int] | np.ndarray | None = None,
) -> dict:
    """Independent pure-Python ZGEMM oracle using exact fractions.Fraction.

    Always computes exact unquantized `C_unquant_exact` = RNE(alpha * op(A) @ op(B) + beta * C0).
    With `moduli`, `mu` and `nu`, the oracle uses Caday's Gaussian-CRT 2M
    ring isomorphism (arXiv:2609.05419). Uchino et al. (arXiv:2512.08321)
    describe the earlier complex CRT 3M approach. The result includes
      - C_unquant_exact: exact unquantized complex128 ground truth
      - C_quant_staged: exact staged complex epilogue matching C11/Metal 2M
      - C_quant_fused: exact single-rounded quantized RNE(alpha * Q + beta * C0)
      - Z_re, Z_im: object arrays of exact scaled integer Re/Im dot products
      - range_violations: count of entries where 2 * sum(|a_r||b_r| + |a_i||b_i|) >= M_prod
        or 2 * sum(|a_r||b_i| + |a_i||b_r|) >= M_prod
    """
    ta = _normalize_zgemm_trans(trans_a, "trans_a")
    tb = _normalize_zgemm_trans(trans_b, "trans_b")
    ar_val, ai_val = _validate_finite_complex(alpha, "alpha")
    br_val, bi_val = _validate_finite_complex(beta, "beta")

    a_arr = _as_2d_c128(A, "A")
    b_arr = _as_2d_c128(B, "B")
    op_a = _apply_complex_op(a_arr, ta)
    op_b = _apply_complex_op(b_arr, tb)
    M, K = op_a.shape
    K2, N = op_b.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes for op(A)={op_a.shape}, op(B)={op_b.shape}")

    c0_arr: np.ndarray | None = None
    if C0 is not None:
        c0_arr = _as_2d_c128(C0, "C0")
        if c0_arr.shape != (M, N):
            raise ValueError(f"C0 must have shape {(M, N)}, got {c0_arr.shape}")

    c_unquant = fraction_zgemm_c128(
        a_arr, b_arr, c0_arr, complex(ar_val, ai_val), complex(br_val, bi_val),
        trans_a=ta, trans_b=tb,
    )

    alpha_zero = (ar_val == 0.0 and ai_val == 0.0)
    beta_zero = (br_val == 0.0 and bi_val == 0.0)

    if moduli is None:
        if mu is not None or nu is not None:
            raise ValueError("moduli must be provided when mu or nu is specified")
        return {
            "C_unquant_exact": c_unquant,
            "C_quant_staged": c_unquant.copy(),
            "C_quant_fused": c_unquant.copy(),
            "Z_re": None,
            "Z_im": None,
            "range_violations": 0,
        }

    if M == 0 or N == 0 or alpha_zero or K == 0:
        z_re = np.zeros((M, N), dtype=object)
        z_im = np.zeros((M, N), dtype=object)
        c_staged = np.zeros((M, N), dtype=np.complex128)
        if not beta_zero and c0_arr is not None and M > 0 and N > 0:
            for i in range(M):
                for j in range(N):
                    dr, di = _exact_complex_beta_mul_staged(
                        br_val, bi_val, float(c0_arr[i, j].real), float(c0_arr[i, j].imag)
                    )
                    c_staged[i, j] = complex(dr, di)
        return {
            "C_unquant_exact": c_unquant,
            "C_quant_staged": c_staged,
            "C_quant_fused": c_unquant.copy(),
            "Z_re": z_re,
            "Z_im": z_im,
            "range_violations": 0,
        }

    if mu is None or nu is None:
        raise ValueError("mu and nu must both be provided when moduli is specified")

    mod_list = _validate_int_list(moduli, "moduli", min_val=5)
    if len(mod_list) == 0:
        raise ValueError("moduli must be non-empty")
    mu_list = _validate_int_list(mu, "mu", expected_len=M)
    nu_list = _validate_int_list(nu, "nu", expected_len=N)

    M_prod = 1
    roots: list[int] = []
    inv2_list: list[int] = []
    inv2r_list: list[int] = []
    for m in mod_list:
        r = _find_z2m_root(m)
        roots.append(r)
        inv2_list.append(pow(2, -1, m))
        inv2r_list.append(pow(2 * r, -1, m))
        M_prod *= m

    Mi_yi: list[int] = []
    for m in mod_list:
        Mi = M_prod // m
        try:
            yi = pow(Mi, -1, m)
        except ValueError as exc:
            raise ValueError(f"moduli must be pairwise coprime, failed at modulus {m}") from exc
        Mi_yi.append(Mi * yi)

    Ar_int = [[trunc_scaled_int(float(op_a[i, k].real), mu_list[i]) for k in range(K)] for i in range(M)]
    Ai_int = [[trunc_scaled_int(float(op_a[i, k].imag), mu_list[i]) for k in range(K)] for i in range(M)]
    Br_int = [[trunc_scaled_int(float(op_b[k, j].real), nu_list[j]) for k in range(K)] for j in range(N)]
    Bi_int = [[trunc_scaled_int(float(op_b[k, j].imag), nu_list[j]) for k in range(K)] for j in range(N)]

    ar_f = Fraction(ar_val)
    ai_f = Fraction(ai_val)
    br_f = Fraction(br_val)
    bi_f = Fraction(bi_val)
    has_ar = (ar_val != 0.0)
    has_ai = (ai_val != 0.0)

    c_staged = np.zeros((M, N), dtype=np.complex128)
    c_fused = np.zeros((M, N), dtype=np.complex128)
    z_re_mat = np.empty((M, N), dtype=object)
    z_im_mat = np.empty((M, N), dtype=object)
    violations = 0

    for i in range(M):
        for j in range(N):
            zr = sum(Ar_int[i][k] * Br_int[j][k] - Ai_int[i][k] * Bi_int[j][k] for k in range(K))
            zi = sum(Ar_int[i][k] * Bi_int[j][k] + Ai_int[i][k] * Br_int[j][k] for k in range(K))
            abs_r = sum(abs(Ar_int[i][k]) * abs(Br_int[j][k]) + abs(Ai_int[i][k]) * abs(Bi_int[j][k]) for k in range(K))
            abs_i = sum(abs(Ar_int[i][k]) * abs(Bi_int[j][k]) + abs(Ai_int[i][k]) * abs(Br_int[j][k]) for k in range(K))
            if 2 * abs_r >= M_prod or 2 * abs_i >= M_prod:
                violations += 1
            z_re_mat[i, j] = zr
            z_im_mat[i, j] = zi

            yr = 0
            yi = 0
            for t, m in enumerate(mod_list):
                rt = roots[t]
                cp = sum(
                    center_mod(Ar_int[i][k] + rt * Ai_int[i][k], m)
                    * center_mod(Br_int[j][k] + rt * Bi_int[j][k], m)
                    for k in range(K)
                ) % m
                cm = sum(
                    center_mod(Ar_int[i][k] - rt * Ai_int[i][k], m)
                    * center_mod(Br_int[j][k] - rt * Bi_int[j][k], m)
                    for k in range(K)
                ) % m
                cr = (inv2_list[t] * (cp + cm)) % m
                ci = (inv2r_list[t] * (cp - cm)) % m
                yr += cr * Mi_yi[t]
                yi += ci * Mi_yi[t]

            xr = yr % M_prod
            if xr > M_prod // 2:
                xr -= M_prod
            xi = yi % M_prod
            if xi > M_prod // 2:
                xi -= M_prod

            scale = _pow2_fraction(-(mu_list[i] + nu_list[j]))
            qr_f = Fraction(xr) * scale
            qi_f = Fraction(xi) * scale

            if has_ar and not has_ai:
                pr_s = exact_f64_rne(ar_f * qr_f)
                pi_s = exact_f64_rne(ar_f * qi_f)
            elif not has_ar and has_ai:
                pr_s = exact_f64_rne((-ai_f) * qi_f)
                pi_s = exact_f64_rne(ai_f * qr_f)
            else:
                pr_s = exact_f64_add(exact_f64_rne(ar_f * qr_f), exact_f64_rne((-ai_f) * qi_f))
                pi_s = exact_f64_add(exact_f64_rne(ar_f * qi_f), exact_f64_rne(ai_f * qr_f))

            if beta_zero or c0_arr is None:
                c_staged[i, j] = complex(pr_s, pi_s)
                c_fused[i, j] = complex(
                    exact_f64_rne(ar_f * qr_f - ai_f * qi_f),
                    exact_f64_rne(ar_f * qi_f + ai_f * qr_f),
                )
            else:
                c0_r = float(c0_arr[i, j].real)
                c0_i = float(c0_arr[i, j].imag)
                dr_s, di_s = _exact_complex_beta_mul_staged(br_val, bi_val, c0_r, c0_i)
                c_staged[i, j] = complex(exact_f64_add(pr_s, dr_s), exact_f64_add(pi_s, di_s))
                c_fused[i, j] = complex(
                    exact_f64_rne(ar_f * qr_f - ai_f * qi_f + br_f * Fraction(c0_r) - bi_f * Fraction(c0_i)),
                    exact_f64_rne(ar_f * qi_f + ai_f * qr_f + br_f * Fraction(c0_i) + bi_f * Fraction(c0_r)),
                )

    return {
        "C_unquant_exact": c_unquant,
        "C_quant_staged": c_staged,
        "C_quant_fused": c_fused,
        "Z_re": z_re_mat,
        "Z_im": z_im_mat,
        "range_violations": violations,
    }
