"""Independent sampled numerical checks shared by acceptance tools."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
import math

import numpy as np

from py_oracle import STANDARD_MODULI, f64_bits, ordered_f64_bits, ozaki_blas_exact_python


def sample_coordinates(m: int, n: int, seed: int, limit: int = 64) -> list[tuple[int, int]]:
    """Return a seeded sample in row-major order, including both corners when possible."""
    if min(m, n, limit) < 0:
        raise ValueError("matrix dimensions and sample limit must be nonnegative")
    count = m * n
    if count <= limit or limit < 2:
        return [divmod(index, n) for index in range(min(count, limit))]
    rng = np.random.default_rng(seed)
    interior = rng.choice(count - 2, limit - 2, replace=False) + 1
    return [divmod(index, n) for index in [0, *sorted(interior.tolist()), count - 1]]


def ulp_distance(x: float, y: float) -> int | None:
    if not (math.isfinite(x) and math.isfinite(y)):
        if math.isinf(x) and math.isinf(y) and x == y:
            return 0
        return None
    return abs(ordered_f64_bits(x) - ordered_f64_bits(y))


def audit_blas_coefficients(
    A: np.ndarray,
    B: np.ndarray,
    C0: np.ndarray,
    C_gpu: np.ndarray,
    *,
    alpha: float,
    beta: float,
    s: int,
    seed: int,
    points: list[tuple[int, int]],
    mu: Mapping[int, int],
    nu: Mapping[int, int],
    abs_dot_cache: dict[tuple[int, int], Fraction],
) -> dict:
    """Compare sampled output with exact quantized and original-input Fraction truth."""
    moduli = STANDARD_MODULI[:s]
    alpha_abs_f = abs(Fraction(float(alpha)))
    beta_abs_f = abs(Fraction(float(beta)))

    quant_mismatches = 0
    quant_max_ulp = 0
    range_violations = 0
    unquant_exact_count = 0
    unquant_max_ulp = 0
    max_err_elem = 0.0
    max_abs_err = 0.0
    zero_denom_count = 0

    for i, j in points:
        a_row = A[i : i + 1, :]
        b_col = B[:, j : j + 1]
        c0_cell = C0[i : i + 1, j : j + 1] if beta != 0.0 else None
        oracle = ozaki_blas_exact_python(
            a_row,
            b_col,
            c0_cell,
            alpha=alpha,
            beta=beta,
            moduli=moduli,
            mu=[mu[i]],
            nu=[nu[j]],
        )
        range_violations += int(oracle["range_violations"])
        actual = float(C_gpu[i, j])
        q_expected = float(oracle["C_quant_staged"][0, 0])
        u_expected = float(oracle["C_unquant_exact"][0, 0])

        q_match = f64_bits(actual) == f64_bits(q_expected)
        if not q_match:
            quant_mismatches += 1
        q_ulp = ulp_distance(actual, q_expected)
        if q_ulp is None:
            quant_max_ulp = max(quant_max_ulp, (1 << 63) - 1)
        else:
            quant_max_ulp = max(quant_max_ulp, q_ulp)

        if f64_bits(actual) == f64_bits(u_expected):
            unquant_exact_count += 1
        u_ulp = ulp_distance(actual, u_expected)
        if u_ulp is None:
            unquant_max_ulp = max(unquant_max_ulp, (1 << 63) - 1)
        else:
            unquant_max_ulp = max(unquant_max_ulp, u_ulp)

        if (i, j) not in abs_dot_cache:
            abs_dot_cache[(i, j)] = sum(
                (abs(Fraction(float(x)) * Fraction(float(y))) for x, y in zip(A[i, :], B[:, j], strict=True)),
                Fraction(0),
            )
        denom = alpha_abs_f * abs_dot_cache[(i, j)]
        if beta != 0.0:
            denom += beta_abs_f * abs(Fraction(float(C0[i, j])))

        if math.isfinite(actual) and math.isfinite(u_expected):
            abs_err_f = abs(Fraction(actual) - Fraction(u_expected))
            abs_err = float(abs_err_f)
            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if denom == 0:
                zero_denom_count += 1
            else:
                rel_val = float(abs_err_f / denom)
                if rel_val > max_err_elem:
                    max_err_elem = rel_val
        else:
            max_abs_err = float("inf")
            max_err_elem = float("inf")

    passed = (quant_mismatches == 0) and (range_violations == 0)
    return {
        "s": int(s),
        "alpha": float(alpha),
        "beta": float(beta),
        "point_count": len(points),
        "seed": int(seed),
        "status": "passed" if passed else "failed",
        "quantized_bit_exact": passed,
        "quantized_mismatch_count": int(quant_mismatches),
        "quantized_max_ulp": int(quant_max_ulp),
        "range_violations": int(range_violations),
        "unquantized_correctly_rounded": int(unquant_exact_count),
        "unquantized_max_ulp": int(unquant_max_ulp),
        "err_elem": max_err_elem if math.isfinite(max_err_elem) else None,
        "max_abs_err": max_abs_err if math.isfinite(max_abs_err) else None,
        "zero_denom_count": int(zero_denom_count),
    }
