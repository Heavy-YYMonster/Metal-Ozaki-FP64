"""Checks for shared benchmark evidence and report publication."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from _atomic_io import write_text_atomic
import acceptance_arrays
import acceptance_numerics
import py_oracle


def test_canonical_layout_hash_preserves_bits():
    canonical = np.array([[1.0, -0.0], [2.0, -3.0]])
    padded = np.zeros((2, 5))
    padded[:, 1:3] = canonical
    expected = hashlib.sha256(canonical.tobytes()).hexdigest()

    for order in ("C", "F"):
        arr = acceptance_arrays.alloc_page_aligned(canonical.shape, order=order)
        np.copyto(arr, canonical)
        assert arr.ctypes.data % acceptance_arrays.page_size() == 0
        assert arr.flags[f"{order}_CONTIGUOUS"]
        assert acceptance_arrays.sha256_canonical_f64(arr) == expected
    assert acceptance_arrays.sha256_canonical_f64(padded[:, 1:3]) == expected

    corrupted = canonical.copy()
    corrupted[0, 1] = 0.0
    assert acceptance_arrays.sha256_canonical_f64(corrupted) != expected
    with pytest.raises(ValueError, match="order must be"):
        acceptance_arrays.alloc_page_aligned(canonical.shape, order="K")


def test_sample_coordinates_respects_small_limits_and_keeps_corners():
    coordinates = acceptance_numerics.sample_coordinates
    assert coordinates(4, 3, seed=17, limit=0) == []
    assert coordinates(4, 3, seed=17, limit=1) == [(0, 0)]
    assert coordinates(4, 3, seed=17, limit=2) == [(0, 0), (3, 2)]
    assert coordinates(4, 0, seed=17, limit=1) == []
    sample = coordinates(4, 3, seed=17, limit=6)
    assert sample == sorted(set(sample))
    assert len(sample) == 6
    assert sample[0] == (0, 0)
    assert sample[-1] == (3, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        coordinates(4, 3, seed=17, limit=-1)


@pytest.mark.parametrize(("alpha", "beta", "s"), [(0.1, 0.0, 14), (-1.0, 1.0, 16)])
def test_coefficient_audit_rejects_corrupted_output(alpha, beta, s):
    a = np.diag([1.0, 2.0, -3.0, 4.0, 0.0, 5.0, 6.0, 7.0])
    b = np.arange(64, dtype=np.float64).reshape(8, 8) - 32.0
    c0 = np.full((8, 8), np.nan) if beta == 0.0 else np.full((8, 8), 2.0)
    # The product a[i,i]*b[i,j] is exact here. Apply alpha once to its rounded value.
    clean = alpha * (a.diagonal()[:, None] * b)
    if beta != 0.0:
        clean += beta * c0
    clean[clean == 0] = 0.0
    points = acceptance_numerics.sample_coordinates(8, 8, seed=17)
    shifts = dict.fromkeys(range(8), 0)
    protocol = {"alpha": alpha, "beta": beta, "s": s, "seed": 17, "points": points}

    shared_result = acceptance_numerics.audit_blas_coefficients(
        a, b, c0, clean, **protocol, mu=shifts, nu=shifts, abs_dot_cache={},
    )
    assert shared_result["status"] == "passed"
    assert shared_result["point_count"] == 64
    assert shared_result["quantized_max_ulp"] == shared_result["range_violations"] == 0
    assert shared_result["err_elem"] == 0.0
    if beta == 0.0:
        assert shared_result["zero_denom_count"] == 8

    dirty = clean.copy()
    dirty[0, 0] = math.nextafter(clean[0, 0], math.inf)
    rejected = acceptance_numerics.audit_blas_coefficients(
        a, b, c0, dirty, **protocol, mu=shifts, nu=shifts, abs_dot_cache={},
    )
    assert rejected["status"] == "failed"
    assert rejected["quantized_mismatch_count"] == 1
    assert rejected["quantized_max_ulp"] == 1


def test_matmul_truth_reference_does_not_use_native_fp64_when_mpfr_is_unavailable():
    a = np.array([[2.0**54, 1.0, -2.0**54]])
    b = np.ones((3, 1))
    with pytest.raises(RuntimeError, match="refusing to fall back to FP64"):
        py_oracle.matmul_ground_truth(None, "error")

    reference, source = py_oracle.matmul_ground_truth(None, "fraction")
    assert "Fraction" in source
    assert reference(a, b)[0, 0] == 1.0

    def mpfr(lhs, rhs, *, prec_bits):
        assert lhs is a and rhs is b
        assert prec_bits == 512
        return np.array([[1.0]])

    reference, source = py_oracle.matmul_ground_truth(mpfr, "error")
    assert "MPFR" in source
    assert reference(a, b)[0, 0] == 1.0


@pytest.mark.parametrize("exists", [False, True])
def test_report_published_only_after_complete_write(tmp_path, exists):
    target = tmp_path / "report.json"
    if exists:
        target.write_text("previous")
        target.chmod(0o640)
    with pytest.raises(UnicodeEncodeError):
        write_text_atomic(target, "\ud800")
    assert list(tmp_path.iterdir()) == ([target] if exists else [])
    if exists:
        assert target.read_text() == "previous"
    write_text_atomic(target, "complete")
    assert target.read_text() == "complete"
    if exists:
        assert target.stat().st_mode & 0o777 == 0o640
