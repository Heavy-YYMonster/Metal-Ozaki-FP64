"""Phase 5 Pareto spectrum, large-N hybrid solver scaling, and dual-domain energy runner."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from fractions import Fraction
import gc
import json
import math
import operator
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from _atomic_io import write_file_bundle
from metal_ozaki._lib import (
    OZAKI_CRT_LIMB16,
    OZAKI_DIST_CANCEL,
    OZAKI_DIST_PHI,
    OZAKI_DIST_UNIFORM,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
    _discover_openblas_dylib,
)
from _phase5_plan import (
    FULL_ENERGY_SHAPES,
    FULL_SOLVER_SIZES,
    FULL_SPECTRUM_S_4096,
    FULL_SPECTRUM_S_8192,
    QUICK_ENERGY_SHAPES,
    QUICK_SOLVER_SIZES,
    QUICK_SPECTRUM_S_ANCHOR,
    QUICK_SPECTRUM_S_PRIMARY,
    REQUIRED_ENERGY_WORKLOADS,
    SPECTRUM_POINT_LIMIT,
    solver_configs as _solver_configs,
    spectrum_point_count,
    spectrum_shape_plan as _spectrum_shape_plan,
)
from metal_ozaki.api import lib as core_lib
from metal_ozaki.metal import MetalContext, metal_has_phase4_blas, metal_is_available
from plot_phase5 import phase5_artifact_suffix, plan_phase5_figures
from py_oracle import STANDARD_MODULI, exact_f64_rne, f64_bits
from run_phase0 import get_fingerprint
from run_phase3_reference import sample_coordinates
from run_phase3_telemetry import (
    memory_snapshot,
    power_window,
    summarize_power_window,
)
from run_phase4 import (
    SOLVER_FACTOR_RES_LIMIT,
    SOLVER_HPL_BACKWARD_ERR_LIMIT,
    _finite_float,
    _fmt_num,
    _fmt_sci,
    _import_solver_module,
    _make_lu_system,
    _make_spd_system,
    _openblas_lapack_available,
    _portable_path,
    _positive_ms,
    _run_solver_configs,
    _sanitize_json,
    _ulp_distance,
    abba_schedule,
    alloc_page_aligned,
    chip_slug,
    collect_fingerprint,
    is_apple10_device,
    make_page_aligned_uniform,
    summarize_ms,
)


PHASE5_SCHEMA_VERSION = 2
PHASE5_LEGACY_SOLVER_SAMPLE_SCHEMA_VERSION = 1
SEED = 523610
FP64_EPS = float(np.finfo(np.float64).eps)  # 2.220446049250313e-16
VALID_SECTIONS: tuple[str, ...] = ("spectrum", "solver", "energy")

# Spectrum defaults
SPECTRUM_HOST_RAM_FRACTION = 0.75
SPECTRUM_WORKING_SET_FRACTION = 0.85

# Solver defaults
SOLVER_HOST_RAM_FRACTION = 0.65
SOLVER_WORKING_SET_FRACTION = 0.80
SOLVER_UNAVAILABLE_REASONS = (
    "metal_ozaki.solver module unavailable",
    "libmetal_ozaki.dylib does not export solver symbols",
)

# Energy defaults (shape tuples imported from _phase5_plan)
FULL_ENERGY_SECONDS = 60.0
QUICK_ENERGY_SECONDS = 5.0


@dataclass(frozen=True)
class SpectrumDistSpec:
    key: str
    label: str
    kind: int
    param: float


SPECTRUM_DISTRIBUTIONS: tuple[SpectrumDistSpec, ...] = (
    SpectrumDistSpec("uniform", "U[-1, 1)", OZAKI_DIST_UNIFORM, 0.0),
    SpectrumDistSpec("hpl", "HPL (phi=0.5)", OZAKI_DIST_PHI, 0.5),
    SpectrumDistSpec("wide_phi1", "Wide (phi=1.0)", OZAKI_DIST_PHI, 1.0),
    SpectrumDistSpec("wide_phi2", "Wide (phi=2.0)", OZAKI_DIST_PHI, 2.0),
    SpectrumDistSpec("wide_phi4", "Wide (phi=4.0)", OZAKI_DIST_PHI, 4.0),
    SpectrumDistSpec("cancel", "Cancel (1e-12)", OZAKI_DIST_CANCEL, 1e-12),
)

SPECTRUM_SCALE_MODES: tuple[tuple[str, int], ...] = (
    ("FAST", OZAKI_SCALE_FAST),
    ("ACCU", OZAKI_SCALE_ACCU),
)


# ---------------------------------------------------------------------------
# Advisory flock lockfile & RAM preflight helpers
# ---------------------------------------------------------------------------


@contextmanager
def advisory_lock(lock_path: Path | None):
    """Acquire an exclusive advisory fcntl.flock on lock_path if provided.

    Never unlinks the lockfile on release to avoid inode-replacement races across
    concurrent processes.
    """
    if lock_path is None:
        yield None
        return
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            stamp = f"pid={os.getpid()} acquired_utc={datetime.now(timezone.utc).isoformat()}\n"
            os.write(fd, stamp.encode("utf-8"))
        except OSError:
            pass
        yield path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _round_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return ((val + align - 1) // align) * align


def spectrum_ram_preflight(
    n: int,
    max_s: int,
    *,
    host_ram_bytes: int | None,
    working_set_bytes: int | None = None,
    max_buffer_length: int | None = None,
    include_accu: bool = True,
    tile_m: int = 128,
    tile_n: int = 64,
) -> dict:
    """Preflight host & Metal memory budget for a square n^3 spectrum or energy run."""
    n_i = int(n)
    s_i = int(max_s)
    m_pad = _round_up(n_i, max(1, int(tile_m)))
    n_pad = _round_up(n_i, max(1, int(tile_n)))
    k_pad = _round_up(n_i, 32)
    mat_bytes = 8 * n_i * n_i

    mod_a = s_i * m_pad * k_pad
    mod_b = s_i * n_pad * k_pad
    mod_c = s_i * n_i * n_i
    accu_bytes = (12 * n_i * n_i + m_pad * k_pad + n_pad * k_pad) if include_accu else 0
    metal_total = mod_a + mod_b + mod_c + accu_bytes
    largest_metal = max(mod_a, mod_b, mod_c, mat_bytes)
    host_total = 3 * mat_bytes + 512 * (2**20)
    combined_total = host_total + metal_total

    ram_budget = int(SPECTRUM_HOST_RAM_FRACTION * host_ram_bytes) if (host_ram_bytes and host_ram_bytes > 0) else None
    ws_budget = (
        int(SPECTRUM_WORKING_SET_FRACTION * working_set_bytes)
        if (working_set_bytes and working_set_bytes > 0)
        else None
    )

    reasons: list[str] = []
    if ram_budget is not None and combined_total > ram_budget:
        reasons.append(
            f"Estimated peak ({combined_total / 2**30:.2f} GiB) exceeds 75% of host RAM "
            f"({ram_budget / 2**30:.2f} GiB of {host_ram_bytes / 2**30:.1f} GiB)"
        )
    if ws_budget is not None and metal_total > ws_budget:
        reasons.append(
            f"Estimated Metal workspace ({metal_total / 2**30:.2f} GiB) exceeds 85% of working set "
            f"({ws_budget / 2**30:.2f} GiB)"
        )
    if max_buffer_length is not None and max_buffer_length > 0 and largest_metal > max_buffer_length:
        reasons.append(
            f"Largest Metal buffer ({largest_metal / 2**30:.2f} GiB) exceeds maxBufferLength "
            f"({max_buffer_length / 2**30:.2f} GiB)"
        )

    return {
        "status": "ready" if not reasons else "skipped",
        "reasons": reasons,
        "n": n_i,
        "max_s": s_i,
        "estimated_host_bytes": host_total,
        "estimated_metal_bytes": metal_total,
        "estimated_combined_bytes": combined_total,
        "largest_metal_buffer_bytes": largest_metal,
        "host_ram_bytes": host_ram_bytes,
        "host_ram_budget_bytes": ram_budget,
        "working_set_budget_bytes": ws_budget,
        "max_buffer_length_bytes": max_buffer_length,
    }


def solver_ram_preflight(
    n: int,
    *,
    host_ram_bytes: int | None,
    working_set_bytes: int | None = None,
    max_buffer_length: int | None = None,
    s: int = 16,
    nb: int = 512,
) -> dict:
    """Preflight host & Metal memory budget for large-N Hybrid LU & Cholesky solvers.

    Accounts for caller matrix A, ColMajor page-aligned work matrix, residual verification
    temporaries in lu_solve_metrics/cholesky_solve_metrics (~7*N^2*8 host peak), and Metal
    trailing-update workspace (s*N^2 + 2*s*N*nb). On a 16-24 GiB host, N=16384 (~18.8 GiB)
    skips cleanly while a 64 GiB M5 Pro (~41.6 GiB budget) runs all sizes up to N=16384.
    """
    n_i = int(n)
    s_i = int(s)
    nb_i = min(n_i, max(1, int(nb)))
    mat_bytes = 8 * n_i * n_i
    host_peak = 7 * mat_bytes + 512 * (2**20)
    mod_c = s_i * n_i * n_i
    metal_peak = mod_c + 2 * s_i * n_i * nb_i
    largest_metal = max(mod_c, mat_bytes)
    combined_peak = host_peak + metal_peak

    ram_budget = int(SOLVER_HOST_RAM_FRACTION * host_ram_bytes) if (host_ram_bytes and host_ram_bytes > 0) else None
    ws_budget = (
        int(SOLVER_WORKING_SET_FRACTION * working_set_bytes)
        if (working_set_bytes and working_set_bytes > 0)
        else None
    )

    reasons: list[str] = []
    if ram_budget is None:
        reasons.append("Host RAM size unavailable for large-N solver preflight")
    elif combined_peak > ram_budget:
        reasons.append(
            f"Estimated solver peak ({combined_peak / 2**30:.2f} GiB) exceeds 65% host RAM budget "
            f"({ram_budget / 2**30:.2f} GiB of {host_ram_bytes / 2**30:.1f} GiB)"
        )
    if ws_budget is not None and metal_peak > ws_budget:
        reasons.append(
            f"Estimated Metal trailing workspace ({metal_peak / 2**30:.2f} GiB) exceeds 80% working set "
            f"({ws_budget / 2**30:.2f} GiB)"
        )
    if max_buffer_length is not None and max_buffer_length > 0 and largest_metal > max_buffer_length:
        reasons.append(
            f"Largest Metal buffer ({largest_metal / 2**30:.2f} GiB) exceeds maxBufferLength "
            f"({max_buffer_length / 2**30:.2f} GiB)"
        )

    return {
        "status": "ready" if not reasons else "skipped",
        "reasons": reasons,
        "n": n_i,
        "s": s_i,
        "nb": nb_i,
        "estimated_host_bytes": host_peak,
        "estimated_metal_bytes": metal_peak,
        "estimated_combined_bytes": combined_peak,
        "largest_metal_buffer_bytes": largest_metal,
        "host_ram_bytes": host_ram_bytes,
        "host_ram_budget_bytes": ram_budget,
        "working_set_budget_bytes": ws_budget,
        "max_buffer_length_bytes": max_buffer_length,
    }


def _solver_supports_gpu_dsyrk(solver_mod) -> bool:
    """Gracefully detect whether metal_ozaki.solver exposes Wave 1 GPU lower-triangular dsyrk."""
    if solver_mod is None:
        return False
    chol_map = getattr(solver_mod, "CHOL_MODE_MAP", None)
    if isinstance(chol_map, dict) and "gpu_dsyrk" in chol_map:
        return True
    return getattr(solver_mod, "OZAKI_CHOL_GPU_DSYRK", None) is not None


def _choose_solver_nb(n: int) -> int:
    if n <= 512:
        return 128
    if n <= 1024:
        return 256
    return 512


# ---------------------------------------------------------------------------
# Section 1: s=12..24 Precision-Throughput Pareto Spectrum
# ---------------------------------------------------------------------------


def _generate_spectrum_pair(spec: SpectrumDistSpec, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate page-aligned RowMajor float64 (A, B) for a named spectrum distribution."""
    A = alloc_page_aligned((n, n), dtype=np.float64, order="C")
    B = alloc_page_aligned((n, n), dtype=np.float64, order="C")
    clib = core_lib()
    dbl_p = ctypes.POINTER(ctypes.c_double)
    if spec.kind == OZAKI_DIST_CANCEL:
        clib.ozaki_generate_cancel_pair(
            n,
            n,
            n,
            float(spec.param),
            int(seed),
            A.ctypes.data_as(dbl_p),
            B.ctypes.data_as(dbl_p),
        )
    else:
        clib.ozaki_generate_matrix(
            n,
            n,
            int(spec.kind),
            float(spec.param),
            int(seed),
            A.ctypes.data_as(dbl_p),
        )
        clib.ozaki_generate_matrix(
            n,
            n,
            int(spec.kind),
            float(spec.param),
            int(seed) + 1,
            B.ctypes.data_as(dbl_p),
        )
    return A, B


def _pow2_fraction(exp: int) -> Fraction:
    return Fraction(1 << exp, 1) if exp >= 0 else Fraction(1, 1 << (-exp))


def _vec_trunc_scaled_ints(arr: np.ndarray, shift: int) -> list[int]:
    """Exact bit-identical equivalent of py_oracle.trunc_scaled_int over a 1D float64 vector."""
    ax = np.abs(arr)
    mant, exp = np.frexp(ax)
    sig53 = np.ldexp(mant, 53).astype(np.int64)
    ts = exp.astype(np.int64) - 53 + int(shift)
    neg = arr < 0.0
    out: list[int] = [0] * int(arr.shape[0])
    for k, (s_k, t_k, n_k) in enumerate(zip(sig53.tolist(), ts.tolist(), neg.tolist(), strict=True)):
        if s_k == 0 or t_k <= -53:
            continue
        mag = (s_k << t_k) if t_k >= 0 else (s_k >> (-t_k))
        out[k] = -mag if n_k else mag
    return out


def _precompute_fraction_truth(
    A: np.ndarray,
    B: np.ndarray,
    points: list[tuple[int, int]],
) -> dict[tuple[int, int], tuple[Fraction, Fraction, float]]:
    """Compute exact Fraction dot product, (|A||B|)_{ij} denominator, and binary64 truth once."""
    unique_rows = sorted({i for i, _ in points})
    unique_cols = sorted({j for _, j in points})
    a_fracs = {i: [Fraction(float(x)) for x in A[i, :].tolist()] for i in unique_rows}
    b_fracs = {j: [Fraction(float(x)) for x in B[:, j].tolist()] for j in unique_cols}
    truth_cache: dict[tuple[int, int], tuple[Fraction, Fraction, float]] = {}
    for i, j in points:
        af = a_fracs[i]
        bf = b_fracs[j]
        prods = [x * y for x, y in zip(af, bf, strict=True)]
        exact_sum = sum(prods, Fraction(0))
        abs_sum = sum((abs(p) for p in prods), Fraction(0))
        truth_cache[(i, j)] = (exact_sum, abs_sum, exact_f64_rne(exact_sum))
    return truth_cache


def _evaluate_native_fp64_at_points(
    A: np.ndarray,
    B: np.ndarray,
    points: list[tuple[int, int]],
    truth_cache: dict[tuple[int, int], tuple[Fraction, Fraction, float]],
) -> dict:
    """Measure native FP64 BLAS error on the exact 64 sampled coordinates."""
    unique_rows = sorted({i for i, _ in points})
    unique_cols = sorted({j for _, j in points})
    row_pos = {i: idx for idx, i in enumerate(unique_rows)}
    col_pos = {j: idx for idx, j in enumerate(unique_cols)}
    c_sub = np.ascontiguousarray(A[unique_rows, :]) @ np.ascontiguousarray(B[:, unique_cols])

    max_err_elem = 0.0
    max_abs_err = 0.0
    max_ulp = 0
    exact_cnt = 0
    zero_denom_cnt = 0
    zero_denom_max_abs = 0.0
    for i, j in points:
        actual = float(c_sub[row_pos[i], col_pos[j]])
        truth_f, denom_f, truth_f64 = truth_cache[(i, j)]
        if f64_bits(actual) == f64_bits(truth_f64):
            exact_cnt += 1
        ulp = _ulp_distance(actual, truth_f64)
        max_ulp = max(max_ulp, (1 << 63) - 1 if ulp is None else ulp)
        if math.isfinite(actual):
            abs_err_f = abs(Fraction(actual) - truth_f)
            abs_err = float(abs_err_f)
            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if denom_f == 0:
                zero_denom_cnt += 1
                if abs_err > zero_denom_max_abs:
                    zero_denom_max_abs = abs_err
            else:
                rel = float(abs_err_f / denom_f)
                if rel > max_err_elem:
                    max_err_elem = rel
        else:
            max_err_elem = float("inf")
            max_abs_err = float("inf")

    return {
        "point_count": len(points),
        "err_elem": _finite_float(max_err_elem),
        "max_abs_err": _finite_float(max_abs_err),
        "max_ulp": int(max_ulp),
        "correctly_rounded": int(exact_cnt),
        "zero_denom_count": int(zero_denom_cnt),
        "zero_denom_max_abs_err": _finite_float(zero_denom_max_abs),
    }


def _audit_spectrum_64(
    A: np.ndarray,
    B: np.ndarray,
    C_gemm: np.ndarray,
    C_p3: np.ndarray,
    device_samples: dict,
    *,
    s: int,
    points: list[tuple[int, int]],
    truth_cache: dict[tuple[int, int], tuple[Fraction, Fraction, float]],
) -> dict:
    """Audit 64 sampled coordinates against exact Layer-1 Fraction truth and Layer-2 quantized CRT."""
    moduli = STANDARD_MODULI[:s]
    m_prod = math.prod(moduli)
    weights = [(m_prod // m) * pow(m_prod // m, -1, m) for m in moduli]
    mu_list = [int(v) for v in device_samples["mu"]]
    nu_list = [int(v) for v in device_samples["nu"]]
    rem_list = device_samples["remainders"]

    a_int_cache: dict[tuple[int, int], list[int]] = {}
    b_int_cache: dict[tuple[int, int], list[int]] = {}

    quant_mismatches = 0
    quant_max_ulp = 0
    range_violations = 0
    crt_wrap_violations = 0
    residue_mismatches = 0
    gemm_p3_mismatches = 0
    exact_cnt = 0
    max_ulp = 0
    max_err_elem = 0.0
    max_abs_err = 0.0
    zero_denom_cnt = 0
    zero_denom_max_abs = 0.0

    for p_idx, (i, j) in enumerate(points):
        mu_i = mu_list[p_idx]
        nu_j = nu_list[p_idx]
        a_key = (i, mu_i)
        if a_key not in a_int_cache:
            a_int_cache[a_key] = _vec_trunc_scaled_ints(A[i, :], mu_i)
        b_key = (j, nu_j)
        if b_key not in b_int_cache:
            b_int_cache[b_key] = _vec_trunc_scaled_ints(B[:, j], nu_j)
        a_ints = a_int_cache[a_key]
        b_ints = b_int_cache[b_key]

        z_exact = sum(map(operator.mul, a_ints, b_ints))
        abs_z = sum(map(operator.mul, map(abs, a_ints), map(abs, b_ints)))
        if 2 * abs_z >= m_prod:
            range_violations += 1
        if 2 * abs(z_exact) >= m_prod:
            crt_wrap_violations += 1

        # Verify device residues against exact z_exact mod m_t and CRT reconstruction.
        # Always reconstruct quant_expected from exact host residues (exp_res), NEVER
        # from GPU dev_res, so corrupted modular GEMM residues cannot hide behind matching CRT.
        dev_res = [int(r) for r in rem_list[p_idx]]
        exp_res = [z_exact % m for m in moduli]
        if dev_res != exp_res:
            residue_mismatches += 1
        reconstructed = sum(r * w for r, w in zip(exp_res, weights, strict=True)) % m_prod
        if reconstructed > m_prod // 2:
            reconstructed -= m_prod

        quant_scale = _pow2_fraction(-(mu_i + nu_j))
        quant_expected = 0.0 if reconstructed == 0 else exact_f64_rne(Fraction(reconstructed) * quant_scale)

        actual = float(C_gemm[i, j])
        actual_p3 = float(C_p3[i, j])
        if f64_bits(actual) != f64_bits(actual_p3):
            gemm_p3_mismatches += 1

        if f64_bits(actual) != f64_bits(quant_expected):
            quant_mismatches += 1
        q_ulp = _ulp_distance(actual, quant_expected)
        quant_max_ulp = max(quant_max_ulp, (1 << 63) - 1 if q_ulp is None else q_ulp)

        truth_f, denom_f, truth_f64 = truth_cache[(i, j)]
        if f64_bits(actual) == f64_bits(truth_f64):
            exact_cnt += 1
        u_ulp = _ulp_distance(actual, truth_f64)
        max_ulp = max(max_ulp, (1 << 63) - 1 if u_ulp is None else u_ulp)

        if math.isfinite(actual):
            abs_err_f = abs(Fraction(actual) - truth_f)
            abs_err = float(abs_err_f)
            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if denom_f == 0:
                zero_denom_cnt += 1
                if abs_err > zero_denom_max_abs:
                    zero_denom_max_abs = abs_err
            else:
                rel = float(abs_err_f / denom_f)
                if rel > max_err_elem:
                    max_err_elem = rel
        else:
            max_err_elem = float("inf")
            max_abs_err = float("inf")

    err_elem_fin = _finite_float(max_err_elem)
    meets_ulp = max_ulp <= 1
    meets_err = (err_elem_fin is not None) and (err_elem_fin <= FP64_EPS)
    return {
        "point_count": len(points),
        "err_elem": err_elem_fin,
        "max_abs_err": _finite_float(max_abs_err),
        "max_ulp": int(max_ulp),
        "correctly_rounded": int(exact_cnt),
        "quantized_max_ulp": int(quant_max_ulp),
        "quantized_mismatch_count": int(quant_mismatches),
        "residue_mismatch_count": int(residue_mismatches),
        "gemm_vs_phase3_mismatches": int(gemm_p3_mismatches),
        "range_violations": int(range_violations),
        "crt_wrap_violations": int(crt_wrap_violations),
        "zero_denom_count": int(zero_denom_cnt),
        "zero_denom_max_abs_err": _finite_float(zero_denom_max_abs),
        "meets_fp64_ulp": bool(meets_ulp),
        "meets_fp64_err": bool(meets_err),
        "meets_fp64": bool(meets_ulp or meets_err),
    }


def _metric_within_limit(value: object, limit: float) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        fv = float(value)
    except OverflowError:
        return False
    return math.isfinite(fv) and 0.0 <= fv <= limit


def find_min_s_reaching_fp64(
    rows: Sequence[dict],
    *,
    criterion: str = "combined",
) -> int | None:
    """Return smallest swept s where native FP64 precision is reached and sustained for all larger s.

    ``criterion`` selects:
      - ``"combined"``: ``max_ulp <= 1`` OR ``err_elem <= FP64_EPS`` (2.220446049250313e-16)
      - ``"ulp"``: ``max_ulp <= 1``
      - ``"err_elem"``: ``err_elem <= FP64_EPS``
    """
    valid = [
        r
        for r in rows
        if isinstance(r, dict)
        and isinstance(r.get("s"), (int, np.integer))
        and not isinstance(r.get("s"), (bool, np.bool_))
    ]
    if not valid:
        return None
    ordered = sorted(valid, key=lambda r: int(r["s"]))

    def _meets(row: dict) -> bool:
        has_ulp = "max_ulp" in row
        has_err = "err_elem" in row
        ulp = row.get("max_ulp")
        err = row.get("err_elem")
        ulp_valid = _nonnegative_int(ulp) is not None
        err_valid = _metric_within_limit(err, math.inf)
        if has_ulp and not ulp_valid:
            return False
        if has_err and not err_valid:
            return False
        ulp_ok = ulp_valid and int(ulp) <= 1
        err_ok = err_valid and float(err) <= FP64_EPS
        if criterion == "ulp":
            return ulp_ok
        if criterion == "err_elem":
            return err_ok
        return ulp_ok or err_ok

    flags = [_meets(r) for r in ordered]
    if not flags[-1]:
        return None
    idx = len(ordered) - 1
    while idx > 0 and flags[idx - 1]:
        idx -= 1
    return int(ordered[idx]["s"])


def run_section_spectrum(
    *,
    quick: bool,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
    fingerprint: dict,
) -> dict:
    """Section 1: s=12..24 precision-throughput Pareto spectrum across distributions and FAST/ACCU."""
    host_ram = fingerprint.get("mem_bytes")
    shapes_out: dict[str, dict] = {}

    with MetalContext() as ctx:
        limits = ctx.memory_limits
        tm, tn, _ = ctx.active_tile

        for n, s_list in _spectrum_shape_plan(quick).items():
            n_key = str(n)
            preflight = spectrum_ram_preflight(
                n,
                max(s_list),
                host_ram_bytes=host_ram,
                working_set_bytes=limits.get("recommended_working_set_bytes"),
                max_buffer_length=limits.get("max_buffer_length_bytes"),
                include_accu=True,
                tile_m=tm,
                tile_n=tn,
            )
            if preflight["status"] != "ready":
                shapes_out[n_key] = {
                    "status": "skipped",
                    "shape": [n, n, n],
                    "s_values": list(s_list),
                    "ram_preflight": preflight,
                    "reasons": preflight["reasons"],
                    "distributions": {},
                }
                continue

            flops = 2.0 * float(n) * float(n) * float(n)
            C = alloc_page_aligned((n, n), dtype=np.float64, order="C")
            shape_batches = 1 if n >= 8192 else batches
            shape_samples = min(samples, 2) if n >= 8192 else samples
            shape_warmups = min(warmups, 1)

            dist_results: dict[str, dict] = {}
            for d_idx, spec in enumerate(SPECTRUM_DISTRIBUTIONS):
                dist_seed = seed + n + d_idx * 97
                A, B = _generate_spectrum_pair(spec, n, dist_seed)
                points = sample_coordinates(n, n, dist_seed, limit=SPECTRUM_POINT_LIMIT)
                truth_cache = _precompute_fraction_truth(A, B, points)
                native_fp64 = _evaluate_native_fp64_at_points(A, B, points, truth_cache)

                # Build (mode_name, scale_code, s) configs and ABBA-schedule timings
                cfg_list = [
                    (mode_name, scale_code, sv)
                    for mode_name, scale_code in SPECTRUM_SCALE_MODES
                    for sv in s_list
                ]
                timing_samples: dict[tuple[str, int], list[dict]] = {
                    (m_name, sv): [] for m_name, _, sv in cfg_list
                }
                last_info: dict[tuple[str, int], dict] = {}

                for mode_name, scale_code, sv in cfg_list:
                    for _ in range(shape_warmups):
                        ctx.gemm(
                            A,
                            B,
                            alpha=1.0,
                            beta=0.0,
                            C=C,
                            s=sv,
                            scale_mode=scale_code,
                            crt_mode=OZAKI_CRT_LIMB16,
                            backend="metal",
                        )

                for batch, ordered in abba_schedule(cfg_list, shape_batches):
                    for mode_name, scale_code, sv in ordered:
                        key = (mode_name, sv)
                        for _ in range(shape_samples):
                            t0 = perf_counter_ns()
                            _, info = ctx.gemm(
                                A,
                                B,
                                alpha=1.0,
                                beta=0.0,
                                C=C,
                                s=sv,
                                scale_mode=scale_code,
                                crt_mode=OZAKI_CRT_LIMB16,
                                backend="metal",
                                return_info=True,
                            )
                            py_ms = (perf_counter_ns() - t0) / 1e6
                            prof = info.get("profile") or {}
                            timing_samples[key].append(
                                {
                                    "batch": batch,
                                    "native_ms": _positive_ms(prof.get("native_total_ms")),
                                    "python_ms": py_ms,
                                }
                            )
                            last_info[key] = info

                modes_out: dict[str, list[dict]] = {"FAST": [], "ACCU": []}
                for mode_name, scale_code in SPECTRUM_SCALE_MODES:
                    for sv in s_list:
                        key = (mode_name, sv)
                        # Run one fresh ctx.gemm + dgemm_phase3(..., points=points) audit pair
                        ctx.gemm(
                            A,
                            B,
                            alpha=1.0,
                            beta=0.0,
                            C=C,
                            s=sv,
                            scale_mode=scale_code,
                            crt_mode=OZAKI_CRT_LIMB16,
                            backend="metal",
                        )
                        C_p3, stats_p3 = ctx.dgemm_phase3(
                            A,
                            B,
                            s=sv,
                            scale_mode=scale_code,
                            crt_mode=OZAKI_CRT_LIMB16,
                            scale_backend="gpu",
                            encode_backend="gpu",
                            profile=False,
                            points=points,
                        )
                        audit = _audit_spectrum_64(
                            A,
                            B,
                            C,
                            C_p3,
                            stats_p3["samples"],
                            s=sv,
                            points=points,
                            truth_cache=truth_cache,
                        )
                        del C_p3

                        t_stat = summarize_ms([r["native_ms"] for r in timing_samples[key]])
                        med_ms = t_stat["median_ms"] if t_stat else None
                        tflops = (flops / (med_ms * 1e9)) if med_ms else None
                        info_rec = last_info.get(key, {})
                        modes_out[mode_name].append(
                            {
                                "s": int(sv),
                                "scale_mode": mode_name,
                                "median_ms": med_ms,
                                "p10_ms": t_stat["p10_ms"] if t_stat else None,
                                "p90_ms": t_stat["p90_ms"] if t_stat else None,
                                "tflops": tflops,
                                "gflops": (tflops * 1000.0) if tflops is not None else None,
                                "packed_a": bool(info_rec.get("packed_a", False)),
                                "packed_b": bool(info_rec.get("packed_b", False)),
                                "packed_c": bool(info_rec.get("packed_c", False)),
                                **audit,
                                "samples": timing_samples[key],
                            }
                        )

                min_s_combined = {
                    m: find_min_s_reaching_fp64(modes_out[m], criterion="combined") for m, _ in SPECTRUM_SCALE_MODES
                }
                min_s_ulp = {
                    m: find_min_s_reaching_fp64(modes_out[m], criterion="ulp") for m, _ in SPECTRUM_SCALE_MODES
                }
                min_s_err = {
                    m: find_min_s_reaching_fp64(modes_out[m], criterion="err_elem") for m, _ in SPECTRUM_SCALE_MODES
                }
                dist_results[spec.key] = {
                    "key": spec.key,
                    "label": spec.label,
                    "param": float(spec.param),
                    "seed": int(dist_seed),
                    "native_fp64": native_fp64,
                    "min_s_fp64": min_s_combined,
                    "min_s_ulp_le_1": min_s_ulp,
                    "min_s_err_le_eps": min_s_err,
                    "modes": modes_out,
                }
                del A, B, truth_cache
                gc.collect()

            del C
            ctx.trim_workspace()
            gc.collect()
            shapes_out[n_key] = {
                "status": "measured",
                "shape": [n, n, n],
                "s_values": list(s_list),
                "ram_preflight": preflight,
                "distributions": dist_results,
            }

    measured_shapes = [k for k, v in shapes_out.items() if v.get("status") == "measured"]
    return {
        "status": "measured" if measured_shapes else "skipped",
        "crt_mode": "LIMB16",
        "fp64_eps_threshold": FP64_EPS,
        "distributions": [d.key for d in SPECTRUM_DISTRIBUTIONS],
        "scale_modes": [m for m, _ in SPECTRUM_SCALE_MODES],
        "shapes": shapes_out,
    }


# ---------------------------------------------------------------------------
# Section 2: Large-N Hybrid LU & Cholesky Solver Scaling
# ---------------------------------------------------------------------------


def _solver_sample_counts(n: int, batches: int, samples: int) -> tuple[int, int]:
    if n >= 16384:
        return 1, 1
    if n >= 8192:
        return min(batches, 2), min(samples, 2)
    return batches, samples


def run_section_solver(
    *,
    quick: bool,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
    fingerprint: dict,
) -> dict:
    """Section 2: N=1024..16384 Hybrid LU & Cholesky scaling vs native Accelerate & OpenBLAS."""
    solver_mod = _import_solver_module()
    if solver_mod is None:
        return {"status": "unavailable", "reason": SOLVER_UNAVAILABLE_REASONS[0]}
    if not hasattr(solver_mod, "solver_available") or not solver_mod.solver_available():
        return {"status": "unavailable", "reason": SOLVER_UNAVAILABLE_REASONS[1]}

    sizes = list(QUICK_SOLVER_SIZES if quick else FULL_SOLVER_SIZES)
    s_solver = 16
    has_openblas = _openblas_lapack_available()
    has_gpu_dsyrk = _solver_supports_gpu_dsyrk(solver_mod)
    config_plans = _solver_configs(has_openblas=has_openblas, has_gpu_dsyrk=has_gpu_dsyrk)
    host_ram = fingerprint.get("mem_bytes")

    ram_preflights: dict[str, dict] = {}
    lu_results: dict[str, list[dict]] = {}
    chol_results: dict[str, list[dict]] = {}
    measured_sizes: list[int] = []
    skipped_sizes: list[int] = []

    with MetalContext() as ctx:
        limits = ctx.memory_limits
        for n in sizes:
            n_key = str(n)
            nb = _choose_solver_nb(n)
            pf = solver_ram_preflight(
                n,
                host_ram_bytes=host_ram,
                working_set_bytes=limits.get("recommended_working_set_bytes"),
                max_buffer_length=limits.get("max_buffer_length_bytes"),
                s=s_solver,
                nb=nb,
            )
            ram_preflights[n_key] = pf
            if pf["status"] != "ready":
                skipped_sizes.append(n)
                lu_results[n_key] = []
                chol_results[n_key] = []
                continue

            measured_sizes.append(n)
            n_batches, n_samples = _solver_sample_counts(n, batches, samples)
            n_warmups = min(warmups, 1) if n >= 8192 else warmups

            for family, make_system, results in (
                ("lu", _make_lu_system, lu_results),
                ("cholesky", _make_spd_system, chol_results),
            ):
                A, b = make_system(solver_mod, n, seed + n)
                results[n_key] = _run_solver_configs(
                    ctx,
                    solver_mod,
                    kind=family,
                    n=n,
                    A=A,
                    b=b,
                    configs=[
                        {"name": name, "kwargs": {**kwargs, "nb": nb, "s": s_solver}}
                        for name, kwargs in config_plans[family].items()
                    ],
                    batches=n_batches,
                    samples=n_samples,
                    warmups=n_warmups,
                )
                del A, b
                ctx.trim_workspace()
                gc.collect()

    all_rows = [r for grp in (*lu_results.values(), *chol_results.values()) for r in grp]
    measured_rows = [r for r in all_rows if r.get("status") == "measured"]
    any_hpl_nf = any(r.get("hpl_backward_err_nonfinite") for r in measured_rows)
    any_fres_nf = any(r.get("factor_res_nonfinite") for r in measured_rows)
    max_hpl = (
        None
        if any_hpl_nf
        else max(
            (r["hpl_backward_err"] for r in measured_rows if r.get("hpl_backward_err") is not None),
            default=None,
        )
    )
    max_fres = (
        None
        if any_fres_nf
        else max(
            (r["factor_res"] for r in measured_rows if r.get("factor_res") is not None),
            default=None,
        )
    )
    all_info_zero = bool(all_rows) and all(
        r.get("status") == "measured"
        and not isinstance(r.get("info"), (bool, np.bool_))
        and r.get("info") == 0
        and r.get("all_samples_info_zero") is True
        for r in all_rows
    )

    return {
        "status": "measured" if measured_sizes else "skipped",
        "s": s_solver,
        "sizes": sizes,
        "measured_sizes": measured_sizes,
        "skipped_sizes": skipped_sizes,
        "openblas_lapack_available": has_openblas,
        "gpu_dsyrk_supported": has_gpu_dsyrk,
        "gpu_dsyrk_fallback": None if has_gpu_dsyrk else "blocked_syrk",
        "ram_preflight": ram_preflights,
        "lu": lu_results,
        "cholesky": chol_results,
        "summary": {
            "total_configs": len(all_rows),
            "measured_configs": len(measured_rows),
            "all_info_zero": all_info_zero,
            "any_nonfinite_metrics": bool(any(r.get("has_nonfinite_metrics") for r in all_rows)),
            "max_hpl_backward_err": max_hpl,
            "max_factor_res": max_fres,
        },
    }


# ---------------------------------------------------------------------------
# Section 3: Same-Window Dual-Domain mactop Energy Comparison
# ---------------------------------------------------------------------------


def _sanitize_power_record(power: dict) -> dict:
    """Omit local home directories from the command saved with power telemetry."""
    clean = dict(power)
    cmd = clean.get("command")
    if isinstance(cmd, list) and cmd:
        sanitized_cmd = list(cmd)
        sanitized_cmd[0] = _portable_path(sanitized_cmd[0]) or Path(str(sanitized_cmd[0])).name
        clean["command"] = sanitized_cmd
    return clean


def _extract_thermal_trajectory(samples: list[dict]) -> tuple[list[dict], list[str]]:
    """Build compact thermal trajectory and state transitions from mactop samples."""
    traj: list[dict] = []
    transitions: list[str] = []
    prev_state: str | None = None
    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue
        lvl = sample.get("thermal_pressure_level")
        if isinstance(lvl, str) and lvl:
            traj.append(
                {
                    "sample_index": idx,
                    "timestamp": sample.get("timestamp"),
                    "thermal_pressure_level": lvl,
                }
            )
            if lvl != prev_state:
                transitions.append(lvl)
                prev_state = lvl
    return traj, transitions


def run_section_energy(
    *,
    quick: bool,
    seed: int,
    warmups: int,
    energy_seconds: float,
    no_power: bool,
    build_dir: Path,
    fingerprint: dict,
) -> dict:
    """Section 3: Same-window dual-domain mactop energy comparison (Metal s=14/16 vs CPU BLAS)."""
    shapes = list(QUICK_ENERGY_SHAPES if quick else FULL_ENERGY_SHAPES)
    host_ram = fingerprint.get("mem_bytes")

    openblas_path = _discover_openblas_dylib()
    prev_openblas_env = os.environ.get("OZAKI_OPENBLAS_DYLIB")
    set_openblas_env = False
    if openblas_path and not prev_openblas_env:
        os.environ["OZAKI_OPENBLAS_DYLIB"] = openblas_path
        set_openblas_env = True

    workloads_spec = [
        ("metal_s14", "metal", 14),
        ("metal_s16", "metal", 16),
        ("cpu_accelerate", "accelerate", 16),
        ("cpu_openblas", "openblas", 16),
    ]

    shapes_out: dict[str, dict] = {}
    try:
        with MetalContext() as ctx:
            limits = ctx.memory_limits
            tm, tn, _ = ctx.active_tile
            for n in shapes:
                n_key = str(n)
                pf = spectrum_ram_preflight(
                    n,
                    16,
                    host_ram_bytes=host_ram,
                    working_set_bytes=limits.get("recommended_working_set_bytes"),
                    max_buffer_length=limits.get("max_buffer_length_bytes"),
                    include_accu=False,
                    tile_m=tm,
                    tile_n=tn,
                )
                if pf["status"] != "ready":
                    shapes_out[n_key] = {
                        "status": "skipped",
                        "shape": [n, n, n],
                        "ram_preflight": pf,
                        "reasons": pf["reasons"],
                        "workloads": [],
                    }
                    continue

                rng = np.random.default_rng(seed + n * 13)
                A = make_page_aligned_uniform((n, n), rng, order="C")
                B = make_page_aligned_uniform((n, n), rng, order="C")
                C = alloc_page_aligned((n, n), dtype=np.float64, order="C")
                flops_per_call = 2.0 * float(n) * float(n) * float(n)

                wk_records: list[dict] = []
                for wk_name, backend, s_val in workloads_spec:
                    try:
                        for _ in range(max(1, warmups)):
                            ctx.gemm(
                                A,
                                B,
                                alpha=1.0,
                                beta=0.0,
                                C=C,
                                s=s_val,
                                scale_mode=OZAKI_SCALE_FAST,
                                crt_mode=OZAKI_CRT_LIMB16,
                                backend=backend,
                            )
                    except RuntimeError as exc:
                        wk_records.append(
                            {
                                "workload": wk_name,
                                "backend": backend,
                                "s": s_val if backend == "metal" else None,
                                "shape": [n, n, n],
                                "status": "unavailable",
                                "reason": str(exc),
                            }
                        )
                        continue

                    fp_before = get_fingerprint(build_dir, os.environ.copy()).get("metal", {})
                    mem_before = memory_snapshot()
                    call_ms: list[float] = []
                    calls = 0

                    with power_window(not no_power, interval_ms=1000) as raw_power:
                        t_start = perf_counter_ns()
                        deadline = t_start + int(float(energy_seconds) * 1e9)
                        while calls == 0 or perf_counter_ns() < deadline:
                            c_t0 = perf_counter_ns()
                            _, info = ctx.gemm(
                                A,
                                B,
                                alpha=1.0,
                                beta=0.0,
                                C=C,
                                s=s_val,
                                scale_mode=OZAKI_SCALE_FAST,
                                crt_mode=OZAKI_CRT_LIMB16,
                                backend=backend,
                                return_info=True,
                            )
                            wall_ms = (perf_counter_ns() - c_t0) / 1e6
                            nat_ms = _positive_ms((info.get("profile") or {}).get("native_total_ms"))
                            call_ms.append(nat_ms or wall_ms)
                            calls += 1
                        elapsed_s = (perf_counter_ns() - t_start) / 1e9

                    fp_after = get_fingerprint(build_dir, os.environ.copy()).get("metal", {})
                    mem_after = memory_snapshot()
                    window_gflops = (calls * flops_per_call) / (elapsed_s * 1e9) if elapsed_s > 0.0 else 0.0
                    power = summarize_power_window(raw_power, window_gflops=window_gflops)
                    power = _sanitize_power_record(power)
                    traj, transitions = _extract_thermal_trajectory(power.get("samples") or [])
                    call_stat = summarize_ms(call_ms)
                    therm_before = fp_before.get("thermal_state")
                    if not therm_before or therm_before == "unknown":
                        therm_before = traj[0]["thermal_pressure_level"] if traj else therm_before
                    therm_after = fp_after.get("thermal_state")
                    if not therm_after or therm_after == "unknown":
                        therm_after = traj[-1]["thermal_pressure_level"] if traj else therm_after

                    wk_records.append(
                        {
                            "workload": wk_name,
                            "backend": backend,
                            "s": s_val if backend == "metal" else None,
                            "shape": [n, n, n],
                            "status": "measured",
                            "calls": int(calls),
                            "elapsed_seconds": float(elapsed_s),
                            "median_call_ms": call_stat["median_ms"] if call_stat else None,
                            "p10_call_ms": call_stat["p10_ms"] if call_stat else None,
                            "p90_call_ms": call_stat["p90_ms"] if call_stat else None,
                            "window_gflops": float(window_gflops),
                            "window_tflops": float(window_gflops / 1000.0),
                            "power_status": power.get("status"),
                            "power_source": power.get("source"),
                            "whole_machine_w": power.get("mean_whole_machine_w"),
                            "whole_machine_gflops_per_w": power.get("whole_machine_gflops_per_w"),
                            "whole_machine_confirmed_mean_w": power.get("whole_machine_confirmed_mean_w"),
                            "whole_machine_confirmed_gflops_per_w": power.get("whole_machine_confirmed_gflops_per_w"),
                            "whole_machine_confirmed_ratio": power.get("whole_machine_confirmed_ratio"),
                            "soc_package_status": power.get("soc_package_status"),
                            "soc_package_w": power.get("soc_package_w"),
                            "soc_package_gflops_per_w": power.get("soc_package_gflops_per_w"),
                            "gpu_mean_w": power.get("gpu_mean_w"),
                            "cpu_mean_w": power.get("cpu_mean_w"),
                            "dram_mean_w": power.get("dram_mean_w"),
                            "ane_mean_w": power.get("ane_mean_w"),
                            "gpu_sram_mean_w": power.get("gpu_sram_mean_w"),
                            "thermal_before": therm_before,
                            "thermal_after": therm_after,
                            "power_source_before": fp_before.get("power_source"),
                            "power_source_after": fp_after.get("power_source"),
                            "thermal_transitions": transitions,
                            "thermal_state_counts": power.get("thermal_state_counts"),
                            "thermal_trajectory": traj,
                            "memory_before": mem_before,
                            "memory_after": mem_after,
                            "power": power,
                        }
                    )

                del A, B, C
                ctx.trim_workspace()
                gc.collect()
                shapes_out[n_key] = {
                    "status": "measured",
                    "shape": [n, n, n],
                    "ram_preflight": pf,
                    "workloads": wk_records,
                }
    finally:
        if set_openblas_env:
            os.environ.pop("OZAKI_OPENBLAS_DYLIB", None)

    measured_shapes = [k for k, v in shapes_out.items() if v.get("status") == "measured"]
    return {
        "status": "measured" if measured_shapes else "skipped",
        "window_seconds": float(energy_seconds),
        "power_enabled": not no_power,
        "openblas_dylib": _portable_path(openblas_path),
        "shapes": shapes_out,
    }


# ---------------------------------------------------------------------------
# Gate summary & Markdown renderer
# ---------------------------------------------------------------------------


SPECTRUM_ZERO_FIELDS = (
    "quantized_max_ulp",
    "quantized_mismatch_count",
    "residue_mismatch_count",
    "range_violations",
    "crt_wrap_violations",
    "gemm_vs_phase3_mismatches",
)
SPECTRUM_THRESHOLD = (
    "complete Fraction sample coverage, 0 quantized ULP and quantized/residue/range/crt_wrap/phase3 mismatches "
    "& uniform/hpl FP64 crossover <= 16"
)
SOLVER_METRIC_LIMITS = (
    ("hpl_backward_err", SOLVER_HPL_BACKWARD_ERR_LIMIT),
    ("factor_res", SOLVER_FACTOR_RES_LIMIT),
    ("rel_res_inf", math.inf),
    ("rel_res_2", math.inf),
)
SOLVER_NONFINITE_MARKERS: tuple[str, ...] = tuple(
    f"{field}_nonfinite" for field, _ in SOLVER_METRIC_LIMITS
)
SOLVER_THRESHOLD = (
    f"info==0, hpl_backward_err <= {SOLVER_HPL_BACKWARD_ERR_LIMIT}, "
    f"factor_res <= {SOLVER_FACTOR_RES_LIMIT}"
)


def _resolve_solver_has_nonfinite_metrics(
    record: dict,
    *,
    allow_schema1_sample_derivation: bool,
) -> tuple[object, bool]:
    """Return ``(has_nonfinite_metrics, derived_from_schema1)`` without mutating ``record``.

    Current ``schema_version == 2`` archives must explicitly store boolean
    ``has_nonfinite_metrics`` on every parent row and every sample. Historical
    ``schema_version == 1`` archives (e.g. M5 Pro ``phase5-snapshot``) stored
    ``has_nonfinite_metrics`` on parent rows and all 4 explicit per-metric
    ``*_nonfinite`` booleans on every sample while omitting the redundant
    per-sample aggregate key.
    """
    if "has_nonfinite_metrics" in record:
        return record.get("has_nonfinite_metrics"), False
    if not allow_schema1_sample_derivation:
        return None, False
    if all(
        marker in record and isinstance(record.get(marker), bool)
        for marker in SOLVER_NONFINITE_MARKERS
    ):
        return any(record[marker] for marker in SOLVER_NONFINITE_MARKERS), True
    return None, False


def _nonnegative_int(value) -> int | None:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value >= 0:
        return int(value)
    return None


def _extract_active_tile_for_preflight(fp_metal: dict) -> tuple[int, int] | None:
    if "active_tile" not in fp_metal or fp_metal.get("active_tile") is None:
        return 128, 64
    tile = fp_metal.get("active_tile")
    if not isinstance(tile, list) or len(tile) < 2:
        return None
    tm = _nonnegative_int(tile[0])
    tn = _nonnegative_int(tile[1])
    if tm is None or tn is None or tm < 1 or tn < 1 or tm > 256 or tn > 256:
        return None
    return tm, tn


def _ram_skip_evidence(
    preflight: object,
    n: int,
    *,
    kind: str,
    fingerprint: object,
    expected_s: int,
    allow_unknown_host_ram: bool = False,
    require_metal_fingerprint: bool = False,
) -> bool:
    if not isinstance(preflight, dict) or preflight.get("status") != "skipped" or _nonnegative_int(preflight.get("n")) != n:
        return False
    reasons = preflight.get("reasons")
    if not isinstance(reasons, list) or not reasons or not all(isinstance(reason, str) and reason.strip() for reason in reasons):
        return False

    fp = fingerprint if isinstance(fingerprint, dict) else {}
    fp_metal = fp.get("metal") if isinstance(fp.get("metal"), dict) else {}
    fingerprint_ram = fp.get("mem_bytes")

    # Strict host_ram_bytes equality (never treat None and 0 as equal)
    if fingerprint_ram is None:
        host_ram: int | None = None
    else:
        host_ram = _nonnegative_int(fingerprint_ram)
        if host_ram is None:
            return False
    if "host_ram_bytes" not in preflight:
        return False
    reported_ram_raw = preflight.get("host_ram_bytes")
    if reported_ram_raw is None:
        reported_ram: int | None = None
    else:
        reported_ram = _nonnegative_int(reported_ram_raw)
        if reported_ram is None:
            return False
    if host_ram != reported_ram:
        return False

    host_ram_fraction = SPECTRUM_HOST_RAM_FRACTION if kind == "spectrum" else SOLVER_HOST_RAM_FRACTION
    ws_fraction = SPECTRUM_WORKING_SET_FRACTION if kind == "spectrum" else SOLVER_WORKING_SET_FRACTION

    reported_budget_raw = preflight.get("host_ram_budget_bytes")
    if host_ram is not None and host_ram > 0:
        host_budget = _nonnegative_int(reported_budget_raw)
        if host_budget != int(host_ram_fraction * host_ram):
            return False
    else:
        if reported_budget_raw is not None:
            return False
        host_budget = None

    # Validate & cross-check working_set_budget_bytes against fingerprint.metal
    reported_ws_raw = preflight.get("working_set_budget_bytes")
    if reported_ws_raw is None:
        ws_budget: int | None = None
    else:
        ws_budget = _nonnegative_int(reported_ws_raw)
        if ws_budget is None or ws_budget <= 0:
            return False
    if "recommended_max_working_set_bytes" in fp_metal:
        raw_fp_ws = fp_metal.get("recommended_max_working_set_bytes")
        if raw_fp_ws is None:
            if ws_budget is not None:
                return False
        else:
            fp_ws = _nonnegative_int(raw_fp_ws)
            if fp_ws is None:
                return False
            if fp_ws > 0:
                if ws_budget != int(ws_fraction * fp_ws):
                    return False
            elif ws_budget is not None:
                return False
    elif require_metal_fingerprint and ws_budget is not None:
        return False

    # Validate & cross-check max_buffer_length_bytes against fingerprint.metal
    reported_mbl_raw = preflight.get("max_buffer_length_bytes")
    if reported_mbl_raw is None:
        mbl_budget: int | None = None
    else:
        mbl_budget = _nonnegative_int(reported_mbl_raw)
        if mbl_budget is None or mbl_budget <= 0:
            return False
    if "max_buffer_length_bytes" in fp_metal:
        raw_fp_mbl = fp_metal.get("max_buffer_length_bytes")
        if raw_fp_mbl is None:
            if mbl_budget is not None:
                return False
        else:
            fp_mbl = _nonnegative_int(raw_fp_mbl)
            if fp_mbl is None:
                return False
            if fp_mbl > 0:
                if mbl_budget != fp_mbl:
                    return False
            elif mbl_budget is not None:
                return False
    elif require_metal_fingerprint and mbl_budget is not None:
        return False

    # Cross-check deterministic byte estimates against the runner's preflight helpers
    if kind == "spectrum":
        pf_max_s = _nonnegative_int(preflight.get("max_s"))
        if pf_max_s != expected_s:
            return False
        tile_dims = _extract_active_tile_for_preflight(fp_metal)
        if tile_dims is None:
            return False
        tm, tn = tile_dims
        expected_pf = spectrum_ram_preflight(
            n,
            pf_max_s,
            host_ram_bytes=host_ram,
            include_accu=True,
            tile_m=tm,
            tile_n=tn,
        )
    else:
        pf_s = _nonnegative_int(preflight.get("s"))
        pf_nb = _nonnegative_int(preflight.get("nb"))
        if pf_s != expected_s or pf_nb is None or pf_nb < 1 or pf_nb > min(n, 512):
            return False
        expected_pf = solver_ram_preflight(
            n,
            host_ram_bytes=host_ram,
            s=pf_s,
            nb=pf_nb,
        )

    for est_field in (
        "estimated_host_bytes",
        "estimated_metal_bytes",
        "estimated_combined_bytes",
        "largest_metal_buffer_bytes",
    ):
        est_val = _nonnegative_int(preflight.get(est_field))
        if est_val is None or est_val != expected_pf[est_field]:
            return False

    combined = expected_pf["estimated_combined_bytes"]
    if host_budget is not None and combined > host_budget:
        return True
    if ws_budget is not None and expected_pf["estimated_metal_bytes"] > ws_budget:
        return True
    if mbl_budget is not None and expected_pf["largest_metal_buffer_bytes"] > mbl_budget:
        return True
    return (
        allow_unknown_host_ram
        and host_ram is None
        and "Host RAM size unavailable for large-N solver preflight" in reasons
    )


def _spectrum_gate(spec: dict, quick: bool | None, fingerprint: object) -> dict:
    totals = dict.fromkeys(SPECTRUM_ZERO_FIELDS, 0)
    total_points = 0
    primary_crossovers: dict[str, int | None] = {}
    reasons: list[str] = []
    planned_shapes = {str(n): (n, list(s_values)) for n, s_values in _spectrum_shape_plan(bool(quick)).items()}
    primary_key = next(iter(planned_shapes))
    planned_dists = {dist.key for dist in SPECTRUM_DISTRIBUTIONS}
    planned_modes = {mode for mode, _ in SPECTRUM_SCALE_MODES}
    skipped_section = spec.get("status") == "skipped"
    shapes = spec.get("shapes")
    shapes = shapes if isinstance(shapes, dict) else {}
    primary = shapes.get(primary_key)
    if quick is None:
        reasons.append("missing or invalid protocol.quick")
    if not skipped_section and (not isinstance(primary, dict) or primary.get("status") != "measured"):
        reasons.append(f"missing measured primary spectrum shape {primary_key}")
    for missing in sorted(planned_shapes.keys() - shapes.keys()):
        reasons.append(f"missing spectrum shape {missing}")

    for shape_key, shape in shapes.items():
        if shape_key not in planned_shapes or not isinstance(shape, dict):
            reasons.append(f"{shape_key} unexpected or invalid spectrum shape record")
            continue
        n, s_plan = planned_shapes[shape_key]
        expected_points = spectrum_point_count(n)
        dims = shape.get("shape")
        if not isinstance(dims, list) or [_nonnegative_int(v) for v in dims] != [n] * 3:
            reasons.append(f"{shape_key} invalid spectrum dimensions")
        declared_s = shape.get("s_values")
        if not isinstance(declared_s, list) or [_nonnegative_int(s) for s in declared_s] != s_plan:
            reasons.append(f"{shape_key} spectrum s_values do not match the protocol: {s_plan}")
        if shape.get("status") == "skipped":
            if not _ram_skip_evidence(
                shape.get("ram_preflight"),
                n,
                kind="spectrum",
                fingerprint=fingerprint,
                expected_s=max(s_plan),
                require_metal_fingerprint=(quick is False),
            ) or shape.get("distributions") != {}:
                reasons.append(f"{shape_key} invalid spectrum RAM skip evidence")
            continue
        if skipped_section or shape.get("status") != "measured":
            reasons.append(f"{shape_key} invalid spectrum shape record")
            continue
        distributions = shape.get("distributions")
        distributions = distributions if isinstance(distributions, dict) else {}
        for name in sorted(planned_dists - distributions.keys()):
            reasons.append(f"{shape_key}:{name} missing distribution")

        for name, dist in distributions.items():
            tag = f"{shape_key}:{name}"
            if name not in planned_dists:
                reasons.append(f"{tag} unexpected distribution")
                continue
            if not isinstance(dist, dict) or not isinstance(dist.get("modes"), dict):
                reasons.append(f"{tag} missing or invalid modes")
                continue
            if dist["modes"].keys() - planned_modes:
                reasons.append(f"{tag} unexpected spectrum modes")
            for mode, _ in SPECTRUM_SCALE_MODES:
                rows = dist["modes"].get(mode)
                if not isinstance(rows, list) or not rows:
                    reasons.append(f"{tag}:{mode} missing or invalid rows")
                    continue
                s_values = []
                for index, row in enumerate(rows):
                    label = f"{tag}:{mode}[{index}]"
                    if not isinstance(row, dict):
                        reasons.append(f"{label} invalid row")
                        continue
                    s = _nonnegative_int(row.get("s"))
                    if s is None or s == 0:
                        reasons.append(f"{label} missing or invalid s")
                    else:
                        s_values.append(s)
                    points = _nonnegative_int(row.get("point_count"))
                    if points is not None:
                        total_points += points
                    if points != expected_points:
                        reasons.append(
                            f"{label} missing or invalid point_count={row.get('point_count')!r}, expected {expected_points}"
                        )
                    if not _metric_within_limit(row.get("err_elem"), math.inf):
                        reasons.append(f"{label} missing or invalid err_elem={row.get('err_elem')!r}")
                    if _nonnegative_int(row.get("max_ulp")) is None:
                        reasons.append(f"{label} missing or invalid max_ulp={row.get('max_ulp')!r}")
                    for field in SPECTRUM_ZERO_FIELDS:
                        value = _nonnegative_int(row.get(field))
                        if value is None:
                            reasons.append(f"{label} missing or invalid {field}")
                        elif field == "quantized_max_ulp":
                            totals[field] = max(totals[field], value)
                        else:
                            totals[field] += value
                if sorted(s_values) != s_plan:
                    reasons.append(f"{tag}:{mode} expected s values {s_plan}, got {sorted(s_values)}")
                if shape_key == primary_key and name in ("uniform", "hpl") and mode == "FAST":
                    crossovers = dist.get("min_s_fp64")
                    s_star = _nonnegative_int(crossovers.get(mode)) if isinstance(crossovers, dict) else None
                    primary_crossovers[tag] = s_star
                    if s_star is None or s_star > 16 or s_star not in s_values or s_star != find_min_s_reaching_fp64(rows):
                        reasons.append(f"{tag} invalid FAST min_s_fp64={s_star}, expected a verified crossover <= 16")

    if not total_points and not skipped_section:
        reasons.append("total_points=0")
    total_violations = sum(totals[field] for field in SPECTRUM_ZERO_FIELDS if field != "quantized_max_ulp")
    measured_value = None if reasons or skipped_section else total_violations
    reasons.extend(f"{field}={value}" for field, value in totals.items() if value > 0)
    if skipped_section and not reasons:
        return _unavailable_gate(SPECTRUM_THRESHOLD, "spectrum section skipped after RAM preflight")
    return {
        "classification": "gate",
        "status": "failed" if reasons else "passed",
        "measured_value": measured_value,
        "threshold": SPECTRUM_THRESHOLD,
        "meets_target": not reasons,
        "total_points": total_points,
        **totals,
        "primary_crossovers": primary_crossovers,
        "reason": "; ".join(reasons),
    }


def _solver_gate(
    solver: dict,
    protocol: dict,
    fingerprint: object,
    *,
    schema_version: int | None = None,
) -> dict:
    reasons: list[str] = []
    max_bwd = 0.0
    derived_sample_nonfinite_flags = 0
    skipped_section = solver.get("status") == "skipped"
    quick = protocol.get("quick")
    if not isinstance(quick, bool):
        reasons.append("missing or invalid protocol.quick")
    expected_sizes = set(QUICK_SOLVER_SIZES if quick else FULL_SOLVER_SIZES)
    batches = _nonnegative_int(protocol.get("batches"))
    samples_per_batch = _nonnegative_int(protocol.get("samples"))
    if not batches or not samples_per_batch:
        reasons.append("missing or invalid protocol.batches or protocol.samples")

    has_openblas = solver.get("openblas_lapack_available")
    has_gpu_dsyrk = solver.get("gpu_dsyrk_supported")
    if not isinstance(has_openblas, bool) or not isinstance(has_gpu_dsyrk, bool):
        reasons.append("missing or invalid solver capability flags")
    config_plans = _solver_configs(has_openblas=has_openblas is True, has_gpu_dsyrk=has_gpu_dsyrk is True)

    sizes = {}
    for field in ("sizes", "measured_sizes", "skipped_sizes"):
        values = solver.get(field)
        if not isinstance(values, list) or any(not _nonnegative_int(n) for n in values):
            reasons.append(f"missing or invalid solver {field}")
            values = []
        sizes[field] = set(values)
        if len(sizes[field]) != len(values):
            reasons.append(f"duplicate solver {field}")
    measured, skipped = sizes["measured_sizes"], sizes["skipped_sizes"]
    if (
        skipped_section == bool(measured) or measured & skipped
        or sizes["sizes"] != expected_sizes or measured | skipped != expected_sizes
    ):
        reasons.append(f"incomplete solver size coverage for protocol sizes {sorted(expected_sizes)}")

    preflights = solver.get("ram_preflight")
    for n in sorted(measured | skipped):
        preflight = preflights.get(str(n)) if isinstance(preflights, dict) else None
        if n in skipped:
            if not _ram_skip_evidence(
                preflight,
                n,
                kind="solver",
                fingerprint=fingerprint,
                expected_s=16,
                allow_unknown_host_ram=True,
                require_metal_fingerprint=(quick is False),
            ):
                reasons.append(f"solver N={n} invalid RAM skip evidence")
        elif not isinstance(preflight, dict) or preflight.get("status") != "ready":
            reasons.append(f"solver N={n} missing ready RAM preflight")

    for family in ("lu", "cholesky"):
        groups = solver.get(family)
        if not isinstance(groups, dict):
            reasons.append(f"missing or invalid solver {family} groups")
            continue
        if set(groups) != {str(n) for n in expected_sizes}:
            reasons.append(f"solver {family} groups do not match solver sizes")
        for n in sorted(skipped):
            if groups.get(str(n)) != []:
                reasons.append(f"solver {family} N={n} expected empty RAM-skipped group")
        for n in sorted(measured):
            rows = groups.get(str(n))
            if not isinstance(rows, list) or not rows:
                reasons.append(f"solver {family} N={n} missing measured rows")
                continue
            names = {
                row["name"] for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)
            }
            planned_names = config_plans[family].keys()
            if len(names) != len(rows) or names != planned_names:
                reasons.append(
                    f"solver {family} N={n} config coverage mismatch "
                    f"(missing {sorted(planned_names - names)}, unexpected {sorted(names - planned_names)}, "
                    f"{len(rows)} rows for {len(names)} unique names)"
                )
            expected_batches, expected_per_batch = _solver_sample_counts(n, batches or 0, samples_per_batch or 0)
            expected_count = expected_batches * expected_per_batch
            for index, row in enumerate(rows):
                label = f"solver {family} N={n}[{index}]"
                if not isinstance(row, dict) or row.get("status") != "measured" or _nonnegative_int(row.get("N")) != n:
                    reasons.append(f"{label} missing or invalid measured row")
                    continue
                label = f"{label} ({row.get('name')})"
                samples = row.get("samples")
                if row.get("all_samples_info_zero") is not True:
                    reasons.append(f"{label} missing or invalid all_samples_info_zero")
                if not isinstance(samples, list) or not samples:
                    reasons.append(f"{label} missing sample evidence")
                    samples = []
                elif expected_count and len(samples) != expected_count:
                    reasons.append(f"{label} expected {expected_count} samples, got {len(samples)}")
                allow_schema1_samples = (
                    schema_version == PHASE5_LEGACY_SOLVER_SAMPLE_SCHEMA_VERSION
                    and row.get("has_nonfinite_metrics") is False
                    and bool(samples)
                    and all(
                        "has_nonfinite_metrics" not in sample
                        for sample in samples
                        if isinstance(sample, dict)
                    )
                )
                for sample_index, record in enumerate((row, *samples)):
                    rec_label = f"{label} sample {sample_index}" if sample_index else label
                    if not isinstance(record, dict) or _nonnegative_int(record.get("info")) != 0:
                        reasons.append(f"{rec_label} missing or invalid info")
                        continue
                    if sample_index and expected_per_batch:
                        expected_batch = (sample_index - 1) // expected_per_batch
                        if _nonnegative_int(record.get("batch")) != expected_batch:
                            reasons.append(f"{rec_label} missing or invalid batch {expected_batch}")
                    has_nonfinite, derived = _resolve_solver_has_nonfinite_metrics(
                        record,
                        allow_schema1_sample_derivation=bool(sample_index and allow_schema1_samples),
                    )
                    if derived:
                        derived_sample_nonfinite_flags += 1
                    if has_nonfinite is not False:
                        reasons.append(
                            f"{rec_label} missing or invalid has_nonfinite_metrics={has_nonfinite!r}"
                        )
                    for field, limit in SOLVER_METRIC_LIMITS:
                        marker = f"{field}_nonfinite"
                        value = record.get(field)
                        if record.get(marker) is not False:
                            reasons.append(f"{rec_label} missing or invalid {marker}={record.get(marker)!r}")
                        elif not _metric_within_limit(value, limit):
                            reasons.append(f"{rec_label} missing or invalid {field}={value!r}")
                        elif field == "hpl_backward_err":
                            max_bwd = max(max_bwd, float(value))

    if skipped_section and not reasons:
        return _unavailable_gate(SOLVER_THRESHOLD, "solver section skipped after RAM preflight")
    gate = {
        "classification": "gate",
        "status": "failed" if reasons else "passed",
        "measured_value": None if reasons else max_bwd,
        "threshold": SOLVER_THRESHOLD,
        "meets_target": not reasons,
        "reason": "; ".join(reasons[:5]),
    }
    if derived_sample_nonfinite_flags > 0:
        gate["schema_compatibility"] = "schema_v1_derived_sample_has_nonfinite_metrics"
        gate["derived_sample_nonfinite_flags"] = derived_sample_nonfinite_flags
    return gate


def _unavailable_gate(threshold: str, reason: str) -> dict:
    return {
        "classification": "gate",
        "status": "unavailable",
        "measured_value": None,
        "threshold": threshold,
        "meets_target": None,
        "reason": reason,
    }


def classify_phase5_gates(result: dict) -> dict:
    """Summarize Phase 5 numerical verification gates across spectrum, solver, and energy."""
    if not isinstance(result, dict):
        result = {}
    sections = result.get("sections") if isinstance(result.get("sections"), dict) else {}
    gates: dict[str, dict] = {}

    protocol = result.get("protocol")
    protocol = protocol if isinstance(protocol, dict) else {}
    quick = protocol.get("quick")
    quick = quick if isinstance(quick, bool) else None
    requested = protocol.get("sections")
    raw_fingerprint = result.get("fingerprint")
    fingerprint = raw_fingerprint if isinstance(raw_fingerprint, dict) else {}
    schema_version = _nonnegative_int(result.get("schema_version"))
    valid_sections = (
        isinstance(requested, list) and bool(requested)
        and all(isinstance(section, str) and section in VALID_SECTIONS for section in requested)
        and len(set(requested)) == len(requested)
    )

    for section, classifier, threshold in (
        ("spectrum", lambda spec: _spectrum_gate(spec, quick, fingerprint), SPECTRUM_THRESHOLD),
        (
            "solver",
            lambda solver: _solver_gate(solver, protocol, fingerprint, schema_version=schema_version),
            SOLVER_THRESHOLD,
        ),
    ):
        record = sections.get(section)
        record = record if isinstance(record, dict) else {}
        status = record.get("status")
        reason = record.get("reason")
        if valid_sections and section not in requested and section not in sections:
            gate = _unavailable_gate(threshold, f"{section} section not requested")
        elif valid_sections and section in requested and status in ("measured", "skipped"):
            gate = classifier(record)
        elif (
            valid_sections and section in requested and section == "solver"
            and status == "unavailable" and reason in SOLVER_UNAVAILABLE_REASONS
        ):
            gate = _unavailable_gate(threshold, reason)
        else:
            gate = {
                "classification": "gate",
                "status": "failed",
                "measured_value": None,
                "threshold": threshold,
                "meets_target": False,
                "reason": (
                    f"missing or invalid requested {section} section"
                    if valid_sections else "missing or invalid protocol.sections"
                ),
            }
        gates[f"{section}_numerics"] = gate

    # 3) Energy: diagnostic telemetry completeness
    energy = sections.get("energy") if isinstance(sections.get("energy"), dict) else {}
    if energy.get("status") == "measured":
        raw_energy_shapes = energy.get("shapes")
        energy_shapes = raw_energy_shapes if isinstance(raw_energy_shapes, dict) else {}
        expected_energy_shapes = QUICK_ENERGY_SHAPES if quick is True else FULL_ENERGY_SHAPES
        missing_required: list[str] = []
        for n in expected_energy_shapes:
            s_rec = energy_shapes.get(str(n))
            if isinstance(s_rec, dict) and s_rec.get("status") == "skipped":
                preflight = s_rec.get("ram_preflight")
                if (
                    isinstance(preflight, dict)
                    and preflight.get("status") == "skipped"
                    and isinstance(preflight.get("reasons"), list)
                    and bool(preflight["reasons"])
                    and s_rec.get("workloads") == []
                ):
                    continue
            measured_names: set[str] = set()
            if (
                isinstance(s_rec, dict)
                and s_rec.get("status") == "measured"
                and isinstance(s_rec.get("workloads"), list)
            ):
                for wk in s_rec["workloads"]:
                    if isinstance(wk, dict) and wk.get("status") == "measured":
                        wk_name = wk.get("workload")
                        if isinstance(wk_name, str) and wk_name:
                            measured_names.add(wk_name)
            for req_name in REQUIRED_ENERGY_WORKLOADS:
                if req_name not in measured_names:
                    missing_required.append(f"{n}:{req_name}")

        wk_all = [
            wk
            for s_rec in energy_shapes.values()
            if isinstance(s_rec, dict) and isinstance(s_rec.get("workloads"), list)
            for wk in s_rec["workloads"]
            if isinstance(wk, dict) and wk.get("status") == "measured"
        ]
        expected_total = len(wk_all) + len(missing_required)
        with_soc = sum(
            1
            for wk in wk_all
            if wk.get("soc_package_status") != "incomplete_cpu_rail"
            and _finite_float(wk.get("soc_package_gflops_per_w")) is not None
        )
        with_smc = sum(
            1
            for wk in wk_all
            if _finite_float(wk.get("whole_machine_gflops_per_w")) is not None
            or _finite_float(wk.get("whole_machine_confirmed_gflops_per_w")) is not None
        )
        incomplete_cpu = sum(
            1 for wk in wk_all if wk.get("soc_package_status") == "incomplete_cpu_rail"
        )
        energy_reasons: list[str] = []
        if missing_required:
            energy_reasons.append(f"missing required energy workloads: {', '.join(missing_required)}")
        if incomplete_cpu > 0:
            energy_reasons.append(f"incomplete_cpu_rail on {incomplete_cpu}/{expected_total} workloads")
        if with_soc == 0 and with_smc == 0:
            energy_reasons.append("power sampler unavailable or disabled")
        gates["energy_telemetry"] = {
            "classification": "diagnostic",
            "status": "diagnostic",
            "measured_value": f"{with_soc}/{expected_total} with SoC power, {with_smc}/{expected_total} with SMC",
            "threshold": "dual-domain mactop telemetry (SoC package + SMC)",
            "meets_target": (with_soc > 0) and (not missing_required),
            "incomplete_cpu_rail_count": incomplete_cpu,
            "missing_required_workloads": missing_required,
            "reason": "; ".join(energy_reasons),
        }
    else:
        gates["energy_telemetry"] = {
            "classification": "diagnostic",
            "status": "unavailable",
            "measured_value": None,
            "threshold": "dual-domain mactop telemetry (SoC package + SMC)",
            "meets_target": None,
            "reason": "energy section not measured",
        }

    any_failed = any(g.get("classification") == "gate" and g.get("status") == "failed" for g in gates.values())
    return {
        "is_apple10": is_apple10_device(fingerprint),
        "any_gate_failed": any_failed,
        "overall_passed": not any_failed,
        "checks": gates,
    }


def render_markdown(result: dict) -> str:
    """Render a clean, reproducible Phase 5 Markdown summary report."""
    if not isinstance(result, dict):
        result = {}
    fp = result.get("fingerprint") if isinstance(result.get("fingerprint"), dict) else {}
    metal = fp.get("metal") if isinstance(fp.get("metal"), dict) else {}
    src = result.get("source") if isinstance(result.get("source"), dict) else {}
    proto = result.get("protocol") if isinstance(result.get("protocol"), dict) else {}
    sections = result.get("sections") if isinstance(result.get("sections"), dict) else {}
    gates = result.get("gates") if isinstance(result.get("gates"), dict) else {}
    figures = result.get("figures") if isinstance(result.get("figures"), dict) else {}

    brand = fp.get("cpu_brand", "Unknown")
    mode_tag = "Quick Smoke" if proto.get("quick") else "Full Suite"
    mem_bytes = _finite_float(fp.get("mem_bytes")) or 0.0
    proto_sections = proto.get("sections") if isinstance(proto.get("sections"), list) else []
    lines: list[str] = [
        f"# Metal-Ozaki-FP64 Phase 5 Report — {brand} ({mode_tag})",
        "",
        "## Hardware & Protocol Fingerprint",
        "",
        f"- **CPU / SoC**: `{brand}` (`ncpu={fp.get('ncpu')}`, RAM `{_fmt_num(mem_bytes / 2**30, 1)} GiB`)",
        f"- **GPU**: `{metal.get('name')}` (`gpu_core_count={metal.get('gpu_core_count')}`, `apple10={metal.get('apple10')}`, `active_tile={metal.get('active_tile')}`, `max_safe_k_block={metal.get('max_safe_k_block')}`)",
        f"- **OS / Toolchain**: macOS `{fp.get('macos_version')}` (`{fp.get('macos_build')}`), SDK `{fp.get('sdk_version')}`, `{fp.get('clang_version')}`",
        f"- **Source / Binary**: git `{src.get('git_short_sha') or src.get('git_sha')}`, `libmetal_ozaki.dylib` SHA256 `{(src.get('metal_library_sha256') or 'n/a')[:16]}...`",
        f"- **Protocol**: `quick={proto.get('quick')}`, `batches={proto.get('batches')}` (ABBA), `samples={proto.get('samples')}`, `warmups={proto.get('warmups')}`, `energy_seconds={proto.get('energy_seconds')}`, `sections={','.join(str(s) for s in proto_sections)}`",
        "",
        "## Gate Summary",
        "",
        "| Check | Class | Status | Measured | Threshold | Notes |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for name, g in (gates.get("checks") or {}).items():
        lines.append(
            f"| `{name}` | `{g.get('classification')}` | `{g.get('status')}` | "
            f"{g.get('measured_value') if g.get('measured_value') is not None else '—'} | "
            f"{g.get('threshold')} | {g.get('reason', '')} |"
        )

    # Section 1: Spectrum
    spec = sections.get("spectrum")
    if isinstance(spec, dict):
        lines += ["", "## Section 1 — Precision-Throughput Pareto Spectrum (`spectrum`)", ""]
        for shape_key, s_rec in (spec.get("shapes") or {}).items():
            lines += [f"### Shape `{shape_key}^3` (`status={s_rec.get('status')}`)", ""]
            if s_rec.get("status") != "measured":
                lines.append("Skipped: " + "; ".join(s_rec.get("reasons") or ["insufficient memory"]))
                lines.append("")
                continue
            lines += [
                "| Distribution | Native FP64 `err_elem` | `s*` FAST (FP64) | `s*` ACCU (FP64) | `s*` FAST (<=1 ULP) | `s*` ACCU (<=1 ULP) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for d_key, d_rec in (s_rec.get("distributions") or {}).items():
                nat = d_rec.get("native_fp64") or {}
                ms = d_rec.get("min_s_fp64") or {}
                mu = d_rec.get("min_s_ulp_le_1") or {}
                lines.append(
                    f"| `{d_key}` ({d_rec.get('label')}) | {_fmt_sci(nat.get('err_elem'))} | "
                    f"{ms.get('FAST') if ms.get('FAST') is not None else '—'} | "
                    f"{ms.get('ACCU') if ms.get('ACCU') is not None else '—'} | "
                    f"{mu.get('FAST') if mu.get('FAST') is not None else '—'} | "
                    f"{mu.get('ACCU') if mu.get('ACCU') is not None else '—'} |"
                )
            lines += [
                "",
                "| Dist | Mode | `s` | Median ms | TFLOPS | `err_elem` | `max_ulp` | Quant Max ULP | Meets FP64 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for d_key, d_rec in (s_rec.get("distributions") or {}).items():
                for mode_name in ("FAST", "ACCU"):
                    for row in (d_rec.get("modes") or {}).get(mode_name, []):
                        lines.append(
                            f"| `{d_key}` | `{mode_name}` | {row.get('s')} | {_fmt_num(row.get('median_ms'))} | "
                            f"{_fmt_num(row.get('tflops'))} | {_fmt_sci(row.get('err_elem'))} | "
                            f"{row.get('max_ulp')} | {row.get('quantized_max_ulp')} | `{row.get('meets_fp64')}` |"
                        )
            lines.append("")

    # Section 2: Solver
    solver = sections.get("solver")
    if isinstance(solver, dict):
        lines += ["", "## Section 2 — Large-N Hybrid Solver Scaling (`solver`)", ""]
        if solver.get("status") != "measured":
            lines.append(f"Status: `{solver.get('status')}` — {solver.get('reason', '')}")
        else:
            lines.append(
                f"`s={solver.get('s')}`, `gpu_dsyrk_supported={solver.get('gpu_dsyrk_supported')}`, "
                f"`measured_sizes={solver.get('measured_sizes')}`, `skipped_sizes={solver.get('skipped_sizes')}`."
            )
            for title, bucket in (("Hybrid LU (`dgetrf` + `dgetrs`)", solver.get("lu") or {}),
                                  ("Hybrid Cholesky (`dpotrf` + `dpotrs`)", solver.get("cholesky") or {})):
                lines += [
                    "",
                    f"### {title}",
                    "",
                    "| `N` | Config | `nb` | Total ms | GFLOPS | `info` | NoCopy | HPL Bwd Err | `factor_res` |",
                    "| ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
                ]
                for n_key, rows in bucket.items():
                    if not rows:
                        pf = (solver.get("ram_preflight") or {}).get(n_key, {})
                        reason = "; ".join(pf.get("reasons") or ["skipped"])
                        lines.append(f"| {n_key} | *(skipped)* | — | — | — | — | — | — | {reason} |")
                        continue
                    for r in rows:
                        lines.append(
                            f"| {n_key} | `{r.get('name')}` | {r.get('nb')} | {_fmt_num(r.get('total_ms'))} | "
                            f"{_fmt_num(r.get('gflops'), 1)} | {r.get('info')} | `{r.get('nocopy_active')}` | "
                            f"{_fmt_num(r.get('hpl_backward_err'), 4)} | {_fmt_sci(r.get('factor_res'))} |"
                        )

    # Section 3: Energy
    energy = sections.get("energy")
    if isinstance(energy, dict):
        lines += ["", "## Section 3 — Dual-Domain `mactop` Energy Comparison (`energy`)", ""]
        if energy.get("status") != "measured":
            lines.append(f"Status: `{energy.get('status')}`")
        else:
            lines += [
                "| Shape | Workload | Window GFLOPS | SoC Pkg W | SoC GFLOPS/W | SMC W (Confirmed) | SMC GFLOPS/W | Confirmed Ratio | GPU/CPU/DRAM W | Thermal |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
            energy_shapes_md = energy.get("shapes") if isinstance(energy.get("shapes"), dict) else {}
            for shape_key, s_rec in energy_shapes_md.items():
                if not isinstance(s_rec, dict):
                    continue
                if s_rec.get("status") != "measured":
                    lines.append(
                        f"| `{shape_key}^3` | *(skipped)* | — | — | — | — | — | — | — | "
                        f"{'; '.join(s_rec.get('reasons') or [])} |"
                    )
                    continue
                workloads_md = s_rec.get("workloads") if isinstance(s_rec.get("workloads"), list) else []
                for wk in workloads_md:
                    if not isinstance(wk, dict):
                        continue
                    if wk.get("status") != "measured":
                        lines.append(f"| `{shape_key}^3` | `{wk.get('workload')}` | — | — | — | — | — | — | — | `{wk.get('status')}` |")
                        continue
                    soc_incomplete = (
                        wk.get("soc_package_status") == "incomplete_cpu_rail"
                        or (
                            isinstance(wk.get("power"), dict)
                            and wk["power"].get("soc_package_status") == "incomplete_cpu_rail"
                        )
                    )
                    soc_w_val = None if soc_incomplete else _finite_float(wk.get("soc_package_w"))
                    soc_eff_val = None if soc_incomplete else _finite_float(wk.get("soc_package_gflops_per_w"))
                    soc_w_str = (
                        "n/a (incomplete_cpu_rail)"
                        if soc_incomplete
                        else ("n/a" if soc_w_val is None else _fmt_num(soc_w_val, 2))
                    )
                    soc_eff_str = "n/a" if soc_eff_val is None else _fmt_num(soc_eff_val, 2)
                    smc_w = _finite_float(wk.get("whole_machine_w"))
                    if smc_w is None:
                        smc_w = _finite_float(wk.get("whole_machine_confirmed_mean_w"))
                    smc_eff = _finite_float(wk.get("whole_machine_gflops_per_w"))
                    if smc_eff is None:
                        smc_eff = _finite_float(wk.get("whole_machine_confirmed_gflops_per_w"))
                    rails = f"{_fmt_num(wk.get('gpu_mean_w'), 1)}/{_fmt_num(wk.get('cpu_mean_w'), 1)}/{_fmt_num(wk.get('dram_mean_w'), 1)}"
                    therm = f"{wk.get('thermal_before')} -> {wk.get('thermal_after')}"
                    ratio_f = _finite_float(wk.get("whole_machine_confirmed_ratio"))
                    ratio_str = f"{ratio_f * 100.0:.1f}%" if ratio_f is not None else "—"
                    lines.append(
                        f"| `{shape_key}^3` | `{wk.get('workload')}` | {_fmt_num(wk.get('window_gflops'), 1)} | "
                        f"{soc_w_str} | {soc_eff_str} | "
                        f"{_fmt_num(smc_w, 2)} | {_fmt_num(smc_eff, 2)} | {ratio_str} | `{rails}` | `{therm}` |"
                    )

    if figures:
        lines += ["", "## Publication Figures", ""]
        for key, rel_path in figures.items():
            lines.append(f"- `{key}`: `{rel_path}`")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & main entrypoint
# ---------------------------------------------------------------------------


def _parse_sections(raw: str, parser: argparse.ArgumentParser) -> list[str]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        parser.error("--sections must specify at least one section from: " + ",".join(VALID_SECTIONS))
    seen: list[str] = []
    for item in parts:
        if item not in VALID_SECTIONS:
            parser.error(
                f"Unknown section {item!r}; choose comma-separated subset of {','.join(VALID_SECTIONS)}"
            )
        if item not in seen:
            seen.append(item)
    return seen


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--sections",
        type=str,
        default=",".join(VALID_SECTIONS),
        help="Comma-separated subset of spectrum,solver,energy (default: all three)",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode with scaled-down shapes and 5s energy")
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help="Optional path for advisory fcntl.flock serialization (e.g. /tmp/m5_pro_bench.lock)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--energy-seconds", type=float, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--no-power", action="store_true", help="Disable mactop/powermetrics sampling")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating SVG figures")
    parser.add_argument("--no-write", action="store_true", help="Run without writing JSON/MD/SVG artifacts")

    args = parser.parse_args(argv)
    args.sections = _parse_sections(args.sections, parser)
    args.batches = args.batches if args.batches is not None else (1 if args.quick else 2)
    args.samples = args.samples if args.samples is not None else (1 if args.quick else 3)
    args.energy_seconds = (
        args.energy_seconds
        if args.energy_seconds is not None
        else (QUICK_ENERGY_SECONDS if args.quick else FULL_ENERGY_SECONDS)
    )
    if args.batches < 1:
        parser.error("--batches must be >= 1")
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    if args.warmups < 0:
        parser.error("--warmups must be >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    if not math.isfinite(args.energy_seconds) or args.energy_seconds <= 0.0:
        parser.error("--energy-seconds must be finite and > 0")
    return args


def run_phase5(args: argparse.Namespace) -> tuple[dict, str, int]:
    """Execute the configured Phase 5 sections under optional advisory lock."""
    with advisory_lock(args.lock_file):
        started = datetime.now(timezone.utc).isoformat()
        build_dir = args.build_dir.resolve()
        os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
        os.environ["OZAKI_BUILD_DIR"] = str(build_dir)

        if not metal_is_available() or not metal_has_phase4_blas():
            raise RuntimeError(
                f"Metal Phase 4/5 BLAS unavailable in {build_dir}; ensure Metal is accessible and `make build` ran."
            )

        with MetalContext() as probe_ctx:
            fp, source = collect_fingerprint(build_dir, ctx=probe_ctx)

        slug = chip_slug(fp)
        apple10 = is_apple10_device(fp)
        protocol = {
            "quick": bool(args.quick),
            "sections": list(args.sections),
            "seed": int(args.seed),
            "batches": int(args.batches),
            "samples": int(args.samples),
            "warmups": int(args.warmups),
            "energy_seconds": float(args.energy_seconds),
            "power_enabled": not bool(args.no_power),
            "lock_used": args.lock_file is not None,
            "order_protocol": "ABBA",
        }

        sections_out: dict[str, dict] = {}
        for sec in args.sections:
            print(f"[phase5] running section '{sec}' (quick={args.quick})...", flush=True)
            if sec == "spectrum":
                sections_out["spectrum"] = run_section_spectrum(
                    quick=args.quick,
                    seed=args.seed,
                    batches=args.batches,
                    samples=args.samples,
                    warmups=args.warmups,
                    fingerprint=fp,
                )
            elif sec == "solver":
                sections_out["solver"] = run_section_solver(
                    quick=args.quick,
                    seed=args.seed,
                    batches=args.batches,
                    samples=args.samples,
                    warmups=args.warmups,
                    fingerprint=fp,
                )
            elif sec == "energy":
                sections_out["energy"] = run_section_energy(
                    quick=args.quick,
                    seed=args.seed,
                    warmups=args.warmups,
                    energy_seconds=args.energy_seconds,
                    no_power=args.no_power,
                    build_dir=build_dir,
                    fingerprint=fp,
                )

        result = _sanitize_json(
            {
                "schema_version": PHASE5_SCHEMA_VERSION,
                "phase": "phase5",
                "platform": slug,
                "is_apple10": apple10,
                "started_at_utc": started,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "source": source,
                "fingerprint": fp,
                "protocol": protocol,
                "sections": sections_out,
                "figures": {},
            }
        )
        result["gates"] = _sanitize_json(classify_phase5_gates(result))

        artifact_suffix = phase5_artifact_suffix(result)
        artifact_stem = f"{slug}_phase5_acceptance{artifact_suffix}"
        if not args.no_write:
            out_dir = args.out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            fig_items: list[tuple[Path, str]] = []
            if not args.no_plots:
                fig_dir = args.figures_dir or (out_dir / "figures")
                _, planned_figs = plan_phase5_figures(result, fig_dir)
                result["figures"] = {k: _portable_path(p) for k, (p, _) in planned_figs.items()}
                fig_items = list(planned_figs.values())
            markdown = render_markdown(result)
            json_path = out_dir / f"{artifact_stem}.json"
            md_path = out_dir / f"{artifact_stem}.md"
            json_text = json.dumps(result, indent=2, allow_nan=False) + "\n"
            write_file_bundle(
                [*fig_items, (json_path, json_text), (md_path, markdown)],
                lock_path=json_path.with_name(f".{json_path.name}.lock"),
            )
            print(f"[phase5] wrote {json_path} and {md_path}", flush=True)
        else:
            markdown = render_markdown(result)
            print(f"[phase5] --no-write active; skipped writing {artifact_stem}.{{json,md}}", flush=True)

        exit_code = 1 if result["gates"]["any_gate_failed"] else 0
        return result, markdown, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    args = parse_args(argv)
    _, _, exit_code = run_phase5(args)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
