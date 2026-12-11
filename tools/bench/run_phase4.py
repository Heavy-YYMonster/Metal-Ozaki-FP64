"""Phase 4 acceptance, M2 daily short-suite, breakeven, and hybrid solver runner."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter_ns, sleep
from typing import TypeVar

import numpy as np

from _atomic_io import write_report_pair
from metal_ozaki._lib import (
    OZAKI_CRT_LIMB16,
    OZAKI_SCALE_FAST,
    ModuliTable,
    _discover_openblas_dylib,
)
from metal_ozaki.api import lib as core_lib, moduli_table
from metal_ozaki.metal import MetalContext, metal_has_phase4_blas, metal_is_available
from py_oracle import STANDARD_MODULI, f64_bits, ozaki_blas_exact_python
from run_phase0 import get_fingerprint
from run_phase3_reference import sample_coordinates
from run_phase3_telemetry import command_text, write_atomic


SEED = 523610
PHASE4_SCHEMA_VERSION = 2
VALID_SECTIONS = ("coeff", "layout", "breakeven", "solver")

# M5 Pro formal acceptance thresholds (classified "diagnostic" on pre-Apple10, "gate" on Apple10+)
M5_TFLOPS_THRESHOLD = 2.5
M5_OVERHEAD_PCT_THRESHOLD = 15.0
M5_BREAKEVEN_MAX_N = 1024
SOLVER_HPL_BACKWARD_ERR_LIMIT = 16.0
SOLVER_FACTOR_RES_LIMIT = 1e-12

# Full formal acceptance completeness contracts
FULL_COEFF_SHAPE = [4096, 4096, 4096]
FULL_LAYOUT_SHAPE = [2048, 2048, 2048]
FULL_BREAKEVEN_SIZES = [128, 256, 512, 1024, 2048, 4096]
QUICK_BREAKEVEN_SIZES = [128, 256, 512, 1024]
BREAKEVEN_COLD_IDLE_MS = 700
FULL_SOLVER_SIZES = [1024, 2048]
FULL_SOLVER_NB_VALUES = [64, 128, 256, 512]
GEOMETRY_FIELDS: tuple[str, ...] = (
    "effective_k_block",
    "k_block_count",
    "tile_m",
    "tile_n",
    "tile_simdgroups",
    "panel_rows",
    "tile_swizzle_log2",
)
SOLVER_METRIC_FIELDS: tuple[str, ...] = (
    "rel_res_inf",
    "rel_res_2",
    "hpl_backward_err",
    "factor_res",
)

T = TypeVar("T")


@dataclass(frozen=True)
class CoeffCase:
    name: str
    alpha: float
    beta: float
    description: str


COEFF_CASES: tuple[CoeffCase, ...] = (
    CoeffCase("alpha_1_beta_0", 1.0, 0.0, "Phase 3.2 regression check (alpha=1, beta=0)"),
    CoeffCase("alpha_neg1_beta_0", -1.0, 0.0, "Power-of-two fast path (alpha=-1, beta=0)"),
    CoeffCase("alpha_1p5_beta_0", 1.5, 0.0, "Short odd mantissa (alpha=1.5, beta=0)"),
    CoeffCase("alpha_0p1_beta_0", 0.1, 0.0, "Full 53-bit odd mantissa (alpha=0.1, beta=0)"),
    CoeffCase("alpha_neg1_beta_1", -1.0, 1.0, "LU/Cholesky trailing update (alpha=-1, beta=1)"),
)

COEFF_AUDIT_CASES: tuple[tuple[str, float, float], ...] = (
    ("alpha_0p1_beta_0", 0.1, 0.0),
    ("alpha_neg1_beta_1", -1.0, 1.0),
)
COEFF_AUDIT_S_VALUES: tuple[int, ...] = (14, 16)

LAYOUT_ORDERS: tuple[tuple[str, str], ...] = (
    ("RowMajor", "C"),
    ("ColMajor", "F"),
)
LAYOUT_TRANS: tuple[tuple[str, bool, bool], ...] = (
    ("NN", False, False),
    ("NT", False, True),
    ("TN", True, False),
    ("TT", True, True),
)
SWIZZLE_LOG2_VALUES: tuple[int, ...] = (0, 2, 3)


def _page_size() -> int:
    try:
        ps = int(os.sysconf("SC_PAGESIZE"))
        if ps > 0:
            return ps
    except (AttributeError, OSError, ValueError):
        pass
    return 16384


def alloc_page_aligned(shape: tuple[int, ...], dtype=np.float64, order: str = "C") -> np.ndarray:
    """Allocate a contiguous NumPy array aligned to the host VM page boundary for NoCopy."""
    if order not in ("C", "F"):
        raise ValueError(f"order must be 'C' or 'F', got {order!r}")
    dt = np.dtype(dtype)
    nelems = int(math.prod(shape))
    nbytes = nelems * dt.itemsize
    ps = _page_size()
    if nbytes == 0:
        return np.empty(shape, dtype=dt, order=order)
    raw = np.empty(nbytes + ps, dtype=np.uint8)
    addr = int(raw.ctypes.data)
    offset = (-addr) % ps
    view = raw[offset : offset + nbytes]
    return np.ndarray(shape, dtype=dt, buffer=view, order=order)


def make_page_aligned_uniform(
    shape: tuple[int, int],
    rng: np.random.Generator,
    order: str = "C",
) -> np.ndarray:
    """Fill a page-aligned float64 matrix with U[-1, 1) values matching Phase 3 inputs."""
    arr = alloc_page_aligned(shape, dtype=np.float64, order=order)
    # Generate in canonical row-major order so logical values match across C and F layouts.
    tmp = rng.random(shape, dtype=np.float64)
    tmp *= 2.0
    tmp -= 1.0
    np.copyto(arr, tmp)
    return arr


def abba_order(items: Sequence[T], batch_index: int) -> list[T]:
    """Return forward order on even batches and reversed order on odd batches (ABBA)."""
    if isinstance(batch_index, bool) or not isinstance(batch_index, (int, np.integer)):
        raise TypeError(f"batch_index must be an int, got {type(batch_index).__name__}")
    idx = int(batch_index)
    if idx < 0:
        raise ValueError(f"batch_index must be nonnegative, got {idx}")
    seq = list(items)
    return seq if idx % 2 == 0 else list(reversed(seq))


def abba_schedule(items: Sequence[T], batches: int) -> list[tuple[int, list[T]]]:
    """Build a list of (batch_index, ordered_items) following interleaved ABBA order."""
    if isinstance(batches, bool) or not isinstance(batches, (int, np.integer)):
        raise TypeError(f"batches must be an int, got {type(batches).__name__}")
    count = int(batches)
    if count < 1:
        raise ValueError(f"batches must be >= 1, got {count}")
    return [(b, abba_order(items, b)) for b in range(count)]


_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _strict_nonneg_int(value: object) -> int | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None
    iv = int(value)
    return iv if iv >= 0 else None


def _is_valid_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX_RE.match(value))


def _positive_ms(value) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            fv = float(value)
        except OverflowError:
            return None
        if math.isfinite(fv) and fv > 0.0:
            return fv
    return None


def _finite_float(value) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            fv = float(value)
        except OverflowError:
            return None
        if math.isfinite(fv):
            return fv
    return None


def _is_nonfinite_value(value) -> bool:
    """Return True iff value was explicitly supplied (not None) and is non-finite or non-numeric."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return not math.isfinite(float(value))
        except OverflowError:
            return True
    return True


def summarize_ms(values: Sequence[float | None]) -> dict | None:
    clean = [fv for v in values if (fv := _positive_ms(v)) is not None]
    if not clean:
        return None
    p10, median, p90 = np.quantile(clean, [0.10, 0.50, 0.90])
    return {
        "median_ms": float(median),
        "p10_ms": float(p10),
        "p90_ms": float(p90),
        "min_ms": float(min(clean)),
        "max_ms": float(max(clean)),
        "sample_count": len(clean),
    }


def _portable_path(path: Path | str | None) -> str | None:
    """Prefer repo-relative paths and omit home directories from archived reports."""
    if path is None:
        return None
    p = Path(path)
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return str(p.resolve().relative_to(repo_root))
    except Exception:
        pass
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return p.name if not {"Users", "home"}.isdisjoint(p.parts[1:-1]) else str(p)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _sha256_canonical_f64(arr: np.ndarray) -> str:
    """Hash a 2D float64 matrix in canonical RowMajor (C-order) IEEE-754 bit representation."""
    canon = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(memoryview(canon).cast("B")).hexdigest()


def _ulp_distance(x: float, y: float) -> int | None:
    if not (math.isfinite(x) and math.isfinite(y)):
        if math.isinf(x) and math.isinf(y) and x == y:
            return 0
        return None
    sign = 1 << 63

    def ordered(val: float) -> int:
        bits = f64_bits(val)
        return sign - (bits & (sign - 1)) if (bits & sign) else sign + bits

    return abs(ordered(x) - ordered(y))


def _sanitize_json(obj):
    """Ensure strict JSON serialization (no NaN/Inf) while preserving structure."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, text)


def chip_slug(fingerprint: dict | None) -> str:
    """Derive a clean filename prefix (e.g. 'm2', 'm5_pro') from the hardware fingerprint."""
    fp = fingerprint if isinstance(fingerprint, dict) else {}
    metal = fp.get("metal") if isinstance(fp.get("metal"), dict) else {}
    raw = str(
        fp.get("cpu_brand")
        or metal.get("name")
        or fp.get("machdep.cpu.brand_string")
        or "host"
    ).strip()
    lower = raw.lower()
    if lower.startswith("apple "):
        lower = lower[len("apple ") :]
    slug = re.sub(r"[^a-z0-9]+", "_", lower).strip("_")
    return slug or "host"


def is_apple10_device(fingerprint: dict | None) -> bool:
    """Return True if the fingerprint identifies an Apple10 (M5+) GPU family."""
    fp = fingerprint if isinstance(fingerprint, dict) else {}
    metal = fp.get("metal") if isinstance(fp.get("metal"), dict) else {}
    if "apple10" in metal and metal["apple10"] is not None:
        return bool(metal["apple10"])
    brand = str(
        fp.get("cpu_brand")
        or metal.get("name")
        or fp.get("machdep.cpu.brand_string")
        or ""
    ).lower()
    return bool(re.search(r"\bm5\b", brand))


def collect_fingerprint(build_dir: Path, ctx: MetalContext | None = None) -> tuple[dict, dict]:
    """Collect normalized hardware/software fingerprint and source/library hashes."""
    raw_fp = get_fingerprint(build_dir, os.environ.copy())
    if not isinstance(raw_fp, dict):
        raw_fp = {}

    raw_metal = raw_fp.get("metal") if isinstance(raw_fp.get("metal"), dict) else {}
    metal = {
        "available": bool(raw_metal.get("available", False)),
        "name": raw_metal.get("name"),
        "unified_memory": raw_metal.get("unified_memory"),
        "gpu_core_count": raw_metal.get("gpu_core_count"),
        "recommended_max_working_set_bytes": raw_metal.get("recommended_max_working_set_bytes"),
        "apple8": raw_metal.get("apple8"),
        "apple9": raw_metal.get("apple9"),
        "apple10": raw_metal.get("apple10"),
        "metal4": raw_metal.get("metal4"),
        "power_source": raw_metal.get("power_source", "unknown"),
        "low_power_mode": raw_metal.get("low_power_mode"),
        "thermal_state": raw_metal.get("thermal_state", "unknown"),
    }

    if ctx is not None:
        metal["available"] = True
        if not metal.get("name"):
            metal["name"] = ctx.device_name
        sm, sn, nsg = ctx.active_tile
        metal["active_tile"] = [int(sm), int(sn), int(nsg)]
        metal["max_safe_k_block"] = int(ctx.max_safe_k_block)
        metal["int8_lowbit_exact_gt24"] = bool(ctx.int8_lowbit_exact_gt24)
        limits = ctx.memory_limits
        metal["max_buffer_length_bytes"] = int(limits["max_buffer_length_bytes"])
        if not metal.get("recommended_max_working_set_bytes"):
            metal["recommended_max_working_set_bytes"] = int(limits["recommended_working_set_bytes"])

    def _opt_int(val) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    fp = {
        "cpu_brand": raw_fp.get("cpu_brand") or raw_fp.get("machdep.cpu.brand_string") or "unknown",
        "ncpu": _opt_int(raw_fp.get("ncpu", raw_fp.get("hw.ncpu"))),
        "perflevel0_cpus": _opt_int(raw_fp.get("perflevel0_cpus", raw_fp.get("hw.perflevel0.physicalcpu"))),
        "perflevel1_cpus": _opt_int(raw_fp.get("perflevel1_cpus", raw_fp.get("hw.perflevel1.physicalcpu"))),
        "perflevel2_cpus": _opt_int(raw_fp.get("perflevel2_cpus")),
        "mem_bytes": _opt_int(raw_fp.get("mem_bytes", raw_fp.get("hw.memsize"))),
        "macos_version": raw_fp.get("macos_version") or raw_fp.get("kern.osproductversion") or "unknown",
        "macos_build": raw_fp.get("macos_build") or raw_fp.get("kern.osversion") or "unknown",
        "sdk_version": raw_fp.get("sdk_version"),
        "clang_version": raw_fp.get("clang_version"),
        "metal": metal,
    }

    shader_override = os.environ.get("OZAKI_SHADER_DIR")
    shader_candidates = [Path(shader_override)] if shader_override else []
    shader_candidates += [Path("csrc/metal/shaders"), Path(__file__).resolve().parents[2] / "csrc/metal/shaders"]
    shader_dir = next((p for p in shader_candidates if (p / "ozaki_gemm_mpp.metal").is_file()), shader_candidates[-1])
    shader_sources = [*sorted(shader_dir.glob("*.metal")), shader_dir.parent / "ozaki_metal_shared.h"]

    metal_dylib = build_dir / "libmetal_ozaki.dylib"
    core_dylib = build_dir / "libmetal_ozaki_core.dylib"
    git_sha = command_text(["git", "rev-parse", "HEAD"])
    source = {
        "git_sha": git_sha,
        "commit": git_sha,
        "git_short_sha": command_text(["git", "rev-parse", "--short", "HEAD"]),
        "tracked_changes": command_text(["git", "status", "--short", "--untracked-files=no"]),
        "build_dir": _portable_path(build_dir),
        "metal_library_path": _portable_path(metal_dylib),
        "metal_library_sha256": _sha256_file(metal_dylib),
        "core_library_sha256": _sha256_file(core_dylib),
        "shader_directory": _portable_path(shader_dir) if shader_dir.exists() else None,
        "shaders_sha256": {p.name: _sha256_file(p) for p in shader_sources if p.is_file()},
    }
    return fp, source


def _openblas_lapack_available() -> bool:
    """Return True if libmetal_ozaki.dylib reports LP64 OpenBLAS LAPACK symbols available."""
    try:
        from metal_ozaki.metal import metal_lib

        mlib = metal_lib()
        if hasattr(mlib, "ozaki_cpu_openblas_has_lapack"):
            return bool(mlib.ozaki_cpu_openblas_has_lapack())
    except (FileNotFoundError, OSError):
        pass
    return False


def _compute_fast_shifts_for_indices(
    A: np.ndarray,
    B: np.ndarray,
    row_indices: Sequence[int],
    col_indices: Sequence[int],
    s: int,
) -> tuple[dict[int, int], dict[int, int]]:
    """Compute exact C11/GPU FAST shifts mu[i] and nu[j] for the requested rows and columns."""
    tbl = moduli_table(s)
    clib = core_lib()
    has_c_shift = hasattr(clib, "ozaki_scaling_log2_budget") and hasattr(clib, "ozaki_fast_shift_vector")
    if has_c_shift:
        budget_fn = clib.ozaki_scaling_log2_budget
        budget_fn.argtypes = [ctypes.POINTER(ModuliTable)]
        budget_fn.restype = ctypes.c_double
        shift_fn = clib.ozaki_fast_shift_vector
        shift_fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_double]
        shift_fn.restype = ctypes.c_int32
        log2_budget = float(budget_fn(ctypes.byref(tbl)))
    else:
        nlimbs = int(tbl.M_half_nlimbs)
        start = max(0, nlimbs - 5)
        m_half = 0.0
        for idx in range(nlimbs - 1, start - 1, -1):
            m_half = m_half * 65536.0 + float(tbl.M_half_limbs[idx])
        m_half = math.ldexp(m_half, start * 16)
        log2_budget = math.log2(m_half * (1.0 - 1e-9))

    def _vec_shift(vec: np.ndarray) -> int:
        v = np.ascontiguousarray(vec, dtype=np.float64)
        k = int(v.shape[0])
        if has_c_shift:
            return int(shift_fn(k, v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1, log2_budget))
        amax = float(np.max(np.abs(v))) if k > 0 else 0.0
        if amax == 0.0:
            return 0
        sum_sq = 0.0
        for val in v:
            r = float(val) / amax
            sum_sq += r * r
        return int(math.floor(0.5 * log2_budget - (math.log2(amax) + 0.5 * math.log2(sum_sq))))

    mu_map = {int(i): _vec_shift(A[int(i), :]) for i in sorted(set(int(r) for r in row_indices))}
    nu_map = {int(j): _vec_shift(B[:, int(j)]) for j in sorted(set(int(c) for c in col_indices))}
    return mu_map, nu_map


def _audit_coeff_fraction_64(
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
    abs_dot_cache: dict[tuple[int, int], Fraction],
) -> dict:
    """Run 64-point independent Fraction oracle audit via py_oracle.ozaki_blas_exact_python."""
    moduli = STANDARD_MODULI[:s]
    mu_map, nu_map = _compute_fast_shifts_for_indices(
        A, B, [i for i, _ in points], [j for _, j in points], s
    )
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
            mu=[mu_map[i]],
            nu=[nu_map[j]],
        )
        range_violations += int(oracle["range_violations"])
        actual = float(C_gpu[i, j])
        q_expected = float(oracle["C_quant_staged"][0, 0])
        u_expected = float(oracle["C_unquant_exact"][0, 0])

        q_match = f64_bits(actual) == f64_bits(q_expected)
        if not q_match:
            quant_mismatches += 1
        q_ulp = _ulp_distance(actual, q_expected)
        if q_ulp is None:
            quant_max_ulp = max(quant_max_ulp, (1 << 63) - 1)
        else:
            quant_max_ulp = max(quant_max_ulp, q_ulp)

        if f64_bits(actual) == f64_bits(u_expected):
            unquant_exact_count += 1
        u_ulp = _ulp_distance(actual, u_expected)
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
        "err_elem": _finite_float(max_err_elem),
        "max_abs_err": _finite_float(max_abs_err),
        "zero_denom_count": int(zero_denom_count),
    }


def _parse_swizzle_env(raw: str | None) -> int | None:
    """Mirror C++ parse_swizzle_env in csrc/metal/ozaki_metal.mm (accepts base-10 '0'..'4')."""
    if not raw or raw.startswith("-") or not raw.isdigit():
        return None
    val = int(raw, 10)
    return val if 0 <= val <= 4 else None


def _resolve_effective_swizzle(
    *,
    apple10: bool,
    panel_rows: int,
    n: int,
    tile_m: int,
    tile_n: int,
    requested_swizzle: int = 0,
    is_blas_entry: bool = True,
    env_swizzle: str | None = None,
) -> int:
    """Mirror resolve_gemm_options + resolve_effective_swizzle in csrc/metal/ozaki_metal.mm."""
    req = int(requested_swizzle)
    has_explicit = req > 0
    if is_blas_entry and req == 0:
        parsed = _parse_swizzle_env(env_swizzle)
        if parsed is not None:
            req = parsed
            has_explicit = True
    if has_explicit or req > 0:
        return req
    if apple10:
        parsed = _parse_swizzle_env(env_swizzle)
        if parsed is not None:
            return parsed
        if (
            tile_m > 0
            and tile_n > 0
            and panel_rows >= tile_m * 4
            and n >= tile_n * 4
            and (panel_rows >= 1024 or n >= 1024)
        ):
            return 2
    return 0


def _int_geo_val(meta: dict, field: str) -> int | None:
    val = meta.get(field)
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return None
    return int(val)


VALID_RAW_PSOS = frozenset({
    "mpp_int8_gemm_raw_block",
    "mpp_int8_gemm_raw_block_aligned",
})
VALID_MOD_PSOS = frozenset({
    "mpp_int8_gemm_mod_u8",
    "mpp_int8_gemm_mod_u8_guarded",
    "mpp_int8_gemm_mod_u8_aligned",
    "mpp_int8_gemm_mod_u8_aligned_guarded",
})
VALID_GEMM_PSOS = VALID_RAW_PSOS | VALID_MOD_PSOS


def _pso_variant_from_name(pso_name: str | None) -> tuple[str | None, bool | None]:
    """Derive (variant, guarded) directly from a ground-truth dispatched Metal GEMM PSO name."""
    if not isinstance(pso_name, str) or pso_name not in VALID_GEMM_PSOS:
        return None, None
    guarded = pso_name.endswith("_guarded")
    base = pso_name[: -len("_guarded")] if guarded else pso_name
    variant = "aligned" if base.endswith("_aligned") else "general"
    return variant, guarded


def _expected_solver_config_names(kind: str, n: int, nb_values: Sequence[int]) -> list[str]:
    names: list[str] = []
    for nb in nb_values:
        if nb >= n:
            continue
        if kind == "lu":
            names.extend(
                [
                    f"lu_serial_neon_nb{nb}",
                    f"lu_lookahead_neon_nb{nb}",
                    f"lu_lookahead_accel_nb{nb}",
                ]
            )
        else:
            names.extend(
                [
                    f"chol_full_gemm_neon_nb{nb}",
                    f"chol_blocked_syrk_neon_nb{nb}",
                    f"chol_blocked_syrk_accel_nb{nb}",
                ]
            )
    if kind == "lu":
        names.extend(["lu_native_cpu_neon", "lu_native_accelerate"])
    else:
        names.extend(["chol_native_cpu_neon", "chol_native_accelerate"])
    return names


def _sample_median_ms(samples: object, key: str) -> float | None:
    if not isinstance(samples, list):
        return None
    vals = [_positive_ms(row.get(key)) for row in samples if isinstance(row, dict)]
    clean = [v for v in vals if v is not None]
    if not clean:
        return None
    return float(np.median(clean))


def _rel_mismatch(recorded: float, expected: float, tol: float = 1e-3) -> bool:
    denom = max(abs(expected), 1e-12)
    return abs(recorded - expected) / denom > tol


def _measure_matched_baselines(
    n: int,
    s: int,
    *,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
    apple10: bool | None = None,
) -> dict:
    """Measure matched raw_int8 and mod_u8 baselines in a fresh MetalContext."""
    rng = np.random.default_rng(seed)
    a_mod = rng.integers(-90, 91, size=(s, n, n), dtype=np.int8)
    b_mod = rng.integers(-90, 91, size=(s, n, n), dtype=np.int8)
    moduli = STANDARD_MODULI[:s]
    kinds = ("raw", "mod_u8")
    runs: dict[str, dict] = {k: {"samples": [], "metadata": {}, "psos": []} for k in kinds}
    args = {"panel_rows": 0, "slots": 1, "k_block_size": 0, "profile": False}
    env_sw = os.environ.get("OZAKI_TILE_SWIZZLE_LOG2")

    with MetalContext() as replay_ctx:
        is_a10 = (replay_ctx.active_tile == (128, 64, 4)) if apple10 is None else bool(apple10)
        for kind in kinds:
            for _ in range(warmups):
                replay_ctx.phase3_baseline(a_mod, b_mod, moduli, kind=kind, **args)

        for batch, ordered in abba_schedule(kinds, batches):
            for kind in ordered:
                for _ in range(samples):
                    _, stats = replay_ctx.phase3_baseline(a_mod, b_mod, moduli, kind=kind, **args)
                    actual_pso = replay_ctx.last_gemm_pso_name
                    pso_variant, pso_guarded = _pso_variant_from_name(actual_pso)
                    tm = int(stats.get("tile_m") or 0)
                    tn = int(stats.get("tile_n") or 0)
                    pr = int(stats.get("panel_rows") or n)
                    eff_sw = _resolve_effective_swizzle(
                        apple10=is_a10,
                        panel_rows=pr,
                        n=n,
                        tile_m=tm,
                        tile_n=tn,
                        requested_swizzle=0,
                        is_blas_entry=False,
                        env_swizzle=env_sw,
                    )
                    runs[kind]["psos"].append(actual_pso)
                    pso_consistent = bool(actual_pso) and len(set(runs[kind]["psos"])) == 1
                    meta = {
                        k: stats.get(k)
                        for k in (
                            "effective_k_block",
                            "k_block_count",
                            "tile_m",
                            "tile_n",
                            "tile_simdgroups",
                            "panel_rows",
                            "panel_count",
                            "slot_count",
                            "gpu_timestamps_available",
                        )
                    }
                    meta["tile_swizzle_log2"] = eff_sw
                    meta["pso_name"] = actual_pso
                    meta["pso_variant"] = pso_variant
                    meta["guarded"] = bool(pso_guarded) if pso_guarded is not None else False
                    meta["pso_consistent"] = pso_consistent
                    meta["output_type"] = "i32" if kind == "raw" else "u8"
                    runs[kind]["metadata"] = meta
                    runs[kind]["samples"].append(
                        {
                            "batch": batch,
                            "gemm_gpu_ms": _positive_ms(stats.get("gemm_gpu_ms")),
                            "gemm_wall_ms": _positive_ms(stats.get("gemm_wall_ms")),
                            "native_total_ms": _positive_ms(stats.get("native_total_ms")),
                            "pso_name": actual_pso,
                        }
                    )

    out: dict = {"s": int(s), "shape": [n, n, n], "moduli": list(moduli), "status": "measured", "runs": {}}
    for kind in kinds:
        sample_list = runs[kind]["samples"]
        gpu_summary = summarize_ms([row["gemm_gpu_ms"] for row in sample_list])
        wall_summary = summarize_ms([row["gemm_wall_ms"] for row in sample_list])
        native_summary = summarize_ms([row["native_total_ms"] for row in sample_list])
        timing_domain = "gemm_gpu_ms" if gpu_summary is not None else "native_total_ms"
        runs[kind]["metadata"]["timing_domain"] = timing_domain
        out["runs"][kind] = {
            "metadata": runs[kind]["metadata"],
            "samples": sample_list,
            "gemm_gpu": gpu_summary,
            "gemm_wall": wall_summary,
            "native_total": native_summary,
            "median_gpu_ms": gpu_summary["median_ms"] if gpu_summary else None,
            "median_native_ms": native_summary["median_ms"] if native_summary else None,
            "timing_domain": timing_domain,
        }
    return out


def _geometry_matches(gemm_profile: dict, baseline_meta: dict) -> bool:
    if not isinstance(gemm_profile, dict) or not isinstance(baseline_meta, dict):
        return False
    for k in GEOMETRY_FIELDS:
        pv = _int_geo_val(gemm_profile, k)
        bv = _int_geo_val(baseline_meta, k)
        if pv is None or bv is None or pv != bv:
            return False
        if k == "tile_swizzle_log2":
            if pv < 0 or pv > 4:
                return False
        elif pv <= 0:
            return False
    p_var = gemm_profile.get("pso_variant") or gemm_profile.get("gemm_pso_variant")
    b_var = baseline_meta.get("pso_variant") or baseline_meta.get("gemm_pso_variant")
    if p_var is not None or b_var is not None:
        if p_var not in ("aligned", "general") or p_var != b_var:
            return False
    return True


def run_section_coeff(
    *,
    quick: bool,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
    apple10: bool | None = None,
) -> dict:
    """Section 1: M2 Daily Short-Suite, matched baselines, coefficient deltas, and 64-pt Fraction audit."""
    n = 1024 if quick else 4096
    s_main = 14
    flops = 2.0 * n * n * n
    rng = np.random.default_rng(seed)

    A = make_page_aligned_uniform((n, n), rng, order="C")
    B = make_page_aligned_uniform((n, n), rng, order="C")
    C0 = make_page_aligned_uniform((n, n), rng, order="C")
    C = alloc_page_aligned((n, n), dtype=np.float64, order="C")

    case_rows: dict[str, dict] = {
        c.name: {
            "name": c.name,
            "alpha": float(c.alpha),
            "beta": float(c.beta),
            "description": c.description,
            "samples": [],
            "psos": [],
            "info": {},
            "info_consistent": True,
        }
        for c in COEFF_CASES
    }

    audits: list[dict] = []
    points = sample_coordinates(n, n, seed, limit=64)
    abs_dot_cache: dict[tuple[int, int], Fraction] = {}
    env_sw = os.environ.get("OZAKI_TILE_SWIZZLE_LOG2")

    with MetalContext() as ctx:
        is_a10 = (ctx.active_tile == (128, 64, 4)) if apple10 is None else bool(apple10)
        for case in COEFF_CASES:
            for _ in range(warmups):
                if case.beta != 0.0:
                    np.copyto(C, C0)
                ctx.gemm(
                    A,
                    B,
                    alpha=case.alpha,
                    beta=case.beta,
                    C=C,
                    s=s_main,
                    scale_mode=OZAKI_SCALE_FAST,
                    crt_mode=OZAKI_CRT_LIMB16,
                    backend="metal",
                    return_info=True,
                )

        for batch, ordered in abba_schedule(COEFF_CASES, batches):
            for case in ordered:
                row = case_rows[case.name]
                for _ in range(samples):
                    if case.beta != 0.0:
                        np.copyto(C, C0)
                    t0 = perf_counter_ns()
                    _, info = ctx.gemm(
                        A,
                        B,
                        alpha=case.alpha,
                        beta=case.beta,
                        C=C,
                        s=s_main,
                        scale_mode=OZAKI_SCALE_FAST,
                        crt_mode=OZAKI_CRT_LIMB16,
                        backend="metal",
                        return_info=True,
                    )
                    py_ms = (perf_counter_ns() - t0) / 1e6
                    actual_pso = ctx.last_gemm_pso_name
                    pso_variant, pso_guarded = _pso_variant_from_name(actual_pso)
                    prof = info["profile"]
                    tm = int(prof.get("tile_m", 0))
                    tn = int(prof.get("tile_n", 0))
                    pr = int(prof.get("panel_rows", 0)) or n
                    kb = int(prof.get("effective_k_block", 0))
                    fhv = int(prof.get("fast_host_vectors", 0))
                    eff_sw = _resolve_effective_swizzle(
                        apple10=is_a10,
                        panel_rows=pr,
                        n=n,
                        tile_m=tm,
                        tile_n=tn,
                        requested_swizzle=0,
                        is_blas_entry=True,
                        env_swizzle=env_sw,
                    )
                    row["psos"].append(actual_pso)
                    pso_consistent = bool(actual_pso) and len(set(row["psos"])) == 1
                    row["samples"].append(
                        {
                            "batch": batch,
                            "native_ms": _positive_ms(prof.get("native_total_ms")),
                            "python_ms": py_ms,
                            "gemm_pso": actual_pso,
                            "backend_name": info["backend_name"],
                            "precision_name": info["precision_name"],
                            "actual_s": int(info["actual_s"]),
                        }
                    )
                    sample_info = {
                        "actual_backend": int(info["actual_backend"]),
                        "backend_name": info["backend_name"],
                        "precision_semantics": int(info["precision_semantics"]),
                        "precision_name": info["precision_name"],
                        "actual_s": int(info["actual_s"]),
                        "packed_a": bool(info["packed_a"]),
                        "packed_b": bool(info["packed_b"]),
                        "packed_c": bool(info["packed_c"]),
                        "fell_back_nonfinite": bool(info["fell_back_nonfinite"]),
                        "actual_crt_mode": int(prof.get("actual_crt_mode", -1)),
                        "effective_k_block": kb,
                        "k_block_count": int(prof.get("k_block_count", 0)),
                        "tile_m": tm,
                        "tile_n": tn,
                        "tile_simdgroups": int(prof.get("tile_simdgroups", 0)),
                        "panel_rows": pr,
                        "tile_swizzle_log2": eff_sw,
                        "gemm_pso": actual_pso,
                        "gemm_pso_variant": pso_variant,
                        "gemm_guarded": bool(pso_guarded) if pso_guarded is not None else False,
                        "pso_consistent": pso_consistent,
                        "timing_domain": "native_total_ms",
                        "fast_host_vectors": fhv,
                    }
                    if row["info"]:
                        prev_info = row["info"]
                        for ck in (
                            "actual_backend",
                            "actual_s",
                            "effective_k_block",
                            "k_block_count",
                            "tile_m",
                            "tile_n",
                            "tile_simdgroups",
                            "panel_rows",
                            "tile_swizzle_log2",
                            "gemm_pso",
                            "gemm_pso_variant",
                        ):
                            if prev_info.get(ck) != sample_info.get(ck):
                                row["info_consistent"] = False
                        sample_info["pso_consistent"] = pso_consistent and row["info_consistent"]
                    row["info"] = sample_info

        # 64-point independent Fraction oracle audits at s=14 AND s=16
        for s_audit in COEFF_AUDIT_S_VALUES:
            for case_name, alpha, beta in COEFF_AUDIT_CASES:
                np.copyto(C, C0)
                _, audit_info = ctx.gemm(
                    A,
                    B,
                    alpha=alpha,
                    beta=beta,
                    C=C,
                    s=s_audit,
                    scale_mode=OZAKI_SCALE_FAST,
                    crt_mode=OZAKI_CRT_LIMB16,
                    backend="metal",
                    return_info=True,
                )
                audit = _audit_coeff_fraction_64(
                    A,
                    B,
                    C0,
                    C,
                    alpha=alpha,
                    beta=beta,
                    s=s_audit,
                    seed=seed,
                    points=points,
                    abs_dot_cache=abs_dot_cache,
                )
                audit["case"] = case_name
                audit["actual_backend"] = audit_info["backend_name"]
                audit["actual_s"] = int(audit_info["actual_s"])
                audits.append(audit)

    # Release main inputs before creating a fresh replay context for raw_int8 / mod_u8 baselines.
    del A, B, C0, C
    baselines = _measure_matched_baselines(
        n, s_main, seed=seed, batches=batches, samples=samples, warmups=warmups, apple10=is_a10
    )

    raw_run = baselines["runs"]["raw"]
    mod_run = baselines["runs"]["mod_u8"]
    raw_gpu_ms = raw_run["median_gpu_ms"]
    raw_denom_kind = "gemm_gpu_ms"
    mod_u8_gpu_ms = mod_run["median_gpu_ms"] or mod_run["median_native_ms"]
    mod_denom_kind = "gemm_gpu_ms" if mod_run["median_gpu_ms"] is not None else "native_total_ms"

    alpha1_summary = summarize_ms([s_row["native_ms"] for s_row in case_rows["alpha_1_beta_0"]["samples"]])
    alpha1_ms = alpha1_summary["median_ms"] if alpha1_summary else None
    alpha1_info = case_rows["alpha_1_beta_0"]["info"]

    prod_geo = {
        "effective_k_block": alpha1_info.get("effective_k_block"),
        "k_block_count": alpha1_info.get("k_block_count"),
        "tile_m": alpha1_info.get("tile_m"),
        "tile_n": alpha1_info.get("tile_n"),
        "tile_simdgroups": alpha1_info.get("tile_simdgroups"),
        "panel_rows": alpha1_info.get("panel_rows"),
        "tile_swizzle_log2": alpha1_info.get("tile_swizzle_log2"),
        "pso_name": alpha1_info.get("gemm_pso"),
        "pso_variant": alpha1_info.get("gemm_pso_variant"),
        "guarded": alpha1_info.get("gemm_guarded"),
        "pso_consistent": bool(alpha1_info.get("pso_consistent", False)),
        "output_type": "f64",
        "timing_domain": "native_total_ms",
    }
    raw_geo = {
        **{k: raw_run["metadata"].get(k) for k in GEOMETRY_FIELDS},
        "pso_name": raw_run["metadata"].get("pso_name"),
        "pso_variant": raw_run["metadata"].get("pso_variant"),
        "guarded": bool(raw_run["metadata"].get("guarded", False)),
        "pso_consistent": bool(raw_run["metadata"].get("pso_consistent", False)),
        "output_type": "i32",
        "timing_domain": raw_denom_kind,
    }
    mod_geo = {
        **{k: mod_run["metadata"].get(k) for k in GEOMETRY_FIELDS},
        "pso_name": mod_run["metadata"].get("pso_name"),
        "pso_variant": mod_run["metadata"].get("pso_variant"),
        "guarded": bool(mod_run["metadata"].get("guarded", False)),
        "pso_consistent": bool(mod_run["metadata"].get("pso_consistent", False)),
        "output_type": "u8",
        "timing_domain": mod_denom_kind,
    }

    geometry_matched = (
        _geometry_matches(prod_geo, raw_geo)
        and _geometry_matches(prod_geo, mod_geo)
        and bool(prod_geo.get("pso_consistent"))
        and bool(raw_geo.get("pso_consistent"))
        and bool(mod_geo.get("pso_consistent"))
    )

    cases_out: list[dict] = []
    for case in COEFF_CASES:
        row = case_rows[case.name]
        native_sum = summarize_ms([s_row["native_ms"] for s_row in row["samples"]])
        py_sum = summarize_ms([s_row["python_ms"] for s_row in row["samples"]])
        median_ms = native_sum["median_ms"] if native_sum else None
        tflops = (flops / (median_ms * 1e9)) if median_ms else None
        overhead_pct = ((median_ms / raw_gpu_ms - 1.0) * 100.0) if (median_ms and raw_gpu_ms) else None
        delta_pct = ((median_ms / alpha1_ms - 1.0) * 100.0) if (median_ms and alpha1_ms) else None
        info = row["info"]
        cases_out.append(
            {
                "name": case.name,
                "alpha": float(case.alpha),
                "beta": float(case.beta),
                "description": case.description,
                "samples": row["samples"],
                "median_ms": median_ms,
                "p10_ms": native_sum["p10_ms"] if native_sum else None,
                "p90_ms": native_sum["p90_ms"] if native_sum else None,
                "python_median_ms": py_sum["median_ms"] if py_sum else None,
                "tflops": tflops,
                "overhead_vs_raw_pct": overhead_pct,
                "delta_vs_alpha1_pct": delta_pct,
                "packed_a": info.get("packed_a"),
                "packed_b": info.get("packed_b"),
                "packed_c": info.get("packed_c"),
                "actual_backend": info.get("actual_backend"),
                "backend_name": info.get("backend_name"),
                "precision_semantics": info.get("precision_semantics"),
                "precision_name": info.get("precision_name"),
                "actual_s": info.get("actual_s"),
                "actual_crt_mode": info.get("actual_crt_mode"),
                "effective_k_block": info.get("effective_k_block"),
                "k_block_count": info.get("k_block_count"),
                "tile_m": info.get("tile_m"),
                "tile_n": info.get("tile_n"),
                "tile_simdgroups": info.get("tile_simdgroups"),
                "panel_rows": info.get("panel_rows"),
                "tile_swizzle_log2": info.get("tile_swizzle_log2"),
                "gemm_pso": info.get("gemm_pso"),
                "gemm_pso_variant": info.get("gemm_pso_variant"),
                "gemm_guarded": info.get("gemm_guarded"),
                "pso_consistent": info.get("pso_consistent"),
                "timing_domain": info.get("timing_domain"),
                "fast_host_vectors": info.get("fast_host_vectors"),
            }
        )

    all_audits_passed = bool(audits) and all(a["status"] == "passed" for a in audits)
    return {
        "status": "measured",
        "shape": [n, n, n],
        "s": s_main,
        "scale_mode": "FAST",
        "crt_mode": "LIMB16",
        "page_aligned": True,
        "reencode_b_every_call": True,
        "baselines": {
            "raw_gpu_ms": raw_gpu_ms,
            "raw_denominator": raw_denom_kind,
            "numerator_timing_domain": "native_total_ms",
            "denominator_timing_domain": raw_denom_kind,
            "mod_u8_gpu_ms": mod_u8_gpu_ms,
            "mod_u8_efficiency_vs_raw_pct": (raw_gpu_ms / mod_u8_gpu_ms * 100.0)
            if (raw_gpu_ms and mod_u8_gpu_ms)
            else None,
            "geometry_matched": geometry_matched,
            "production_pso": prod_geo["pso_name"],
            "production_pso_variant": prod_geo["pso_variant"],
            "raw_pso": raw_geo["pso_name"],
            "raw_pso_variant": raw_geo["pso_variant"],
            "mod_u8_pso": mod_geo["pso_name"],
            "mod_u8_pso_variant": mod_geo["pso_variant"],
            "production_geometry": prod_geo,
            "raw_geometry": raw_geo,
            "mod_u8_geometry": mod_geo,
            "detail": baselines,
        },
        "alpha1_median_ms": alpha1_ms,
        "cases": cases_out,
        "fraction_audits": audits,
        "all_fraction_audits_passed": all_audits_passed,
    }


def run_section_layout(
    *,
    quick: bool,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
) -> dict:
    """Section 2: 4-way transpose (RowMajor & ColMajor) parity/timing + 2D tile swizzle A/B."""
    n = 512 if quick else 2048
    s = 14
    flops = 2.0 * n * n * n
    rng = np.random.default_rng(seed + 17)

    # Canonical logical operands A_log and B_log (both U[-1, 1)).
    A_log_c = make_page_aligned_uniform((n, n), rng, order="C")
    B_log_c = make_page_aligned_uniform((n, n), rng, order="C")

    A_t_c = alloc_page_aligned((n, n), dtype=np.float64, order="C")
    np.copyto(A_t_c, A_log_c.T)
    B_t_c = alloc_page_aligned((n, n), dtype=np.float64, order="C")
    np.copyto(B_t_c, B_log_c.T)

    A_log_f = alloc_page_aligned((n, n), dtype=np.float64, order="F")
    np.copyto(A_log_f, A_log_c)
    B_log_f = alloc_page_aligned((n, n), dtype=np.float64, order="F")
    np.copyto(B_log_f, B_log_c)

    A_t_f = alloc_page_aligned((n, n), dtype=np.float64, order="F")
    np.copyto(A_t_f, A_log_c.T)
    B_t_f = alloc_page_aligned((n, n), dtype=np.float64, order="F")
    np.copyto(B_t_f, B_log_c.T)

    C_c = alloc_page_aligned((n, n), dtype=np.float64, order="C")
    C_f = alloc_page_aligned((n, n), dtype=np.float64, order="F")

    layout_specs: list[dict] = []
    for order_name, np_order in LAYOUT_ORDERS:
        for trans_name, ta, tb in LAYOUT_TRANS:
            if np_order == "C":
                a_in = A_t_c if ta else A_log_c
                b_in = B_t_c if tb else B_log_c
                c_buf = C_c
            else:
                a_in = A_t_f if ta else A_log_f
                b_in = B_t_f if tb else B_log_f
                c_buf = C_f
            layout_specs.append(
                {
                    "key": f"{order_name}_{trans_name}",
                    "order": order_name,
                    "np_order": np_order,
                    "trans": trans_name,
                    "trans_a": ta,
                    "trans_b": tb,
                    "A": a_in,
                    "B": b_in,
                    "C": c_buf,
                }
            )

    layout_records: dict[str, dict] = {
        spec["key"]: {
            "key": spec["key"],
            "order": spec["order"],
            "trans": spec["trans"],
            "trans_a": spec["trans_a"],
            "trans_b": spec["trans_b"],
            "samples": [],
            "info": {},
            "c_sha256": None,
        }
        for spec in layout_specs
    }

    swizzle_records: dict[int, dict] = {
        sw: {"swizzle_log2": sw, "samples": [], "info": {}, "c_sha256": None}
        for sw in SWIZZLE_LOG2_VALUES
    }

    canonical_sha256: str | None = None
    canonical_rel_err: float | None = None

    with MetalContext() as ctx:
        # 1) Canonical verification sample against native FP64 matmul
        C_canon = alloc_page_aligned((n, n), dtype=np.float64, order="C")
        ctx.gemm(
            A_log_c,
            B_log_c,
            alpha=1.0,
            beta=0.0,
            C=C_canon,
            order="C",
            s=s,
            scale_mode=OZAKI_SCALE_FAST,
            crt_mode=OZAKI_CRT_LIMB16,
            backend="metal",
        )
        canonical_sha256 = _sha256_canonical_f64(C_canon)
        # Check canonical Metal output against native FP64 matmul so parity is non-vacuous.
        C_fp64 = A_log_c @ B_log_c
        denom = float(np.max(np.abs(C_fp64)))
        diff = float(np.max(np.abs(C_canon - C_fp64)))
        canonical_rel_err = _finite_float(diff / denom if denom > 0.0 else diff)
        del C_canon, C_fp64

        # 2) Warmups & ABBA timing for all 8 (RowMajor|ColMajor) x (NN|NT|TN|TT) layouts
        for spec in layout_specs:
            for _ in range(warmups):
                ctx.gemm(
                    spec["A"],
                    spec["B"],
                    alpha=1.0,
                    beta=0.0,
                    C=spec["C"],
                    trans_a=spec["trans_a"],
                    trans_b=spec["trans_b"],
                    order=spec["np_order"],
                    s=s,
                    scale_mode=OZAKI_SCALE_FAST,
                    crt_mode=OZAKI_CRT_LIMB16,
                    backend="metal",
                )

        for batch, ordered in abba_schedule(layout_specs, batches):
            for spec in ordered:
                rec = layout_records[spec["key"]]
                # Overwrite C with a finite sentinel outside timing so SHA256 parity is non-vacuous.
                spec["C"].fill(-12345.6789)
                for _ in range(samples):
                    t0 = perf_counter_ns()
                    _, info = ctx.gemm(
                        spec["A"],
                        spec["B"],
                        alpha=1.0,
                        beta=0.0,
                        C=spec["C"],
                        trans_a=spec["trans_a"],
                        trans_b=spec["trans_b"],
                        order=spec["np_order"],
                        s=s,
                        scale_mode=OZAKI_SCALE_FAST,
                        crt_mode=OZAKI_CRT_LIMB16,
                        backend="metal",
                        return_info=True,
                    )
                    py_ms = (perf_counter_ns() - t0) / 1e6
                    rec["samples"].append(
                        {
                            "batch": batch,
                            "native_ms": _positive_ms(info["profile"].get("native_total_ms")),
                            "python_ms": py_ms,
                        }
                    )
                    rec["info"] = {
                        "actual_backend": info["backend_name"],
                        "packed_a": bool(info["packed_a"]),
                        "packed_b": bool(info["packed_b"]),
                        "packed_c": bool(info["packed_c"]),
                    }
                digest = _sha256_canonical_f64(spec["C"])
                if rec["c_sha256"] is None:
                    rec["c_sha256"] = digest
                elif rec["c_sha256"] != digest:
                    rec["nondeterministic_digest"] = True

        # 3) 2D Tile Swizzle ABBA A/B timing + exact bit-for-bit SHA256 digest parity.
        # Force OZAKI_TILE_SWIZZLE_LOG2=0 during sw==0 so Apple10 chip-aware auto swizzle
        # does not mask the unswizzled baseline in the A/B comparison.
        prev_sw_env = os.environ.get("OZAKI_TILE_SWIZZLE_LOG2")

        def _set_sw_env(sw_val: int) -> None:
            if sw_val == 0:
                os.environ["OZAKI_TILE_SWIZZLE_LOG2"] = "0"
            elif prev_sw_env is not None:
                os.environ["OZAKI_TILE_SWIZZLE_LOG2"] = prev_sw_env
            else:
                os.environ.pop("OZAKI_TILE_SWIZZLE_LOG2", None)

        try:
            for sw in SWIZZLE_LOG2_VALUES:
                _set_sw_env(sw)
                for _ in range(warmups):
                    ctx.gemm(
                        A_log_c,
                        B_log_c,
                        alpha=1.0,
                        beta=0.0,
                        C=C_c,
                        order="C",
                        s=s,
                        scale_mode=OZAKI_SCALE_FAST,
                        crt_mode=OZAKI_CRT_LIMB16,
                        backend="metal",
                        tile_swizzle_log2=sw,
                    )

            for batch, ordered_sw in abba_schedule(SWIZZLE_LOG2_VALUES, batches):
                for sw in ordered_sw:
                    _set_sw_env(sw)
                    rec = swizzle_records[sw]
                    C_c.fill(-12345.6789)
                    for _ in range(samples):
                        t0 = perf_counter_ns()
                        _, info = ctx.gemm(
                            A_log_c,
                            B_log_c,
                            alpha=1.0,
                            beta=0.0,
                            C=C_c,
                            order="C",
                            s=s,
                            scale_mode=OZAKI_SCALE_FAST,
                            crt_mode=OZAKI_CRT_LIMB16,
                            backend="metal",
                            tile_swizzle_log2=sw,
                            return_info=True,
                        )
                        py_ms = (perf_counter_ns() - t0) / 1e6
                        rec["samples"].append(
                            {
                                "batch": batch,
                                "native_ms": _positive_ms(info["profile"].get("native_total_ms")),
                                "python_ms": py_ms,
                            }
                        )
                        rec["info"] = {
                            "actual_backend": info["backend_name"],
                            "packed_a": bool(info["packed_a"]),
                            "packed_b": bool(info["packed_b"]),
                            "packed_c": bool(info["packed_c"]),
                        }
                    digest = _sha256_canonical_f64(C_c)
                    if rec["c_sha256"] is None:
                        rec["c_sha256"] = digest
                    elif rec["c_sha256"] != digest:
                        rec["nondeterministic_digest"] = True
        finally:
            if prev_sw_env is not None:
                os.environ["OZAKI_TILE_SWIZZLE_LOG2"] = prev_sw_env
            else:
                os.environ.pop("OZAKI_TILE_SWIZZLE_LOG2", None)

    row_nn_sum = summarize_ms([r["native_ms"] for r in layout_records["RowMajor_NN"]["samples"]])
    row_nn_ms = row_nn_sum["median_ms"] if row_nn_sum else None

    layouts_out: list[dict] = []
    for spec in layout_specs:
        rec = layout_records[spec["key"]]
        stat = summarize_ms([r["native_ms"] for r in rec["samples"]])
        median_ms = stat["median_ms"] if stat else None
        tflops = (flops / (median_ms * 1e9)) if median_ms else None
        delta_pct = ((median_ms / row_nn_ms - 1.0) * 100.0) if (median_ms and row_nn_ms) else None
        bits_match = bool(
            rec["c_sha256"]
            and rec["c_sha256"] == canonical_sha256
            and not rec.get("nondeterministic_digest")
        )
        layouts_out.append(
            {
                "key": rec["key"],
                "order": rec["order"],
                "trans": rec["trans"],
                "trans_a": rec["trans_a"],
                "trans_b": rec["trans_b"],
                "median_ms": median_ms,
                "p10_ms": stat["p10_ms"] if stat else None,
                "p90_ms": stat["p90_ms"] if stat else None,
                "tflops": tflops,
                "delta_vs_row_nn_pct": delta_pct,
                "packed_a": rec["info"].get("packed_a"),
                "packed_b": rec["info"].get("packed_b"),
                "packed_c": rec["info"].get("packed_c"),
                "c_sha256": rec["c_sha256"],
                "canonical_bits_match": bits_match,
                "samples": rec["samples"],
            }
        )

    sw0_rec = swizzle_records[0]
    sw0_sum = summarize_ms([r["native_ms"] for r in sw0_rec["samples"]])
    sw0_ms = sw0_sum["median_ms"] if sw0_sum else None
    sw0_sha = sw0_rec["c_sha256"]

    swizzle_out: list[dict] = []
    for sw in SWIZZLE_LOG2_VALUES:
        rec = swizzle_records[sw]
        stat = summarize_ms([r["native_ms"] for r in rec["samples"]])
        median_ms = stat["median_ms"] if stat else None
        tflops = (flops / (median_ms * 1e9)) if median_ms else None
        speedup = (sw0_ms / median_ms) if (sw0_ms and median_ms) else None
        delta_pct = ((median_ms / sw0_ms - 1.0) * 100.0) if (sw0_ms and median_ms) else None
        digest_match = bool(
            rec["c_sha256"]
            and sw0_sha
            and rec["c_sha256"] == sw0_sha
            and rec["c_sha256"] == canonical_sha256
            and not rec.get("nondeterministic_digest")
        )
        swizzle_out.append(
            {
                "swizzle_log2": sw,
                "median_ms": median_ms,
                "p10_ms": stat["p10_ms"] if stat else None,
                "p90_ms": stat["p90_ms"] if stat else None,
                "tflops": tflops,
                "speedup_vs_swizzle0": speedup,
                "delta_vs_swizzle0_pct": delta_pct,
                "c_sha256": rec["c_sha256"],
                "digest_matches_swizzle0": digest_match,
                "samples": rec["samples"],
            }
        )

    all_layouts_bit_exact = bool(layouts_out) and all(item["canonical_bits_match"] for item in layouts_out)
    all_swizzles_match = bool(swizzle_out) and all(item["digest_matches_swizzle0"] for item in swizzle_out)
    canonical_accurate = canonical_rel_err is not None and canonical_rel_err < 1e-12

    return {
        "status": "measured",
        "shape": [n, n, n],
        "s": s,
        "canonical_sha256": canonical_sha256,
        "canonical_rel_err_vs_fp64": canonical_rel_err,
        "canonical_accurate": canonical_accurate,
        "layouts": layouts_out,
        "all_layouts_bit_exact": all_layouts_bit_exact,
        "swizzle": {
            "shape": [n, n, n],
            "baseline_sha256": sw0_sha,
            "all_digests_match": all_swizzles_match,
            "cases": swizzle_out,
        },
    }


def _find_crossover(
    rows: list[dict],
    cpu_key: str,
    *,
    required_sizes: Sequence[int] | None = None,
    require_status: bool = False,
) -> int | str | None:
    """Return smallest square n where metal_ms <= cpu_ms for n and all larger swept sizes.

    Returns 'none_on_device' when CPU wins at the largest size, or None whenever any swept or
    required size is duplicated, malformed, non-measured, or lacks a valid metal/cpu_key median.
    """
    if not isinstance(rows, list) or not rows:
        return None
    by_n: dict[int, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            return None
        if "status" in row and row.get("status") != "measured":
            return None
        n_val = row.get("n")
        if isinstance(n_val, (bool, np.bool_)) or not isinstance(n_val, (int, np.integer)):
            return None
        n_int = int(n_val)
        if n_int <= 0 or n_int in by_n:
            return None
        by_n[n_int] = row

    if required_sizes is not None:
        req_set = {int(sz) for sz in required_sizes}
        if not req_set.issubset(by_n.keys()):
            return None
        ordered_ns = sorted(req_set | set(by_n.keys()))
    else:
        ordered_ns = sorted(by_n.keys())

    wins: list[bool] = []
    for n_val in ordered_ns:
        row = by_n[n_val]
        backends = row.get("backends")
        if not isinstance(backends, dict):
            return None
        mtl_info = backends.get("metal")
        cpu_info = backends.get(cpu_key)
        if not isinstance(mtl_info, dict) or not isinstance(cpu_info, dict):
            return None
        if (require_status or "status" in mtl_info) and mtl_info.get("status") != "measured":
            return None
        if (require_status or "status" in cpu_info) and cpu_info.get("status") != "measured":
            return None
        if _dispatch_issues(mtl_info, "metal", required=False) or _dispatch_issues(
            cpu_info, cpu_key, required=False,
        ):
            return None
        mtl_ms = _positive_ms(mtl_info.get("median_ms"))
        cpu_ms = _positive_ms(cpu_info.get("median_ms"))
        if mtl_ms is None or cpu_ms is None:
            return None
        wins.append(mtl_ms <= cpu_ms)

    if not wins[-1]:
        return "none_on_device"
    crossover_idx = len(ordered_ns) - 1
    while crossover_idx > 0 and wins[crossover_idx - 1]:
        crossover_idx -= 1
    return int(ordered_ns[crossover_idx])


def _measure_breakeven_gemm(ctx, A, B, options: dict, backend: str, batch: int) -> tuple[dict, dict]:
    t0 = perf_counter_ns()
    _, info = ctx.gemm(A, B, backend=backend, return_info=True, **options)
    py_ms = (perf_counter_ns() - t0) / 1e6
    return {
        "batch": batch,
        "native_ms": _positive_ms(info["profile"].get("native_total_ms")),
        "python_ms": py_ms,
        "backend_name": info["backend_name"],
        "precision_name": info["precision_name"],
        "actual_s": int(info["actual_s"]),
    }, info


def run_section_breakeven(
    *,
    quick: bool,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
    per_batch_warmups: bool = True,
    omit_openblas: bool = False,
) -> dict:
    """Sweep CPU and Metal DGEMM with per-batch warmups and separate idle-gap first calls by default."""
    sizes = list(QUICK_BREAKEVEN_SIZES if quick else FULL_BREAKEVEN_SIZES)
    s = 14

    openblas_path = None if omit_openblas else _discover_openblas_dylib()
    prev_openblas_env = os.environ.get("OZAKI_OPENBLAS_DYLIB")
    set_openblas_env = False
    if openblas_path and not prev_openblas_env:
        os.environ["OZAKI_OPENBLAS_DYLIB"] = openblas_path
        set_openblas_env = True

    backends = ["metal", "cpu_neon", "accelerate"]
    if openblas_path:
        backends.append("openblas")

    rows_out: list[dict] = []
    cold_rows: list[dict] = []
    try:
        with MetalContext() as ctx:
            for n in sizes:
                rng = np.random.default_rng(seed + n)
                A = make_page_aligned_uniform((n, n), rng, order="C")
                B = make_page_aligned_uniform((n, n), rng, order="C")
                C = alloc_page_aligned((n, n), dtype=np.float64, order="C")
                flops = 2.0 * n * n * n

                options = {
                    "alpha": 1.0,
                    "beta": 0.0,
                    "C": C,
                    "s": s,
                    "scale_mode": OZAKI_SCALE_FAST,
                    "crt_mode": OZAKI_CRT_LIMB16,
                }
                be_data: dict[str, dict] = {
                    be: {"status": "measured", "samples": [], "info": {}} for be in backends
                }
                if not per_batch_warmups:
                    for be in backends:
                        try:
                            for _ in range(warmups):
                                ctx.gemm(A, B, backend=be, **options)
                        except RuntimeError as exc:
                            be_data[be] = {"status": "unavailable", "reason": str(exc), "samples": []}

                active_backends = [be for be in backends if be_data[be]["status"] == "measured"]
                for batch, ordered in abba_schedule(active_backends, batches):
                    for be in ordered:
                        rec = be_data[be]
                        if rec["status"] != "measured":
                            continue
                        try:
                            if per_batch_warmups:
                                for _ in range(warmups):
                                    ctx.gemm(A, B, backend=be, **options)
                            for _ in range(samples):
                                sample, info = _measure_breakeven_gemm(ctx, A, B, options, be, batch)
                                rec["samples"].append(sample)
                                rec["info"] = {
                                    "actual_backend": int(info["actual_backend"]),
                                    "backend_name": info["backend_name"],
                                    "precision_name": info["precision_name"],
                                    "packed_a": bool(info["packed_a"]),
                                    "packed_b": bool(info["packed_b"]),
                                    "packed_c": bool(info["packed_c"]),
                                }
                        except RuntimeError as exc:
                            be_data[be] = {"status": "unavailable", "reason": str(exc), "samples": []}

                # Keep idle gaps and first calls outside the steady measurement schedule.
                if per_batch_warmups:
                    for batch, ordered in abba_schedule(backends, batches):
                        for be in ordered:
                            cold = {
                                "n": int(n),
                                "batch": batch,
                                "backend": be,
                                "status": "unavailable",
                                "idle_ms": None,
                                "native_ms": None,
                                "python_ms": None,
                            }
                            rec = be_data[be]
                            if rec["status"] != "measured":
                                cold["reason"] = rec["reason"]
                            else:
                                idle_start = perf_counter_ns()
                                sleep(BREAKEVEN_COLD_IDLE_MS / 1000)
                                cold["idle_ms"] = (perf_counter_ns() - idle_start) / 1e6
                                try:
                                    sample, info = _measure_breakeven_gemm(ctx, A, B, options, be, batch)
                                except RuntimeError as exc:
                                    cold["reason"] = str(exc)
                                else:
                                    cold.update(
                                        sample,
                                        status="measured",
                                        actual_backend=int(info["actual_backend"]),
                                        backend_name=info["backend_name"],
                                        precision_name=info["precision_name"],
                                    )
                            cold_rows.append(cold)

                summarized: dict[str, dict] = {}
                for be in backends:
                    rec = be_data[be]
                    if rec["status"] != "measured":
                        summarized[be] = rec
                        continue
                    stat = summarize_ms([r["native_ms"] for r in rec["samples"]])
                    median_ms = stat["median_ms"] if stat else None
                    gflops = (flops / (median_ms * 1e6)) if median_ms else None
                    summarized[be] = {
                        "status": "measured",
                        "median_ms": median_ms,
                        "p10_ms": stat["p10_ms"] if stat else None,
                        "p90_ms": stat["p90_ms"] if stat else None,
                        "gflops": gflops,
                        "backend_name": rec["info"].get("backend_name"),
                        "precision_name": rec["info"].get("precision_name"),
                        "samples": rec["samples"],
                    }

                mtl_ms = summarized.get("metal", {}).get("median_ms")
                neon_ms = summarized.get("cpu_neon", {}).get("median_ms")
                acc_ms = summarized.get("accelerate", {}).get("median_ms")
                ob_ms = summarized.get("openblas", {}).get("median_ms")

                rows_out.append(
                    {
                        "n": int(n),
                        "flops": flops,
                        "backends": summarized,
                        "speedup_metal_vs_cpu_neon": (neon_ms / mtl_ms) if (neon_ms and mtl_ms) else None,
                        "speedup_metal_vs_accelerate": (acc_ms / mtl_ms) if (acc_ms and mtl_ms) else None,
                        "speedup_metal_vs_openblas": (ob_ms / mtl_ms) if (ob_ms and mtl_ms) else None,
                    }
                )
                del A, B, C, options
    finally:
        if set_openblas_env:
            os.environ.pop("OZAKI_OPENBLAS_DYLIB", None)

    cross_neon = _find_crossover(rows_out, "cpu_neon", required_sizes=sizes)
    cross_accel = _find_crossover(rows_out, "accelerate", required_sizes=sizes)
    cross_ob = _find_crossover(rows_out, "openblas", required_sizes=sizes)

    result = {
        "status": "measured",
        "s": s,
        "scale_mode": "FAST",
        "sizes": sizes,
        "openblas_dylib": _portable_path(openblas_path),
        "rows": rows_out,
        "crossover_vs_cpu_neon": cross_neon,
        "crossover_vs_accelerate": cross_accel,
        "crossover_vs_openblas": cross_ob,
        "empirical_crossover_n": cross_accel,
    }
    if per_batch_warmups:
        result["protocol"] = {
            "per_batch_warmups": True,
            "warmups_per_batch_backend": warmups,
            "cold_idle_ms": BREAKEVEN_COLD_IDLE_MS,
            "cold_samples_per_batch_backend": 1,
            "cold_after_steady": True,
        }
        result["cold_rows"] = cold_rows
    return result


def _import_solver_module():
    try:
        from metal_ozaki import solver as solver_mod

        return solver_mod
    except ImportError:
        return None


def _make_lu_system(solver_mod, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(solver_mod, "make_lu_matrix"):
        A = solver_mod.make_lu_matrix(n, kind="hpl", seed=seed)
    else:
        rng = np.random.default_rng(seed)
        A = rng.uniform(-0.5, 0.5, size=(n, n))
        A += np.eye(n, dtype=np.float64) * math.sqrt(float(n))
    rng_b = np.random.default_rng(seed + 101)
    b = rng_b.uniform(-1.0, 1.0, size=(n,))
    return np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64)


def _make_spd_system(solver_mod, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(solver_mod, "make_spd_matrix"):
        A = solver_mod.make_spd_matrix(n, seed=seed)
    else:
        rng = np.random.default_rng(seed)
        G = rng.uniform(-0.5, 0.5, size=(n, n)) / math.sqrt(float(n))
        A = G @ G.T + np.eye(n, dtype=np.float64) * float(n)
    rng_b = np.random.default_rng(seed + 202)
    b = rng_b.uniform(-1.0, 1.0, size=(n,))
    return np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64)


def _run_solver_configs(
    ctx: MetalContext,
    solver_mod,
    *,
    kind: str,
    n: int,
    A: np.ndarray,
    b: np.ndarray,
    configs: list[dict],
    batches: int,
    samples: int,
    warmups: int,
) -> list[dict]:
    """Run ABBA-interleaved Hybrid LU or Cholesky configurations for a single N."""
    flops = ((2.0 / 3.0) if kind == "lu" else (1.0 / 3.0)) * (float(n) ** 3)
    solve_fn = solver_mod.hybrid_lu_solve if kind == "lu" else solver_mod.hybrid_cholesky_solve

    records: dict[str, dict] = {
        cfg["name"]: {
            "name": cfg["name"],
            "kind": kind,
            "N": int(n),
            "nb": int(cfg["kwargs"]["nb"]),
            "panel_backend": cfg["kwargs"]["panel_backend"],
            "trailing_backend": cfg["kwargs"]["trailing_backend"],
            "lookahead": cfg["kwargs"].get("lookahead"),
            "chol_mode": cfg["kwargs"].get("chol_mode"),
            "samples": [],
            "profiles": [],
            "info": None,
            "max_metrics": {k: None for k in SOLVER_METRIC_FIELDS},
            "nonfinite_flags": {k: False for k in SOLVER_METRIC_FIELDS},
            "status": "measured",
        }
        for cfg in configs
    }

    active_cfgs: list[dict] = []
    for cfg in configs:
        try:
            for _ in range(warmups):
                solve_fn(ctx, A, b, **cfg["kwargs"])
            active_cfgs.append(cfg)
        except Exception as exc:
            records[cfg["name"]].update(status="error", reason=str(exc))

    for batch, ordered in abba_schedule(active_cfgs, batches):
        for cfg in ordered:
            rec = records[cfg["name"]]
            if rec["status"] != "measured":
                continue
            for _ in range(samples):
                try:
                    t0 = perf_counter_ns()
                    res = solve_fn(ctx, A, b, **cfg["kwargs"])
                    py_ms = (perf_counter_ns() - t0) / 1e6
                except Exception as exc:
                    rec.update(status="error", reason=str(exc))
                    break
                prof = res.get("profile", {})
                rec["profiles"].append(prof)
                cur_info = int(res.get("info", -1))
                if rec["info"] in (None, 0):
                    rec["info"] = cur_info

                sample_entry: dict = {
                    "batch": batch,
                    "total_ms": _positive_ms(prof.get("total_ms")) or py_ms,
                    "python_ms": py_ms,
                    "info": cur_info,
                }
                if cur_info == 0:
                    metrics = dict(res.get("metrics") or {})
                    if "factor_res" not in metrics or metrics["factor_res"] is None:
                        if (
                            kind == "lu"
                            and hasattr(solver_mod, "lu_solve_metrics")
                            and res.get("lu") is not None
                            and res.get("x") is not None
                        ):
                            metrics = solver_mod.lu_solve_metrics(
                                A, b, res["x"], lu=res["lu"], ipiv=res.get("ipiv")
                            )
                        elif (
                            kind == "cholesky"
                            and hasattr(solver_mod, "cholesky_solve_metrics")
                            and res.get("L") is not None
                            and res.get("x") is not None
                        ):
                            metrics = solver_mod.cholesky_solve_metrics(A, b, res["x"], L=res["L"])
                    for field in SOLVER_METRIC_FIELDS:
                        raw_val = metrics.get(field)
                        is_nf = _is_nonfinite_value(raw_val)
                        fin_val = _finite_float(raw_val)
                        sample_entry[field] = fin_val
                        sample_entry[f"{field}_nonfinite"] = is_nf
                        if is_nf:
                            rec["nonfinite_flags"][field] = True
                        elif fin_val is not None:
                            prev = rec["max_metrics"][field]
                            if prev is None or fin_val > prev:
                                rec["max_metrics"][field] = fin_val
                else:
                    for field in SOLVER_METRIC_FIELDS:
                        sample_entry[field] = None
                        sample_entry[f"{field}_nonfinite"] = False
                sample_entry["has_nonfinite_metrics"] = any(
                    sample_entry[f"{field}_nonfinite"] for field in SOLVER_METRIC_FIELDS
                )
                rec["samples"].append(sample_entry)

    out: list[dict] = []
    for cfg in configs:
        rec = records[cfg["name"]]
        if rec["status"] != "measured":
            out.append(rec)
            continue
        stat = summarize_ms([s_row["total_ms"] for s_row in rec["samples"]])
        total_ms = stat["median_ms"] if stat else None
        gflops = (flops / (total_ms * 1e6)) if total_ms else None
        profs = rec["profiles"]

        def _med_prof(field: str) -> float | None:
            vals = [_finite_float(p.get(field)) for p in profs]
            clean = [v for v in vals if v is not None]
            return float(np.median(clean)) if clean else None

        last_prof = profs[-1] if profs else {}
        nf = rec["nonfinite_flags"]
        mm = rec["max_metrics"]
        out.append(
            {
                "name": rec["name"],
                "kind": kind,
                "N": int(n),
                "nb": int(rec["nb"]),
                "panel_backend": rec["panel_backend"],
                "trailing_backend": rec["trailing_backend"],
                "lookahead": rec["lookahead"],
                "chol_mode": rec["chol_mode"],
                "status": "measured",
                "info": rec["info"],
                "all_samples_info_zero": bool(rec["samples"]) and all(s_row["info"] == 0 for s_row in rec["samples"]),
                "total_ms": total_ms,
                "p10_ms": stat["p10_ms"] if stat else None,
                "p90_ms": stat["p90_ms"] if stat else None,
                "gflops": gflops,
                "cpu_panel_ms": _med_prof("cpu_panel_ms"),
                "cpu_swap_ms": _med_prof("cpu_swap_ms"),
                "cpu_trsm_ms": _med_prof("cpu_trsm_ms"),
                "gpu_trailing_ms": _med_prof("gpu_trailing_ms"),
                "cpu_diag_syrk_ms": _med_prof("cpu_diag_syrk_ms"),
                "lookahead_overlap_ms": _med_prof("lookahead_overlap_ms"),
                "trailing_gpu_calls": last_prof.get("trailing_gpu_calls"),
                "trailing_cpu_calls": last_prof.get("trailing_cpu_calls"),
                "effective_nb": last_prof.get("effective_nb"),
                "actual_panel_backend": last_prof.get("actual_panel_backend"),
                "actual_trailing_backend": last_prof.get("actual_trailing_backend"),
                "nocopy_active": bool(last_prof.get("nocopy_active", False)),
                "rel_res_inf": None if nf["rel_res_inf"] else mm["rel_res_inf"],
                "rel_res_inf_nonfinite": bool(nf["rel_res_inf"]),
                "rel_res_2": None if nf["rel_res_2"] else mm["rel_res_2"],
                "rel_res_2_nonfinite": bool(nf["rel_res_2"]),
                "hpl_backward_err": None if nf["hpl_backward_err"] else mm["hpl_backward_err"],
                "hpl_backward_err_nonfinite": bool(nf["hpl_backward_err"]),
                "factor_res": None if nf["factor_res"] else mm["factor_res"],
                "factor_res_nonfinite": bool(nf["factor_res"]),
                "has_nonfinite_metrics": any(nf.values()),
                "samples": rec["samples"],
            }
        )
    return out


def run_section_solver(
    *,
    quick: bool,
    seed: int,
    batches: int,
    samples: int,
    warmups: int,
    omit_openblas: bool = False,
) -> dict:
    """Section 4: Hybrid LU & Cholesky nb sweep, overlap audit, and residual verification."""
    solver_mod = _import_solver_module()
    if solver_mod is None:
        return {
            "status": "unavailable",
            "reason": "metal_ozaki.solver module not yet installed/merged in workspace",
        }
    if not hasattr(solver_mod, "solver_available") or not solver_mod.solver_available():
        return {
            "status": "unavailable",
            "reason": "libmetal_ozaki.dylib does not export Phase 4 solver symbols yet",
        }

    sizes = [512] if quick else [1024, 2048]
    nb_values = [64, 128] if quick else [64, 128, 256, 512]
    s_solver = 16
    has_openblas_lapack = not omit_openblas and _openblas_lapack_available()

    lu_results: dict[str, list[dict]] = {}
    chol_results: dict[str, list[dict]] = {}

    with MetalContext() as ctx:
        for n in sizes:
            # --- Hybrid LU ---
            A_lu, b_lu = _make_lu_system(solver_mod, n, seed + n)
            lu_cfgs: list[dict] = []
            for nb in nb_values:
                if nb >= n:
                    continue
                lu_cfgs.append(
                    {
                        "name": f"lu_serial_neon_nb{nb}",
                        "kwargs": {
                            "nb": nb,
                            "s": s_solver,
                            "panel_backend": "cpu_neon",
                            "trailing_backend": "metal",
                            "lookahead": False,
                            "page_align": True,
                        },
                    }
                )
                lu_cfgs.append(
                    {
                        "name": f"lu_lookahead_neon_nb{nb}",
                        "kwargs": {
                            "nb": nb,
                            "s": s_solver,
                            "panel_backend": "cpu_neon",
                            "trailing_backend": "metal",
                            "lookahead": True,
                            "page_align": True,
                        },
                    }
                )
                lu_cfgs.append(
                    {
                        "name": f"lu_lookahead_accel_nb{nb}",
                        "kwargs": {
                            "nb": nb,
                            "s": s_solver,
                            "panel_backend": "accelerate",
                            "trailing_backend": "metal",
                            "lookahead": True,
                            "page_align": True,
                        },
                    }
                )
                if has_openblas_lapack:
                    lu_cfgs.append(
                        {
                            "name": f"lu_lookahead_openblas_nb{nb}",
                            "kwargs": {
                                "nb": nb,
                                "s": s_solver,
                                "panel_backend": "openblas",
                                "trailing_backend": "metal",
                                "lookahead": True,
                                "page_align": True,
                            },
                        }
                    )
            base_nb = min(128, max(nb_values))
            lu_cfgs.append(
                {
                    "name": "lu_native_cpu_neon",
                    "kwargs": {
                        "nb": base_nb,
                        "s": s_solver,
                        "panel_backend": "cpu_neon",
                        "trailing_backend": "cpu_neon",
                        "lookahead": False,
                        "page_align": True,
                    },
                }
            )
            lu_cfgs.append(
                {
                    "name": "lu_native_accelerate",
                    "kwargs": {
                        "nb": base_nb,
                        "s": s_solver,
                        "panel_backend": "accelerate",
                        "trailing_backend": "accelerate",
                        "lookahead": False,
                        "page_align": True,
                    },
                }
            )
            if has_openblas_lapack:
                lu_cfgs.append(
                    {
                        "name": "lu_native_openblas",
                        "kwargs": {
                            "nb": base_nb,
                            "s": s_solver,
                            "panel_backend": "openblas",
                            "trailing_backend": "openblas",
                            "lookahead": False,
                            "page_align": True,
                        },
                    }
                )
            lu_results[str(n)] = _run_solver_configs(
                ctx,
                solver_mod,
                kind="lu",
                n=n,
                A=A_lu,
                b=b_lu,
                configs=lu_cfgs,
                batches=batches,
                samples=samples,
                warmups=warmups,
            )
            del A_lu, b_lu

            # --- Hybrid Cholesky ---
            A_sp, b_sp = _make_spd_system(solver_mod, n, seed + n)
            chol_cfgs: list[dict] = []
            for nb in nb_values:
                if nb >= n:
                    continue
                chol_cfgs.append(
                    {
                        "name": f"chol_full_gemm_neon_nb{nb}",
                        "kwargs": {
                            "nb": nb,
                            "s": s_solver,
                            "panel_backend": "cpu_neon",
                            "trailing_backend": "metal",
                            "chol_mode": "full_gemm",
                            "page_align": True,
                        },
                    }
                )
                chol_cfgs.append(
                    {
                        "name": f"chol_blocked_syrk_neon_nb{nb}",
                        "kwargs": {
                            "nb": nb,
                            "s": s_solver,
                            "panel_backend": "cpu_neon",
                            "trailing_backend": "metal",
                            "chol_mode": "blocked_syrk",
                            "page_align": True,
                        },
                    }
                )
                chol_cfgs.append(
                    {
                        "name": f"chol_blocked_syrk_accel_nb{nb}",
                        "kwargs": {
                            "nb": nb,
                            "s": s_solver,
                            "panel_backend": "accelerate",
                            "trailing_backend": "metal",
                            "chol_mode": "blocked_syrk",
                            "page_align": True,
                        },
                    }
                )
                if has_openblas_lapack:
                    chol_cfgs.append(
                        {
                            "name": f"chol_blocked_syrk_openblas_nb{nb}",
                            "kwargs": {
                                "nb": nb,
                                "s": s_solver,
                                "panel_backend": "openblas",
                                "trailing_backend": "metal",
                                "chol_mode": "blocked_syrk",
                                "page_align": True,
                            },
                        }
                    )
            chol_cfgs.append(
                {
                    "name": "chol_native_cpu_neon",
                    "kwargs": {
                        "nb": base_nb,
                        "s": s_solver,
                        "panel_backend": "cpu_neon",
                        "trailing_backend": "cpu_neon",
                        "chol_mode": "blocked_syrk",
                        "page_align": True,
                    },
                }
            )
            chol_cfgs.append(
                {
                    "name": "chol_native_accelerate",
                    "kwargs": {
                        "nb": base_nb,
                        "s": s_solver,
                        "panel_backend": "accelerate",
                        "trailing_backend": "accelerate",
                        "chol_mode": "blocked_syrk",
                        "page_align": True,
                    },
                }
            )
            if has_openblas_lapack:
                chol_cfgs.append(
                    {
                        "name": "chol_native_openblas",
                        "kwargs": {
                            "nb": base_nb,
                            "s": s_solver,
                            "panel_backend": "openblas",
                            "trailing_backend": "openblas",
                            "chol_mode": "blocked_syrk",
                            "page_align": True,
                        },
                    }
                )
            chol_results[str(n)] = _run_solver_configs(
                ctx,
                solver_mod,
                kind="cholesky",
                n=n,
                A=A_sp,
                b=b_sp,
                configs=chol_cfgs,
                batches=batches,
                samples=samples,
                warmups=warmups,
            )
            del A_sp, b_sp

    all_rows = [r for grp in (*lu_results.values(), *chol_results.values()) for r in grp]
    any_hpl_nf = any(r.get("hpl_backward_err_nonfinite") for r in all_rows)
    any_fres_nf = any(r.get("factor_res_nonfinite") for r in all_rows)
    any_rinf_nf = any(r.get("rel_res_inf_nonfinite") for r in all_rows)
    max_hpl_err = (
        None
        if any_hpl_nf
        else max(
            (r["hpl_backward_err"] for r in all_rows if r.get("hpl_backward_err") is not None),
            default=None,
        )
    )
    max_factor_res = (
        None
        if any_fres_nf
        else max(
            (r["factor_res"] for r in all_rows if r.get("factor_res") is not None),
            default=None,
        )
    )
    max_rel_res_inf = (
        None
        if any_rinf_nf
        else max(
            (r["rel_res_inf"] for r in all_rows if r.get("rel_res_inf") is not None),
            default=None,
        )
    )
    all_info_zero = bool(all_rows) and all(
        r.get("status") == "measured"
        and r.get("info") == 0
        and r.get("all_samples_info_zero", True)
        for r in all_rows
    )

    comparisons: dict[str, dict] = {}
    for n in sizes:
        n_key = str(n)
        lu_by_name = {r["name"]: r for r in lu_results.get(n_key, [])}
        chol_by_name = {r["name"]: r for r in chol_results.get(n_key, [])}
        per_nb: dict[str, dict] = {}
        for nb in nb_values:
            ser = lu_by_name.get(f"lu_serial_neon_nb{nb}", {}).get("total_ms")
            la = lu_by_name.get(f"lu_lookahead_neon_nb{nb}", {}).get("total_ms")
            fg = chol_by_name.get(f"chol_full_gemm_neon_nb{nb}", {}).get("total_ms")
            bs = chol_by_name.get(f"chol_blocked_syrk_neon_nb{nb}", {}).get("total_ms")
            per_nb[str(nb)] = {
                "lu_lookahead_vs_serial_speedup": (ser / la) if (ser and la) else None,
                "chol_blocked_syrk_vs_full_gemm_speedup": (fg / bs) if (fg and bs) else None,
            }
        comparisons[n_key] = per_nb

    return {
        "status": "measured",
        "s": s_solver,
        "sizes": sizes,
        "nb_values": nb_values,
        "openblas_lapack_available": has_openblas_lapack,
        "lu": lu_results,
        "cholesky": chol_results,
        "summary": {
            "total_configs": len(all_rows),
            "all_info_zero": all_info_zero,
            "any_nonfinite_metrics": bool(any(r.get("has_nonfinite_metrics") for r in all_rows)),
            "max_hpl_backward_err": max_hpl_err,
            "max_factor_res": max_factor_res,
            "max_rel_res_inf": max_rel_res_inf,
            "comparisons": comparisons,
        },
    }


def _count_valid_ms_samples(samples: object, key: str) -> int:
    if not isinstance(samples, list):
        return 0
    return sum(1 for row in samples if isinstance(row, dict) and _positive_ms(row.get(key)) is not None)


def _validate_batch_samples(
    samples: object,
    *,
    value_key: str | None,
    expected_batches: int,
    expected_per_batch: int,
) -> list[str]:
    """Validate exact per-batch sample coverage and positive finite timing values."""
    expected_total = expected_batches * expected_per_batch
    if not isinstance(samples, list):
        return [f"missing samples list (expected {expected_batches}x{expected_per_batch}={expected_total})"]
    counts: dict[int, int] = {b: 0 for b in range(expected_batches)}
    issues: list[str] = []
    invalid_rows = 0
    invalid_batches = 0
    for row in samples:
        if not isinstance(row, dict):
            invalid_rows += 1
            continue
        if value_key is not None and _positive_ms(row.get(value_key)) is None:
            invalid_rows += 1
            continue
        b_val = _strict_nonneg_int(row.get("batch"))
        if b_val is None or b_val >= expected_batches:
            invalid_batches += 1
            continue
        counts[b_val] += 1
    if invalid_rows:
        key_lbl = f" {value_key}" if value_key else ""
        issues.append(f"{invalid_rows} invalid{key_lbl} sample row(s)")
    if invalid_batches:
        issues.append(
            f"{invalid_batches} sample(s) with missing or out-of-range batch (expected 0..{expected_batches - 1})"
        )
    bad_batches = [
        f"batch {b}={counts[b]}/{expected_per_batch}"
        for b in range(expected_batches)
        if counts[b] != expected_per_batch
    ]
    if bad_batches:
        issues.append("incomplete or repeated batch coverage (" + ", ".join(bad_batches) + ")")
    elif len(samples) != expected_total:
        issues.append(f"sample count {len(samples)} != expected {expected_total}")
    return issues


def _dispatch_issues(
    row: dict, backend: str, *, required: bool, expected_s: int | None = None,
) -> list[str]:
    precision = "emulated_int8" if backend == "metal" else "native_fp64"
    issues = [
        f"{field}={row.get(field)!r}, expected {expected!r}"
        for field, expected in (("backend_name", backend), ("precision_name", precision))
        if (required or field in row) and row.get(field) != expected
    ]
    if expected_s is not None and (required or "actual_s" in row):
        if _strict_nonneg_int(row.get("actual_s")) != expected_s:
            issues.append(f"actual_s={row.get('actual_s')!r}, expected {expected_s}")
    return issues


def _validate_overhead_denominator(
    coeff: dict,
    alpha1_row: dict | None,
    *,
    expected_batches: int | None,
    expected_per_batch: int | None,
    strict_full: bool,
) -> tuple[bool, list[str], dict]:
    """Validate matched geometry, swizzle, PSO identity, timing domain, and sample counts."""
    reasons: list[str] = []
    baselines = coeff.get("baselines") if isinstance(coeff.get("baselines"), dict) else {}
    geo_flag = baselines.get("geometry_matched")
    if geo_flag is not True:
        reasons.append(f"geometry_matched={geo_flag!r} (must be True)")

    raw_ms = _positive_ms(baselines.get("raw_gpu_ms"))
    if raw_ms is None:
        reasons.append("missing or non-positive raw_gpu_ms baseline")

    raw_denom = baselines.get("raw_denominator")
    if raw_denom != "gemm_gpu_ms":
        reasons.append(f"invalid raw_denominator={raw_denom!r}; requires gemm_gpu_ms")

    detail = baselines.get("detail") if isinstance(baselines.get("detail"), dict) else {}
    runs = detail.get("runs") if isinstance(detail.get("runs"), dict) else {}
    raw_run = runs.get("raw") if isinstance(runs.get("raw"), dict) else {}
    mod_run = runs.get("mod_u8") if isinstance(runs.get("mod_u8"), dict) else {}
    raw_meta_detail = raw_run.get("metadata") if isinstance(raw_run.get("metadata"), dict) else {}
    mod_meta_detail = mod_run.get("metadata") if isinstance(mod_run.get("metadata"), dict) else {}

    prod_geo = (
        baselines.get("production_geometry")
        if isinstance(baselines.get("production_geometry"), dict)
        else (alpha1_row if isinstance(alpha1_row, dict) else {})
    )
    raw_geo = (
        baselines.get("raw_geometry")
        if isinstance(baselines.get("raw_geometry"), dict)
        else raw_meta_detail
    )
    mod_geo = (
        baselines.get("mod_u8_geometry")
        if isinstance(baselines.get("mod_u8_geometry"), dict)
        else mod_meta_detail
    )

    # Verify all 7 geometry fields (tile, k_block, panel_rows, swizzle) between production, raw, and mod_u8.
    has_geo_records = bool(prod_geo and raw_geo)
    if strict_full and not mod_geo:
        reasons.append("missing mod_u8_geometry in full run")
    if strict_full or has_geo_records:
        for field in GEOMETRY_FIELDS:
            pv = _int_geo_val(prod_geo, field)
            rv = _int_geo_val(raw_geo, field)
            if pv is None or rv is None:
                if strict_full or (pv is not None or rv is not None):
                    reasons.append(f"missing geometry field '{field}' (prod={pv}, raw={rv})")
            elif pv != rv:
                reasons.append(f"geometry mismatch '{field}' (prod={pv} != raw={rv})")
            elif field == "tile_swizzle_log2":
                if pv < 0 or pv > 4:
                    reasons.append(f"invalid tile_swizzle_log2={pv}")
            elif pv <= 0:
                reasons.append(f"non-positive geometry field '{field}'={pv}")
            if strict_full:
                mv = _int_geo_val(mod_geo, field) if mod_geo else None
                if mv is None:
                    reasons.append(f"missing geometry field '{field}' in mod_u8_geometry")
                elif pv is not None and mv != pv:
                    reasons.append(f"geometry mismatch '{field}' (prod={pv} != mod_u8={mv})")
            elif mod_geo:
                mv = _int_geo_val(mod_geo, field)
                if mv is not None and pv is not None and mv != pv:
                    reasons.append(f"geometry mismatch '{field}' (prod={pv} != mod_u8={mv})")

    # Verify raw vs production (and mod_u8) PSO identity, per-sample consistency, and timing domain.
    prod_pso = baselines.get("production_pso") or prod_geo.get("pso_name") or (
        alpha1_row.get("gemm_pso") if isinstance(alpha1_row, dict) else None
    )
    raw_pso = baselines.get("raw_pso") or raw_geo.get("pso_name")
    mod_pso = baselines.get("mod_u8_pso") or mod_geo.get("pso_name")
    prod_var = baselines.get("production_pso_variant") or prod_geo.get("pso_variant") or (
        alpha1_row.get("gemm_pso_variant") if isinstance(alpha1_row, dict) else None
    )
    raw_var = baselines.get("raw_pso_variant") or raw_geo.get("pso_variant")
    mod_var = baselines.get("mod_u8_pso_variant") or mod_geo.get("pso_variant")
    num_domain = baselines.get("numerator_timing_domain") or prod_geo.get("timing_domain") or (
        alpha1_row.get("timing_domain") if isinstance(alpha1_row, dict) else None
    )
    den_domain = baselines.get("denominator_timing_domain") or raw_geo.get("timing_domain") or raw_denom

    if strict_full:
        if prod_geo.get("pso_consistent") is not True or (
            isinstance(alpha1_row, dict) and alpha1_row.get("pso_consistent") is not True
        ):
            reasons.append("inconsistent or missing production GEMM PSO consistency across alpha_1_beta_0 samples")
        if raw_geo.get("pso_consistent") is not True:
            reasons.append("inconsistent or missing raw baseline GEMM PSO consistency across samples")
        if mod_geo.get("pso_consistent") is not True:
            reasons.append("inconsistent or missing mod_u8 baseline GEMM PSO consistency across samples")
    else:
        if prod_geo.get("pso_consistent") is False or (
            isinstance(alpha1_row, dict) and alpha1_row.get("pso_consistent") is False
        ):
            reasons.append("inconsistent production GEMM PSO across alpha_1_beta_0 samples")
        if raw_geo.get("pso_consistent") is False:
            reasons.append("inconsistent raw baseline GEMM PSO across samples")
        if mod_geo.get("pso_consistent") is False:
            reasons.append("inconsistent mod_u8 baseline GEMM PSO across samples")

    # Cross-check redundant PSO name / variant fields when both baselines and geometry record them.
    for label, vals in (
        ("production_pso", (baselines.get("production_pso"), prod_geo.get("pso_name"),
                            alpha1_row.get("gemm_pso") if isinstance(alpha1_row, dict) else None)),
        ("raw_pso", (baselines.get("raw_pso"), raw_geo.get("pso_name"))),
        ("mod_u8_pso", (baselines.get("mod_u8_pso"), mod_geo.get("pso_name"))),
        ("production_pso_variant", (baselines.get("production_pso_variant"), prod_geo.get("pso_variant"),
                                    alpha1_row.get("gemm_pso_variant") if isinstance(alpha1_row, dict) else None)),
        ("raw_pso_variant", (baselines.get("raw_pso_variant"), raw_geo.get("pso_variant"))),
        ("mod_u8_pso_variant", (baselines.get("mod_u8_pso_variant"), mod_geo.get("pso_variant"))),
    ):
        present = [v for v in vals if v is not None]
        if any(not isinstance(v, str) for v in present):
            reasons.append(f"invalid non-string {label} across metadata fields: {present!r}")
        elif len(set(present)) > 1:
            reasons.append(f"conflicting {label} across metadata fields: {present!r}")

    if strict_full or prod_pso is not None or raw_pso is not None:
        if not isinstance(prod_pso, str) or prod_pso not in VALID_MOD_PSOS:
            reasons.append(f"invalid or missing production_pso={prod_pso!r}")
        if not isinstance(raw_pso, str) or raw_pso not in VALID_RAW_PSOS:
            reasons.append(f"invalid or missing raw_pso={raw_pso!r}")
        if strict_full and (not isinstance(mod_pso, str) or mod_pso not in VALID_MOD_PSOS):
            reasons.append(f"invalid or missing mod_u8_pso={mod_pso!r}")
    if strict_full or prod_var is not None or raw_var is not None:
        if prod_var not in ("aligned", "general") or raw_var not in ("aligned", "general"):
            reasons.append(f"invalid or missing PSO variant (prod={prod_var!r}, raw={raw_var!r})")
        elif prod_var != raw_var:
            reasons.append(f"PSO variant mismatch (prod={prod_var!r} != raw={raw_var!r})")
        elif strict_full and (mod_var not in ("aligned", "general") or mod_var != prod_var):
            reasons.append(f"PSO variant mismatch (prod={prod_var!r} != mod_u8={mod_var!r})")
        if isinstance(prod_pso, str) and prod_var in ("aligned", "general"):
            derived_pv, _ = _pso_variant_from_name(prod_pso)
            if derived_pv != prod_var:
                reasons.append(f"production_pso ({prod_pso!r}) disagrees with variant ({prod_var!r})")
        if isinstance(raw_pso, str) and raw_var in ("aligned", "general"):
            derived_rv, _ = _pso_variant_from_name(raw_pso)
            if derived_rv != raw_var:
                reasons.append(f"raw_pso ({raw_pso!r}) disagrees with variant ({raw_var!r})")
        if isinstance(mod_pso, str) and mod_var in ("aligned", "general"):
            derived_mv, _ = _pso_variant_from_name(mod_pso)
            if derived_mv != mod_var:
                reasons.append(f"mod_u8_pso ({mod_pso!r}) disagrees with variant ({mod_var!r})")
    if strict_full or num_domain is not None:
        if num_domain != "native_total_ms":
            reasons.append(f"invalid or missing numerator_timing_domain={num_domain!r}")
    if den_domain != "gemm_gpu_ms":
        reasons.append(f"invalid or missing denominator_timing_domain={den_domain!r}; requires gemm_gpu_ms")

    raw_sample_med = None
    if strict_full:
        raw_sample_key = "gemm_gpu_ms"
        detail_med_key = "median_gpu_ms"
        detail_raw_ms = _positive_ms(raw_run.get(detail_med_key))
        if detail_raw_ms is None:
            reasons.append(f"missing or non-positive detail.runs.raw.{detail_med_key}")
        elif raw_ms is not None and _rel_mismatch(raw_ms, detail_raw_ms, 1e-3):
            reasons.append(
                f"raw_gpu_ms ({raw_ms:.6f}) disagrees with detail.runs.raw.{detail_med_key} ({detail_raw_ms:.6f})"
            )

        raw_samples = raw_run.get("samples")
        raw_sample_med = _sample_median_ms(raw_samples, raw_sample_key)
        if raw_sample_med is None:
            reasons.append(f"missing valid raw baseline {raw_sample_key} samples")
        elif raw_ms is not None and _rel_mismatch(raw_ms, raw_sample_med, 1e-3):
            reasons.append(
                f"raw_gpu_ms ({raw_ms:.6f}) disagrees with raw sample median ({raw_sample_med:.6f})"
            )

        mod_ms = _positive_ms(baselines.get("mod_u8_gpu_ms"))
        detail_mod_ms = _positive_ms(mod_run.get(detail_med_key))
        if detail_mod_ms is None:
            reasons.append(f"missing or non-positive detail.runs.mod_u8.{detail_med_key}")
        elif mod_ms is not None and _rel_mismatch(mod_ms, detail_mod_ms, 1e-3):
            reasons.append(
                f"mod_u8_gpu_ms ({mod_ms:.6f}) disagrees with detail.runs.mod_u8.{detail_med_key} ({detail_mod_ms:.6f})"
            )
        mod_samples = mod_run.get("samples")
        mod_sample_med = _sample_median_ms(mod_samples, raw_sample_key)
        if mod_sample_med is None:
            reasons.append(f"missing valid mod_u8 baseline {raw_sample_key} samples")
        elif detail_mod_ms is not None and _rel_mismatch(detail_mod_ms, mod_sample_med, 1e-3):
            reasons.append(
                f"detail.runs.mod_u8.{detail_med_key} ({detail_mod_ms:.6f}) disagrees with mod_u8 sample median ({mod_sample_med:.6f})"
            )

        a1_samples = alpha1_row.get("samples") if isinstance(alpha1_row, dict) else None
        for label, samples, key, expected_pso in (
            ("alpha_1_beta_0", a1_samples, "gemm_pso", prod_pso),
            ("raw baseline", raw_samples, "pso_name", raw_pso),
            ("mod_u8 baseline", mod_samples, "pso_name", mod_pso),
        ):
            if isinstance(samples, list):
                for index, record in enumerate(samples):
                    if isinstance(record, dict) and record.get(key) != expected_pso:
                        reasons.append(
                            f"{label} sample[{index}] {key}={record.get(key)!r}, expected {expected_pso!r}"
                        )
        if "s" in detail and _strict_nonneg_int(detail["s"]) != 14:
            reasons.append(f"matched baseline s={detail['s']!r}, expected 14")
        if expected_batches is None or expected_per_batch is None:
            reasons.append("missing or invalid protocol.batches / protocol.samples in full run")
        else:
            for iss in _validate_batch_samples(
                a1_samples,
                value_key="native_ms",
                expected_batches=expected_batches,
                expected_per_batch=expected_per_batch,
            ):
                reasons.append(f"alpha_1_beta_0 {iss}")
            for iss in _validate_batch_samples(
                raw_samples,
                value_key=raw_sample_key,
                expected_batches=expected_batches,
                expected_per_batch=expected_per_batch,
            ):
                reasons.append(f"raw baseline {iss}")
            for iss in _validate_batch_samples(
                mod_samples,
                value_key=raw_sample_key,
                expected_batches=expected_batches,
                expected_per_batch=expected_per_batch,
            ):
                reasons.append(f"mod_u8 baseline {iss}")

    meta_summary = {
        "geometry_matched": geo_flag is True and not reasons,
        "raw_denominator": raw_denom,
        "numerator_timing_domain": num_domain,
        "denominator_timing_domain": den_domain,
        "production_pso": prod_pso,
        "raw_pso": raw_pso,
        "production_pso_variant": prod_var,
        "raw_pso_variant": raw_var,
        "raw_sample_median_ms": raw_sample_med,
    }
    return (len(reasons) == 0), reasons, meta_summary


def _breakeven_protocol(schema_version: object, protocol: dict, breakeven: dict) -> str:
    per_batch = protocol.get("breakeven_per_batch_warmups")
    section_protocol = breakeven.get("protocol")
    section_per_batch = isinstance(section_protocol, dict) and section_protocol.get("per_batch_warmups") is True
    if (_strict_nonneg_int(schema_version) or 1) >= 2:
        if per_batch is False:
            return "legacy"
        warmups = _strict_nonneg_int(protocol.get("warmups"))
        if (
            per_batch is True
            and breakeven.get("status") == "measured"
            and section_per_batch
            and warmups is not None
            and (warmups > 0 or protocol.get("quick") is True)
            and _strict_nonneg_int(section_protocol.get("warmups_per_batch_backend")) == warmups
        ):
            return "steady_state"
        return "invalid"

    # Schema v1 treated warmed sweeps as experiments and the unmarked sweep as formal.
    if per_batch is True or section_per_batch:
        return "experimental"
    return "historical"


def _full_protocol_issues(protocol: dict, fingerprint: dict) -> list[str]:
    issues: list[str] = []
    for field, minimum in (("batches", 2), ("samples", 2), ("warmups", 1)):
        if (_strict_nonneg_int(protocol.get(field)) or 0) < minimum:
            issues.append(f"full protocol requires {field} >= {minimum}")
    if protocol.get("order_protocol") != "ABBA":
        issues.append("full protocol requires ABBA order")

    snapshots = [("start", fingerprint.get("metal"))]
    if "end_power_thermal" in fingerprint:
        snapshots.append(("end", fingerprint["end_power_thermal"]))
    elif protocol.get("timed_sample_dispatch") is True:
        issues.append("missing end_power_thermal snapshot for timed_sample_dispatch archive")
    for phase, info in snapshots:
        metal = info if isinstance(info, dict) else {}
        if metal.get("power_source") != "AC Power":
            issues.append(f"{phase} power_source={metal.get('power_source')!r}; requires AC Power")
        if metal.get("low_power_mode") is not False:
            issues.append(f"{phase} low_power_mode={metal.get('low_power_mode')!r}; requires false")
        if metal.get("thermal_state") != "nominal":
            issues.append(f"{phase} thermal_state={metal.get('thermal_state')!r}; requires nominal")
    return issues


def classify_gates(result: dict) -> dict:
    """Classify numerical gates ('gate' on ALL devices) and M5 perf gates ('diagnostic' on pre-Apple10)."""
    if not isinstance(result, dict):
        result = {}
    raw_fp = result.get("fingerprint")
    fp = raw_fp if isinstance(raw_fp, dict) else {}
    apple10 = is_apple10_device(fp)
    perf_class = "gate" if apple10 else "diagnostic"
    sections = result.get("sections", {}) if isinstance(result.get("sections"), dict) else {}
    proto = result.get("protocol") if isinstance(result.get("protocol"), dict) else {}
    require_sample_dispatch = proto.get("timed_sample_dispatch") is True
    proto_quick_raw = proto.get("quick")
    is_quick = proto_quick_raw is True
    proto_has_sections_key = "sections" in proto
    proto_quick_invalid = ("quick" in proto or proto_has_sections_key) and not isinstance(proto_quick_raw, bool)
    raw_proto_sections = proto.get("sections")
    proto_sections_invalid = False
    requested_sections: set[str] | None = None
    if proto_has_sections_key:
        if (
            isinstance(raw_proto_sections, list)
            and len(raw_proto_sections) > 0
            and all(isinstance(s, str) and s in VALID_SECTIONS for s in raw_proto_sections)
            and len(set(raw_proto_sections)) == len(raw_proto_sections)
        ):
            requested_sections = set(raw_proto_sections)
        else:
            proto_sections_invalid = True
    protocol_invalid = (not is_quick) and (proto_sections_invalid or proto_quick_invalid)
    full_requested = (
        (proto_quick_raw is False)
        and (not protocol_invalid)
        and (requested_sections is not None)
        and set(VALID_SECTIONS).issubset(requested_sections)
    )
    raw_breakeven = sections.get("breakeven")
    breakeven_protocol = _breakeven_protocol(
        result.get("schema_version"), proto, raw_breakeven if isinstance(raw_breakeven, dict) else {},
    )
    comparison_breakeven = breakeven_protocol in ("legacy", "experimental")
    warmup_issue = (
        "schema v2 breakeven requires matching per-batch warmup flags and counts in the run and measured section"
        if breakeven_protocol == "invalid"
        else None
    )
    protocol_issues = _full_protocol_issues(proto, fp) if full_requested and not comparison_breakeven else []
    if full_requested and warmup_issue:
        protocol_issues.append(warmup_issue)
    is_full_protocol = full_requested and not comparison_breakeven and not protocol_issues

    proto_batches = proto.get("batches")
    proto_samples = proto.get("samples")
    expected_batches: int | None = None
    expected_per_batch: int | None = None
    expected_samples: int | None = None
    if (
        isinstance(proto_batches, (int, np.integer))
        and not isinstance(proto_batches, (bool, np.bool_))
        and isinstance(proto_samples, (int, np.integer))
        and not isinstance(proto_samples, (bool, np.bool_))
        and int(proto_batches) > 0
        and int(proto_samples) > 0
    ):
        expected_batches = int(proto_batches)
        expected_per_batch = int(proto_samples)
        expected_samples = expected_batches * expected_per_batch

    def _section_mandatory(sec_name: str) -> bool:
        return (not is_quick) and (requested_sections is not None) and (sec_name in requested_sections)

    coeff_strict = _section_mandatory("coeff")
    layout_strict = _section_mandatory("layout")
    breakeven_strict = _section_mandatory("breakeven")
    solver_strict = _section_mandatory("solver")

    gates: dict[str, dict] = {}

    # 1) Numerical Gate: 64-point Fraction 0-ULP quantized parity (coeff)
    coeff = sections.get("coeff", {}) if isinstance(sections.get("coeff"), dict) else {}
    if coeff.get("status") == "measured":
        raw_audits = coeff.get("fraction_audits")
        if not isinstance(raw_audits, list) or not raw_audits:
            gates["numerics_coeff_fraction"] = {
                "classification": "gate",
                "status": "failed",
                "measured_value": None,
                "threshold": "0 ULP quantized parity, 0 range violations",
                "meets_target": False,
                "audit_count": 0,
                "quantized_mismatch_count": None,
                "range_violations": None,
                "reason": "coeff section measured with empty or invalid fraction_audits",
            }
        else:
            mismatches = 0
            violations = 0
            max_q_ulp: int | None = None
            any_qu_invalid = False
            audit_invalid = False
            reasons_c: list[str] = []
            seen_audit_pairs: set[tuple[int, str]] = set()
            for idx, a in enumerate(raw_audits):
                if not isinstance(a, dict):
                    audit_invalid = True
                    any_qu_invalid = True
                    reasons_c.append(f"fraction_audits[{idx}] is not a dict")
                    continue
                mm = _strict_nonneg_int(a.get("quantized_mismatch_count"))
                rv = _strict_nonneg_int(a.get("range_violations"))
                qu = _strict_nonneg_int(a.get("quantized_max_ulp"))
                pc = _strict_nonneg_int(a.get("point_count"))
                sv = _strict_nonneg_int(a.get("s"))
                if mm is None:
                    audit_invalid = True
                    reasons_c.append(
                        f"fraction_audits[{idx}] invalid quantized_mismatch_count={a.get('quantized_mismatch_count')!r}"
                    )
                else:
                    mismatches += mm
                if rv is None:
                    audit_invalid = True
                    reasons_c.append(
                        f"fraction_audits[{idx}] invalid range_violations={a.get('range_violations')!r}"
                    )
                else:
                    violations += rv
                if qu is None:
                    audit_invalid = True
                    any_qu_invalid = True
                    reasons_c.append(
                        f"fraction_audits[{idx}] invalid quantized_max_ulp={a.get('quantized_max_ulp')!r}"
                    )
                else:
                    max_q_ulp = qu if max_q_ulp is None else max(max_q_ulp, qu)
                if pc is None or pc <= 0:
                    audit_invalid = True
                    reasons_c.append(f"fraction_audits[{idx}] invalid point_count={a.get('point_count')!r}")
                if a.get("status") != "passed":
                    audit_invalid = True
                    reasons_c.append(f"fraction_audits[{idx}] status={a.get('status')!r}")
                case_val = a.get("case")
                if not isinstance(case_val, str) or not case_val:
                    audit_invalid = True
                    reasons_c.append(f"fraction_audits[{idx}] invalid case={case_val!r}")
                elif sv is not None:
                    pair = (sv, case_val)
                    if pair in seen_audit_pairs:
                        audit_invalid = True
                        reasons_c.append(f"duplicate fraction audit (s={sv}, case={case_val!r})")
                    else:
                        seen_audit_pairs.add(pair)
                elif "s" in a or coeff_strict:
                    audit_invalid = True
                    reasons_c.append(f"fraction_audits[{idx}] invalid s={a.get('s')!r}")
                if "quantized_bit_exact" in a and a.get("quantized_bit_exact") is not True:
                    audit_invalid = True
                    reasons_c.append(
                        f"fraction_audits[{idx}] quantized_bit_exact={a.get('quantized_bit_exact')!r}"
                    )
            audit_ok = (
                (not audit_invalid)
                and (max_q_ulp is not None)
                and mismatches == 0
                and violations == 0
                and max_q_ulp == 0
            )
            if mismatches > 0 or violations > 0 or (max_q_ulp is not None and max_q_ulp > 0):
                reasons_c.append(
                    f"mismatches={mismatches}, range_violations={violations}, max_q_ulp={max_q_ulp}"
                )
            raw_cases_obj = coeff.get("cases")
            if "cases" in coeff and not isinstance(raw_cases_obj, list):
                reasons_c.append("coeff cases is not a list")
            raw_cases = raw_cases_obj if isinstance(raw_cases_obj, list) else []
            cases_by_name: dict[str, dict] = {}
            for idx, item in enumerate(raw_cases):
                if not isinstance(item, dict):
                    reasons_c.append(f"coeff cases[{idx}] is not a dict")
                    continue
                cname = item.get("name")
                if not isinstance(cname, str) or not cname:
                    reasons_c.append(f"coeff cases[{idx}] invalid name={cname!r}")
                    continue
                if cname in cases_by_name:
                    reasons_c.append(f"duplicate coeff case name={cname!r}")
                    continue
                cases_by_name[cname] = item
            if coeff_strict:
                if coeff.get("shape") != FULL_COEFF_SHAPE:
                    reasons_c.append(f"coeff shape {coeff.get('shape')} != {FULL_COEFF_SHAPE}")
                required_audits = {(s_a, c_n) for s_a in COEFF_AUDIT_S_VALUES for c_n, _, _ in COEFF_AUDIT_CASES}
                missing_audits = sorted(required_audits - seen_audit_pairs)
                if missing_audits:
                    reasons_c.append(f"missing fraction audits: {missing_audits}")
                if any(
                    (_strict_nonneg_int(a.get("point_count")) or 0) < 64
                    for a in raw_audits
                    if isinstance(a, dict)
                ):
                    reasons_c.append("fraction audit has fewer than 64 points")
                missing_cases = [c.name for c in COEFF_CASES if c.name not in cases_by_name]
                if missing_cases:
                    reasons_c.append(f"missing coeff cases: {missing_cases}")
                elif expected_batches is None or expected_per_batch is None:
                    reasons_c.append("missing or invalid protocol.batches / protocol.samples in full run")
                else:
                    for idx, item in enumerate(raw_cases):
                        if not isinstance(item, dict):
                            continue
                        cname = item.get("name")
                        clabel = cname if isinstance(cname, str) and cname else f"cases[{idx}]"
                        for iss in _validate_batch_samples(
                            item.get("samples"),
                            value_key="native_ms",
                            expected_batches=expected_batches,
                            expected_per_batch=expected_per_batch,
                        ):
                            reasons_c.append(f"coeff case {clabel} {iss}")
            passed = audit_ok and not reasons_c
            gates["numerics_coeff_fraction"] = {
                "classification": "gate",
                "status": "passed" if passed else "failed",
                "measured_value": None if any_qu_invalid else max_q_ulp,
                "threshold": "0 ULP quantized parity, 0 range violations",
                "meets_target": passed,
                "audit_count": len(raw_audits),
                "quantized_mismatch_count": mismatches,
                "range_violations": violations,
                "reason": "; ".join(reasons_c),
            }
    elif coeff_strict:
        gates["numerics_coeff_fraction"] = {
            "classification": "gate",
            "status": "failed",
            "measured_value": None,
            "threshold": "0 ULP quantized parity, 0 range violations",
            "meets_target": False,
            "reason": "mandatory coeff section or fraction audits missing in full run",
        }
    else:
        gates["numerics_coeff_fraction"] = {
            "classification": "gate",
            "status": "unavailable",
            "measured_value": None,
            "threshold": "0 ULP quantized parity, 0 range violations",
            "meets_target": None,
            "reason": "coeff section not measured",
        }

    # 2) Numerical Gate: 8-way layout & swizzle bit-for-bit SHA256 digest parity
    layout = sections.get("layout", {}) if isinstance(sections.get("layout"), dict) else {}
    if layout.get("status") == "measured":
        canon_sha = layout.get("canonical_sha256")
        canon_sha_ok = _is_valid_sha256(canon_sha)
        layout_rows = layout.get("layouts", []) if isinstance(layout.get("layouts"), list) else []
        sw_sec = layout.get("swizzle", {}) if isinstance(layout.get("swizzle"), dict) else {}
        sw_cases = sw_sec.get("cases", []) if isinstance(sw_sec.get("cases"), list) else []
        sw_baseline_sha = sw_sec.get("baseline_sha256")

        layouts_ok = (
            canon_sha_ok
            and (layout.get("all_layouts_bit_exact") is True)
            and bool(layout_rows)
            and all(
                isinstance(r, dict)
                and (r.get("canonical_bits_match") is True)
                and (r.get("c_sha256") == canon_sha)
                for r in layout_rows
            )
        )
        swizzle_ok = (
            canon_sha_ok
            and (sw_baseline_sha == canon_sha)
            and (sw_sec.get("all_digests_match") is True)
            and bool(sw_cases)
            and all(
                isinstance(r, dict)
                and (r.get("digest_matches_swizzle0") is True)
                and (r.get("c_sha256") == canon_sha)
                and (_strict_nonneg_int(r.get("swizzle_log2")) is not None)
                for r in sw_cases
            )
        )
        canon_err = _finite_float(layout.get("canonical_rel_err_vs_fp64"))
        canon_ok = (
            (layout.get("canonical_accurate") is True)
            and (canon_err is not None)
            and (0.0 <= canon_err < 1e-12)
        )
        reasons_l: list[str] = []
        if not canon_sha_ok:
            reasons_l.append("missing or invalid canonical_sha256")
        if not layouts_ok:
            reasons_l.append("layout SHA256 mismatch")
        if not swizzle_ok:
            reasons_l.append("swizzle SHA256 mismatch")
        if not canon_ok:
            reasons_l.append("canonical output exceeded FP64 tolerance")
        layout_by_key: dict[str, dict] = {}
        for idx, r in enumerate(layout_rows):
            if not isinstance(r, dict):
                reasons_l.append(f"layout[{idx}] is not a dict")
                continue
            rkey = r.get("key")
            if not isinstance(rkey, str) or not rkey:
                reasons_l.append(f"layout[{idx}] invalid key={rkey!r}")
            elif rkey in layout_by_key:
                reasons_l.append(f"duplicate layout key={rkey!r}")
            else:
                layout_by_key[rkey] = r
        sw_by_val: dict[int, dict] = {}
        for idx, r in enumerate(sw_cases):
            if not isinstance(r, dict):
                reasons_l.append(f"swizzle[{idx}] is not a dict")
                continue
            sw_v = _strict_nonneg_int(r.get("swizzle_log2"))
            if sw_v is None:
                reasons_l.append(f"swizzle[{idx}] invalid swizzle_log2={r.get('swizzle_log2')!r}")
            elif sw_v in sw_by_val:
                reasons_l.append(f"duplicate swizzle_log2={sw_v}")
            else:
                sw_by_val[sw_v] = r
        if layout_strict:
            if layout.get("shape") != FULL_LAYOUT_SHAPE:
                reasons_l.append(f"layout shape {layout.get('shape')} != {FULL_LAYOUT_SHAPE}")
            required_layout_keys = {f"{on}_{tn}" for on, _ in LAYOUT_ORDERS for tn, _, _ in LAYOUT_TRANS}
            missing_l = sorted(required_layout_keys - set(layout_by_key))
            if missing_l:
                reasons_l.append(f"missing layouts: {missing_l}")
            elif expected_batches is None or expected_per_batch is None:
                reasons_l.append("missing or invalid protocol.batches / protocol.samples in full run")
            else:
                for idx, r in enumerate(layout_rows):
                    if not isinstance(r, dict):
                        continue
                    rkey = r.get("key")
                    rlabel = rkey if isinstance(rkey, str) and rkey else f"layout[{idx}]"
                    for iss in _validate_batch_samples(
                        r.get("samples"),
                        value_key="native_ms",
                        expected_batches=expected_batches,
                        expected_per_batch=expected_per_batch,
                    ):
                        reasons_l.append(f"layout {rlabel} {iss}")
            missing_sw = [sw for sw in SWIZZLE_LOG2_VALUES if sw not in sw_by_val]
            if missing_sw:
                reasons_l.append(f"missing swizzle cases: {missing_sw}")
            elif expected_batches is not None and expected_per_batch is not None:
                for idx, r in enumerate(sw_cases):
                    if not isinstance(r, dict):
                        continue
                    sw_v = _strict_nonneg_int(r.get("swizzle_log2"))
                    slabel = str(sw_v) if sw_v is not None else f"swizzle[{idx}]"
                    for iss in _validate_batch_samples(
                        r.get("samples"),
                        value_key="native_ms",
                        expected_batches=expected_batches,
                        expected_per_batch=expected_per_batch,
                    ):
                        reasons_l.append(f"swizzle {slabel} {iss}")
        passed = layouts_ok and swizzle_ok and canon_ok and not reasons_l
        gates["numerics_layout_swizzle"] = {
            "classification": "gate",
            "status": "passed" if passed else "failed",
            "measured_value": passed,
            "threshold": "exact SHA256 parity across 8 layouts & swizzle_log2 in {0,2,3}",
            "meets_target": passed,
            "all_layouts_bit_exact": layouts_ok,
            "all_swizzle_digests_match": swizzle_ok,
            "canonical_accurate": canon_ok,
            "reason": "; ".join(reasons_l),
        }
    elif layout_strict:
        gates["numerics_layout_swizzle"] = {
            "classification": "gate",
            "status": "failed",
            "measured_value": None,
            "threshold": "exact SHA256 parity across 8 layouts & swizzle_log2 in {0,2,3}",
            "meets_target": False,
            "reason": "mandatory layout section not measured in full run",
        }
    else:
        gates["numerics_layout_swizzle"] = {
            "classification": "gate",
            "status": "unavailable",
            "measured_value": None,
            "threshold": "exact SHA256 parity across 8 layouts & swizzle_log2 in {0,2,3}",
            "meets_target": None,
            "reason": "layout section not measured",
        }

    # 3) Numerical Gate: Solver O(1) HPL backward error across EVERY config and EVERY sample
    solver = sections.get("solver", {}) if isinstance(sections.get("solver"), dict) else {}
    if solver.get("status") == "measured":
        raw_lu_map = solver.get("lu")
        raw_chol_map = solver.get("cholesky")
        lu_map = raw_lu_map if isinstance(raw_lu_map, dict) else {}
        chol_map = raw_chol_map if isinstance(raw_chol_map, dict) else {}
        bad_groups: list[str] = []
        all_rows: list[tuple[str, int | None, object]] = []
        require_config_metadata = requested_sections is not None and "solver" in requested_sections
        if "lu" in solver and not isinstance(raw_lu_map, dict):
            bad_groups.append("lu(not_a_dict)")
        if "cholesky" in solver and not isinstance(raw_chol_map, dict):
            bad_groups.append("cholesky(not_a_dict)")
        for fam_name, fam_map in (("lu", lu_map), ("cholesky", chol_map)):
            for grp_k, grp_v in fam_map.items():
                if not isinstance(grp_v, list):
                    bad_groups.append(f"{fam_name}[{grp_k}](not_a_list)")
                    continue
                expected_n = _strict_nonneg_int(grp_k)
                if isinstance(grp_k, str) and grp_k.isascii() and grp_k.isdecimal():
                    try:
                        expected_n = int(grp_k)
                    except ValueError:
                        pass
                if not expected_n:
                    bad_groups.append(f"{fam_name}[{grp_k!r}](invalid group size)")
                seen_grp_names: set[str] = set()
                for item in grp_v:
                    all_rows.append((fam_name, expected_n, item))
                    if isinstance(item, dict):
                        rname = item.get("name")
                        if isinstance(rname, str) and rname:
                            if rname in seen_grp_names:
                                bad_groups.append(f"{fam_name}[{grp_k}](duplicate:{rname})")
                            else:
                                seen_grp_names.add(rname)
        if not all_rows and not bad_groups:
            gates["numerics_solver_backward_err"] = {
                "classification": "gate",
                "status": "failed",
                "measured_value": None,
                "threshold": f"info==0, hpl_backward_err <= {SOLVER_HPL_BACKWARD_ERR_LIMIT}",
                "meets_target": False,
                "reason": "solver section measured 0 configurations",
            }
        else:
            bad_rows: list[str] = list(bad_groups)
            max_bwd: float | None = None
            has_nonfinite_bwd = False

            if solver_strict:
                if expected_samples is None:
                    bad_rows.append("missing or invalid protocol.batches / protocol.samples in full run")
                if solver.get("sizes") != FULL_SOLVER_SIZES:
                    bad_rows.append(f"solver sizes {solver.get('sizes')} != {FULL_SOLVER_SIZES}")
                if solver.get("nb_values") != FULL_SOLVER_NB_VALUES:
                    bad_rows.append(f"solver nb_values {solver.get('nb_values')} != {FULL_SOLVER_NB_VALUES}")
                for req_n in FULL_SOLVER_SIZES:
                    n_key = str(req_n)
                    lu_grp = lu_map.get(n_key)
                    if not isinstance(lu_grp, list) or not lu_grp:
                        bad_rows.append(f"missing solver lu rows for N={req_n}")
                    else:
                        seen_lu = {
                            rname
                            for r in lu_grp
                            if isinstance(r, dict) and isinstance((rname := r.get("name")), str) and rname
                        }
                        exp_lu = _expected_solver_config_names("lu", req_n, FULL_SOLVER_NB_VALUES)
                        miss_lu = [nm for nm in exp_lu if nm not in seen_lu]
                        if miss_lu:
                            bad_rows.append(f"missing solver lu configs for N={req_n}: {miss_lu[:4]}")
                    chol_grp = chol_map.get(n_key)
                    if not isinstance(chol_grp, list) or not chol_grp:
                        bad_rows.append(f"missing solver cholesky rows for N={req_n}")
                    else:
                        seen_chol = {
                            rname
                            for r in chol_grp
                            if isinstance(r, dict) and isinstance((rname := r.get("name")), str) and rname
                        }
                        exp_chol = _expected_solver_config_names("cholesky", req_n, FULL_SOLVER_NB_VALUES)
                        miss_chol = [nm for nm in exp_chol if nm not in seen_chol]
                        if miss_chol:
                            bad_rows.append(f"missing solver cholesky configs for N={req_n}: {miss_chol[:4]}")

            def _nf_flag_bad(rec: dict, flag_key: str, *, required: bool) -> bool:
                if flag_key not in rec:
                    return required
                return rec.get(flag_key) is not False

            for row_idx, (kind, expected_n, row) in enumerate(all_rows):
                if not isinstance(row, dict):
                    bad_rows.append(f"row[{row_idx}](not_a_dict)")
                    continue
                rname_raw = row.get("name")
                name_valid = isinstance(rname_raw, str) and bool(rname_raw)
                rname = rname_raw if name_valid else f"row[{row_idx}]"
                r_info = row.get("info")
                if row.get("status") != "measured" or isinstance(r_info, (bool, np.bool_)) or r_info != 0:
                    bad_rows.append(f"{rname}(info={r_info},status={row.get('status')})")
                    continue

                row_issues: list[str] = []
                if not name_valid:
                    row_issues.append(f"name={rname_raw!r}")
                row_n = _strict_nonneg_int(row.get("N"))
                if not row_n or row_n != expected_n:
                    row_issues.append(f"N={row.get('N')!r}, expected {expected_n} from group")
                row_kind = row.get("kind")
                if (require_config_metadata or "kind" in row) and (
                    not isinstance(row_kind, str) or row_kind != kind
                ):
                    row_issues.append(f"kind={row_kind!r}, expected {kind} from group")
                named_nb = re.search(r"_nb([1-9][0-9]*)\Z", rname)
                if require_config_metadata or "nb" in row:
                    nb = _strict_nonneg_int(row.get("nb"))
                    if not nb:
                        row_issues.append(f"invalid nb={row.get('nb')!r}")
                    elif named_nb and str(nb) != named_nb.group(1):
                        row_issues.append(f"nb={nb}, expected {named_nb.group(1)} from config name")
                if "has_nonfinite_metrics" in row:
                    if row.get("has_nonfinite_metrics") is not False:
                        row_issues.append(f"has_nonfinite_metrics={row.get('has_nonfinite_metrics')!r}")
                elif solver_strict:
                    row_issues.append("has_nonfinite_metrics=missing")

                if "all_samples_info_zero" in row:
                    if row.get("all_samples_info_zero") is not True:
                        row_issues.append(f"all_samples_info_zero={row.get('all_samples_info_zero')!r}")
                elif solver_strict:
                    row_issues.append("all_samples_info_zero=missing")

                bwd_raw = row.get("hpl_backward_err")
                bwd_nf = _nf_flag_bad(row, "hpl_backward_err_nonfinite", required=solver_strict) or _is_nonfinite_value(bwd_raw)
                bwd = None if bwd_nf else _finite_float(bwd_raw)

                fres_raw = row.get("factor_res")
                fres_nf = _nf_flag_bad(row, "factor_res_nonfinite", required=solver_strict) or _is_nonfinite_value(fres_raw)
                fres = None if fres_nf else _finite_float(fres_raw)

                rinf_raw = row.get("rel_res_inf")
                rinf_nf = _nf_flag_bad(row, "rel_res_inf_nonfinite", required=solver_strict) or _is_nonfinite_value(rinf_raw)
                rinf = None if rinf_nf else _finite_float(rinf_raw)

                r2_raw = row.get("rel_res_2")
                r2_nf = _nf_flag_bad(row, "rel_res_2_nonfinite", required=solver_strict) or _is_nonfinite_value(r2_raw)
                r2 = None if r2_nf else _finite_float(r2_raw)

                if bwd is not None and bwd >= 0.0:
                    max_bwd = bwd if max_bwd is None else max(max_bwd, bwd)
                if bwd_nf or bwd is None or bwd < 0.0 or bwd > SOLVER_HPL_BACKWARD_ERR_LIMIT:
                    row_issues.append(f"hpl_err={'nonfinite' if bwd_nf else bwd_raw}")
                    if bwd_nf or bwd is None:
                        has_nonfinite_bwd = True

                if fres_nf:
                    row_issues.append("factor_res=nonfinite")
                elif fres_raw is not None:
                    if fres is None or fres < 0.0 or fres > SOLVER_FACTOR_RES_LIMIT:
                        row_issues.append(f"factor_res={fres_raw}")
                elif solver_strict:
                    row_issues.append("factor_res=missing")

                if rinf_nf:
                    row_issues.append("rel_res_inf=nonfinite")
                elif rinf_raw is not None and (rinf is None or rinf < 0.0):
                    row_issues.append(f"rel_res_inf={rinf_raw}")
                elif solver_strict and rinf_raw is None:
                    row_issues.append("rel_res_inf=missing")

                if r2_nf:
                    row_issues.append("rel_res_2=nonfinite")
                elif r2_raw is not None and (r2 is None or r2 < 0.0):
                    row_issues.append(f"rel_res_2={r2_raw}")
                elif solver_strict and r2_raw is None:
                    row_issues.append("rel_res_2=missing")

                # Inspect EVERY individual sample when recorded
                sample_rows = row.get("samples")
                if isinstance(sample_rows, list):
                    if solver_strict and expected_batches is not None and expected_per_batch is not None:
                        for iss in _validate_batch_samples(
                            sample_rows,
                            value_key="total_ms",
                            expected_batches=expected_batches,
                            expected_per_batch=expected_per_batch,
                        ):
                            row_issues.append(f"samples:{iss}")
                    for s_idx, s_row in enumerate(sample_rows):
                        if not isinstance(s_row, dict):
                            row_issues.append(f"sample[{s_idx}]=invalid")
                            continue
                        if "info" not in s_row:
                            if solver_strict:
                                row_issues.append(f"sample[{s_idx}].info=missing")
                        else:
                            s_info = s_row.get("info")
                            if isinstance(s_info, (bool, np.bool_)) or s_info != 0:
                                row_issues.append(f"sample[{s_idx}].info={s_info}")

                        if "has_nonfinite_metrics" in s_row and s_row.get("has_nonfinite_metrics") is not False:
                            row_issues.append(
                                f"sample[{s_idx}].has_nonfinite_metrics={s_row.get('has_nonfinite_metrics')!r}"
                            )

                        has_s_hpl = "hpl_backward_err" in s_row or "hpl_backward_err_nonfinite" in s_row
                        if solver_strict and (
                            "hpl_backward_err" not in s_row or "hpl_backward_err_nonfinite" not in s_row
                        ):
                            row_issues.append(f"sample[{s_idx}].hpl_err=missing")
                        elif has_s_hpl:
                            s_bwd_raw = s_row.get("hpl_backward_err")
                            s_bwd_nf = _nf_flag_bad(
                                s_row, "hpl_backward_err_nonfinite", required=solver_strict
                            ) or _is_nonfinite_value(s_bwd_raw)
                            s_bwd = None if s_bwd_nf else _finite_float(s_bwd_raw)
                            if s_bwd is not None and s_bwd >= 0.0:
                                max_bwd = s_bwd if max_bwd is None else max(max_bwd, s_bwd)
                            if s_bwd_nf or s_bwd is None or s_bwd < 0.0 or s_bwd > SOLVER_HPL_BACKWARD_ERR_LIMIT:
                                row_issues.append(
                                    f"sample[{s_idx}].hpl_err={'nonfinite' if s_bwd_nf else s_bwd_raw}"
                                )
                                if s_bwd_nf or s_bwd is None:
                                    has_nonfinite_bwd = True

                        has_s_fres = "factor_res" in s_row or "factor_res_nonfinite" in s_row
                        if solver_strict and (
                            "factor_res" not in s_row or "factor_res_nonfinite" not in s_row
                        ):
                            row_issues.append(f"sample[{s_idx}].factor_res=missing")
                        elif has_s_fres:
                            s_f_raw = s_row.get("factor_res")
                            s_f_nf = _nf_flag_bad(
                                s_row, "factor_res_nonfinite", required=solver_strict
                            ) or _is_nonfinite_value(s_f_raw)
                            s_f = None if s_f_nf else _finite_float(s_f_raw)
                            if s_f_nf:
                                row_issues.append(f"sample[{s_idx}].factor_res=nonfinite")
                            elif s_f_raw is None:
                                if solver_strict:
                                    row_issues.append(f"sample[{s_idx}].factor_res=missing")
                            elif s_f is None or s_f < 0.0 or s_f > SOLVER_FACTOR_RES_LIMIT:
                                row_issues.append(f"sample[{s_idx}].factor_res={s_f_raw}")

                        has_s_ri = "rel_res_inf" in s_row or "rel_res_inf_nonfinite" in s_row
                        if solver_strict and (
                            "rel_res_inf" not in s_row or "rel_res_inf_nonfinite" not in s_row
                        ):
                            row_issues.append(f"sample[{s_idx}].rel_res_inf=missing")
                        elif has_s_ri:
                            s_ri_raw = s_row.get("rel_res_inf")
                            s_ri_nf = _nf_flag_bad(
                                s_row, "rel_res_inf_nonfinite", required=solver_strict
                            ) or _is_nonfinite_value(s_ri_raw)
                            s_ri = None if s_ri_nf else _finite_float(s_ri_raw)
                            if s_ri_nf:
                                row_issues.append(f"sample[{s_idx}].rel_res_inf=nonfinite")
                            elif s_ri_raw is None:
                                if solver_strict:
                                    row_issues.append(f"sample[{s_idx}].rel_res_inf=missing")
                            elif s_ri is None or s_ri < 0.0:
                                row_issues.append(f"sample[{s_idx}].rel_res_inf={s_ri_raw}")

                        has_s_r2 = "rel_res_2" in s_row or "rel_res_2_nonfinite" in s_row
                        if solver_strict and (
                            "rel_res_2" not in s_row or "rel_res_2_nonfinite" not in s_row
                        ):
                            row_issues.append(f"sample[{s_idx}].rel_res_2=missing")
                        elif has_s_r2:
                            s_r2_raw = s_row.get("rel_res_2")
                            s_r2_nf = _nf_flag_bad(
                                s_row, "rel_res_2_nonfinite", required=solver_strict
                            ) or _is_nonfinite_value(s_r2_raw)
                            s_r2 = None if s_r2_nf else _finite_float(s_r2_raw)
                            if s_r2_nf:
                                row_issues.append(f"sample[{s_idx}].rel_res_2=nonfinite")
                            elif s_r2_raw is None:
                                if solver_strict:
                                    row_issues.append(f"sample[{s_idx}].rel_res_2=missing")
                            elif s_r2 is None or s_r2 < 0.0:
                                row_issues.append(f"sample[{s_idx}].rel_res_2={s_r2_raw}")
                elif sample_rows is not None or solver_strict:
                    row_issues.append("samples=missing")

                if row_issues:
                    bad_rows.append(f"{kind}[{expected_n}] {rname}({','.join(row_issues)})")

            if has_nonfinite_bwd:
                max_bwd = None
            passed = not bad_rows
            gates["numerics_solver_backward_err"] = {
                "classification": "gate",
                "status": "passed" if passed else "failed",
                "measured_value": max_bwd,
                "threshold": f"info==0, hpl_backward_err <= {SOLVER_HPL_BACKWARD_ERR_LIMIT}",
                "meets_target": passed,
                "config_count": len(all_rows),
                "reason": "" if passed else f"failed configs: {', '.join(bad_rows[:5])}",
            }
    elif solver_strict:
        gates["numerics_solver_backward_err"] = {
            "classification": "gate",
            "status": "failed",
            "measured_value": None,
            "threshold": f"info==0, hpl_backward_err <= {SOLVER_HPL_BACKWARD_ERR_LIMIT}",
            "meets_target": False,
            "reason": solver.get("reason", "mandatory solver section not measured in full run"),
        }
    else:
        gates["numerics_solver_backward_err"] = {
            "classification": "gate",
            "status": "unavailable",
            "measured_value": None,
            "threshold": f"info==0, hpl_backward_err <= {SOLVER_HPL_BACKWARD_ERR_LIMIT}",
            "meets_target": None,
            "reason": solver.get("reason", "solver section not measured"),
        }

    # Helper to find alpha=1, beta=0 row from coeff section
    alpha1_matches: list[dict] = []
    if coeff.get("status") == "measured":
        raw_coeff_cases = coeff.get("cases") if isinstance(coeff.get("cases"), list) else []
        for item in raw_coeff_cases:
            if isinstance(item, dict) and item.get("name") == "alpha_1_beta_0":
                alpha1_matches.append(item)
    alpha1_row = alpha1_matches[0] if alpha1_matches else None
    duplicate_alpha1 = len(alpha1_matches) > 1
    is_4096 = coeff.get("shape") == FULL_COEFF_SHAPE
    coeff_mandatory_perf = apple10 and coeff_strict
    validate_coeff_perf = coeff_strict or (apple10 and not is_quick and is_4096)

    # 4) Performance Gate: 4096^3 s=14 >= 2.5 TFLOPS
    tflops_val = _positive_ms(alpha1_row.get("tflops")) if alpha1_row is not None else None
    a1_med_ms = _positive_ms(alpha1_row.get("median_ms")) if alpha1_row is not None else None
    a1_samples = alpha1_row.get("samples") if alpha1_row is not None else None
    a1_sample_med = _sample_median_ms(a1_samples, "native_ms")
    production_issues: list[str] = []
    if duplicate_alpha1:
        production_issues.append(f"duplicate alpha_1_beta_0 rows in coeff.cases ({len(alpha1_matches)})")
    if validate_coeff_perf and alpha1_row is not None:
        if _strict_nonneg_int(coeff.get("s")) != 14:
            production_issues.append(f"coeff s={coeff.get('s')!r}, expected 14")
        production_issues.extend(
            f"alpha_1_beta_0 {issue}"
            for issue in _dispatch_issues(alpha1_row, "metal", required=True, expected_s=14)
        )
        if isinstance(a1_samples, list):
            for index, sample in enumerate(a1_samples):
                if isinstance(sample, dict):
                    production_issues.extend(
                        f"alpha_1_beta_0 sample[{index}] {issue}"
                        for issue in _dispatch_issues(
                            sample, "metal", required=require_sample_dispatch, expected_s=14,
                        )
                    )
        if a1_med_ms is None:
            production_issues.append("alpha_1_beta_0 median_ms missing or non-positive")
        if a1_sample_med is None:
            production_issues.append("alpha_1_beta_0 native_ms samples missing")
        elif a1_med_ms is not None and _rel_mismatch(a1_med_ms, a1_sample_med):
            production_issues.append(
                f"alpha_1_beta_0 median_ms ({a1_med_ms:.6f}) disagrees with sample median ({a1_sample_med:.6f})"
            )

    tflops_issues = production_issues.copy()
    recomputed_tflops: float | None = None
    if validate_coeff_perf and alpha1_row is not None:
        if expected_batches is None or expected_per_batch is None:
            tflops_issues.append("missing or invalid protocol.batches / protocol.samples in full run")
        else:
            for iss in _validate_batch_samples(
                a1_samples,
                value_key="native_ms",
                expected_batches=expected_batches,
                expected_per_batch=expected_per_batch,
            ):
                tflops_issues.append(f"alpha_1_beta_0 {iss}")
        if is_4096:
            flops_in_tflops_ms = (2.0 * (4096.0 ** 3)) / 1e9
            if a1_med_ms is not None and tflops_val is not None:
                summarized_tflops = flops_in_tflops_ms / a1_med_ms
                if not math.isfinite(summarized_tflops) or _rel_mismatch(tflops_val, summarized_tflops):
                    tflops_issues.append(
                        f"recorded tflops ({tflops_val:.6f}) disagrees with median_ms ({summarized_tflops:.6f} TFLOPS)"
                    )
            if a1_sample_med is not None:
                recomputed_tflops = _positive_ms(flops_in_tflops_ms / a1_sample_med)
                if recomputed_tflops is None:
                    tflops_issues.append("non-finite or non-positive sample-derived throughput")

    if tflops_val is not None:
        effective_tflops = recomputed_tflops if recomputed_tflops is not None else tflops_val
        meets = effective_tflops >= M5_TFLOPS_THRESHOLD and not tflops_issues
        if not apple10:
            status = "diagnostic"
            reason = (
                "pre-Apple10 device (M5 Pro target gate recorded as diagnostic)"
                if not tflops_issues
                else f"pre-Apple10 diagnostic; {'; '.join(tflops_issues)}"
            )
        elif is_quick:
            status = "diagnostic"
            reason = f"measured at shape {coeff.get('shape')} (quick={is_quick}) rather than full {FULL_COEFF_SHAPE}"
        elif not is_4096:
            status = "failed" if coeff_mandatory_perf else "diagnostic"
            meets = False if coeff_mandatory_perf else meets
            reason = f"measured at shape {coeff.get('shape')} rather than full {FULL_COEFF_SHAPE}"
        elif tflops_issues:
            status = "failed"
            meets = False
            reason = "; ".join(tflops_issues)
        else:
            status = "passed" if meets else "failed"
            reason = "" if meets else f"{effective_tflops:.6f} TFLOPS < {M5_TFLOPS_THRESHOLD:.2f} TFLOPS"
        gates["perf_tflops_4096_s14"] = {
            "classification": perf_class,
            "status": status,
            "measured_value": effective_tflops,
            "recorded_tflops": tflops_val,
            "recomputed_tflops": recomputed_tflops,
            "threshold": M5_TFLOPS_THRESHOLD,
            "meets_target": meets,
            "shape": coeff.get("shape"),
            "reason": reason,
        }
    else:
        gates["perf_tflops_4096_s14"] = {
            "classification": perf_class,
            "status": "failed" if coeff_mandatory_perf else "unavailable",
            "measured_value": None,
            "threshold": M5_TFLOPS_THRESHOLD,
            "meets_target": False if coeff_mandatory_perf else None,
            "reason": "coeff alpha=1,beta=0 TFLOPS not measured or non-finite",
        }

    # 5) Performance Gate: overhead vs matched raw INT8 <= 15%
    ov_val = _finite_float(alpha1_row.get("overhead_vs_raw_pct")) if alpha1_row is not None else None
    denom_ok, denom_reasons, denom_meta = _validate_overhead_denominator(
        coeff,
        alpha1_row,
        expected_batches=expected_batches if validate_coeff_perf else None,
        expected_per_batch=expected_per_batch if validate_coeff_perf else None,
        strict_full=validate_coeff_perf,
    )
    ov_arith_issues = production_issues.copy()
    recomputed_ov: float | None = None
    baselines_c = coeff.get("baselines") if isinstance(coeff.get("baselines"), dict) else {}
    raw_ms_for_ov = _positive_ms(baselines_c.get("raw_gpu_ms"))
    if validate_coeff_perf and alpha1_row is not None:
        if a1_med_ms is not None and raw_ms_for_ov is not None:
            summarized_ov = (a1_med_ms / raw_ms_for_ov - 1.0) * 100.0
            if ov_val is not None and abs(ov_val - summarized_ov) > 0.05:
                ov_arith_issues.append(
                    f"recorded overhead_vs_raw_pct ({ov_val:+.3f}%) disagrees with summary timings ({summarized_ov:+.3f}%)"
                )
        raw_sample_med = denom_meta["raw_sample_median_ms"]
        if a1_sample_med is not None and raw_sample_med is not None:
            recomputed_ov = _finite_float((a1_sample_med / raw_sample_med - 1.0) * 100.0)
            if recomputed_ov is None:
                ov_arith_issues.append("non-finite sample-derived overhead")
    if ov_val is not None:
        effective_ov = recomputed_ov if recomputed_ov is not None else ov_val
        meets_threshold = effective_ov <= M5_OVERHEAD_PCT_THRESHOLD
        all_ov_reasons = [*denom_reasons, *ov_arith_issues]
        ov_valid = denom_ok and (not ov_arith_issues)
        meets = meets_threshold and ov_valid
        if not apple10:
            status = "diagnostic"
            reason = (
                "pre-Apple10 device (M5 Pro target gate recorded as diagnostic)"
                if ov_valid
                else f"pre-Apple10 diagnostic; denominator/arithmetic invalid: {'; '.join(all_ov_reasons)}"
            )
        elif is_quick:
            status = "diagnostic"
            reason = f"measured at shape {coeff.get('shape')} (quick={is_quick}) rather than full {FULL_COEFF_SHAPE}"
        elif not is_4096:
            status = "failed" if coeff_mandatory_perf else "diagnostic"
            meets = False if coeff_mandatory_perf else meets
            reason = f"measured at shape {coeff.get('shape')} rather than full {FULL_COEFF_SHAPE}"
        elif not ov_valid:
            status = "failed"
            meets = False
            reason = f"unmatched/invalid overhead denominator: {'; '.join(all_ov_reasons)}"
        else:
            status = "passed" if meets else "failed"
            reason = "" if meets else f"{effective_ov:+.2f}% > +{M5_OVERHEAD_PCT_THRESHOLD:.1f}%"
        gates["perf_overhead_vs_raw_pct"] = {
            "classification": perf_class,
            "status": status,
            "measured_value": effective_ov,
            "recorded_overhead_pct": ov_val,
            "recomputed_overhead_pct": recomputed_ov,
            "threshold": M5_OVERHEAD_PCT_THRESHOLD,
            "meets_target": meets,
            "shape": coeff.get("shape"),
            "denominator_valid": ov_valid,
            **denom_meta,
            "reason": reason,
        }
    else:
        ov_reasons = ["coeff overhead_vs_raw_pct not measured or non-finite"]
        if coeff.get("status") == "measured" and not denom_ok:
            ov_reasons.extend(denom_reasons)
        ov_reasons.extend(ov_arith_issues)
        gates["perf_overhead_vs_raw_pct"] = {
            "classification": perf_class,
            "status": "failed" if coeff_mandatory_perf else "unavailable",
            "measured_value": None,
            "threshold": M5_OVERHEAD_PCT_THRESHOLD,
            "meets_target": False if coeff_mandatory_perf else None,
            "denominator_valid": False,
            **denom_meta,
            "reason": "; ".join(ov_reasons),
        }

    # 6) Performance Gate: breakeven <= 1024 (with full required sweep size & sample verification)
    brk = sections.get("breakeven", {}) if isinstance(sections.get("breakeven"), dict) else {}
    brk_perf_class = "diagnostic" if comparison_breakeven else perf_class
    brk_mandatory_perf = not comparison_breakeven and apple10 and breakeven_strict
    if brk.get("status") == "measured":
        raw_brk_rows = brk.get("rows")
        brk_rows = raw_brk_rows if isinstance(raw_brk_rows, list) else []
        # A measured Apple10 hard gate requires samples even if the section list is absent.
        validate_samples = breakeven_strict or (brk_perf_class == "gate" and not is_quick)
        req_sizes = FULL_BREAKEVEN_SIZES if validate_samples else None
        recorded_acc = brk.get("crossover_vs_accelerate")

        brk_issues = [warmup_issue] if warmup_issue else []
        if not isinstance(raw_brk_rows, list):
            brk_issues.append("breakeven rows is not a list")
        if isinstance(recorded_acc, (bool, np.bool_)):
            brk_issues.append(f"invalid bool crossover_vs_accelerate={recorded_acc!r}")

        crossover_rows = brk_rows
        neon_issues: list[str] = []
        openblas_issues: list[str] = []
        if validate_samples:
            if expected_samples is None:
                issue = "missing or invalid protocol.batches / protocol.samples in full run"
                brk_issues.append(issue)
                neon_issues.append(issue)
            by_n: dict[int, dict] = {}
            for r_idx, r in enumerate(brk_rows):
                if not isinstance(r, dict):
                    brk_issues.append(f"breakeven row[{r_idx}] is not a dict")
                    continue
                if "status" in r and r.get("status") != "measured":
                    brk_issues.append(f"breakeven row[{r_idx}] has status={r.get('status')!r}")
                    continue
                n = _strict_nonneg_int(r.get("n"))
                if not n:
                    brk_issues.append(f"breakeven row[{r_idx}] has invalid n={r.get('n')!r}")
                    continue
                if n in by_n:
                    brk_issues.append(f"duplicate breakeven row n={n}")
                    continue
                by_n[n] = r
            for req_n in FULL_BREAKEVEN_SIZES:
                if req_n not in by_n:
                    brk_issues.append(f"missing breakeven row n={req_n}")

            sample_rows: list[dict] = []
            for n, row_n in by_n.items():
                be_map = row_n.get("backends") if isinstance(row_n.get("backends"), dict) else {}
                sample_backends: dict[str, dict] = {}
                for backend in ("metal", "accelerate", "cpu_neon", "openblas"):
                    be_rec = be_map.get(backend) if isinstance(be_map.get(backend), dict) else {}
                    rec_med = _positive_ms(be_rec.get("median_ms"))
                    issues: list[str] = []
                    sample_med = None
                    if be_rec.get("status") != "measured":
                        if backend == "openblas" and be_rec.get("status") in (None, "unavailable"):
                            continue
                        issues.append("not measured")
                    else:
                        issues.extend(_dispatch_issues(be_rec, backend, required=True))
                        samples = be_rec.get("samples")
                        if isinstance(samples, list):
                            for index, sample in enumerate(samples):
                                if isinstance(sample, dict):
                                    issues.extend(
                                        f"sample[{index}] {issue}"
                                        for issue in _dispatch_issues(
                                            sample, backend, required=require_sample_dispatch,
                                            expected_s=14 if backend == "metal" else None,
                                        )
                                    )
                        if rec_med is None:
                            issues.append("missing or non-positive median_ms")
                        if expected_batches is not None and expected_per_batch is not None:
                            issues.extend(
                                _validate_batch_samples(
                                    be_rec.get("samples"),
                                    value_key="native_ms",
                                    expected_batches=expected_batches,
                                    expected_per_batch=expected_per_batch,
                                )
                            )
                        sample_med = _sample_median_ms(be_rec.get("samples"), "native_ms")
                        if sample_med is None:
                            issues.append("missing valid native_ms samples")
                        elif rec_med is not None and _rel_mismatch(rec_med, sample_med, 1e-3):
                            issues.append(
                                f"median_ms ({rec_med:.6f}) disagrees with sample median ({sample_med:.6f})"
                            )
                    backend_issues = [f"n={n} {backend} {issue}" for issue in issues]
                    if backend in ("metal", "accelerate"):
                        brk_issues.extend(backend_issues)
                    if backend in ("metal", "cpu_neon"):
                        neon_issues.extend(backend_issues)
                    if backend in ("metal", "openblas"):
                        openblas_issues.extend(backend_issues)
                    if not issues:
                        sample_backends[backend] = {"status": "measured", "median_ms": sample_med}
                sample_rows.append({"n": n, "backends": sample_backends})

            crossover_rows = sample_rows if expected_samples is not None and len(sample_rows) == len(brk_rows) else []
            crossover_neon = None
            if not neon_issues:
                crossover_neon = _find_crossover(crossover_rows, "cpu_neon", required_sizes=req_sizes, require_status=True)
        else:
            crossover_neon = _find_crossover(brk_rows, "cpu_neon", require_status=True)
            if crossover_neon is None:
                crossover_neon = brk.get("crossover_vs_cpu_neon")

        crossover_openblas = None
        if not openblas_issues:
            crossover_openblas = _find_crossover(
                crossover_rows, "openblas", required_sizes=req_sizes, require_status=True,
            )
        recorded_openblas = brk.get("crossover_vs_openblas")
        if recorded_openblas is not None and recorded_openblas != crossover_openblas:
            openblas_issues.append(
                f"crossover_vs_openblas ({recorded_openblas!r}) disagrees with measured rows ({crossover_openblas!r})"
            )

        recomputed_acc = _find_crossover(crossover_rows, "accelerate", required_sizes=req_sizes, require_status=True)
        if recomputed_acc is None:
            brk_issues.append(
                f"incomplete or invalid breakeven sweep (missing/duplicate/invalid rows in {req_sizes or 'rows'})"
            )
        elif recorded_acc is not None and recorded_acc != recomputed_acc:
            # A legacy summary can agree with rounded row medians, while the gate uses the raw samples.
            if not validate_samples or recorded_acc != _find_crossover(
                brk_rows, "accelerate", required_sizes=req_sizes, require_status=True,
            ):
                brk_issues.append(
                    f"crossover_vs_accelerate ({recorded_acc!r}) disagrees with measured rows ({recomputed_acc!r})"
                )

        effective_acc = None if brk_issues else recomputed_acc
        meets = (
            not brk_issues
            and not isinstance(effective_acc, bool)
            and isinstance(effective_acc, int)
            and 0 < effective_acc <= M5_BREAKEVEN_MAX_N
        )
        if comparison_breakeven:
            status = "diagnostic"
            reason = (
                "Legacy comparison with one warmup sequence per size. Formal Apple10 breakeven requires per-batch warmups."
                if breakeven_protocol == "legacy"
                else "Experimental per-batch warmups. Formal Apple10 breakeven requires the default protocol."
            )
            if brk_issues:
                reason += " " + ". ".join(brk_issues)
        elif not apple10:
            status = "diagnostic"
            reason = (
                "pre-Apple10 device (M5 Pro target gate recorded as diagnostic)"
                if not brk_issues
                else f"pre-Apple10 diagnostic; {'; '.join(brk_issues)}"
            )
        elif is_quick:
            status = "diagnostic"
            reason = "quick smoke sweep (--quick); full sweep required for formal Apple10 breakeven gate"
        elif brk_issues:
            status = "failed"
            meets = False
            reason = "; ".join(brk_issues)
        else:
            status = "passed" if meets else "failed"
            reason = "" if meets else f"crossover_vs_accelerate={effective_acc} > {M5_BREAKEVEN_MAX_N}"
        gates["perf_breakeven_n"] = {
            "classification": brk_perf_class,
            "status": status,
            "measured_value": recomputed_acc if validate_samples or effective_acc is not None else recorded_acc,
            "recomputed_crossover_vs_accelerate": recomputed_acc,
            "crossover_vs_cpu_neon": crossover_neon,
            "crossover_vs_openblas": crossover_openblas,
            "threshold": M5_BREAKEVEN_MAX_N,
            "meets_target": meets,
            "reason": reason,
        }
        if neon_issues:
            gates["perf_breakeven_n"]["cpu_neon_evidence_issues"] = neon_issues
        if openblas_issues:
            gates["perf_breakeven_n"]["openblas_evidence_issues"] = openblas_issues
    else:
        gates["perf_breakeven_n"] = {
            "classification": brk_perf_class,
            "status": "failed" if brk_mandatory_perf else "unavailable",
            "measured_value": None,
            "threshold": M5_BREAKEVEN_MAX_N,
            "meets_target": False if brk_mandatory_perf else None,
            "reason": "breakeven section not measured",
        }

    if protocol_invalid:
        for g in gates.values():
            if g.get("classification") == "gate" and g.get("status") == "unavailable":
                g["status"] = "failed"
                g["meets_target"] = False
                g["reason"] = "invalid or empty protocol.sections / protocol.quick in non-quick run"
        any_gate_failed = True
    elif protocol_issues:
        any_gate_failed = True
    elif full_requested and not comparison_breakeven:
        any_gate_failed = any(
            g.get("classification") == "gate" and g.get("status") != "passed"
            for g in gates.values()
        )
    else:
        any_gate_failed = any(
            g.get("classification") == "gate" and g.get("status") == "failed"
            for g in gates.values()
        )
    return {
        "is_apple10": apple10,
        "is_full_protocol": is_full_protocol,
        "protocol_issues": protocol_issues,
        "any_gate_failed": any_gate_failed,
        "overall_passed": not any_gate_failed,
        "checks": gates,
    }


def _fmt_num(val, decimals: int = 3, signed: bool = False) -> str:
    if val is None or isinstance(val, (bool, np.bool_)):
        return "—"
    if isinstance(val, (int, float, np.integer, np.floating)):
        try:
            fv = float(val)
        except OverflowError:
            return "—"
        if not math.isfinite(fv):
            return "—"
        return f"{fv:+.{decimals}f}" if signed else f"{fv:.{decimals}f}"
    return str(val)


def _fmt_sci(val) -> str:
    if val is None or isinstance(val, (bool, np.bool_)):
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return "—"
    return f"{fv:.3e}" if math.isfinite(fv) else "—"


def render_markdown(result: dict) -> str:
    """Render a concise, reproducible Phase 4 Markdown acceptance report."""
    if not isinstance(result, dict):
        result = {}
    fp = result.get("fingerprint") if isinstance(result.get("fingerprint"), dict) else {}
    metal = fp.get("metal") if isinstance(fp.get("metal"), dict) else {}
    src = result.get("source") if isinstance(result.get("source"), dict) else {}
    proto = result.get("protocol") if isinstance(result.get("protocol"), dict) else {}
    sections = result.get("sections") if isinstance(result.get("sections"), dict) else {}
    gates = result.get("gates") if isinstance(result.get("gates"), dict) else {}

    brand = fp.get("cpu_brand", "Unknown")
    mode_tag = "Quick Smoke" if proto.get("quick") else (
        "Full Suite" if gates.get("is_full_protocol") else "Partial Suite"
    )
    brk_sec = sections.get("breakeven") if isinstance(sections.get("breakeven"), dict) else {}
    breakeven_protocol = _breakeven_protocol(result.get("schema_version"), proto, brk_sec)
    if breakeven_protocol == "experimental":
        mode_tag = "Quick Smoke + Experimental Breakeven" if proto.get("quick") else "Experimental Breakeven"
    elif breakeven_protocol == "legacy":
        mode_tag = "Quick Smoke + Legacy Breakeven" if proto.get("quick") else "Legacy Breakeven Comparison"
    mem_bytes = _finite_float(fp.get("mem_bytes")) or 0.0
    proto_sections = proto.get("sections") if isinstance(proto.get("sections"), list) else []
    issues = gates.get("protocol_issues") or []
    protocol_notes = ["- **Full protocol rejected**", *(f"  - {issue}" for issue in issues)] if issues else []
    if proto.get("omit_openblas") is True:
        protocol_notes.append("- Optional OpenBLAS benchmarks omitted with `--omit-openblas`.")
    lines: list[str] = [
        f"# Metal-Ozaki-FP64 Phase 4 Acceptance Report — {brand} ({mode_tag})",
        "",
        "## Hardware & Software Fingerprint",
        "",
        f"- **CPU / SoC**: `{brand}` (`ncpu={fp.get('ncpu')}`, RAM `{_fmt_num(mem_bytes / 2**30, 1)} GiB`)",
        f"- **GPU**: `{metal.get('name')}` (`gpu_core_count={metal.get('gpu_core_count')}`, `apple10={metal.get('apple10')}`, `active_tile={metal.get('active_tile')}`, `max_safe_k_block={metal.get('max_safe_k_block')}`)",
        f"- **OS / Toolchain**: macOS `{fp.get('macos_version')}` (`{fp.get('macos_build')}`), SDK `{fp.get('sdk_version')}`, `{fp.get('clang_version')}`",
        f"- **Power / Thermal**: `power_source={metal.get('power_source')}`, `low_power_mode={metal.get('low_power_mode')}`, `thermal_state={metal.get('thermal_state')}`",
        f"- **Source / Binary**: git `{src.get('git_short_sha') or src.get('git_sha')}`, `libmetal_ozaki.dylib` SHA256 `{(src.get('metal_library_sha256') or 'n/a')[:16]}...`",
        f"- **Protocol**: `quick={proto.get('quick')}`, `batches={proto.get('batches')}` ({proto.get('order_protocol', 'unspecified')}), `samples={proto.get('samples')}`, `warmups={proto.get('warmups')}`, `seed={proto.get('seed')}`, `sections={','.join(str(s) for s in proto_sections)}`",
        *protocol_notes,
        "",
        "## Gate Summary",
        "",
        "| Gate | Classification | Status | Measured | Threshold | Meets Target | Notes |",
        "| --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for name, g in gates.get("checks", {}).items():
        meas = g.get("measured_value")
        meas_str = _fmt_num(meas, 3) if isinstance(meas, float) else str(meas if meas is not None else "—")
        meets = g.get("meets_target")
        meets_str = "yes" if meets is True else ("no" if meets is False else "—")
        lines.append(
            f"| `{name}` | `{g.get('classification')}` | `{g.get('status')}` | {meas_str} | "
            f"{g.get('threshold')} | {meets_str} | {g.get('reason', '')} |"
        )

    # Section 1: Coeff
    coeff = sections.get("coeff")
    if coeff:
        lines += ["", "## Section 1 — M2 Daily Short-Suite & Coefficient Delta (`coeff`)", ""]
        if coeff.get("status") != "measured":
            lines.append(f"Status: `{coeff.get('status')}` — {coeff.get('reason', '')}")
        else:
            base = coeff.get("baselines", {})
            shape_str = "×".join(map(str, coeff.get("shape", [])))
            prod_geo = base.get("production_geometry") if isinstance(base.get("production_geometry"), dict) else {}
            raw_geo = base.get("raw_geometry") if isinstance(base.get("raw_geometry"), dict) else {}
            geo_line = ""
            if prod_geo or raw_geo:
                p_tile = f"{prod_geo.get('tile_m')}×{prod_geo.get('tile_n')}/{prod_geo.get('tile_simdgroups')}sg"
                r_tile = f"{raw_geo.get('tile_m')}×{raw_geo.get('tile_n')}/{raw_geo.get('tile_simdgroups')}sg"
                geo_line = (
                    f"Actual geometry & PSO: production `{p_tile}`, `k_block={prod_geo.get('effective_k_block')}` "
                    f"(`{prod_geo.get('k_block_count')}` blocks), `panel_rows={prod_geo.get('panel_rows')}`, "
                    f"`swizzle_log2={prod_geo.get('tile_swizzle_log2')}`, PSO `{base.get('production_pso')}` "
                    f"(`{base.get('numerator_timing_domain', 'native_total_ms')}`); "
                    f"raw baseline `{r_tile}`, `k_block={raw_geo.get('effective_k_block')}`, "
                    f"`swizzle_log2={raw_geo.get('tile_swizzle_log2')}`, PSO `{base.get('raw_pso')}` "
                    f"(`{base.get('denominator_timing_domain', base.get('raw_denominator'))}`)."
                )
            lines += [
                f"Shape `{shape_str}`, `s={coeff.get('s')}` (`{coeff.get('scale_mode')}` / `{coeff.get('crt_mode')}`), page-aligned `A, B, C`, B re-encoded every call.",
                f"Matched baselines (`geometry_matched={base.get('geometry_matched')}`): "
                f"`raw_int8` = **{_fmt_num(base.get('raw_gpu_ms'))} ms** (`{base.get('raw_denominator')}`), "
                f"`mod_u8` = **{_fmt_num(base.get('mod_u8_gpu_ms'))} ms** ({_fmt_num(base.get('mod_u8_efficiency_vs_raw_pct'), 2)}% of raw).",
                *([geo_line] if geo_line else []),
                "",
                "| Case | `α` | `β` | Median ms [p10, p90] | TFLOPS | Overhead vs Raw % | Delta vs `α=1` % | Packed (A/B/C) | Backend / Precision |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
            for row in coeff.get("cases", []):
                packed = f"{int(bool(row.get('packed_a')))}/{int(bool(row.get('packed_b')))}/{int(bool(row.get('packed_c')))}"
                ms_range = f"{_fmt_num(row.get('median_ms'))} [{_fmt_num(row.get('p10_ms'))}, {_fmt_num(row.get('p90_ms'))}]"
                lines.append(
                    f"| `{row['name']}` | {row['alpha']} | {row['beta']} | {ms_range} | "
                    f"{_fmt_num(row.get('tflops'))} | {_fmt_num(row.get('overhead_vs_raw_pct'), 2, signed=True)}% | "
                    f"{_fmt_num(row.get('delta_vs_alpha1_pct'), 2, signed=True)}% | `{packed}` | "
                    f"`{row.get('backend_name')}` / `{row.get('precision_name')}` |"
                )

            lines += [
                "",
                "### 64-Point Independent `Fraction` Accuracy Audit (`py_oracle.ozaki_blas_exact_python`)",
                "",
                "| `s` | Case | `α` | `β` | Status | Quantized Max ULP | Range Violations | Unquantized Exact | Unquantized Max ULP | Normalized `err_elem` |",
                "| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for aud in coeff.get("fraction_audits", []):
                lines.append(
                    f"| {aud['s']} | `{aud.get('case')}` | {aud['alpha']} | {aud['beta']} | `{aud['status']}` | "
                    f"{aud['quantized_max_ulp']} | {aud['range_violations']} | "
                    f"{aud['unquantized_correctly_rounded']}/{aud['point_count']} | "
                    f"{aud['unquantized_max_ulp']} | {_fmt_sci(aud.get('err_elem'))} |"
                )

    # Section 2: Layout & Swizzle
    layout = sections.get("layout")
    if layout:
        lines += ["", "## Section 2 — 4-Way Transpose & 2D Tile Swizzle A/B (`layout`)", ""]
        if layout.get("status") != "measured":
            lines.append(f"Status: `{layout.get('status')}` — {layout.get('reason', '')}")
        else:
            shape_str = "×".join(map(str, layout.get("shape", [])))
            lines += [
                f"Shape `{shape_str}`, `s={layout.get('s')}`, canonical SHA256 `{(layout.get('canonical_sha256') or '')[:16]}...`, "
                f"max rel err vs FP64 `{_fmt_sci(layout.get('canonical_rel_err_vs_fp64'))}`, "
                f"`all_layouts_bit_exact={layout.get('all_layouts_bit_exact')}`.",
                "",
                "| Layout | Order | Trans | Median ms [p10, p90] | TFLOPS | Delta vs RowMajor NN % | Packed (A/B/C) | Bit-Exact | SHA256 (16) |",
                "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |",
            ]
            for row in layout.get("layouts", []):
                packed = f"{int(bool(row.get('packed_a')))}/{int(bool(row.get('packed_b')))}/{int(bool(row.get('packed_c')))}"
                ms_range = f"{_fmt_num(row.get('median_ms'))} [{_fmt_num(row.get('p10_ms'))}, {_fmt_num(row.get('p90_ms'))}]"
                lines.append(
                    f"| `{row['key']}` | {row['order']} | `{row['trans']}` | {ms_range} | "
                    f"{_fmt_num(row.get('tflops'))} | {_fmt_num(row.get('delta_vs_row_nn_pct'), 2, signed=True)}% | "
                    f"`{packed}` | `{row.get('canonical_bits_match')}` | `{(row.get('c_sha256') or '')[:16]}` |"
                )
            sw = layout.get("swizzle", {})
            lines += [
                "",
                f"### 2D Tile Swizzle A/B (`all_digests_match={sw.get('all_digests_match')}`)",
                "",
                "| `swizzle_log2` | Median ms [p10, p90] | TFLOPS | Speedup vs 0 | Delta vs 0 % | Digest Parity | SHA256 (16) |",
                "| ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
            for row in sw.get("cases", []):
                ms_range = f"{_fmt_num(row.get('median_ms'))} [{_fmt_num(row.get('p10_ms'))}, {_fmt_num(row.get('p90_ms'))}]"
                lines.append(
                    f"| {row['swizzle_log2']} | {ms_range} | {_fmt_num(row.get('tflops'))} | "
                    f"{_fmt_num(row.get('speedup_vs_swizzle0'), 3)}x | "
                    f"{_fmt_num(row.get('delta_vs_swizzle0_pct'), 2, signed=True)}% | "
                    f"`{row.get('digest_matches_swizzle0')}` | `{(row.get('c_sha256') or '')[:16]}` |"
                )

    # Section 3: Breakeven
    brk = sections.get("breakeven")
    if brk:
        lines += ["", "## Section 3 — CPU vs GPU Breakeven Sweep (`breakeven`)", ""]
        if brk.get("status") != "measured":
            lines.append(f"Status: `{brk.get('status')}` — {brk.get('reason', '')}")
        else:
            if breakeven_protocol in ("steady_state", "experimental"):
                brk_protocol = brk.get("protocol") if isinstance(brk.get("protocol"), dict) else {}
                lines += [
                    f"Each ABBA batch uses {brk_protocol.get('warmups_per_batch_backend', proto.get('warmups'))} "
                    "warmup call(s) per backend.",
                    f"Idle-gap first calls ({brk_protocol.get('cold_idle_ms', BREAKEVEN_COLD_IDLE_MS)} ms requested) "
                    "are recorded separately in the JSON cold rows.",
                    "",
                ]
            brk_gate = gates.get("checks", {}).get("perf_breakeven_n", {})
            acc_crossover = brk_gate.get("recomputed_crossover_vs_accelerate", brk.get("crossover_vs_accelerate"))
            neon_crossover = brk_gate.get("crossover_vs_cpu_neon")
            openblas_crossover = brk_gate.get("crossover_vs_openblas")
            lines += [
                f"Empirical crossover: vs `accelerate` = **`{acc_crossover if acc_crossover is not None else 'n/a'}`**, "
                f"vs `cpu_neon` = **`{neon_crossover if neon_crossover is not None else 'n/a'}`**, "
                f"vs `openblas` = **`{openblas_crossover if openblas_crossover is not None else 'n/a'}`**.",
                "",
                "| `n` | Metal ms (GFLOPS) | CPU NEON ms (GFLOPS) | Accelerate ms (GFLOPS) | OpenBLAS ms (GFLOPS) | Metal / NEON | Metal / Accel |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for row in brk.get("rows", []):
                be = row.get("backends", {})

                def _be_cell(key: str) -> str:
                    item = be.get(key, {})
                    if item.get("status") != "measured" or item.get("median_ms") is None:
                        return "—"
                    return f"{_fmt_num(item['median_ms'])} ({_fmt_num(item.get('gflops'), 1)})"

                lines.append(
                    f"| {row['n']} | {_be_cell('metal')} | {_be_cell('cpu_neon')} | "
                    f"{_be_cell('accelerate')} | {_be_cell('openblas')} | "
                    f"{_fmt_num(row.get('speedup_metal_vs_cpu_neon'), 2)}x | "
                    f"{_fmt_num(row.get('speedup_metal_vs_accelerate'), 2)}x |"
                )

    # Section 4: Solver
    solver = sections.get("solver")
    if solver:
        lines += ["", "## Section 4 — Hybrid LU & Cholesky `n_b` Sweep (`solver`)", ""]
        if solver.get("status") != "measured":
            lines.append(f"Status: `{solver.get('status')}` — {solver.get('reason', '')}")
        else:
            for title, bucket in (("Hybrid LU (`dgetrf` + `dgetrs`)", solver.get("lu", {})),
                                  ("Hybrid Cholesky (`dpotrf` + `dpotrs`)", solver.get("cholesky", {}))):
                lines += [
                    "",
                    f"### {title}",
                    "",
                    "| `N` | Config | `nb` | Total ms | GFLOPS | Panel ms | GPU Trailing ms | Diag SYRK ms | Overlap ms | NoCopy | `rel_res_inf` | HPL Bwd Err | `factor_res` |",
                    "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
                ]
                for n_key, rows in bucket.items():
                    for row in rows:
                        rinf_str = "nonfinite" if row.get("rel_res_inf_nonfinite") else _fmt_sci(row.get("rel_res_inf"))
                        hpl_str = "nonfinite" if row.get("hpl_backward_err_nonfinite") else _fmt_num(row.get("hpl_backward_err"), 3)
                        fres_str = "nonfinite" if row.get("factor_res_nonfinite") else _fmt_sci(row.get("factor_res"))
                        lines.append(
                            f"| {n_key} | `{row['name']}` | {row.get('nb')} | {_fmt_num(row.get('total_ms'))} | "
                            f"{_fmt_num(row.get('gflops'), 1)} | {_fmt_num(row.get('cpu_panel_ms'))} | "
                            f"{_fmt_num(row.get('gpu_trailing_ms'))} | {_fmt_num(row.get('cpu_diag_syrk_ms'))} | "
                            f"{_fmt_num(row.get('lookahead_overlap_ms'))} | `{row.get('nocopy_active')}` | "
                            f"{rinf_str} | {hpl_str} | "
                            f"{fres_str} |"
                        )

    lines.append("")
    return "\n".join(lines)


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
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke/CI mode (n=1024 coeff, n=512 layout, n=128..1024 breakeven, N=512 solver, 1x2)",
    )
    parser.add_argument(
        "--sections",
        type=str,
        default=",".join(VALID_SECTIONS),
        help="Comma-separated subset of coeff,layout,breakeven,solver (default: all four)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batches", type=int, default=None, help="ABBA batches (full publication requires at least 2)")
    parser.add_argument("--samples", type=int, default=None, help="Samples per batch (full publication requires at least 2)")
    parser.add_argument("--warmups", type=int, default=1, help="Warmup iterations (full publication requires at least 1)")
    parser.add_argument(
        "--per-batch-warmups",
        "--breakeven-per-batch-warmups",
        dest="breakeven_per_batch_warmups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm up each breakeven batch and record separate idle-gap first calls (default). "
             "Use --no-per-batch-warmups to run the legacy comparison.",
    )
    parser.add_argument(
        "--omit-openblas",
        action="store_true",
        help="Skip optional native OpenBLAS discovery and measurements in the breakeven and solver sections.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run benchmarks and print summary without writing JSON/Markdown artifacts",
    )
    args = parser.parse_args(argv)
    args.sections = _parse_sections(args.sections, parser)
    args.batches = args.batches if args.batches is not None else (1 if args.quick else 2)
    args.samples = args.samples if args.samples is not None else (2 if args.quick else 3)
    if args.batches < 1:
        parser.error("--batches must be >= 1")
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    if args.warmups < 0:
        parser.error("--warmups must be >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    return args


def phase4_artifact_suffix(
    *,
    quick: object,
    sections: object,
    section_payloads: object = None,
    full_protocol: bool | None = None,
) -> str:
    """Return canonical artifact suffix distinguishing quick, partial/unmeasured, and malformed runs from full acceptance."""
    is_quick = quick is True
    quick_valid = isinstance(quick, bool)
    if not isinstance(sections, (list, tuple)):
        return "_quick_partial" if is_quick else "_partial"
    has_invalid_section = any(not isinstance(s, str) or s not in VALID_SECTIONS for s in sections)
    valid_set = {s for s in sections if isinstance(s, str) and s in VALID_SECTIONS}
    selected = [s for s in VALID_SECTIONS if s in valid_set]
    effective = selected
    if isinstance(section_payloads, dict):
        effective = [
            s
            for s in selected
            if isinstance(section_payloads.get(s), dict) and section_payloads[s].get("status") == "measured"
        ]
    is_partial = (
        (not quick_valid)
        or has_invalid_section
        or (len(selected) != len(VALID_SECTIONS))
        or (len(effective) != len(VALID_SECTIONS))
        or (not is_quick and full_protocol is False)
    )
    parts: list[str] = []
    if is_quick:
        parts.append("quick")
    if is_partial:
        parts.append("partial")
        tag_secs = effective if (effective and len(effective) < len(VALID_SECTIONS)) else (
            selected if (not effective and len(selected) < len(VALID_SECTIONS)) else []
        )
        parts.extend(tag_secs)
    return ("_" + "_".join(parts)) if parts else ""


def run_phase4(args: argparse.Namespace) -> tuple[dict, str, int]:
    """Execute the configured Phase 4 sections and return (result_dict, markdown_text, exit_code)."""
    started = datetime.now(timezone.utc).isoformat()
    build_dir = args.build_dir.resolve()
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    os.environ["OZAKI_BUILD_DIR"] = str(build_dir)

    if not metal_is_available() or not metal_has_phase4_blas():
        raise RuntimeError(
            f"Phase 4 Metal BLAS unavailable in {build_dir}; ensure Metal is accessible and `make build` ran."
        )

    with MetalContext() as probe_ctx:
        fp, source = collect_fingerprint(build_dir, ctx=probe_ctx)

    slug = chip_slug(fp)
    apple10 = is_apple10_device(fp)
    per_batch_warmups = bool(getattr(args, "breakeven_per_batch_warmups", True))
    legacy_breakeven = "breakeven" in args.sections and not per_batch_warmups
    cpu_benchmark_options = {"omit_openblas": True} if getattr(args, "omit_openblas", False) else {}
    protocol = {
        "quick": bool(args.quick),
        "sections": list(args.sections),
        "seed": int(args.seed),
        "batches": int(args.batches),
        "samples": int(args.samples),
        "warmups": int(args.warmups),
        "order_protocol": "ABBA" if args.batches >= 2 else "forward",
        "timed_sample_dispatch": True,
        "distribution": "NumPy PCG64 uniform [-1, 1)",
        "page_aligned": True,
        "reencode_b_every_call": True,
        **cpu_benchmark_options,
    }
    if "breakeven" in args.sections:
        protocol["breakeven_per_batch_warmups"] = per_batch_warmups
        if per_batch_warmups:
            protocol["breakeven_cold_idle_ms"] = BREAKEVEN_COLD_IDLE_MS

    sections_out: dict[str, dict] = {}
    for sec in args.sections:
        print(f"[phase4] running section '{sec}' (quick={args.quick})...", flush=True)
        if sec == "coeff":
            sections_out["coeff"] = run_section_coeff(
                quick=args.quick,
                seed=args.seed,
                batches=args.batches,
                samples=args.samples,
                warmups=args.warmups,
                apple10=apple10,
            )
        elif sec == "layout":
            sections_out["layout"] = run_section_layout(
                quick=args.quick,
                seed=args.seed,
                batches=args.batches,
                samples=args.samples,
                warmups=args.warmups,
            )
        elif sec == "breakeven":
            sections_out["breakeven"] = run_section_breakeven(
                quick=args.quick,
                seed=args.seed,
                batches=args.batches,
                samples=args.samples,
                warmups=args.warmups,
                per_batch_warmups=per_batch_warmups,
                **cpu_benchmark_options,
            )
        elif sec == "solver":
            sections_out["solver"] = run_section_solver(
                quick=args.quick,
                seed=args.seed,
                batches=args.batches,
                samples=args.samples,
                warmups=args.warmups,
                **cpu_benchmark_options,
            )

    if not args.quick and set(args.sections) == set(VALID_SECTIONS) and not legacy_breakeven:
        end_fp, _ = collect_fingerprint(build_dir)
        end_metal = end_fp.get("metal")
        fp = {
            **fp,
            "end_power_thermal": {
                field: end_metal.get(field) if isinstance(end_metal, dict) else None
                for field in ("power_source", "low_power_mode", "thermal_state")
            },
        }

    result = _sanitize_json(
        {
            "schema_version": PHASE4_SCHEMA_VERSION,
            "phase": "phase4",
            "platform": slug,
            "is_apple10": apple10,
            "started_at_utc": started,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "fingerprint": fp,
            "protocol": protocol,
            "sections": sections_out,
        }
    )
    result["gates"] = _sanitize_json(classify_gates(result))
    markdown = render_markdown(result)

    artifact_kind = "legacy_breakeven" if legacy_breakeven else "acceptance"
    artifact_suffix = phase4_artifact_suffix(
        quick=bool(args.quick),
        sections=args.sections,
        section_payloads=sections_out,
        full_protocol=None if legacy_breakeven else result["gates"]["is_full_protocol"],
    )
    artifact_stem = f"{slug}_phase4_{artifact_kind}{artifact_suffix}"
    if not args.no_write:
        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{artifact_stem}.json"
        md_path = out_dir / f"{artifact_stem}.md"
        json_text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        write_report_pair(json_path, json_text, md_path, markdown)
        print(f"[phase4] wrote {json_path} and {md_path}", flush=True)
    else:
        print(f"[phase4] --no-write active; skipped writing {artifact_stem}.{{json,md}}", flush=True)

    exit_code = 1 if result["gates"]["any_gate_failed"] else 0
    return result, markdown, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    args = parse_args(argv)
    _, _, exit_code = run_phase4(args)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
