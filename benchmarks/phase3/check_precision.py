"""Reproduce the large-matrix precision audit against exact original and quantized inputs."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "bench"))

try:
    import metal_ozaki
except ModuleNotFoundError:  # pragma: no cover - direct script execution without editable install
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wrappers" / "python"))
    import metal_ozaki

from metal_ozaki._lib import OZAKI_DIST_PHI, OZAKI_SCALE_ACCU, OZAKI_SCALE_FAST
from metal_ozaki.metal import MetalContext
from py_oracle import STANDARD_MODULI
from run_phase0 import get_fingerprint
from run_phase3 import SEED, Variant, make_inputs, memory_for_8192
from run_phase3_reference import verify_samples

DIST_CHOICES = ("uniform", "phi05", "phi2", "phi4", "cancel")
SCALE_MODES = {"fast": OZAKI_SCALE_FAST, "accu": OZAKI_SCALE_ACCU}


def generate_inputs(n: int, dist: str, seed: int, cancel_scale: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Generate test matrices; non-uniform distributions avoid the 2^-52 uniform grid degeneracy."""
    if dist == "uniform":
        if seed == SEED:
            return make_inputs((n, n, n))
        rng = np.random.default_rng(seed)
        a, b = rng.random((n, n)), rng.random((n, n))
        a *= 2.0
        b *= 2.0
        a -= 1.0
        b -= 1.0
        return a, b
    if dist in ("phi05", "phi2", "phi4"):
        phi = {"phi05": 0.5, "phi2": 2.0, "phi4": 4.0}[dist]
        a = metal_ozaki.generate_matrix(n, n, OZAKI_DIST_PHI, phi, seed=seed)
        b = metal_ozaki.generate_matrix(n, n, OZAKI_DIST_PHI, phi, seed=seed + 1)
        return a, b
    if dist == "cancel":
        a, b = metal_ozaki.generate_cancel_pair(n, n, n, cancel_scale=cancel_scale, seed=seed)
        # ozaki_generate_cancel_pair places every entry in [0.5, 1.0) (single 2^-53 binade),
        # which makes mod 256 degenerate at s>=16 on small/medium K. Exact power-of-two per-pair
        # exponents preserve exact pair cancellation while populating sub-ULP bits across binades.
        pair_idx = np.arange(n) // 2
        a_scale = np.ldexp(1.0, -(pair_idx % 9))
        b_scale = np.ldexp(1.0, -((pair_idx // 3) % 9))
        a *= a_scale[None, :]
        b *= b_scale[:, None]
        return a, b
    raise ValueError(f"Unsupported distribution: {dist!r}")


def _boundary_indices(length: int, step: int) -> list[int]:
    if length <= 0:
        return []
    indices = {0, length - 1}
    if step > 0:
        for edge in range(step, length, step):
            indices.add(edge - 1)
            indices.add(edge)
    return sorted(indices)


def _evenly_select(items: list[int], limit: int) -> list[int]:
    if len(items) <= limit:
        return list(items)
    if limit <= 1:
        return [items[0]] if limit == 1 and items else []
    return [items[round(k * (len(items) - 1) / (limit - 1))] for k in range(limit)]


def stratified_sample_coordinates(
    m: int,
    n: int,
    seed: int,
    count: int = 256,
    *,
    tile_m: int = 32,
    tile_n: int = 32,
    panel_rows: int = 0,
) -> list[tuple[int, int]]:
    """Select deterministic coordinates spanning corners, tile/panel boundaries, and interior strata."""
    total = m * n
    if total <= count:
        return [(i, j) for i in range(m) for j in range(n)]

    rng = np.random.default_rng(seed)
    selected: set[tuple[int, int]] = set()

    def add_point(pt: tuple[int, int]) -> None:
        if len(selected) < count:
            selected.add(pt)

    # 1. Always cover all 4 matrix corners.
    for pt in ((0, 0), (0, n - 1), (m - 1, 0), (m - 1, n - 1)):
        add_point(pt)

    # 2. Stratified tile and panel boundary coverage (up to half of total sample budget).
    boundary_budget = min(count // 2, count)
    tile_rows = _boundary_indices(m, tile_m)
    tile_cols = _boundary_indices(n, tile_n)
    panel_edge_rows = _boundary_indices(m, panel_rows) if panel_rows > 0 else []

    if panel_edge_rows and len(selected) < boundary_budget:
        panel_quota = max(1, (boundary_budget - len(selected)) // 2)
        picked_rows = _evenly_select(panel_edge_rows, min(len(panel_edge_rows), panel_quota))
        picked_cols = _evenly_select(tile_cols, min(len(tile_cols), max(4, int(math.isqrt(panel_quota)) + 1)))
        for idx, r in enumerate(picked_rows):
            c_idx = picked_cols[idx % len(picked_cols)]
            add_point((r, c_idx))
            if len(selected) < boundary_budget:
                add_point((r, int(rng.integers(0, n))))

    if len(selected) < boundary_budget:
        remaining_b = boundary_budget - len(selected)
        side = max(2, int(math.isqrt(remaining_b)) + 1)
        picked_rows = _evenly_select(tile_rows, min(len(tile_rows), side))
        picked_cols = _evenly_select(tile_cols, min(len(tile_cols), side))
        grid_candidates = [(r, c) for r in picked_rows for c in picked_cols if (r, c) not in selected]
        if len(grid_candidates) > remaining_b:
            chosen_idx = rng.choice(len(grid_candidates), remaining_b, replace=False)
            for idx in sorted(chosen_idx.tolist()):
                add_point(grid_candidates[idx])
        else:
            for pt in grid_candidates:
                add_point(pt)

    # 3. Stratified interior coverage across (row_band, col_band) blocks spanning the whole matrix.
    remaining = count - len(selected)
    if remaining > 0:
        bands = max(1, int(math.isqrt(remaining)))
        row_edges = np.linspace(0, m, bands + 1, dtype=int)
        col_edges = np.linspace(0, n, bands + 1, dtype=int)
        for bi in range(bands):
            r0, r1 = int(row_edges[bi]), int(row_edges[bi + 1])
            if r0 >= r1:
                continue
            for bj in range(bands):
                c0, c1 = int(col_edges[bj]), int(col_edges[bj + 1])
                if c0 >= c1 or len(selected) >= count:
                    continue
                for _ in range(8):
                    cand = (int(rng.integers(r0, r1)), int(rng.integers(c0, c1)))
                    if cand not in selected:
                        add_point(cand)
                        break

    # 4. Top up to exact target count without replacement.
    while len(selected) < count:
        batch = min(count - len(selected) + 16, total)
        flat = rng.integers(0, total, size=batch)
        for idx in flat.tolist():
            add_point(divmod(idx, n))
            if len(selected) >= count:
                break

    return sorted(selected)


def _rounded_f64(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf


def _fraction_to_scaled(value: Fraction) -> tuple[float, int]:
    """Return (m, e) with m in [0.5, 1.0) and value ~= m * 2^e without float overflow."""
    num = abs(value.numerator)
    den = value.denominator
    if num == 0:
        return 0.0, 0
    shift = num.bit_length() - den.bit_length()
    if shift >= 0:
        scaled = Fraction(num, den << shift)
    else:
        scaled = Fraction(num << (-shift), den)
    mantissa = float(scaled)
    m_norm, exp_adj = math.frexp(mantissa)
    return m_norm, shift + exp_adj


class _ScaledNormAccum:
    """Overflow/underflow-safe Frobenius accumulator matching csrc/metrics.c."""

    def __init__(self) -> None:
        self.max_e = 0
        self.ssq = 0.0
        self.is_zero = True
        self.is_inf = False
        self.is_nan = False

    def add_fraction(self, value: Fraction) -> None:
        if value == 0:
            return
        m, e = _fraction_to_scaled(value)
        if self.is_zero:
            self.max_e = e
            self.ssq = m * m
            self.is_zero = False
            return
        if e > self.max_e:
            de = e - self.max_e
            r = 0.0 if de > 500 else math.ldexp(1.0, -de)
            self.ssq = m * m + self.ssq * (r * r)
            self.max_e = e
        else:
            de = self.max_e - e
            if de <= 500:
                r = math.ldexp(m, -de)
                self.ssq += r * r


def compute_sampled_metrics(
    c: np.ndarray,
    points: list[tuple[int, int]],
    moduli: tuple[int, ...],
    verified: dict,
    cache: dict,
) -> dict:
    """Compute evaluation-contract error metrics and mod-256 non-degeneracy stats over sampled points."""
    idx_256 = moduli.index(256) if 256 in moduli else None
    records = verified.get("records", [])
    mod256_nonzero_count = (
        sum(1 for rec in records if rec.get("residues") and rec["residues"][idx_256] != 0)
        if idx_256 is not None
        else 0
    )
    quantization_truncated_count = sum(
        1 for rec in records if rec.get("quantized_bits") != rec.get("fraction_bits")
    )

    err_acc = _ScaledNormAccum()
    den_acc = _ScaledNormAccum()
    err_elem = 0.0
    max_abs_err = 0.0
    zero_denom_count = 0
    zero_denom_max_abs_err = 0.0

    for i, j in points:
        truth, denom = cache[(i, j)]
        ref_f64 = _rounded_f64(truth)
        actual = float(c[i, j])
        den_acc.add_fraction(denom)

        if math.isnan(actual) or math.isnan(ref_f64):
            err_acc.is_nan = True
            err_elem = math.nan
            max_abs_err = math.nan
            if denom == 0:
                zero_denom_count += 1
                zero_denom_max_abs_err = math.nan
            continue

        if actual == ref_f64:
            diff_frac = Fraction(0)
            diff_f64 = 0.0
        elif math.isinf(actual) or math.isinf(ref_f64):
            err_acc.is_inf = True
            diff_frac = None
            diff_f64 = math.inf
        else:
            diff_frac = abs(Fraction(actual) - Fraction(ref_f64))
            diff_f64 = _rounded_f64(diff_frac)
            err_acc.add_fraction(diff_frac)

        if not math.isnan(max_abs_err) and diff_f64 > max_abs_err:
            max_abs_err = diff_f64

        if denom == 0:
            zero_denom_count += 1
            if not math.isnan(zero_denom_max_abs_err) and diff_f64 > zero_denom_max_abs_err:
                zero_denom_max_abs_err = diff_f64
        else:
            if diff_frac is None:
                rel = math.inf
            elif diff_frac == 0:
                rel = 0.0
            else:
                rel = _rounded_f64(diff_frac / denom)
            if not math.isnan(err_elem) and rel > err_elem:
                err_elem = rel

    if err_acc.is_nan or den_acc.is_nan:
        err_norm = math.nan
    elif err_acc.is_inf:
        err_norm = math.nan if den_acc.is_inf else math.inf
    elif den_acc.is_inf or err_acc.is_zero:
        err_norm = 0.0
    elif den_acc.is_zero:
        err_norm = math.inf
    else:
        err_norm = math.ldexp(math.sqrt(err_acc.ssq / den_acc.ssq), err_acc.max_e - den_acc.max_e)

    return {
        "sample_count": len(points),
        "mod256_present": idx_256 is not None,
        "mod256_nonzero_count": mod256_nonzero_count,
        "quantization_truncated_count": quantization_truncated_count,
        "err_elem": err_elem,
        "err_norm": err_norm,
        "max_abs_err": max_abs_err,
        "zero_denom_count": zero_denom_count,
        "zero_denom_max_abs_err": zero_denom_max_abs_err,
        "max_ulp": int(verified.get("max_original_ulp_distance", 0)),
    }


def _sanitize_json(obj):
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _compact_records(records: list[dict]) -> list[dict]:
    compact = []
    for rec in records:
        item = dict(rec)
        if item.get("residues_match"):
            item.pop("expected_residues", None)
        if item.get("integer_match"):
            item.pop("integer_from_device_residues", None)
        compact.append(item)
    return compact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--s", type=int, default=16, choices=range(2, 25))
    parser.add_argument("--dist", choices=DIST_CHOICES, default="phi05",
                        help="Input matrix distribution (default: phi05; uniform is 2^-52 grid-aligned)")
    parser.add_argument("--scale-mode", choices=tuple(SCALE_MODES), default="fast")
    parser.add_argument("--scale-backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--panel-rows", type=int, default=0)
    parser.add_argument("--slots", type=int, default=1, choices=(1, 2))
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cancel-scale", type=float, default=1e-12)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.n < 1:
        parser.error("--n must be positive")
    if args.panel_rows < 0:
        parser.error("--panel-rows must be non-negative")
    if args.panel_rows == 0 and args.slots != 1:
        parser.error("--slots 2 requires --panel-rows > 0")
    if args.samples < 1:
        parser.error("--samples must be positive")

    shape = (args.n,) * 3
    scale_mode = SCALE_MODES[args.scale_mode]
    variant_name = (
        f"panel{args.panel_rows}_{'double' if args.slots == 2 else 'serial'}_{args.scale_backend}_{args.scale_mode}"
        if args.panel_rows > 0
        else f"full_{args.scale_backend}_{args.scale_mode}"
    )
    config = Variant(
        variant_name,
        s=args.s,
        scale_mode=scale_mode,
        panel_rows=args.panel_rows,
        slots=args.slots,
        scale_backend=args.scale_backend,
    )
    device = get_fingerprint(Path(os.getenv("OZAKI_BUILD_DIR", "build")), os.environ.copy())
    with MetalContext() as ctx:
        preflight = memory_for_8192(ctx, shape, device, config)
        if preflight["status"] != "ready":
            raise SystemExit("; ".join(preflight["reasons"]))

        a, b = generate_inputs(args.n, args.dist, args.seed, cancel_scale=args.cancel_scale)
        tile_m, tile_n, _ = ctx.active_tile
        points = stratified_sample_coordinates(
            args.n, args.n, args.seed, args.samples,
            tile_m=tile_m, tile_n=tile_n, panel_rows=args.panel_rows,
        )
        moduli = STANDARD_MODULI[:args.s]
        c, stats = ctx.dgemm_phase3(a, b, points=points, **config.arguments())
    cache: dict = {}
    verified = verify_samples(a, b, c, points, moduli, stats.pop("samples"), cache)
    metrics = compute_sampled_metrics(c, points, moduli, verified, cache)
    non_degenerate = (args.dist == "uniform") or (not metrics["mod256_present"]) or (metrics["mod256_nonzero_count"] > 0)
    metrics["non_degenerate"] = non_degenerate

    stats.pop("events", None)
    compact_verified = {**verified, "records": _compact_records(verified["records"])}
    result = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "shape": list(shape),
        "dist": args.dist,
        "seed": args.seed,
        "samples": len(points),
        "sampling": "stratified_tile_panel_boundary",
        "options": config.arguments(),
        "fingerprint": device,
        "memory_preflight": preflight,
        "device_metadata": stats,
        "metrics": metrics,
        "fraction": compact_verified,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_sanitize_json(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"{verified['status']}; dist={args.dist} n={args.n} s={args.s} "
        f"scale={args.scale_mode}/{args.scale_backend} panel_rows={args.panel_rows}; "
        f"correctly_rounded={verified['original_correctly_rounded']}/{len(points)}; "
        f"mod256_nonzero_count={metrics['mod256_nonzero_count']}/{len(points)}; "
        f"err_elem={metrics['err_elem']:.4e}; err_norm={metrics['err_norm']:.4e}; "
        f"zero_denom_count={metrics['zero_denom_count']}; "
        f"zero_denom_max_abs_err={metrics['zero_denom_max_abs_err']:.4e}; "
        f"max_ulp={metrics['max_ulp']}"
    )

    if args.dist != "uniform" and metrics["mod256_present"] and metrics["mod256_nonzero_count"] <= 0:
        raise RuntimeError(
            f"Degenerate mod-256 audit for dist={args.dist} (n={args.n}, s={args.s}): "
            f"mod256_nonzero_count=0/{len(points)}"
        )

    return int(verified["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
