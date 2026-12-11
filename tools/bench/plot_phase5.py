"""Pure-Python publication-grade vector SVG plotter for Phase 5 benchmarks.

Generates crisp, self-contained SVG charts using only the Python standard library
(zero matplotlib or third-party plotting dependencies; zero bare asserts so it runs
identically under ``python -O``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
import sys
from xml.sax.saxutils import escape as _xml_escape

from _atomic_io import write_file_bundle
from _phase5_plan import (
    FULL_ENERGY_SHAPES,
    FULL_SOLVER_SIZES,
    QUICK_ENERGY_SHAPES,
    QUICK_SOLVER_SIZES,
    REQUIRED_ENERGY_WORKLOADS,
    solver_configs,
    spectrum_point_count,
    spectrum_shape_plan,
)


FP64_EPS = 2.220446049250313e-16
FP64_EPS_LOG10 = math.log10(FP64_EPS)  # -15.653559774527022
ERR_FLOOR = 1e-18
ERR_FLOOR_LOG10 = -18.0
_FLOAT_MAX = sys.float_info.max
_MAX_SAFE_INT_ABS = 1 << 63

_FONT_SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
_FONT_MONO = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"

# Okabe-Ito colorblind-safe publication palette
_DIST_STYLES: dict[str, dict[str, str]] = {
    "uniform": {"label": "U[-1, 1)", "color": "#0072B2", "marker": "circle"},
    "hpl": {"label": "HPL (phi=0.5)", "color": "#009E73", "marker": "square"},
    "wide_phi1": {"label": "Wide (phi=1)", "color": "#56B4E9", "marker": "triangle"},
    "wide_phi2": {"label": "Wide (phi=2)", "color": "#E69F00", "marker": "diamond"},
    "wide_phi4": {"label": "Wide (phi=4)", "color": "#D55E00", "marker": "cross"},
    "cancel": {"label": "Cancel (1e-12)", "color": "#CC79A7", "marker": "star"},
}

_SOLVER_STYLES: dict[str, dict[str, str]] = {
    "lu_lookahead_openblas": {"label": "Hybrid LU (OpenBLAS + Metal)", "color": "#0072B2", "dash": "", "marker": "circle"},
    "lu_lookahead_accel": {"label": "Hybrid LU (Accelerate + Metal)", "color": "#009E73", "dash": "", "marker": "square"},
    "lu_native_openblas": {"label": "Native OpenBLAS LU", "color": "#D55E00", "dash": "6,4", "marker": "triangle"},
    "lu_native_accelerate": {"label": "Native Accelerate LU", "color": "#64748B", "dash": "3,3", "marker": "diamond"},
    "chol_gpu_dsyrk_openblas": {"label": "Hybrid Chol GPU-dsyrk (OpenBLAS)", "color": "#0072B2", "dash": "", "marker": "star"},
    "chol_gpu_dsyrk_accel": {"label": "Hybrid Chol GPU-dsyrk (Accel)", "color": "#56B4E9", "dash": "", "marker": "circle"},
    "chol_blocked_syrk_openblas": {"label": "Hybrid Chol Blocked-SYRK (OpenBLAS)", "color": "#009E73", "dash": "8,3", "marker": "square"},
    "chol_blocked_syrk_accel": {"label": "Hybrid Chol Blocked-SYRK (Accel)", "color": "#E69F00", "dash": "8,3", "marker": "triangle"},
    "chol_native_openblas": {"label": "Native OpenBLAS Cholesky", "color": "#D55E00", "dash": "6,4", "marker": "diamond"},
    "chol_native_accelerate": {"label": "Native Accelerate Cholesky", "color": "#64748B", "dash": "3,3", "marker": "cross"},
}

_ENERGY_COLORS = {
    "soc_gpu": "#0072B2",
    "smc_gpu": "#56B4E9",
    "soc_cpu": "#D55E00",
    "smc_cpu": "#E69F00",
}


def _esc(text: object) -> str:
    return _xml_escape(str(text), {'"': "&quot;", "'": "&apos;"})


def _safe_int(val) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    if abs(val) >= _MAX_SAFE_INT_ABS:
        return None
    return int(val)


def _safe_float(val) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fv if math.isfinite(fv) else None


def _finite(val) -> float | None:
    return _safe_float(val)


def _pos_finite(val) -> float | None:
    fv = _safe_float(val)
    return fv if (fv is not None and fv > 0.0) else None


def _parse_pos_int_key(key) -> int | None:
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return key if (0 < key < _MAX_SAFE_INT_ABS) else None
    if isinstance(key, str) and key.isascii() and key.isdigit():
        val = int(key)
        return val if (0 < val < _MAX_SAFE_INT_ABS) else None
    return None


def _fmt_coord(val: float) -> str:
    if not math.isfinite(val):
        return "0.00"
    clamped = max(-1e6, min(1e6, float(val)))
    return f"{clamped:.2f}"


def _fmt_val(val: float, decimals: int) -> str:
    if not math.isfinite(val):
        return "0"
    if abs(val) >= 1e9 or (0.0 < abs(val) < 1e-4):
        return f"{val:.2e}"
    return f"{val:.{decimals}f}"


def _linear_map(val: float, d_min: float, d_max: float, r_min: float, r_max: float) -> float:
    if not (
        math.isfinite(val)
        and math.isfinite(d_min)
        and math.isfinite(d_max)
        and math.isfinite(r_min)
        and math.isfinite(r_max)
    ):
        return 0.5 * (r_min + r_max) if (math.isfinite(r_min) and math.isfinite(r_max)) else 0.0
    if d_max <= d_min:
        return 0.5 * (r_min + r_max)
    span = d_max - d_min
    if not math.isfinite(span) or span == 0.0:
        half_span = (0.5 * d_max) - (0.5 * d_min)
        if not math.isfinite(half_span) or half_span == 0.0:
            return 0.5 * (r_min + r_max)
        t = ((0.5 * val) - (0.5 * d_min)) / half_span
    else:
        t = (val - d_min) / span
    if not math.isfinite(t):
        return 0.5 * (r_min + r_max)
    t = max(-2.0, min(3.0, t))
    out = r_min + t * (r_max - r_min)
    return out if math.isfinite(out) else 0.5 * (r_min + r_max)


def _nice_upper(max_val: float, pad: float = 1.0) -> float:
    if max_val <= 0.0 or not math.isfinite(max_val):
        return 1.0
    if not math.isfinite(pad) or pad <= 0.0:
        pad = 1.0
    target = max_val * pad
    if not math.isfinite(target):
        return _FLOAT_MAX
    if target < 1e-300:
        scaled = _nice_upper(target * 1e300, pad=1.0) * 1e-300
        if math.isfinite(scaled) and scaled >= target and scaled > 0.0:
            return scaled
        return target
    exp = math.floor(math.log10(target))
    base = 10.0 ** exp
    if base == 0.0 or not math.isfinite(base):
        return target
    frac = target / base
    if not math.isfinite(frac):
        return target
    for mult in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if frac <= mult:
            cand = mult * base
            return cand if math.isfinite(cand) else _FLOAT_MAX
    cand = 10.0 * base
    return cand if math.isfinite(cand) else _FLOAT_MAX


def _nice_ticks(v_min: float, v_max: float, count: int = 5) -> list[float]:
    if not (math.isfinite(v_min) and math.isfinite(v_max)):
        return [0.0]
    if v_max <= v_min or count <= 1:
        return [v_min]
    step = (v_max / float(count)) - (v_min / float(count))
    if not math.isfinite(step):
        return [v_min, v_max]
    ticks: list[float] = []
    for i in range(count + 1):
        if i == 0:
            ticks.append(v_min)
        elif i == count:
            ticks.append(v_max)
        else:
            val = v_min + i * step
            ticks.append(val if math.isfinite(val) else v_max)
    return ticks


def _marker_svg(kind: str, cx: float, cy: float, r: float, color: str, *, hollow: bool = False) -> str:
    fill = "#FFFFFF" if hollow else color
    stroke = color
    sw = "1.8" if hollow else "1.2"
    x = _fmt_coord(cx)
    y = _fmt_coord(cy)
    if kind == "square":
        return (
            f'<rect x="{_fmt_coord(cx - r)}" y="{_fmt_coord(cy - r)}" '
            f'width="{_fmt_coord(2 * r)}" height="{_fmt_coord(2 * r)}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
    if kind == "triangle":
        pts = (
            f"{_fmt_coord(cx)},{_fmt_coord(cy - r * 1.15)} "
            f"{_fmt_coord(cx - r * 1.05)},{_fmt_coord(cy + r * 0.9)} "
            f"{_fmt_coord(cx + r * 1.05)},{_fmt_coord(cy + r * 0.9)}"
        )
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "diamond":
        pts = (
            f"{_fmt_coord(cx)},{_fmt_coord(cy - r * 1.2)} "
            f"{_fmt_coord(cx + r * 1.1)},{_fmt_coord(cy)} "
            f"{_fmt_coord(cx)},{_fmt_coord(cy + r * 1.2)} "
            f"{_fmt_coord(cx - r * 1.1)},{_fmt_coord(cy)}"
        )
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "cross":
        d = r * 0.95
        return (
            f'<g stroke="{stroke}" stroke-width="2.0" stroke-linecap="round">'
            f'<line x1="{_fmt_coord(cx - d)}" y1="{_fmt_coord(cy - d)}" '
            f'x2="{_fmt_coord(cx + d)}" y2="{_fmt_coord(cy + d)}"/>'
            f'<line x1="{_fmt_coord(cx - d)}" y1="{_fmt_coord(cy + d)}" '
            f'x2="{_fmt_coord(cx + d)}" y2="{_fmt_coord(cy - d)}"/>'
            f"</g>"
        )
    if kind == "star":
        coords: list[str] = []
        for idx in range(10):
            angle = -math.pi / 2.0 + idx * (math.pi / 5.0)
            rad = r * 1.35 if idx % 2 == 0 else r * 0.58
            coords.append(f"{_fmt_coord(cx + rad * math.cos(angle))},{_fmt_coord(cy + rad * math.sin(angle))}")
        return f'<polygon points="{" ".join(coords)}" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>'
    return f'<circle cx="{x}" cy="{y}" r="{_fmt_coord(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}">'
        ),
        "  <defs>",
        '    <pattern id="diagHatch" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">',
        '      <line x1="0" y1="0" x2="0" y2="6" stroke="#FFFFFF" stroke-width="2" stroke-opacity="0.45"/>',
        "    </pattern>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        (
            f'  <text x="{width / 2:.1f}" y="28" text-anchor="middle" '
            f'font-family="{_FONT_SANS}" font-size="16" font-weight="700" fill="#0F172A">{_esc(title)}</text>'
        ),
        (
            f'  <text x="{width / 2:.1f}" y="47" text-anchor="middle" '
            f'font-family="{_FONT_SANS}" font-size="11.5" fill="#475569">{_esc(subtitle)}</text>'
        ),
    ]


def _placeholder_svg(width: int, height: int, title: str, subtitle: str, message: str) -> str:
    lines = _svg_open(width, height, title, subtitle)
    lines.append(
        f'  <rect x="48" y="72" width="{width - 96}" height="{height - 112}" rx="8" '
        f'fill="#F8FAFC" stroke="#CBD5E1" stroke-dasharray="6,4"/>'
    )
    lines.append(
        f'  <text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="13" fill="#64748B">{_esc(message)}</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _chip_brand(result: dict) -> str:
    if not isinstance(result, dict):
        return "Apple Silicon"
    fp = result.get("fingerprint") if isinstance(result.get("fingerprint"), dict) else {}
    return str(fp.get("cpu_brand") or result.get("platform") or "Apple Silicon")


def _select_primary_spectrum_shape(spectrum: dict) -> tuple[str | None, dict | None]:
    if not isinstance(spectrum, dict):
        return None, None
    shapes = spectrum.get("shapes")
    if not isinstance(shapes, dict) or not shapes:
        return None, None
    if "4096" in shapes and isinstance(shapes["4096"], dict) and shapes["4096"].get("status") == "measured":
        return "4096", shapes["4096"]
    for key, val in shapes.items():
        if isinstance(val, dict) and val.get("status") == "measured":
            return str(key), val
    return None, None


def render_pareto_spectrum_svg(result: dict) -> str:
    """Render Paper Main Figure: s=12..24 precision & throughput Pareto spectrum."""
    width, height = 1140, 560
    if not isinstance(result, dict):
        result = {}
    brand = _chip_brand(result)
    sections = result.get("sections") if isinstance(result.get("sections"), dict) else {}
    spectrum = sections.get("spectrum") if isinstance(sections.get("spectrum"), dict) else {}
    shape_key, shape_data = _select_primary_spectrum_shape(spectrum)

    title = f"Metal-Ozaki-FP64 Precision-Throughput Pareto Spectrum ({brand})"
    if not shape_data:
        return _placeholder_svg(
            width,
            height,
            title,
            "s=12..24 precision vs moduli count and throughput frontier",
            "Spectrum section not measured in this report.",
        )

    raw_shape_dims = shape_data.get("shape")
    shape_dims = raw_shape_dims if isinstance(raw_shape_dims, list) and raw_shape_dims else [shape_key, shape_key, shape_key]
    shape_label = "x".join(str(x) for x in shape_dims)
    subtitle = (
        f"Primary shape {shape_label} (LIMB16 exact CRT, 64-pt Fraction oracle); "
        "solid = FAST, dashed = ACCU, star halo = FP64-exact crossover s*"
    )
    lines = _svg_open(width, height, title, subtitle)

    dists = shape_data.get("distributions") if isinstance(shape_data.get("distributions"), dict) else {}
    s_values_set: set[int] = set()
    log_errs: list[float] = []
    tflops_vals: list[float] = []
    for d_rec in dists.values():
        if not isinstance(d_rec, dict):
            continue
        modes = d_rec.get("modes")
        if not isinstance(modes, dict):
            continue
        for mode_rows in modes.values():
            if not isinstance(mode_rows, list):
                continue
            for row in mode_rows:
                if not isinstance(row, dict):
                    continue
                sv = _safe_int(row.get("s"))
                if sv is None:
                    continue
                s_values_set.add(sv)
                err = _safe_float(row.get("err_elem"))
                if err is not None and err >= 0.0:
                    log_errs.append(math.log10(max(err, ERR_FLOOR)))
                tf = _pos_finite(row.get("tflops"))
                if tf is not None:
                    tflops_vals.append(tf)

    s_values = sorted(s_values_set)
    if not s_values:
        return _placeholder_svg(width, height, title, subtitle, "No valid spectrum data points available.")

    # Also include 8192 anchor TFLOPS in right panel bounds if present
    shapes_map = spectrum.get("shapes") if isinstance(spectrum.get("shapes"), dict) else {}
    anchor_key = "8192" if "8192" in shapes_map and shape_key != "8192" else None
    anchor_data = (
        shapes_map[anchor_key]
        if anchor_key
        and isinstance(shapes_map.get(anchor_key), dict)
        and shapes_map[anchor_key].get("status") == "measured"
        else None
    )
    if anchor_data:
        anchor_dists = anchor_data.get("distributions")
        if isinstance(anchor_dists, dict):
            for d_rec in anchor_dists.values():
                if not isinstance(d_rec, dict):
                    continue
                a_modes = d_rec.get("modes")
                if not isinstance(a_modes, dict):
                    continue
                for mode_rows in a_modes.values():
                    if not isinstance(mode_rows, list):
                        continue
                    for row in mode_rows:
                        if not isinstance(row, dict) or _safe_int(row.get("s")) is None:
                            continue
                        tf = _pos_finite(row.get("tflops"))
                        if tf is not None:
                            tflops_vals.append(tf)

    y_log_min = ERR_FLOOR_LOG10
    y_log_max = max(-6.0, math.ceil(max(log_errs, default=-10.0)) + 1.0)
    y_log_max = min(0.0, max(-10.0, y_log_max))
    s_min, s_max = min(s_values), max(s_values)
    if s_min == s_max:
        s_min -= 1
        s_max += 1

    # Left panel geometry: Precision (log10 err_elem) vs moduli count s
    lx0, ly0, lw, lh = 76.0, 82.0, 468.0, 354.0
    lx1, ly1 = lx0 + lw, ly0 + lh
    lines.append(
        f'  <text x="{lx0 + lw / 2:.1f}" y="{ly0 - 12:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="12.5" font-weight="600" fill="#1E293B">'
        "(a) Normalized Error vs Moduli Count s</text>"
    )
    lines.append(
        f'  <rect x="{lx0:.1f}" y="{ly0:.1f}" width="{lw:.1f}" height="{lh:.1f}" '
        f'fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1"/>'
    )

    # Horizontal gridlines & y ticks (every 2 decades)
    y_decades = list(range(int(y_log_min), int(y_log_max) + 1, 2))
    if int(y_log_max) not in y_decades:
        y_decades.append(int(y_log_max))
    for dec in y_decades:
        py = _linear_map(float(dec), y_log_min, y_log_max, ly1, ly0)
        lines.append(
            f'  <line x1="{lx0:.1f}" y1="{_fmt_coord(py)}" x2="{lx1:.1f}" y2="{_fmt_coord(py)}" '
            f'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 8:.1f}" y="{_fmt_coord(py + 4)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#475569">1e{dec}</text>'
        )

    # Vertical gridlines & x ticks (swept s values)
    for sv in s_values:
        px = _linear_map(float(sv), float(s_min), float(s_max), lx0 + 14.0, lx1 - 14.0)
        lines.append(
            f'  <line x1="{_fmt_coord(px)}" y1="{ly0:.1f}" x2="{_fmt_coord(px)}" y2="{ly1:.1f}" '
            f'stroke="#F1F5F9" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{_fmt_coord(px)}" y="{ly1 + 17:.1f}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#334155">{sv}</text>'
        )

    # IEEE FP64 epsilon threshold line on left panel
    eps_y = _linear_map(FP64_EPS_LOG10, y_log_min, y_log_max, ly1, ly0)
    lines.append(
        f'  <line x1="{lx0:.1f}" y1="{_fmt_coord(eps_y)}" x2="{lx1:.1f}" y2="{_fmt_coord(eps_y)}" '
        f'stroke="#DC2626" stroke-width="1.3" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'  <text x="{lx1 - 6:.1f}" y="{_fmt_coord(eps_y - 5)}" text-anchor="end" '
        f'font-family="{_FONT_SANS}" font-size="9.5" font-weight="600" fill="#B91C1C">'
        "IEEE FP64 eps (2.22e-16)</text>"
    )

    # Plot curves on left panel
    crossover_annotations: list[tuple[float, float, str, str]] = []
    for dist_key, style in _DIST_STYLES.items():
        d_rec = dists.get(dist_key)
        if not isinstance(d_rec, dict):
            continue
        modes = d_rec.get("modes") if isinstance(d_rec.get("modes"), dict) else {}
        color = style["color"]
        marker = style["marker"]
        for mode_name, is_dashed in (("FAST", False), ("ACCU", True)):
            raw_rows = modes.get(mode_name)
            if not isinstance(raw_rows, list):
                continue
            valid_rows = [
                (sv, row)
                for row in raw_rows
                if isinstance(row, dict) and (sv := _safe_int(row.get("s"))) is not None
            ]
            pts: list[tuple[float, float, int]] = []
            for sv, row in sorted(valid_rows, key=lambda item: item[0]):
                err = _safe_float(row.get("err_elem"))
                if err is None or err < 0.0:
                    continue
                ly_val = max(y_log_min, min(y_log_max, math.log10(max(err, ERR_FLOOR))))
                px = _linear_map(float(sv), float(s_min), float(s_max), lx0 + 14.0, lx1 - 14.0)
                py = _linear_map(ly_val, y_log_min, y_log_max, ly1, ly0)
                pts.append((px, py, sv))
            if not pts:
                continue
            path_d = " ".join(
                f"{'M' if idx == 0 else 'L'}{_fmt_coord(px)},{_fmt_coord(py)}"
                for idx, (px, py, _) in enumerate(pts)
            )
            dash_attr = ' stroke-dasharray="5,3" stroke-opacity="0.78"' if is_dashed else ""
            lines.append(
                f'  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="1.9"{dash_attr}/>'
            )
            for px, py, _ in pts:
                lines.append("  " + _marker_svg(marker, px, py, 3.4, color, hollow=is_dashed))

            # Highlight FP64 crossover s* for FAST (or ACCU if FAST didn't cross)
            min_s_map = d_rec.get("min_s_fp64") if isinstance(d_rec.get("min_s_fp64"), dict) else {}
            s_star = _safe_int(min_s_map.get(mode_name))
            fast_s_star = _safe_int(min_s_map.get("FAST"))
            if s_star is not None and (mode_name == "FAST" or fast_s_star is None):
                match_pt = next(((px, py) for px, py, sv in pts if sv == s_star), None)
                if match_pt is not None:
                    cx, cy = match_pt
                    lines.append(
                        f'  <circle cx="{_fmt_coord(cx)}" cy="{_fmt_coord(cy)}" r="7.5" fill="none" '
                        f'stroke="{color}" stroke-width="1.6" stroke-dasharray="2,2"/>'
                    )
                    tag = f"{dist_key}: s*={s_star}" if mode_name == "FAST" else f"{dist_key}(A): s*={s_star}"
                    crossover_annotations.append((cx, cy, tag, color))

    # Render non-overlapping s* callout badge box in upper-right of left panel
    if crossover_annotations:
        bx = lx1 - 154.0
        by = ly0 + 10.0
        bh = 18.0 + 14.5 * len(crossover_annotations)
        lines.append(
            f'  <rect x="{bx:.1f}" y="{by:.1f}" width="146" height="{bh:.1f}" rx="4" '
            f'fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{bx + 8:.1f}" y="{by + 13:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="9.5" font-weight="700" fill="#0F172A">FP64 Crossover (s*)</text>'
        )
        for idx, (_, _, tag, color) in enumerate(crossover_annotations):
            ty = by + 26.5 + idx * 14.5
            lines.append(
                f'  <circle cx="{bx + 11:.1f}" cy="{ty - 3:.1f}" r="3.2" fill="{color}"/>'
            )
            lines.append(
                f'  <text x="{bx + 19:.1f}" y="{ty:.1f}" font-family="{_FONT_MONO}" '
                f'font-size="9" fill="#1E293B">{_esc(tag)}</text>'
            )

    lines.append(
        f'  <text x="{lx0 + lw / 2:.1f}" y="{ly1 + 36:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">Moduli Count (s)</text>'
    )
    lines.append(
        f'  <text x="20" y="{ly0 + lh / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {ly0 + lh / 2:.1f})" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">'
        "Normalized Elementwise Error err_elem</text>"
    )

    # Right panel geometry: Pareto Frontier (Precision digits -log10(err_elem) vs Throughput TFLOPS)
    rx0, ry0, rw, rh = 618.0, 82.0, 474.0, 354.0
    rx1, ry1 = rx0 + rw, ry0 + rh
    lines.append(
        f'  <text x="{rx0 + rw / 2:.1f}" y="{ry0 - 12:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="12.5" font-weight="600" fill="#1E293B">'
        "(b) Pareto Frontier: Precision Digits vs Throughput</text>"
    )
    lines.append(
        f'  <rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
        f'fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1"/>'
    )

    tf_max = _nice_upper(max(tflops_vals, default=1.0), 1.08)
    tf_min = 0.0
    dig_min = max(0.0, float((math.floor(-y_log_max) // 2) * 2))
    dig_max = -ERR_FLOOR_LOG10

    dig_ticks = list(range(int(dig_min), int(dig_max) + 1, 2))
    if int(dig_max) not in dig_ticks:
        dig_ticks.append(int(dig_max))
    for dig in dig_ticks:
        py = _linear_map(float(dig), dig_min, dig_max, ry1, ry0)
        lines.append(
            f'  <line x1="{rx0:.1f}" y1="{_fmt_coord(py)}" x2="{rx1:.1f}" y2="{_fmt_coord(py)}" '
            f'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 8:.1f}" y="{_fmt_coord(py + 4)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#475569">{dig}</text>'
        )

    for tv in _nice_ticks(tf_min, tf_max, 5):
        px = _linear_map(tv, tf_min, tf_max, rx0 + 10.0, rx1 - 12.0)
        lines.append(
            f'  <line x1="{_fmt_coord(px)}" y1="{ry0:.1f}" x2="{_fmt_coord(px)}" y2="{ry1:.1f}" '
            f'stroke="#F1F5F9" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{_fmt_coord(px)}" y="{ry1 + 17:.1f}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#334155">{_fmt_val(tv, 2)}</text>'
        )

    # IEEE FP64 15.65 digits line on right panel
    fp64_dig_y = _linear_map(-FP64_EPS_LOG10, dig_min, dig_max, ry1, ry0)
    lines.append(
        f'  <line x1="{rx0:.1f}" y1="{_fmt_coord(fp64_dig_y)}" x2="{rx1:.1f}" y2="{_fmt_coord(fp64_dig_y)}" '
        f'stroke="#DC2626" stroke-width="1.3" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'  <text x="{rx0 + 8:.1f}" y="{_fmt_coord(fp64_dig_y - 5)}" text-anchor="start" '
        f'font-family="{_FONT_SANS}" font-size="9.5" font-weight="600" fill="#B91C1C">'
        "15.65 digits (IEEE FP64)</text>"
    )

    # Plot FAST Pareto curves per distribution on right panel
    for dist_key, style in _DIST_STYLES.items():
        d_rec = dists.get(dist_key)
        if not isinstance(d_rec, dict):
            continue
        modes = d_rec.get("modes")
        if not isinstance(modes, dict):
            continue
        raw_rows = modes.get("FAST")
        if not isinstance(raw_rows, list):
            continue
        color = style["color"]
        marker = style["marker"]
        valid_rows = [
            (sv, row)
            for row in raw_rows
            if isinstance(row, dict) and (sv := _safe_int(row.get("s"))) is not None
        ]
        pts_p: list[tuple[float, float, int]] = []
        for sv, row in sorted(valid_rows, key=lambda item: item[0]):
            tf = _pos_finite(row.get("tflops"))
            err = _safe_float(row.get("err_elem"))
            if tf is None or err is None or err < 0.0:
                continue
            digits = max(dig_min, min(dig_max, -math.log10(max(err, ERR_FLOOR))))
            px = _linear_map(tf, tf_min, tf_max, rx0 + 10.0, rx1 - 12.0)
            py = _linear_map(digits, dig_min, dig_max, ry1, ry0)
            pts_p.append((px, py, sv))
        if not pts_p:
            continue
        path_d = " ".join(
            f"{'M' if idx == 0 else 'L'}{_fmt_coord(px)},{_fmt_coord(py)}"
            for idx, (px, py, _) in enumerate(pts_p)
        )
        lines.append(f'  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="1.9"/>')
        for px, py, sv in pts_p:
            lines.append("  " + _marker_svg(marker, px, py, 3.6, color))
            if dist_key == "uniform" and sv in (12, 14, 16, 20, 24):
                lines.append(
                    f'  <text x="{_fmt_coord(px)}" y="{_fmt_coord(py - 7)}" text-anchor="middle" '
                    f'font-family="{_FONT_MONO}" font-size="8.5" font-weight="600" fill="{color}">s={sv}</text>'
                )

    # Overlay 8192 uniform FAST anchor points if measured
    if anchor_data:
        anchor_dists = anchor_data.get("distributions")
        uniform_anchor = anchor_dists.get("uniform") if isinstance(anchor_dists, dict) else None
        anchor_modes = uniform_anchor.get("modes") if isinstance(uniform_anchor, dict) else None
        u_anchor = anchor_modes.get("FAST") if isinstance(anchor_modes, dict) else None
        for row in u_anchor if isinstance(u_anchor, list) else []:
            if not isinstance(row, dict):
                continue
            sv = _safe_int(row.get("s"))
            tf = _pos_finite(row.get("tflops"))
            err = _safe_float(row.get("err_elem"))
            if sv is None or tf is None or err is None or err < 0.0:
                continue
            digits = max(dig_min, min(dig_max, -math.log10(max(err, ERR_FLOOR))))
            px = _linear_map(tf, tf_min, tf_max, rx0 + 10.0, rx1 - 12.0)
            py = _linear_map(digits, dig_min, dig_max, ry1, ry0)
            lines.append("  " + _marker_svg("diamond", px, py, 4.6, "#0F172A", hollow=True))

    lines.append(
        f'  <text x="{rx0 + rw / 2:.1f}" y="{ry1 + 36:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">'
        "Sustained Emulated FP64 Throughput (TFLOPS)</text>"
    )
    lines.append(
        f'  <text x="{rx0 - 44:.1f}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {rx0 - 44:.1f} {ry0 + rh / 2:.1f})" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">'
        "Precision (-log10 err_elem, digits)</text>"
    )

    # Bottom shared legend
    leg_y = 502.0
    lines.append(
        f'  <rect x="64" y="{leg_y - 14:.1f}" width="{width - 128}" height="44" rx="5" '
        f'fill="#F8FAFC" stroke="#E2E8F0"/>'
    )
    col_w = (width - 160) / float(len(_DIST_STYLES))
    for idx, (dist_key, style) in enumerate(_DIST_STYLES.items()):
        lx = 86.0 + idx * col_w
        lines.append(
            f'  <line x1="{lx:.1f}" y1="{leg_y + 2:.1f}" x2="{lx + 20:.1f}" y2="{leg_y + 2:.1f}" '
            f'stroke="{style["color"]}" stroke-width="2.2"/>'
        )
        lines.append("  " + _marker_svg(style["marker"], lx + 10.0, leg_y + 2.0, 3.6, style["color"]))
        lines.append(
            f'  <text x="{lx + 26:.1f}" y="{leg_y + 6:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="10.5" fill="#1E293B">{_esc(style["label"])}</text>'
        )
    lines.append(
        f'  <text x="{width / 2:.1f}" y="{leg_y + 22:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="9.5" fill="#64748B">'
        "Solid lines / filled markers: FAST scaling; dashed lines / hollow markers: ACCU scaling"
        + ("; hollow dark diamonds: 8192^3 anchors." if anchor_data else ".")
        + "</text>"
    )

    lines.append("</svg>\n")
    return "\n".join(lines)


def _render_solver_panel(
    lines: list[str],
    *,
    panel_title: str,
    x0: float,
    y0: float,
    w: float,
    h: float,
    sizes: list[int],
    skipped_sizes: set[int],
    bucket: dict,
    series_order: list[str],
) -> list[str]:
    """Render one solver scaling panel (LU or Cholesky) and return active series keys."""
    x1, y1 = x0 + w, y0 + h
    lines.append(
        f'  <text x="{x0 + w / 2:.1f}" y="{y0 - 12:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="12.5" font-weight="600" fill="#1E293B">{_esc(panel_title)}</text>'
    )
    lines.append(
        f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1"/>'
    )

    series_points: dict[str, list[tuple[int, float]]] = {}
    all_gflops: list[float] = []
    for n in sizes:
        rows = bucket.get(str(n))
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("status") != "measured":
                continue
            row_n = row.get("N") if "N" in row else row.get("n")
            if row_n is not None and _safe_int(row_n) is None:
                continue
            name = str(row.get("name") or "")
            gf = _pos_finite(row.get("gflops"))
            if name and gf is not None:
                series_points.setdefault(name, []).append((n, gf))
                all_gflops.append(gf)

    g_max = _nice_upper(max(all_gflops, default=100.0), 1.12)
    log_sizes = [math.log2(max(1, n)) for n in sizes]
    lx_min = min(log_sizes, default=9.0)
    lx_max = max(log_sizes, default=14.0)
    if lx_min == lx_max:
        lx_min -= 1.0
        lx_max += 1.0

    # Y grid & ticks
    for gv in _nice_ticks(0.0, g_max, 5):
        py = _linear_map(gv, 0.0, g_max, y1, y0)
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{_fmt_coord(py)}" x2="{x1:.1f}" y2="{_fmt_coord(py)}" '
            f'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x0 - 8:.1f}" y="{_fmt_coord(py + 4)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#475569">{_fmt_val(gv, 0)}</text>'
        )

    # X grid & ticks
    for n in sizes:
        px = _linear_map(math.log2(max(1, n)), lx_min, lx_max, x0 + 18.0, x1 - 18.0)
        lines.append(
            f'  <line x1="{_fmt_coord(px)}" y1="{y0:.1f}" x2="{_fmt_coord(px)}" y2="{y1:.1f}" '
            f'stroke="#F1F5F9" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{_fmt_coord(px)}" y="{y1 + 17:.1f}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#334155">{n}</text>'
        )
        if n in skipped_sizes:
            lines.append(
                f'  <text x="{_fmt_coord(px)}" y="{y0 + 18:.1f}" text-anchor="middle" '
                f'font-family="{_FONT_SANS}" font-size="8.5" fill="#94A3B8">skipped (RAM)</text>'
            )

    active_keys: list[str] = []
    ordered_keys = [k for k in series_order if k in series_points] + [
        k for k in sorted(series_points) if k not in series_order
    ]
    for key in ordered_keys:
        pts_raw = sorted(series_points[key], key=lambda item: item[0])
        if not pts_raw:
            continue
        active_keys.append(key)
        st = _SOLVER_STYLES.get(key, {"label": key, "color": "#334155", "dash": "", "marker": "circle"})
        color = st["color"]
        dash = st["dash"]
        marker = st["marker"]
        coords: list[tuple[float, float, float]] = []
        for n, gf in pts_raw:
            px = _linear_map(math.log2(max(1, n)), lx_min, lx_max, x0 + 18.0, x1 - 18.0)
            py = _linear_map(gf, 0.0, g_max, y1, y0)
            coords.append((px, py, gf))
        path_d = " ".join(
            f"{'M' if idx == 0 else 'L'}{_fmt_coord(px)},{_fmt_coord(py)}"
            for idx, (px, py, _) in enumerate(coords)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.1"{dash_attr}/>')
        for px, py, _ in coords:
            lines.append("  " + _marker_svg(marker, px, py, 3.8, color, hollow=bool(dash)))
        last_x, last_y, last_gf = coords[-1]
        lines.append(
            f'  <text x="{_fmt_coord(last_x - 4)}" y="{_fmt_coord(last_y - 7)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="8.8" font-weight="600" fill="{color}">{_fmt_val(last_gf, 0)}</text>'
        )

    lines.append(
        f'  <text x="{x0 + w / 2:.1f}" y="{y1 + 35:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">'
        "Matrix Dimension N (log2 scale)</text>"
    )
    return active_keys


def render_solver_scaling_svg(result: dict) -> str:
    """Render large-N Hybrid LU & Cholesky GFLOPS scaling vs native CPU BLAS."""
    width, height = 1140, 560
    if not isinstance(result, dict):
        result = {}
    brand = _chip_brand(result)
    sections = result.get("sections") if isinstance(result.get("sections"), dict) else {}
    solver = sections.get("solver") if isinstance(sections.get("solver"), dict) else {}
    title = f"Hybrid CPU/GPU Solver Scaling (LU & Cholesky) — {brand}"

    if solver.get("status") != "measured":
        return _placeholder_svg(
            width,
            height,
            title,
            "N=1024..16384 true-FP64 (s=16) GFLOPS scaling vs native Accelerate & OpenBLAS",
            "Solver section not measured in this report.",
        )

    raw_sizes = solver.get("sizes")
    sizes = sorted(
        {
            n_val
            for n in (raw_sizes if isinstance(raw_sizes, list) else [])
            if (n_val := _safe_int(n)) is not None and n_val > 0
        }
    )
    ram_pf = solver.get("ram_preflight") if isinstance(solver.get("ram_preflight"), dict) else {}
    skipped = {
        k_val
        for k, v in ram_pf.items()
        if isinstance(v, dict) and v.get("status") == "skipped" and (k_val := _parse_pos_int_key(k)) is not None
    }
    lu_bucket = solver.get("lu") if isinstance(solver.get("lu"), dict) else {}
    chol_bucket = solver.get("cholesky") if isinstance(solver.get("cholesky"), dict) else {}
    if not sizes:
        sizes = sorted(
            {
                k_val
                for k in (*lu_bucket.keys(), *chol_bucket.keys())
                if (k_val := _parse_pos_int_key(k)) is not None
            }
        )
    if not sizes:
        return _placeholder_svg(width, height, title, "Hybrid LU & Cholesky GFLOPS scaling", "No solver sizes recorded.")

    summary = solver.get("summary") if isinstance(solver.get("summary"), dict) else {}
    max_bwd = _safe_float(summary.get("max_hpl_backward_err"))
    bwd_str = f"max HPL backward err = {_fmt_val(max_bwd, 4)}" if max_bwd is not None else "HPL backward err verified"
    gpu_syrk_str = "GPU-dsyrk active" if solver.get("gpu_dsyrk_supported") else "blocked-SYRK fallback"
    s_disp = _safe_int(solver.get("s"))
    subtitle = f"True-FP64 operating point (s={s_disp if s_disp is not None else 16}), {gpu_syrk_str}, {bwd_str}"
    lines = _svg_open(width, height, title, subtitle)

    lu_order = [
        "lu_lookahead_openblas",
        "lu_lookahead_accel",
        "lu_native_openblas",
        "lu_native_accelerate",
    ]
    chol_order = [
        "chol_gpu_dsyrk_openblas",
        "chol_gpu_dsyrk_accel",
        "chol_blocked_syrk_openblas",
        "chol_blocked_syrk_accel",
        "chol_native_openblas",
        "chol_native_accelerate",
    ]

    lu_active = _render_solver_panel(
        lines,
        panel_title="(a) Hybrid LU (dgetrf + dgetrs)",
        x0=76.0,
        y0=84.0,
        w=468.0,
        h=338.0,
        sizes=sizes,
        skipped_sizes=skipped,
        bucket=lu_bucket,
        series_order=lu_order,
    )
    chol_active = _render_solver_panel(
        lines,
        panel_title="(b) Hybrid Cholesky (dpotrf + dpotrs)",
        x0=618.0,
        y0=84.0,
        w=474.0,
        h=338.0,
        sizes=sizes,
        skipped_sizes=skipped,
        bucket=chol_bucket,
        series_order=chol_order,
    )

    lines.append(
        '  <text x="20" y="253" text-anchor="middle" transform="rotate(-90 20 253)" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">'
        "Effective Throughput (GFLOPS)</text>"
    )

    # Bottom dual-column legend
    all_leg = []
    for k in (*lu_active, *chol_active):
        if k not in all_leg:
            all_leg.append(k)
    leg_y = 482.0
    lines.append(
        f'  <rect x="64" y="{leg_y - 12:.1f}" width="{width - 128}" height="68" rx="5" '
        f'fill="#F8FAFC" stroke="#E2E8F0"/>'
    )
    cols = 4
    col_w = (width - 156) / float(cols)
    for idx, key in enumerate(all_leg[:12]):
        st = _SOLVER_STYLES.get(key, {"label": key, "color": "#334155", "dash": "", "marker": "circle"})
        row_i = idx // cols
        col_i = idx % cols
        lx = 80.0 + col_i * col_w
        ly = leg_y + 4.0 + row_i * 20.0
        dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        lines.append(
            f'  <line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 20:.1f}" y2="{ly:.1f}" '
            f'stroke="{st["color"]}" stroke-width="2.1"{dash_attr}/>'
        )
        lines.append("  " + _marker_svg(st["marker"], lx + 10.0, ly, 3.3, st["color"], hollow=bool(st["dash"])))
        lines.append(
            f'  <text x="{lx + 25:.1f}" y="{ly + 3.5:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="9.5" fill="#1E293B">{_esc(st["label"])}</text>'
        )

    lines.append("</svg>\n")
    return "\n".join(lines)


def render_energy_efficiency_svg(result: dict) -> str:
    """Render dual-domain GFLOPS/W bar chart (SoC Package vs Whole-Machine SMC)."""
    width, height = 1020, 530
    if not isinstance(result, dict):
        result = {}
    brand = _chip_brand(result)
    sections = result.get("sections") if isinstance(result.get("sections"), dict) else {}
    energy = sections.get("energy") if isinstance(sections.get("energy"), dict) else {}
    title = f"Dual-Domain Energy Efficiency (GFLOPS/W) — {brand}"

    if energy.get("status") != "measured":
        return _placeholder_svg(
            width,
            height,
            title,
            "Same-window mactop SoC Package vs Whole-Machine SMC comparison (GPU vs CPU)",
            "Energy section not measured in this report.",
        )

    # Flatten measured workload entries across shapes
    entries: list[dict] = []
    shapes_map = energy.get("shapes") if isinstance(energy.get("shapes"), dict) else {}
    for shape_key, shape_rec in shapes_map.items():
        if not isinstance(shape_rec, dict) or shape_rec.get("status") != "measured":
            continue
        workloads = shape_rec.get("workloads") if isinstance(shape_rec.get("workloads"), list) else []
        for wk in workloads:
            if not isinstance(wk, dict) or wk.get("status") != "measured":
                continue
            soc_incomplete = (
                wk.get("soc_package_status") == "incomplete_cpu_rail"
                or (
                    isinstance(wk.get("power"), dict)
                    and wk["power"].get("soc_package_status") == "incomplete_cpu_rail"
                )
            )
            soc_eff = None if soc_incomplete else _pos_finite(wk.get("soc_package_gflops_per_w"))
            smc_full = _pos_finite(wk.get("whole_machine_gflops_per_w"))
            smc_conf = _pos_finite(wk.get("whole_machine_confirmed_gflops_per_w"))
            smc_eff = smc_full if smc_full is not None else smc_conf
            ratio = _safe_float(wk.get("whole_machine_confirmed_ratio"))
            partial_smc = (smc_full is None) and (smc_conf is not None)
            entries.append(
                {
                    "shape": str(shape_key),
                    "workload": str(wk.get("workload") or "unknown"),
                    "backend": str(wk.get("backend") or ""),
                    "window_gflops": _pos_finite(wk.get("window_gflops")),
                    "soc_incomplete": soc_incomplete,
                    "soc_eff": soc_eff,
                    "smc_eff": smc_eff,
                    "soc_w": None if soc_incomplete else _pos_finite(wk.get("soc_package_w")),
                    "smc_w": _pos_finite(wk.get("whole_machine_w")) or _pos_finite(wk.get("whole_machine_confirmed_mean_w")),
                    "partial_smc": partial_smc,
                    "confirmed_ratio": ratio,
                    "thermal_before": wk.get("thermal_before"),
                    "thermal_after": wk.get("thermal_after"),
                }
            )

    if not entries:
        return _placeholder_svg(
            width,
            height,
            title,
            "Same-window mactop SoC Package vs Whole-Machine SMC comparison",
            "No measured energy workloads available.",
        )

    has_power = any(e["soc_eff"] is not None or e["smc_eff"] is not None for e in entries)
    metric_label = "Energy Efficiency (GFLOPS / W)" if has_power else "Window Throughput (GFLOPS, power unavailable)"
    win_sec = _pos_finite(energy.get("window_seconds"))
    win_lbl = f"{win_sec:g}" if win_sec is not None else "?"
    subtitle = (
        f"Window {win_lbl}s/workload; solid = SoC Package (cpu+gpu+ane+dram+sram), "
        "hatched = Whole-Machine SMC"
    )
    lines = _svg_open(width, height, title, subtitle)

    x0, y0, w, h = 84.0, 82.0, 888.0, 326.0
    x1, y1 = x0 + w, y0 + h
    lines.append(
        f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1"/>'
    )

    if has_power:
        vals = [v for e in entries for v in (e["soc_eff"], e["smc_eff"]) if v is not None]
    else:
        vals = [e["window_gflops"] for e in entries if e["window_gflops"] is not None]
    y_max = _nice_upper(max(vals, default=10.0), 1.15)

    for yv in _nice_ticks(0.0, y_max, 5):
        py = _linear_map(yv, 0.0, y_max, y1, y0)
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{_fmt_coord(py)}" x2="{x1:.1f}" y2="{_fmt_coord(py)}" '
            f'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x0 - 8:.1f}" y="{_fmt_coord(py + 4)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="#475569">{_fmt_val(yv, 1)}</text>'
        )

    n_groups = len(entries)
    group_w = w / float(max(1, n_groups))
    bar_w = min(38.0, max(12.0, group_w * 0.32))
    gap = max(4.0, bar_w * 0.18)

    label_pretty = {
        "metal_s14": "Metal s=14",
        "metal_s16": "Metal s=16",
        "cpu_accelerate": "Accelerate",
        "cpu_openblas": "OpenBLAS",
    }

    any_partial = False
    any_incomplete_soc = False
    for idx, entry in enumerate(entries):
        cx = x0 + (idx + 0.5) * group_w
        is_gpu = entry["backend"] == "metal" or entry["workload"].startswith("metal")
        soc_col = _ENERGY_COLORS["soc_gpu"] if is_gpu else _ENERGY_COLORS["soc_cpu"]
        smc_col = _ENERGY_COLORS["smc_gpu"] if is_gpu else _ENERGY_COLORS["smc_cpu"]

        if has_power:
            soc_val = entry["soc_eff"]
            smc_val = entry["smc_eff"]
            bx_left = cx - bar_w - gap * 0.5
            bx_right = cx + gap * 0.5
            if soc_val is not None:
                by = max(y0, min(y1, _linear_map(soc_val, 0.0, y_max, y1, y0)))
                bh = max(1.0, y1 - by)
                lines.append(
                    f'  <rect x="{_fmt_coord(bx_left)}" y="{_fmt_coord(by)}" width="{_fmt_coord(bar_w)}" height="{_fmt_coord(bh)}" '
                    f'rx="2" fill="{soc_col}"/>'
                )
                lines.append(
                    f'  <text x="{_fmt_coord(bx_left + bar_w / 2)}" y="{_fmt_coord(by - 5)}" text-anchor="middle" '
                    f'font-family="{_FONT_MONO}" font-size="9" font-weight="600" fill="{soc_col}">'
                    f"{_fmt_val(soc_val, 1)}</text>"
                )
            elif entry["soc_incomplete"]:
                any_incomplete_soc = True
                lines.append(
                    f'  <text x="{_fmt_coord(bx_left + bar_w / 2)}" y="{_fmt_coord(y1 - 5)}" text-anchor="middle" '
                    f'font-family="{_FONT_MONO}" font-size="8.5" fill="#94A3B8">n/a</text>'
                )
            if smc_val is not None:
                by = max(y0, min(y1, _linear_map(smc_val, 0.0, y_max, y1, y0)))
                bh = max(1.0, y1 - by)
                lines.append(
                    f'  <rect x="{_fmt_coord(bx_right)}" y="{_fmt_coord(by)}" width="{_fmt_coord(bar_w)}" height="{_fmt_coord(bh)}" '
                    f'rx="2" fill="{smc_col}"/>'
                )
                lines.append(
                    f'  <rect x="{_fmt_coord(bx_right)}" y="{_fmt_coord(by)}" width="{_fmt_coord(bar_w)}" height="{_fmt_coord(bh)}" '
                    f'rx="2" fill="url(#diagHatch)"/>'
                )
                star = "*" if entry["partial_smc"] else ""
                if entry["partial_smc"]:
                    any_partial = True
                lines.append(
                    f'  <text x="{_fmt_coord(bx_right + bar_w / 2)}" y="{_fmt_coord(by - 5)}" text-anchor="middle" '
                    f'font-family="{_FONT_MONO}" font-size="9" font-weight="600" fill="#334155">'
                    f"{_fmt_val(smc_val, 1)}{star}</text>"
                )
        else:
            gf = entry["window_gflops"]
            if gf is not None:
                by = max(y0, min(y1, _linear_map(gf, 0.0, y_max, y1, y0)))
                bh = max(1.0, y1 - by)
                lines.append(
                    f'  <rect x="{_fmt_coord(cx - bar_w * 0.65)}" y="{_fmt_coord(by)}" width="{_fmt_coord(bar_w * 1.3)}" '
                    f'height="{_fmt_coord(bh)}" rx="2" fill="{soc_col}"/>'
                )
                lines.append(
                    f'  <text x="{_fmt_coord(cx)}" y="{_fmt_coord(by - 5)}" text-anchor="middle" '
                    f'font-family="{_FONT_MONO}" font-size="9" font-weight="600" fill="{soc_col}">'
                    f"{_fmt_val(gf, 0)}</text>"
                )

        wk_name = label_pretty.get(entry["workload"], entry["workload"])
        lines.append(
            f'  <text x="{_fmt_coord(cx)}" y="{y1 + 16:.1f}" text-anchor="middle" '
            f'font-family="{_FONT_SANS}" font-size="10" font-weight="600" fill="#0F172A">'
            f"{_esc(wk_name)}</text>"
        )
        lines.append(
            f'  <text x="{_fmt_coord(cx)}" y="{y1 + 29:.1f}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="9" fill="#475569">{_esc(entry["shape"])}^3</text>'
        )
        if has_power and (entry["soc_w"] is not None or entry["smc_w"] is not None):
            sw = f"{_fmt_val(entry['soc_w'], 1)}W" if entry["soc_w"] is not None else "n/a"
            mw = f"{_fmt_val(entry['smc_w'], 1)}W" if entry["smc_w"] is not None else "n/a"
            lines.append(
                f'  <text x="{_fmt_coord(cx)}" y="{y1 + 42:.1f}" text-anchor="middle" '
                f'font-family="{_FONT_MONO}" font-size="8.2" fill="#64748B">{sw} / {mw}</text>'
            )

    lines.append(
        f'  <text x="24" y="{y0 + h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 24 {y0 + h / 2:.1f})" '
        f'font-family="{_FONT_SANS}" font-size="11" font-weight="600" fill="#334155">'
        f"{_esc(metric_label)}</text>"
    )

    # Legend & thermal summary footer
    leg_y = 472.0
    lines.append(
        f'  <rect x="84" y="{leg_y - 12:.1f}" width="{w:.1f}" height="52" rx="5" '
        f'fill="#F8FAFC" stroke="#E2E8F0"/>'
    )
    leg_items = [
        ("GPU SoC Package", _ENERGY_COLORS["soc_gpu"], False),
        ("GPU Whole-Machine SMC", _ENERGY_COLORS["smc_gpu"], True),
        ("CPU SoC Package", _ENERGY_COLORS["soc_cpu"], False),
        ("CPU Whole-Machine SMC", _ENERGY_COLORS["smc_cpu"], True),
    ]
    for idx, (lbl, col, hatched) in enumerate(leg_items):
        lx = 104.0 + idx * 214.0
        lines.append(f'  <rect x="{lx:.1f}" y="{leg_y - 3:.1f}" width="14" height="10" rx="1.5" fill="{col}"/>')
        if hatched:
            lines.append(
                f'  <rect x="{lx:.1f}" y="{leg_y - 3:.1f}" width="14" height="10" rx="1.5" fill="url(#diagHatch)"/>'
            )
        lines.append(
            f'  <text x="{lx + 20:.1f}" y="{leg_y + 5.5:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="10" fill="#1E293B">{_esc(lbl)}</text>'
        )

    thermal_pairs = [
        f"{e['workload']}@{e['shape']}: {e['thermal_before'] or 'n/a'}->{e['thermal_after'] or 'n/a'}"
        for e in entries[:4]
        if e.get("thermal_before") or e.get("thermal_after")
    ]
    footnote = "Thermal: " + ("; ".join(thermal_pairs) if thermal_pairs else "not sampled")
    if any_partial:
        footnote += " | * = confirmed SMC subset mean (partial system_mw==0 samples)"
    if any_incomplete_soc:
        footnote += " | SoC n/a = incomplete CPU rail"
    lines.append(
        f'  <text x="{width / 2:.1f}" y="{leg_y + 28:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_SANS}" font-size="9.2" fill="#64748B">{_esc(footnote)}</text>'
    )

    lines.append("</svg>\n")
    return "\n".join(lines)


PHASE5_VALID_SECTIONS: tuple[str, ...] = ("spectrum", "solver", "energy")


def _sanitize_slug(raw: object) -> str:
    """Sanitize a filename prefix to a safe single-component identifier."""
    if raw is None or isinstance(raw, bool):
        return "m5_pro"
    text = str(raw).strip()
    if not text:
        return "m5_pro"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.lstrip(".-_").rstrip(".")
    if not cleaned or not re.search(r"[A-Za-z0-9]", cleaned):
        return "m5_pro"
    return cleaned


def _has_ram_skip(preflight: object) -> bool:
    return (
        isinstance(preflight, dict)
        and preflight.get("status") == "skipped"
        and isinstance(preflight.get("reasons"), list)
        and bool(preflight["reasons"])
    )


def _spectrum_plot_complete(section: dict, quick: bool) -> bool:
    plan = spectrum_shape_plan(quick)
    shapes = section.get("shapes")
    if not isinstance(shapes, dict) or shapes.keys() != {str(n) for n in plan}:
        return False
    primary_n = next(iter(plan))
    for n, expected_s in plan.items():
        shape = shapes[str(n)]
        if not isinstance(shape, dict) or shape.get("shape") != [n] * 3:
            return False
        if shape.get("s_values") != list(expected_s):
            return False
        dists = shape.get("distributions")
        if n != primary_n and shape.get("status") == "skipped":
            if dists == {} and _has_ram_skip(shape.get("ram_preflight")):
                continue
            return False
        if shape.get("status") != "measured" or not isinstance(dists, dict) or dists.keys() != _DIST_STYLES.keys():
            return False
        expected_points = spectrum_point_count(n)
        for dist in dists.values():
            modes = dist.get("modes") if isinstance(dist, dict) else None
            if not isinstance(modes, dict) or modes.keys() != {"FAST", "ACCU"}:
                return False
            for mode, rows in modes.items():
                if not isinstance(rows, list) or len(rows) != len(expected_s):
                    return False
                seen_s: set[int] = set()
                for row in rows:
                    if not isinstance(row, dict):
                        return False
                    s = _safe_int(row.get("s"))
                    err = _safe_float(row.get("err_elem"))
                    if s is None or s in seen_s or err is None or err < 0:
                        return False
                    if _safe_int(row.get("point_count")) != expected_points:
                        return False
                    if mode == "FAST" and _pos_finite(row.get("tflops")) is None:
                        return False
                    seen_s.add(s)
                if seen_s != set(expected_s):
                    return False
    return True


def _solver_plot_complete(section: dict, quick: bool) -> bool:
    expected_sizes = set(QUICK_SOLVER_SIZES if quick else FULL_SOLVER_SIZES)
    size_sets = {}
    for field in ("sizes", "measured_sizes", "skipped_sizes"):
        values = section.get(field)
        if not isinstance(values, list) or any(_safe_int(n) not in expected_sizes for n in values):
            return False
        size_sets[field] = set(values)
        if len(size_sets[field]) != len(values):
            return False
    measured = size_sets["measured_sizes"]
    skipped = size_sets["skipped_sizes"]
    if not measured or measured & skipped or measured | skipped != expected_sizes or size_sets["sizes"] != expected_sizes:
        return False

    has_openblas = section.get("openblas_lapack_available")
    has_gpu_dsyrk = section.get("gpu_dsyrk_supported")
    if not isinstance(has_openblas, bool) or not isinstance(has_gpu_dsyrk, bool):
        return False
    preflights = section.get("ram_preflight")
    if not isinstance(preflights, dict):
        return False
    for n in expected_sizes:
        preflight = preflights.get(str(n))
        if n in skipped:
            if not _has_ram_skip(preflight):
                return False
        elif not isinstance(preflight, dict) or preflight.get("status") != "ready":
            return False

    size_keys = {str(n) for n in expected_sizes}
    for family, configs in solver_configs(has_openblas=has_openblas, has_gpu_dsyrk=has_gpu_dsyrk).items():
        groups = section.get(family)
        if not isinstance(groups, dict) or groups.keys() != size_keys:
            return False
        if any(groups[str(n)] != [] for n in skipped):
            return False
        for n in measured:
            rows = groups[str(n)]
            if not isinstance(rows, list) or len(rows) != len(configs):
                return False
            names = set()
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or row.get("status") != "measured"
                    or _safe_int(row.get("N")) != n
                    or not isinstance(row.get("name"), str)
                    or _pos_finite(row.get("gflops")) is None
                ):
                    return False
                names.add(row["name"])
            if names != configs.keys():
                return False
    return True


def _energy_workload_has_metric(wk: dict) -> bool:
    soc_incomplete = (
        wk.get("soc_package_status") == "incomplete_cpu_rail"
        or (
            isinstance(wk.get("power"), dict)
            and wk["power"].get("soc_package_status") == "incomplete_cpu_rail"
        )
    )
    has_soc = (not soc_incomplete) and (_pos_finite(wk.get("soc_package_gflops_per_w")) is not None)
    has_smc = (
        _pos_finite(wk.get("whole_machine_gflops_per_w")) is not None
        or _pos_finite(wk.get("whole_machine_confirmed_gflops_per_w")) is not None
    )
    has_gflops = _pos_finite(wk.get("window_gflops")) is not None
    return has_soc or has_smc or has_gflops


def _energy_plot_complete(section: dict, quick: bool) -> bool:
    expected_shapes = QUICK_ENERGY_SHAPES if quick else FULL_ENERGY_SHAPES
    shapes_map = section.get("shapes")
    if not isinstance(shapes_map, dict) or shapes_map.keys() != {str(n) for n in expected_shapes}:
        return False
    measured_shapes = 0
    for n in expected_shapes:
        shape_rec = shapes_map[str(n)]
        if not isinstance(shape_rec, dict):
            return False
        dims = shape_rec.get("shape")
        if not isinstance(dims, list) or [_safe_int(v) for v in dims] != [n, n, n]:
            return False
        status = shape_rec.get("status")
        if status == "skipped":
            if not _has_ram_skip(shape_rec.get("ram_preflight")) or shape_rec.get("workloads") != []:
                return False
            continue
        if status != "measured":
            return False
        workloads = shape_rec.get("workloads")
        if not isinstance(workloads, list):
            return False
        measured_names: set[str] = set()
        seen_names: set[str] = set()
        for wk in workloads:
            if not isinstance(wk, dict):
                return False
            name = wk.get("workload")
            if not isinstance(name, str) or not name or name in seen_names:
                return False
            seen_names.add(name)
            if wk.get("status") == "measured" and _energy_workload_has_metric(wk):
                measured_names.add(name)
        if not set(REQUIRED_ENERGY_WORKLOADS).issubset(measured_names):
            return False
        measured_shapes += 1
    return measured_shapes >= 1


def _phase5_section_has_measured_data(sec_name: str, sec_obj: object, quick: bool | None) -> bool:
    """Return True only when a Phase 5 section is actually measured and renderable."""
    if not isinstance(sec_obj, dict) or sec_obj.get("status") != "measured":
        return False
    if sec_name == "spectrum":
        return quick is not None and _spectrum_plot_complete(sec_obj, quick)
    if sec_name == "solver":
        return quick is not None and _solver_plot_complete(sec_obj, quick)
    if sec_name == "energy":
        return quick is not None and _energy_plot_complete(sec_obj, quick)
    return False


def phase5_artifact_suffix(result: object) -> str:
    """Return canonical artifact/figure suffix for a Phase 5 archive payload.

    Shared by both ``run_phase5`` and standalone ``plot_phase5`` so
    quick, partial-section, unmeasured/skipped, and malformed/incomplete archives
    never overwrite canonical full artifacts:

    - Full non-quick run (``protocol.quick is False`` and all 3 sections measured): ``""``
    - Full quick run (``protocol.quick is True`` and all 3 sections measured): ``"_quick"``
    - Partial / unmeasured non-quick run: ``"_partial_<sec1>[_<sec2>...]"`` (or ``"_partial"``)
    - Partial / unmeasured quick run: ``"_quick_partial_<sec1>[_<sec2>...]"`` (or ``"_quick_partial"``)
    """
    if not isinstance(result, dict):
        return "_partial"
    raw_proto = result.get("protocol")
    proto_is_dict = isinstance(raw_proto, dict)
    proto = raw_proto if proto_is_dict else {}
    raw_sections = result.get("sections")
    sec_dict = raw_sections if isinstance(raw_sections, dict) else {}

    raw_quick = proto.get("quick")
    is_quick = raw_quick is True
    quick_valid = proto_is_dict and isinstance(raw_quick, bool)

    raw_proto_secs = proto.get("sections")
    proto_secs_valid = (
        proto_is_dict
        and isinstance(raw_proto_secs, list)
        and len(raw_proto_secs) > 0
        and all(isinstance(s, str) and s in PHASE5_VALID_SECTIONS for s in raw_proto_secs)
        and len(set(raw_proto_secs)) == len(raw_proto_secs)
    )
    gates = result.get("gates")
    checks = gates.get("checks") if isinstance(gates, dict) else None
    checks = checks if isinstance(checks, dict) else {}
    present_secs = []
    for section in PHASE5_VALID_SECTIONS:
        numerical_gate = checks.get(f"{section}_numerics")
        if isinstance(numerical_gate, dict) and numerical_gate.get("status") == "failed":
            continue
        if _phase5_section_has_measured_data(section, sec_dict.get(section), is_quick if quick_valid else None):
            present_secs.append(section)

    if proto_secs_valid:
        proto_set = set(raw_proto_secs)
        ordered_proto = [s for s in PHASE5_VALID_SECTIONS if s in proto_set]
        effective_secs = [s for s in ordered_proto if s in present_secs]
        is_partial = (
            (not quick_valid)
            or len(ordered_proto) != len(PHASE5_VALID_SECTIONS)
            or len(effective_secs) != len(PHASE5_VALID_SECTIONS)
        )
        if effective_secs and len(effective_secs) < len(PHASE5_VALID_SECTIONS):
            tag_secs = effective_secs
        elif not effective_secs and len(ordered_proto) < len(PHASE5_VALID_SECTIONS):
            tag_secs = ordered_proto
        else:
            tag_secs = []
    else:
        is_partial = True
        tag_secs = present_secs if len(present_secs) < len(PHASE5_VALID_SECTIONS) else []

    parts: list[str] = []
    if is_quick:
        parts.append("quick")
    if is_partial:
        parts.append("partial")
        parts.extend(tag_secs)
    return ("_" + "_".join(parts)) if parts else ""


def default_phase5_figure_prefix(result: object) -> str:
    """Compute default SVG filename prefix from platform slug and quick/partial protocol."""
    raw_platform = result.get("platform") if isinstance(result, dict) else None
    base = _sanitize_slug(raw_platform)
    suffix = phase5_artifact_suffix(result)
    return _sanitize_slug(f"{base}{suffix}")


def plan_phase5_figures(
    result: dict,
    out_dir: Path,
    *,
    prefix: str | None = None,
) -> tuple[str, dict[str, tuple[Path, str]]]:
    """Render all three Phase 5 publication SVG charts and validate output targets."""
    if not isinstance(result, dict):
        result = {}
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_out = out_path.resolve()
    if prefix is not None and not isinstance(prefix, bool) and str(prefix).strip():
        slug = _sanitize_slug(prefix)
        platform = _sanitize_slug(result.get("platform"))
        if slug in (platform, f"{platform}_quick") and "_partial" in phase5_artifact_suffix(result):
            slug = default_phase5_figure_prefix(result)
    else:
        slug = default_phase5_figure_prefix(result)

    charts = {
        "pareto_spectrum": (f"{slug}_pareto_spectrum.svg", render_pareto_spectrum_svg(result)),
        "solver_scaling": (f"{slug}_solver_scaling.svg", render_solver_scaling_svg(result)),
        "energy_efficiency": (f"{slug}_energy_efficiency.svg", render_energy_efficiency_svg(result)),
    }
    planned: dict[str, tuple[Path, str]] = {}
    for key, (fname, svg_text) in charts.items():
        target = out_path / fname
        if target.resolve().parent != resolved_out:
            raise ValueError(f"Refusing to write SVG outside output directory: {target}")
        planned[key] = (target, svg_text)
    return slug, planned


def generate_phase5_figures(
    result: dict,
    out_dir: Path,
    *,
    prefix: str | None = None,
) -> dict[str, Path]:
    """Generate and atomically publish all three Phase 5 publication SVG charts."""
    out_path = Path(out_dir)
    slug, planned = plan_phase5_figures(result, out_path, prefix=prefix)
    write_file_bundle(
        list(planned.values()),
        lock_path=out_path / f".{slug}_figures.lock",
    )
    return {key: target for key, (target, _) in planned.items()}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to Phase 5 JSON acceptance archive")
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"), help="Directory for SVG figures")
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Filename prefix (partial data always uses a partial suffix for reserved platform prefixes)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    written = generate_phase5_figures(payload, args.out_dir, prefix=args.prefix)
    for key, path in written.items():
        print(f"[plot_phase5] wrote {key}: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
