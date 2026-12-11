"""Phase 1 accuracy spectrum across s=8..24, fast vs accu, and CRT variants."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from metal_ozaki.api import (
    compute_metrics,
    dgemm_mpfr,
    dgemm_ref,
    generate_cancel_pair,
    generate_matrix,
    lib,
)
from metal_ozaki._lib import (
    OZAKI_CRT_DF32,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_LIMB16,
    OZAKI_DIST_PHI,
    OZAKI_DIST_UNIFORM,
    OZAKI_ENCODE_U32_BITOPS,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
)
from py_oracle import fraction_matmul_f64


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


def _fmt_sci(val) -> str:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return "N/A"
    f = float(val)
    return f"{f:.2e}" if math.isfinite(f) else "N/A"


def run_spectrum(
    n: int = 64,
    s_list: list[int] | None = None,
    out_dir: Path | None = None,
    no_mpfr_policy: str = "fraction",
) -> dict:
    if s_list is None:
        s_list = [8, 10, 12, 14, 15, 16, 17, 18, 20, 22, 24]
    if out_dir is None:
        out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    cancel_label = "Zero product (K=1)" if n == 1 else "Strong cancel (~1e-12)"
    distributions = [
        ("uniform", "U[-1, 1)", lambda seed: (
            generate_matrix(n, n, OZAKI_DIST_UNIFORM, 0.0, seed),
            generate_matrix(n, n, OZAKI_DIST_UNIFORM, 0.0, seed + 1),
        )),
        ("phi_0.5", "phi=0.5 (HPL-like)", lambda seed: (
            generate_matrix(n, n, OZAKI_DIST_PHI, 0.5, seed),
            generate_matrix(n, n, OZAKI_DIST_PHI, 0.5, seed + 1),
        )),
        ("phi_1.0", "phi=1.0", lambda seed: (
            generate_matrix(n, n, OZAKI_DIST_PHI, 1.0, seed),
            generate_matrix(n, n, OZAKI_DIST_PHI, 1.0, seed + 1),
        )),
        ("phi_2.0", "phi=2.0", lambda seed: (
            generate_matrix(n, n, OZAKI_DIST_PHI, 2.0, seed),
            generate_matrix(n, n, OZAKI_DIST_PHI, 2.0, seed + 1),
        )),
        ("phi_4.0", "phi=4.0 (wide spread)", lambda seed: (
            generate_matrix(n, n, OZAKI_DIST_PHI, 4.0, seed),
            generate_matrix(n, n, OZAKI_DIST_PHI, 4.0, seed + 1),
        )),
        ("cancel_1e-12", cancel_label, lambda seed: generate_cancel_pair(n, n, n, 1e-12, seed)),
    ]

    crt_variants = [
        ("limb16", OZAKI_CRT_LIMB16),
        ("fixed_mod1_96", OZAKI_CRT_FIXED_MOD1_96),
        ("fixed_mod1_128", OZAKI_CRT_FIXED_MOD1_128),
        ("df32", OZAKI_CRT_DF32),
    ]
    scale_modes = [
        ("fast", OZAKI_SCALE_FAST),
        ("accu", OZAKI_SCALE_ACCU),
    ]

    has_mpfr = bool(lib().ozaki_has_mpfr())
    if not has_mpfr and no_mpfr_policy == "error":
        raise RuntimeError(
            "MPFR is not built into libmetal_ozaki_core.dylib; refusing to fall back to FP64 (A @ B). "
            "Rebuild with MPFR/GMP or specify --no-mpfr-policy fraction."
        )
    ground_truth_label = "MPFR (>=512-bit dynamic)" if has_mpfr else "Python Fraction (exact)"
    results: dict = {
        "n": n,
        "s_list": s_list,
        "has_mpfr": has_mpfr,
        "ground_truth": ground_truth_label,
        "distributions": {},
    }

    t0 = time.monotonic()
    for idx, (dist_key, dist_label, gen_fn) in enumerate(distributions):
        A, B = gen_fn(1000 + idx * 17)
        C_ref = dgemm_mpfr(A, B, prec_bits=512) if has_mpfr else fraction_matmul_f64(A, B)
        C_f64 = A @ B
        native_met = compute_metrics(A, B, C_f64, C_ref)

        dist_entry = {
            "label": dist_label,
            "native_fp64": native_met,
            "curves": {},
        }

        for scale_name, scale_code in scale_modes:
            for crt_name, crt_code in crt_variants:
                # Only evaluate df32/fixed_mod1 on fast+accu for key configs, or run all cleanly
                key = f"{scale_name}/{crt_name}"
                rows = []
                for s in s_list:
                    C_hat = dgemm_ref(
                        A, B, s=s,
                        scale_mode=scale_code,
                        crt_mode=crt_code,
                        enc_mode=OZAKI_ENCODE_U32_BITOPS,
                    )
                    m = compute_metrics(A, B, C_hat, C_ref)
                    rows.append({"s": s, **m})
                dist_entry["curves"][key] = rows

        results["distributions"][dist_key] = dist_entry

    results["elapsed_sec"] = round(time.monotonic() - t0, 3)

    sanitized = _sanitize_json(results)
    json_path = out_dir / "phase1_spectrum.json"
    md_path = out_dir / "phase1_spectrum.md"
    json_path.write_text(json.dumps(sanitized, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        "# Phase 1 Accuracy Spectrum (Pure C11 Core vs Arbitrary-Precision Truth)",
        "",
        f"- Matrix size: `{n} x {n} x {n}`",
        f"- Ground truth: `{ground_truth_label}`",
        f"- Elapsed: `{sanitized['elapsed_sec']} s`",
        "",
    ]

    for dist_key, dist_data in sanitized["distributions"].items():
        nat = dist_data["native_fp64"]
        lines.append(f"## {dist_data['label']} (`{dist_key}`)")
        lines.append("")
        lines.append(
            f"Native FP64 (`A @ B`) vs {ground_truth_label}: `err_elem = {_fmt_sci(nat['err_elem'])}`, "
            f"`err_norm = {_fmt_sci(nat['err_norm'])}`"
        )
        lines.append("")
        lines.append("| s | fast/limb16 | accu/limb16 | accu/mod1_96 | accu/mod1_128 | accu/df32 |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        c_fl16 = {r["s"]: r["err_elem"] for r in dist_data["curves"]["fast/limb16"]}
        c_al16 = {r["s"]: r["err_elem"] for r in dist_data["curves"]["accu/limb16"]}
        c_m96 = {r["s"]: r["err_elem"] for r in dist_data["curves"]["accu/fixed_mod1_96"]}
        c_m128 = {r["s"]: r["err_elem"] for r in dist_data["curves"]["accu/fixed_mod1_128"]}
        c_df32 = {r["s"]: r["err_elem"] for r in dist_data["curves"]["accu/df32"]}
        for s in s_list:
            lines.append(
                f"| {s} | {_fmt_sci(c_fl16[s])} | {_fmt_sci(c_al16[s])} | {_fmt_sci(c_m96[s])} | "
                f"{_fmt_sci(c_m128[s])} | {_fmt_sci(c_df32[s])} |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return sanitized


def main():
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    parser = argparse.ArgumentParser(description="Run Phase 1 Ozaki-II accuracy spectrum")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--no-mpfr-policy",
        choices=["fraction", "error"],
        default="fraction",
        help="Oracle policy when built without MPFR (default: exact Python Fraction; never FP64 self-comparison)",
    )
    args = parser.parse_args()
    res = run_spectrum(n=args.n, out_dir=args.out_dir, no_mpfr_policy=args.no_mpfr_policy)
    print(f"Wrote {args.out_dir / 'phase1_spectrum.md'} ({res['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
