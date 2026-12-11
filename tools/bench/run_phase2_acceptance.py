"""Run Phase 2 C acceptance suite and write JSON + Markdown acceptance report."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def _is_bool_like(value) -> bool:
    return isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ == "bool_"
    )


def _positive_finite_float(value) -> float | None:
    if _is_bool_like(value):
        return None
    if not isinstance(value, (int, float)):
        if type(value).__module__ == "numpy" and callable(getattr(value, "item", None)):
            try:
                value = value.item()
            except Exception:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
        else:
            return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) and numeric > 0.0 else None


def _sanitize_json(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if type(obj).__module__ == "numpy" and callable(getattr(obj, "item", None)):
        try:
            py_val = obj.item()
        except Exception:
            return obj
        if isinstance(py_val, float):
            return py_val if math.isfinite(py_val) else None
        return py_val
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _fmt_num(value, fmt: str) -> str:
    if _is_bool_like(value) or not isinstance(value, (int, float)):
        return "N/A"
    try:
        f = float(value)
    except (OverflowError, ValueError):
        return "N/A"
    return format(f, fmt) if math.isfinite(f) else "N/A"


def _fingerprint_mismatch_reason(expected: dict, recorded: dict) -> str | None:
    for key in ("cpu_brand", "mem_bytes", "macos_build", "clang_version"):
        ev = expected.get(key)
        rv = recorded.get(key)
        if _is_bool_like(ev) or _is_bool_like(rv) or not ev or ev != rv:
            return f"Phase 0 fingerprint differs at {key}"
    ev_sdk = expected.get("sdk_version")
    rv_sdk = recorded.get("sdk_version")
    if ev_sdk is not None or rv_sdk is not None:
        if _is_bool_like(ev_sdk) or _is_bool_like(rv_sdk) or not ev_sdk or ev_sdk != rv_sdk:
            return "Phase 0 fingerprint differs at sdk_version"
    raw_em = expected.get("metal")
    raw_rm = recorded.get("metal")
    if (raw_em is not None and not isinstance(raw_em, dict)) or (raw_rm is not None and not isinstance(raw_rm, dict)):
        return "Phase 0 fingerprint has malformed metal section"
    em = raw_em if isinstance(raw_em, dict) else {}
    rm = raw_rm if isinstance(raw_rm, dict) else {}
    ev_cores = em.get("gpu_core_count")
    rv_cores = rm.get("gpu_core_count")
    if ev_cores is not None or rv_cores is not None:
        if _is_bool_like(ev_cores) or _is_bool_like(rv_cores) or not ev_cores or ev_cores != rv_cores:
            return "Phase 0 GPU core count differs or is unavailable"
    ev_name = em.get("name")
    rv_name = rm.get("name")
    if ev_name is not None or rv_name is not None:
        if not ev_name or ev_name != rv_name:
            return "Phase 0 Metal device differs"
    return None


def phase0_comparison(data: dict, path: Path) -> dict:
    raw_gate = data.get("gate2_single_mod_4096") if isinstance(data, dict) else None
    base_gate = dict(raw_gate) if isinstance(raw_gate, dict) else {}
    gate = {**base_gate, "baseline_file": path.name,
            "passed": None, "ratio": None, "mod_u8_ratio": None, "phase0_peak_tops": None}
    if not path.is_file():
        return {**gate, "reason": "Phase 0 archive missing"}
    try:
        archive = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {**gate, "reason": f"Phase 0 archive invalid: {exc}"}
    if not isinstance(archive, dict):
        return {**gate, "reason": "Phase 0 archive is not a JSON object"}
    try:
        source = archive.get("fingerprint")
        current = data.get("fingerprint") if isinstance(data, dict) else None
        bench = archive.get("matmul2d")
        if not isinstance(source, dict) or not isinstance(current, dict) or not isinstance(bench, dict):
            return {**gate, "reason": "Phase 0 archive missing fingerprint or matmul2d object"}
        fp_err = _fingerprint_mismatch_reason(current, source)
        if fp_err:
            return {**gate, "reason": fp_err}
        for prov_key in ("section_provenance", "section_fingerprints"):
            if prov_key not in archive:
                continue
            prov_map = archive.get(prov_key)
            if not isinstance(prov_map, dict):
                return {**gate, "reason": f"Phase 0 archive malformed {prov_key}"}
            mm_prov = prov_map.get("matmul2d")
            if not isinstance(mm_prov, dict):
                return {**gate, "reason": f"Phase 0 archive missing matmul2d provenance in {prov_key}"}
            mm_fp = mm_prov.get("fingerprint") if "fingerprint" in mm_prov else mm_prov
            if not isinstance(mm_fp, dict):
                return {**gate, "reason": f"Phase 0 matmul2d provenance fingerprint invalid in {prov_key}"}
            err_src = _fingerprint_mismatch_reason(source, mm_fp)
            if err_src:
                return {**gate, "reason": f"Phase 0 matmul2d provenance disagrees with archive fingerprint ({err_src})"}
            err_cur = _fingerprint_mismatch_reason(current, mm_fp)
            if err_cur:
                return {**gate, "reason": f"Phase 0 matmul2d provenance differs from current host ({err_cur})"}
        if ("status" in bench and bench.get("status") != "ok") or bench.get("error"):
            return {**gate, "reason": "Phase 0 matmul2d section reported failure"}
        device = data.get("device") if isinstance(data, dict) else None
        if not device or bench.get("device") != device:
            return {**gate, "reason": "Phase 0 Metal device differs"}
        kernels = bench.get("kernels")
        if not isinstance(kernels, list):
            return {**gate, "reason": "Phase 0 archive missing kernels list"}
        peaks: list[tuple[float, str]] = []
        for kernel in kernels:
            if not isinstance(kernel, dict):
                continue
            kname = kernel.get("name")
            if not isinstance(kname, str) or not kname.startswith("int8_") or kernel.get("verified") is not True:
                continue
            sweeps = kernel.get("sweeps")
            if not isinstance(sweeps, list):
                continue
            for row in sweeps:
                if not isinstance(row, dict):
                    continue
                if ("status" in row and row.get("status") != "ok") or row.get("ok") is False or row.get("error"):
                    continue
                if (row.get("M"), row.get("N"), row.get("K")) != (4096, 4096, 4096):
                    continue
                tops = _positive_finite_float(row.get("tops"))
                if tops is not None:
                    peaks.append((tops, kname))
    except (KeyError, TypeError, ValueError) as exc:
        return {**gate, "reason": f"Malformed Phase 0 archive: {exc}"}
    if not peaks:
        return {**gate, "reason": "No verified 4096-cubed INT8 measurement"}
    peak, name = max(peaks)
    raw_tops = _positive_finite_float(gate.get("raw_tops"))
    mod_u8_tops = _positive_finite_float(gate.get("mod_u8_tops"))
    mod_u8_ratio = None
    if mod_u8_tops is not None:
        cand_mod = mod_u8_tops / peak
        if math.isfinite(cand_mod):
            mod_u8_ratio = cand_mod
    if raw_tops is None:
        return {**gate, "phase0_peak_tops": peak, "baseline_kernel": name,
                "ratio": None, "mod_u8_ratio": mod_u8_ratio, "passed": False,
                "reason": "Invalid or non-finite raw_tops measurement"}
    ratio = raw_tops / peak
    if not math.isfinite(ratio):
        return {**gate, "phase0_peak_tops": peak, "baseline_kernel": name,
                "ratio": None, "mod_u8_ratio": mod_u8_ratio, "passed": False,
                "reason": "Non-finite Gate 2 ratio"}
    return {**gate, "phase0_peak_tops": peak, "baseline_kernel": name,
            "ratio": ratio, "mod_u8_ratio": mod_u8_ratio, "passed": ratio >= 0.85}


def main():
    parser = argparse.ArgumentParser(description="Run Phase 2 Metal acceptance tests")
    parser.add_argument("--bin", type=Path, default=Path("build/test_ozaki_metal"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--phase0", type=Path, help="Same-device Phase 0 JSON archive")
    parser.add_argument(
        "--allow-missing-phase0",
        action="store_true",
        help="Exit 0 even when the required same-device Phase 0 baseline JSON is missing or mismatched",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    res = subprocess.run([str(args.bin), "--json"], env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise SystemExit(res.returncode)

    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        print(f"Failed to parse JSON output from {args.bin}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    fp = data.get("fingerprint", {})
    brand = str(fp.get("cpu_brand", "host")).lower()
    prefix = "m5" if "m5" in brand else ("m2" if "m2" in brand else "host")
    phase0 = args.phase0 or Path("results") / f"{prefix}_phase0_results.json"
    g2 = phase0_comparison(data, phase0)
    data["gate2_single_mod_4096"] = g2
    data["evaluated_gates_passed"] = data["evaluated_gates_passed"] and g2["passed"] is not False
    data["all_passed"] = bool(data["evaluated_gates_passed"] and data["truth_gates_evaluated"] and g2["passed"])

    json_path = args.out_dir / f"{prefix}_phase2_acceptance.json"
    md_path = args.out_dir / f"{prefix}_phase2_acceptance.md"
    json_path.write_text(json.dumps(_sanitize_json(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    tile = data["tile"]
    g1 = data["gate1_hand_calc"]
    g3b = data.get("gate3b_sparse_overlap", {})
    g4 = data["gate4_kblock_gpu"]
    g4b = data.get("gate4b_lowbit_long_k", {})
    g5 = data["gate5_elem_trace"]

    truth_backend = data.get("truth_backend", "mpfr" if data.get("has_mpfr", True) else "none")
    truth_eval = data.get("truth_gates_evaluated", truth_backend != "none")
    all_passed_str = (
        f"**`{data.get('all_passed')}`**"
        if truth_eval
        else "**`False`** (truth gates not evaluated; evaluated parity/HW gates passed: "
             f"`{data.get('evaluated_gates_passed', False)}`)"
    )
    truth_col_hdr = "err_elem vs MPFR" if truth_backend == "mpfr" else "err_elem vs Truth (not evaluated)"

    lines = [
        f"# Phase 2 Metal Closed-Loop Acceptance Report ({fp.get('cpu_brand', data.get('device'))})",
        "",
        f"- Device: `{data.get('device')}` | Active tile: `{tile['sm']}x{tile['sn']} ({tile['nsg']} sg)` "
        f"| `max_safe_k_block = {data.get('max_safe_k_block', 'N/A')}` | `int8_lowbit_exact_gt24 = {data.get('int8_lowbit_exact_gt24', 'N/A')}`",
        f"- Truth backend: `{truth_backend}` | All gates passed: {all_passed_str}",
        "",
        "## Environment Fingerprint",
        "```json",
        json.dumps(_sanitize_json(fp), indent=2, allow_nan=False),
        "```",
        "",
        "## Gate 1: Hand-Calculated Mod-11 `-9` & Missing-Modulus Guard",
        "",
        f"- `{{5,7,11}}` GPU raw mod-11 `int32`: `{g1['mod11_raw_gpu']}` (u8 `{g1['mod11_u8_gpu']}`), "
        f"HYBRID `{g1['out_hyb']}`, FULL_GPU `{g1['out_gpu']}`",
        f"- `{{5,7}}` missing-modulus wraparound on GPU: `{g1['missing_mod_out_gpu']}`",
        f"- Status: **`{'PASS' if g1['passed'] else 'FAIL'}`**",
        "",
        "## Gate 2: Single-Modulus `n=4096` Peak Gate (>= 85%)",
        "",
        f"- `raw int32` median: `{_fmt_num(g2.get('raw_ms'), '.3f')} ms` (**`{_fmt_num(g2.get('raw_tops'), '.3f')} TOPS`**)",
        f"- `mod_u8` epilogue median: `{_fmt_num(g2.get('mod_u8_ms'), '.3f')} ms` (`{_fmt_num(g2.get('mod_u8_tops'), '.3f')} TOPS`)",
        (f"- {g2['baseline_file']} / {g2.get('baseline_kernel', 'N/A')}: raw {_fmt_num(g2.get('ratio'), '.1%')}, "
         f"mod_u8 {_fmt_num(g2.get('mod_u8_ratio'), '.1%')} of {_fmt_num(g2.get('phase0_peak_tops'), '.3f')} TOPS. "
         f"Raw throughput gate **{'PASS' if g2['passed'] else 'FAIL'}**."
         + (f" ({g2['reason']})" if g2.get("reason") else "")
         if g2["passed"] is not None else f"- Not evaluated. {g2.get('reason', 'Phase 0 baseline unavailable')}."),
        "",
        "## Gate 3: Non-Multiple Shapes & Full-GPU End-to-End Parity (`0 ULP` vs Phase 1 C11)",
        "",
        f"| Case | Shape | s | `FULL_GPU` ULP vs C11 | `HYBRID_REF` ULP | `{truth_col_hdr}` | GPU Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["gate3_parity"]:
        err_val = r.get("err_elem_vs_mpfr")
        err_str = f"{err_val:.2e}" if err_val is not None else "N/A"
        lines.append(
            f"| `{r['label']}` | `{r['M']}x{r['N']}x{r['K']}` | {r['s']} | "
            f"{r['ulp_vs_c11']} | {r['hyb_ulp_vs_c11']:.0f} | {err_str} | {r['gpu_ms']:.3f} |"
        )
    if g3b:
        lines.extend([
            "",
            "## Gate 3b: Sparse-Overlap Fixed-Point CRT Counterexample",
            "",
            f"- `t=2^-50`, `s=14`, `ACCU` (exact `{g3b['t2m50_s14_exact']:.17e}`): "
            f"CPU `mod128={g3b['t2m50_cpu_mod128']:.17e}`, GPU `limb16={g3b['t2m50_gpu_limb16']:.17e}`, "
            f"GPU `mod128={g3b['t2m50_gpu_mod128']:.17e}`, GPU `mod96(fallback)={g3b['t2m50_gpu_mod96']:.17e}`",
            f"- `t=2^-35`, `s=10`, `ACCU` (exact `{g3b['t2m35_s10_exact']:.17e}`): "
            f"CPU `mod96={g3b['t2m35_cpu_mod96']:.17e}`, GPU `mod96(native)={g3b['t2m35_gpu_mod96']:.17e}`",
            f"- Status: **`{'PASS' if g3b.get('passed') else 'FAIL'}`**",
        ])
    lines.extend([
        "",
        "## Gate 4: GPU `K = 2^17 + 1 = 131073` K-Blocking Anti-Saturation Test",
        "",
        "| Modulus `m` | Observed `uint8` | Expected `uint8` |",
        "| ---: | ---: | ---: |",
    ])
    for c in g4["cases"]:
        lines.append(f"| {c['m']} | {c['observed']} | {c['expected']} |")
    lines.extend([
        "",
        f"- Status: **`{'PASS' if g4['passed'] else 'FAIL'}`**",
        "",
    ])
    if g4b.get("cases"):
        lines.extend([
            "## Gate 4b: Low-Bit >2^24 Guardrail & Long-K Bit-Exactness (`K=1025, 4096`)",
            "",
            "| Case | K | Exact[0] | Raw `int32[0]` | `mod_u8` Mismatches | Status |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ])
        for c in g4b["cases"]:
            lines.append(
                f"| `{c['case']}` | {c['K']} | {c['expected0']} | {c['raw0']} | "
                f"{c['mod_u8_mismatches']} | **`{'PASS' if c['passed'] else 'FAIL'}`** |"
            )
        lines.extend([
            "",
            f"- End-to-end `K=4096` `FULL_GPU` (`LIMB16`, `s=16`) ULP vs C11: `{g4b.get('dgemm_4096_ulp_vs_c11')}`",
            "",
        ])
    z_exact_str = "overflow (>int64)" if g5.get("Z_overflow") else str(g5["Z_exact_i64"])
    truth_val = g5.get("truth_f64", g5.get("mpfr_f64"))
    truth_line = (
        f"- MPFR 512-bit `f64`: `{truth_val:.17g}`"
        if (truth_backend == "mpfr" and truth_val is not None)
        else f"- Truth (`{truth_backend}`): `not evaluated (no MPFR)`"
    )
    lines.extend([
        "## Gate 5: Element Trace (`64x64x64`, `phi=0.5`, `s=16`, `FULL_GPU`)",
        "",
        f"- Element `({g5['i']}, {g5['j']})`: `mu_i = {g5['mu_i']}`, `nu_j = {g5['nu_j']}`, `Z_exact_i64 = {z_exact_str}`",
        f"- Layer 2 `f64`: `{g5['layer2_f64']:.17g}`",
        f"- GPU `FULL_GPU` `f64`: `{g5['gpu_f64']:.17g}`",
        truth_line,
        "- Per-modulus GPU `uint8` residues: `"
        + ", ".join(f"{r['m']}:{r['u8']}" for r in g5["residues_u8"])
        + "`",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    if g2["passed"] is False:
        if g2.get("ratio") is not None:
            print(f"Gate 2 failed: raw {g2['ratio']:.1%} < 85.0% of Phase 0 peak", file=sys.stderr)
        else:
            print(f"Gate 2 failed: {g2.get('reason', 'invalid throughput measurement')}", file=sys.stderr)
        raise SystemExit(1)
    if g2["passed"] is None and not args.allow_missing_phase0:
        print(
            f"Gate 2 could not be evaluated ({g2.get('reason', 'Phase 0 baseline unavailable')}): {phase0}",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    main()
