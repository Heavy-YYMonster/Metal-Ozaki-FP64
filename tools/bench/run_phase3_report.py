"""Render the Phase 3 checkpoint without mixing formal and diagnostic timing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from run_phase3_telemetry import POWER_DERIVATION_VERSION, summarize_power_window


def recompute_power_metrics(result: dict, *, archived_mactop_version: str | None = None) -> None:
    """Refresh derived power fields while preserving the run identity and raw or summarized samples."""
    sections = result["sections"]
    for cpu in sections["cpu"].values():
        for record in cpu.get("records", []):
            power = record.get("power")
            if power and power.get("samples"):
                record["power"] = summarize_power_window(power, archived_mactop_version=archived_mactop_version)
    sustained = sections.get("sustain", {})
    power = sustained.get("power")
    if power and power.get("samples"):
        sustained["power"] = summarize_power_window(
            power,
            window_gflops=sustained.get("gflops"),
            archived_mactop_version=archived_mactop_version,
        )
    existing_derivation = result.get("power_derivation")
    base = dict(existing_derivation) if isinstance(existing_derivation, dict) else {}
    base.update({
        "version": POWER_DERIVATION_VERSION,
        "basis": "same-window GFLOPS divided by mean whole-machine SMC watts",
    })
    result["power_derivation"] = base


def _positive_finite_float(value) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) and numeric > 0.0 else None


def _describe(samples: list[dict], field: str) -> dict | None:
    if not samples:
        return None
    values: list[float] = []
    for row in samples:
        if not isinstance(row, dict):
            return None
        val = _positive_finite_float(row.get(field))
        if val is None:
            return None
        values.append(val)
    p10, median, p90 = np.quantile(values, [0.10, 0.50, 0.90])
    p10_f, med_f, p90_f = float(p10), float(median), float(p90)
    if not (math.isfinite(p10_f) and math.isfinite(med_f) and math.isfinite(p90_f)):
        return None
    return {"p10_ms": p10_f, "median_ms": med_f, "p90_ms": p90_f, "sample_count": len(values)}


def _median(samples: list[dict], field: str) -> float | None:
    summary = _describe(samples, field)
    return summary["median_ms"] if summary else None


def _phase0_scaled_ms(phase0: dict, s: int) -> float | None:
    if not isinstance(phase0, dict) or phase0.get("status") != "measured":
        return None
    if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or s <= 0:
        return None
    median_ms = _positive_finite_float(phase0.get("median_ms"))
    if median_ms is None:
        return None
    scaled = float(s) * median_ms
    return scaled if math.isfinite(scaled) else None


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    end_seen = float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, end_seen))
        end_seen = max(end_seen, end)
    return total


def _stage_interval_stats(
    stages: dict,
    stage_names: set[str],
    *,
    gpu_only: bool = False,
) -> tuple[float | None, float | None]:
    """Return (union_ms, sum_ms) for the requested stage(s) from raw events or compact stage_summary."""
    if not isinstance(stages, dict):
        return None, None
    events = stages.get("events")
    if events:
        selected = [e for e in events if e.get("stage") in stage_names]
        if not selected or (gpu_only and any(e.get("source") != "gpu_command_buffer" for e in selected)):
            return None, None
        union_ms = _union_length([(e["start_ms"], e["end_ms"]) for e in selected])
        sum_ms = sum(e["end_ms"] - e["start_ms"] for e in selected)
        return union_ms, sum_ms

    summary = stages.get("stage_summary")
    if isinstance(summary, dict):
        entries = [summary[name] for name in stage_names if name in summary]
        if not entries or (gpu_only and any(not e.get("all_gpu") for e in entries)):
            return None, None
        if len(entries) == 1:
            return entries[0].get("union_ms"), entries[0].get("sum_ms")
        union_vals = [e["union_ms"] for e in entries if e.get("union_ms") is not None]
        sum_vals = [e["sum_ms"] for e in entries if e.get("sum_ms") is not None]
        if len(union_vals) != len(entries) or len(sum_vals) != len(entries):
            return None, None
        return sum(union_vals), sum(sum_vals)
    return None, None


def _portable_path(path: Path | str) -> str:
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


def _phase0_fp_mismatch(expected: dict, recorded: dict) -> str | None:
    for key in ("cpu_brand", "mem_bytes", "macos_build", "sdk_version", "clang_version"):
        ev = expected.get(key)
        rv = recorded.get(key)
        if isinstance(ev, (bool, np.bool_)) or isinstance(rv, (bool, np.bool_)) or not ev or ev != rv:
            return f"Phase 0 fingerprint differs at {key}"
    metal = expected.get("metal") if isinstance(expected.get("metal"), dict) else {}
    rec_metal = recorded.get("metal") if isinstance(recorded.get("metal"), dict) else {}
    ev_cores = metal.get("gpu_core_count")
    rv_cores = rec_metal.get("gpu_core_count")
    if (
        isinstance(ev_cores, (bool, np.bool_))
        or isinstance(rv_cores, (bool, np.bool_))
        or not ev_cores
        or ev_cores != rv_cores
    ):
        return "Phase 0 GPU core count differs or is unavailable"
    if rec_metal.get("name") is not None and rec_metal.get("name") != metal.get("name"):
        return "Phase 0 GPU identity differs or is unavailable"
    return None


def phase0_peak(path: Path, fingerprint: dict) -> dict:
    result = {"source_file": _portable_path(path), "status": "unavailable"}
    try:
        archive = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {**result, "reason": str(exc)}
    if not isinstance(archive, dict):
        return {**result, "reason": "Phase 0 archive is not a JSON object"}
    recorded = archive.get("fingerprint")
    if not isinstance(recorded, dict):
        recorded = {}
    fp_err = _phase0_fp_mismatch(fingerprint, recorded)
    if fp_err:
        return {**result, "reason": fp_err}
    for prov_key in ("section_provenance", "section_fingerprints"):
        if prov_key not in archive:
            continue
        prov_map = archive.get(prov_key)
        if not isinstance(prov_map, dict):
            return {**result, "reason": f"Phase 0 archive malformed {prov_key}"}
        mm_prov = prov_map.get("matmul2d")
        if not isinstance(mm_prov, dict):
            return {**result, "reason": f"Phase 0 archive missing matmul2d provenance in {prov_key}"}
        mm_fp = mm_prov.get("fingerprint") if "fingerprint" in mm_prov else mm_prov
        if not isinstance(mm_fp, dict):
            return {**result, "reason": f"Phase 0 matmul2d provenance fingerprint invalid in {prov_key}"}
        err_rec = _phase0_fp_mismatch(recorded, mm_fp)
        if err_rec:
            return {**result, "reason": f"Phase 0 matmul2d provenance disagrees with archive fingerprint ({err_rec})"}
        err_cur = _phase0_fp_mismatch(fingerprint, mm_fp)
        if err_cur:
            return {**result, "reason": f"Phase 0 matmul2d provenance differs from current host ({err_cur})"}
    metal = fingerprint.get("metal", {}) if isinstance(fingerprint.get("metal"), dict) else {}
    bench = archive.get("matmul2d")
    if not isinstance(bench, dict) or not bench.get("device") or bench["device"] != metal.get("name"):
        return {**result, "reason": "Phase 0 GPU identity differs or is unavailable"}
    if ("status" in bench and bench.get("status") != "ok") or bench.get("error"):
        return {**result, "reason": "Phase 0 matmul2d section reported failure"}
    candidates = []
    kernels = bench.get("kernels")
    if isinstance(kernels, list):
        for kernel in kernels:
            if not isinstance(kernel, dict):
                continue
            kname = kernel.get("name")
            if not isinstance(kname, str) or not kname.startswith("int8_") or kernel.get("verified") is not True:
                continue
            sweeps = kernel.get("sweeps")
            if not isinstance(sweeps, list):
                continue
            for sweep in sweeps:
                if not isinstance(sweep, dict):
                    continue
                if ("status" in sweep and sweep.get("status") != "ok") or sweep.get("ok") is False or sweep.get("error"):
                    continue
                if (sweep.get("M"), sweep.get("N"), sweep.get("K")) != (4096, 4096, 4096):
                    continue
                tops = _positive_finite_float(sweep.get("tops"))
                median_ms = _positive_finite_float(sweep.get("median_ms"))
                if tops is not None and median_ms is not None:
                    candidates.append((tops, kname, median_ms))
    if not candidates:
        return {**result, "reason": "No verified 4096-cubed INT8 Phase 0 result"}
    tops, kernel, median_ms = max(candidates)
    return {**result, "status": "measured", "tops": tops, "kernel": kernel, "median_ms": median_ms,
            "timing_domain": "Phase 0 encoder construction, submit, and completion wall time"}


def _fraction_failed(row: dict) -> bool:
    if row.get("same_scale_group_bits_match") is False:
        return True
    frac = row.get("fraction")
    if not isinstance(frac, dict):
        return False
    if frac.get("status") == "failed":
        return True
    mismatch = frac.get("mismatch_count")
    if mismatch is not None:
        if isinstance(mismatch, (bool, np.bool_)) or not isinstance(mismatch, (int, np.integer)):
            return True
        if int(mismatch) != 0:
            return True
    mismatches = frac.get("mismatches")
    if isinstance(mismatches, list) and len(mismatches) > 0:
        return True
    return False


def _fraction_passed(row: dict) -> bool:
    if _fraction_failed(row):
        return False
    frac = row.get("fraction")
    return isinstance(frac, dict) and frac.get("status") == "passed"


def _eligible_variant(row: dict) -> bool:
    return (row.get("status") == "measured" and row["options"]["scale_mode"] == 0
            and row["options"]["s"] == 14 and _fraction_passed(row)
            and row.get("same_scale_group_bits_match") is True and _median(row["samples"], "native_ms") is not None)


def select_best(shape: dict) -> dict | None:
    candidates = [r for r in shape.get("variants", {}).values() if _eligible_variant(r)]
    return min(candidates, key=lambda r: _median(r["samples"], "native_ms"), default=None)


def _replay_key(options: dict) -> str:
    return f"h{options['panel_rows']}_slots{options['slots']}_s{options['s']}_kb{options['k_block_size']}"


def _matched_replay(geometry: dict, replay: dict) -> bool:
    metadata = [replay.get("runs", {}).get(kind, {}).get("metadata", {}) for kind in ("raw", "mod_u8")]
    fields = ("effective_k_block", "k_block_count", "tile_m", "tile_n", "tile_simdgroups",
              "panel_rows", "panel_count", "slot_count")
    return len(metadata) == 2 and all(all(geometry.get(key) is not None and record.get(key) == geometry[key]
                                        for key in fields) for record in metadata)


def _power_protocol_reason(result: dict) -> list[str]:
    reasons = []
    fingerprint = result["fingerprint"]
    if "m5 pro" not in fingerprint.get("cpu_brand", "").lower():
        reasons.append("目标设备为 M5 Pro")
    if result["protocol"]["quick"] or result["protocol"]["batches"] < 2 or result["protocol"]["samples"] < 3:
        reasons.append("正式批次及样本数未满足")
    commands = result.get("commands")
    if not isinstance(commands, list) or not commands or any(
        not isinstance(c, dict) or c.get("power_source") != "AC Power" or c.get("low_power_mode") is not False
        for c in commands
    ):
        reasons.append("采样的接电或低功耗状态缺少正式证据")
    return reasons


def summarize_gates(result: dict) -> dict:
    timing = result["sections"]["timing"]
    phase0 = result.get("phase0", {})
    rows = [r for shape in timing.values() for r in shape.get("variants", {}).values()]
    numeric_failures = [r["options"]["name"] for r in rows if _fraction_failed(r)]
    verified = sum(_fraction_passed(r) for r in rows)
    numeric_status = "failed" if numeric_failures else "unavailable"
    if not numeric_failures and verified:
        numeric_status = "passed" if verified == len(rows) else "partial"
    output = {"numerics": {"status": numeric_status, "verified_variant_count": verified,
                           "expected_variant_count": len(rows), "failures": numeric_failures},
              "overhead": {"status": "unavailable"}, "mod_u8": {"status": "unavailable"},
              "crt": {"status": "unavailable"}, "steady_state": {"status": "unavailable"}}

    sustained = result["sections"].get("sustain", {})
    if sustained.get("status") == "measured":
        elapsed_s = _positive_finite_float(sustained.get("elapsed_seconds"))
        signed = elapsed_s is not None and elapsed_s >= 600.0
        if signed:
            signed = sustained.get("power_source_before") == sustained.get("power_source_after") == "AC Power"
        output["steady_state"] = {"status": "measured" if signed else "diagnostic",
                                  "elapsed_seconds": sustained.get("elapsed_seconds"),
                                  "variant": sustained["variant"]["name"]}

    main = timing.get("4096", {})
    variants = main.get("variants", {})
    if not variants:
        return output
    replay = main["matrix_replay"]
    reasons = _power_protocol_reason(result)
    best = select_best(main)
    if best:
        name = best["options"]["name"]
        s_best = int(best["options"]["s"])
        matching = replay.get(_replay_key(best["options"]), {})
        native = _median(best["samples"], "native_ms")
        phase0_scaled = _phase0_scaled_ms(phase0, s_best)
        overhead_vs_phase0 = (native / phase0_scaled - 1.0) if (native and phase0_scaled) else None
        raw = None
        if matching.get("status") == "measured" and _matched_replay(best.get("actual", {}), matching):
            raw = _median(matching["runs"]["raw"]["samples"], "gemm_gpu_ms")
        if raw:
            overhead = native / raw - 1.0
            gate_reasons = list(reasons)
            if output["steady_state"]["status"] != "measured" or sustained.get("variant") != best["options"]:
                gate_reasons.append("最快方案缺少同配置十分钟稳态")
            if overhead < 0:
                gate_reasons.append("原生调用比独立 raw 回放短，需核查分母语义及波动")
            overhead_gate = {
                "status": "diagnostic" if gate_reasons else ("passed" if overhead <= .15 else "failed"),
                "value": overhead,
                "overhead_vs_raw": overhead,
                "variant": name,
                "native_median_ms": native,
                "raw_gpu_median_ms": raw,
                "threshold": 0.15,
                "reasons": gate_reasons,
            }
            if phase0_scaled is not None and overhead_vs_phase0 is not None:
                overhead_gate.update({
                    "phase0_scaled_ms": phase0_scaled,
                    "overhead_vs_phase0": overhead_vs_phase0,
                    "raw_vs_phase0_tax": raw / phase0_scaled - 1.0,
                    "meets_phase0_15pct": overhead_vs_phase0 <= 0.15,
                })
            output["overhead"] = overhead_gate
        else:
            overhead_gate = {
                "status": "unavailable",
                "variant": name,
                "native_median_ms": native,
                "reasons": ["未取得匹配 tile、面板和 K 分块的 raw GPU 时间"],
            }
            if phase0_scaled is not None and overhead_vs_phase0 is not None:
                overhead_gate.update({
                    "phase0_scaled_ms": phase0_scaled,
                    "overhead_vs_phase0": overhead_vs_phase0,
                    "meets_phase0_15pct": overhead_vs_phase0 <= 0.15,
                })
            output["overhead"] = overhead_gate

        stages = best.get("profiling", {}).get("split_stage_replay", {})
        crt_union, crt_sum = _stage_interval_stats(stages, {"crt"}, gpu_only=True)
        gemm = _positive_finite_float(stages.get("gemm_gpu_ms"))
        if gemm is None:
            gemm_union, _ = _stage_interval_stats(stages, {"gemm_mod_u8", "gemm_raw"}, gpu_only=True)
            gemm = _positive_finite_float(gemm_union)
        if crt_union is not None and gemm is not None:
            crt_ratio = crt_union / gemm
            if math.isfinite(crt_ratio):
                crt_gate = {
                    "status": "diagnostic",
                    "variant": name,
                    "value": crt_ratio,
                    "threshold": .05,
                    "meets_local_target": crt_ratio <= .05,
                    "crt_gpu_ms": crt_union,
                    "crt_gpu_sum_ms": crt_sum,
                    "gemm_gpu_ms": gemm,
                }
                if phase0_scaled is not None:
                    crt_p0 = crt_union / phase0_scaled
                    if math.isfinite(crt_p0):
                        crt_gate["crt_vs_phase0"] = crt_p0
                output["crt"] = crt_gate

    one = replay.get("h0_slots1_s1_kb0", {})
    if one.get("status") == "measured":
        raw_run, mod_run = one["runs"]["raw"], one["runs"]["mod_u8"]
        if _matched_replay(raw_run.get("metadata", {}), one):
            raw = _median(raw_run["samples"], "gemm_gpu_ms")
            mod = _median(mod_run["samples"], "gemm_gpu_ms")
            if raw and mod:
                ratio = raw / mod
                mod_gate = {
                    "status": "diagnostic",
                    "value": ratio,
                    "ratio_vs_raw": ratio,
                    "threshold": .95,
                    "meets_local_target": ratio >= .95,
                    "modulus": 255,
                    "raw_gpu_ms": raw,
                    "mod_gpu_ms": mod,
                }
                phase0_single = _phase0_scaled_ms(phase0, 1)
                if phase0_single is not None:
                    ratio_phase0 = phase0_single / mod
                    mod_gate.update({
                        "phase0_single_ms": phase0_single,
                        "ratio_vs_phase0": ratio_phase0,
                        "meets_phase0_target": ratio_phase0 >= .95,
                    })
                output["mod_u8"] = mod_gate
    return output


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _pct(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _format_summary(summary: dict | None) -> str:
    if not summary:
        return "—"
    return (f"{summary['median_ms']:.3f} "
            f"[{summary['p10_ms']:.3f}, {summary['p90_ms']:.3f}] (n={summary['sample_count']})")


def _describe_str(samples: list[dict], field: str) -> str:
    return _format_summary(_describe(samples, field))


def _paired_deltas(variants: dict) -> list[str]:
    pairs = [("FULL 缩放切换", "full_cpu_scale", "full_gpu_scale"),
             ("FULL CRT 切换", "full_gpu_scale", "full_gpu_fixed128"),
             ("GPU 编码双槽", "panel256_serial_gpu", "panel256_double_gpu"),
             ("GPU 双槽缩放切换", "panel256_double_gpu", "panel256_double_gpu_scale")]
    for h in (64, 128, 256, 512, 1024):
        pairs += [(f"{h} 行 GPU 编码切板", "full_cpu_scale", f"panel{h}_serial_gpu"),
                  (f"{h} 行 A/B 编码切换", f"panel{h}_serial_gpu", f"panel{h}_serial_cpu"),
                  (f"{h} 行 CPU 编码双槽", f"panel{h}_serial_cpu", f"panel{h}_double_cpu")]
    lines = []
    for factor, left, right in pairs:
        before = _median(variants.get(left, {}).get("samples", []), "native_ms")
        after = _median(variants.get(right, {}).get("samples", []), "native_ms")
        if before and after:
            lines.append(f"| {factor} | `{left}` → `{right}` | {before:.3f} → {after:.3f} | {(after / before - 1):+.2%} |")
    return lines


def _pipeline_overlap(trace: dict) -> float | None:
    if not trace:
        return None
    if not trace.get("gpu_timeline_comparable"):
        return None
    events = trace.get("events")
    if not events:
        return trace.get("pipeline_overlap_ms")
    encodes = [e for e in events if e["stage"] == "encode_a" and e["source"] == "cpu_wall"]
    panels = [e for e in events if e["stage"] == "gpu_panel" and e["source"] == "gpu_command_buffer"]
    if not encodes or not panels:
        return None
    return _union_length([(max(a["start_ms"], g["start_ms"]), min(a["end_ms"], g["end_ms"]))
                          for a in encodes for g in panels if a["panel"] != g["panel"]])


def _power_sample_count(power: dict) -> int | None:
    if power.get("samples"):
        return len(power["samples"])
    if "sample_count" in power:
        return int(power["sample_count"])
    if "whole_machine_sample_count" in power:
        return int(power["whole_machine_sample_count"])
    return None


def _parse_replay_s(key: str, pair: dict) -> int | None:
    moduli = pair.get("moduli")
    if isinstance(moduli, list) and moduli:
        return len(moduli)
    for token in key.split("_"):
        if token.startswith("s") and token[1:].isdigit():
            return int(token[1:])
    return None


def render_report(result: dict) -> str:
    fingerprint = result["fingerprint"]
    sections = result["sections"]
    protocol = result["protocol"]
    phase0 = result["phase0"]
    lines = [f"# Metal Phase 3 验收 · {fingerprint.get('cpu_brand', '设备未识别')}", "",
             f"受测提交 `{result['source']['commit']}`。每个路径预热 {protocol['warmups']} 次，"
             f"正式批次 {protocol['batches']}，每批 {protocol['samples']} 个样本。"
             f"{'本次是小矩阵烟测。' if protocol['quick'] else ''}", "",
             "正式样本关闭分阶段 profiling，复用 context。编码后端同时用于 A、B，B 每次调用编码一次。"
             "Python 墙钟额外包含绑定和输出分配。分位数为 p10 和 p90，备选方案在偶数批次反序。", "",
             "## 验收状态", ""]
    gate_labels = {"numerics": "逐位数值对照", "overhead": "完整原生调用相对纯 GEMM 的 15% 目标",
                   "mod_u8": "单模数生产模乘相对纯矩阵单元的 95% 诊断目标",
                   "crt": "隔离 CRT/RNE 并集相对 GEMM 的 5% 诊断目标", "steady_state": "十分钟稳态"}
    for key, gate in result["gates"].items():
        if key == "overhead" and "value" in gate:
            metric = f"，相对匹配 K-blocked raw ({_ms(gate.get('raw_gpu_median_ms'))} ms) 为 {gate['value']:+.2%}"
            if "overhead_vs_phase0" in gate:
                metric += (f"；相对 Tier-1 Phase 0 纯矩阵单元 s×T_phase0 ({_ms(gate.get('phase0_scaled_ms'))} ms) "
                           f"为 {gate['overhead_vs_phase0']:+.2%}")
        elif key == "mod_u8" and "value" in gate:
            metric = f"，相对匹配 K-blocked raw ({_ms(gate.get('raw_gpu_ms'))} ms) 为 {gate['value']:.2%}"
            if "ratio_vs_phase0" in gate:
                metric += (f"；相对 Tier-1 Phase 0 单模峰值 ({_ms(gate.get('phase0_single_ms'))} ms) "
                           f"为 {gate['ratio_vs_phase0']:.2%}")
        elif key == "crt" and "value" in gate:
            metric = f"，并集占比 {gate['value']:.2%}（CRT 并集 {_ms(gate.get('crt_gpu_ms'))} ms / GEMM {_ms(gate.get('gemm_gpu_ms'))} ms）"
            if "crt_vs_phase0" in gate:
                metric += f"；相对 Phase 0 s×T_phase0 为 {gate['crt_vs_phase0']:.2%}"
        else:
            metric = f"，实测 {gate['value']:.2%}" if "value" in gate else ""
        count = f"，{gate['verified_variant_count']}/{gate['expected_variant_count']} 个路径" if key == "numerics" else ""
        variant = f"，`{gate['variant']}`" if "variant" in gate else ""
        details = ", ".join(gate.get("reasons", []))
        lines.append(f"- {gate_labels[key]}为 `{gate['status']}`{metric}{count}{variant}。{details}")

    lines += ["", "## 同机 Phase 0 基线", ""]
    if phase0.get("status") == "measured":
        t_p0 = float(phase0["median_ms"])
        lines.append(
            f"`{phase0['kernel']}` 在 `4096³` 的已验证 INT8 峰值为 {phase0['tops']:.3f} TOPS（单模中位 {t_p0:.3f} ms，"
            f"`14×T_phase0 = {14 * t_p0:.3f} ms`，`16×T_phase0 = {16 * t_p0:.3f} ms`）。"
            "Phase 0 为未分块纯矩阵单元 Tier-1 基线（含宿主命令编码与提交墙钟）；Phase 3 同时报告匹配 K-blocked `raw` 与 "
            "Tier-1 Phase 0 (`s×T_phase0`) 双分母，以显式隔离 M2 安全 K 分块税。"
        )
    else:
        lines.append(f"同机峰值缺测。{phase0.get('reason', '')}")

    lines += ["", "## 无 profiling 正式耗时", "",
              "| M×N×K | 模式 | s | 有效面板行 | CRT 实际枚举 | 原生 ms [p10,p90] | Python ms [p10,p90] | 等效 FP64 TFLOPS | 工作区 MiB（请求 / 保留） |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for shape in sections["timing"].values():
        for name, row in shape.get("variants", {}).items():
            meta = row.get("actual", {})
            workspace = " / ".join(_ms(meta[key] / 2**20) if key in meta else "—"
                                   for key in ("workspace_bytes", "workspace_reserved_bytes"))
            label_fmt = "×".join(map(str, shape["shape"]))
            median = _median(row["samples"], "native_ms")
            tflops = 2 * math.prod(shape["shape"]) / (median * 1e9) if median else None
            lines.append(f"| {label_fmt} | `{name}` | {row['options']['s']} | {meta.get('panel_rows', '—')} | "
                         f"{meta.get('actual_crt_mode', '—')} | {_describe_str(row['samples'], 'native_ms')} | "
                         f"{_describe_str(row['samples'], 'python_ms')} | {_ms(tflops)} | {workspace} |")

    lines += ["", "### 同形状、同输入 CPU BLAS", "",
              "CPU 墙钟包含预分配输出的 CBLAS 调用。OpenBLAS 使用记录中的实配线程数。", "",
              "| 形状 | 后端 | 线程配置 | 调用 ms [p10,p90] | 整机 SMC W | 整机 GFLOPS/W | CPU 轨非零样本 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for label, cpu in sections["cpu"].items():
        for row in cpu.get("records", []):
            threads = row.get("active_threads", row.get("veclib_maximum_threads", "—"))
            wall = _describe_str(row.get("samples", []), "wall_ms")
            power = row.get("power", {})
            p_count = _power_sample_count(power)
            rail_count = (f"{power['cpu_rail_nonzero_samples']}/{p_count}"
                          if "cpu_rail_nonzero_samples" in power and p_count is not None else "—")
            lines.append(f"| {label} | {row['backend']} | {threads} | {wall} | {_ms(power.get('mean_whole_machine_w'))} | "
                         f"{_ms(power.get('whole_machine_gflops_per_w'))} | {rail_count} |")
            if row["status"] != "measured":
                lines.append(f"\n`{label}` 的 {row['backend']} 缺测。{row.get('reason', '')}\n")

    lines += ["", "整机 GFLOPS/W 取同一测量窗的吞吐除以整机 SMC 功耗采样均值。"
              "mactop v2.1.6 的 `total_power` 在 `system_power` 余量为正时对应整机 SMC。"
              "CPU 轨非零样本为 0 时，CPU 分轨功耗缺测。原始分轨仍可在 JSON 中检查。"
              "powermetrics 的分轨数据用于诊断。"
              " [mactop v2.1.6 功耗字段定义](https://github.com/metaspartan/mactop/blob/v2.1.6/internal/app/metrics.go#L96-L119)"]

    main = sections["timing"].get("4096", {})
    if main:
        lines += ["", "## 4096³ 面板与阶段诊断", "",
                  "### 双分母开销对照（匹配 K-blocked `raw` vs Tier-1 Phase 0 `s×T_phase0`）", "",
                  "| 模式 | s | 原生中位 ms | 匹配 raw GPU ms | 相对匹配 raw 开销 | Phase 0 `s×T_phase0` ms | 相对 Phase 0 开销 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        main_replay = main.get("matrix_replay", {})
        for name, row in main.get("variants", {}).items():
            s_val = int(row["options"]["s"])
            native = _median(row.get("samples", []), "native_ms")
            matching = main_replay.get(_replay_key(row["options"]), {})
            raw_ms = (
                _median(matching["runs"]["raw"]["samples"], "gemm_gpu_ms")
                if matching.get("status") == "measured" and _matched_replay(row.get("actual", {}), matching)
                else None
            )
            p0_ms = _phase0_scaled_ms(phase0, s_val)
            ov_raw = (native / raw_ms - 1.0) if (native and raw_ms) else None
            ov_p0 = (native / p0_ms - 1.0) if (native and p0_ms) else None
            lines.append(
                f"| `{name}` | {s_val} | {_ms(native)} | {_ms(raw_ms)} | {_pct(ov_raw, signed=True)} | "
                f"{_ms(p0_ms)} | {_pct(ov_p0, signed=True)} |"
            )

        lines += ["", "raw 与生产 `mod_u8` 使用同一组有界预编码输入、tile 和安全 K 分块。GPU 时间取各 GEMM 命令缓冲的时间区间并集，跨槽同时运行的时间只计一次。"
                  "raw 将每个 K 块写入 INT32 scratch，`mod_u8` 写入并更新余数。两者的比值含输出表示和跨块累加差异；同时列出相对 Phase 0 `s×T_phase0` 的效率以体现 K 分块开销。"
                  "纯模乘回放的输入是预编码的 A、B。跨 DGEMM 调用复用 B 当前缺少端到端数据。", "",
                  "| 回放配置 | raw GPU ms | mod_u8 GPU ms | INT32 后约减 GPU ms | raw 提交墙钟 ms | mod_u8 提交墙钟 ms | mod_u8 相对 raw | mod_u8 相对 Phase 0 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key, pair in main_replay.items():
            raw_gpu = _median(pair["runs"].get("raw", {}).get("samples", []), "gemm_gpu_ms")
            mod_gpu = _median(pair["runs"].get("mod_u8", {}).get("samples", []), "gemm_gpu_ms")
            i32_gpu = _median(pair["runs"].get("mod_i32", {}).get("samples", []), "gemm_gpu_ms")
            raw_wall = _median(pair["runs"].get("raw", {}).get("samples", []), "gemm_wall_ms")
            mod_wall = _median(pair["runs"].get("mod_u8", {}).get("samples", []), "gemm_wall_ms")
            s_key = _parse_replay_s(key, pair)
            p0_scaled = _phase0_scaled_ms(phase0, s_key) if s_key else None
            eff_raw = (raw_gpu / mod_gpu) if (raw_gpu and mod_gpu) else None
            eff_p0 = (p0_scaled / mod_gpu) if (p0_scaled and mod_gpu) else None
            lines.append(
                f"| `{key}` | {_ms(raw_gpu)} | {_ms(mod_gpu)} | {_ms(i32_gpu)} | {_ms(raw_wall)} | "
                f"{_ms(mod_wall)} | {_pct(eff_raw)} | {_pct(eff_p0)} |"
            )

        lines += ["", "分阶段列来自分命令缓冲回放。`模乘 GPU ms` 与 `CRT/RNE GPU ms` 均按设备时间区间并集统计（避免多槽重叠重复计数）；"
                  "不同阶段可能同时占用 GPU，各列时长不可直接相加。重叠列来自保留生产布局的独立时间线，"
                  "统计不同面板的 CPU A 编码与 GPU 面板间隔在校准后的交集。"
                  "逻辑 B 读量按 M 方向 threadgroup tile 计算。实际 DRAM 流量和 SLC 命中需有对应计数器。", "",
                  "| 模式 | 输入/拷贝 ms | 缩放 ms | 编码 A / B ms | 模乘 GPU ms | CRT/RNE GPU 并集 ms | 输出 ms | 重叠 ms | B 逻辑读 GiB |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, row in main.get("variants", {}).items():
            profile = row.get("profiling", {})
            split = profile.get("split_stage_replay", {})
            in_copy, _ = _stage_interval_stats(split, {"validate", "input_copy"})
            scale_ms, _ = _stage_interval_stats(split, {"scale"})
            enc_a_ms, _ = _stage_interval_stats(split, {"encode_a"})
            enc_b_ms, _ = _stage_interval_stats(split, {"encode_b"})
            crt_union_ms, _ = _stage_interval_stats(split, {"crt"}, gpu_only=True)
            out_ms, _ = _stage_interval_stats(split, {"output"})
            overlap = _pipeline_overlap(profile.get("same_layout_timeline", {}))
            bytes_b = row.get("actual", {}).get("b_read_bytes_estimate")
            gms = split.get("gemm_gpu_ms", 0) or None
            lines.append(f"| `{name}` | {_ms(in_copy)} | {_ms(scale_ms)} | "
                         f"{_ms(enc_a_ms)} / {_ms(enc_b_ms)} | {_ms(gms)} | "
                         f"{_ms(crt_union_ms)} | {_ms(out_ms)} | {_ms(overlap)} | "
                         f"{_ms(bytes_b / 2**30 if bytes_b is not None else None)} |")
        lines += ["", "报告中的 GPU 时间取自对应命令缓冲的设备时间戳并集。硬件 stage sampling 能力见原始 JSON 的 "
                  "`stage_counters_available`。SLC 命中率和 DRAM 实际字节为缺测。", "",
                  "### 匹配对照的原生耗时变化", "",
                  "| 变化因素 | 路径 | 中位耗时 ms | 相对变化 |", "| --- | --- | ---: | ---: |",
                  *_paired_deltas(main["variants"])]

    lines += ["", "## 独立真值、内存与稳态", "",
              "每种可运行模式以固定坐标，对实际余数重构宽整数并对实际输出做 binary64 位型对照。"
              "相对原始 FP64 Fraction 真值另报正确舍入个数、最大 ULP 与按 |A||B| 归一化的误差。", "",
              "| 形状 | 模式 | 宽整数及量化结果 | 原始真值正确舍入 | 最大 ULP | 归一化最大误差 |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for label, shape in sections["timing"].items():
        for name, row in shape.get("variants", {}).items():
            truth = row.get("fraction", {})
            error = truth.get("max_normalized_abs_error")
            lines.append(f"| {label} | `{name}` | {truth.get('status', row['status'])} | "
                         f"{truth.get('original_correctly_rounded', '—')}/{truth.get('count', '—')} | "
                         f"{truth.get('max_original_ulp_distance', '—')} | {f'{error:.4e}' if error is not None else '—'} |")
    n8192 = sections["timing"].get("8192", {})
    check = n8192.get("memory_preflight")
    if check:
        lines += ["", f"- `8192³` 预检 `{check['status']}`，所列配置 `{check['variant']['name']}`，"
                  f"Metal 估算 {check['estimated_metal_bytes'] / 2**30:.2f} GiB，"
                  f"宿主估算 {check['estimated_host_bytes'] / 2**30:.2f} GiB，"
                  f"最大 Metal 单分配 {check['largest_metal_buffer_bytes'] / 2**30:.2f} GiB。"
                  f"系统换出页差值为 `{n8192.get('system_swapout_delta')}`。"]
        lines.extend(f"  - {reason}" for reason in check["reasons"])
    sustained = sections.get("sustain", {})
    if sustained.get("status") == "measured":
        power = sustained.get("power", {})
        call_count = len(sustained["samples"]) if sustained.get("samples") else sustained.get("sample_count", 0)
        sustained_gflops = _positive_finite_float(sustained.get("gflops"))
        gflops_str = f"{sustained_gflops:.2f}" if sustained_gflops is not None else "—"
        lines += ["", f"- `{sustained['variant']['name']}` 实跑 {sustained['elapsed_seconds']:.1f} 秒，"
                  f"完成 {call_count} 次调用，平均 {gflops_str} GFLOPS。"
                  f"热态 `{sustained.get('thermal_before')}` → `{sustained.get('thermal_after')}`。",
                  f"- 稳态功耗源 `{power.get('source')}`，状态 `{power.get('status')}`，"
                  f"整机 SMC 功耗采样均值 {_ms(power.get('mean_whole_machine_w'))} W，"
                  f"整机 {_ms(power.get('whole_machine_gflops_per_w'))} GFLOPS/W。"]
        p_count = _power_sample_count(power)
        if "cpu_rail_nonzero_samples" in power and p_count is not None:
            lines.append(f"  - CPU 轨非零样本 {power['cpu_rail_nonzero_samples']}/{p_count}。")
        if power.get("reason"):
            lines.append(f"  - 功耗采样说明 {power['reason']}。")
        if sustained.get("samples"):
            for minute in range(0, int(sustained["elapsed_seconds"] // 60) + 1):
                chunk = [s for s in sustained["samples"] if minute * 60 <= s["elapsed_s"] < (minute + 1) * 60]
                if chunk:
                    window = (f"{minute * 60} 秒后完成的最后一次调用" if minute * 60 >= sustained["target_seconds"]
                              else f"第 {minute + 1} 分钟")
                    lines.append(f"  - {window}原生耗时 {_describe_str(chunk, 'native_ms')} ms。")
        else:
            for item in sustained.get("minute_summaries", []):
                minute = int(item["minute"])
                window = (f"{minute * 60} 秒后完成的最后一次调用" if minute * 60 >= sustained["target_seconds"]
                          else f"第 {minute + 1} 分钟")
                lines.append(f"  - {window}原生耗时 {_format_summary(item.get('native_ms'))} ms。")
    lines += ["", "## 复现条件", "", "```json",
              json.dumps({"source": result["source"], "fingerprint": fingerprint, "power_mode": result.get("power_mode"),
                          "commands": result["commands"], "protocol": protocol,
                          "power_derivation": result.get("power_derivation")}, ensure_ascii=False, indent=2, allow_nan=False), "```", ""]
    return "\n".join(lines)
