"""Run the Metal Phase 3 acceptance matrix and checkpoint JSON and Markdown."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from metal_ozaki._lib import OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_LIMB16, OZAKI_SCALE_ACCU, OZAKI_SCALE_FAST
from metal_ozaki.metal import MetalContext
from py_oracle import STANDARD_MODULI
from run_phase0 import get_fingerprint
from run_phase3_reference import cpu_benchmarks, sample_coordinates, verify_samples
from run_phase3_telemetry import command_text, memory_preflight, memory_snapshot, power_window, write_atomic


SEED = 523610
PANEL_HEIGHTS = (64, 128, 256, 512, 1024)
SHAPES = {
    "2048": (2048, 2048, 2048), "4096": (4096, 4096, 4096),
    "skinny128": (4096, 4096, 128), "skinny256": (4096, 4096, 256),
    "skinny512": (4096, 4096, 512), "8192": (8192, 8192, 8192),
    "smoke": (65, 67, 1025),
}
SECTIONS = ("timing", "cpu", "sustain")


@dataclass(frozen=True)
class Variant:
    name: str
    s: int = 14
    scale_mode: int = OZAKI_SCALE_FAST
    crt_mode: int = OZAKI_CRT_LIMB16
    panel_rows: int = 0
    slots: int = 1
    scale_backend: str = "cpu"
    encode_backend: str = "gpu"
    k_block_size: int = 0

    def arguments(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "name"}


def variants_for(shape: str) -> list[Variant]:
    reference = Variant("full_cpu_scale", k_block_size=1024 if shape == "smoke" else 0)
    if shape == "8192":
        return [Variant("full_gpu_scale", scale_backend="gpu"), reference]
    if shape == "smoke":
        return [reference, Variant("panel32_serial", panel_rows=32, k_block_size=1024),
                Variant("panel32_double_cpu", panel_rows=32, slots=2, encode_backend="cpu", k_block_size=1024),
                Variant("full_cpu_accu", scale_mode=OZAKI_SCALE_ACCU, k_block_size=1024),
                Variant("full_gpu_accu", scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu", k_block_size=1024)]
    variants = [reference, Variant("full_gpu_scale", scale_backend="gpu"),
                Variant("full_gpu_fixed128", scale_backend="gpu", crt_mode=OZAKI_CRT_FIXED_MOD1_128)]
    if shape == "4096":
        for rows in PANEL_HEIGHTS:
            variants.extend([Variant(f"panel{rows}_serial_gpu", panel_rows=rows),
                             Variant(f"panel{rows}_serial_cpu", panel_rows=rows, encode_backend="cpu"),
                             Variant(f"panel{rows}_double_cpu", panel_rows=rows, slots=2, encode_backend="cpu")])
        variants += [Variant("panel256_double_gpu", panel_rows=256, slots=2),
                     Variant("panel256_double_gpu_scale", panel_rows=256, slots=2, scale_backend="gpu"),
                     Variant("full_cpu_s16", s=16), Variant("full_gpu_s16", s=16, scale_backend="gpu")]
    elif shape == "2048":
        variants += [Variant("full_cpu_accu", scale_mode=OZAKI_SCALE_ACCU),
                     Variant("full_gpu_accu", scale_mode=OZAKI_SCALE_ACCU, scale_backend="gpu"),
                     Variant("panel256_serial_cpu", panel_rows=256, encode_backend="cpu"),
                     Variant("panel256_double_cpu", panel_rows=256, slots=2, encode_backend="cpu")]
    else:
        variants += [Variant("panel256_serial_cpu", panel_rows=256, encode_backend="cpu"),
                     Variant("panel256_double_cpu", panel_rows=256, slots=2, encode_backend="cpu")]
    return variants


def make_inputs(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    m, n, k = shape
    rng = np.random.default_rng(SEED)
    a, b = rng.random((m, k)), rng.random((k, n))
    a *= 2
    b *= 2
    a -= 1
    b -= 1
    return a, b


def _positive_ms(value) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) and numeric > 0.0 else None


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    end_seen = float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, end_seen))
        end_seen = max(end_seen, end)
    return total


def _summarize_events(events: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for event in events:
        grouped.setdefault(event["stage"], []).append(event)
    summary: dict[str, dict] = {}
    for stage, items in grouped.items():
        durations = [float(e["end_ms"] - e["start_ms"]) for e in items]
        entry: dict = {
            "count": len(items),
            "all_gpu": all(e.get("source") == "gpu_command_buffer" for e in items),
            "sum_ms": float(sum(durations)),
            "union_ms": float(_union_length([(e["start_ms"], e["end_ms"]) for e in items])),
        }
        if len(durations) > 1:
            p10, median, p90 = np.quantile(durations, [0.10, 0.50, 0.90])
            entry.update(p10_ms=float(p10), median_ms=float(median), p90_ms=float(p90))
        summary[stage] = entry
    return summary


def _pipeline_overlap_from_events(stats: dict, events: list[dict]) -> float | None:
    if not stats.get("gpu_timeline_comparable"):
        return None
    encodes = [e for e in events if e.get("stage") == "encode_a" and e.get("source") == "cpu_wall"]
    panels = [e for e in events if e.get("stage") == "gpu_panel" and e.get("source") == "gpu_command_buffer"]
    if not encodes or not panels:
        return None
    return float(_union_length([(max(a["start_ms"], g["start_ms"]), min(a["end_ms"], g["end_ms"]))
                                for a in encodes for g in panels if a["panel"] != g["panel"]]))


def _compact_metadata(stats: dict) -> dict:
    clean = dict(stats)
    if not clean.get("events"):
        clean.pop("events", None)
    return clean


def _compact_profile_stats(stats: dict, *, include_raw_events: bool = False, is_timeline: bool = False) -> dict:
    events = list(stats.get("events", []))
    compact = dict(stats)
    compact["event_count"] = len(events)
    if is_timeline:
        compact["pipeline_overlap_ms"] = _pipeline_overlap_from_events(stats, events)
    else:
        compact["stage_summary"] = _summarize_events(events)
    if not include_raw_events:
        compact.pop("events", None)
    return compact


def _compact_fraction_record(record: dict) -> dict:
    item = dict(record)
    if item.get("residues_match"):
        item.pop("expected_residues", None)
    if item.get("integer_match"):
        item.pop("integer_from_device_residues", None)
    return item


def _record_matched(record: dict) -> bool:
    return bool(
        record.get("in_signed_crt_range")
        and record.get("residues_match")
        and record.get("integer_match")
        and record.get("quantized_bits_match")
    )


def _deduplicate_fraction(evidence: dict, shape_label: str, variant: Variant, audits: dict[str, dict]) -> dict:
    if "records" not in evidence:
        return evidence
    records = evidence["records"]
    audit_key = f"{shape_label}_s{variant.s}_scale{variant.scale_mode}"
    mismatches = [dict(rec) for rec in records if not _record_matched(rec)]
    if audit_key not in audits:
        audits[audit_key] = {
            "shape": shape_label,
            "s": variant.s,
            "scale_mode": variant.scale_mode,
            "count": len(records),
            "all_matched": not mismatches,
            "original_correctly_rounded": evidence.get("original_correctly_rounded"),
            "max_original_ulp_distance": evidence.get("max_original_ulp_distance"),
            "max_normalized_abs_error": evidence.get("max_normalized_abs_error"),
            "mod256_nonzero_count": sum(1 for r in records if r.get("residues") and r["residues"][0] != 0),
            "records": [_compact_fraction_record(rec) for rec in records],
        }
    compact = {k: v for k, v in evidence.items() if k != "records"}
    compact["audit_ref"] = audit_key
    compact["mismatch_count"] = len(mismatches)
    if mismatches:
        compact["mismatches"] = mismatches
    return compact


def _unprofiled(ctx: MetalContext, a: np.ndarray, b: np.ndarray, variant: Variant) -> tuple[dict, dict]:
    start = perf_counter_ns()
    output, stats = ctx.dgemm_phase3(a, b, profile=False, **variant.arguments())
    sample = {"native_ms": _positive_ms(stats.get("native_total_ms")),
              "python_ms": (perf_counter_ns() - start) / 1e6}
    del output
    return sample, _compact_metadata(stats)


def _validate_variant(ctx: MetalContext, a: np.ndarray, b: np.ndarray, variant: Variant, cache: dict) -> tuple[dict, str]:
    points = sample_coordinates(a.shape[0], b.shape[1], SEED)
    output, stats = ctx.dgemm_phase3(a, b, points=points, profile=False, **variant.arguments())
    if "samples" not in stats:
        return {"status": "unavailable", "reason": "Device point samples unavailable"}, ""
    result = verify_samples(a, b, output, points, STANDARD_MODULI[:variant.s], stats["samples"], cache)
    return result, hashlib.sha256(memoryview(output).cast("B")).hexdigest()


def _profile_variant(
    ctx: MetalContext,
    a: np.ndarray,
    b: np.ndarray,
    variant: Variant,
    *,
    include_raw_events: bool = False,
    raw_trace_sink: dict | None = None,
) -> dict:
    record = {}
    for name, kind in (("split_stage_replay", "stages"), ("same_layout_timeline", "fused")):
        try:
            output, stats = ctx.dgemm_phase3(a, b, profile=kind, **variant.arguments())
            del output
            if raw_trace_sink is not None:
                raw_trace_sink.setdefault(variant.name, {})[name] = stats.get("events", [])
            record[name] = _compact_profile_stats(
                stats,
                include_raw_events=include_raw_events,
                is_timeline=(kind == "fused"),
            )
        except RuntimeError as exc:
            record[name] = {"status": "unavailable", "reason": str(exc)}
    return record


def _matrix_replay(ctx: MetalContext, shape: tuple[int, int, int], s: int, variants: list[Variant],
                   options: argparse.Namespace, *, compare_separate_mod: bool = False) -> dict:
    m, n, k = shape
    rng = np.random.default_rng(SEED)
    # Both paths get the same bounded, pre-encoded matrices and the same K partition.
    a_mod = rng.integers(-90, 91, size=(s, m, k), dtype=np.int8)
    b_mod = rng.integers(-90, 91, size=(s, n, k), dtype=np.int8)
    moduli = STANDARD_MODULI[:s] if s > 1 else (255,)
    records = {}
    for h, slots, kb in dict.fromkeys((v.panel_rows, v.slots, v.k_block_size) for v in variants):
        key = f"h{h}_slots{slots}_s{s}_kb{kb}"
        kinds = ("raw", "mod_u8", "mod_i32") if compare_separate_mod and h == 0 else ("raw", "mod_u8")
        runs = {kind: {"samples": []} for kind in kinds}
        records[key] = {"moduli": list(moduli), "runs": runs, "status": "measured"}
        args = {"panel_rows": h, "slots": slots, "k_block_size": kb, "profile": False}
        try:
            for kind in runs:
                for _ in range(options.warmups):
                    ctx.phase3_baseline(a_mod, b_mod, moduli, kind=kind, **args)
            for batch in range(options.batches):
                order = kinds if batch % 2 == 0 else reversed(kinds)
                for kind in order:
                    for _ in range(min(options.samples, 2)):
                        _, stats = ctx.phase3_baseline(a_mod, b_mod, moduli, kind=kind, **args)
                        runs[kind]["metadata"] = _compact_metadata(stats)
                        runs[kind]["samples"].append({"batch": batch, **{
                            name: _positive_ms(stats.get(name))
                            for name in ("gemm_gpu_ms", "gemm_gpu_sum_ms", "gemm_wall_ms", "native_total_ms")
                        }})
        except RuntimeError as exc:
            records[key].update(status="unavailable", reason=str(exc))
    return records


def memory_for_8192(ctx: MetalContext, shape: tuple[int, int, int], fingerprint: dict, v: Variant) -> dict:
    """Estimate peak Metal and host buffers, matching ozaki_metal.mm and ozaki_metal_scaling.mm."""
    m, n, k = shape
    sm, sn, _ = ctx.active_tile
    h = min(m, v.panel_rows) if v.panel_rows else m
    m_pad = -m % sm + m
    h_pad, n_pad, k_pad = (-h % sm + h, -n % sn + n, -k % 32 + k)
    a, b, c = 8 * m * k, 8 * n * k, 8 * m * n
    gpu_scale = v.scale_backend == "gpu"
    gpu_encode = v.encode_backend == "gpu"

    metal: dict[str, int] = {
        "mod_b": v.s * n_pad * k_pad,
        "row_shifts": 4 * m,
        "column_shifts": 4 * n,
    }
    if gpu_encode or gpu_scale:
        metal["fp64_b"] = b
    if gpu_scale:
        # ozaki_metal.mm allocates full-matrix buf_scale_A even when panel_rows > 0,
        # and ozaki_metal_scaling.mm allocates FAST scan or ACCU coarse/partial/bound buffers.
        metal["buf_scale_A"] = a
        if v.scale_mode == OZAKI_SCALE_ACCU:
            metal.update({
                "scale_a_scan": 4 * m,
                "scale_b_scan": 4 * n,
                "scale_a_coarse": m_pad * k_pad,
                "scale_b_coarse": n_pad * k_pad,
                "scale_partial": 4 * m * n,
                "scale_bound": 8 * m * n,
            })
        else:
            metal.update({
                "scale_a_scan": 8 * m,
                "scale_b_scan": 8 * n,
            })

    for slot in range(v.slots):
        slot_buffers = {
            f"fp64_c_{slot}": 8 * h * n,
            f"mod_a_{slot}": v.s * h_pad * k_pad,
            f"mod_c_{slot}": v.s * h * n,
            f"parameters_{slot}": 65_536,
        }
        if gpu_encode and not gpu_scale:
            slot_buffers[f"fp64_a_{slot}"] = 8 * h * k
        metal.update(slot_buffers)

    host = {"numpy_a": a, "numpy_b": b, "numpy_c": c, "runtime_headroom": 512 * 2**20}
    limits = ctx.memory_limits
    fingerprint = {**fingerprint, "metal": {**fingerprint.get("metal", {}),
                   "recommended_max_working_set_bytes": limits["recommended_working_set_bytes"]}}
    return {"variant": asdict(v), **memory_preflight(fingerprint, limits["max_buffer_length_bytes"], metal_buffers=metal,
                                                    host_buffers=host, snapshot=memory_snapshot())}


def run_shape(
    label: str,
    options: argparse.Namespace,
    fingerprint: dict,
    *,
    raw_trace_sink: dict | None = None,
) -> dict:
    shape = SHAPES[label]
    variants = variants_for(label)
    result = {"shape": list(shape), "status": "measured", "variants": {}, "fraction_audits": {}, "matrix_replay": {}}
    measured = result["variants"]
    with MetalContext() as ctx:
        if label == "8192":
            candidates = [*variants, *(Variant(f"panel{h}_double_gpu", panel_rows=h, slots=2) for h in (1024, 512, 256))]
            snapshots = [memory_for_8192(ctx, shape, fingerprint, v) for v in candidates]
            result["memory_attempts"] = snapshots
            selected = next(((v, p) for v, p in zip(candidates, snapshots, strict=True) if p["status"] == "ready"), None)
            if not selected:
                result["status"] = "skipped"
                result["memory_preflight"] = snapshots[-1]
                return result
            variant, result["memory_preflight"] = selected
            variants = [variant]
        a, b = make_inputs(shape)
        for v in variants:
            measured[v.name] = {"options": asdict(v), "status": "measured", "samples": []}
            try:
                for _ in range(options.warmups):
                    _unprofiled(ctx, a, b, v)
            except RuntimeError as exc:
                measured[v.name].update(status="unavailable", reason=str(exc))

        for batch in range(options.batches):
            order = variants if batch % 2 == 0 else reversed(variants)
            for v in order:
                row = measured[v.name]
                if row["status"] != "measured":
                    continue
                try:
                    for _ in range(options.samples):
                        sample, metadata = _unprofiled(ctx, a, b, v)
                        row["samples"].append({"batch": batch, **sample})
                        row["actual"] = metadata
                except RuntimeError as exc:
                    row.update(status="unavailable", reason=str(exc))

        hashes: dict[tuple[int, int], str] = {}
        cache = {}
        audits = result["fraction_audits"]
        shape_trace_sink = raw_trace_sink.setdefault(label, {}) if raw_trace_sink is not None else None
        for v in variants:
            row = measured[v.name]
            if row["status"] != "measured":
                continue
            try:
                evidence, digest = _validate_variant(ctx, a, b, v, cache)
                row["fraction"] = _deduplicate_fraction(evidence, label, v, audits)
                group = (v.s, v.scale_mode)
                if digest:
                    row["c_sha256"] = digest
                    if not v.panel_rows and v.scale_backend == "cpu" and v.encode_backend == "gpu" and v.crt_mode == OZAKI_CRT_LIMB16:
                        hashes[group] = digest
                    if group in hashes:
                        row["same_scale_group_bits_match"] = digest == hashes[group]
            except RuntimeError as exc:
                row["fraction"] = {"status": "unavailable", "reason": str(exc)}
            if label != "8192" and (label in ("smoke", "4096") or v.name in ("full_cpu_scale", "panel256_double_cpu")):
                row["profiling"] = _profile_variant(
                    ctx, a, b, v,
                    include_raw_events=getattr(options, "include_raw_events", False),
                    raw_trace_sink=shape_trace_sink,
                )

        complete = sum(row["status"] == "measured" and len(row["samples"]) == options.batches * options.samples
                       and all(sample["native_ms"] is not None for sample in row["samples"])
                       and row.get("fraction", {}).get("status") in ("passed", "failed") for row in measured.values())
        if complete != len(variants):
            result["status"] = "partial" if complete else "unavailable"

        if label == "8192":
            result["memory_after"] = memory_snapshot()
            before = result["memory_preflight"]["snapshot"]["vm_stat"].get("swapouts")
            after = result["memory_after"]["vm_stat"].get("swapouts")
            result["system_swapout_delta"] = after - before if before is not None and after is not None else None
            return result

        del a, b

    # A separate context keeps the replay's INT32 scratch away from production workspace estimates.
    with MetalContext() as replay:
        for s in dict.fromkeys(v.s for v in variants):
            selected = [v for v in variants if v.s == s and measured[v.name]["status"] == "measured"]
            if selected:
                result["matrix_replay"].update(_matrix_replay(replay, shape, s, selected, options,
                                                              compare_separate_mod=label in ("smoke", "4096") and s == 14))
        if label == "4096":
            result["matrix_replay"].update(_matrix_replay(replay, shape, 1, variants[:1], options))
    if result["status"] == "measured" and any(r["status"] != "measured" for r in result["matrix_replay"].values()):
        result["status"] = "partial"
    return result


def run_sustained(options: argparse.Namespace, variant: Variant, shape: tuple[int, int, int]) -> dict:
    if not options.sustain_seconds or options.sustain_seconds <= 0:
        return {"status": "skipped", "reason": "Sustained run disabled"}
    print(f"Sustained {shape}, {variant.name}, target {options.sustain_seconds}s", flush=True)
    with MetalContext() as ctx:
        a, b = make_inputs(shape)
        for _ in range(options.warmups):
            _unprofiled(ctx, a, b, variant)
        samples = []
        metadata: dict = {}
        memory_before = memory_snapshot()
        before = get_fingerprint(options.build_dir, os.environ.copy()).get("metal", {})
        with power_window(not options.no_power) as power:
            start = perf_counter_ns()
            deadline = start + int(options.sustain_seconds * 1e9)
            progress = 60
            while not samples or perf_counter_ns() < deadline:
                sample, metadata = _unprofiled(ctx, a, b, variant)
                elapsed = (perf_counter_ns() - start) / 1e9
                samples.append({"elapsed_s": elapsed, **sample})
                if elapsed >= progress:
                    print(f"  {elapsed:.0f}s elapsed, {len(samples)} calls", flush=True)
                    progress += 60
            elapsed = (perf_counter_ns() - start) / 1e9
    after = get_fingerprint(options.build_dir, os.environ.copy()).get("metal", {})
    m, n, k = shape
    raw_gflops = (len(samples) * 2 * m * n * k / (elapsed * 1e9)) if elapsed > 0.0 else None
    gflops = raw_gflops if (raw_gflops is not None and math.isfinite(raw_gflops)) else None
    return {"status": "measured", "shape": list(shape), "variant": asdict(variant),
            "actual": metadata, "target_seconds": options.sustain_seconds, "elapsed_seconds": elapsed,
            "thermal_before": before.get("thermal_state"), "thermal_after": after.get("thermal_state"),
            "power_source_before": before.get("power_source"), "power_source_after": after.get("power_source"),
            "system_memory_before": memory_before, "system_memory_after": memory_snapshot(),
            "samples": samples, "gflops": gflops, "power": power}


def _portable_path(path: Path) -> str:
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return str(path.resolve().relative_to(repo_root))
    except Exception:
        pass
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return path.name if not {"Users", "home"}.isdisjoint(path.parts[1:-1]) else str(path)


def _hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--phase0", type=Path, help="Phase 0 JSON archive for the same host and build environment")
    parser.add_argument("--quick", action="store_true", help="Run a small, multi-panel smoke case")
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, help="Select independent shape checkpoints")
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=SECTIONS)
    parser.add_argument("--sustain-only", action="store_true", help="Write only the sustained-run checkpoint")
    parser.add_argument("--sustain-seconds", type=float)
    parser.add_argument("--sustain-variant", help="A named 4096-cubed variant; default selects the fastest verified path")
    parser.add_argument("--batches", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse completed sections for this exact build and protocol")
    parser.add_argument("--no-power", action="store_true", help="Skip mactop and powermetrics sampling")
    parser.add_argument("--include-raw-events", action="store_true",
                        help="Inline raw profiling event lists into the summary JSON instead of stage summaries only")
    parser.add_argument("--raw-events-out", type=Path, default=None,
                        help="Write raw profiling event traces to a separate JSON file")
    args = parser.parse_args()
    args.batches = args.batches if args.batches is not None else (1 if args.quick else 2)
    args.samples = args.samples if args.samples is not None else (1 if args.quick else 3)
    args.shapes = args.shapes or (["smoke"] if args.quick else [x for x in SHAPES if x != "smoke"])
    args.sustain_seconds = args.sustain_seconds if args.sustain_seconds is not None else (0 if args.quick else 600)
    if args.sustain_only:
        args.sections = ["sustain"]
    candidates = {v.name: v for v in variants_for("smoke" if args.quick else "4096")}
    if args.sustain_variant is not None and args.sustain_variant not in candidates:
        parser.error(f"Unknown sustained variant {args.sustain_variant!r}; choose from {', '.join(candidates)}")
    if args.batches < 1 or args.samples < 1 or args.warmups < 0:
        parser.error("Batches and samples must be positive; warmups must be nonnegative")
    if not np.isfinite(args.sustain_seconds) or (args.sustain_seconds != 0 and args.sustain_seconds < 1):
        parser.error("Sustained seconds must be zero or at least one second")
    if args.sustain_only and args.sustain_seconds and not args.sustain_variant and not args.resume:
        parser.error("For an early sustained-only run supply --sustain-variant, or use --resume with completed timing")
    return args


def _checkpoint(out_path: Path, result: dict) -> None:
    from run_phase3_report import recompute_power_metrics, render_report, summarize_gates

    recompute_power_metrics(result)
    result["gates"] = summarize_gates(result)
    write_atomic(out_path, json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_atomic(out_path.with_suffix(".md"), render_report(result))


def main() -> int:
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    options = _options()
    options.build_dir = options.build_dir.resolve()
    os.environ["OZAKI_BUILD_DIR"] = str(options.build_dir)
    fp = get_fingerprint(options.build_dir, os.environ.copy())
    chip = str(fp.get("cpu_brand", fp.get("machdep.cpu.brand_string", "host"))).lower()
    prefix = "m5" if "m5" in chip else ("m2" if "m2" in chip else "host")
    path = options.out_dir / f"{prefix}_phase3_acceptance{'_quick' if options.quick else ''}.json"
    options.out_dir.mkdir(parents=True, exist_ok=True)
    shader_override = os.environ.get("OZAKI_SHADER_DIR")
    shader_candidates = [Path(shader_override)] if shader_override else []
    shader_candidates += [Path("csrc/metal/shaders"), Path(__file__).resolve().parents[2] / "csrc/metal/shaders"]
    shader_dir = next((p for p in shader_candidates if (p / "ozaki_gemm_mpp.metal").is_file()), shader_candidates[-1])
    shader_sources = [*sorted(shader_dir.glob("*.metal")), shader_dir.parent / "ozaki_metal_shared.h"]
    source = {"commit": command_text(["git", "rev-parse", "HEAD"]),
              "tracked_changes": command_text(["git", "status", "--short", "--untracked-files=no"]),
              "metal_library_sha256": _hash_file(options.build_dir / "libmetal_ozaki.dylib"),
              "shader_directory": _portable_path(shader_dir),
              "shaders_sha256": {p.name: _hash_file(p) for p in shader_sources if p.is_file()}}
    protocol = {"quick": options.quick, "batches": options.batches, "samples": options.samples,
                "warmups": options.warmups, "seed": SEED, "distribution": "NumPy PCG64 uniform [-1,1)",
                "sustain_seconds": options.sustain_seconds, "sustain_variant": options.sustain_variant or "auto",
                "power": not options.no_power, "force_profile_off_for_formal_samples": True}
    identity = {"metal_library_sha256": source["metal_library_sha256"], "commit": source["commit"],
                "shaders_sha256": source["shaders_sha256"],
                "hardware": {k: fp.get(k) for k in ("cpu_brand", "mem_bytes", "macos_build", "sdk_version", "clang_version")},
                "gpu": {k: fp.get("metal", {}).get(k) for k in ("name", "gpu_core_count")}, "protocol": protocol}
    if options.resume and path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("resume_identity") != identity:
            raise SystemExit("Checkpoint build, device fingerprint, or protocol differs. Use another --out-dir for this run.")
    else:
        result = {"schema_version": 1, "platform": prefix, "source": source, "fingerprint": fp,
                  "resume_identity": identity, "protocol": protocol, "sections": {"timing": {}, "cpu": {}},
                  "started_at_utc": datetime.now(timezone.utc).isoformat()}
    phase0 = options.phase0 or options.out_dir / f"{prefix}_phase0_results.json"
    from run_phase3_report import phase0_peak, select_best

    result["phase0"] = phase0_peak(phase0, fp)
    result["power_mode"] = command_text(["/usr/bin/pmset", "-g", "custom"])
    result.setdefault("commands", []).append({"sections": list(options.sections), "shapes": options.shapes,
                                                "resume": options.resume, "phase0": _portable_path(phase0),
                                                "build_dir": _portable_path(options.build_dir),
                                                "power_source": fp.get("metal", {}).get("power_source"),
                                                "thermal_state": fp.get("metal", {}).get("thermal_state"),
                                                "low_power_mode": fp.get("metal", {}).get("low_power_mode")})
    sections = result["sections"]
    raw_trace_sink = {} if options.raw_events_out is not None else None
    for section in options.sections:
        if section == "sustain":
            if sections.get("sustain", {}).get("status") != "measured":
                label = "smoke" if options.quick else "4096"
                best = select_best(sections["timing"].get(label, {}))
                if options.sustain_variant:
                    chosen = next(v for v in variants_for(label) if v.name == options.sustain_variant)
                else:
                    chosen = Variant(**best["options"]) if best else None
                if chosen or not options.sustain_seconds:
                    sections["sustain"] = run_sustained(options, chosen, SHAPES[label])
                else:
                    sections["sustain"] = {"status": "skipped", "reason": "No numerically verified 4096 timing; select a named variant"}
                _checkpoint(path, result)
            continue
        for label in options.shapes:
            if sections[section].get(label, {}).get("status") == "measured":
                continue
            print(f"{section} {label} {SHAPES[label]}", flush=True)
            if section == "timing":
                sections[section][label] = run_shape(label, options, fp, raw_trace_sink=raw_trace_sink)
            else:
                if label == "8192" and sections["timing"].get(label, {}).get("status") != "measured":
                    sections[section][label] = {"status": "skipped", "reason": "GPU memory preflight has not passed"}
                else:
                    a, b = make_inputs(SHAPES[label])
                    records = cpu_benchmarks(a, b, fp, batches=options.batches, samples=options.samples,
                                             warmups=options.warmups, measure_power=label == "4096" and not options.no_power)
                    sections[section][label] = {"status": "measured", "shape": list(SHAPES[label]), "records": records}
                    del a, b
            _checkpoint(path, result)
    result["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _checkpoint(path, result)
    if options.raw_events_out is not None and raw_trace_sink is not None:
        options.raw_events_out.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(options.raw_events_out, json.dumps(raw_trace_sink, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {path} and {path.with_suffix('.md')}", flush=True)
    timing_missing = []
    if "timing" in options.sections:
        for label in options.shapes:
            record = sections["timing"].get(label, {})
            preflight = record.get("memory_preflight", {})
            allowed_skip = label == "8192" and record.get("status") == "skipped" and bool(preflight.get("reasons"))
            if record.get("status") != "measured" and not allowed_skip:
                timing_missing.append(label)
    if timing_missing:
        print(f"Requested timing is incomplete for {', '.join(timing_missing)}", flush=True)
    numerical_failure = result["gates"]["numerics"]["status"] == "failed"
    signed_goal_failure = prefix == "m5" and any(gate["status"] == "failed" for gate in result["gates"].values())
    return int(bool(timing_missing) or numerical_failure or signed_goal_failure)


if __name__ == "__main__":
    raise SystemExit(main())
