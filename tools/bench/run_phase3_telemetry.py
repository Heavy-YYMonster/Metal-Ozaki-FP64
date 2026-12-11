"""Host memory, thermal, and power observations for the Phase 3 runner."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import resource
import shutil
import subprocess
from threading import Thread

from _atomic_io import write_text_atomic


MACTOP_POWER_SOURCE_VERSION = "v2.1.6"
POWER_DERIVATION_VERSION = "mactop-smc-whole-machine-v1"


def command_text(args: list[str], timeout: float = 10) -> str | None:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def memory_snapshot() -> dict:
    pressure = command_text(["/usr/bin/memory_pressure", "-Q"])
    free = re.search(r"memory free percentage:\s*(\d+)%", pressure or "")
    vm_stat = command_text(["/usr/bin/vm_stat"])
    counts = {}
    for label in ("Pageouts", "Swapins", "Swapouts", "Compressions"):
        match = re.search(rf"(?m)^{label}:\s+(\d+)", vm_stat or "")
        counts[label.lower()] = int(match[1]) if match else None
    return {
        "memory_pressure_free_percent": int(free[1]) if free else None,
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "vm_stat": counts,
    }


def memory_preflight(fingerprint: dict, max_buffer_length: int | None, *,
                     metal_buffers: dict[str, int], host_buffers: dict[str, int], snapshot: dict) -> dict:
    metal = fingerprint.get("metal", {})
    ram = fingerprint.get("mem_bytes")
    working_set = metal.get("recommended_max_working_set_bytes")
    free_percent = snapshot["memory_pressure_free_percent"]
    usable_ram = None
    if ram and ram > 0 and free_percent is not None:
        # The pressure reading is a heuristic. Leave at least a quarter of RAM for the OS.
        usable_ram = int(ram * max(0, min(55, free_percent - 25)) / 100)
    metal_limit = int(0.80 * working_set) if working_set and working_set > 0 else None
    gpu_total = sum(metal_buffers.values())
    host_total = sum(host_buffers.values())
    largest = max(metal_buffers.values(), default=0)
    reasons = []
    if not max_buffer_length or largest > max_buffer_length:
        reasons.append("Metal maxBufferLength unavailable or smaller than the largest single buffer")
    if metal_limit is None or gpu_total > metal_limit:
        reasons.append("Metal workspace exceeds the conservative working-set budget or the budget is unavailable")
    if usable_ram is None or gpu_total + host_total > usable_ram:
        reasons.append("Combined host and Metal allocations exceed available headroom or pressure is unavailable")
    return {
        "status": "ready" if not reasons else "skipped",
        "reasons": reasons,
        "estimated_metal_bytes": gpu_total,
        "estimated_host_bytes": host_total,
        "largest_metal_buffer_bytes": largest,
        "max_buffer_length_bytes": max_buffer_length,
        "conservative_metal_budget_bytes": metal_limit,
        "conservative_combined_budget_bytes": usable_ram,
        "metal_buffers": metal_buffers,
        "host_buffers": host_buffers,
        "snapshot": snapshot,
    }


def _parse_power(raw: str) -> list[dict]:
    powers = {
        "cpu_mw": r"CPU Power",
        "gpu_mw": r"GPU Power",
        "ane_mw": r"ANE Power",
        "combined_mw": r"Combined Power\s*\([^)]*\)",
    }
    samples = []
    for chunk in re.split(r"(?m)^\*+\s*Sampled system activity.*\n", raw)[1:]:
        values = {}
        for name, label in powers.items():
            match = re.search(rf"(?m)^\s*{label}:\s*([\d.]+)\s*mW\b", chunk)
            if match:
                values[name] = float(match[1])
        thermal = re.search(r"(?m)^\s*Current pressure level:\s*(\w+)", chunk)
        if thermal:
            values["thermal_pressure_level"] = thermal[1].lower()
        if values:
            samples.append(values)
    return samples


def _finite_float(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _mactop_sample(row: dict) -> dict:
    # Whitelist SoC telemetry. The headless payload also contains process and network data.
    raw_source = row.get("soc_metrics")
    source = raw_source if isinstance(raw_source, dict) else {}
    labels = {"cpu_power": "cpu_mw", "gpu_power": "gpu_mw", "ane_power": "ane_mw", "dram_power": "dram_mw",
              "gpu_sram_power": "gpu_sram_mw", "system_power": "system_mw", "total_power": "total_mw"}
    sample = {}
    for key, target in labels.items():
        val = _finite_float(source.get(key))
        if val is None or val < 0.0:
            continue
        mw = val * 1000.0
        if math.isfinite(mw):
            sample[target] = mw
    thermal = row.get("thermal_state")
    if isinstance(thermal, str) and thermal.strip():
        sample["thermal_pressure_level"] = thermal.strip().lower()
    if "timestamp" in row:
        ts = row["timestamp"]
        if isinstance(ts, str):
            if ts.strip():
                sample["timestamp"] = ts
        elif isinstance(ts, (int, float)) and not isinstance(ts, bool):
            if _finite_float(ts) is not None:
                sample["timestamp"] = ts
    return sample


def _positive_finite(value) -> bool:
    numeric = _finite_float(value)
    return numeric is not None and numeric > 0.0


def _nonnegative_finite(value) -> bool:
    numeric = _finite_float(value)
    return numeric is not None and numeric >= 0.0


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    try:
        total = math.fsum(values)
    except OverflowError:
        total = math.fsum(v / len(values) for v in values)
        return total if math.isfinite(total) else None
    mean = total / len(values)
    return mean if math.isfinite(mean) else None


def _safe_ratio(numerator, denominator) -> float | None:
    num = _finite_float(numerator)
    den = _finite_float(denominator)
    if num is None or den is None or num <= 0.0 or den <= 0.0:
        return None
    ratio = num / den
    return ratio if math.isfinite(ratio) else None


_SOC_PACKAGE_RAILS: tuple[str, ...] = (
    "cpu_mw",
    "gpu_mw",
    "ane_mw",
    "dram_mw",
    "gpu_sram_mw",
)
_DERIVED_POWER_KEYS: tuple[str, ...] = (
    "mean_combined_w",
    "gflops_per_w",
    "mean_whole_machine_w",
    "whole_machine_gflops_per_w",
    "whole_machine_confirmed_mean_w",
    "whole_machine_confirmed_gflops_per_w",
    "whole_machine_confirmed_ratio",
    "partial_coverage",
    "soc_package_status",
    "soc_package_w",
    "soc_package_gflops_per_w",
    "soc_package_sample_count",
    "gpu_mean_w",
    "cpu_mean_w",
    "dram_mean_w",
    "ane_mean_w",
    "gpu_sram_mean_w",
    "thermal_state_counts",
    "domain",
)


def _mean_rail_w(samples: list[dict], key: str) -> float | None:
    vals = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        mw = _finite_float(sample.get(key))
        if mw is not None and mw >= 0.0:
            vals.append(mw / 1000.0)
    return _safe_mean(vals)


def _summarize_soc_package(
    samples: list[dict],
    gflops: float | None,
    *,
    cpu_rail_nonzero_samples: int | None = None,
) -> dict:
    """Compute parallel SoC package power summary from mactop rail telemetry.

    When IOReport never produces a non-zero CPU rail sample in the window
    (``cpu_rail_nonzero_samples == 0``, as observed on Apple M2 CPU BLAS runs where
    SMC reports 16-35 W while ``cpu_mw`` stays 0), summing only idle GPU/other rails
    would fabricate bogus multi-thousand GFLOPS/W figures. In that case we mark
    ``soc_package_status = "incomplete_cpu_rail"`` and set ``soc_package_w = None``
    and ``soc_package_gflops_per_w = None`` while retaining per-rail means for
    diagnostic visibility.
    """
    cpu_nonzero = (
        sum(_positive_finite(sample.get("cpu_mw")) for sample in samples if isinstance(sample, dict))
        if cpu_rail_nonzero_samples is None
        else int(cpu_rail_nonzero_samples)
    )

    thermal_counts: dict[str, int] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        level = sample.get("thermal_pressure_level")
        if isinstance(level, str) and level:
            thermal_counts[level] = thermal_counts.get(level, 0) + 1

    rail_means: dict = {
        "gpu_mean_w": _mean_rail_w(samples, "gpu_mw"),
        "cpu_mean_w": _mean_rail_w(samples, "cpu_mw"),
        "dram_mean_w": _mean_rail_w(samples, "dram_mw"),
        "ane_mean_w": _mean_rail_w(samples, "ane_mw"),
        "gpu_sram_mean_w": _mean_rail_w(samples, "gpu_sram_mw"),
    }

    if cpu_nonzero == 0:
        out: dict = {
            "soc_package_status": "incomplete_cpu_rail",
            "soc_package_w": None,
            "soc_package_gflops_per_w": None,
            "soc_package_sample_count": 0,
            **rail_means,
        }
        if thermal_counts:
            out["thermal_state_counts"] = thermal_counts
        return out

    soc_watts: list[float] = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        present = [float(sample[k]) for k in _SOC_PACKAGE_RAILS if _nonnegative_finite(sample.get(k))]
        if present:
            try:
                sample_w = math.fsum(present) / 1000.0
            except OverflowError:
                sample_w = math.fsum(v / 1000.0 for v in present)
            if math.isfinite(sample_w):
                soc_watts.append(sample_w)

    soc_w = _safe_mean(soc_watts)
    soc_eff = _safe_ratio(gflops, soc_w)

    out = {
        "soc_package_status": "measured" if soc_w is not None else "unavailable",
        "soc_package_w": soc_w,
        "soc_package_gflops_per_w": soc_eff,
        "soc_package_sample_count": len(soc_watts),
        **rail_means,
    }
    if thermal_counts:
        out["thermal_state_counts"] = thermal_counts
    return out


def summarize_power_window(power: dict, *, window_gflops: float | None = None,
                           archived_mactop_version: str | None = None) -> dict:
    """Derive reproducible whole-machine and parallel SoC package efficiency from power samples."""
    summary = dict(power)
    for key in _DERIVED_POWER_KEYS:
        summary.pop(key, None)
    samples = summary.get("samples", [])
    if not samples:
        if summary.get("status") != "disabled":
            summary["status"] = "unavailable"
        return summary

    if summary.get("source") == "powermetrics":
        return {**summary, "status": "rails_only", "domain": "reported power rails",
                "reason": "No comparable whole-machine SMC samples from this source"}
    if summary.get("source") != "mactop":
        return {**summary, "status": "unavailable", "reason": "Unrecognized power sample source"}
    version = summary.get("source_version") or archived_mactop_version
    if version != MACTOP_POWER_SOURCE_VERSION:
        return {**summary, "status": "unavailable", "reason": "mactop power semantics not verified for this version"}

    gflops = window_gflops if window_gflops is not None else summary.get("gflops")
    cpu_samples = sum(_positive_finite(sample.get("cpu_mw")) for sample in samples if isinstance(sample, dict))
    # v2.1.6 exports total=max(SMC, componentSum) and system=total-componentSum.
    # A positive system remainder proves that SMC supplied the exported total.
    watts = [float(sample["total_mw"]) / 1000.0 for sample in samples
             if isinstance(sample, dict)
             and _positive_finite(sample.get("system_mw")) and _positive_finite(sample.get("total_mw"))
             and float(sample["system_mw"]) <= float(sample["total_mw"])]
    confirmed_ratio = len(watts) / len(samples)
    confirmed_mean_w = _safe_mean(watts)
    partial_coverage = len(watts) != len(samples)
    soc_summary = _summarize_soc_package(samples, gflops, cpu_rail_nonzero_samples=cpu_samples)

    summary.update(
        source_version=version,
        cpu_rail_nonzero_samples=cpu_samples,
        whole_machine_sample_count=len(watts),
        whole_machine_confirmed_ratio=confirmed_ratio,
        whole_machine_confirmed_mean_w=confirmed_mean_w,
        partial_coverage=partial_coverage,
        **soc_summary,
    )
    if _positive_finite(gflops) and _positive_finite(confirmed_mean_w):
        summary["whole_machine_confirmed_gflops_per_w"] = _safe_ratio(gflops, confirmed_mean_w)

    if partial_coverage:
        return {**summary, "status": "unavailable", "reason": "Whole-machine SMC source unconfirmed for some samples"}

    mean_w = confirmed_mean_w
    summary.pop("reason", None)
    summary.update(status="measured", domain="whole-machine SMC", mean_whole_machine_w=mean_w)
    if _positive_finite(gflops) and _positive_finite(mean_w):
        summary["whole_machine_gflops_per_w"] = _safe_ratio(gflops, mean_w)
    return summary


def _read_power(proc: subprocess.Popen, source: str, result: dict) -> None:
    stream = proc.stdout
    if stream is None:
        return
    try:
        if source == "powermetrics":
            result["samples"] = _parse_power(stream.read())
            return
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            for item in row if isinstance(row, list) else [row]:
                if isinstance(item, dict) and (sample := _mactop_sample(item)):
                    result["samples"].append(sample)
    except (OSError, ValueError):
        return


def _terminate_power_proc(proc: subprocess.Popen, reader: Thread | None = None) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if reader is not None:
            reader.join(timeout=2.0)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass


@contextmanager
def power_window(enabled: bool, interval_ms: int = 1000):
    """Sample an untimed steady workload without acquiring elevated privileges."""
    result = {
        "status": "unavailable" if enabled else "disabled",
        "source": None,
        "interval_ms": interval_ms,
        "samples": [],
    }
    if not enabled:
        yield result
        return

    mactop = shutil.which("mactop")
    if not mactop and Path("/opt/homebrew/bin/mactop").is_file():
        mactop = "/opt/homebrew/bin/mactop"
    candidates = []
    if mactop:
        candidates.append(("mactop", [mactop, "--headless", "--format", "json", "--count", "0", "-i", str(interval_ms)]))
    candidates.append(("powermetrics", ["/usr/bin/powermetrics", "--samplers", "cpu_power,gpu_power,ane_power,thermal",
                                        "--sample-rate", str(interval_ms), "--poweravg", "0", "--buffer-size", "1"]))
    failures = {}
    mactop_version: str | None = None
    proc: subprocess.Popen | None = None
    source: str | None = None
    command: list[str] | None = None
    for cand_source, cand_command in candidates:
        if cand_source == "mactop":
            version = command_text([cand_command[0], "--version"])
            tag = re.search(r"\bv\d+\.\d+\.\d+\b", version or "")
            mactop_version = tag[0] if tag else None
        try:
            proc = subprocess.Popen(cand_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as exc:
            failures[cand_source] = str(exc)
            continue
        try:
            proc.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            source, command = cand_source, cand_command
            break
        except BaseException:
            _terminate_power_proc(proc)
            raise
        error = ""
        try:
            if proc.stdout is not None:
                error = proc.stdout.read()
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        rc = proc.returncode
        proc = None
        if "failed to open log file" in error:
            failures[cand_source] = "Could not open the mactop log in this execution environment"
        elif "root" in error.lower() or "permission" in error.lower():
            failures[cand_source] = "Power sampler lacks permission in this execution environment"
        else:
            failures[cand_source] = f"Sampler exited during startup ({rc})"
    else:
        result["reason"] = failures
        yield result
        return

    reader: Thread | None = None
    try:
        result.update(source=source, command=command, status="collecting")
        if source == "mactop":
            result["source_version"] = mactop_version
        reader = Thread(target=_read_power, args=(proc, source, result), daemon=True)
        reader.start()
        yield result
    finally:
        _terminate_power_proc(proc, reader)
        if result["samples"]:
            result["status"] = "collected"
        else:
            result.update(status="unavailable", reason="No complete power samples returned")


def write_atomic(path: Path, contents: str) -> None:
    """Replace each report atomically while preserving existing permissions (or process umask for new files)."""
    write_text_atomic(path, contents)
