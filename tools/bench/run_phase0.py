"""Run all Phase 0 microbenchmarks and generate JSON + Markdown summary reports."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from _atomic_io import archive_lock, write_report_pair
from _atomic_io import write_text_atomic as _write_text_atomic


CPU_SECTIONS: tuple[str, ...] = ("cpu_blas", "cpu_neon_fp64", "cpu_encode")
METAL_SECTIONS: tuple[str, ...] = ("metal_overhead", "slc_handoff", "agx_alu", "matmul2d")
ALL_SECTIONS: tuple[str, ...] = CPU_SECTIONS + METAL_SECTIONS
CPU_BLAS_SIZES = (256, 512, 1024, 2048, 4096, 8192)
IDENTITY_KEYS: tuple[str, ...] = ("cpu_brand", "mem_bytes", "macos_build", "sdk_version", "clang_version")
METAL_IDENTITY_KEYS: tuple[str, ...] = ("name", "gpu_core_count")
VALID_OVERFLOW_BEHAVIORS: frozenset[str] = frozenset(
    {"exact", "twos_complement_wrap", "saturated", "mixed", "other"}
)


def _is_bool_like(val) -> bool:
    return isinstance(val, bool) or (
        type(val).__module__ == "numpy" and type(val).__name__ == "bool_"
    )


def _strict_int(val) -> int | None:
    if _is_bool_like(val) or not isinstance(val, int):
        return None
    return int(val)


def _nonneg_int(val) -> int | None:
    v = _strict_int(val)
    return v if v is not None and v >= 0 else None


def _pos_int(val) -> int | None:
    v = _strict_int(val)
    return v if v is not None and v > 0 else None


def _pos_finite(val) -> float | None:
    if _is_bool_like(val) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def _sanitize_json(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _fmt_num(val, spec: str) -> str:
    if _is_bool_like(val) or not isinstance(val, (int, float)):
        return "N/A"
    f = float(val)
    return format(f, spec) if math.isfinite(f) else "N/A"


def _git_sha() -> str | None:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False, timeout=5)
        if res.returncode == 0:
            sha = res.stdout.strip()
            return sha or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _fingerprint_mismatches(existing_fp, current_fp) -> list[str]:
    if not isinstance(existing_fp, dict) or not existing_fp:
        return ["fingerprint (missing or non-object)"]
    if not isinstance(current_fp, dict) or not current_fp:
        return ["current fingerprint (missing or non-object)"]
    diffs: list[str] = []
    for key in IDENTITY_KEYS:
        old_v = existing_fp.get(key)
        new_v = current_fp.get(key)
        if _is_bool_like(old_v) or _is_bool_like(new_v) or old_v != new_v:
            diffs.append(f"{key} ({old_v!r} != {new_v!r})")
    old_m = existing_fp.get("metal")
    new_m = current_fp.get("metal")
    if (old_m is not None and not isinstance(old_m, dict)) or (new_m is not None and not isinstance(new_m, dict)):
        diffs.append("metal (malformed)")
    else:
        om = old_m if isinstance(old_m, dict) else {}
        nm = new_m if isinstance(new_m, dict) else {}
        for mkey in METAL_IDENTITY_KEYS:
            ov = om.get(mkey)
            nv = nm.get(mkey)
            if _is_bool_like(ov) or _is_bool_like(nv) or ov != nv:
                diffs.append(f"metal.{mkey} ({ov!r} != {nv!r})")
    return diffs


def _validate_merge_compatibility(existing: dict, current_fp: dict, executed_sections: tuple[str, ...], quick: bool) -> list[str]:
    preserved = [sec for sec in ALL_SECTIONS if sec in existing and sec not in executed_sections]
    if not preserved:
        # Every stored measurement section is being replaced by the current run;
        # no cross-environment measurement will be retained.
        return []

    reasons: list[str] = []
    top_diffs = _fingerprint_mismatches(existing.get("fingerprint"), current_fp)
    if top_diffs:
        reasons.append("archive fingerprint differs: " + ", ".join(top_diffs))

    existing_protocol = existing.get("protocol")
    if isinstance(existing_protocol, dict) and "quick" in existing_protocol:
        raw_q = existing_protocol["quick"]
        if not isinstance(raw_q, bool) or raw_q != bool(quick):
            reasons.append(f"protocol.quick differs ({raw_q!r} != {quick!r})")

    cur_metal = current_fp.get("metal") if isinstance(current_fp.get("metal"), dict) else {}
    cur_metal_name = cur_metal.get("name")
    if "matmul2d" in preserved and isinstance(existing.get("matmul2d"), dict):
        mm_dev = existing["matmul2d"].get("device")
        if cur_metal_name and mm_dev and mm_dev != cur_metal_name:
            reasons.append(f"preserved matmul2d.device differs ({mm_dev!r} != {cur_metal_name!r})")

    for prov_key in ("section_provenance", "section_fingerprints"):
        if prov_key not in existing:
            continue
        prov_map = existing.get(prov_key)
        if not isinstance(prov_map, dict):
            reasons.append(f"malformed {prov_key} in existing archive")
            continue
        for sec in preserved:
            if sec not in prov_map:
                continue
            entry = prov_map[sec]
            if not isinstance(entry, dict):
                reasons.append(f"malformed {prov_key}[{sec!r}] in existing archive")
                continue
            sec_fp = entry.get("fingerprint") if "fingerprint" in entry else entry
            sec_diffs = _fingerprint_mismatches(sec_fp, current_fp)
            if sec_diffs:
                reasons.append(f"preserved {sec} provenance differs: " + ", ".join(sec_diffs))
            if "quick" in entry:
                ent_q = entry["quick"]
                if not isinstance(ent_q, bool) or ent_q != bool(quick):
                    reasons.append(f"preserved {sec} quick flag differs ({ent_q!r} != {quick!r})")

    prov_new = existing.get("section_provenance")
    prov_old = existing.get("section_fingerprints")
    if isinstance(prov_new, dict) and isinstance(prov_old, dict):
        for sec in preserved:
            new_ent = prov_new.get(sec)
            old_ent = prov_old.get(sec)
            if not isinstance(new_ent, dict) or not isinstance(old_ent, dict):
                continue
            new_sha = new_ent.get("git_sha") if isinstance(new_ent.get("git_sha"), str) and new_ent.get("git_sha") else None
            old_sha = old_ent.get("git_sha") if isinstance(old_ent.get("git_sha"), str) and old_ent.get("git_sha") else None
            if new_sha is not None and old_sha is not None and new_sha != old_sha:
                reasons.append(
                    f"preserved {sec} provenance conflict: section_provenance.git_sha ({new_sha!r}) "
                    f"!= section_fingerprints.git_sha ({old_sha!r})"
                )
            new_q = new_ent.get("quick") if isinstance(new_ent.get("quick"), bool) else None
            old_q = old_ent.get("quick") if isinstance(old_ent.get("quick"), bool) else None
            if new_q is not None and old_q is not None and new_q != old_q:
                reasons.append(
                    f"preserved {sec} provenance conflict: section_provenance.quick ({new_q!r}) "
                    f"!= section_fingerprints.quick ({old_q!r})"
                )
    return reasons


def _load_merge_archive(path: Path, fingerprint: dict, executed_sections: tuple[str, ...], quick: bool) -> dict:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f"Refusing to merge into unreadable archive {path}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if not isinstance(loaded, dict):
        print(f"Refusing to merge into malformed non-object archive {path}", file=sys.stderr)
        raise SystemExit(1)
    merge_errors = _validate_merge_compatibility(loaded, fingerprint, executed_sections, quick)
    if merge_errors:
        print(f"Refusing cross-environment --merge into {path}: " + "; ".join(merge_errors), file=sys.stderr)
        raise SystemExit(1)
    return loaded


def _preserved_provenance(existing: dict, sections: list[str], quick: bool) -> dict[str, dict]:
    raw_prov = existing.get("section_provenance")
    raw_legacy = existing.get("section_fingerprints")
    raw_protocol = existing.get("protocol")
    provenance = raw_prov if isinstance(raw_prov, dict) else {}
    legacy = raw_legacy if isinstance(raw_legacy, dict) else {}
    protocol = raw_protocol if isinstance(raw_protocol, dict) else {}

    preserved: dict[str, dict] = {}
    for section in sections:
        current_entry = provenance.get(section, {})
        legacy_entry = legacy.get(section, {})
        source = provenance.get(section, legacy.get(section))
        if source is None:
            entry = {"fingerprint": existing.get("fingerprint")}
        elif "fingerprint" in source:
            entry = dict(source)
        else:
            entry = {"fingerprint": dict(source)}

        # An explicit unknown SHA belongs to the stored section. A later
        # archive-wide SHA may describe a measurement of a different section.
        sha_unknown = any("git_sha" in e and e["git_sha"] is None for e in (current_entry, legacy_entry))
        archive_sha = None if sha_unknown else existing.get("git_sha")
        shas = (current_entry.get("git_sha"), legacy_entry.get("git_sha"), archive_sha)
        quick_flags = (current_entry.get("quick"), legacy_entry.get("quick"), protocol.get("quick"))
        entry["git_sha"] = next((sha for sha in shas if isinstance(sha, str) and sha), None)
        entry["quick"] = next((flag for flag in quick_flags if isinstance(flag, bool)), quick)
        preserved[section] = entry
    return preserved


def _matmul2d_failure_reason(entry: dict) -> str | None:
    """Return a failure reason if a matmul2d payload lacks a verifiable INT8 path or has failed sweeps/probes."""
    if entry.get("benchmark") != "matmul2d" and "kernels" not in entry:
        return None
    kernels = entry.get("kernels")
    if not isinstance(kernels, list) or not kernels:
        return "matmul2d reported no kernels"
    verified_int8 = 0
    for k in kernels:
        if not isinstance(k, dict):
            return "matmul2d has malformed kernel entry"
        compiled = k.get("compiled")
        if not isinstance(compiled, bool):
            kname_bad = k.get("name")
            klabel_bad = kname_bad if isinstance(kname_bad, str) and kname_bad else "unknown"
            return f"kernel {klabel_bad} has non-bool compiled flag"
        if compiled is not True:
            continue
        kname = k.get("name")
        klabel = kname if isinstance(kname, str) and kname else "unknown"
        if k.get("verify_error"):
            return f"kernel {klabel} verification error: {k['verify_error']}"
        sweeps = k.get("sweeps")
        if "sweeps" in k and not isinstance(sweeps, list):
            return f"kernel {klabel} has malformed sweeps"
        ok_sweeps = 0
        if isinstance(sweeps, list):
            for sw in sweeps:
                if not isinstance(sw, dict):
                    return f"kernel {klabel} has malformed sweep"
                if (
                    ("status" in sw and sw.get("status") != "ok")
                    or sw.get("ok") is False
                    or bool(sw.get("error"))
                ):
                    return f"kernel {klabel} reported failed sweep"
                if (
                    _pos_int(sw.get("M")) is None
                    or _pos_int(sw.get("N")) is None
                    or _pos_int(sw.get("K")) is None
                    or _pos_finite(sw.get("median_ms")) is None
                    or _pos_finite(sw.get("tops")) is None
                ):
                    return f"kernel {klabel} has sweep missing valid shape or timing"
                ok_sweeps += 1
        if (
            isinstance(kname, str)
            and kname.startswith("int8_")
            and k.get("verified") is True
            and ok_sweeps > 0
        ):
            verified_int8 += 1
    if verified_int8 == 0:
        return "no verified INT8 matmul2d kernel available"
    if entry.get("benchmark") == "matmul2d" and "int8_overflow_probe" not in entry:
        return "INT8 overflow probe missing"
    if "int8_overflow_probe" in entry:
        overflow_probe = entry.get("int8_overflow_probe")
        if isinstance(overflow_probe, dict):
            if overflow_probe.get("available") is False:
                return "INT8 overflow probe unavailable (no verified INT8 NT kernel)"
            if ("status" in overflow_probe and overflow_probe.get("status") != "ok") or bool(overflow_probe.get("error")):
                return "INT8 overflow probe reported error"
            return "INT8 overflow probe malformed (expected probe list)"
        if isinstance(overflow_probe, list):
            if not overflow_probe:
                return "INT8 overflow probe is empty"
            for p in overflow_probe:
                if not isinstance(p, dict):
                    return "INT8 overflow probe has malformed entry"
                if ("status" in p and p.get("status") != "ok") or bool(p.get("error")):
                    return "INT8 overflow probe reported error"
                if _pos_int(p.get("K")) is None:
                    return "INT8 overflow probe entry missing valid K"
                behavior = p.get("behavior")
                if (
                    _strict_int(p.get("expected_i64")) is None
                    or _strict_int(p.get("observed_i32")) is None
                    or not isinstance(behavior, str)
                    or behavior not in VALID_OVERFLOW_BEHAVIORS
                    or ("all_exact" in p and not isinstance(p.get("all_exact"), bool))
                ):
                    return "INT8 overflow probe entry missing valid observation fields"
        else:
            return "INT8 overflow probe malformed"
    if "int8_lowbit_probe" in entry:
        lowbit_probe = entry.get("int8_lowbit_probe")
        if isinstance(lowbit_probe, dict):
            if lowbit_probe.get("available") is False:
                return "INT8 lowbit probe unavailable"
            if ("status" in lowbit_probe and lowbit_probe.get("status") != "ok") or bool(lowbit_probe.get("error")):
                return "INT8 lowbit probe reported error"
            return "INT8 lowbit probe malformed (expected probe list)"
        if isinstance(lowbit_probe, list):
            if not lowbit_probe:
                return "INT8 lowbit probe is empty"
            for p in lowbit_probe:
                if not isinstance(p, dict):
                    return "INT8 lowbit probe has malformed entry"
                if ("status" in p and p.get("status") != "ok") or bool(p.get("error")):
                    return "INT8 lowbit probe reported error"
                if _pos_int(p.get("K")) is None:
                    return "INT8 lowbit probe entry missing valid K"
                if (
                    not (isinstance(p.get("case"), str) and p.get("case"))
                    or _strict_int(p.get("expected_i64")) is None
                    or _strict_int(p.get("observed_i32_0")) is None
                    or _nonneg_int(p.get("max_abs_err")) is None
                    or _nonneg_int(p.get("mismatch_count")) is None
                    or not isinstance(p.get("all_exact"), bool)
                ):
                    return "INT8 lowbit probe entry missing valid observation fields"
        else:
            return "INT8 lowbit probe malformed"
    return None


def _section_failed(entry) -> bool:
    if not isinstance(entry, dict):
        return True
    if entry.get("available") is False:
        return True
    if entry.get("error"):
        return True
    status = entry.get("status")
    if status is not None and status != "ok":
        return True
    exit_code = entry.get("exit_code")
    if exit_code is not None and exit_code != 0:
        return True
    if _matmul2d_failure_reason(entry) is not None:
        return True
    if "records" in entry:
        records = entry.get("records")
        if not isinstance(records, list):
            return True
        for rec in records:
            if not isinstance(rec, dict):
                return True
            if (
                ("status" in rec and rec.get("status") != "ok")
                or rec.get("ok") is False
                or bool(rec.get("error"))
            ):
                return True
    return False


def _preserved_cpu_blas_max_n(entry: dict, provenance: dict, old_protocol: object) -> int:
    if "accelerate_max_n" in provenance:
        return 4096 if _strict_int(provenance["accelerate_max_n"]) == 4096 else 8192

    # An old full sweep may stop at 4096. Accept the pre-protocol archives and
    # those already wrapped by a Metal-only merge that kept the CPU SHA unknown.
    legacy = not isinstance(old_protocol, dict) or (
        old_protocol.get("mode") == "metal" and provenance.get("git_sha") is None
    )
    if legacy and not _section_failed(entry):
        contains_8192 = any(
            row.get("backend") == "accelerate" and row.get("n") == 8192
            for row in entry.get("records", [])
        )
        if not contains_8192:
            return 4096
    return 8192


def _validate_cpu_blas(entry: dict, *, max_n: int) -> dict:
    if _section_failed(entry):
        return entry
    records = entry.get("records", [])
    accelerate = [row for row in records if row.get("backend") == "accelerate"]
    expected = {(cfg, n) for cfg in ("default", "1", "max") for n in CPU_BLAS_SIZES if n <= max_n}
    seen: set[tuple[str, int]] = set()
    issues: list[str] = []
    for row in accelerate:
        cfg = row.get("threads_cfg")
        n = _pos_int(row.get("n"))
        if not isinstance(cfg, str) or n is None or (cfg, n) not in expected:
            issues.append(f"unexpected Accelerate config {cfg!r} at n={row.get('n')!r}")
            continue
        if (cfg, n) in seen:
            issues.append(f"duplicate Accelerate config {cfg} at n={n}")
        if _pos_finite(row.get("median_ms")) is None:
            issues.append(f"invalid Accelerate timing for config {cfg} at n={n}")
        seen.add((cfg, n))
    if missing := expected - seen:
        missing_rows = ", ".join(f"{cfg}/n={n}" for cfg, n in sorted(missing))
        issues.append(f"missing Accelerate records: {missing_rows}")
    if issues:
        return {**entry, "status": "partial" if records else "error", "error": "; ".join(issues)}
    return entry


def _section_failure_summary(entry) -> str:
    if not isinstance(entry, dict):
        return f"invalid section payload ({type(entry).__name__})"
    parts: list[str] = []
    if entry.get("available") is False:
        parts.append("available=false")
    if entry.get("status") and entry.get("status") != "ok":
        parts.append(f"status={entry['status']}")
    if entry.get("exit_code") not in (None, 0):
        parts.append(f"exit={entry['exit_code']}")
    if entry.get("failed_n") is not None:
        parts.append(f"failed_n={entry['failed_n']}")
    if entry.get("error"):
        parts.append(str(entry["error"]))
    elif entry.get("stderr"):
        parts.append(str(entry["stderr"]))
    else:
        mm_reason = _matmul2d_failure_reason(entry)
        if mm_reason:
            parts.append(mm_reason)
    if not parts:
        parts.append("benchmark reported failed sweep or record")
    return "; ".join(parts)


def run_json_bin(bin_path: Path, args: list[str], env: dict[str, str]) -> dict:
    cmd = [str(bin_path), *args]
    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    except OSError as exc:
        return {
            "status": "error",
            "error": str(exc),
            "exit_code": None,
            "stderr": "",
            "stdout": "",
        }
    stdout_text = res.stdout.strip()
    stderr_text = res.stderr.strip()
    parsed: dict | None = None
    decode_err: str | None = None
    if stdout_text:
        try:
            cand = json.loads(stdout_text)
            if isinstance(cand, dict):
                parsed = cand
            else:
                decode_err = f"expected JSON object, got {type(cand).__name__}"
        except json.JSONDecodeError as exc:
            decode_err = f"json decode error: {exc}"
    else:
        decode_err = "empty stdout"

    if res.returncode != 0:
        if parsed is not None:
            out = dict(parsed)
            out["exit_code"] = res.returncode
            if not out.get("error"):
                out["error"] = stderr_text or f"exit {res.returncode}"
            if out.get("status") not in ("error", "partial"):
                out["status"] = "error"
            if stderr_text and "stderr" not in out:
                out["stderr"] = stderr_text
            return out
        return {
            "status": "error",
            "error": f"exit {res.returncode}",
            "exit_code": res.returncode,
            "stderr": stderr_text,
            "stdout": stdout_text,
        }

    if parsed is not None:
        return parsed
    return {
        "status": "error",
        "error": decode_err or "invalid JSON output",
        "exit_code": res.returncode,
        "stderr": stderr_text,
        "stdout": stdout_text,
    }


def get_fingerprint(build_dir: Path, env: dict[str, str]) -> dict:
    mo_bin = build_dir / "bench_metal_overhead"
    if mo_bin.exists():
        data = run_json_bin(mo_bin, ["--fingerprint"], env)
        if "cpu_brand" in data:
            return data
    info = {}
    for key in ["machdep.cpu.brand_string", "hw.ncpu", "hw.perflevel0.physicalcpu",
                "hw.perflevel1.physicalcpu", "hw.memsize", "kern.osproductversion", "kern.osversion"]:
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
        if out.returncode == 0:
            info[key] = out.stdout.strip()
    cc_ver = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=False)
    info["clang_version"] = cc_ver.stdout.splitlines()[0] if cc_ver.returncode == 0 else "unknown"
    return info


def render_phase0_markdown(results: dict) -> str:
    if not isinstance(results, dict):
        results = {}
    raw_fp = results.get("fingerprint")
    fp = raw_fp if isinstance(raw_fp, dict) else {}
    proto = results.get("protocol") if isinstance(results.get("protocol"), dict) else {}
    top_status = results.get("status")
    lines = [
        f"# Phase 0 Microbenchmark Summary ({fp.get('cpu_brand', fp.get('machdep.cpu.brand_string', 'Unknown'))})",
        "",
    ]
    if top_status or proto or results.get("git_sha"):
        meta_parts: list[str] = []
        if top_status:
            meta_parts.append(f"Status: **`{top_status}`**")
        if proto:
            meta_parts.append(f"Mode: `{proto.get('mode', 'all')}`")
            meta_parts.append(f"Quick: `{bool(proto.get('quick', False))}`")
            meta_parts.append(f"Merge: `{bool(proto.get('merge', False))}`")
        if results.get("git_sha"):
            meta_parts.append(f"Commit: `{results['git_sha']}`")
        lines.append("- " + " | ".join(meta_parts))
        lines.append("")

    # Surface any failed or missing requested sections prominently.
    failed_list: list[str] = []
    seen_failed: set[str] = set()
    raw_failed = results.get("failed_benchmarks")
    if isinstance(raw_failed, list):
        for sec in raw_failed:
            if isinstance(sec, str) and sec not in seen_failed:
                failed_list.append(sec)
                seen_failed.add(sec)
    for sec in ALL_SECTIONS:
        if sec in results and _section_failed(results.get(sec)) and sec not in seen_failed:
            failed_list.append(sec)
            seen_failed.add(sec)

    expected_secs: tuple[str, ...] = ()
    if proto.get("mode") == "cpu":
        expected_secs = CPU_SECTIONS
    elif proto.get("mode") == "metal":
        expected_secs = METAL_SECTIONS
    elif proto.get("mode") == "all":
        expected_secs = ALL_SECTIONS
    missing_secs = [sec for sec in expected_secs if sec not in results]

    if failed_list or missing_secs or top_status in ("partial", "failed"):
        lines.extend([
            "## Benchmark Failures & Missing Sections",
            "",
        ])
        for sec in failed_list:
            detail = _section_failure_summary(results.get(sec))
            lines.append(f"- `{sec}` failed: `{detail}`")
        for sec in missing_secs:
            lines.append(f"- `{sec}` missing from archive")
        lines.append("")

    lines.extend([
        "## Environment Fingerprint",
        "```json",
        json.dumps(_sanitize_json(fp), indent=2, allow_nan=False),
        "```",
        "",
    ])

    # 1. CPU BLAS
    blas_sec = results.get("cpu_blas", {})
    blas_recs = blas_sec.get("records") if isinstance(blas_sec, dict) and isinstance(blas_sec.get("records"), list) else []
    blas_failed = "cpu_blas" in results and _section_failed(blas_sec)
    if blas_recs or blas_failed:
        lines.extend([
            "## 1. CPU BLAS DGEMM (Accelerate vs OpenBLAS NEON)",
            "",
        ])
        if blas_failed:
            lines.append(f"- **FAILED**: `{_section_failure_summary(blas_sec)}`")
            lines.append("")
        if blas_recs:
            lines.extend([
                "| Backend | Threads Cfg | n | Median (ms) | GFLOPS | CPU/Wall Ratio |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ])
            for r in blas_recs:
                if not isinstance(r, dict):
                    lines.append(f"| MALFORMED (`{type(r).__name__}`) | N/A | N/A | N/A | N/A | N/A |")
                    continue
                lines.append(
                    f"| {r.get('backend', 'N/A')} | {r.get('threads_cfg', 'N/A')} | {r.get('n', 'N/A')} | "
                    f"{_fmt_num(r.get('median_ms'), '.3f')} | "
                    f"{_fmt_num(r.get('gflops'), '.2f')} | {_fmt_num(r.get('cpu_to_wall_ratio'), '.2f')}x |"
                )
            lines.append("")

    # 2. CPU NEON FP64
    neon_sec = results.get("cpu_neon_fp64", {})
    neon_recs = neon_sec.get("records") if isinstance(neon_sec, dict) and isinstance(neon_sec.get("records"), list) else []
    neon_failed = "cpu_neon_fp64" in results and _section_failed(neon_sec)
    if neon_recs or neon_failed:
        lines.extend([
            "## 2. CPU NEON FP64 FMA Peak",
            "",
        ])
        if neon_failed:
            lines.append(f"- **FAILED**: `{_section_failure_summary(neon_sec)}`")
            lines.append("")
        if neon_recs:
            lines.extend([
                "| Mode | Median (ms) | GFLOPS |",
                "| --- | ---: | ---: |",
            ])
            for r in neon_recs:
                if not isinstance(r, dict):
                    lines.append(f"| MALFORMED (`{type(r).__name__}`) | N/A | N/A |")
                    continue
                lines.append(f"| {r.get('mode', 'N/A')} | {_fmt_num(r.get('median_ms'), '.3f')} | {_fmt_num(r.get('gflops'), '.2f')} |")
            lines.append("")

    # 3. CPU Encode
    enc_sec = results.get("cpu_encode", {})
    enc_recs = enc_sec.get("records") if isinstance(enc_sec, dict) and isinstance(enc_sec.get("records"), list) else []
    enc_failed = "cpu_encode" in results and _section_failed(enc_sec)
    if enc_recs or enc_failed:
        lines.extend([
            "## 3. CPU FP64 -> s=14 INT8 Encode Throughput",
            "",
        ])
        if enc_failed:
            lines.append(f"- **FAILED**: `{_section_failure_summary(enc_sec)}`")
            lines.append("")
        if enc_recs:
            lines.extend([
                "| n | Mode | Median (ms) | Effective GB/s |",
                "| ---: | --- | ---: | ---: |",
            ])
            for r in enc_recs:
                if not isinstance(r, dict):
                    lines.append(f"| N/A | MALFORMED (`{type(r).__name__}`) | N/A | N/A |")
                    continue
                lines.append(f"| {r.get('n', 'N/A')} | {r.get('mode', 'N/A')} | {_fmt_num(r.get('median_ms'), '.3f')} | {_fmt_num(r.get('eff_gbps'), '.2f')} |")
            lines.append("")

    # 4. Metal Overhead
    mo = results.get("metal_overhead", {})
    mo_failed = "metal_overhead" in results and _section_failed(mo)
    if (isinstance(mo, dict) and mo.get("available")) or mo_failed:
        lines.extend([
            "## 4. Metal Submit & MTLSharedEvent Overhead",
            "",
        ])
        if mo_failed:
            lines.append(f"- **FAILED**: `{_section_failure_summary(mo)}`")
            lines.append("")
        if isinstance(mo, dict) and mo.get("available"):
            scb = mo.get("single_cb_wait_ms", {}) if isinstance(mo.get("single_cb_wait_ms"), dict) else {}
            pcb = mo.get("pipelined_16cb_amortized_ms", {}) if isinstance(mo.get("pipelined_16cb_amortized_ms"), dict) else {}
            sev = mo.get("shared_event_gpu_to_cpu_ms", {}) if isinstance(mo.get("shared_event_gpu_to_cpu_ms"), dict) else {}
            lines.extend([
                f"- Single CB waitUntilCompleted median: `{_fmt_num(scb.get('median'), '.4f')} ms` "
                f"(p10 `{_fmt_num(scb.get('p10'), '.4f')}`, p90 `{_fmt_num(scb.get('p90'), '.4f')}`)",
                f"- Pipelined 16 CB amortized median: `{_fmt_num(pcb.get('median'), '.4f')} ms`",
                f"- MTLSharedEvent GPU->CPU notify median: `{_fmt_num(sev.get('median'), '.4f')} ms`",
                "",
            ])

    # 5. SLC Handoff
    slc_sec = results.get("slc_handoff", {})
    slc_recs = slc_sec.get("records") if isinstance(slc_sec, dict) and isinstance(slc_sec.get("records"), list) else []
    slc_failed = "slc_handoff" in results and _section_failed(slc_sec)
    if slc_recs or slc_failed:
        lines.extend([
            "## 5. Shared Memory SLC Handoff Curve",
            "",
        ])
        if slc_failed:
            lines.append(f"- **FAILED**: `{_section_failure_summary(slc_sec)}`")
            lines.append("")
        if slc_recs:
            lines.extend([
                "| Size (MB) | GPU Exec Warm (ms / GB/s) | GPU Exec Cold (ms / GB/s) | CPU Read Warm (ms / GB/s) | CPU Read Cold (ms / GB/s) |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in slc_recs:
                if not isinstance(r, dict):
                    lines.append(f"| N/A | MALFORMED (`{type(r).__name__}`) | N/A | N/A | N/A |")
                    continue
                if ("status" in r and r.get("status") != "ok") or r.get("error"):
                    err_txt = r.get("error") or r.get("status", "error")
                    lines.append(f"| {_fmt_num(r.get('size_mb'), '.1f')} | FAILED (`{err_txt}`) | N/A | N/A | N/A |")
                    continue
                has_exec = "gpu_read_exec_ms" in r and "gpu_read_exec_gbps" in r
                has_cold_g = "gpu_read_cold_exec_ms" in r and "gpu_read_cold_gbps" in r
                has_cold_c = "cpu_read_cold_ms" in r and "cpu_read_cold_gbps" in r
                g_warm_str = (
                    f"{_fmt_num(r.get('gpu_read_exec_ms'), '.4f')} / {_fmt_num(r.get('gpu_read_exec_gbps'), '.2f')}"
                    if has_exec
                    else f"N/A (legacy wall: {_fmt_num(r.get('gpu_read_after_cpu_write_ms'), '.4f')} / {_fmt_num(r.get('gpu_read_gbps'), '.2f')})"
                )
                g_cold_str = (
                    f"{_fmt_num(r.get('gpu_read_cold_exec_ms'), '.4f')} / {_fmt_num(r.get('gpu_read_cold_gbps'), '.2f')}"
                    if has_cold_g
                    else "N/A"
                )
                c_cold_str = (
                    f"{_fmt_num(r.get('cpu_read_cold_ms'), '.4f')} / {_fmt_num(r.get('cpu_read_cold_gbps'), '.2f')}"
                    if has_cold_c
                    else "N/A"
                )
                lines.append(
                    f"| {_fmt_num(r.get('size_mb'), '.1f')} | {g_warm_str} | {g_cold_str} | "
                    f"{_fmt_num(r.get('cpu_read_after_gpu_write_ms'), '.4f')} / {_fmt_num(r.get('cpu_read_gbps'), '.2f')} | {c_cold_str} |"
                )
            lines.append("")

    # 6. AGX ALU Ratios
    alu_sec = results.get("agx_alu", {})
    alu_recs = alu_sec.get("records") if isinstance(alu_sec, dict) and isinstance(alu_sec.get("records"), list) else []
    alu_failed = "agx_alu" in results and _section_failed(alu_sec)
    if alu_recs or alu_failed:
        lines.extend([
            "## 6. Apple AGX ALU Instruction Throughput (`MTLMathModeSafe`)",
            "",
        ])
        if alu_failed:
            lines.append(f"- **FAILED**: `{_section_failure_summary(alu_sec)}`")
            lines.append("")
        if alu_recs:
            lines.extend([
                "| Operation | Median (ms) | `GInst/s` | `Arith GOPS/GFLOPS` | Rel. Inst to `fp32_fma` |",
                "| --- | ---: | ---: | ---: | ---: |",
            ])
            for r in alu_recs:
                if not isinstance(r, dict):
                    lines.append(f"| MALFORMED (`{type(r).__name__}`) | N/A | N/A | N/A | N/A |")
                    continue
                if ("status" in r and r.get("status") != "ok") or r.get("error"):
                    err_txt = r.get("error") or r.get("status", "error")
                    lines.append(f"| `{r.get('op', 'N/A')}` | FAILED (`{err_txt}`) | N/A | N/A | N/A |")
                    continue
                ginst = r.get("ginst_s", r.get("gops"))
                ginst_str = _fmt_num(ginst, ".2f")
                agops = r.get("arith_gops")
                agops_str = _fmt_num(agops, ".2f")
                rel_i = r.get("rel_inst_to_fp32_fma", r.get("rel_to_fp32_fma"))
                rel_str = f"{_fmt_num(rel_i, '.3f')}x" if rel_i is not None and _fmt_num(rel_i, ".3f") != "N/A" else "N/A"
                lines.append(f"| `{r.get('op', 'N/A')}` | {_fmt_num(r.get('median_ms'), '.3f')} | {ginst_str} | {agops_str} | {rel_str} |")
            lines.append("")

    # 7. MPP MatMul2d
    mm = results.get("matmul2d", {})
    mm_dict = mm if isinstance(mm, dict) else {}
    mm_failed = "matmul2d" in results and _section_failed(mm)
    lines.extend([
        "## 7. MPP `matmul2d` Probe & Benchmarks",
        "",
        f"- Device: `{mm_dict.get('device', 'N/A')}`",
    ])
    if mm_failed:
        lines.append(f"- **FAILED**: `{_section_failure_summary(mm)}`")
    raw_kernels = mm_dict.get("kernels")
    if isinstance(raw_kernels, list) and raw_kernels:
        lines.extend([
            "",
            "| Kernel | Compiled | Verified | Sample Sweeps (M×N×K: ms / TOPS) |",
            "| --- | --- | --- | --- |",
        ])
        for k in raw_kernels:
            if not isinstance(k, dict):
                lines.append(f"| MALFORMED (`{type(k).__name__}`) | false | - | invalid kernel entry |")
                continue
            if k.get("compiled") is not True:
                detail = k.get("status", "failed")
                lines.append(f"| `{k.get('name', 'N/A')}` | false | - | {detail} |")
            else:
                sw_parts: list[str] = []
                raw_sweeps = k.get("sweeps")
                if isinstance(raw_sweeps, list):
                    for s in raw_sweeps:
                        if not isinstance(s, dict):
                            sw_parts.append(f"MALFORMED ({type(s).__name__})")
                            continue
                        if ("status" in s and s.get("status") != "ok") or s.get("ok") is False or s.get("error"):
                            err_txt = s.get("error") or s.get("status", "error")
                            sw_parts.append(f"{s.get('M')}×{s.get('N')}×{s.get('K')}: FAILED ({err_txt})")
                        else:
                            sw_parts.append(
                                f"{s.get('M')}×{s.get('N')}×{s.get('K')}: "
                                f"{_fmt_num(s.get('median_ms'), '.2f')}ms ({_fmt_num(s.get('tops'), '.2f')} TOPS)"
                            )
                elif raw_sweeps is not None:
                    sw_parts.append(f"MALFORMED sweeps ({type(raw_sweeps).__name__})")
                ver_str = str(k.get("verified"))
                if k.get("verify_error"):
                    ver_str += f" (error: {k['verify_error']})"
                lines.append(f"| `{k.get('name', 'N/A')}` | true | {ver_str} | {'; '.join(sw_parts)} |")
    probe = mm_dict.get("int8_overflow_probe")
    if isinstance(probe, list) and probe:
        lines.extend([
            "",
            "### INT8 Overflow Boundary Probe (`-128 * -128`)",
            "",
            "| K | Expected `int64` | Observed `int32` | Behavior |",
            "| ---: | ---: | ---: | --- |",
        ])
        for p in probe:
            if not isinstance(p, dict):
                lines.append(f"| N/A | N/A | N/A | `malformed ({type(p).__name__})` |")
                continue
            obs = p.get("observed_i32")
            obs_str = "N/A" if obs is None else str(obs)
            beh = p.get("behavior", "error" if p.get("error") else "N/A")
            lines.append(f"| {p.get('K', 'N/A')} | {p.get('expected_i64', 'N/A')} | {obs_str} | `{beh}` |")
    lb_probe = mm_dict.get("int8_lowbit_probe")
    if isinstance(lb_probe, list) and lb_probe:
        lines.extend([
            "",
            "### INT8 Low-Bit (>2^24) & Mixed-Sign Probe",
            "",
            "| Case | K | Expected `int64` | Observed `int32[0]` | Max Abs Err | All Exact |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ])
        for p in lb_probe:
            if not isinstance(p, dict):
                lines.append(f"| `malformed ({type(p).__name__})` | N/A | N/A | N/A | N/A | `False` |")
                continue
            obs0 = p.get("observed_i32_0")
            merr = p.get("max_abs_err")
            lines.append(
                f"| `{p.get('case', 'N/A')}` | {p.get('K', 'N/A')} | {p.get('expected_i64', 'N/A')} | "
                f"{'N/A' if obs0 is None else obs0} | {'N/A' if merr is None else merr} | `{p.get('all_exact')}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run Phase 0 microbenchmarks")
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--mode", choices=["all", "cpu", "metal"], default="all")
    parser.add_argument("--merge", action="store_true", help="Merge into existing results JSON")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    if "OPENBLAS_DYLIB" not in env or not env["OPENBLAS_DYLIB"]:
        try:
            import glob
            import scipy_openblas32
            libs = glob.glob(os.path.join(scipy_openblas32.get_lib_dir(), "*.dylib"))
            if libs:
                env["OPENBLAS_DYLIB"] = libs[0]
        except Exception:
            pass

    qflag = ["--quick"] if args.quick else []

    fp = get_fingerprint(args.build_dir, env)
    brand = str(fp.get("cpu_brand", fp.get("machdep.cpu.brand_string", "apple_silicon"))).lower()
    prefix = "m5" if "m5" in brand else ("m2" if "m2" in brand else "host")
    suffix = "_quick" if args.quick else ""
    json_path = args.out_dir / f"{prefix}_phase0_results{suffix}.json"
    md_path = args.out_dir / f"{prefix}_phase0_summary{suffix}.md"

    executed_sections = (
        CPU_SECTIONS if args.mode == "cpu"
        else (METAL_SECTIONS if args.mode == "metal" else ALL_SECTIONS)
    )

    if args.merge:
        _load_merge_archive(json_path, fp, executed_sections, args.quick)

    git_sha = _git_sha()
    results = {
        "fingerprint": fp,
        "git_sha": git_sha,
        "protocol": {"mode": args.mode, "quick": args.quick, "merge": args.merge},
    }

    if args.mode in ("all", "cpu"):
        results["cpu_blas"] = run_json_bin(args.build_dir / "bench_cpu_blas", qflag, env)
        results["cpu_neon_fp64"] = run_json_bin(args.build_dir / "bench_cpu_neon_fp64", qflag, env)
        results["cpu_encode"] = run_json_bin(args.build_dir / "bench_cpu_encode", qflag, env)

    if args.mode in ("all", "metal"):
        results["metal_overhead"] = run_json_bin(args.build_dir / "bench_metal_overhead", [], env)
        results["slc_handoff"] = run_json_bin(args.build_dir / "bench_slc_handoff", qflag, env)
        results["agx_alu"] = run_json_bin(args.build_dir / "bench_agx_alu", qflag, env)
        results["matmul2d"] = run_json_bin(args.build_dir / "bench_matmul2d", qflag, env)

    # Keep the lock file in place so every publisher locks the same inode, even
    # as the reports are replaced. Sampling can run concurrently with publication.
    with archive_lock(json_path.with_name(f".{json_path.name}.lock")):
        existing = _load_merge_archive(json_path, fp, executed_sections, args.quick) if args.merge else {}
        preserved_sections = [sec for sec in ALL_SECTIONS if sec in existing and sec not in executed_sections]
        results = {**{sec: existing[sec] for sec in preserved_sections}, **results}
        provenance = _preserved_provenance(existing, preserved_sections, args.quick)
        for sec in executed_sections:
            provenance[sec] = {"fingerprint": fp, "git_sha": git_sha, "quick": args.quick}
        results["section_provenance"] = provenance

        if "cpu_blas" in results:
            cpu_provenance = provenance["cpu_blas"]
            max_n = 2048 if args.quick else 8192
            if not args.quick and "cpu_blas" in preserved_sections:
                max_n = _preserved_cpu_blas_max_n(results["cpu_blas"], cpu_provenance, existing.get("protocol"))
            cpu_provenance["accelerate_max_n"] = max_n
            results["cpu_blas"] = _validate_cpu_blas(results["cpu_blas"], max_n=max_n)
        present_sections = [sec for sec in ALL_SECTIONS if sec in results]
        failed_all = [sec for sec in present_sections if _section_failed(results[sec])]
        results["failed_benchmarks"] = failed_all
        if not failed_all:
            results["status"] = "ok"
        elif len(failed_all) == len(present_sections):
            results["status"] = "failed"
        else:
            results["status"] = "partial"

        sanitized = _sanitize_json(results)
        json_text = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
        md_text = render_phase0_markdown(sanitized)
        write_report_pair(json_path, json_text, md_path, md_text, lock_held=True)
    print(f"Wrote {json_path} and {md_path}")
    failed_requested = [sec for sec in failed_all if sec in executed_sections]
    if failed_requested:
        print(f"Phase 0 benchmark failures: {', '.join(failed_requested)}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.setdefault("OZAKI_RESOURCE_PROFILE", "performance")
    main()
