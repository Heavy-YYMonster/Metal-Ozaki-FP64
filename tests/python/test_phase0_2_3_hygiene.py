"""Regression tests for Phase 0/2/3 runners, telemetry, report hygiene, and Phase 0 C benchmarks."""

from __future__ import annotations

import argparse
import ast
import errno
import fcntl
from fractions import Fraction
import importlib.util
import io
import json
import math
import os
from pathlib import Path
from select import select
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

import _atomic_io
import run_phase0
import run_phase2_acceptance
import run_phase3
import run_phase3_reference
import run_phase3_report
import run_phase3_telemetry as telem
import spectrum


pytestmark = pytest.mark.archive
REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_PYTHONPATH = os.pathsep.join(str(REPO_ROOT / path) for path in ("wrappers/python", "tools/bench"))


def _phase0_success(path, args, env):
    sizes = (256, 512, 1024, 2048) if "--quick" in args else (256, 512, 1024, 2048, 4096, 8192)
    return {
        "status": "ok",
        "records": [
            {"backend": "accelerate", "threads_cfg": cfg, "n": size, "median_ms": 1.0}
            for cfg in ("default", "1", "max")
            for size in sizes
        ] if path.name == "bench_cpu_blas" else [],
    }


def _strict_loads(text: str):
    def _reject_constant(token: str):
        raise ValueError(f"Non-RFC-8259 JSON constant: {token}")

    return json.loads(text, parse_constant=_reject_constant)


def _load_precision_script():
    script_path = REPO_ROOT / "benchmarks" / "phase3" / "check_precision.py"
    spec = importlib.util.spec_from_file_location("check_precision_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Zero bare assert statements across owned production Python files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "tools/bench/run_phase3_telemetry.py",
        "tools/bench/run_phase3_report.py",
        "tools/bench/run_phase3_reference.py",
        "tools/bench/run_phase3.py",
        "tools/bench/run_phase2_acceptance.py",
        "tools/bench/run_phase0.py",
        "tools/bench/spectrum.py",
        "benchmarks/phase3/check_precision.py",
    ],
)
def test_no_bare_asserts_in_production_python(rel_path: str):
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"Bare assert found in {rel_path} at lines {asserts}"


def test_build_manifest_matches_default_make_sources_and_flags():
    manifest = _strict_loads((REPO_ROOT / "build_manifest.json").read_text(encoding="utf-8"))
    groups = {"csrc_strict", "csrc_rest", "sme_asm", "metal_objs", "interpose_sources"}
    assert set(manifest) == groups | {"phase678_strict_objs"}
    expected = {path for group in groups for path in manifest[group]}
    assert len(expected) == sum(len(manifest[group]) for group in groups)
    strict_metal = set(manifest["phase678_strict_objs"])
    assert strict_metal <= set(manifest["metal_objs"])

    output = subprocess.check_output(["make", "-Bn", "all"], cwd=REPO_ROOT, text=True)
    assert "archive/" not in output and "tools/bench/" not in output
    compiled = {}
    for line in output.splitlines():
        if not line.startswith(("clang ", "clang++ ")):
            continue
        argv = shlex.split(line)
        if "-DOZAKI_ENABLE_TEST_HOOKS" in argv or "-DOZAKI_SME_ABI_TEST" in argv:
            continue
        for source in argv:
            if source.startswith("csrc/") and Path(source).suffix in {".c", ".S", ".mm"}:
                assert source not in compiled
                compiled[source] = argv

    assert set(compiled) == expected
    for path in manifest["csrc_strict"] + manifest["metal_objs"] + manifest["interpose_sources"]:
        assert "-ffp-contract=off" in compiled[path], path
    for path in manifest["csrc_rest"]:
        assert "-ffp-contract=off" not in compiled[path], path
    assert {path for path in manifest["metal_objs"] if "-Werror" in compiled[path]} == strict_metal


# ---------------------------------------------------------------------------
# 2. run_phase3_telemetry.py regressions
# ---------------------------------------------------------------------------


def test_mactop_sample_guards_non_dict_bool_overflow_and_metricless():
    # Truly empty / corrupt frames without power metrics, valid thermal_state, or valid timestamp are dropped.
    assert telem._mactop_sample({}) == {}
    assert telem._mactop_sample({"soc_metrics": None}) == {}
    assert telem._mactop_sample({"soc_metrics": ["bad"]}) == {}
    assert telem._mactop_sample({"soc_metrics": {"cpu_power": True, "gpu_power": False}}) == {}
    assert telem._mactop_sample({"soc_metrics": {}, "timestamp": "", "thermal_state": "   "}) == {}
    assert telem._mactop_sample({"soc_metrics": {}, "timestamp": float("nan")}) == {}
    assert telem._mactop_sample({"soc_metrics": {}, "timestamp": True}) == {}

    # Frames with valid timestamp or thermal_state are preserved even when power metrics are absent/corrupt,
    # so missing-power frames count against window coverage and preserve thermal state.
    assert telem._mactop_sample({"soc_metrics": None, "timestamp": "2026-01-01T00:00:00Z"}) == {
        "timestamp": "2026-01-01T00:00:00Z"
    }
    assert telem._mactop_sample({"soc_metrics": ["bad"], "thermal_state": "Nominal"}) == {
        "thermal_pressure_level": "nominal"
    }
    assert telem._mactop_sample({"soc_metrics": {}, "timestamp": "t0", "thermal_state": "Serious"}) == {
        "thermal_pressure_level": "serious",
        "timestamp": "t0",
    }
    assert telem._mactop_sample({
        "soc_metrics": {
            "cpu_power": 1e306,
            "gpu_power": float("inf"),
            "ane_power": float("nan"),
            "dram_power": -2.5,
            "total_power": 10**400,
        },
        "timestamp": "t1",
    }) == {"timestamp": "t1"}

    good = telem._mactop_sample({
        "soc_metrics": {
            "cpu_power": 1.5,
            "gpu_power": 1e306,  # overflows * 1000 -> dropped
            "system_power": 10.0,
            "total_power": 15.0,
        },
        "thermal_state": "Nominal",
        "timestamp": "t2",
    })
    assert good == {
        "cpu_mw": 1500.0,
        "system_mw": 10000.0,
        "total_mw": 15000.0,
        "thermal_pressure_level": "nominal",
        "timestamp": "t2",
    }

    # Exact 3-frame regression: [12W, {missing power, thermal=Serious, timestamp=t1}, 16W].
    # Missing-power frame MUST be retained for coverage and thermal state, never dropped to inflate 100% coverage.
    three_frame_stream = io.StringIO(
        json.dumps({"soc_metrics": {"cpu_power": 2.0, "system_power": 10.0, "total_power": 12.0}, "timestamp": "t0"}) + "\n"
        + json.dumps({"soc_metrics": {}, "timestamp": "t1", "thermal_state": "Serious"}) + "\n"
        + json.dumps({"soc_metrics": {"cpu_power": 2.0, "system_power": 14.0, "total_power": 16.0}, "timestamp": "t2"}) + "\n"
    )

    class FakeProc:
        def __init__(self, stream):
            self.stdout = stream

    res = {"samples": []}
    telem._read_power(FakeProc(three_frame_stream), "mactop", res)
    assert len(res["samples"]) == 3
    summary = telem.summarize_power_window(
        {"source": "mactop", "source_version": telem.MACTOP_POWER_SOURCE_VERSION, "samples": res["samples"]},
        window_gflops=140.0,
    )
    assert summary["status"] == "unavailable"
    assert summary["partial_coverage"] is True
    assert summary["whole_machine_sample_count"] == 2
    assert summary["whole_machine_confirmed_ratio"] == pytest.approx(2.0 / 3.0)
    assert summary["whole_machine_confirmed_mean_w"] == pytest.approx(14.0)
    assert summary["whole_machine_confirmed_gflops_per_w"] == pytest.approx(10.0)
    assert summary["thermal_state_counts"] == {"serious": 1}
    assert "whole_machine_gflops_per_w" not in summary
    assert "mean_whole_machine_w" not in summary

    # Full-coverage stream sets partial_coverage=False and status="measured" (while truly empty lines are ignored).
    full_stream = io.StringIO(
        json.dumps({"soc_metrics": None}) + "\n"
        + json.dumps({"soc_metrics": {"cpu_power": 1.0, "system_power": 9.0, "total_power": 10.0}, "timestamp": "t0"}) + "\n"
    )
    res_full = {"samples": []}
    telem._read_power(FakeProc(full_stream), "mactop", res_full)
    assert len(res_full["samples"]) == 1
    summary_full = telem.summarize_power_window(
        {"source": "mactop", "source_version": telem.MACTOP_POWER_SOURCE_VERSION, "samples": res_full["samples"]},
        window_gflops=100.0,
    )
    assert summary_full["status"] == "measured"
    assert summary_full["partial_coverage"] is False
    assert summary_full["whole_machine_gflops_per_w"] == pytest.approx(10.0)


def test_summarize_power_window_emits_none_instead_of_inf_on_efficiency_overflow():
    samples = [
        {
            "cpu_mw": 1e-6,
            "gpu_mw": 0.0,
            "system_mw": 5e-7,
            "total_mw": 1e-6,
        }
    ]
    power = {
        "source": "mactop",
        "source_version": telem.MACTOP_POWER_SOURCE_VERSION,
        "samples": samples,
    }
    summary = telem.summarize_power_window(power, window_gflops=1e308)
    assert summary["status"] == "measured"
    assert summary["whole_machine_gflops_per_w"] is None
    assert summary["whole_machine_confirmed_gflops_per_w"] is None
    assert summary["soc_package_gflops_per_w"] is None
    dumped = json.dumps(summary, allow_nan=False)
    assert _strict_loads(dumped)["whole_machine_gflops_per_w"] is None


def test_power_window_fetches_version_before_spawn_and_cleans_up_on_error(monkeypatch):
    events: list[str] = []

    monkeypatch.setattr(telem.shutil, "which", lambda name: "/fake/mactop" if name == "mactop" else None)

    def boom_version(args, timeout=10):
        events.append("version")
        raise RuntimeError("version probe interrupted")

    def fail_if_popen(*args, **kwargs):
        events.append("popen")
        raise AssertionError("Popen must not run before mactop --version succeeds")

    monkeypatch.setattr(telem, "command_text", boom_version)
    monkeypatch.setattr(telem.subprocess, "Popen", fail_if_popen)
    with pytest.raises(RuntimeError, match="version probe interrupted"):
        with telem.power_window(True):
            pass
    assert events == ["version"]

    # Now test clean shutdown + bounded join + stdout close when body raises.
    class FakeStdout:
        def __init__(self):
            self.closed = False

        def __iter__(self):
            return iter([])

        def read(self):
            return ""

        def close(self):
            self.closed = True
            events.append("stdout_close")

    class FakePopen:
        def __init__(self, *args, **kwargs):
            events.append("popen")
            self.stdout = FakeStdout()
            self.returncode = None
            self.terminated = False

        def wait(self, timeout=None):
            if not self.terminated:
                raise subprocess.TimeoutExpired(cmd="mactop", timeout=timeout)
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            events.append("terminate")

        def kill(self):
            self.terminated = True
            events.append("kill")

    events.clear()
    join_timeouts: list[float | None] = []
    real_join = telem.Thread.join

    def tracked_join(self, timeout=None):
        join_timeouts.append(timeout)
        return real_join(self, timeout=timeout)

    monkeypatch.setattr(telem, "command_text", lambda args, timeout=10: "mactop v2.1.6")
    monkeypatch.setattr(telem.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(telem.Thread, "join", tracked_join)

    with pytest.raises(ValueError, match="workload failed"):
        with telem.power_window(True) as p:
            assert p["source"] == "mactop"
            assert p["source_version"] == "v2.1.6"
            raise ValueError("workload failed")

    assert "terminate" in events
    assert "stdout_close" in events
    assert join_timeouts and join_timeouts[-1] is not None and join_timeouts[-1] <= 2.0


@pytest.mark.parametrize("target_exists", [False, True])
def test_write_atomic_cleans_up_temp_file_on_write_failure(tmp_path, target_exists):
    target = tmp_path / "report.json"
    if target_exists:
        target.write_text("old report\n", encoding="utf-8")

    with pytest.raises(UnicodeEncodeError):
        telem.write_atomic(target, "\ud800")

    assert list(tmp_path.iterdir()) == ([target] if target_exists else [])
    if target_exists:
        assert target.read_text(encoding="utf-8") == "old report\n"


# ---------------------------------------------------------------------------
# 3. run_phase3_report.py, run_phase3_reference.py, run_phase3.py regressions
# ---------------------------------------------------------------------------


def test_phase3_report_protocol_numerics_describe_and_phase0_guards(tmp_path):
    base_result = {
        "fingerprint": {"cpu_brand": "Apple M5 Pro"},
        "protocol": {"quick": False, "batches": 2, "samples": 3},
        "commands": [],
    }
    assert run_phase3_report._power_protocol_reason(base_result) != []
    base_result.pop("commands")
    assert run_phase3_report._power_protocol_reason(base_result) != []
    base_result["commands"] = [{"power_source": "AC Power", "low_power_mode": False}]
    assert run_phase3_report._power_protocol_reason(base_result) == []

    # _describe must reject bool, np.bool_, NaN, Inf, <= 0 without crashing np.quantile
    for bad in (True, False, np.bool_(True), float("nan"), float("inf"), 0.0, -3.0, "1.0"):
        assert run_phase3_report._describe([{"native_ms": bad}], "native_ms") is None
    valid_desc = run_phase3_report._describe(
        [{"native_ms": 10.0}, {"native_ms": 20.0}, {"native_ms": 30.0}], "native_ms"
    )
    assert valid_desc is not None and valid_desc["median_ms"] == pytest.approx(20.0)

    # _phase0_scaled_ms rejects bool & non-positive & non-finite
    for bad in (True, False, np.bool_(True), 0.0, -1.0, float("nan"), float("inf")):
        assert run_phase3_report._phase0_scaled_ms({"status": "measured", "median_ms": bad}, 14) is None
    assert run_phase3_report._phase0_scaled_ms({"status": "measured", "median_ms": 2.0}, True) is None
    assert run_phase3_report._phase0_scaled_ms({"status": "measured", "median_ms": 2.0}, 14) == pytest.approx(28.0)

    # summarize_gates must fail numerics when fraction.mismatch_count != 0 even if status == "passed"
    fp = {"cpu_brand": "Apple M5 Pro"}
    variant_row = {
        "status": "measured",
        "options": {"name": "full_cpu_scale", "scale_mode": 0, "s": 14, "panel_rows": 0, "slots": 1, "k_block_size": 0},
        "samples": [{"native_ms": 10.0}],
        "same_scale_group_bits_match": True,
        "fraction": {"status": "passed", "mismatch_count": 2},
    }
    report_data = {
        "fingerprint": fp,
        "protocol": {"quick": False, "batches": 2, "samples": 3},
        "commands": [{"power_source": "AC Power", "low_power_mode": False}],
        "sections": {
            "timing": {
                "4096": {
                    "variants": {"full_cpu_scale": variant_row},
                    "matrix_replay": {},
                }
            },
            "cpu": {},
        },
    }
    gates = run_phase3_report.summarize_gates(report_data)
    assert gates["numerics"]["status"] == "failed"
    assert gates["numerics"]["failures"] == ["full_cpu_scale"]
    assert gates["numerics"]["verified_variant_count"] == 0
    assert run_phase3_report.select_best(report_data["sections"]["timing"]["4096"]) is None

    # phase0_peak rejects bool/non-finite/missing median_ms and tops
    host_fp = {
        "cpu_brand": "Apple M5 Pro",
        "mem_bytes": 64 * 1024**3,
        "macos_build": "26A1",
        "sdk_version": "26.0",
        "clang_version": "clang-21",
        "metal": {"name": "Apple M5 Pro", "gpu_core_count": 20},
    }
    p0_path = tmp_path / "phase0.json"
    bad_archive = {
        "fingerprint": host_fp,
        "matmul2d": {
            "device": "Apple M5 Pro",
            "kernels": [
                {
                    "name": "int8_nt_128x64_4sg",
                    "verified": True,
                    "sweeps": [
                        {"M": 4096, "N": 4096, "K": 4096, "tops": True, "median_ms": 1.0},
                        {"M": 4096, "N": 4096, "K": 4096, "tops": 50.0, "median_ms": True},
                        {"M": 4096, "N": 4096, "K": 4096, "tops": 50.0, "median_ms": 0.0},
                        {"M": 4096, "N": 4096, "K": 4096, "tops": 50.0},
                    ],
                }
            ],
        },
    }
    p0_path.write_text(json.dumps(bad_archive), encoding="utf-8")
    assert run_phase3_report.phase0_peak(p0_path, host_fp)["status"] == "unavailable"

    bad_archive["matmul2d"]["kernels"][0]["sweeps"].append(
        {"M": 4096, "N": 4096, "K": 4096, "tops": 42.5, "median_ms": 3.2}
    )
    p0_path.write_text(json.dumps(bad_archive), encoding="utf-8")
    peak = run_phase3_report.phase0_peak(p0_path, host_fp)
    assert peak["status"] == "measured"
    assert peak["tops"] == pytest.approx(42.5)
    assert peak["median_ms"] == pytest.approx(3.2)


def test_phase3_reference_ulp_nan_ncpu_none_and_nonfinite_checksum(monkeypatch):
    # _ulp_distance(NaN, NaN) must NOT return 0
    nan_dist = run_phase3_reference._ulp_distance(float("nan"), float("nan"))
    assert nan_dist == (1 << 64) - 1
    assert run_phase3_reference._ulp_distance(float("nan"), 0.0) == (1 << 64) - 1
    assert run_phase3_reference._ulp_distance(0.0, float("nan")) == (1 << 64) - 1
    assert run_phase3_reference._ulp_distance(0.0, -0.0) == 0
    assert run_phase3_reference._ulp_distance(1.0, math.nextafter(1.0, 2.0)) == 1

    # _safe_ncpu handles None / bool / invalid strings cleanly
    assert run_phase3_reference._safe_ncpu({"ncpu": None}) == 1
    assert run_phase3_reference._safe_ncpu({"ncpu": True}) == 1
    assert run_phase3_reference._safe_ncpu({"ncpu": "invalid"}) == 1
    assert run_phase3_reference._safe_ncpu({"ncpu": -4}) == 1
    assert run_phase3_reference._safe_ncpu({"ncpu": 12}) == 12
    assert run_phase3_reference._safe_ncpu({"hw.ncpu": "8"}) == 8

    # cpu_benchmarks with ncpu=None does not raise TypeError
    seen_threads: list[int | None] = []

    class FakeCpuBlas:
        def __init__(self, backend: str, path: str, threads: int | None = None):
            seen_threads.append(threads)
            self.backend = backend

        def measure(self, a, b, **kwargs):
            return {"backend": self.backend, "status": "measured", "samples": [], "power": {"status": "disabled"}}

    real_cpu_blas = run_phase3_reference.CpuBlas
    monkeypatch.setenv("OPENBLAS_DYLIB", "/fake/libopenblas.dylib")
    with monkeypatch.context() as m:
        m.setattr(run_phase3_reference, "CpuBlas", FakeCpuBlas)
        a = np.ones((2, 2), dtype=np.float64)
        recs = run_phase3_reference.cpu_benchmarks(
            a, a, {"ncpu": None}, batches=1, samples=1, warmups=0, measure_power=False
        )
    assert len(recs) == 2
    assert seen_threads == [None, 1]

    # CpuBlas.measure sanitizes non-finite c[0, 0] to None
    blas = object.__new__(real_cpu_blas)
    blas.metadata = {"backend": "Fake"}

    def write_nan_gemm(*args):
        c_ptr = args[12]
        c_ptr[0] = float("nan")

    blas.function = write_nan_gemm
    rec = blas.measure(a, a, batches=1, samples=1, warmups=0, measure_power=False)
    assert rec["checksum_c00"] is None
    _strict_loads(json.dumps(rec, allow_nan=False))


def test_phase3_runner_positive_ms_context_close_and_sustained_guards(monkeypatch):
    for bad in (True, False, np.bool_(True), 0, -0.5, float("nan"), float("inf")):
        assert run_phase3._positive_ms(bad) is None
    assert run_phase3._positive_ms(1.5) == pytest.approx(1.5)

    ctx_events: list[str] = []

    class FakeCtx:
        def __enter__(self):
            ctx_events.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            ctx_events.append("exit")
            return False

    monkeypatch.setattr(run_phase3, "MetalContext", FakeCtx)
    monkeypatch.setattr(
        run_phase3,
        "memory_for_8192",
        lambda ctx, shape, fp, v: {"status": "skipped", "reasons": ["insufficient ram"]},
    )
    opts = argparse.Namespace(
        build_dir=Path("build"),
        warmups=0,
        batches=1,
        samples=1,
        sustain_seconds=1e-10,
        no_power=True,
    )
    skipped = run_phase3.run_shape("8192", opts, {})
    assert skipped["status"] == "skipped"
    assert ctx_events == ["enter", "exit"]

    # run_sustained executes >=1 call even with constant perf_counter_ns (elapsed == 0.0)
    ctx_events.clear()
    calls = 0

    def fake_unprofiled(ctx, a, b, variant):
        nonlocal calls
        calls += 1
        return {"native_ms": 1.25, "python_ms": 1.5}, {"panel_rows": 0}

    monkeypatch.setattr(run_phase3, "_unprofiled", fake_unprofiled)
    monkeypatch.setattr(run_phase3, "perf_counter_ns", lambda: 1_000_000_000)
    monkeypatch.setattr(run_phase3, "memory_snapshot", lambda: {"vm_stat": {}})
    monkeypatch.setattr(run_phase3, "get_fingerprint", lambda build_dir, env: {"metal": {}})

    res = run_phase3.run_sustained(opts, run_phase3.Variant("full_cpu_scale"), (4, 4, 4))
    assert ctx_events == ["enter", "exit"]
    assert calls == 1
    assert res["status"] == "measured"
    assert res["actual"] == {"panel_rows": 0}
    assert res["elapsed_seconds"] == 0.0
    assert res["gflops"] is None
    _strict_loads(json.dumps(res, allow_nan=False))


# ---------------------------------------------------------------------------
# 4. run_phase2_acceptance.py, run_phase0.py, spectrum.py, check_precision.py
# ---------------------------------------------------------------------------


def test_phase2_acceptance_rejects_inf_bool_and_malformed_json(tmp_path):
    fp = {
        "cpu_brand": "Apple M2",
        "mem_bytes": 24 * 1024**3,
        "macos_build": "26C",
        "clang_version": "clang-21",
    }
    p0 = tmp_path / "phase0.json"

    # Malformed JSON / wrong root type / missing keys
    p0.write_text("{not valid json", encoding="utf-8")
    data = {
        "device": "Apple M2",
        "fingerprint": fp,
        "gate2_single_mod_4096": {"raw_tops": 2.7, "mod_u8_tops": 2.5},
    }
    assert run_phase2_acceptance.phase0_comparison(data, p0)["passed"] is None

    p0.write_text("[]", encoding="utf-8")
    assert run_phase2_acceptance.phase0_comparison(data, p0)["passed"] is None

    p0.write_text(json.dumps({"fingerprint": fp, "matmul2d": None}), encoding="utf-8")
    assert run_phase2_acceptance.phase0_comparison(data, p0)["passed"] is None

    # Archive with bool/non-finite/non-positive tops only -> no valid peak
    bad_peaks_archive = {
        "fingerprint": fp,
        "matmul2d": {
            "device": "Apple M2",
            "kernels": [
                {
                    "name": "int8_nt_128x64_4sg",
                    "verified": True,
                    "sweeps": [
                        {"M": 4096, "N": 4096, "K": 4096, "tops": True},
                        {"M": 4096, "N": 4096, "K": 4096, "tops": 0},
                        {"M": 4096, "N": 4096, "K": 4096, "tops": -2.0},
                    ],
                }
            ],
        },
    }
    p0.write_text(json.dumps(bad_peaks_archive), encoding="utf-8")
    assert run_phase2_acceptance.phase0_comparison(data, p0)["passed"] is None

    # Valid Phase 0 peak, invalid raw_tops (inf, nan, bool, np.bool_, <=0) must FAIL Gate 2
    good_archive = {
        "fingerprint": fp,
        "matmul2d": {
            "device": "Apple M2",
            "kernels": [
                {
                    "name": "int8_nt_128x64_4sg",
                    "verified": True,
                    "sweeps": [{"M": 4096, "N": 4096, "K": 4096, "tops": 3.0}],
                }
            ],
        },
    }
    p0.write_text(json.dumps(good_archive), encoding="utf-8")
    for bad_raw in (float("inf"), float("-inf"), float("nan"), 0.0, -1.0, True, False, np.bool_(True), None):
        bad_data = {
            "device": "Apple M2",
            "fingerprint": fp,
            "gate2_single_mod_4096": {"raw_tops": bad_raw, "mod_u8_tops": 2.5},
        }
        gate = run_phase2_acceptance.phase0_comparison(bad_data, p0)
        assert gate["passed"] is False, f"raw_tops={bad_raw!r} must not pass Gate 2"
        assert gate["ratio"] is None
        _strict_loads(json.dumps(run_phase2_acceptance._sanitize_json(gate), allow_nan=False))


def test_run_phase0_sanitizes_nonfinite_and_enforces_allow_nan_false(monkeypatch, tmp_path):
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(
        run_phase0,
        "run_json_bin",
        lambda bin_path, args, env:
            {"records": [{"mode": "1_thread_pcore", "median_ms": 0.0, "gflops": float("inf")}]}
            if bin_path.name == "bench_cpu_neon_fp64" else _phase0_success(bin_path, args, env),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_phase0", "--mode", "cpu", "--out-dir", str(tmp_path), "--build-dir", str(tmp_path)],
    )
    run_phase0.main()
    out_json = tmp_path / "m2_phase0_results.json"
    out_md = tmp_path / "m2_phase0_summary.md"
    parsed = _strict_loads(out_json.read_text(encoding="utf-8"))
    assert parsed["cpu_neon_fp64"]["records"][0]["gflops"] is None
    assert "N/A" in out_md.read_text(encoding="utf-8")


def test_spectrum_sanitizes_nonfinite_and_enforces_allow_nan_false(monkeypatch, tmp_path):
    class FakeLib:
        @staticmethod
        def ozaki_has_mpfr():
            return 0

    monkeypatch.setattr(spectrum, "lib", lambda: FakeLib())
    monkeypatch.setattr(spectrum, "generate_matrix", lambda m, n, dist, phi, seed: np.ones((m, n), dtype=np.float64))
    monkeypatch.setattr(
        spectrum,
        "generate_cancel_pair",
        lambda m, n, k, scale, seed: (np.ones((m, k), dtype=np.float64), np.ones((k, n), dtype=np.float64)),
    )
    monkeypatch.setattr(spectrum, "fraction_matmul_f64", lambda a, b: a @ b)
    monkeypatch.setattr(spectrum, "dgemm_ref", lambda a, b, **kwargs: a @ b)
    monkeypatch.setattr(
        spectrum,
        "compute_metrics",
        lambda a, b, c, ref: {"err_elem": float("nan"), "err_norm": float("inf"), "max_ulp_diff": 0},
    )
    res = spectrum.run_spectrum(n=2, s_list=[14], out_dir=tmp_path, no_mpfr_policy="fraction")
    json_path = tmp_path / "phase1_spectrum.json"
    parsed = _strict_loads(json_path.read_text(encoding="utf-8"))
    assert parsed["distributions"]["uniform"]["native_fp64"]["err_elem"] is None
    assert parsed["distributions"]["uniform"]["native_fp64"]["err_norm"] is None
    assert res["distributions"]["uniform"]["native_fp64"]["err_elem"] is None
    md_text = (tmp_path / "phase1_spectrum.md").read_text(encoding="utf-8")
    assert "N/A" in md_text
    assert "vs Python Fraction (exact):" in md_text
    assert "vs MPFR:" not in md_text


def test_precision_script_sanitizes_nonfinite_and_raises_runtime_error_under_O():
    mod = _load_precision_script()
    c = np.array([[float("nan"), 1.0], [1.0, float("inf")]], dtype=np.float64)
    points = [(0, 0), (1, 1)]
    cache = {
        (0, 0): (Fraction(1), Fraction(1)),
        (1, 1): (Fraction(1), Fraction(1)),
    }
    verified = {
        "max_original_ulp_distance": (1 << 64) - 1,
        "records": [
            {"residues": [1, 2], "quantized_bits": "0x0", "fraction_bits": "0x0"},
            {"residues": [0, 3], "quantized_bits": "0x0", "fraction_bits": "0x0"},
        ],
    }
    metrics = mod.compute_sampled_metrics(c, points, (256, 255), verified, cache)
    assert math.isnan(metrics["err_elem"])
    sanitized = mod._sanitize_json(metrics)
    parsed = _strict_loads(json.dumps(sanitized, allow_nan=False))
    assert parsed["err_elem"] is None
    assert parsed["err_norm"] is None
    assert parsed["max_abs_err"] is None


def test_precision_script_degenerate_mod256_raises_runtime_error(monkeypatch, tmp_path):
    mod = _load_precision_script()

    class FakeCtx:
        active_tile = (32, 32, 1)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def dgemm_phase3(self, a, b, points, **kwargs):
            c = np.full((2, 2), float("nan"), dtype=np.float64)
            return c, {
                "samples": {
                    "mu": [0 for _ in points],
                    "nu": [0 for _ in points],
                    "remainders": [[0] * kwargs["s"] for _ in points],
                }
            }

    monkeypatch.setattr(mod, "MetalContext", FakeCtx)
    monkeypatch.setattr(mod, "get_fingerprint", lambda build_dir, env: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(mod, "memory_for_8192", lambda ctx, shape, dev, cfg: {"status": "ready", "reasons": []})
    monkeypatch.setattr(mod, "generate_inputs", lambda n, dist, seed, cancel_scale=1e-12: (np.ones((n, n)), np.ones((n, n))))
    monkeypatch.setattr(
        mod.subprocess,
        "check_output",
        lambda *args, **kwargs: "deadbeef\n",
    )
    out_json = tmp_path / "prec.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["check_precision.py", "--n", "2", "--s", "14", "--dist", "phi05", "--samples", "4", "--output", str(out_json)],
    )
    with pytest.raises(RuntimeError, match="Degenerate mod-256 audit"):
        mod.main()
    # Even with NaN outputs, JSON written before raising must be strict RFC 8259
    parsed = _strict_loads(out_json.read_text(encoding="utf-8"))
    assert parsed["metrics"]["err_elem"] is None


# ---------------------------------------------------------------------------
# 5. Phase 0 C benchmark binary regressions (when built)
# ---------------------------------------------------------------------------


def test_phase0_neon_omp_threads_and_blas_space_path_and_ilp64(tmp_path):
    env_build = os.environ.get("OZAKI_BUILD_DIR")
    search_dirs = [REPO_ROOT / "build"]
    if env_build:
        search_dirs.append(Path(env_build))

    neon_bin = next((d / "bench_cpu_neon_fp64" for d in search_dirs if (d / "bench_cpu_neon_fp64").is_file()), None)
    if neon_bin is not None:
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        res = subprocess.run([str(neon_bin), "--quick"], env=env, capture_output=True, text=True, check=True)
        parsed = _strict_loads(res.stdout)
        by_mode = {r["mode"]: r for r in parsed["records"]}
        if "all_cores_openmp" in by_mode:
            omp_rec = by_mode["all_cores_openmp"]
            one_t = by_mode["1_thread_pcore"]
            assert omp_rec.get("threads") == 1
            # With OMP_NUM_THREADS=1, OpenMP GFLOPS must be comparable to 1 thread (not multiplied by ncpu)
            assert omp_rec["gflops"] < one_t["gflops"] * 2.5

    blas_bin = next((d / "bench_cpu_blas" for d in search_dirs if (d / "bench_cpu_blas").is_file()), None)
    if blas_bin is not None:
        # Copy binary to a path containing spaces and shell metacharacters
        spaced_dir = tmp_path / "dir with space;quote"
        spaced_dir.mkdir()
        spaced_bin = spaced_dir / "bench cpu blas"
        shutil.copy2(blas_bin, spaced_bin)
        env = {**os.environ, "OPENBLAS_DYLIB": str(tmp_path / "libopenblas64_bad.dylib")}
        res = subprocess.run([str(spaced_bin), "--quick"], env=env, capture_output=True, text=True, check=True)
        parsed = _strict_loads(res.stdout)
        assert any(r["backend"] == "accelerate" for r in parsed["records"])
        assert all(r["backend"] != "openblas" for r in parsed["records"])
        assert "ILP64" in res.stderr

        # Verify USE64BITINT config rejection via a real compiled stub dylib
        clang = shutil.which("clang")
        if clang:
            stub_c = tmp_path / "stub_ilp64.c"
            stub_so = tmp_path / "libstub_openblas.dylib"
            stub_c.write_text(
                'const char *openblas_get_config(void) { return "OpenBLAS 0.3.28 USE64BITINT"; }\n'
                "void cblas_dgemm(void) {}\n",
                encoding="utf-8",
            )
            subprocess.run([clang, "-shared", "-o", str(stub_so), str(stub_c)], check=True)
            res_cfg = subprocess.run(
                [str(spaced_bin), "--quick"],
                env={**os.environ, "OPENBLAS_DYLIB": str(stub_so)},
                capture_output=True,
                text=True,
                check=True,
            )
            parsed_cfg = _strict_loads(res_cfg.stdout)
            assert all(r["backend"] != "openblas" for r in parsed_cfg["records"])
            assert "USE64BITINT" in res_cfg.stderr

        # Verify JSON escaping of special characters in worker label
        label = 't"1\\x\ny\tz\x01'
        res_esc = subprocess.run(
            [str(spaced_bin), "--quick", "--accel-worker", label],
            capture_output=True,
            text=True,
            check=True,
        )
        esc_parsed = _strict_loads(res_esc.stdout)
        assert esc_parsed and esc_parsed[0]["threads_cfg"] == label


def test_phase0_merge_refuses_cross_environment_and_records_provenance(monkeypatch, tmp_path):
    def _fp(mem_gib: int, cores: int, build: str = "26C5047e"):
        return {
            "cpu_brand": "Apple M5 Pro",
            "mem_bytes": mem_gib * 1024**3,
            "macos_build": build,
            "sdk_version": "27.2",
            "clang_version": "clang-21",
            "metal": {"name": "Apple M5 Pro", "gpu_core_count": cores},
        }

    old_fp = _fp(48, 16, "old-build")
    cur_fp = _fp(64, 20, "new-build")
    matmul2d = {
        "device": "Apple M5 Pro",
        "status": "ok",
        "kernels": [{
            "name": "int8_nt_128x64_4sg",
            "compiled": True,
            "verified": True,
            "sweeps": [{"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.872, "tops": 20.0}],
        }],
    }
    archive = tmp_path / "m5_phase0_results.json"
    orig_text = json.dumps({"fingerprint": old_fp, "matmul2d": matmul2d})
    archive.write_text(orig_text, encoding="utf-8")

    # Cross-environment CPU-only --merge MUST refuse and leave archive untouched.
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: cur_fp)
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    assert archive.read_text(encoding="utf-8") == orig_text

    current_phase2 = {
        "fingerprint": cur_fp,
        "device": "Apple M5 Pro",
        "gate2_single_mod_4096": {"raw_tops": 19.0, "mod_u8_tops": 18.0},
    }
    assert run_phase2_acceptance.phase0_comparison(current_phase2, archive)["passed"] is None
    assert run_phase3_report.phase0_peak(archive, cur_fp)["status"] == "unavailable"

    # Same-environment --merge succeeds, preserves matmul2d provenance, and records CPU section provenance.
    same_archive = tmp_path / "same" / "m5_phase0_results.json"
    same_archive.parent.mkdir()
    same_archive.write_text(
        json.dumps({
            "fingerprint": cur_fp,
            "matmul2d": matmul2d,
            "section_provenance": {
                "matmul2d": {"fingerprint": cur_fp, "git_sha": "prevsha", "quick": False},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(same_archive.parent)])
    run_phase0.main()
    merged = _strict_loads(same_archive.read_text(encoding="utf-8"))
    assert merged["status"] == "ok"
    assert merged["protocol"] == {"mode": "cpu", "quick": False, "merge": True}
    assert merged["section_provenance"]["matmul2d"]["git_sha"] == "prevsha"
    assert merged["section_provenance"]["cpu_blas"]["fingerprint"] == cur_fp
    assert merged["section_provenance"]["cpu_encode"]["quick"] is False
    assert run_phase2_acceptance.phase0_comparison(current_phase2, same_archive)["passed"] is True
    assert run_phase3_report.phase0_peak(same_archive, cur_fp)["status"] == "measured"

    # Forged top-level fingerprint with stale matmul2d provenance MUST be rejected by Phase 2, Phase 3, and --merge.
    forged = dict(merged)
    forged["section_provenance"] = {
        **merged["section_provenance"],
        "matmul2d": {"fingerprint": old_fp, "git_sha": "oldsha", "quick": False},
    }
    forged_path = tmp_path / "forged" / "m5_phase0_results.json"
    forged_path.parent.mkdir()
    forged_text = json.dumps(forged)
    forged_path.write_text(forged_text, encoding="utf-8")
    assert run_phase2_acceptance.phase0_comparison(current_phase2, forged_path)["passed"] is None
    assert run_phase3_report.phase0_peak(forged_path, cur_fp)["status"] == "unavailable"
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(forged_path.parent)])
    with pytest.raises(SystemExit) as excinfo2:
        run_phase0.main()
    assert excinfo2.value.code == 1
    assert forged_path.read_text(encoding="utf-8") == forged_text


@pytest.mark.parametrize("cpu_build", ["compatible", "incompatible"])
@pytest.mark.parametrize("output_umask", [0o022, 0o222], ids=["writable-lock", "read-only-lock"])
def test_phase0_parallel_merge_uses_latest_archive_and_locks_both_reports(tmp_path, cpu_build, output_umask):
    worker = """
import json
import os
import sys
import _atomic_io
import run_phase0

out_dir, mode, build, output_umask, cpu_blas = sys.argv[1:]
os.umask(int(output_umask, 8))
sys.argv[1:] = ["--mode", mode, "--merge", "--quick", "--out-dir", out_dir]
fingerprint = {"cpu_brand": "Apple M2", "macos_build": build}
run_phase0.get_fingerprint = lambda *_: fingerprint
run_phase0._git_sha = lambda: mode + "-sha"

def fake_benchmark(path, args, env):
    if path.name in {"bench_cpu_blas", "bench_metal_overhead"}:
        print("sampling", flush=True)
        sys.stdin.readline()
    result = json.loads(cpu_blas) if path.name == "bench_cpu_blas" else {"status": "ok", "records": []}
    return {**result, "available": True, "source": mode}

replace = _atomic_io.os.replace
def pause_after_json(source, target):
    replace(source, target)
    if mode == "metal" and target.suffix == ".json":
        print("json published", flush=True)
        sys.stdin.readline()

run_phase0.run_json_bin = fake_benchmark
_atomic_io.os.replace = pause_after_json
run_phase0.main()
"""

    def wait_for(process, marker):
        ready, _, _ = select([process.stdout], [], [], 30)
        assert ready and process.stdout.readline().strip() == marker

    env = {**os.environ, "PYTHONPATH": BENCH_PYTHONPATH}
    json_path = tmp_path / "m2_phase0_results_quick.json"
    md_path = tmp_path / "m2_phase0_summary_quick.md"
    processes = []
    try:
        cpu_blas = json.dumps(_phase0_success(Path("bench_cpu_blas"), ["--quick"], {}))
        for mode, build in (("cpu", cpu_build), ("metal", "compatible")):
            processes.append(subprocess.Popen(
                [sys.executable, "-c", worker, str(tmp_path), mode, build, f"{output_umask:o}", cpu_blas],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            ))
        cpu, metal = processes
        wait_for(cpu, "sampling")
        wait_for(metal, "sampling")
        assert not json_path.exists()

        metal.stdin.write("\n")
        metal.stdin.flush()
        wait_for(metal, "json published")
        assert json_path.exists() and not md_path.exists()
        lock_path = json_path.with_name(f".{json_path.name}.lock")
        original_lock = lock_path.stat()
        assert original_lock.st_mode & 0o777 == 0o666 & ~output_umask
        with lock_path.open("r") as lock_file, pytest.raises(BlockingIOError):
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        _, metal_stderr = metal.communicate(input="\n", timeout=30)
        assert metal.returncode == 0, metal_stderr
        first_json = json_path.read_bytes()
        first_md = md_path.read_bytes()
        _, cpu_stderr = cpu.communicate(input="\n", timeout=30)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=30)

    assert lock_path.stat().st_ino == original_lock.st_ino
    assert lock_path.stat().st_mode == original_lock.st_mode
    if cpu_build == "incompatible":
        assert cpu.returncode == 1
        assert "Refusing cross-environment --merge" in cpu_stderr
        assert json_path.read_bytes() == first_json
        assert md_path.read_bytes() == first_md
    else:
        assert cpu.returncode == 0, cpu_stderr
        merged = _strict_loads(json_path.read_text(encoding="utf-8"))
        assert merged["status"] == "ok"
        assert merged["failed_benchmarks"] == []
        assert set(merged["section_provenance"]) == set(run_phase0.ALL_SECTIONS)
        for mode, sections in (("cpu", run_phase0.CPU_SECTIONS), ("metal", run_phase0.METAL_SECTIONS)):
            for section in sections:
                assert merged[section]["source"] == mode
                assert merged["section_provenance"][section]["git_sha"] == f"{mode}-sha"
        assert md_path.read_text(encoding="utf-8") == run_phase0.render_phase0_markdown(merged)


@pytest.mark.parametrize("entrypoint", [
    pytest.param(("-m", "run_phase0"), id="module"),
    pytest.param((str(REPO_ROOT / "tools" / "bench" / "run_phase0.py"),), id="script"),
])
def test_phase0_runner_help_supports_both_entrypoints(entrypoint):
    env = {**os.environ, "PYTHONPATH": BENCH_PYTHONPATH}
    result = subprocess.run(
        [sys.executable, *entrypoint, "--help"], env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Run Phase 0 microbenchmarks" in result.stdout


def test_phase0_runner_failure_exit_code_json_and_markdown(tmp_path):
    bins = tmp_path / "bin"
    bins.mkdir()
    scripts = {
        "bench_metal_overhead": (
            'if [ "$1" = --fingerprint ]; then\n'
            '  printf \'%s\\n\' \'{"cpu_brand":"Apple M2"}\'\n'
            '  exit 0\n'
            'fi\n'
            'printf \'%s\\n\' \'{"error":"command queue unavailable"}\'\n'
            'exit 1\n'
        ),
        "bench_slc_handoff": 'printf \'%s\\n\' \'{"error":"alloc failed"}\'\nexit 1\n',
        "bench_agx_alu": 'printf \'%s\\n\' \'{"error":"library compile failed"}\'\nexit 1\n',
        "bench_matmul2d": 'printf \'%s\\n\' \'{"error":"timing setup failed"}\'\nexit 1\n',
    }
    for name, body in scripts.items():
        exe = bins / name
        exe.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        exe.chmod(0o700)

    out_dir = tmp_path / "out_metal"
    env = {**os.environ, "PYTHONPATH": BENCH_PYTHONPATH}
    res = subprocess.run(
        [sys.executable, "-m", "run_phase0", "--mode", "metal", "--build-dir", str(bins), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert res.returncode == 1
    artifacts = _strict_loads((out_dir / "m2_phase0_results.json").read_text(encoding="utf-8"))
    md = (out_dir / "m2_phase0_summary.md").read_text(encoding="utf-8")
    assert artifacts["status"] == "failed"
    assert artifacts["failed_benchmarks"] == ["metal_overhead", "slc_handoff", "agx_alu", "matmul2d"]
    for name, expected_err in (
        ("metal_overhead", "command queue unavailable"),
        ("slc_handoff", "alloc failed"),
        ("agx_alu", "library compile failed"),
        ("matmul2d", "timing setup failed"),
    ):
        assert artifacts[name]["error"] == expected_err
        assert artifacts[name]["exit_code"] == 1
        assert artifacts[name]["status"] == "error"
        assert expected_err in md
    assert "failed" in md.lower()

    # Partial CPU failure preserves partial JSON records and still exits non-zero.
    cpu_blas = _phase0_success(Path("bench_cpu_blas"), [], {})
    cpu_blas["records"].append(
        {"backend": "openblas", "threads_cfg": "4", "n": 1024, "median_ms": 1.0, "gflops": 2.0},
    )
    cpu_scripts = {
        "bench_cpu_blas": f"printf '%s\\n' '{json.dumps(cpu_blas)}'\nexit 0\n",
        "bench_cpu_neon_fp64": 'printf \'%s\\n\' \'{"records":[{"mode":"1_thread_pcore","median_ms":1.0,"gflops":20.0}]}\'\nexit 0\n',
        "bench_cpu_encode": (
            'printf \'%s\\n\' \'{"benchmark":"cpu_encode","s":14,"records":[{"n":1024,"mode":"native_f64_gcd",'
            '"median_ms":1.2,"p10_ms":1.1,"p90_ms":1.3,"eff_gbps":18.0,"checksum":0}],'
            '"status":"partial","completed_sizes":1,"failed_n":2048,"error":"malloc failed for cpu_encode n=2048"}\'\n'
            'exit 1\n'
        ),
    }
    for name, body in cpu_scripts.items():
        exe = bins / name
        exe.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        exe.chmod(0o700)

    out_cpu = tmp_path / "out_cpu"
    res_cpu = subprocess.run(
        [sys.executable, "-m", "run_phase0", "--mode", "cpu", "--build-dir", str(bins), "--out-dir", str(out_cpu)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert res_cpu.returncode == 1
    cpu_art = _strict_loads((out_cpu / "m2_phase0_results.json").read_text(encoding="utf-8"))
    cpu_md = (out_cpu / "m2_phase0_summary.md").read_text(encoding="utf-8")
    assert cpu_art["status"] == "partial"
    assert cpu_art["failed_benchmarks"] == ["cpu_encode"]
    assert cpu_art["cpu_encode"]["status"] == "partial"
    assert cpu_art["cpu_encode"]["exit_code"] == 1
    assert cpu_art["cpu_encode"]["failed_n"] == 2048
    assert len(cpu_art["cpu_encode"]["records"]) == 1
    assert "malloc failed for cpu_encode n=2048" in cpu_md
    assert "native_f64_gcd" in cpu_md


def test_phase0_quick_artifact_naming_does_not_overwrite_full(monkeypatch, tmp_path):
    full_json = tmp_path / "m2_phase0_results.json"
    full_md = tmp_path / "m2_phase0_summary.md"
    full_json.write_text('{"sentinel": "full"}\n', encoding="utf-8")
    full_md.write_text("# Full Archive Sentinel\n", encoding="utf-8")

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_phase0", "--mode", "cpu", "--quick", "--out-dir", str(tmp_path), "--build-dir", str(tmp_path)],
    )
    run_phase0.main()

    quick_json = tmp_path / "m2_phase0_results_quick.json"
    quick_md = tmp_path / "m2_phase0_summary_quick.md"
    assert quick_json.is_file()
    assert quick_md.is_file()
    parsed = _strict_loads(quick_json.read_text(encoding="utf-8"))
    assert parsed["protocol"]["quick"] is True
    assert parsed["section_provenance"]["cpu_blas"]["quick"] is True
    assert full_json.read_text(encoding="utf-8") == '{"sentinel": "full"}\n'
    assert full_md.read_text(encoding="utf-8") == "# Full Archive Sentinel\n"


@pytest.mark.parametrize("missing_all", [False, True])
def test_phase0_cpu_blas_incomplete_accelerate_sweep_fails(monkeypatch, tmp_path, missing_all):
    def run_benchmark(path, args, env):
        result = _phase0_success(path, args, env)
        if path.name == "bench_cpu_blas":
            result["records"] = [] if missing_all else result["records"][:-1]
        return result

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *args: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", run_benchmark)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--quick", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    archive = _strict_loads((tmp_path / "m2_phase0_results_quick.json").read_text())
    assert archive["failed_benchmarks"] == ["cpu_blas"]
    assert archive["cpu_blas"]["status"] == ("error" if missing_all else "partial")
    assert "missing Accelerate records" in archive["cpu_blas"]["error"]


@pytest.mark.parametrize("previously_merged", [False, True])
def test_phase0_preserves_legacy_cpu_blas_sweep_on_repeated_metal_merges(monkeypatch, tmp_path, previously_merged):
    archive = tmp_path / "m2_phase0_results.json"
    historical = _strict_loads((REPO_ROOT / "results" / archive.name).read_text())
    cpu_blas = historical["cpu_blas"]
    fingerprint = historical["fingerprint"]
    if previously_merged:
        historical["git_sha"] = "earlier-metal-sha"
        historical["protocol"] = {"mode": "metal", "quick": False, "merge": True}
        historical["section_provenance"] = {
            "cpu_blas": {"fingerprint": fingerprint, "git_sha": None, "quick": False},
        }
    archive.write_text(json.dumps(historical, allow_nan=False))

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *_: fingerprint)
    monkeypatch.setattr(run_phase0, "_git_sha", lambda: "current-sha")
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    argv = ["run_phase0", "--merge", "--out-dir", str(tmp_path), "--mode"]
    monkeypatch.setattr(sys, "argv", [*argv, "metal"])
    for _ in range(2):
        run_phase0.main()
        merged = _strict_loads(archive.read_text())
        assert merged["status"] == "ok"
        assert merged["cpu_blas"] == cpu_blas
        assert merged["section_provenance"]["cpu_blas"]["accelerate_max_n"] == 4096
        assert merged["section_provenance"]["cpu_blas"]["git_sha"] is None

    monkeypatch.setattr(sys, "argv", [*argv, "cpu"])
    run_phase0.main()
    refreshed = _strict_loads(archive.read_text())
    assert refreshed["status"] == "ok"
    assert refreshed["section_provenance"]["cpu_blas"]["accelerate_max_n"] == 8192
    assert refreshed["section_provenance"]["cpu_blas"]["git_sha"] == "current-sha"


def test_phase0_new_full_cpu_blas_sweep_still_requires_n8192(monkeypatch, tmp_path):
    def short_benchmark(path, args, env):
        result = _phase0_success(path, args, env)
        result["records"] = [row for row in result["records"] if row["n"] < 8192]
        return result

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *_: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", short_benchmark)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        run_phase0.main()
    assert exc.value.code == 1
    result = _strict_loads((tmp_path / "m2_phase0_results.json").read_text())
    assert result["cpu_blas"]["status"] == "partial"
    assert "default/n=8192" in result["cpu_blas"]["error"]
    assert result["section_provenance"]["cpu_blas"]["accelerate_max_n"] == 8192


@pytest.mark.parametrize("previous_report", [False, True])
def test_phase0_failed_markdown_replace_restores_reports_and_allows_retry(monkeypatch, tmp_path, previous_report):
    json_path = tmp_path / "m2_phase0_results_quick.json"
    md_path = tmp_path / "m2_phase0_summary_quick.md"
    if previous_report:
        json_path.write_text('{"previous": true}\n')
        md_path.write_text("previous report\n")
        json_path.chmod(0o640)
        md_path.chmod(0o644)
    replace = _atomic_io.os.replace

    def replace_with_fault(source, target):
        if target == md_path:
            raise OSError(errno.EIO, "injected Markdown replace error")
        replace(source, target)

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *_: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(sys, "argv", [
        "run_phase0", "--mode", "cpu", "--quick", "--out-dir", str(tmp_path),
    ])
    with monkeypatch.context() as fault:
        fault.setattr(_atomic_io.os, "replace", replace_with_fault)
        with pytest.raises(OSError, match="injected Markdown replace error"):
            run_phase0.main()
    if previous_report:
        assert json_path.read_bytes() == b'{"previous": true}\n'
        assert md_path.read_bytes() == b"previous report\n"
        assert json_path.stat().st_mode & 0o777 == 0o640
        assert md_path.stat().st_mode & 0o777 == 0o644
    else:
        assert not json_path.exists() and not md_path.exists()
    assert not list(tmp_path.glob(".ozaki-*"))

    run_phase0.main()
    result = _strict_loads(json_path.read_text())
    assert result["status"] == "ok"
    assert md_path.read_text() == run_phase0.render_phase0_markdown(result)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Apple's Accelerate framework")
def test_phase0_cpu_blas_worker_failure_propagates(tmp_path):
    shim = tmp_path / "alloc-fault.c"
    shim.write_text(
        """
#include <stdlib.h>
static void *test_malloc(size_t bytes) {
    const char *requested = getenv("OZAKI_TEST_FAIL_N");
    size_t n = requested ? (size_t)atoi(requested) : 0;
    return n && bytes == n * n * sizeof(double) ? NULL : malloc(bytes);
}
#define malloc test_malloc
#include "bench_cpu_blas.c"
""",
        encoding="utf-8",
    )
    phase0 = REPO_ROOT / "benchmarks" / "phase0"
    binary = tmp_path / "bench_cpu_blas"
    subprocess.run(
        ["clang", "-std=c11", "-O2", "-Wno-deprecated-declarations", "-I", str(phase0),
         "-I", str(phase0 / "common"), str(shim), str(phase0 / "common" / "bench_common.c"),
         "-framework", "Accelerate", "-lm", "-o", str(binary)],
        check=True, capture_output=True, text=True,
    )
    for n, count, status in ((256, 0, "error"), (512, 3, "partial")):
        result = subprocess.run(
            [str(binary), "--quick"],
            env={**os.environ, "OZAKI_TEST_FAIL_N": str(n), "OPENBLAS_DYLIB": ""},
            capture_output=True, text=True, check=False, timeout=30,
        )
        payload = _strict_loads(result.stdout)
        assert result.returncode == 1
        assert f"malloc failed for Accelerate n={n}" in result.stderr
        assert payload["status"] == status
        assert len(payload["records"]) == count


@pytest.mark.parametrize("legacy_lock", [False, True])
def test_phase0_persistent_lock_survives_no_permissions_umask(monkeypatch, tmp_path, legacy_lock):
    json_path = tmp_path / "m2_phase0_results_quick.json"
    md_path = tmp_path / "m2_phase0_summary_quick.md"
    lock_path = json_path.with_name(f".{json_path.name}.lock")
    json_path.write_text("{}")
    md_path.write_text("")
    if legacy_lock:
        lock_path.touch(mode=0)
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *args: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--quick", "--out-dir", str(tmp_path)])
    previous_umask = os.umask(0o777)
    try:
        run_phase0.main()
    finally:
        os.umask(previous_umask)

    fixed_lock = lock_path.stat()
    assert fixed_lock.st_mode & 0o777 == 0o400
    run_phase0.main()
    assert lock_path.stat().st_ino == fixed_lock.st_ino
    assert _strict_loads(json_path.read_text())["status"] == "ok"


@pytest.mark.parametrize("behavior", [["exact"], {"classification": "exact"}])
def test_phase0_nonstring_overflow_behavior_publishes_failure(monkeypatch, tmp_path, behavior):
    matmul2d = {
        "benchmark": "matmul2d",
        "kernels": [{
            "name": "int8_nt_fixture",
            "compiled": True,
            "verified": True,
            "sweeps": [{"M": 512, "N": 512, "K": 512, "median_ms": 1.0, "tops": 0.5}],
        }],
        "int8_overflow_probe": [{
            "K": 1024, "expected_i64": 16777216, "observed_i32": 16777216, "behavior": behavior,
        }],
    }
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *args: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(
        run_phase0, "run_json_bin",
        lambda path, *args: matmul2d if path.name == "bench_matmul2d" else {"status": "ok"},
    )
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "metal", "--out-dir", str(tmp_path)])

    json_path = tmp_path / "m2_phase0_results.json"
    md_path = tmp_path / "m2_phase0_summary.md"
    json_path.write_text('{"status": "ok"}', encoding="utf-8")
    md_path.write_text("# Stale report", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    report = _strict_loads(json_path.read_text(encoding="utf-8"))
    assert report["status"] == "partial"
    assert report["failed_benchmarks"] == ["matmul2d"]
    markdown = md_path.read_text(encoding="utf-8")
    assert "Stale report" not in markdown
    assert "`matmul2d` failed: `INT8 overflow probe entry missing valid observation fields`" in markdown


def test_phase3_report_phase0_peak_rejects_failed_sweeps_and_stale_provenance(tmp_path):
    host_fp = {
        "cpu_brand": "Apple M5 Pro",
        "mem_bytes": 64 * 1024**3,
        "macos_build": "26C5047e",
        "sdk_version": "27.2",
        "clang_version": "clang-21",
        "metal": {"name": "Apple M5 Pro", "gpu_core_count": 20},
    }
    p0 = tmp_path / "m5_phase0_results.json"

    # Failed sweep row with bogus positive numbers MUST be rejected.
    archive = {
        "fingerprint": host_fp,
        "section_provenance": {"matmul2d": {"fingerprint": host_fp, "git_sha": "abc", "quick": False}},
        "matmul2d": {
            "device": "Apple M5 Pro",
            "kernels": [{
                "name": "int8_nt_128x64_4sg",
                "verified": True,
                "sweeps": [
                    {"M": 4096, "N": 4096, "K": 4096, "status": "error", "median_ms": 1.5, "tops": 91.3, "error": "cb fail"},
                    {"M": 4096, "N": 4096, "K": 4096, "ok": False, "median_ms": 1.5, "tops": 91.3},
                ],
            }],
        },
    }
    p0.write_text(json.dumps(archive), encoding="utf-8")
    assert run_phase3_report.phase0_peak(p0, host_fp)["status"] == "unavailable"

    # Valid ok sweep with mismatched matmul2d provenance MUST be rejected.
    archive["matmul2d"]["kernels"][0]["sweeps"].append(
        {"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.8, "tops": 20.0}
    )
    archive["section_provenance"]["matmul2d"]["fingerprint"] = {
        **host_fp,
        "metal": {"name": "Apple M5 Pro", "gpu_core_count": 16},
    }
    p0.write_text(json.dumps(archive), encoding="utf-8")
    assert run_phase3_report.phase0_peak(p0, host_fp)["status"] == "unavailable"

    # Restoring matching provenance makes phase0_peak accept the valid ok sweep.
    archive["section_provenance"]["matmul2d"]["fingerprint"] = host_fp
    p0.write_text(json.dumps(archive), encoding="utf-8")
    peak = run_phase3_report.phase0_peak(p0, host_fp)
    assert peak["status"] == "measured"
    assert peak["tops"] == pytest.approx(20.0)


def test_phase3_cpu_blas_rejects_ilp64_path_and_use64bitint_config(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="USE64BITINT"):
        run_phase3_reference.CpuBlas("OpenBLAS", str(tmp_path / "libopenblas64_.dylib"))

    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang unavailable")

    stub_c = tmp_path / "stub_ilp64_p3.c"
    stub_so = tmp_path / "libstub_openblas_p3.dylib"
    stub_c.write_text(
        'const char *openblas_get_config(void) { return "OpenBLAS fixture USE64BITINT"; }\n'
        "void openblas_set_num_threads(int n) { (void)n; }\n"
        "int openblas_get_num_threads(void) { return 1; }\n"
        "void cblas_dgemm(int o, int ta, int tb, int m, int n, int k, double a, "
        "const double *A, int lda, const double *B, int ldb, double b, double *C, int ldc) {\n"
        "    (void)o; (void)ta; (void)tb; (void)m; (void)n; (void)k; (void)a;\n"
        "    (void)A; (void)lda; (void)B; (void)ldb; (void)b; (void)ldc;\n"
        "    C[0] = 777.0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run([clang, "-shared", "-o", str(stub_so), str(stub_c)], check=True)

    with pytest.raises(ValueError, match="USE64BITINT"):
        run_phase3_reference.CpuBlas("OpenBLAS", str(stub_so), threads=1)

    monkeypatch.setenv("OPENBLAS_DYLIB", str(stub_so))
    a = np.array([[2.0]], dtype=np.float64)
    b = np.array([[3.0]], dtype=np.float64)
    recs = run_phase3_reference.cpu_benchmarks(
        a, b, {"ncpu": 1}, batches=1, samples=1, warmups=0, measure_power=False
    )
    ob = next(r for r in recs if r["backend"] == "OpenBLAS")
    assert ob["status"] == "unavailable"
    assert "USE64BITINT" in ob["reason"]


def test_phase0_cpu_encode_alloc_failure_emits_partial_json_and_exits_nonzero(tmp_path):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang unavailable")

    bench_common_obj = REPO_ROOT / "build" / "obj" / "bench_common.o"
    if not bench_common_obj.is_file():
        pytest.skip("bench_common.o not built")

    harness = tmp_path / "alloc_probe.c"
    harness.write_text(
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        '#include "ozaki.h"\n'
        "static unsigned g_allocs = 0;\n"
        "static unsigned g_fail_at = 4;\n"
        "static void *probe_malloc(size_t n) { g_allocs++; return (g_allocs == g_fail_at) ? NULL : malloc(n); }\n"
        "#define malloc probe_malloc\n"
        "#define main cpu_encode_real_main\n"
        f'#include "{(REPO_ROOT / "benchmarks" / "phase0" / "bench_cpu_encode.c").as_posix()}"\n'
        "#undef main\n"
        "#undef malloc\n"
        "int ozaki_init_moduli_table(int s, ozaki_moduli_table_t *out) { (void)s; memset(out, 0, sizeof(*out)); return 0; }\n"
        "void ozaki_generate_matrix(int r, int c, ozaki_dist_kind_t k, double p, uint64_t sd, double *o) "
        "{ (void)r; (void)c; (void)k; (void)p; (void)sd; o[0] = 0.0; }\n"
        "void ozaki_encode_matrix_cpu(int r, int c, const double *A, const int32_t *sh, int s, "
        "const uint16_t *m, int8_t *out, int u, int omp) "
        "{ (void)r; (void)c; (void)A; (void)sh; (void)s; (void)m; (void)u; (void)omp; out[0] = 0; }\n"
        "int main(int argc, char **argv) {\n"
        "    if (argc > 2 && strcmp(argv[1], \"--fail-at\") == 0) { g_fail_at = (unsigned)atoi(argv[2]); argv += 2; argc -= 2; }\n"
        "    return cpu_encode_real_main(argc, argv);\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "alloc_probe"
    subprocess.run(
        [
            clang, "-std=c11", "-O2", "-Wall", "-Wextra",
            "-I", str(REPO_ROOT / "csrc" / "include"),
            "-I", str(REPO_ROOT / "benchmarks" / "phase0" / "common"),
            str(harness), str(bench_common_obj), "-o", str(exe), "-lm",
        ],
        check=True,
    )

    # Fail on 4th malloc (first malloc of n=2048) -> partial status, exit 1, n=1024 records intact.
    res_partial = subprocess.run([str(exe), "--fail-at", "4", "--quick"], capture_output=True, text=True, check=False)
    assert res_partial.returncode == 1
    parsed_partial = _strict_loads(res_partial.stdout)
    assert parsed_partial["status"] == "partial"
    assert parsed_partial["completed_sizes"] == 1
    assert parsed_partial["failed_n"] == 2048
    assert "2048" in parsed_partial["error"]
    assert all(r["n"] == 1024 for r in parsed_partial["records"]) and len(parsed_partial["records"]) >= 2

    # Fail on 1st malloc (n=1024) -> error status, exit 1, empty records.
    res_err = subprocess.run([str(exe), "--fail-at", "1", "--quick"], capture_output=True, text=True, check=False)
    assert res_err.returncode == 1
    parsed_err = _strict_loads(res_err.stdout)
    assert parsed_err["status"] == "error"
    assert parsed_err["completed_sizes"] == 0
    assert parsed_err["failed_n"] == 1024
    assert parsed_err["records"] == []


def test_phase0_matmul2d_run_timed_gemm_rejects_command_buffer_errors(tmp_path):
    clangxx = shutil.which("clang++")
    bench_common_obj = REPO_ROOT / "build" / "obj" / "bench_common.o"
    bench_metal_obj = REPO_ROOT / "build" / "obj" / "bench_metal_common.o"
    if not clangxx or not bench_common_obj.is_file() or not bench_metal_obj.is_file():
        pytest.skip("clang++ or Phase 0 common objects unavailable")

    harness = tmp_path / "cb_err_probe.mm"
    harness.write_text(
        "#define main phase0_matmul2d_real_main\n"
        f'#include "{(REPO_ROOT / "benchmarks" / "phase0" / "bench_matmul2d.mm").as_posix()}"\n'
        "#undef main\n"
        "@interface FakeEnc : NSObject\n"
        "- (void)setComputePipelineState:(id)p;\n"
        "- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i;\n"
        "- (void)setBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i;\n"
        "- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t;\n"
        "- (void)endEncoding;\n"
        "@end\n"
        "@implementation FakeEnc\n"
        "- (void)setComputePipelineState:(id)p { (void)p; }\n"
        "- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i { (void)b; (void)o; (void)i; }\n"
        "- (void)setBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i { (void)p; (void)l; (void)i; }\n"
        "- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { (void)g; (void)t; }\n"
        "- (void)endEncoding {}\n"
        "@end\n"
        "static int g_mode = 0;\n"
        "static int g_call = 0;\n"
        "@interface FakeCB : NSObject\n"
        "@property (nonatomic) int idx;\n"
        "- (id<MTLComputeCommandEncoder>)computeCommandEncoder;\n"
        "- (void)commit;\n"
        "- (void)waitUntilCompleted;\n"
        "- (MTLCommandBufferStatus)status;\n"
        "@end\n"
        "@implementation FakeCB\n"
        "- (id<MTLComputeCommandEncoder>)computeCommandEncoder {\n"
        "    if (g_mode == 0) return nil;\n"
        "    return (id<MTLComputeCommandEncoder>)[FakeEnc new];\n"
        "}\n"
        "- (void)commit {}\n"
        "- (void)waitUntilCompleted {}\n"
        "- (MTLCommandBufferStatus)status {\n"
        "    if (g_mode == 1) return MTLCommandBufferStatusError;\n"
        "    if (g_mode == 2 && self.idx == 1) return MTLCommandBufferStatusError;\n"
        "    return MTLCommandBufferStatusCompleted;\n"
        "}\n"
        "@end\n"
        "@interface FakeQ : NSObject\n"
        "- (id<MTLCommandBuffer>)commandBuffer;\n"
        "@end\n"
        "@implementation FakeQ\n"
        "- (id<MTLCommandBuffer>)commandBuffer {\n"
        "    FakeCB *cb = [FakeCB new];\n"
        "    cb.idx = g_call++;\n"
        "    return (id<MTLCommandBuffer>)cb;\n"
        "}\n"
        "@end\n"
        "int main() {\n"
        "    @autoreleasepool {\n"
        "        id<MTLCommandQueue> q = (id<MTLCommandQueue>)[FakeQ new];\n"
        "        for (int mode = 0; mode < 3; mode++) {\n"
        "            g_mode = mode; g_call = 0;\n"
        "            double p10 = 0.0, p90 = 0.0;\n"
        "            std::string err;\n"
        "            double ms = run_timed_gemm(q, nil, nil, nil, nil, 4096, 4096, 4096, 128, 64, 4, &p10, &p90, 200.0, &err);\n"
        "            if (!(ms < 0.0) || err.empty()) return 10 + mode;\n"
        "        }\n"
        "        return 0;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "cb_err_probe"
    subprocess.run(
        [
            clangxx, "-std=c++17", "-O2", "-fobjc-arc", "-Wall", "-Wextra",
            "-I", str(REPO_ROOT / "benchmarks" / "phase0" / "common"),
            str(harness), str(bench_common_obj), str(bench_metal_obj),
            "-o", str(exe), "-framework", "Foundation", "-framework", "Metal", "-framework", "IOKit", "-lm",
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_phase0_matmul2d_all_pso_failures_fail_native_and_runner(monkeypatch, tmp_path):
    """P2: Missing all verifiable INT8 pipelines must fail both native bench_matmul2d and run_phase0."""
    # 1) Runner-side _section_failed & CLI checks on every missing-INT8 failure mode
    all_psos_failed = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M2",
        "kernels": [
            {"name": "int8_nt_32x32_1sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
            {"name": "int8_nt_32x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
            {"name": "int8_nt_128x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
            {"name": "int8_nn_128x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
            {"name": "fp16_nt_128x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
            {"name": "bf16_nt_128x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
            {"name": "fp8e4m3_nt_64x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "injected"},
        ],
        "int8_overflow_probe": {"available": False},
        "int8_lowbit_probe": [],
        "status": "ok",
    }
    assert run_phase0._section_failed(all_psos_failed) is True
    assert "no verified INT8 matmul2d kernel" in run_phase0._section_failure_summary(all_psos_failed)

    # Non-INT8 compiled while all INT8 fail -> still fails
    fp16_only = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M2",
        "kernels": [
            {"name": "int8_nt_128x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "fail"},
            {
                "name": "fp16_nt_128x64_4sg",
                "compiled": True,
                "verified": True,
                "sweeps": [{"M": 512, "N": 512, "K": 512, "status": "ok", "median_ms": 1.0, "tops": 1.0}],
            },
        ],
        "int8_overflow_probe": {"available": False},
        "int8_lowbit_probe": [],
        "status": "ok",
    }
    assert run_phase0._section_failed(fp16_only) is True

    # INT8 compiled but failed verification -> fails
    unverified_int8 = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M2",
        "kernels": [
            {
                "name": "int8_nt_128x64_4sg",
                "compiled": True,
                "verified": False,
                "sweeps": [{"M": 512, "N": 512, "K": 512, "status": "ok", "median_ms": 1.0, "tops": 1.0}],
            },
        ],
        "int8_overflow_probe": {"available": False},
        "int8_lowbit_probe": [],
        "status": "ok",
    }
    assert run_phase0._section_failed(unverified_int8) is True

    # Only int8_nn verified (overflow probe unavailable) -> fails
    nn_only = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M2",
        "kernels": [
            {
                "name": "int8_nn_128x64_4sg",
                "compiled": True,
                "verified": True,
                "sweeps": [{"M": 512, "N": 512, "K": 512, "status": "ok", "median_ms": 1.0, "tops": 1.0}],
            },
        ],
        "int8_overflow_probe": {"available": False},
        "int8_lowbit_probe": [],
        "status": "ok",
    }
    assert run_phase0._section_failed(nn_only) is True

    # No Metal device available -> fails
    assert run_phase0._section_failed({"benchmark": "matmul2d", "available": False}) is True

    # Optional FP8 kernel unsupported while INT8 NT kernel verified -> PASSES
    optional_fp8_missing = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M2",
        "kernels": [
            {
                "name": "int8_nt_128x64_4sg",
                "compiled": True,
                "verified": True,
                "sweeps": [{"M": 512, "N": 512, "K": 512, "status": "ok", "median_ms": 1.0, "tops": 1.0}],
            },
            {"name": "fp8e4m3_nt_64x64_4sg", "compiled": False, "status": "unsupported_on_device", "error": "no fp8"},
        ],
        "int8_overflow_probe": [
            {
                "K": 131071,
                "status": "ok",
                "expected_i64": 2147467264,
                "observed_i32": 2147467264,
                "all_exact": True,
                "behavior": "exact",
            }
        ],
        "int8_lowbit_probe": [
            {
                "case": "k1024_boundary_exact",
                "K": 1024,
                "status": "ok",
                "expected_i64": 16760833,
                "observed_i32_0": 16760833,
                "max_abs_err": 0,
                "mismatch_count": 0,
                "all_exact": True,
            }
        ],
        "status": "ok",
    }
    assert run_phase0._section_failed(optional_fp8_missing) is False

    # Malformed compiled flag, probe errors/empty/non-dict entries, and non-dict records must fail
    from copy import deepcopy
    for label, bad_payload in (
        ("non-bool compiled string", {
            **deepcopy(optional_fp8_missing),
            "kernels": [{**optional_fp8_missing["kernels"][0], "compiled": "false"}],
        }),
        ("malformed non-dict kernel", {
            **deepcopy(optional_fp8_missing),
            "kernels": ["bad", deepcopy(optional_fp8_missing["kernels"][0])],
        }),
        ("overflow probe dict error without available=false", {
            **deepcopy(optional_fp8_missing),
            "int8_overflow_probe": {"status": "error", "error": "alloc fail"},
        }),
        ("overflow probe empty list", {
            **deepcopy(optional_fp8_missing),
            "int8_overflow_probe": [],
        }),
        ("overflow probe non-dict item", {
            **deepcopy(optional_fp8_missing),
            "int8_overflow_probe": ["bad"],
        }),
        ("lowbit probe unavailable dict", {
            **deepcopy(optional_fp8_missing),
            "int8_lowbit_probe": {"available": False},
        }),
        ("lowbit probe empty list", {
            **deepcopy(optional_fp8_missing),
            "int8_lowbit_probe": [],
        }),
        ("lowbit probe non-dict item", {
            **deepcopy(optional_fp8_missing),
            "int8_lowbit_probe": ["bad"],
        }),
        ("non-dict records entry", {"benchmark": "agx_alu", "status": "ok", "records": ["bad"]}),
    ):
        assert run_phase0._section_failed(bad_payload) is True, f"{label} must fail"

    # Replay through run_phase0.main() with 3 healthy Metal sections + 7/7 PSO failure
    healthy_map = {
        "bench_metal_overhead": {"benchmark": "metal_overhead", "available": True, "status": "ok"},
        "bench_slc_handoff": {"benchmark": "slc_handoff", "available": True, "status": "ok", "records": []},
        "bench_agx_alu": {"benchmark": "agx_alu", "available": True, "status": "ok", "records": []},
        "bench_matmul2d": all_psos_failed,
    }
    out_cli = tmp_path / "phase0_cli"
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", lambda bin_path, args, env: dict(healthy_map[bin_path.name]))
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "metal", "--quick", "--out-dir", str(out_cli)])
    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    saved = _strict_loads((out_cli / "m2_phase0_results_quick.json").read_text(encoding="utf-8"))
    assert saved["status"] == "partial"
    assert saved["failed_benchmarks"] == ["matmul2d"]
    md = (out_cli / "m2_phase0_summary_quick.md").read_text(encoding="utf-8")
    assert "no verified INT8 matmul2d kernel" in md

    # 2) Native bench_matmul2d.mm fault injection: test real main() across all 5 PSO/verification outcomes
    #    using a lightweight FakeDevice harness (works both in sandbox and on real Metal hosts) AND real Metal when available.
    clangxx = shutil.which("clang++")
    bench_common_obj = REPO_ROOT / "build" / "obj" / "bench_common.o"
    bench_metal_obj = REPO_ROOT / "build" / "obj" / "bench_metal_common.o"
    if clangxx and bench_common_obj.is_file() and bench_metal_obj.is_file():
        src = (REPO_ROOT / "benchmarks" / "phase0" / "bench_matmul2d.mm").read_text(encoding="utf-8")
        needle = "id<MTLComputePipelineState> pso = compile_pso(dev, src, sp.lang, err_str);"
        assert src.count(needle) == 1

        # 2a) Native harness exercising real bench_matmul2d.mm main() with controlled PSO/compute outcomes
        mock_src = src.replace(
            "id<MTLDevice> dev = MTLCreateSystemDefaultDevice();",
            "id<MTLDevice> dev = ozaki_test_fake_device();",
        ).replace(
            needle,
            "id<MTLComputePipelineState> pso = ozaki_test_compile_pso(sp.name, sp.trans_r, err_str);",
        )
        mock_mm = tmp_path / "bench_matmul2d_mocked.mm"
        mock_mm.write_text(mock_src, encoding="utf-8")
        driver_mm = tmp_path / "bench_matmul2d_mock_driver.mm"
        driver_mm.write_text(
            "#import <Foundation/Foundation.h>\n"
            "#import <Metal/Metal.h>\n"
            "#include <cstdlib>\n"
            "#include <cstring>\n"
            "#include <string>\n"
            "#include <unistd.h>\n"
            "@interface MockPSO : NSObject\n"
            "@property(nonatomic) BOOL transR;\n"
            "@property(nonatomic) BOOL isInt8;\n"
            "@end\n"
            "@implementation MockPSO\n"
            "- (NSUInteger)threadExecutionWidth { return 32; }\n"
            "@end\n"
            "@interface MockBuf : NSObject\n"
            "@property(nonatomic) void *ptr;\n"
            "@end\n"
            "@implementation MockBuf\n"
            "- (instancetype)initWithLength:(NSUInteger)len {\n"
            "    self = [super init];\n"
            "    if (self) { _ptr = calloc(1, len ? len : 1); }\n"
            "    return self;\n"
            "}\n"
            "- (void *)contents { return _ptr; }\n"
            "- (void)dealloc { free(_ptr); }\n"
            "@end\n"
            "@interface MockEnc : NSObject\n"
            "@property(nonatomic, strong) MockPSO *pso;\n"
            "@property(nonatomic, strong) MockBuf *bA;\n"
            "@property(nonatomic, strong) MockBuf *bB;\n"
            "@property(nonatomic, strong) MockBuf *bC;\n"
            "@property(nonatomic) int M;\n"
            "@property(nonatomic) int N;\n"
            "@property(nonatomic) int K;\n"
            "@end\n"
            "@implementation MockEnc\n"
            "- (void)setComputePipelineState:(id)p { _pso = (MockPSO *)p; }\n"
            "- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {\n"
            "    (void)o;\n"
            "    if (i == 0) _bA = (MockBuf *)b;\n"
            "    else if (i == 1) _bB = (MockBuf *)b;\n"
            "    else if (i == 2) _bC = (MockBuf *)b;\n"
            "}\n"
            "- (void)setBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i {\n"
            "    (void)l;\n"
            "    int v = 0;\n"
            "    memcpy(&v, p, sizeof(int));\n"
            "    if (i == 3) _M = v;\n"
            "    else if (i == 4) _N = v;\n"
            "    else if (i == 5) _K = v;\n"
            "}\n"
            "- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {\n"
            "    (void)g; (void)t;\n"
            "    const char *mode = getenv(\"OZAKI_MOCK_MODE\");\n"
            "    if (!mode || strcmp(mode, \"verify_mismatch\") == 0) return;\n"
            "    if (_pso && _pso.isInt8 && _M == 128 && _N == 64 && _K == 64 && _bA && _bB && _bC) {\n"
            "        const int8_t *pA = (const int8_t *)_bA.contents;\n"
            "        const int8_t *pB = (const int8_t *)_bB.contents;\n"
            "        int32_t *pC = (int32_t *)_bC.contents;\n"
            "        for (int i = 0; i < _M; i++) {\n"
            "            for (int j = 0; j < _N; j++) {\n"
            "                int32_t acc = 0;\n"
            "                for (int k = 0; k < _K; k++) {\n"
            "                    int8_t bv = _pso.transR ? pB[j * _K + k] : pB[k * _N + j];\n"
            "                    acc += (int32_t)pA[i * _K + k] * (int32_t)bv;\n"
            "                }\n"
            "                pC[i * _N + j] = acc;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
            "- (void)endEncoding {}\n"
            "@end\n"
            "@interface MockCB : NSObject\n"
            "@end\n"
            "@implementation MockCB\n"
            "- (id<MTLComputeCommandEncoder>)computeCommandEncoder { return (id<MTLComputeCommandEncoder>)[MockEnc new]; }\n"
            "- (void)commit {}\n"
            "- (void)waitUntilCompleted { usleep(1000); }\n"
            "- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusCompleted; }\n"
            "@end\n"
            "@interface MockQueue : NSObject\n"
            "@end\n"
            "@implementation MockQueue\n"
            "- (id<MTLCommandBuffer>)commandBuffer { return (id<MTLCommandBuffer>)[MockCB new]; }\n"
            "@end\n"
            "@interface MockDevice : NSObject\n"
            "@end\n"
            "@implementation MockDevice\n"
            "- (NSString *)name { return @\"Mock Apple M2\"; }\n"
            "- (id<MTLCommandQueue>)newCommandQueue { return (id<MTLCommandQueue>)[MockQueue new]; }\n"
            "- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)len options:(MTLResourceOptions)opt {\n"
            "    (void)opt;\n"
            "    return (id<MTLBuffer>)[[MockBuf alloc] initWithLength:len];\n"
            "}\n"
            "@end\n"
            "static id<MTLDevice> ozaki_test_fake_device() { return (id<MTLDevice>)[MockDevice new]; }\n"
            "static id<MTLComputePipelineState> ozaki_test_compile_pso(const char *name, bool trans_r, std::string &err_out) {\n"
            "    const char *mode = getenv(\"OZAKI_MOCK_MODE\");\n"
            "    bool is_int8 = (strncmp(name, \"int8_\", 5) == 0);\n"
            "    if (!mode || strcmp(mode, \"all_fail\") == 0) {\n"
            "        err_out = \"injected Metal pipeline compilation failure\";\n"
            "        return nil;\n"
            "    }\n"
            "    if (strcmp(mode, \"fp16_only\") == 0 && strcmp(name, \"fp16_nt_128x64_4sg\") != 0) {\n"
            "        err_out = \"injected non-fp16 failure\";\n"
            "        return nil;\n"
            "    }\n"
            "    if (strcmp(mode, \"nn_only\") == 0 && strcmp(name, \"int8_nn_128x64_4sg\") != 0) {\n"
            "        err_out = \"injected non-nn failure\";\n"
            "        return nil;\n"
            "    }\n"
            "    if (strcmp(mode, \"verify_mismatch\") == 0 && strcmp(name, \"int8_nt_128x64_4sg\") != 0) {\n"
            "        err_out = \"injected other failure\";\n"
            "        return nil;\n"
            "    }\n"
            "    if (strcmp(mode, \"optional_fp8_fail\") == 0 && strcmp(name, \"fp8e4m3_nt_64x64_4sg\") == 0) {\n"
            "        err_out = \"fp8 unsupported on M2\";\n"
            "        return nil;\n"
            "    }\n"
            "    MockPSO *pso = [MockPSO new];\n"
            "    pso.transR = trans_r ? YES : NO;\n"
            "    pso.isInt8 = is_int8 ? YES : NO;\n"
            "    return (id<MTLComputePipelineState>)pso;\n"
            "}\n"
            f'#include "{mock_mm.as_posix()}"\n',
            encoding="utf-8",
        )
        driver_bin = tmp_path / "bench_matmul2d_mock_driver"
        subprocess.run(
            [
                clangxx, "-std=c++17", "-O2", "-fobjc-arc", "-Wall", "-Wextra",
                "-I", str(REPO_ROOT / "benchmarks" / "phase0" / "common"),
                str(driver_mm), str(bench_common_obj), str(bench_metal_obj),
                "-o", str(driver_bin), "-framework", "Foundation", "-framework", "Metal", "-framework", "IOKit", "-lm",
            ],
            check=True,
        )
        for mode, exp_rc, exp_status, exp_failed, exp_err_sub in (
            ("all_fail", 1, "error", True, "all matmul2d Metal compute pipelines failed"),
            ("fp16_only", 1, "error", True, "no INT8 matmul2d Metal compute pipeline"),
            ("verify_mismatch", 1, "error", True, "passed correctness verification"),
            ("nn_only", 1, "error", True, "no verified INT8 NT matmul2d kernel"),
            ("optional_fp8_fail", 0, "ok", False, ""),
        ):
            res_m = subprocess.run(
                [str(driver_bin), "--quick"],
                env={**os.environ, "OZAKI_MOCK_MODE": mode},
                capture_output=True,
                text=True,
                check=False,
            )
            assert res_m.returncode == exp_rc, f"mode={mode}: rc={res_m.returncode}, out={res_m.stdout}"
            parsed_m = _strict_loads(res_m.stdout)
            assert parsed_m["status"] == exp_status, f"mode={mode}: {parsed_m}"
            assert run_phase0._section_failed(parsed_m) is exp_failed, f"mode={mode}"
            if exp_err_sub:
                assert exp_err_sub in parsed_m.get("error", ""), f"mode={mode}: {parsed_m}"
            else:
                assert "error" not in parsed_m

        # 2b) Real-device PSO failure injection when Metal is accessible
        injected = (
            "id<MTLComputePipelineState> pso = nil;\n"
            "            if (getenv(\"OZAKI_TEST_FAIL_ALL_PSO\")) {\n"
            "                err_str = \"injected Metal pipeline compilation failure\";\n"
            "            } else {\n"
            "                pso = compile_pso(dev, src, sp.lang, err_str);\n"
            "            }"
        )
        fault_mm = tmp_path / "bench_matmul2d_fault.mm"
        fault_mm.write_text(src.replace(needle, injected), encoding="utf-8")
        fault_bin = tmp_path / "bench_matmul2d_fault"
        subprocess.run(
            [
                clangxx, "-std=c++17", "-O2", "-fobjc-arc", "-Wall", "-Wextra",
                "-I", str(REPO_ROOT / "benchmarks" / "phase0" / "common"),
                str(fault_mm), str(bench_common_obj), str(bench_metal_obj),
                "-o", str(fault_bin), "-framework", "Foundation", "-framework", "Metal", "-framework", "IOKit", "-lm",
            ],
            check=True,
        )
        run_env = {**os.environ, "OZAKI_TEST_FAIL_ALL_PSO": "1"}
        res = subprocess.run([str(fault_bin), "--quick"], env=run_env, capture_output=True, text=True, check=False)
        parsed = _strict_loads(res.stdout)
        if parsed.get("available") is True:
            assert res.returncode == 1
            assert parsed["status"] == "error"
            assert parsed.get("error")
            assert len(parsed["kernels"]) == 7
            assert not any(k["compiled"] for k in parsed["kernels"])
            assert parsed["int8_overflow_probe"] == {"available": False}
            assert run_phase0._section_failed(parsed) is True


def test_phase0_merge_allows_full_refresh_of_existing_sections_on_new_environment(monkeypatch, tmp_path):
    """P3: --merge refreshes cleanly when zero old sections are preserved, but still refuses mixed merges."""
    def _fp(mem_gib: int, cores: int, build: str):
        return {
            "cpu_brand": "Apple M5 Pro",
            "mem_bytes": mem_gib * 1024**3,
            "macos_build": build,
            "sdk_version": "27.2",
            "clang_version": "clang-21",
            "metal": {"name": "Apple M5 Pro", "gpu_core_count": cores},
        }

    old_fp = _fp(48, 16, "old-build")
    new_fp = _fp(64, 20, "new-build")
    old_gpu = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M5 Pro",
        "status": "ok",
        "kernels": [{
            "name": "int8_nt_128x64_4sg",
            "compiled": True,
            "verified": True,
            "sweeps": [{"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 8.0, "tops": 17.0}],
        }],
        "int8_overflow_probe": [{
            "K": 131071,
            "status": "ok",
            "expected_i64": 2147467264,
            "observed_i32": 2147467264,
            "all_exact": True,
            "behavior": "exact",
        }],
    }
    new_gpu = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M5 Pro",
        "status": "ok",
        "kernels": [{
            "name": "int8_nt_128x64_4sg",
            "compiled": True,
            "verified": True,
            "sweeps": [{"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.872, "tops": 20.0}],
        }],
        "int8_overflow_probe": [{
            "K": 131071,
            "status": "ok",
            "expected_i64": 2147467264,
            "observed_i32": 2147467264,
            "all_exact": True,
            "behavior": "exact",
        }],
    }

    # 1) Archive with ONLY Metal sections + stale section_fingerprints:
    #    --mode metal --merge replaces ALL stored measurements (preserved == []), so it MUST succeed
    #    and drop stale old_fp / section_fingerprints.
    metal_only_dir = tmp_path / "metal_refresh"
    metal_only_dir.mkdir()
    arch = metal_only_dir / "m5_phase0_results.json"
    arch.write_text(
        json.dumps({
            "fingerprint": old_fp,
            "matmul2d": old_gpu,
            "section_fingerprints": {"matmul2d": old_fp},
            "section_provenance": {"matmul2d": {"fingerprint": old_fp, "git_sha": "oldsha", "quick": False}},
        }),
        encoding="utf-8",
    )

    def _fake_bin(bin_path, args, env):
        if bin_path.name == "bench_matmul2d":
            return dict(new_gpu)
        return _phase0_success(bin_path, args, env)

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: new_fp)
    monkeypatch.setattr(run_phase0, "run_json_bin", _fake_bin)

    # Mixing CPU with old GPU is STILL rejected and leaves archive untouched.
    orig_bytes = arch.read_bytes()
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(metal_only_dir)])
    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    assert arch.read_bytes() == orig_bytes

    # Refreshing Metal-only archive with --mode metal --merge succeeds cleanly.
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "metal", "--merge", "--out-dir", str(metal_only_dir)])
    run_phase0.main()
    refreshed = _strict_loads(arch.read_text(encoding="utf-8"))
    assert refreshed["status"] == "ok"
    assert refreshed["fingerprint"] == new_fp
    assert "section_fingerprints" not in refreshed
    assert set(refreshed["section_provenance"]) == set(run_phase0.METAL_SECTIONS)
    assert refreshed["section_provenance"]["matmul2d"]["fingerprint"] == new_fp
    assert refreshed["matmul2d"]["kernels"][0]["sweeps"][0]["tops"] == 20.0

    # Downstream Phase 2 & Phase 3 accept the refreshed archive on new_fp.
    p2_data = {
        "fingerprint": new_fp,
        "device": "Apple M5 Pro",
        "gate2_single_mod_4096": {"raw_tops": 19.0, "mod_u8_tops": 18.0},
    }
    assert run_phase2_acceptance.phase0_comparison(p2_data, arch)["passed"] is True
    assert run_phase3_report.phase0_peak(arch, new_fp)["status"] == "measured"

    # 2) Archive with BOTH old CPU and old Metal:
    #    --mode metal --merge would preserve old CPU -> MUST still be refused!
    #    --mode all --merge replaces everything -> MUST succeed!
    mixed_dir = tmp_path / "mixed_refresh"
    mixed_dir.mkdir()
    mixed_arch = mixed_dir / "m5_phase0_results.json"
    mixed_arch.write_text(
        json.dumps({
            "fingerprint": old_fp,
            "cpu_blas": {"records": []},
            "matmul2d": old_gpu,
        }),
        encoding="utf-8",
    )
    mixed_orig = mixed_arch.read_bytes()
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "metal", "--merge", "--out-dir", str(mixed_dir)])
    with pytest.raises(SystemExit) as excinfo2:
        run_phase0.main()
    assert excinfo2.value.code == 1
    assert mixed_arch.read_bytes() == mixed_orig

    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "all", "--merge", "--out-dir", str(mixed_dir)])
    run_phase0.main()
    full_refreshed = _strict_loads(mixed_arch.read_text(encoding="utf-8"))
    assert full_refreshed["status"] == "ok"
    assert full_refreshed["fingerprint"] == new_fp
    assert set(full_refreshed["section_provenance"]) == set(run_phase0.ALL_SECTIONS)


def test_phase0_round5_legacy_provenance_empty_sweeps_and_malformed_markdown(monkeypatch, tmp_path):
    """P3: Preserve legacy section_fingerprints git_sha, reject empty sweeps/missing probes, render malformed probes safely."""
    fp = {
        "cpu_brand": "Apple M5 Pro",
        "mem_bytes": 64 * 1024**3,
        "macos_build": "audit",
        "sdk_version": "27.2",
        "clang_version": "clang-21",
        "metal": {"name": "Apple M5 Pro", "gpu_core_count": 20},
    }
    healthy_gpu = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M5 Pro",
        "status": "ok",
        "kernels": [{
            "name": "int8_nt_128x64_4sg",
            "compiled": True,
            "verified": True,
            "sweeps": [{"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.8, "tops": 20.2}],
        }],
        "int8_overflow_probe": [{"K": 131071, "status": "ok", "expected_i64": 2147467264, "observed_i32": 2147467264, "behavior": "exact"}],
        "int8_lowbit_probe": [{
            "case": "k1024_boundary_exact",
            "K": 1024,
            "status": "ok",
            "expected_i64": 16760833,
            "observed_i32_0": 16760833,
            "max_abs_err": 0,
            "mismatch_count": 0,
            "all_exact": True,
        }],
    }

    # 1) Legacy section_fingerprints per-section git_sha MUST be preserved when merging CPU onto old GPU archive
    legacy_dir = tmp_path / "legacy_prov"
    legacy_dir.mkdir()
    arch = legacy_dir / "m5_phase0_results.json"
    top_sha = "1" * 40
    gpu_sha = "2" * 40
    legacy_archive = {
        "fingerprint": fp,
        "git_sha": top_sha,
        "protocol": {"quick": False},
        "matmul2d": healthy_gpu,
        "section_fingerprints": {
            "matmul2d": {"fingerprint": fp, "git_sha": gpu_sha, "quick": False},
        },
    }
    arch.write_text(json.dumps(legacy_archive), encoding="utf-8")
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: fp)
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(legacy_dir)])
    run_phase0.main()
    merged = _strict_loads(arch.read_text(encoding="utf-8"))
    assert merged["status"] == "ok"
    assert "section_fingerprints" not in merged
    assert merged["section_provenance"]["matmul2d"]["git_sha"] == gpu_sha
    assert merged["section_provenance"]["matmul2d"]["fingerprint"] == fp
    assert merged["section_provenance"]["matmul2d"]["quick"] is False

    # A bare fingerprint in the newer table supplies only the fields it knows.
    newer_fp = {**fp, "gpu_measurement_metadata": "current"}
    legacy_archive["section_provenance"] = {"matmul2d": newer_fp}
    arch.write_text(json.dumps(legacy_archive), encoding="utf-8")
    run_phase0.main()
    merged = _strict_loads(arch.read_text(encoding="utf-8"))
    assert merged["matmul2d"] == healthy_gpu
    assert "section_fingerprints" not in merged
    assert merged["section_provenance"]["matmul2d"] == {
        "fingerprint": newer_fp, "git_sha": gpu_sha, "quick": False,
    }

    # Bare legacy fingerprint dict under section_fingerprints migrates cleanly to section_provenance
    bare_dir = tmp_path / "legacy_bare"
    bare_dir.mkdir()
    bare_arch = bare_dir / "m5_phase0_results.json"
    bare_arch.write_text(
        json.dumps({
            "fingerprint": fp,
            "git_sha": top_sha,
            "protocol": {"quick": False},
            "matmul2d": healthy_gpu,
            "section_fingerprints": {"matmul2d": fp},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(bare_dir)])
    run_phase0.main()
    bare_merged = _strict_loads(bare_arch.read_text(encoding="utf-8"))
    assert bare_merged["section_provenance"]["matmul2d"]["fingerprint"] == fp
    assert bare_merged["section_provenance"]["matmul2d"]["git_sha"] == top_sha

    # 2) Empty timing sweep ({"status": "ok"}) or missing int8_overflow_probe MUST fail
    empty_sweep = {
        "benchmark": "matmul2d",
        "status": "ok",
        "available": True,
        "device": "Apple M5 Pro",
        "kernels": [{"name": "int8_nt_fixture", "compiled": True, "verified": True, "sweeps": [{"status": "ok"}]}],
    }
    assert run_phase0._section_failed(empty_sweep) is True
    assert "missing valid shape or timing" in run_phase0._section_failure_summary(empty_sweep)

    missing_probe = {
        "benchmark": "matmul2d",
        "status": "ok",
        "available": True,
        "device": "Apple M5 Pro",
        "kernels": [{"name": "int8_nt_fixture", "compiled": True, "verified": True, "sweeps": [{"M": 512, "N": 512, "K": 512, "status": "ok", "median_ms": 1.0, "tops": 0.5}]}],
    }
    assert run_phase0._section_failed(missing_probe) is True
    assert "overflow probe missing" in run_phase0._section_failure_summary(missing_probe)

    # 3) Malformed probe entries (None) must NOT crash render_phase0_markdown and must keep JSON & MD consistent
    corrupt_dir = tmp_path / "corrupt_probe"
    corrupt_dir.mkdir()
    corrupt_json = corrupt_dir / "m5_phase0_results.json"
    corrupt_md = corrupt_dir / "m5_phase0_summary.md"
    corrupt_md.write_text("# STALE OLD MARKDOWN\n", encoding="utf-8")

    corrupt_mm = json.loads(json.dumps(healthy_gpu))
    corrupt_mm["int8_overflow_probe"][0] = None
    corrupt_mm["int8_lowbit_probe"][0] = "bad_entry"

    def _corrupt_bin(bin_path, args, env):
        if bin_path.name == "bench_matmul2d":
            return corrupt_mm
        return {"status": "ok", "available": True, "records": [None]}

    monkeypatch.setattr(run_phase0, "run_json_bin", _corrupt_bin)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "metal", "--out-dir", str(corrupt_dir)])
    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    out_json = _strict_loads(corrupt_json.read_text(encoding="utf-8"))
    out_md = corrupt_md.read_text(encoding="utf-8")
    assert out_json["status"] in ("partial", "failed")
    assert "matmul2d" in out_json["failed_benchmarks"]
    assert "# STALE OLD MARKDOWN" not in out_md
    assert "malformed (NoneType)" in out_md
    assert "## Benchmark Failures & Missing Sections" in out_md


def test_phase0_round6_provenance_conflict_probe_observations_and_file_modes(monkeypatch, tmp_path):
    """P3: Reject conflicting provenance maps, reject K-only probes, preserve file modes on atomic replace."""
    import stat
    import run_phase3_telemetry

    fp = {
        "cpu_brand": "Apple M5 Pro",
        "mem_bytes": 64 * 1024**3,
        "macos_build": "audit",
        "sdk_version": "27.2",
        "clang_version": "clang-21",
        "metal": {"name": "Apple M5 Pro", "gpu_core_count": 20},
    }
    healthy_gpu = {
        "benchmark": "matmul2d",
        "available": True,
        "device": "Apple M5 Pro",
        "status": "ok",
        "kernels": [{
            "name": "int8_nt_128x64_4sg",
            "compiled": True,
            "verified": True,
            "sweeps": [{"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.8, "tops": 20.2}],
        }],
        "int8_overflow_probe": [
            {"K": 131071, "status": "ok", "expected_i64": 2147467264, "observed_i32": 2147467264, "all_exact": True, "behavior": "exact"},
            {"K": 131072, "status": "ok", "expected_i64": 2147483648, "observed_i32": -2147483648, "all_exact": False, "behavior": "twos_complement_wrap"},
        ],
        "int8_lowbit_probe": [
            {"case": "k1025_pow2_24_plus_1", "K": 1025, "status": "ok", "expected_i64": 16777217, "observed_i32_0": 16777216, "max_abs_err": 1, "mismatch_count": 1024, "all_exact": False},
        ],
    }
    # Legitimate M2 non-exact FP32-lowering & twos_complement_wrap observations MUST pass
    assert run_phase0._section_failed(healthy_gpu) is False

    # 1) Conflicting section_provenance vs section_fingerprints on preserved GPU section MUST refuse merge
    conflict_dir = tmp_path / "conflict"
    conflict_dir.mkdir()
    arch = conflict_dir / "m5_phase0_results.json"
    env_sha = "1" * 40
    gpu_sha = "2" * 40
    arch.write_text(
        json.dumps({
            "fingerprint": fp,
            "git_sha": env_sha,
            "protocol": {"quick": False},
            "matmul2d": healthy_gpu,
            "section_provenance": {"matmul2d": {"fingerprint": fp, "git_sha": env_sha, "quick": False}},
            "section_fingerprints": {"matmul2d": {"fingerprint": fp, "git_sha": gpu_sha, "quick": False}},
        }),
        encoding="utf-8",
    )
    orig_bytes = arch.read_bytes()
    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda build_dir, env: fp)
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(conflict_dir)])
    with pytest.raises(SystemExit) as excinfo:
        run_phase0.main()
    assert excinfo.value.code == 1
    assert arch.read_bytes() == orig_bytes

    # 2) K-only overflow & low-bit probes MUST fail
    k_only_ov = json.loads(json.dumps(healthy_gpu))
    k_only_ov["int8_overflow_probe"] = [{"K": 131071}]
    assert run_phase0._section_failed(k_only_ov) is True
    assert "missing valid observation fields" in run_phase0._section_failure_summary(k_only_ov)

    k_only_lb = json.loads(json.dumps(healthy_gpu))
    k_only_lb["int8_lowbit_probe"] = [{"K": 1024}]
    assert run_phase0._section_failed(k_only_lb) is True
    assert "missing valid observation fields" in run_phase0._section_failure_summary(k_only_lb)

    bad_beh = json.loads(json.dumps(healthy_gpu))
    bad_beh["int8_overflow_probe"][0]["behavior"] = "command_buffer_error"
    assert run_phase0._section_failed(bad_beh) is True

    # 3) Atomic writes preserve existing file modes (0644, 0600, 0640) across both Phase 0 and telemetry write_atomic
    for writer_name, writer in (
        ("phase0", run_phase0._write_text_atomic),
        ("telemetry", run_phase3_telemetry.write_atomic),
    ):
        for mode in (0o644, 0o600, 0o640):
            target = tmp_path / f"{writer_name}_{oct(mode)}.txt"
            target.write_text("old\n", encoding="utf-8")
            target.chmod(mode)
            writer(target, "new\n")
            assert target.read_text(encoding="utf-8") == "new\n"
            assert stat.S_IMODE(target.stat().st_mode) == mode, (writer_name, oct(mode))

    # End-to-end Phase 0 merge preserves 0644 permissions on existing JSON & Markdown
    perm_dir = tmp_path / "perm_merge"
    perm_dir.mkdir()
    p_json = perm_dir / "m5_phase0_results.json"
    p_md = perm_dir / "m5_phase0_summary.md"
    p_json.write_text(
        json.dumps({"fingerprint": fp, "git_sha": env_sha, "protocol": {"quick": False}, "matmul2d": healthy_gpu}),
        encoding="utf-8",
    )
    p_md.write_text("# Old summary\n", encoding="utf-8")
    p_json.chmod(0o644)
    p_md.chmod(0o644)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--merge", "--out-dir", str(perm_dir)])
    run_phase0.main()
    assert stat.S_IMODE(p_json.stat().st_mode) == 0o644
    assert stat.S_IMODE(p_md.stat().st_mode) == 0o644


def test_write_report_pair_preserves_previous_backup_on_double_eio(monkeypatch, tmp_path):
    """If Markdown replace and .previous JSON rollback both fail, keep the .previous backup."""
    archive = tmp_path / "m2_phase0_results_quick.json"
    markdown = tmp_path / "m2_phase0_summary_quick.md"
    previous_json = b'{"previous":true}\n'
    previous_markdown = b"previous Markdown\n"
    archive.write_bytes(previous_json)
    markdown.write_bytes(previous_markdown)
    real_replace = os.replace
    recovery_copies: list[Path] = []

    def fail_both_replaces(source, destination, *args, **kwargs):
        if Path(destination) == markdown:
            raise OSError(errno.EIO, "injected Markdown replace failure")
        if Path(destination) == archive and Path(source).suffix == ".previous":
            recovery = Path(source)
            assert recovery.read_bytes() == previous_json
            recovery_copies.append(recovery)
            raise OSError(errno.EIO, "injected JSON rollback failure")
        return real_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(run_phase0, "get_fingerprint", lambda *_: {"cpu_brand": "Apple M2"})
    monkeypatch.setattr(run_phase0, "run_json_bin", _phase0_success)
    monkeypatch.setattr(sys, "argv", ["run_phase0", "--mode", "cpu", "--quick", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(_atomic_io.os, "replace", fail_both_replaces)
    with pytest.raises(OSError) as exc_info:
        run_phase0.main()
    assert exc_info.value.errno == errno.EIO
    assert "JSON rollback failure" in str(exc_info.value)
    assert len(recovery_copies) == 1
    assert recovery_copies[0].is_file()
    assert recovery_copies[0].read_bytes() == previous_json
    assert json.loads(archive.read_text(encoding="utf-8"))["status"] == "ok"
    assert markdown.read_bytes() == previous_markdown
