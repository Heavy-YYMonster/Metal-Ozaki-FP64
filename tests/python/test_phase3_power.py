import os
from pathlib import Path
import stat

import pytest

import run_phase0
import run_phase3
import run_phase3_reference
import run_phase3_report
import run_phase4
from run_phase3_telemetry import summarize_power_window, write_atomic


def test_zero_cpu_rail_uses_independently_identified_machine_total():
    raw = [{"cpu_mw": 0, "gpu_mw": 55, "total_mw": 18000, "system_mw": 17945}]
    archived = {"source": "mactop", "samples": raw, "mean_combined_w": 0.055,
                "gflops_per_w": 5000}
    revised = summarize_power_window(archived, window_gflops=270.0, archived_mactop_version="v2.1.6")
    assert revised["status"] == "measured"
    assert revised["partial_coverage"] is False
    assert revised["mean_whole_machine_w"] == pytest.approx(18.0)
    assert revised["whole_machine_gflops_per_w"] == pytest.approx(15.0)
    assert revised["cpu_rail_nonzero_samples"] == 0
    assert revised["soc_package_status"] == "incomplete_cpu_rail"
    assert revised["soc_package_w"] is None
    assert revised["soc_package_gflops_per_w"] is None
    assert revised["gpu_mean_w"] == pytest.approx(0.055)
    assert revised["cpu_mean_w"] == pytest.approx(0.0)
    assert revised["samples"] == raw
    assert "gflops_per_w" not in revised


@pytest.mark.parametrize(("source", "version", "residual"),
                         [("mactop", "v2.1.6", 0), ("mactop", "unknown", 15000),
                          ("powermetrics", None, 15000)])
def test_unverified_machine_total_does_not_yield_efficiency(source, version, residual):
    samples = [{"cpu_mw": 0, "gpu_mw": 25, "system_mw": residual, "total_mw": 18000}]
    revised = summarize_power_window({"source": source, "samples": samples},
                                     window_gflops=270, archived_mactop_version=version)
    assert "whole_machine_gflops_per_w" not in revised


@pytest.mark.parametrize("home_dir", ["Users", "home"])
def test_portable_paths_strip_local_user_prefixes(home_dir):
    user_home = Path("/") / home_dir / "alice"
    fake_user_lib = user_home / "private" / "venv" / "libscipy_openblas32.dylib"
    system_lib = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    repo_root = Path(__file__).resolve().parents[2]
    repo_file = repo_root / "results" / "m5_phase0_results.json"

    for fn in (
        run_phase3._portable_path,
        run_phase3_report._portable_path,
        run_phase3_reference._portable_path,
        run_phase4._portable_path,
    ):
        assert fn(fake_user_lib) == "libscipy_openblas32.dylib"
        assert fn(repo_file) == "results/m5_phase0_results.json"

    assert run_phase3_reference._portable_path(system_lib) == system_lib
    assert run_phase4._portable_path(system_lib) == system_lib

    missing_phase0 = run_phase3_report.phase0_peak(
        user_home / "nonexistent" / "m5_phase0_results.json", {}
    )
    assert missing_phase0["source_file"] == "m5_phase0_results.json"


def test_partial_coverage_mid_window_missing_frame_preserves_thermal():
    import io
    import json
    from types import SimpleNamespace
    import run_phase3_telemetry as telem

    records = [
        {"soc_metrics": {"cpu_power": 2, "system_power": 10, "total_power": 12}, "timestamp": "2026-12-04T00:00:00Z", "thermal_state": "Nominal"},
        {"soc_metrics": {}, "timestamp": "2026-12-04T00:00:01Z", "thermal_state": "Serious"},
        {"soc_metrics": {"cpu_power": 2, "system_power": 14, "total_power": 16}, "timestamp": "2026-12-04T00:00:02Z", "thermal_state": "Nominal"},
    ]
    window = {"source": "mactop", "source_version": telem.MACTOP_POWER_SOURCE_VERSION, "samples": []}
    proc = SimpleNamespace(stdout=io.StringIO("\n".join(map(json.dumps, records))))
    telem._read_power(proc, "mactop", window)
    summary = summarize_power_window(window, window_gflops=140.0)
    assert len(window["samples"]) == 3
    assert summary["status"] == "unavailable"
    assert summary["partial_coverage"] is True
    assert summary["whole_machine_sample_count"] == 2
    assert summary["whole_machine_confirmed_ratio"] == pytest.approx(2.0 / 3.0)
    assert summary["thermal_state_counts"] == {"nominal": 2, "serious": 1}
    assert "whole_machine_gflops_per_w" not in summary


@pytest.mark.parametrize("writer", [run_phase0._write_text_atomic, write_atomic], ids=["phase0", "telemetry"])
def test_atomic_report_modes_use_kernel_umask(writer, monkeypatch, tmp_path):
    def reject_umask(_mode):
        pytest.fail("Report writer called os.umask")

    control = tmp_path / "normal.txt"
    control.write_text("control", encoding="utf-8")
    default_mode = stat.S_IMODE(control.stat().st_mode)
    monkeypatch.setattr(os, "umask", reject_umask)

    target = tmp_path / "report.txt"
    writer(target, "résumé\n")
    assert target.read_bytes() == "résumé\n".encode("utf-8")
    assert stat.S_IMODE(target.stat().st_mode) == default_mode

    existing_mode = 0o600 if default_mode != 0o600 else 0o640
    target.chmod(existing_mode)
    writer(target, "updated\n")
    assert target.read_bytes() == b"updated\n"
    assert stat.S_IMODE(target.stat().st_mode) == existing_mode
