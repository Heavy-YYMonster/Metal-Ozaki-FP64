"""Unit and live smoke tests for Phase 5 telemetry, runner, and SVG plotter."""

from __future__ import annotations

import ast
import fcntl
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _atomic_io
import _phase5_plan
import plot_phase5
import run_phase3_telemetry as telem
import run_phase5 as p5
from metal_ozaki.metal import metal_has_phase4_blas
from run_phase4 import SOLVER_METRIC_FIELDS

pytestmark = pytest.mark.archive


HOME_PATH_PREFIXES = tuple(f"/{name}/" for name in ("Users", "home"))


def _solver_is_live() -> bool:
    try:
        from metal_ozaki import solver as ozaki_solver

        return bool(ozaki_solver.solver_available())
    except ImportError:
        return False


requires_phase5_metal = pytest.mark.skipif(
    not (metal_has_phase4_blas() and _solver_is_live()),
    reason="Metal Phase 4/5 BLAS & solver unavailable in this environment",
)


# ---------------------------------------------------------------------------
# 1. Dual-domain mactop telemetry tests (run_phase3_telemetry.py)
# ---------------------------------------------------------------------------


def test_telemetry_dual_domain_full_smc_confirmation():
    samples = [
        {
            "cpu_mw": 1000.0,
            "gpu_mw": 36000.0,
            "ane_mw": 0.0,
            "dram_mw": 8000.0,
            "gpu_sram_mw": 500.0,
            "system_mw": 24500.0,
            "total_mw": 70000.0,
            "thermal_pressure_level": "nominal",
        },
        {
            "cpu_mw": 1200.0,
            "gpu_mw": 38000.0,
            "ane_mw": 0.0,
            "dram_mw": 8800.0,
            "gpu_sram_mw": 500.0,
            "system_mw": 21500.0,
            "total_mw": 70000.0,
            "thermal_pressure_level": "nominal",
        },
    ]
    power = {"source": "mactop", "source_version": "v2.1.6", "samples": samples}
    res = telem.summarize_power_window(power, window_gflops=3500.0)

    assert res["status"] == "measured"
    assert res["domain"] == "whole-machine SMC"
    assert res["mean_whole_machine_w"] == pytest.approx(70.0)
    assert res["whole_machine_gflops_per_w"] == pytest.approx(50.0)
    assert res["whole_machine_confirmed_mean_w"] == pytest.approx(70.0)
    assert res["whole_machine_confirmed_gflops_per_w"] == pytest.approx(50.0)
    assert res["whole_machine_confirmed_ratio"] == pytest.approx(1.0)

    # SoC package = (45.5 + 48.5) / 2 = 47.0 W
    assert res["soc_package_status"] == "measured"
    assert res["soc_package_w"] == pytest.approx(47.0)
    assert res["soc_package_gflops_per_w"] == pytest.approx(3500.0 / 47.0)
    assert res["gpu_mean_w"] == pytest.approx(37.0)
    assert res["cpu_mean_w"] == pytest.approx(1.1)
    assert res["dram_mean_w"] == pytest.approx(8.4)
    assert res["ane_mean_w"] == pytest.approx(0.0)
    assert res["gpu_sram_mean_w"] == pytest.approx(0.5)
    assert res["thermal_state_counts"] == {"nominal": 2}


def test_telemetry_zero_cpu_rail_marks_incomplete_and_omits_bogus_soc_efficiency():
    """M2 CPU BLAS mactop case: cpu_mw==0 with idle gpu_mw=55 and SMC total_mw=18000."""
    samples = [
        {
            "cpu_mw": 0.0,
            "gpu_mw": 55.0,
            "ane_mw": 0.0,
            "dram_mw": 0.0,
            "gpu_sram_mw": 0.0,
            "system_mw": 17945.0,
            "total_mw": 18000.0,
            "thermal_pressure_level": "nominal",
        }
    ]
    power = {"source": "mactop", "source_version": "v2.1.6", "samples": samples}
    res = telem.summarize_power_window(power, window_gflops=270.0)

    assert res["status"] == "measured"
    assert res["cpu_rail_nonzero_samples"] == 0
    assert res["soc_package_status"] == "incomplete_cpu_rail"
    assert res["soc_package_w"] is None
    assert res["soc_package_gflops_per_w"] is None
    assert res["gpu_mean_w"] == pytest.approx(0.055)
    assert res["cpu_mean_w"] == pytest.approx(0.0)
    assert res["mean_whole_machine_w"] == pytest.approx(18.0)
    assert res["whole_machine_gflops_per_w"] == pytest.approx(15.0)


def test_telemetry_dual_domain_partial_zero_system_mw_preserves_strict_smc():
    """Reproduces the M5 Pro steady-state case where 1 sample has system_mw == 0."""
    samples = [
        {
            "cpu_mw": 1000.0,
            "gpu_mw": 36000.0,
            "ane_mw": 0.0,
            "dram_mw": 8000.0,
            "gpu_sram_mw": 0.0,
            "system_mw": 25000.0,
            "total_mw": 70000.0,
            "thermal_pressure_level": "nominal",
        },
        {
            "cpu_mw": 1000.0,
            "gpu_mw": 36000.0,
            "ane_mw": 0.0,
            "dram_mw": 8000.0,
            "gpu_sram_mw": 0.0,
            "system_mw": 35000.0,
            "total_mw": 80000.0,
            "thermal_pressure_level": "fair",
        },
        {
            # Single unconfirmed SMC glitch sample (system_mw == 0)
            "cpu_mw": 1000.0,
            "gpu_mw": 36000.0,
            "ane_mw": 6000.0,
            "dram_mw": 8000.0,
            "gpu_sram_mw": 0.0,
            "system_mw": 0.0,
            "total_mw": 51000.0,
            "thermal_pressure_level": "fair",
        },
    ]
    power = {"source": "mactop", "source_version": "v2.1.6", "samples": samples}
    res = telem.summarize_power_window(power, window_gflops=3000.0)

    # Existing strict whole-machine behavior preserved 100%
    assert res["status"] == "unavailable"
    assert "mean_whole_machine_w" not in res
    assert "whole_machine_gflops_per_w" not in res
    assert res["whole_machine_sample_count"] == 2

    # Parallel dual-domain metrics cleanly populated over confirmed subset & all SoC rails
    assert res["whole_machine_confirmed_ratio"] == pytest.approx(2.0 / 3.0)
    assert res["whole_machine_confirmed_mean_w"] == pytest.approx(75.0)
    assert res["whole_machine_confirmed_gflops_per_w"] == pytest.approx(3000.0 / 75.0)

    # SoC package mean = (45 + 45 + 51) / 3 = 47.0 W
    assert res["soc_package_w"] == pytest.approx(47.0)
    assert res["soc_package_gflops_per_w"] == pytest.approx(3000.0 / 47.0)
    assert res["gpu_mean_w"] == pytest.approx(36.0)
    assert res["cpu_mean_w"] == pytest.approx(1.0)
    assert res["dram_mean_w"] == pytest.approx(8.0)
    assert res["ane_mean_w"] == pytest.approx(2.0)
    assert res["thermal_state_counts"] == {"nominal": 1, "fair": 2}


def test_telemetry_recompute_strips_stale_soc_fields_on_invalid_version():
    stale = {
        "source": "mactop",
        "source_version": "v9.9.9",
        "samples": [{"cpu_mw": 100, "gpu_mw": 100, "system_mw": 100, "total_mw": 300}],
        "soc_package_status": "measured",
        "soc_package_w": 999.0,
        "soc_package_gflops_per_w": 1234.0,
        "whole_machine_confirmed_mean_w": 999.0,
    }
    res = telem.summarize_power_window(stale, window_gflops=100.0)
    assert res["status"] == "unavailable"
    assert "soc_package_status" not in res
    assert "soc_package_w" not in res
    assert "soc_package_gflops_per_w" not in res
    assert "whole_machine_confirmed_mean_w" not in res


# ---------------------------------------------------------------------------
# 2. Zero bare asserts (python -O compliance) across all Phase 5 files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod", [_atomic_io, _phase5_plan, telem, p5, plot_phase5])
def test_runtime_modules_have_no_bare_asserts(mod):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_lines == [], f"Found runtime assert(s) in {mod.__name__}: lines {assert_lines}"


# ---------------------------------------------------------------------------
# 3. CLI parsing, advisory flock lockfile, RAM preflight, and s* detection
# ---------------------------------------------------------------------------


def test_parse_args_and_validation():
    full = p5.parse_args([])
    assert full.sections == ["spectrum", "solver", "energy"]
    assert full.quick is False
    assert full.batches == 2
    assert full.samples == 3
    assert full.energy_seconds == 60.0
    assert full.lock_file is None

    quick = p5.parse_args(
        [
            "--build-dir",
            "build",
            "--out-dir",
            "results",
            "--sections",
            "spectrum,solver,energy,spectrum",
            "--quick",
            "--lock-file",
            "/tmp/m5_pro_bench.lock",
        ]
    )
    assert quick.quick is True
    assert quick.sections == ["spectrum", "solver", "energy"]
    assert quick.batches == 1
    assert quick.samples == 1
    assert quick.energy_seconds == 5.0
    assert quick.lock_file == Path("/tmp/m5_pro_bench.lock")

    for bad in (
        ["--sections", ""],
        ["--sections", "bogus"],
        ["--batches", "0"],
        ["--samples", "0"],
        ["--warmups", "-1"],
        ["--energy-seconds", "0"],
        ["--energy-seconds", "nan"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            p5.parse_args(bad)
        assert exc_info.value.code != 0


def test_advisory_lock_blocks_concurrent_lock_and_releases(tmp_path):
    lock_file = tmp_path / "subdir" / "bench.lock"

    # None lock_path is a clean no-op
    with p5.advisory_lock(None) as acquired:
        assert acquired is None

    with p5.advisory_lock(lock_file) as acquired:
        assert acquired == lock_file
        assert lock_file.is_file()
        assert f"pid={os.getpid()}" in lock_file.read_text(encoding="utf-8")

        # Separate file descriptor must observe the active exclusive flock
        probe_fd = os.open(str(lock_file), os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)

    # After exiting context manager, another descriptor can lock immediately
    probe_fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe_fd, fcntl.LOCK_UN)
    finally:
        os.close(probe_fd)


def test_solver_ram_preflight_m2_16gb_skips_16384_m5_64gb_runs_all():
    gib = 2**30
    # 16 GiB host (e.g. M2 16 GiB): runs up to 8192, cleanly skips 16384
    pf_m2_8192 = p5.solver_ram_preflight(
        8192, host_ram_bytes=16 * gib, working_set_bytes=12 * gib, max_buffer_length=8 * gib, s=16, nb=512
    )
    pf_m2_16384 = p5.solver_ram_preflight(
        16384, host_ram_bytes=16 * gib, working_set_bytes=12 * gib, max_buffer_length=8 * gib, s=16, nb=512
    )
    assert pf_m2_8192["status"] == "ready"
    assert pf_m2_16384["status"] == "skipped"
    assert pf_m2_16384["reasons"]

    # 64 GiB host (M5 Pro 64 GiB): runs all sizes 1024..16384
    for n in p5.FULL_SOLVER_SIZES:
        pf_m5 = p5.solver_ram_preflight(
            n, host_ram_bytes=64 * gib, working_set_bytes=48 * gib, max_buffer_length=32 * gib, s=16, nb=512
        )
        assert pf_m5["status"] == "ready", f"M5 Pro 64 GiB unexpectedly skipped N={n}: {pf_m5['reasons']}"


def test_find_min_s_reaching_fp64_sustained_crossover():
    rows = [
        {"s": 12, "max_ulp": 5000, "err_elem": 1e-13},
        {"s": 14, "max_ulp": 250, "err_elem": 1.8e-16},  # err_elem <= 2.22e-16, max_ulp > 1
        {"s": 16, "max_ulp": 0, "err_elem": 0.0},
        {"s": 18, "max_ulp": 0, "err_elem": 0.0},
    ]
    assert p5.find_min_s_reaching_fp64(rows, criterion="combined") == 14
    assert p5.find_min_s_reaching_fp64(rows, criterion="err_elem") == 14
    assert p5.find_min_s_reaching_fp64(rows, criterion="ulp") == 16

    # Never reaches FP64
    bad_rows = [
        {"s": 12, "max_ulp": 999999, "err_elem": 1e-10},
        {"s": 24, "max_ulp": 500, "err_elem": 1e-13},
    ]
    assert p5.find_min_s_reaching_fp64(bad_rows, criterion="combined") is None


def test_solver_section_graceful_gpu_dsyrk_detection_and_fallback(monkeypatch):
    class _FakeCtx:
        memory_limits = {
            "max_buffer_length_bytes": 32 * 2**30,
            "recommended_working_set_bytes": 48 * 2**30,
        }

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def trim_workspace(self):
            return None

    def _make_fake_solver(with_gpu_dsyrk: bool):
        class _FakeSolver:
            CHOL_MODE_MAP = (
                {"full_gemm": 0, "blocked_syrk": 1, "gpu_dsyrk": 2}
                if with_gpu_dsyrk
                else {"full_gemm": 0, "blocked_syrk": 1}
            )
            if with_gpu_dsyrk:
                OZAKI_CHOL_GPU_DSYRK = 2

            def solver_available(self):
                return True

            def make_lu_matrix(self, n, kind="hpl", seed=0):
                return np.eye(n, dtype=np.float64)

            def make_spd_matrix(self, n, seed=0):
                return np.eye(n, dtype=np.float64)

            def hybrid_lu_solve(self, ctx, A, b, **kwargs):
                return {
                    "x": b.copy(),
                    "lu": A.copy(),
                    "ipiv": np.arange(A.shape[0], dtype=np.int32),
                    "info": 0,
                    "profile": {
                        "total_ms": 10.0,
                        "cpu_panel_ms": 2.0,
                        "cpu_swap_ms": 0.2,
                        "cpu_trsm_ms": 0.8,
                        "gpu_trailing_ms": 7.0,
                        "cpu_diag_syrk_ms": 0.0,
                        "lookahead_overlap_ms": 1.0,
                        "nocopy_active": 1,
                    },
                    "metrics": {
                        "rel_res_inf": 1e-15,
                        "rel_res_2": 8e-16,
                        "hpl_backward_err": 0.004,
                        "factor_res": 2e-18,
                    },
                }

            def hybrid_cholesky_solve(self, ctx, A, b, **kwargs):
                return {
                    "x": b.copy(),
                    "L": A.copy(),
                    "info": 0,
                    "profile": {
                        "total_ms": 6.0 if kwargs.get("chol_mode") == "gpu_dsyrk" else 8.0,
                        "cpu_panel_ms": 1.0,
                        "cpu_swap_ms": 0.0,
                        "cpu_trsm_ms": 0.5,
                        "gpu_trailing_ms": 4.5,
                        "cpu_diag_syrk_ms": 0.0 if kwargs.get("chol_mode") == "gpu_dsyrk" else 1.5,
                        "lookahead_overlap_ms": 0.0,
                        "nocopy_active": 1,
                    },
                    "metrics": {
                        "rel_res_inf": 5e-16,
                        "rel_res_2": 4e-16,
                        "hpl_backward_err": 0.002,
                        "factor_res": 1e-18,
                    },
                }

        return _FakeSolver()

    monkeypatch.setattr(p5, "MetalContext", _FakeCtx)
    monkeypatch.setattr(p5, "_openblas_lapack_available", lambda: True)
    fp = {"mem_bytes": 64 * 2**30}

    # Pre-merge: no gpu_dsyrk -> gracefully falls back to blocked_syrk
    monkeypatch.setattr(p5, "_import_solver_module", lambda: _make_fake_solver(False))
    sec_pre = p5.run_section_solver(quick=True, seed=1, batches=1, samples=1, warmups=0, fingerprint=fp)
    assert sec_pre["gpu_dsyrk_supported"] is False
    assert sec_pre["gpu_dsyrk_fallback"] == "blocked_syrk"
    chol_names_pre = {r["name"] for r in sec_pre["cholesky"]["512"]}
    assert "chol_blocked_syrk_openblas" in chol_names_pre
    assert "chol_gpu_dsyrk_openblas" not in chol_names_pre

    # Post-merge: gpu_dsyrk detected -> compares gpu_dsyrk vs blocked_syrk vs native
    monkeypatch.setattr(p5, "_import_solver_module", lambda: _make_fake_solver(True))
    sec_post = p5.run_section_solver(quick=True, seed=1, batches=1, samples=1, warmups=0, fingerprint=fp)
    assert sec_post["gpu_dsyrk_supported"] is True
    assert sec_post["gpu_dsyrk_fallback"] is None
    chol_names_post = {r["name"] for r in sec_post["cholesky"]["512"]}
    assert {
        "chol_gpu_dsyrk_openblas",
        "chol_gpu_dsyrk_accel",
        "chol_blocked_syrk_openblas",
        "chol_blocked_syrk_accel",
        "chol_native_openblas",
        "chol_native_accelerate",
    }.issubset(chol_names_post)


# ---------------------------------------------------------------------------
# 4. Schema, strict RFC 8259 JSON, home path sanitization, and SVG XML validation
# ---------------------------------------------------------------------------


def _mock_phase5_result(*, quick: bool = False) -> dict:
    primary_n = 256 if quick else 4096
    anchor_n = 512 if quick else 8192
    shape_plan = p5._spectrum_shape_plan(quick)
    s_list = list(shape_plan[primary_n])
    dists = {}
    for d_idx, spec in enumerate(p5.SPECTRUM_DISTRIBUTIONS):
        modes = {}
        for mode_name in ("FAST", "ACCU"):
            rows = []
            for sv in s_list:
                # Synthetic monotone convergence curve (uniform & hpl cross FP64 at s <= 16)
                shift = d_idx * 1.5 - (1.0 if mode_name == "ACCU" else 0.0)
                exp = max(-18.0, -12.0 - (sv - 12) * 1.45 + shift)
                err = 0.0 if exp <= -17.5 else (10.0 ** exp)
                max_ulp = 0 if err == 0.0 else max(1, int(err / 1e-16))
                rows.append(
                    {
                        "s": sv,
                        "scale_mode": mode_name,
                        "median_ms": 30.0 * (sv / 14.0),
                        "tflops": 3.6 * (14.0 / sv),
                        "err_elem": err,
                        "max_ulp": max_ulp,
                        "quantized_max_ulp": 0,
                        "quantized_mismatch_count": 0,
                        "residue_mismatch_count": 0,
                        "range_violations": 0,
                        "crt_wrap_violations": 0,
                        "gemm_vs_phase3_mismatches": 0,
                        "point_count": 64,
                        "meets_fp64": (max_ulp <= 1) or (err <= p5.FP64_EPS),
                    }
                )
            modes[mode_name] = rows
        dists[spec.key] = {
            "key": spec.key,
            "label": spec.label,
            "native_fp64": {"err_elem": 1.1e-16, "max_ulp": 1, "point_count": 64},
            "min_s_fp64": {m: p5.find_min_s_reaching_fp64(modes[m]) for m in ("FAST", "ACCU")},
            "min_s_ulp_le_1": {m: p5.find_min_s_reaching_fp64(modes[m], criterion="ulp") for m in ("FAST", "ACCU")},
            "modes": modes,
        }

    solver_sizes = list(p5.QUICK_SOLVER_SIZES if quick else p5.FULL_SOLVER_SIZES)
    batches, samples = 2, 3
    plans = p5._solver_configs(has_openblas=True, has_gpu_dsyrk=True)
    solver_groups = {family: {} for family in plans}
    pf_map = {}
    metrics = {
        "info": 0,
        "rel_res_inf": 5e-18,
        "rel_res_2": 4e-18,
        "rel_res_inf_nonfinite": False,
        "rel_res_2_nonfinite": False,
        "has_nonfinite_metrics": False,
        "hpl_backward_err": 0.003,
        "hpl_backward_err_nonfinite": False,
        "factor_res": 2e-18,
        "factor_res_nonfinite": False,
    }
    for n in solver_sizes:
        pf_map[str(n)] = {"status": "ready", "reasons": []}
        n_batches, n_samples = p5._solver_sample_counts(n, batches, samples)
        for family, configs in plans.items():
            solver_groups[family][str(n)] = [
                {
                    "name": name,
                    "nb": 512,
                    "N": n,
                    "status": "measured",
                    "all_samples_info_zero": True,
                    "total_ms": 100.0 + index,
                    "gflops": (250.0 + index) * math.log2(n / 256.0),
                    "nocopy_active": True,
                    **metrics,
                    "samples": [
                        {"batch": batch, **metrics}
                        for batch in range(n_batches)
                        for _ in range(n_samples)
                    ],
                }
                for index, name in enumerate(configs)
            ]

    res = {
        "schema_version": p5.PHASE5_SCHEMA_VERSION,
        "phase": "phase5",
        "platform": "m5_pro",
        "is_apple10": True,
        "source": {"git_short_sha": "phase5-fixture-snapshot", "metal_library_sha256": "a" * 64},
        "fingerprint": {
            "cpu_brand": "Apple M5 Pro",
            "ncpu": 18,
            "mem_bytes": 256 * 2**20,
            "macos_version": "27.3",
            "macos_build": "26C5047e",
            "sdk_version": "27.2",
            "clang_version": "Apple LLVM 21.0.0",
            "metal": {"name": "Apple M5 Pro", "gpu_core_count": 20, "apple10": 1, "active_tile": [128, 64, 4]},
        },
        "protocol": {
            "quick": quick,
            "sections": ["spectrum", "solver", "energy"],
            "batches": batches,
            "samples": samples,
            "warmups": 1,
            "energy_seconds": 60.0,
        },
        "sections": {
            "spectrum": {
                "status": "measured",
                "shapes": {
                    str(primary_n): {
                        "status": "measured", "shape": [primary_n] * 3,
                        "s_values": s_list, "distributions": dists,
                    },
                    str(anchor_n): {
                        "status": "skipped", "shape": [anchor_n] * 3,
                        "s_values": list(shape_plan[anchor_n]), "distributions": {},
                        "ram_preflight": p5.spectrum_ram_preflight(
                            anchor_n, max(shape_plan[anchor_n]), host_ram_bytes=256 * 2**20,
                        ),
                    },
                },
            },
            "solver": {
                "status": "measured",
                "s": 16,
                "sizes": solver_sizes,
                "measured_sizes": solver_sizes,
                "skipped_sizes": [],
                "gpu_dsyrk_supported": True,
                "openblas_lapack_available": True,
                "ram_preflight": pf_map,
                **solver_groups,
                "summary": {"max_hpl_backward_err": 0.004},
            },
            "energy": {
                "status": "measured",
                "window_seconds": 5.0 if quick else 60.0,
                "shapes": (
                    {
                        "1024": {
                            "status": "measured",
                            "shape": [1024, 1024, 1024],
                            "workloads": [
                                {
                                    "workload": "metal_s14",
                                    "backend": "metal",
                                    "s": 14,
                                    "shape": [1024, 1024, 1024],
                                    "status": "measured",
                                    "window_gflops": 2400.0,
                                    "soc_package_w": 42.0,
                                    "soc_package_gflops_per_w": 57.1,
                                    "whole_machine_w": None,
                                    "whole_machine_gflops_per_w": None,
                                    "whole_machine_confirmed_mean_w": 75.0,
                                    "whole_machine_confirmed_gflops_per_w": 32.0,
                                    "whole_machine_confirmed_ratio": 1.0,
                                    "gpu_mean_w": 33.0,
                                    "cpu_mean_w": 1.0,
                                    "dram_mean_w": 8.0,
                                    "thermal_before": "nominal",
                                    "thermal_after": "nominal",
                                },
                                {
                                    "workload": "metal_s16",
                                    "backend": "metal",
                                    "s": 16,
                                    "shape": [1024, 1024, 1024],
                                    "status": "measured",
                                    "window_gflops": 2100.0,
                                    "soc_package_w": 43.0,
                                    "soc_package_gflops_per_w": 48.8,
                                    "whole_machine_w": None,
                                    "whole_machine_gflops_per_w": None,
                                    "whole_machine_confirmed_mean_w": 77.0,
                                    "whole_machine_confirmed_gflops_per_w": 27.3,
                                    "whole_machine_confirmed_ratio": 1.0,
                                    "gpu_mean_w": 34.0,
                                    "cpu_mean_w": 1.0,
                                    "dram_mean_w": 8.0,
                                    "thermal_before": "nominal",
                                    "thermal_after": "nominal",
                                },
                                {
                                    "workload": "cpu_accelerate",
                                    "backend": "accelerate",
                                    "s": None,
                                    "shape": [1024, 1024, 1024],
                                    "status": "measured",
                                    "window_gflops": 520.0,
                                    "soc_package_w": 17.0,
                                    "soc_package_gflops_per_w": 30.6,
                                    "whole_machine_w": 29.0,
                                    "whole_machine_gflops_per_w": 17.9,
                                    "whole_machine_confirmed_mean_w": 29.0,
                                    "whole_machine_confirmed_gflops_per_w": 17.9,
                                    "whole_machine_confirmed_ratio": 1.0,
                                    "gpu_mean_w": 0.1,
                                    "cpu_mean_w": 16.2,
                                    "dram_mean_w": 0.7,
                                    "thermal_before": "nominal",
                                    "thermal_after": "nominal",
                                },
                            ],
                        }
                    }
                    if quick
                    else {
                        "4096": {
                            "status": "measured",
                            "shape": [4096, 4096, 4096],
                            "workloads": [
                                {
                                    "workload": "metal_s14",
                                    "backend": "metal",
                                    "s": 14,
                                    "shape": [4096, 4096, 4096],
                                    "status": "measured",
                                    "window_gflops": 3590.0,
                                    "soc_package_w": 46.2,
                                    "soc_package_gflops_per_w": 77.7,
                                    "whole_machine_w": None,
                                    "whole_machine_gflops_per_w": None,
                                    "whole_machine_confirmed_mean_w": 92.0,
                                    "whole_machine_confirmed_gflops_per_w": 39.02,
                                    "whole_machine_confirmed_ratio": 219.0 / 220.0,
                                    "gpu_mean_w": 36.7,
                                    "cpu_mean_w": 1.1,
                                    "dram_mean_w": 8.4,
                                    "thermal_before": "nominal",
                                    "thermal_after": "nominal",
                                },
                                {
                                    "workload": "metal_s16",
                                    "backend": "metal",
                                    "s": 16,
                                    "shape": [4096, 4096, 4096],
                                    "status": "measured",
                                    "window_gflops": 3150.0,
                                    "soc_package_w": 47.0,
                                    "soc_package_gflops_per_w": 67.0,
                                    "whole_machine_w": None,
                                    "whole_machine_gflops_per_w": None,
                                    "whole_machine_confirmed_mean_w": 94.0,
                                    "whole_machine_confirmed_gflops_per_w": 33.51,
                                    "whole_machine_confirmed_ratio": 1.0,
                                    "gpu_mean_w": 37.4,
                                    "cpu_mean_w": 1.1,
                                    "dram_mean_w": 8.5,
                                    "thermal_before": "nominal",
                                    "thermal_after": "nominal",
                                },
                                {
                                    "workload": "cpu_accelerate",
                                    "backend": "accelerate",
                                    "s": None,
                                    "shape": [4096, 4096, 4096],
                                    "status": "measured",
                                    "window_gflops": 574.0,
                                    "soc_package_w": 17.0,
                                    "soc_package_gflops_per_w": 33.8,
                                    "whole_machine_w": 29.2,
                                    "whole_machine_gflops_per_w": 19.66,
                                    "whole_machine_confirmed_mean_w": 29.2,
                                    "whole_machine_confirmed_gflops_per_w": 19.66,
                                    "whole_machine_confirmed_ratio": 1.0,
                                    "gpu_mean_w": 0.1,
                                    "cpu_mean_w": 16.2,
                                    "dram_mean_w": 0.7,
                                    "thermal_before": "nominal",
                                    "thermal_after": "nominal",
                                },
                            ],
                        },
                        "8192": {
                            "status": "skipped",
                            "shape": [8192, 8192, 8192],
                            "ram_preflight": p5.spectrum_ram_preflight(
                                8192, 16, host_ram_bytes=256 * 2**20, include_accu=False,
                            ),
                            "workloads": [],
                        },
                    }
                ),
            },
        },
        "figures": {},
    }
    res["gates"] = p5.classify_phase5_gates(res)
    return res


def test_plot_phase5_generates_valid_xml_svgs_and_strict_json(tmp_path):
    res = _mock_phase5_result()
    payload = json.dumps(p5._sanitize_json(res), indent=2, allow_nan=False)
    assert all(prefix not in payload for prefix in HOME_PATH_PREFIXES)
    decoded = json.loads(payload)
    assert decoded["gates"]["overall_passed"] is True

    written = plot_phase5.generate_phase5_figures(decoded, tmp_path / "figures", prefix="m5_pro")
    expected_names = {
        "pareto_spectrum": "m5_pro_pareto_spectrum.svg",
        "solver_scaling": "m5_pro_solver_scaling.svg",
        "energy_efficiency": "m5_pro_energy_efficiency.svg",
    }
    assert set(written) == set(expected_names)
    for key, expected_fname in expected_names.items():
        svg_path = written[key]
        assert svg_path.name == expected_fname
        svg_text = svg_path.read_text(encoding="utf-8")
        assert all(prefix not in svg_text for prefix in HOME_PATH_PREFIXES)
        assert "NaN" not in svg_text
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert root.attrib.get("viewBox")

    # Placeholder SVGs when sections are missing must also parse as valid XML
    empty_res = {"platform": "m5_pro", "fingerprint": {"cpu_brand": "Apple M5 Pro"}, "sections": {}}
    for fn in (
        plot_phase5.render_pareto_spectrum_svg,
        plot_phase5.render_solver_scaling_svg,
        plot_phase5.render_energy_efficiency_svg,
    ):
        root = ET.fromstring(fn(empty_res))
        assert root.tag.endswith("svg")

    md = p5.render_markdown(decoded)
    assert all(prefix not in md for prefix in HOME_PATH_PREFIXES)
    assert "# Metal-Ozaki-FP64 Phase 5 Report — Apple M5 Pro" in md
    assert "## Section 1 — Precision-Throughput Pareto Spectrum (`spectrum`)" in md
    assert "## Section 2 — Large-N Hybrid Solver Scaling (`solver`)" in md
    assert "## Section 3 — Dual-Domain `mactop` Energy Comparison (`energy`)" in md

    # Also test the plot_phase5 CLI and home path sanitization in power telemetry.
    json_in = tmp_path / "m5_pro_phase5_acceptance.json"
    json_in.write_text(payload, encoding="utf-8")
    cli_fig_dir = tmp_path / "cli_figs"
    assert plot_phase5.main(["--input", str(json_in), "--out-dir", str(cli_fig_dir)]) == 0
    for fname in expected_names.values():
        assert (cli_fig_dir / fname).is_file()
        assert ET.fromstring((cli_fig_dir / fname).read_text(encoding="utf-8")).tag.endswith("svg")

    for prefix in HOME_PATH_PREFIXES:
        command = [str(Path(prefix) / "alice" / "bin" / "mactop"), "--headless"]
        sanitized_pwr = p5._sanitize_power_record({"command": command, "status": "measured"})
        assert sanitized_pwr["command"] == ["mactop", "--headless"]


# ---------------------------------------------------------------------------
# 4b. Audit B regressions (P1-1, P1-2, P2-3, P3-5)
# ---------------------------------------------------------------------------


def test_audit_spectrum_64_detects_corrupted_gpu_residues_even_if_crt_matches():
    """P1-1(a): quant_expected must be reconstructed from exp_res, not GPU dev_res."""
    rng = np.random.default_rng(12345)
    A = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(4, 4)), dtype=np.float64)
    B = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(4, 4)), dtype=np.float64)
    points = [(0, 0), (1, 2), (2, 3), (3, 1)]
    s = 12
    moduli = p5.STANDARD_MODULI[:s]
    m_prod = math.prod(moduli)
    weights = [(m_prod // m) * pow(m_prod // m, -1, m) for m in moduli]
    truth_cache = p5._precompute_fraction_truth(A, B, points)

    mu_val = 20
    nu_val = 20
    scale = p5._pow2_fraction(-(mu_val + nu_val))

    C_clean = np.zeros((4, 4), dtype=np.float64)
    exp_rems: list[list[int]] = []
    for i, j in points:
        a_ints = p5._vec_trunc_scaled_ints(A[i, :], mu_val)
        b_ints = p5._vec_trunc_scaled_ints(B[:, j], nu_val)
        z_exact = sum(x * y for x, y in zip(a_ints, b_ints, strict=True))
        res = [z_exact % m for m in moduli]
        exp_rems.append(res)
        rec = sum(r * w for r, w in zip(res, weights, strict=True)) % m_prod
        if rec > m_prod // 2:
            rec -= m_prod
        C_clean[i, j] = 0.0 if rec == 0 else p5.exact_f64_rne(p5.Fraction(rec) * scale)

    clean_samples = {
        "mu": [mu_val] * len(points),
        "nu": [nu_val] * len(points),
        "remainders": exp_rems,
    }
    clean_audit = p5._audit_spectrum_64(
        A, B, C_clean, C_clean.copy(), clean_samples, s=s, points=points, truth_cache=truth_cache
    )
    assert clean_audit["residue_mismatch_count"] == 0
    assert clean_audit["quantized_mismatch_count"] == 0
    assert clean_audit["quantized_max_ulp"] == 0
    assert clean_audit["range_violations"] == 0
    assert clean_audit["crt_wrap_violations"] == 0

    # Corrupt one GPU residue and reconstruct BOTH C_gemm and C_p3 from the corrupted residue
    corrupt_rems = [list(r) for r in exp_rems]
    corrupt_rems[0][0] = (corrupt_rems[0][0] + 1) % moduli[0]
    rec_bad = sum(r * w for r, w in zip(corrupt_rems[0], weights, strict=True)) % m_prod
    if rec_bad > m_prod // 2:
        rec_bad -= m_prod
    C_corrupt = C_clean.copy()
    C_corrupt[points[0][0], points[0][1]] = (
        0.0 if rec_bad == 0 else p5.exact_f64_rne(p5.Fraction(rec_bad) * scale)
    )
    corrupt_samples = {
        "mu": [mu_val] * len(points),
        "nu": [nu_val] * len(points),
        "remainders": corrupt_rems,
    }
    corrupt_audit = p5._audit_spectrum_64(
        A, B, C_corrupt, C_corrupt.copy(), corrupt_samples, s=s, points=points, truth_cache=truth_cache
    )
    assert corrupt_audit["residue_mismatch_count"] == 1
    assert corrupt_audit["quantized_mismatch_count"] == 1
    assert corrupt_audit["quantized_max_ulp"] > 0


@pytest.mark.parametrize(
    ("field", "bad_count"),
    [
        ("quantized_max_ulp", 1),
        ("residue_mismatch_count", 64),
        ("range_violations", 3),
        ("crt_wrap_violations", 2),
        ("gemm_vs_phase3_mismatches", 1),
        ("quantized_mismatch_count", 1),
    ],
)
def test_classify_phase5_gates_fails_on_any_spectrum_invariant_violation(field, bad_count):
    res = _mock_phase5_result()
    row0 = res["sections"]["spectrum"]["shapes"]["4096"]["distributions"]["uniform"]["modes"]["FAST"][0]
    row0[field] = bad_count

    gates = p5.classify_phase5_gates(res)
    spec_gate = gates["checks"]["spectrum_numerics"]
    assert spec_gate["status"] == "failed"
    assert spec_gate["meets_target"] is False
    assert gates["any_gate_failed"] is True
    assert gates["overall_passed"] is False
    assert spec_gate[field] == bad_count
    assert f"{field}={bad_count}" in spec_gate["reason"]


_MISSING = object()


@pytest.mark.parametrize("field", (
    "quantized_max_ulp", "quantized_mismatch_count", "residue_mismatch_count",
    "range_violations", "crt_wrap_violations", "gemm_vs_phase3_mismatches", "point_count",
))
@pytest.mark.parametrize("value", (_MISSING, None, False, 0.0, "0", -1))
def test_spectrum_gate_requires_strict_integer_fields(field, value):
    result = _mock_phase5_result()
    row = result["sections"]["spectrum"]["shapes"]["4096"]["distributions"]["cancel"]["modes"]["ACCU"][0]
    if value is _MISSING:
        del row[field]
    else:
        row[field] = value
    gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert f"missing or invalid {field}" in gate["reason"]


@pytest.mark.parametrize("quick", (False, True))
@pytest.mark.parametrize("removal", ("shape", "uniform", "hpl", "FAST", "ACCU", "row"))
def test_spectrum_gate_requires_protocol_primary_shape_and_rows(quick, removal):
    result = _mock_phase5_result(quick=quick)
    shapes = result["sections"]["spectrum"]["shapes"]
    key = "256" if quick else "4096"
    other_key = "4096" if quick else "256"
    assert p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]["status"] == "passed"
    if removal == "shape":
        shapes[other_key] = shapes.pop(key)
    elif removal in ("uniform", "hpl"):
        del shapes[key]["distributions"][removal]
    else:
        modes = shapes[key]["distributions"]["uniform"]["modes"]
        if removal == "row":
            modes["FAST"].pop(0)
        else:
            del modes[removal]
    gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert key in gate["reason"]


@pytest.fixture
def m5_phase5_archive():
    source = Path(__file__).resolve().parents[2] / "results" / "m5_pro_phase5_acceptance.json"
    return json.loads(source.read_text(encoding="utf-8"))


def test_spectrum_gate_reclassifies_m5_archive(m5_phase5_archive):
    result = m5_phase5_archive
    gates = p5.classify_phase5_gates(result)
    checks = gates["checks"]
    assert gates["overall_passed"] is True
    assert checks["spectrum_numerics"]["status"] == "passed"
    assert checks["solver_numerics"]["status"] == "passed"
    assert checks["solver_numerics"]["measured_value"] == pytest.approx(
        result["gates"]["checks"]["solver_numerics"]["measured_value"]
    )
    assert checks["solver_numerics"]["schema_compatibility"] == "schema_v1_derived_sample_has_nonfinite_metrics"
    assert checks["solver_numerics"]["derived_sample_nonfinite_flags"] == 230
    assert "has_nonfinite_metrics" not in result["sections"]["solver"]["lu"]["1024"][0]["samples"][0]

    shapes = result["sections"]["spectrum"]["shapes"]
    uniform = shapes["4096"]["distributions"]["uniform"]
    uniform["min_s_fp64"]["FAST"] = 12
    gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert "invalid FAST min_s_fp64=12" in gate["reason"]

    for shape in shapes.values():
        for field in ("uniform", "hpl"):
            del shape["distributions"][field]
    gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert "4096:uniform missing distribution" in gate["reason"]
    assert "4096:hpl missing distribution" in gate["reason"]


def test_spectrum_gate_rejects_undersampled_archive(m5_phase5_archive):
    spectrum = m5_phase5_archive["sections"]["spectrum"]
    gate = p5.classify_phase5_gates(m5_phase5_archive)["checks"]["spectrum_numerics"]
    assert gate["status"] == "passed"
    assert gate["total_points"] == 11520

    for shape in spectrum["shapes"].values():
        for dist in shape["distributions"].values():
            for rows in dist["modes"].values():
                for row in rows:
                    row["point_count"] = 1
    gate = p5.classify_phase5_gates(m5_phase5_archive)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert gate["total_points"] == 180
    assert "point_count=1, expected 64" in gate["reason"]


@pytest.mark.parametrize("quick", [True, False])
def test_spectrum_only_gate_uses_all_output_coordinates_for_small_shapes(monkeypatch, quick):
    result = _mock_phase5_result(quick=quick)
    original_key = "256" if quick else "4096"
    shape = result["sections"]["spectrum"]["shapes"][original_key]
    n = 4
    planned_s = tuple(shape["s_values"])
    monkeypatch.setattr(p5, "_spectrum_shape_plan", lambda _quick: {n: planned_s})
    result["protocol"]["sections"] = ["spectrum"]
    result["sections"] = {"spectrum": {"status": "measured", "shapes": {str(n): shape}}}
    shape["shape"] = [n] * 3
    points = p5.sample_coordinates(n, n, seed=0, limit=p5.SPECTRUM_POINT_LIMIT)
    for dist in shape["distributions"].values():
        for rows in dist["modes"].values():
            for row in rows:
                row["point_count"] = len(points)
    gates = p5.classify_phase5_gates(result)
    assert gates["checks"]["spectrum_numerics"]["status"] == "passed"
    assert gates["overall_passed"] is True

    row = shape["distributions"]["uniform"]["modes"]["FAST"][0]
    for invalid_count in (n * n - 1, n * n + 1, p5.SPECTRUM_POINT_LIMIT):
        row["point_count"] = invalid_count
        gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
        assert gate["status"] == "failed"
        assert f"point_count={invalid_count}, expected {n * n}" in gate["reason"]


@pytest.mark.parametrize(("shape", "distribution"), (("4096", "cancel"), ("8192", "uniform")))
def test_spectrum_gate_requires_each_measured_sweep(m5_phase5_archive, shape, distribution):
    measured = m5_phase5_archive["sections"]["spectrum"]["shapes"][shape]
    measured["distributions"][distribution]["modes"]["FAST"].pop(0)
    gate = p5.classify_phase5_gates(m5_phase5_archive)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert f"{shape}:{distribution}:FAST expected s values" in gate["reason"]


def test_spectrum_gate_requires_all_distributions_at_measured_anchor(m5_phase5_archive):
    del m5_phase5_archive["sections"]["spectrum"]["shapes"]["8192"]["distributions"]["cancel"]
    gate = p5.classify_phase5_gates(m5_phase5_archive)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert "8192:cancel missing distribution" in gate["reason"]


def test_spectrum_gate_preserves_anchor_ram_skip_evidence():
    result = _mock_phase5_result(quick=True)
    assert p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]["status"] == "passed"
    del result["sections"]["spectrum"]["shapes"]["512"]["ram_preflight"]
    gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
    assert gate["status"] == "failed"
    assert "512 invalid spectrum RAM skip evidence" in gate["reason"]


@pytest.mark.parametrize(("field", "value"), (
    ("all_samples_info_zero", _MISSING), ("info", False), ("info", 0.0),
    ("hpl_backward_err", -1.0), ("hpl_backward_err_nonfinite", _MISSING),
    ("factor_res", _MISSING), ("factor_res", "0"), ("samples", []),
    ("samples", [{"info": 1}]),
))
def test_solver_gate_requires_measured_metrics_and_sample_evidence(field, value):
    result = _mock_phase5_result()
    row = result["sections"]["solver"]["lu"]["1024"][0]
    if value is _MISSING:
        del row[field]
    else:
        row[field] = value
    gate = p5.classify_phase5_gates(result)["checks"]["solver_numerics"]
    assert gate["status"] == "failed"
    assert "solver lu N=1024[0]" in gate["reason"]


@pytest.mark.parametrize("field", ("rel_res_inf_nonfinite", "rel_res_2_nonfinite", "has_nonfinite_metrics"))
@pytest.mark.parametrize("is_sample", (False, True))
@pytest.mark.parametrize("value", (_MISSING, True, 0))
def test_solver_gate_requires_explicit_finite_flags(field, is_sample, value):
    result = _mock_phase5_result()
    row = result["sections"]["solver"]["lu"]["1024"][0]
    record = row["samples"][-1] if is_sample else row
    if value is _MISSING:
        del record[field]
    else:
        record[field] = value
    gate = p5.classify_phase5_gates(result)["checks"]["solver_numerics"]
    assert gate["status"] == "failed"
    assert field in gate["reason"]


@pytest.mark.parametrize("field", ("rel_res_inf", "rel_res_2"))
@pytest.mark.parametrize("is_sample", (False, True))
@pytest.mark.parametrize("value", (None, -1.0, float("inf")))
def test_solver_gate_requires_finite_nonnegative_residuals(field, is_sample, value):
    result = _mock_phase5_result()
    row = result["sections"]["solver"]["lu"]["1024"][0]
    record = row["samples"][-1] if is_sample else row
    record[field] = value
    gate = p5.classify_phase5_gates(result)["checks"]["solver_numerics"]
    assert gate["status"] == "failed"
    assert f"{field}=" in gate["reason"]


def test_phase5_gates_accept_numpy_integer_evidence():
    result = _mock_phase5_result(quick=True)
    result["fingerprint"]["mem_bytes"] = np.int64(result["fingerprint"]["mem_bytes"])
    result["protocol"]["batches"] = np.int64(result["protocol"]["batches"])
    result["sections"]["solver"]["lu"]["512"][0]["samples"][-1]["info"] = np.int32(0)
    shape = result["sections"]["spectrum"]["shapes"]["512"]
    shape["shape"] = [np.int64(n) for n in shape["shape"]]
    assert p5.classify_phase5_gates(result)["overall_passed"] is True


@pytest.mark.parametrize(("removal", "reason"), (
    ("size", "incomplete solver size coverage"),
    ("config", "config coverage mismatch"),
    ("sample", "expected 6 samples, got 5"),
    ("batch", "missing or invalid batch 1"),
))
def test_solver_gate_requires_protocol_coverage_in_m5_archive(m5_phase5_archive, removal, reason):
    solver = m5_phase5_archive["sections"]["solver"]
    if removal == "size":
        for key in ("sizes", "measured_sizes"):
            solver[key].remove(1024)
        for key in ("lu", "cholesky", "ram_preflight"):
            del solver[key]["1024"]
    elif removal == "config":
        solver["lu"]["1024"].pop(0)
    elif removal == "sample":
        solver["lu"]["1024"][0]["samples"].pop()
    else:
        solver["lu"]["1024"][0]["samples"][-1]["batch"] = 0
    gate = p5.classify_phase5_gates(m5_phase5_archive)["checks"]["solver_numerics"]
    assert gate["status"] == "failed"
    assert reason in gate["reason"]


def test_solver_gate_accepts_missing_capability_dependent_configs():
    result = _mock_phase5_result(quick=True)
    solver = result["sections"]["solver"]
    solver["openblas_lapack_available"] = False
    solver["gpu_dsyrk_supported"] = False
    for family in ("lu", "cholesky"):
        for rows in solver[family].values():
            rows[:] = [
                row for row in rows
                if "openblas" not in row["name"] and "gpu_dsyrk" not in row["name"]
            ]
    assert p5.classify_phase5_gates(result)["checks"]["solver_numerics"]["status"] == "passed"


def test_solver_gate_preserves_declared_ram_skips_and_requires_both_measured_families():
    result = _mock_phase5_result(quick=True)
    solver = result["sections"]["solver"]
    solver["measured_sizes"] = [512]
    solver["skipped_sizes"] = [1024]
    solver["ram_preflight"]["1024"] = p5.solver_ram_preflight(1024, host_ram_bytes=256 * 2**20)
    for key in ("lu", "cholesky"):
        solver[key]["1024"] = []
    assert p5.classify_phase5_gates(result)["checks"]["solver_numerics"]["status"] == "passed"

    del solver["cholesky"]["512"]
    gate = p5.classify_phase5_gates(result)["checks"]["solver_numerics"]
    assert gate["status"] == "failed"
    assert "solver cholesky N=512 missing measured rows" in gate["reason"]


@pytest.mark.parametrize("section", ("spectrum", "solver"))
@pytest.mark.parametrize("field", ("host_ram_bytes", "host_ram_budget_bytes"))
def test_phase5_rejects_ram_skips_with_budget_inconsistent_with_fingerprint(section, field):
    result = _mock_phase5_result(quick=True)
    solver = result["sections"]["solver"]
    solver["measured_sizes"] = [512]
    solver["skipped_sizes"] = [1024]
    solver["ram_preflight"]["1024"] = p5.solver_ram_preflight(1024, host_ram_bytes=256 * 2**20)
    for key in ("lu", "cholesky"):
        solver[key]["1024"] = []
    preflight = (solver["ram_preflight"]["1024"] if section == "solver" else
                 result["sections"]["spectrum"]["shapes"]["512"]["ram_preflight"])
    assert p5.classify_phase5_gates(result)["overall_passed"] is True
    preflight[field] //= 2
    gate = p5.classify_phase5_gates(result)["checks"][f"{section}_numerics"]
    assert gate["status"] == "failed"
    assert "invalid" in gate["reason"] and "RAM skip evidence" in gate["reason"]


@pytest.mark.parametrize(("arg", "field"), (
    ("working_set_bytes", "working_set_budget_bytes"),
    ("max_buffer_length", "max_buffer_length_bytes"),
))
def test_solver_ram_skip_requires_positive_metal_budget(arg, field):
    result = _mock_phase5_result(quick=True)
    result["protocol"]["sections"].remove("spectrum")
    del result["sections"]["spectrum"]
    result["fingerprint"]["mem_bytes"] = 64 * 2**30
    solver = result["sections"]["solver"]
    solver["measured_sizes"] = [512]
    solver["skipped_sizes"] = [1024]
    preflight = p5.solver_ram_preflight(1024, host_ram_bytes=64 * 2**30, **{arg: 2**20})
    solver["ram_preflight"]["1024"] = preflight
    for key in ("lu", "cholesky"):
        solver[key]["1024"] = []
    assert p5.classify_phase5_gates(result)["overall_passed"] is True
    preflight[field] = 0
    gate = p5.classify_phase5_gates(result)["checks"]["solver_numerics"]
    assert gate["status"] == "failed"
    assert "solver N=1024 invalid RAM skip evidence" in gate["reason"]


def test_unrequested_and_resource_skipped_phase5_sections_remain_unavailable():
    result = _mock_phase5_result(quick=True)
    del result["sections"]["spectrum"]
    assert p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]["status"] == "failed"

    result["protocol"]["sections"].remove("spectrum")
    result["fingerprint"]["mem_bytes"] = None
    solver = result["sections"]["solver"]
    solver.update(status="skipped", measured_sizes=[], skipped_sizes=solver["sizes"])
    for n in solver["sizes"]:
        solver["ram_preflight"][str(n)] = p5.solver_ram_preflight(n, host_ram_bytes=None)
        solver["lu"][str(n)] = []
        solver["cholesky"][str(n)] = []
    gates = p5.classify_phase5_gates(result)
    assert gates["overall_passed"] is True
    for section in ("spectrum", "solver"):
        assert gates["checks"][f"{section}_numerics"]["status"] == "unavailable"


@pytest.mark.parametrize("declared", (_MISSING, [], "energy", ["energy", "typo"], ["energy", "energy"], [{}]))
def test_phase5_gates_require_valid_requested_sections_to_omit_numerical_evidence(declared):
    result = _mock_phase5_result(quick=True)
    for section in ("solver", "spectrum"):
        del result["sections"][section]
    if declared is _MISSING:
        del result["protocol"]["sections"]
    else:
        result["protocol"]["sections"] = declared
    gates = p5.classify_phase5_gates(result)
    assert gates["overall_passed"] is False
    for section in ("spectrum", "solver"):
        assert gates["checks"][f"{section}_numerics"]["status"] == "failed"
        assert "protocol.sections" in gates["checks"][f"{section}_numerics"]["reason"]


@pytest.mark.parametrize("section", ("spectrum", "solver"))
@pytest.mark.parametrize("status", ("skipped", "unavailable"))
def test_phase5_gates_reject_bare_status_for_requested_sections(section, status):
    result = _mock_phase5_result(quick=True)
    result["sections"][section] = {"status": status}
    gates = p5.classify_phase5_gates(result)
    assert gates["overall_passed"] is False
    assert gates["checks"][f"{section}_numerics"]["status"] == "failed"


def test_spectrum_gate_accepts_complete_ram_skip_coverage():
    result = _mock_phase5_result(quick=True)
    spec = result["sections"]["spectrum"]
    spec["status"] = "skipped"
    for shape in spec["shapes"].values():
        preflight = p5.spectrum_ram_preflight(shape["shape"][0], max(shape["s_values"]), host_ram_bytes=256 * 2**20)
        shape.update(status="skipped", distributions={}, ram_preflight=preflight)
    gate = p5.classify_phase5_gates(result)["checks"]["spectrum_numerics"]
    assert gate["status"] == "unavailable"


def test_incomplete_cpu_rail_renders_cleanly_in_markdown_and_svg():
    """P1-2: Markdown shows n/a and energy_efficiency.svg skips None SoC bar without crashing."""
    res = _mock_phase5_result()
    cpu_wk = next(
        wk for wk in res["sections"]["energy"]["shapes"]["4096"]["workloads"]
        if wk["workload"] == "cpu_accelerate"
    )
    cpu_wk["soc_package_status"] = "incomplete_cpu_rail"
    cpu_wk["soc_package_w"] = None
    cpu_wk["soc_package_gflops_per_w"] = None
    cpu_wk["cpu_mean_w"] = 0.0
    cpu_wk["gpu_mean_w"] = 0.055
    cpu_wk["whole_machine_w"] = 18.0
    cpu_wk["whole_machine_gflops_per_w"] = 15.0
    cpu_wk["whole_machine_confirmed_mean_w"] = 18.0
    cpu_wk["whole_machine_confirmed_gflops_per_w"] = 15.0
    cpu_wk["window_gflops"] = 270.0
    res["gates"] = p5.classify_phase5_gates(res)

    md = p5.render_markdown(res)
    assert "n/a (incomplete_cpu_rail)" in md
    assert "| n/a | 18.00 | 15.00 |" in md
    assert res["gates"]["checks"]["energy_telemetry"]["incomplete_cpu_rail_count"] == 1

    svg = plot_phase5.render_energy_efficiency_svg(res)
    assert "NaN" not in svg
    assert "incomplete CPU rail" in svg
    assert "n/a / 18.0W" in svg
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    # CPU SoC solid bar color (#D55E00) should ONLY appear in the 14x10 legend swatch, NOT as a data bar!
    cpu_soc_rects = [
        el for el in root.iter() if el.tag.endswith("rect") and el.attrib.get("fill") == "#D55E00"
    ]
    assert len(cpu_soc_rects) == 1
    assert cpu_soc_rects[0].attrib.get("width") == "14"


def test_plot_phase5_handles_hostile_malformed_json_and_bool_as_int():
    """P2-3: Hostile malformed JSON, non-dict rows, modes=None, and bool-as-int must never crash."""
    hostile = {
        "platform": "m5_pro",
        "fingerprint": {"cpu_brand": "Apple M5 Pro"},
        "sections": {
            "spectrum": {
                "status": "measured",
                "shapes": {
                    "4096": {
                        "status": "measured",
                        "shape": "not_a_list",
                        "distributions": {
                            "uniform": {
                                "min_s_fp64": {"FAST": True, "ACCU": 14},
                                "modes": {
                                    "FAST": [
                                        "bad_row",
                                        123,
                                        None,
                                        {"s": True, "err_elem": 1e-12, "tflops": 99.0},
                                        {"s": False, "err_elem": 1e-10, "tflops": 88.0},
                                        {"s": "bad", "err_elem": 1e-12, "tflops": 2.0},
                                        {"s": None, "err_elem": 1e-12, "tflops": 2.0},
                                        {"s": 14, "err_elem": 1e-15, "tflops": 3.5},
                                        {"s": 16, "err_elem": 1e-17, "tflops": 3.0},
                                    ],
                                    "ACCU": ["bad_row", {"s": True, "err_elem": 1e-14}],
                                },
                            },
                            "hpl": {"modes": None},
                            "wide_phi1": {"modes": "not_a_dict"},
                            "wide_phi2": "bad_dist",
                        },
                    },
                    "8192": {
                        "status": "measured",
                        "distributions": {
                            "uniform": {"modes": None},
                            "hpl": {"modes": {"FAST": ["bad_row", {"s": True, "tflops": 50.0}]}},
                        },
                    },
                },
            },
            "solver": {
                "status": "measured",
                "s": True,
                "sizes": [True, False, "bad", -1, 0, 1024, 2048],
                "ram_preflight": {"16384": {"status": "skipped"}, "bad": "oops"},
                "lu": {
                    "1024": [
                        "bad_row",
                        {"name": "lu_lookahead_openblas", "status": "measured", "n": True, "gflops": 999.0},
                        {"name": "lu_lookahead_openblas", "status": "measured", "N": 1024, "gflops": 250.0},
                    ],
                    "2048": "not_a_list",
                },
                "cholesky": None,
            },
            "energy": {
                "status": "measured",
                "window_seconds": True,
                "shapes": {
                    "4096": {
                        "status": "measured",
                        "workloads": [
                            "bad_row",
                            {"workload": "metal_s14", "backend": "metal", "status": "measured",
                             "window_gflops": True, "soc_package_gflops_per_w": True,
                             "whole_machine_gflops_per_w": 25.0, "whole_machine_w": 40.0},
                        ],
                    }
                },
            },
        },
    }

    pareto_svg = plot_phase5.render_pareto_spectrum_svg(hostile)
    solver_svg = plot_phase5.render_solver_scaling_svg(hostile)
    energy_svg = plot_phase5.render_energy_efficiency_svg(hostile)

    for svg in (pareto_svg, solver_svg, energy_svg):
        assert "NaN" not in svg
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")

    # Verify bool-as-int s=True (1) and s=False (0) did NOT appear on Pareto x-axis
    pareto_root = ET.fromstring(pareto_svg)
    x_tick_texts = [
        el.text for el in pareto_root.iter() if el.tag.endswith("text") and el.attrib.get("y") == "453.0"
    ]
    assert "14" in x_tick_texts and "16" in x_tick_texts
    assert "1" not in x_tick_texts and "0" not in x_tick_texts

    # Verify bool-as-int n=True (1) and n=False (0) did NOT appear on Solver x-axis or bogus 999 GFLOPS
    solver_root = ET.fromstring(solver_svg)
    solver_texts = [el.text for el in solver_root.iter() if el.tag.endswith("text") and el.text]
    assert "1024" in solver_texts and "2048" in solver_texts
    assert "999" not in solver_texts
    assert "s=True" not in solver_svg
    assert "s=16" in solver_svg
    solver_x_ticks = [
        el.text for el in solver_root.iter() if el.tag.endswith("text") and el.attrib.get("y") == "439.0"
    ]
    assert "1" not in solver_x_ticks and "0" not in solver_x_ticks


def test_plot_phase5_right_panel_renders_low_precision_without_clamping_to_6():
    """P2-3: Right panel must render err_elem=1e-2 (2 digits) accurately instead of clamping to 6."""
    payload = {
        "platform": "m5_pro",
        "fingerprint": {"cpu_brand": "Apple M5 Pro"},
        "sections": {
            "spectrum": {
                "status": "measured",
                "shapes": {
                    "4096": {
                        "status": "measured",
                        "shape": [4096, 4096, 4096],
                        "distributions": {
                            "wide_phi4": {
                                "modes": {
                                    "FAST": [
                                        {"s": 12, "err_elem": 1e-2, "tflops": 3.2},
                                        {"s": 14, "err_elem": 1e-6, "tflops": 2.6},
                                        {"s": 18, "err_elem": 1e-16, "tflops": 2.0},
                                    ]
                                }
                            }
                        },
                    }
                },
            }
        },
    }
    svg = plot_phase5.render_pareto_spectrum_svg(payload)
    root = ET.fromstring(svg)

    # Right panel y-axis ticks (x == "610.0") must go below 6 (down to 0, 2, 4)
    right_y_ticks = [
        el.text for el in root.iter() if el.tag.endswith("text") and el.attrib.get("x") == "610.0"
    ]
    assert "0" in right_y_ticks
    assert "2" in right_y_ticks
    assert "4" in right_y_ticks

    # Extract right-panel wide_phi4 curve (#D55E00) and verify s=12 (2 digits) sits strictly below s=14 (6 digits)
    right_paths = []
    for el in root.iter():
        if el.tag.endswith("path") and el.attrib.get("stroke") == "#D55E00":
            d = el.attrib.get("d", "")
            coords = [tuple(float(v) for v in tok[1:].split(",")) for tok in d.split()]
            if coords and coords[0][0] >= 618.0:
                right_paths.append(coords)
    assert len(right_paths) == 1
    pts = right_paths[0]
    assert len(pts) == 3
    y_s12 = pts[0][1]  # err_elem = 1e-2 -> 2 digits
    y_s14 = pts[1][1]  # err_elem = 1e-6 -> 6 digits
    y_s18 = pts[2][1]  # err_elem = 1e-16 -> 16 digits
    # In SVG coordinates y increases downward: lower precision => larger y
    assert y_s12 > y_s14 + 40.0
    assert y_s14 > y_s18 + 100.0
    expected_y_s12 = plot_phase5._linear_map(2.0, 0.0, 18.0, 82.0 + 354.0, 82.0)
    expected_y_s14 = plot_phase5._linear_map(6.0, 0.0, 18.0, 82.0 + 354.0, 82.0)
    assert y_s12 == pytest.approx(expected_y_s12, abs=0.05)
    assert y_s14 == pytest.approx(expected_y_s14, abs=0.05)


def test_run_section_energy_lifts_gpu_sram_mean_w_and_soc_package_status(monkeypatch, tmp_path):
    """P3-5 & P1-2: Energy workload summary lifts gpu_sram_mean_w and soc_package_status."""
    from contextlib import contextmanager

    class _FakeCtx:
        memory_limits = {
            "max_buffer_length_bytes": 32 * 2**30,
            "recommended_working_set_bytes": 48 * 2**30,
        }
        active_tile = (128, 64, 4)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def trim_workspace(self):
            return None

        def gemm(self, A, B, *, return_info=False, **kwargs):
            out = kwargs.get("C")
            if return_info:
                return out, {"profile": {"native_total_ms": 1.0}}
            return out

    call_idx = {"n": 0}

    @contextmanager
    def _fake_power_window(enabled, interval_ms=1000):
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            # Complete SoC rails with non-zero gpu_sram_mw
            yield {
                "status": "collected",
                "source": "mactop",
                "source_version": "v2.1.6",
                "samples": [
                    {
                        "cpu_mw": 1000.0,
                        "gpu_mw": 20000.0,
                        "ane_mw": 100.0,
                        "dram_mw": 4000.0,
                        "gpu_sram_mw": 500.0,
                        "system_mw": 10000.0,
                        "total_mw": 35600.0,
                        "thermal_pressure_level": "nominal",
                    }
                ],
            }
        else:
            # Zero CPU rail (M2 CPU BLAS) with non-zero gpu_sram_mw
            yield {
                "status": "collected",
                "source": "mactop",
                "source_version": "v2.1.6",
                "samples": [
                    {
                        "cpu_mw": 0.0,
                        "gpu_mw": 55.0,
                        "ane_mw": 0.0,
                        "dram_mw": 0.0,
                        "gpu_sram_mw": 200.0,
                        "system_mw": 17745.0,
                        "total_mw": 18000.0,
                        "thermal_pressure_level": "nominal",
                    }
                ],
            }

    monkeypatch.setattr(p5, "MetalContext", _FakeCtx)
    monkeypatch.setattr(p5, "power_window", _fake_power_window)
    monkeypatch.setattr(p5, "QUICK_ENERGY_SHAPES", (64,))
    monkeypatch.setattr(p5, "get_fingerprint", lambda *_a, **_kw: {"metal": {"thermal_state": "nominal", "power_source": "AC"}})
    monkeypatch.setattr(p5, "memory_snapshot", lambda: {"memory_pressure_free_percent": 80})

    sec = p5.run_section_energy(
        quick=True,
        seed=1,
        warmups=0,
        energy_seconds=0.001,
        no_power=False,
        build_dir=tmp_path,
        fingerprint={"mem_bytes": 64 * 2**30},
    )
    wks = sec["shapes"]["64"]["workloads"]
    assert len(wks) == 4

    w0 = wks[0]
    assert w0["soc_package_status"] == "measured"
    assert w0["gpu_sram_mean_w"] == pytest.approx(0.5)
    assert w0["gpu_mean_w"] == pytest.approx(20.0)
    assert w0["cpu_mean_w"] == pytest.approx(1.0)
    assert w0["dram_mean_w"] == pytest.approx(4.0)
    assert w0["ane_mean_w"] == pytest.approx(0.1)

    w1 = wks[1]
    assert w1["soc_package_status"] == "incomplete_cpu_rail"
    assert w1["soc_package_w"] is None
    assert w1["soc_package_gflops_per_w"] is None
    assert w1["gpu_sram_mean_w"] == pytest.approx(0.2)
    assert w1["whole_machine_w"] == pytest.approx(18.0)
    assert w1["whole_machine_gflops_per_w"] > 0.0


# ---------------------------------------------------------------------------
# 4c. Round 2 audit regressions (path traversal, subnormal/Inf SVG, forged
#     RAM-skip evidence, spectrum err/ulp & numpy int, malformed inputs)
# ---------------------------------------------------------------------------


def test_round2_plot_phase5_path_traversal_and_symlink_escape(tmp_path):
    res = _mock_phase5_result(quick=True)
    out_dir = tmp_path / "figs"

    # Malicious traversal prefixes & platform slugs must stay strictly inside out_dir
    for bad_prefix in ("../../escape", "../sub/name", "..\\..\\evil", "../../../", "..", ".hidden", "-dash", ""):
        sub_out = out_dir / f"case_{abs(hash(bad_prefix)) % 100000}"
        payload = {**res, "platform": "../../pwn" if bad_prefix == "" else "m5_pro"}
        written = plot_phase5.generate_phase5_figures(
            payload,
            sub_out,
            prefix=bad_prefix if bad_prefix != "" else None,
        )
        assert len(written) == 3
        for path in written.values():
            assert path.resolve().parent == sub_out.resolve()
            assert path.is_file()
            assert ".." not in path.name
            assert not path.name.startswith((".", "-"))

    # Pure traversal / punctuation prefixes fall back to "m5_pro"
    fallback_out = tmp_path / "fallback_figs"
    written_fb = plot_phase5.generate_phase5_figures(res, fallback_out, prefix="../../../")
    assert written_fb["pareto_spectrum"].name == "m5_pro_pareto_spectrum.svg"

    # Symlink escape inside out_dir must raise ValueError
    sym_out = tmp_path / "sym_figs"
    sym_out.mkdir(parents=True, exist_ok=True)
    outside_target = tmp_path / "outside.svg"
    outside_target.write_text("sentinel", encoding="utf-8")
    (sym_out / "m5_pro_pareto_spectrum.svg").symlink_to(outside_target)
    with pytest.raises(ValueError, match="outside output directory"):
        plot_phase5.generate_phase5_figures(res, sym_out, prefix="m5_pro")
    assert outside_target.read_text(encoding="utf-8") == "sentinel"


def test_round2_plot_phase5_subnormal_and_overflow_svgs():
    import re
    import sys

    # _nice_upper must handle subnormals (no ZeroDivisionError) and huge finite floats (no Inf overflow)
    sub = plot_phase5._nice_upper(5e-324)
    assert math.isfinite(sub) and sub >= 5e-324
    sub_pad = plot_phase5._nice_upper(5e-324, 1.15)
    assert math.isfinite(sub_pad) and sub_pad >= 5e-324
    huge = plot_phase5._nice_upper(1.56e308, 1.15)
    assert math.isfinite(huge) and huge >= 1.56e308
    fmax = plot_phase5._nice_upper(sys.float_info.max, 1.15)
    assert math.isfinite(fmax) and fmax == sys.float_info.max

    bad_token_re = re.compile(r'(?i)(?:^|[\s"=,(])(?:-?inf(?:inity)?|nan)(?:$|[\s"),])')

    for extreme in (5e-324, 1.6e308, sys.float_info.max):
        payload = {
            "platform": "m5_pro",
            "fingerprint": {"cpu_brand": "Apple M5 Pro"},
            "sections": {
                "spectrum": {
                    "status": "measured",
                    "shapes": {
                        "4096": {
                            "status": "measured",
                            "shape": [4096, 4096, 4096],
                            "distributions": {
                                "uniform": {
                                    "min_s_fp64": {"FAST": 16},
                                    "modes": {
                                        "FAST": [
                                            {"s": 14, "err_elem": extreme, "tflops": extreme},
                                            {"s": 16, "err_elem": 0.0, "tflops": extreme},
                                        ]
                                    },
                                }
                            },
                        }
                    },
                },
                "solver": {
                    "status": "measured",
                    "s": 16,
                    "sizes": [1024, 2048],
                    "lu": {
                        "1024": [{"name": "lu_lookahead_openblas", "status": "measured", "N": 1024, "gflops": extreme}],
                        "2048": [{"name": "lu_lookahead_openblas", "status": "measured", "N": 2048, "gflops": extreme}],
                    },
                    "cholesky": {
                        "1024": [{"name": "chol_gpu_dsyrk_openblas", "status": "measured", "N": 1024, "gflops": extreme}],
                        "2048": [{"name": "chol_gpu_dsyrk_openblas", "status": "measured", "N": 2048, "gflops": extreme}],
                    },
                    "summary": {"max_hpl_backward_err": extreme},
                },
                "energy": {
                    "status": "measured",
                    "window_seconds": extreme,
                    "shapes": {
                        "4096": {
                            "status": "measured",
                            "workloads": [
                                {
                                    "workload": "metal_s14",
                                    "backend": "metal",
                                    "status": "measured",
                                    "window_gflops": extreme,
                                    "soc_package_gflops_per_w": extreme,
                                    "whole_machine_gflops_per_w": extreme,
                                    "soc_package_w": extreme,
                                    "whole_machine_w": extreme,
                                }
                            ],
                        }
                    },
                },
            },
        }
        for renderer in (
            plot_phase5.render_pareto_spectrum_svg,
            plot_phase5.render_solver_scaling_svg,
            plot_phase5.render_energy_efficiency_svg,
        ):
            svg = renderer(payload)
            root = ET.fromstring(svg)
            assert root.tag.endswith("svg")
            assert not bad_token_re.search(svg), f"Found non-finite token in SVG for extreme={extreme}"

        # Also test energy fallback (has_power=False) with extreme window_gflops
        payload_no_pwr = {
            **payload,
            "sections": {
                "energy": {
                    "status": "measured",
                    "window_seconds": 60.0,
                    "shapes": {
                        "4096": {
                            "status": "measured",
                            "workloads": [
                                {
                                    "workload": "metal_s14",
                                    "backend": "metal",
                                    "status": "measured",
                                    "window_gflops": extreme,
                                }
                            ],
                        }
                    },
                }
            },
        }
        svg_np = plot_phase5.render_energy_efficiency_svg(payload_no_pwr)
        assert ET.fromstring(svg_np).tag.endswith("svg")
        assert not bad_token_re.search(svg_np)


def test_round2_ram_skip_rejects_forged_budgets_estimates_and_none_vs_zero():
    from copy import deepcopy

    gib = 2**30
    # Build a realistic 64 GiB M5 Pro payload with fingerprint.metal memory limits populated
    base = _mock_phase5_result(quick=False)
    base["fingerprint"]["mem_bytes"] = 64 * gib
    base["fingerprint"]["metal"]["recommended_max_working_set_bytes"] = 52 * gib
    base["fingerprint"]["metal"]["max_buffer_length_bytes"] = 39 * gib

    # Solver N=16384 forged skips on 64 GiB M5 Pro must ALL be rejected
    def _make_forged_solver_skip(**overrides):
        res = deepcopy(base)
        res["protocol"]["sections"] = ["solver"]
        del res["sections"]["spectrum"]
        del res["sections"]["energy"]
        solver = res["sections"]["solver"]
        solver["measured_sizes"] = [1024, 2048, 4096, 8192]
        solver["skipped_sizes"] = [16384]
        solver["lu"]["16384"] = []
        solver["cholesky"]["16384"] = []
        pf = p5.solver_ram_preflight(
            16384,
            host_ram_bytes=64 * gib,
            working_set_bytes=52 * gib,
            max_buffer_length=39 * gib,
            s=16,
            nb=512,
        )
        pf["status"] = "skipped"
        pf["reasons"] = ["forged skip reason"]
        pf.update(overrides)
        solver["ram_preflight"]["16384"] = pf
        return res

    for overrides in (
        {"estimated_combined_bytes": 100 * gib},
        {"estimated_metal_bytes": 100 * gib},
        {"largest_metal_buffer_bytes": 100 * gib},
        {"working_set_budget_bytes": 1},
        {"max_buffer_length_bytes": 1},
        {"s": 1000, "estimated_combined_bytes": p5.solver_ram_preflight(16384, host_ram_bytes=64 * gib, s=1000, nb=512)["estimated_combined_bytes"]},
        {"nb": 1000000, "estimated_combined_bytes": p5.solver_ram_preflight(16384, host_ram_bytes=64 * gib, s=16, nb=1000000)["estimated_combined_bytes"]},
    ):
        forged = _make_forged_solver_skip(**overrides)
        gate = p5.classify_phase5_gates(forged)["checks"]["solver_numerics"]
        assert gate["status"] == "failed", f"forged solver RAM skip unexpectedly passed: {overrides}"
        assert "invalid RAM skip evidence" in gate["reason"]

    # Spectrum 8192 forged skips on 64 GiB M5 Pro must ALL be rejected
    def _make_forged_spectrum_skip(**overrides):
        res = deepcopy(base)
        res["protocol"]["sections"] = ["spectrum"]
        del res["sections"]["solver"]
        del res["sections"]["energy"]
        pf = p5.spectrum_ram_preflight(
            8192,
            20,
            host_ram_bytes=64 * gib,
            working_set_bytes=52 * gib,
            max_buffer_length=39 * gib,
            include_accu=True,
            tile_m=128,
            tile_n=64,
        )
        pf["status"] = "skipped"
        pf["reasons"] = ["forged skip reason"]
        pf.update(overrides)
        res["sections"]["spectrum"]["shapes"]["8192"]["ram_preflight"] = pf
        return res

    for overrides in (
        {"estimated_combined_bytes": 100 * gib},
        {"estimated_metal_bytes": 100 * gib},
        {"largest_metal_buffer_bytes": 100 * gib},
        {"working_set_budget_bytes": 1},
        {"max_buffer_length_bytes": 1},
        {"max_s": 500},
    ):
        forged = _make_forged_spectrum_skip(**overrides)
        gate = p5.classify_phase5_gates(forged)["checks"]["spectrum_numerics"]
        assert gate["status"] == "failed", f"forged spectrum RAM skip unexpectedly passed: {overrides}"
        assert "invalid spectrum RAM skip evidence" in gate["reason"]

    # Deleting Metal limits from fingerprint.metal in quick=False must NOT allow forged Metal budgets
    for fp_key, pf_key in (
        ("recommended_max_working_set_bytes", "working_set_budget_bytes"),
        ("max_buffer_length_bytes", "max_buffer_length_bytes"),
    ):
        forged_sol_del = _make_forged_solver_skip(**{pf_key: 1})
        del forged_sol_del["fingerprint"]["metal"][fp_key]
        gate_sd = p5.classify_phase5_gates(forged_sol_del)["checks"]["solver_numerics"]
        assert gate_sd["status"] == "failed", f"solver skip with deleted {fp_key} and {pf_key}=1 unexpectedly passed"
        assert "invalid RAM skip evidence" in gate_sd["reason"]

        forged_spec_del = _make_forged_spectrum_skip(**{pf_key: 1})
        del forged_spec_del["fingerprint"]["metal"][fp_key]
        gate_spd = p5.classify_phase5_gates(forged_spec_del)["checks"]["spectrum_numerics"]
        assert gate_spd["status"] == "failed", f"spectrum skip with deleted {fp_key} and {pf_key}=1 unexpectedly passed"
        assert "invalid spectrum RAM skip evidence" in gate_spd["reason"]

    # Legitimate skip with fingerprint.metal limits matching runner fractions MUST pass
    legit = deepcopy(base)
    legit["protocol"]["sections"] = ["solver"]
    del legit["sections"]["spectrum"]
    del legit["sections"]["energy"]
    legit["fingerprint"]["metal"]["recommended_max_working_set_bytes"] = 4 * gib
    legit["fingerprint"]["metal"]["max_buffer_length_bytes"] = 3 * gib
    solver = legit["sections"]["solver"]
    solver["measured_sizes"] = [1024, 2048, 4096, 8192]
    solver["skipped_sizes"] = [16384]
    solver["lu"]["16384"] = []
    solver["cholesky"]["16384"] = []
    solver["ram_preflight"]["16384"] = p5.solver_ram_preflight(
        16384, host_ram_bytes=64 * gib, working_set_bytes=4 * gib, max_buffer_length=3 * gib, s=16, nb=512,
    )
    assert p5.classify_phase5_gates(legit)["checks"]["solver_numerics"]["status"] == "passed"

    # None vs 0 host_ram_bytes mismatch MUST be rejected (never treated as equal via `or 0`)
    for fp_ram, pf_ram in ((None, 0), (0, None)):
        res_nz = _mock_phase5_result(quick=True)
        res_nz["protocol"]["sections"] = ["solver"]
        del res_nz["sections"]["spectrum"]
        del res_nz["sections"]["energy"]
        res_nz["fingerprint"]["mem_bytes"] = fp_ram
        sol_nz = res_nz["sections"]["solver"]
        sol_nz.update(status="skipped", measured_sizes=[], skipped_sizes=sol_nz["sizes"])
        for n in sol_nz["sizes"]:
            pf_nz = p5.solver_ram_preflight(n, host_ram_bytes=None)
            pf_nz["host_ram_bytes"] = pf_ram
            sol_nz["ram_preflight"][str(n)] = pf_nz
            sol_nz["lu"][str(n)] = []
            sol_nz["cholesky"][str(n)] = []
        gate_nz = p5.classify_phase5_gates(res_nz)["checks"]["solver_numerics"]
        assert gate_nz["status"] == "failed", f"expected failure for fp_ram={fp_ram!r}, pf_ram={pf_ram!r}"


def test_round2_spectrum_numpy_int_and_strict_err_ulp_validation():
    from copy import deepcopy

    # find_min_s_reaching_fp64 accepts np.integer for s, rejects np.bool_, and never lets valid sibling hide NaN/-1/None
    np_rows = [
        {"s": np.int64(12), "max_ulp": np.int64(500), "err_elem": np.float64(1e-13)},
        {"s": np.int64(14), "max_ulp": np.int64(0), "err_elem": np.float64(0.0)},
        {"s": np.int64(16), "max_ulp": np.int64(0), "err_elem": np.float64(0.0)},
    ]
    assert p5.find_min_s_reaching_fp64(np_rows) == 14
    assert p5.find_min_s_reaching_fp64([{"s": np.bool_(True), "max_ulp": 0, "err_elem": 0.0}]) is None

    # Valid sibling must NEVER hide NaN, None, negative, or bool in the other field
    for bad_row in (
        {"s": 14, "max_ulp": 0, "err_elem": float("nan")},
        {"s": 14, "max_ulp": 0, "err_elem": None},
        {"s": 14, "max_ulp": 0, "err_elem": -1e-17},
        {"s": 14, "max_ulp": 0, "err_elem": False},
        {"s": 14, "max_ulp": -1, "err_elem": 0.0},
        {"s": 14, "max_ulp": None, "err_elem": 0.0},
        {"s": 14, "max_ulp": False, "err_elem": 0.0},
    ):
        assert p5.find_min_s_reaching_fp64([bad_row], criterion="combined") is None
        assert p5.find_min_s_reaching_fp64([bad_row], criterion="ulp") is None
        assert p5.find_min_s_reaching_fp64([bad_row], criterion="err_elem") is None

    # Across ALL measured spectrum rows (e.g. cancel:ACCU, not only FAST crossover), invalid err_elem or max_ulp must fail
    base = _mock_phase5_result(quick=True)
    # Also confirm np.int64 s and max_ulp pass end-to-end
    np_res = deepcopy(base)
    for row in np_res["sections"]["spectrum"]["shapes"]["256"]["distributions"]["uniform"]["modes"]["FAST"]:
        row["s"] = np.int64(row["s"])
        row["max_ulp"] = np.int32(row["max_ulp"])
    assert p5.classify_phase5_gates(np_res)["checks"]["spectrum_numerics"]["status"] == "passed"

    for field, bad_val in (
        ("err_elem", float("nan")),
        ("err_elem", float("inf")),
        ("err_elem", -1e-16),
        ("err_elem", None),
        ("err_elem", False),
        ("max_ulp", -1),
        ("max_ulp", None),
        ("max_ulp", False),
        ("max_ulp", 0.5),
    ):
        bad = deepcopy(base)
        bad["sections"]["spectrum"]["shapes"]["256"]["distributions"]["cancel"]["modes"]["ACCU"][0][field] = bad_val
        gate = p5.classify_phase5_gates(bad)["checks"]["spectrum_numerics"]
        assert gate["status"] == "failed", f"expected spectrum failure for cancel:ACCU {field}={bad_val!r}"
        assert f"missing or invalid {field}" in gate["reason"]


def test_round2_phase5_malformed_inputs_and_solver_summary_all_info_zero(monkeypatch):
    # fingerprint=None and non-dict energy.shapes / workloads must NOT crash classify_phase5_gates or render_markdown
    for bad_shapes in (["not_a_dict"], "bad", {"4096": "not_a_dict"}, {"4096": {"status": "measured", "workloads": "bad"}}):
        malformed = {
            "fingerprint": None,
            "protocol": {"quick": True, "sections": ["energy"]},
            "sections": {
                "energy": {
                    "status": "measured",
                    "shapes": bad_shapes,
                }
            },
        }
        gates = p5.classify_phase5_gates(malformed)
        assert gates["is_apple10"] is False
        assert gates["checks"]["energy_telemetry"]["status"] == "diagnostic"
        md = p5.render_markdown({**malformed, "gates": gates})
        assert "Phase 5 Report" in md

    # run_section_solver: status="error" on any config must set summary.all_info_zero=False even if others succeeded
    class _FakeCtx:
        memory_limits = {
            "max_buffer_length_bytes": 32 * 2**30,
            "recommended_working_set_bytes": 48 * 2**30,
        }

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def trim_workspace(self):
            return None

    class _PartialFailSolver:
        CHOL_MODE_MAP = {"full_gemm": 0, "blocked_syrk": 1}

        def solver_available(self):
            return True

        def make_lu_matrix(self, n, kind="hpl", seed=0):
            return np.eye(n, dtype=np.float64)

        def make_spd_matrix(self, n, seed=0):
            return np.eye(n, dtype=np.float64)

        def hybrid_lu_solve(self, ctx, A, b, **kwargs):
            if kwargs.get("trailing_backend") == "accelerate":
                raise RuntimeError("boom on native accelerate")
            return {
                "x": b.copy(),
                "lu": A.copy(),
                "ipiv": np.arange(A.shape[0], dtype=np.int32),
                "info": 0,
                "profile": {"total_ms": 5.0, "nocopy_active": 1},
                "metrics": {"rel_res_inf": 1e-16, "rel_res_2": 1e-16, "hpl_backward_err": 0.01, "factor_res": 1e-17},
            }

        def hybrid_cholesky_solve(self, ctx, A, b, **kwargs):
            return {
                "x": b.copy(),
                "L": A.copy(),
                "info": 0,
                "profile": {"total_ms": 4.0, "nocopy_active": 1},
                "metrics": {"rel_res_inf": 1e-16, "rel_res_2": 1e-16, "hpl_backward_err": 0.01, "factor_res": 1e-17},
            }

    monkeypatch.setattr(p5, "MetalContext", _FakeCtx)
    monkeypatch.setattr(p5, "_import_solver_module", lambda: _PartialFailSolver())
    monkeypatch.setattr(p5, "_openblas_lapack_available", lambda: False)
    sec = p5.run_section_solver(quick=True, seed=1, batches=1, samples=1, warmups=0, fingerprint={"mem_bytes": 64 * 2**30})
    assert sec["status"] == "measured"
    assert sec["summary"]["measured_configs"] < sec["summary"]["total_configs"]
    assert sec["summary"]["all_info_zero"] is False


def test_round3_phase5_schema1_solver_sample_compatibility_and_strict_rejections(m5_phase5_archive):
    from copy import deepcopy

    # 1) Untouched historical schema v1 M5 Pro archive passes with exact max HPL error and no in-place mutation
    orig_max_bwd = m5_phase5_archive["gates"]["checks"]["solver_numerics"]["measured_value"]
    gates = p5.classify_phase5_gates(m5_phase5_archive)
    assert gates["overall_passed"] is True
    sol_gate = gates["checks"]["solver_numerics"]
    assert sol_gate["status"] == "passed"
    assert sol_gate["measured_value"] == pytest.approx(orig_max_bwd)
    assert sol_gate["measured_value"] == pytest.approx(0.00514241, abs=1e-7)
    assert sol_gate["schema_compatibility"] == "schema_v1_derived_sample_has_nonfinite_metrics"
    assert sol_gate["derived_sample_nonfinite_flags"] == 230
    assert "has_nonfinite_metrics" not in m5_phase5_archive["sections"]["solver"]["lu"]["1024"][0]["samples"][0]

    # 2) Schema v1 parent row MUST still have explicit has_nonfinite_metrics=False
    for bad_parent in (_MISSING, None, True, 0, "false"):
        case = deepcopy(m5_phase5_archive)
        row = case["sections"]["solver"]["lu"]["1024"][0]
        if bad_parent is _MISSING:
            del row["has_nonfinite_metrics"]
        else:
            row["has_nonfinite_metrics"] = bad_parent
        gate = p5.classify_phase5_gates(case)["checks"]["solver_numerics"]
        assert gate["status"] == "failed", f"expected failure for schema-1 parent has_nonfinite_metrics={bad_parent!r}"
        assert "has_nonfinite_metrics" in gate["reason"]

    # 3) Schema v1 sample with explicit invalid has_nonfinite_metrics MUST fail
    for bad_sample in (None, True, 0, "false"):
        case = deepcopy(m5_phase5_archive)
        case["sections"]["solver"]["lu"]["1024"][0]["samples"][0]["has_nonfinite_metrics"] = bad_sample
        gate = p5.classify_phase5_gates(case)["checks"]["solver_numerics"]
        assert gate["status"] == "failed", f"expected failure for schema-1 sample has_nonfinite_metrics={bad_sample!r}"
        assert "has_nonfinite_metrics" in gate["reason"]

    # 4) Schema v1 sample omitting has_nonfinite_metrics MUST fail if ANY of the 4 *_nonfinite flags is True/missing/non-bool
    for field in SOLVER_METRIC_FIELDS:
        marker = f"{field}_nonfinite"
        for bad_marker in (_MISSING, True, None, 0, 1, "false"):
            case = deepcopy(m5_phase5_archive)
            sample = case["sections"]["solver"]["cholesky"]["1024"][0]["samples"][0]
            if bad_marker is _MISSING:
                del sample[marker]
            else:
                sample[marker] = bad_marker
            gate = p5.classify_phase5_gates(case)["checks"]["solver_numerics"]
            assert gate["status"] == "failed", f"expected failure for schema-1 sample {marker}={bad_marker!r}"

    # 5) Schema v1 mixed row (some samples explicitly carry has_nonfinite_metrics, another omits it) MUST fail
    mixed = deepcopy(m5_phase5_archive)
    mixed["sections"]["solver"]["lu"]["1024"][0]["samples"][0]["has_nonfinite_metrics"] = False
    g_mixed = p5.classify_phase5_gates(mixed)["checks"]["solver_numerics"]
    assert g_mixed["status"] == "failed"
    assert "has_nonfinite_metrics" in g_mixed["reason"]

    # 6) Non-v1 schema_version (including schema_version=2, missing, None, bool True==1 trap, "1") MUST NOT derive
    for bad_sv in (_MISSING, None, 2, 3, True, False, "1", 1.0):
        case = deepcopy(m5_phase5_archive)
        if bad_sv is _MISSING:
            del case["schema_version"]
        else:
            case["schema_version"] = bad_sv
        gate = p5.classify_phase5_gates(case)["checks"]["solver_numerics"]
        assert gate["status"] == "failed", f"expected failure for schema_version={bad_sv!r}"
        assert "has_nonfinite_metrics=None" in gate["reason"]

    # 7) Current schema v2 payload with ALL samples omitting has_nonfinite_metrics MUST still fail
    v2 = _mock_phase5_result(quick=True)
    assert v2["schema_version"] == p5.PHASE5_SCHEMA_VERSION == 2
    for family in ("lu", "cholesky"):
        for rows in v2["sections"]["solver"][family].values():
            for row in rows:
                for sample in row["samples"]:
                    del sample["has_nonfinite_metrics"]
    g_v2 = p5.classify_phase5_gates(v2)["checks"]["solver_numerics"]
    assert g_v2["status"] == "failed"
    assert "has_nonfinite_metrics=None" in g_v2["reason"]


def test_round3_phase5_quick_artifacts_never_overwrite_full_acceptance(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from copy import deepcopy

    mock_full = _mock_phase5_result(quick=False)
    mock_quick = _mock_phase5_result(quick=True)

    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "metal_is_available", lambda: True)
    monkeypatch.setattr(p5, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p5, "MetalContext", nullcontext)
    monkeypatch.setattr(
        p5,
        "collect_fingerprint",
        lambda *a, **kw: (deepcopy(mock_full["fingerprint"]), {}),
    )
    monkeypatch.setattr(
        p5,
        "run_section_spectrum",
        lambda **kwargs: deepcopy((mock_quick if kwargs.get("quick") else mock_full)["sections"]["spectrum"]),
    )
    monkeypatch.setattr(
        p5,
        "run_section_solver",
        lambda **kwargs: deepcopy((mock_quick if kwargs.get("quick") else mock_full)["sections"]["solver"]),
    )
    monkeypatch.setattr(
        p5,
        "run_section_energy",
        lambda **kwargs: deepcopy((mock_quick if kwargs.get("quick") else mock_full)["sections"]["energy"]),
    )

    out_dir = tmp_path / "results"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sentinels = {
        out_dir / "m5_pro_phase5_acceptance.json": '{"full_phase5": true}\n',
        out_dir / "m5_pro_phase5_acceptance.md": "# Full Phase 5 Sentinel\n",
        out_dir / "m5_pro_phase5_acceptance_quick.json": '{"full_quick_phase5": true}\n',
        out_dir / "m5_pro_phase5_acceptance_quick.md": "# Full Quick Phase 5 Sentinel\n",
        fig_dir / "m5_pro_pareto_spectrum.svg": "<svg>full-pareto</svg>\n",
        fig_dir / "m5_pro_solver_scaling.svg": "<svg>full-solver</svg>\n",
        fig_dir / "m5_pro_energy_efficiency.svg": "<svg>full-energy</svg>\n",
        fig_dir / "m5_pro_quick_pareto_spectrum.svg": "<svg>quick-pareto</svg>\n",
        fig_dir / "m5_pro_quick_solver_scaling.svg": "<svg>quick-solver</svg>\n",
        fig_dir / "m5_pro_quick_energy_efficiency.svg": "<svg>quick-energy</svg>\n",
    }
    for path, text in sentinels.items():
        path.write_text(text, encoding="utf-8")

    # 1) Partial --quick run writes *_quick_partial_<sec> artifacts & SVGs, leaving BOTH full and *_quick intact
    args_qp = p5.parse_args(
        ["--quick", "--sections", "energy", "--out-dir", str(out_dir), "--build-dir", str(tmp_path), "--no-power"]
    )
    res_qp, _, exit_qp = p5.run_phase5(args_qp)
    assert exit_qp == 0
    assert res_qp["schema_version"] == p5.PHASE5_SCHEMA_VERSION == 2
    assert (out_dir / "m5_pro_phase5_acceptance_quick_partial_energy.json").is_file()
    assert (out_dir / "m5_pro_phase5_acceptance_quick_partial_energy.md").is_file()
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        assert (fig_dir / f"m5_pro_quick_partial_energy_{suffix}.svg").is_file()

    # 2) Partial non-quick run (--sections energy) writes *_partial_energy artifacts & SVGs, leaving full intact
    args_p = p5.parse_args(
        ["--sections", "energy", "--out-dir", str(out_dir), "--build-dir", str(tmp_path), "--no-power"]
    )
    res_p, _, exit_p = p5.run_phase5(args_p)
    assert exit_p == 0
    assert (out_dir / "m5_pro_phase5_acceptance_partial_energy.json").is_file()
    assert (out_dir / "m5_pro_phase5_acceptance_partial_energy.md").is_file()
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        assert (fig_dir / f"m5_pro_partial_energy_{suffix}.svg").is_file()

    # 3) Partial multi-section canonical ordering (--sections solver,spectrum -> _partial_spectrum_solver)
    args_ps = p5.parse_args(
        ["--sections", "solver,spectrum", "--out-dir", str(out_dir), "--build-dir", str(tmp_path), "--no-power"]
    )
    _, _, exit_ps = p5.run_phase5(args_ps)
    assert exit_ps == 0
    assert (out_dir / "m5_pro_phase5_acceptance_partial_spectrum_solver.json").is_file()
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        assert (fig_dir / f"m5_pro_partial_spectrum_solver_{suffix}.svg").is_file()

    for path, expected in sentinels.items():
        assert path.read_text(encoding="utf-8") == expected

    # 4) Full --quick run (all 3 sections) writes *_quick artifacts & SVGs without touching full sentinels
    fq_dir = tmp_path / "full_quick_results"
    fq_figs = fq_dir / "figures"
    fq_figs.mkdir(parents=True)
    (fq_dir / "m5_pro_phase5_acceptance.json").write_text('{"full": true}\n', encoding="utf-8")
    (fq_figs / "m5_pro_pareto_spectrum.svg").write_text("<svg>full</svg>\n", encoding="utf-8")
    args_fq = p5.parse_args(
        ["--quick", "--batches", "2", "--samples", "3", "--out-dir", str(fq_dir), "--build-dir", str(tmp_path), "--no-power"]
    )
    _, _, exit_fq = p5.run_phase5(args_fq)
    assert exit_fq == 0
    assert (fq_dir / "m5_pro_phase5_acceptance_quick.json").is_file()
    assert (fq_dir / "m5_pro_phase5_acceptance_quick.md").is_file()
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        assert (fq_figs / f"m5_pro_quick_{suffix}.svg").is_file()
    assert (fq_dir / "m5_pro_phase5_acceptance.json").read_text(encoding="utf-8") == '{"full": true}\n'
    assert (fq_figs / "m5_pro_pareto_spectrum.svg").read_text(encoding="utf-8") == "<svg>full</svg>\n"

    # 5) True full run (all 3 sections, without --quick) writes canonical non-_quick, non-_partial filenames
    full_dir = tmp_path / "full_results"
    args_f = p5.parse_args(["--out-dir", str(full_dir), "--build-dir", str(tmp_path), "--no-power"])
    res_f, _, exit_f = p5.run_phase5(args_f)
    assert exit_f == 0
    assert res_f["schema_version"] == p5.PHASE5_SCHEMA_VERSION == 2
    assert (full_dir / "m5_pro_phase5_acceptance.json").is_file()
    assert (full_dir / "m5_pro_phase5_acceptance.md").is_file()
    assert not (full_dir / "m5_pro_phase5_acceptance_quick.json").exists()
    assert list(full_dir.glob("*_partial_*")) == []
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        assert (full_dir / "figures" / f"m5_pro_{suffix}.svg").is_file()

    # 6) Full 3-section run whose energy section is skipped MUST write _partial_spectrum_solver and NOT overwrite full
    full_orig = {
        p: p.read_bytes()
        for p in (
            full_dir / "m5_pro_phase5_acceptance.json",
            full_dir / "m5_pro_phase5_acceptance.md",
            *(full_dir / "figures" / f"m5_pro_{s}.svg" for s in ("pareto_spectrum", "solver_scaling", "energy_efficiency")),
        )
    }
    monkeypatch.setattr(
        p5,
        "run_section_energy",
        lambda **kwargs: {"status": "skipped", "reason": "no measured shape", "shapes": {}},
    )
    _, _, exit_skip = p5.run_phase5(
        p5.parse_args(["--out-dir", str(full_dir), "--build-dir", str(tmp_path), "--no-power"])
    )
    assert exit_skip == 0
    assert (full_dir / "m5_pro_phase5_acceptance_partial_spectrum_solver.json").is_file()
    assert (full_dir / "m5_pro_phase5_acceptance_partial_spectrum_solver.md").is_file()
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        assert (full_dir / "figures" / f"m5_pro_partial_spectrum_solver_{suffix}.svg").is_file()
    for p, expected in full_orig.items():
        assert p.read_bytes() == expected


@pytest.mark.parametrize(
    ("missing_section", "valid_sections"),
    [("spectrum", "solver_energy"), ("solver", "spectrum_energy")],
)
def test_phase5_incomplete_section_cannot_replace_full_artifacts(monkeypatch, tmp_path, missing_section, valid_sections):
    from contextlib import nullcontext
    from copy import deepcopy

    fixture = _mock_phase5_result()
    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "metal_is_available", lambda: True)
    monkeypatch.setattr(p5, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p5, "MetalContext", nullcontext)
    monkeypatch.setattr(p5, "collect_fingerprint", lambda *a, **kw: (fixture["fingerprint"], {}))
    for sec in ("spectrum", "solver", "energy"):
        monkeypatch.setattr(
            p5, f"run_section_{sec}", lambda sec=sec, **kw: deepcopy(fixture["sections"][sec]),
        )
    argv = ["--out-dir", str(tmp_path), "--build-dir", str(tmp_path), "--no-power"]
    assert p5.main(argv) == 0

    report = tmp_path / "m5_pro_phase5_acceptance.json"
    figures = tmp_path / "figures"
    paths = [report, report.with_suffix(".md"), *sorted(figures.glob("m5_pro_*.svg"))]
    assert len(paths) == 5
    saved = {path: path.read_bytes() for path in paths}

    if missing_section == "spectrum":
        sample = fixture["sections"]["spectrum"]["shapes"]["4096"]["distributions"]["hpl"]["modes"]["FAST"][0]
        sample["point_count"] = 1
        sample["err_elem"] *= 1.8
        expected_reason = "point_count=1"
    else:
        fixture["sections"]["solver"]["lu"]["1024"].pop()
        expected_reason = "config coverage mismatch"

    # An edited archive can retain the old "passed" gate. Plotting must check coverage itself.
    edited = json.loads(saved[report])
    edited["sections"] = fixture["sections"]
    edited_path = tmp_path / "edited.json"
    edited_path.write_text(json.dumps(edited, allow_nan=False), encoding="utf-8")
    plot_args = ["--input", str(edited_path), "--out-dir", str(figures)]
    assert plot_phase5.main(plot_args) == 0
    assert plot_phase5.main([*plot_args, "--prefix", "m5_pro"]) == 0
    for path, content in saved.items():
        assert path.read_bytes() == content

    assert p5.main(argv) == 1
    partial = tmp_path / f"m5_pro_phase5_acceptance_partial_{valid_sections}.json"
    gate = json.loads(partial.read_text())["gates"]["checks"][f"{missing_section}_numerics"]
    assert gate["status"] == "failed"
    assert expected_reason in gate["reason"]
    assert partial.with_suffix(".md").is_file()
    assert len(list(figures.glob(f"m5_pro_partial_{valid_sections}_*.svg"))) == 3
    for path, content in saved.items():
        assert path.read_bytes() == content


def test_round4_standalone_plot_phase5_respects_quick_and_partial_protocol(tmp_path):
    """P2: Standalone plot_phase5 shares quick/partial default naming with run_phase5; --prefix overrides."""
    from copy import deepcopy

    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()
    chart_keys = ("pareto_spectrum", "solver_scaling", "energy_efficiency")
    full_sentinels = {
        fig_dir / f"m2_{k}.svg": f"<svg>official-m2-{k}</svg>\n" for k in chart_keys
    }
    quick_sentinels = {
        fig_dir / f"m2_quick_{k}.svg": f"<svg>official-m2-quick-{k}</svg>\n" for k in chart_keys
    }
    for path, content in {**full_sentinels, **quick_sentinels}.items():
        path.write_text(content, encoding="utf-8")

    # 1) Partial quick JSON (exact GPT repro shape: platform=m2, quick=True, sections=[spectrum, solver])
    m2_qp = _mock_phase5_result(quick=True)
    m2_qp["platform"] = "m2"
    m2_qp["protocol"]["sections"] = ["spectrum", "solver"]
    m2_qp["sections"].pop("energy", None)
    qp_json = tmp_path / "m2_phase5_acceptance_quick_partial_spectrum_solver.json"
    qp_json.write_text(json.dumps(p5._sanitize_json(m2_qp), allow_nan=False), encoding="utf-8")
    assert plot_phase5.main(["--input", str(qp_json), "--out-dir", str(fig_dir)]) == 0
    for k in chart_keys:
        assert (fig_dir / f"m2_quick_partial_spectrum_solver_{k}.svg").is_file()
    for path, expected in {**full_sentinels, **quick_sentinels}.items():
        assert path.read_text(encoding="utf-8") == expected

    # 2) Partial non-quick JSON (platform=m2, quick=False, sections=[energy])
    m2_p = _mock_phase5_result(quick=False)
    m2_p["platform"] = "m2"
    m2_p["protocol"]["sections"] = ["energy"]
    m2_p["sections"] = {"energy": m2_p["sections"]["energy"]}
    p_json = tmp_path / "m2_phase5_acceptance_partial_energy.json"
    p_json.write_text(json.dumps(p5._sanitize_json(m2_p), allow_nan=False), encoding="utf-8")
    assert plot_phase5.main(["--input", str(p_json), "--out-dir", str(fig_dir)]) == 0
    for k in chart_keys:
        assert (fig_dir / f"m2_partial_energy_{k}.svg").is_file()
    for path, expected in {**full_sentinels, **quick_sentinels}.items():
        assert path.read_text(encoding="utf-8") == expected

    # 3) Full quick JSON (all 3 sections, quick=True) writes m2_quick_*.svg and NEVER touches m2_*.svg
    m2_q_dir = tmp_path / "figs_full_quick"
    m2_q_dir.mkdir()
    for k in chart_keys:
        (m2_q_dir / f"m2_{k}.svg").write_text(f"<svg>full-{k}</svg>\n", encoding="utf-8")
    m2_q = _mock_phase5_result(quick=True)
    m2_q["platform"] = "m2"
    q_json = tmp_path / "m2_phase5_acceptance_quick.json"
    q_json.write_text(json.dumps(p5._sanitize_json(m2_q), allow_nan=False), encoding="utf-8")
    assert plot_phase5.main(["--input", str(q_json), "--out-dir", str(m2_q_dir)]) == 0
    for k in chart_keys:
        assert (m2_q_dir / f"m2_quick_{k}.svg").is_file()
        assert (m2_q_dir / f"m2_{k}.svg").read_text(encoding="utf-8") == f"<svg>full-{k}</svg>\n"

    # 4) Protocol claiming all 3 sections while sections dict omits spectrum & solver still gets _partial_energy
    mismatched = deepcopy(m2_p)
    mismatched["protocol"]["sections"] = ["spectrum", "solver", "energy"]
    assert plot_phase5.default_phase5_figure_prefix(mismatched) == "m2_partial_energy"

    # 5) Malformed / missing / duplicate protocol fields & empty section dicts must never use official bare slug
    for hostile_case in (
        {"platform": "m2", "protocol": {"quick": "yes", "sections": [["bad"]]}, "sections": {}},
        {"platform": "m2", "protocol": "corrupted", "sections": {"spectrum": {"status": "measured"}, "solver": {"status": "measured"}, "energy": {"status": "measured"}}},
        {"platform": "m2", "sections": {"spectrum": {"status": "measured"}, "solver": {"status": "measured"}, "energy": {"status": "measured"}}},
        {"platform": "m2", "protocol": {"sections": ["spectrum", "solver", "energy"]}, "sections": {"spectrum": {"status": "measured"}, "solver": {"status": "measured"}, "energy": {"status": "measured"}}},
        {"platform": "m2", "protocol": {"quick": False, "sections": ["spectrum", "spectrum", "solver", "energy"]}, "sections": {"spectrum": {"status": "measured"}, "solver": {"status": "measured"}, "energy": {"status": "measured"}}},
        {"platform": "m2", "protocol": {"quick": False, "sections": ["spectrum", "solver", "energy"]}, "sections": {}},
        {"platform": "m2", "protocol": {"quick": False, "sections": ["spectrum", "solver", "energy"]}, "sections": {"spectrum": {}, "solver": {}, "energy": {}}},
        {"platform": "m2", "protocol": {"quick": "yes", "sections": ["spectrum", "solver", "energy"]}, "sections": {"spectrum": {"status": "measured"}, "solver": {"status": "measured"}, "energy": {"status": "measured"}}},
    ):
        assert plot_phase5.default_phase5_figure_prefix(hostile_case) == "m2_partial"

    # 6) Explicit --prefix still overrides default naming even for quick/partial JSON
    assert plot_phase5.main(["--input", str(qp_json), "--out-dir", str(fig_dir), "--prefix", "custom_tag"]) == 0
    for k in chart_keys:
        assert (fig_dir / f"custom_tag_{k}.svg").is_file()

    # 7) Full historical M5 Pro archive uses canonical bare platform prefix m5_pro_*.svg
    hist_path = Path(__file__).resolve().parents[2] / "results" / "m5_pro_phase5_acceptance.json"
    hist_dir = tmp_path / "hist_figs"
    assert plot_phase5.main(["--input", str(hist_path), "--out-dir", str(hist_dir)]) == 0
    for k in chart_keys:
        assert (hist_dir / f"m5_pro_{k}.svg").is_file()

    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    hist["sections"]["spectrum"]["shapes"]["4096"]["distributions"].pop("hpl")
    bad_path = tmp_path / "missing_hpl.json"
    bad_path.write_text(json.dumps(hist, allow_nan=False), encoding="utf-8")
    central = hist_dir / "m5_pro_pareto_spectrum.svg"
    original_svg = central.read_bytes()
    assert plot_phase5.main(
        ["--input", str(bad_path), "--out-dir", str(hist_dir), "--prefix", "m5_pro"],
    ) == 0
    assert central.read_bytes() == original_svg
    assert (hist_dir / "m5_pro_partial_solver_energy_pareto_spectrum.svg").is_file()

    # 8) Skipped / unmeasured / empty sections MUST NOT use bare prefix or overwrite canonical full SVGs
    hist_full = json.loads(hist_path.read_text(encoding="utf-8"))
    orig_energy_svg = (hist_dir / "m5_pro_energy_efficiency.svg").read_bytes()
    orig_pareto_svg = (hist_dir / "m5_pro_pareto_spectrum.svg").read_bytes()
    for label, mutate, expected_prefix in (
        (
            "skipped energy",
            lambda r: r["sections"].__setitem__(
                "energy", {"status": "skipped", "reason": "no measured shape", "shapes": {}}
            ),
            "m5_pro_partial_spectrum_solver",
        ),
        (
            "measured energy with empty shapes",
            lambda r: r["sections"].__setitem__("energy", {"status": "measured", "shapes": {}}),
            "m5_pro_partial_spectrum_solver",
        ),
        (
            "measured energy with skipped shape",
            lambda r: r["sections"].__setitem__(
                "energy", {"status": "measured", "shapes": {"4096": {"status": "skipped", "workloads": []}}}
            ),
            "m5_pro_partial_spectrum_solver",
        ),
        (
            "skipped solver",
            lambda r: r["sections"].__setitem__("solver", {"status": "skipped", "sizes": []}),
            "m5_pro_partial_spectrum_energy",
        ),
        (
            "skipped spectrum",
            lambda r: r["sections"].__setitem__("spectrum", {"status": "skipped", "shapes": {}}),
            "m5_pro_partial_solver_energy",
        ),
        (
            "primary spectrum missing HPL",
            lambda r: r["sections"]["spectrum"]["shapes"]["4096"]["distributions"].pop("hpl"),
            "m5_pro_partial_solver_energy",
        ),
        (
            "primary spectrum missing one FAST point",
            lambda r: r["sections"]["spectrum"]["shapes"]["4096"]["distributions"]["hpl"]["modes"]["FAST"].pop(),
            "m5_pro_partial_solver_energy",
        ),
        (
            "missing secondary spectrum shape",
            lambda r: r["sections"]["spectrum"]["shapes"].pop("8192"),
            "m5_pro_partial_solver_energy",
        ),
        (
            "all three skipped",
            lambda r: r["sections"].update(
                {
                    "spectrum": {"status": "skipped", "shapes": {}},
                    "solver": {"status": "skipped", "sizes": []},
                    "energy": {"status": "skipped", "shapes": {}},
                }
            ),
            "m5_pro_partial",
        ),
        (
            "spectrum with only s",
            lambda r: [
                d["modes"].__setitem__(m, [{"s": row["s"]} for row in rows])
                for s_rec in r["sections"]["spectrum"]["shapes"].values()
                for d in s_rec.get("distributions", {}).values()
                for m, rows in list(d.get("modes", {}).items())
            ],
            "m5_pro_partial_solver_energy",
        ),
        (
            "spectrum missing tflops",
            lambda r: [
                row.pop("tflops", None)
                for s_rec in r["sections"]["spectrum"]["shapes"].values()
                for d in s_rec.get("distributions", {}).values()
                for rows in d.get("modes", {}).values()
                for row in rows
            ],
            "m5_pro_partial_solver_energy",
        ),
        (
            "solver missing cholesky data",
            lambda r: r["sections"]["solver"].__setitem__("cholesky", {}),
            "m5_pro_partial_spectrum_energy",
        ),
        (
            "energy incomplete cpu rail with no metrics",
            lambda r: r["sections"].__setitem__(
                "energy",
                {
                    "status": "measured",
                    "shapes": {
                        "4096": {
                            "status": "measured",
                            "workloads": [
                                {
                                    "workload": "cpu_openblas",
                                    "status": "measured",
                                    "soc_package_status": "incomplete_cpu_rail",
                                    "soc_package_gflops_per_w": 25.0,
                                }
                            ],
                        }
                    },
                },
            ),
            "m5_pro_partial_spectrum_solver",
        ),
    ):
        damaged = deepcopy(hist_full)
        mutate(damaged)
        assert plot_phase5.default_phase5_figure_prefix(damaged) == expected_prefix, label
        d_json = tmp_path / f"{label.replace(' ', '_')}.json"
        d_json.write_text(json.dumps(damaged, allow_nan=False), encoding="utf-8")
        assert plot_phase5.main(["--input", str(d_json), "--out-dir", str(hist_dir)]) == 0
        for k in chart_keys:
            assert (hist_dir / f"{expected_prefix}_{k}.svg").is_file()
        assert (hist_dir / "m5_pro_energy_efficiency.svg").read_bytes() == orig_energy_svg
        assert (hist_dir / "m5_pro_pareto_spectrum.svg").read_bytes() == orig_pareto_svg


# ---------------------------------------------------------------------------
# 5. Live end-to-end --quick smoke test on Metal hardware
# ---------------------------------------------------------------------------


@requires_phase5_metal
def test_live_quick_phase5_end_to_end(tmp_path):
    build_dir = Path(os.environ.get("OZAKI_BUILD_DIR", "build")).resolve()
    lock_file = tmp_path / "m5_pro_smoke.lock"
    args = p5.parse_args(
        [
            "--build-dir",
            str(build_dir),
            "--out-dir",
            str(tmp_path / "results"),
            "--sections",
            "spectrum,solver,energy",
            "--quick",
            "--energy-seconds",
            "0.5",
            "--no-power",
            "--lock-file",
            str(lock_file),
        ]
    )
    result, markdown, exit_code = p5.run_phase5(args)
    assert exit_code == 0, f"Phase 5 quick smoke failed gates: {result.get('gates')}"

    slug = result["platform"]
    json_path = tmp_path / "results" / f"{slug}_phase5_acceptance_quick.json"
    md_path = tmp_path / "results" / f"{slug}_phase5_acceptance_quick.md"
    assert json_path.is_file()
    assert md_path.is_file()
    assert not (tmp_path / "results" / f"{slug}_phase5_acceptance.json").exists()
    assert not (tmp_path / "results" / f"{slug}_phase5_acceptance.md").exists()

    # Strict RFC 8259 JSON and no local home path leaks.
    raw_json = json_path.read_text(encoding="utf-8")
    assert all(prefix not in raw_json and prefix not in markdown for prefix in HOME_PATH_PREFIXES)
    decoded = json.loads(raw_json)
    assert decoded["schema_version"] == p5.PHASE5_SCHEMA_VERSION
    assert decoded["phase"] == "phase5"
    assert decoded["protocol"]["lock_used"] is True
    assert set(decoded["sections"]) == {"spectrum", "solver", "energy"}

    # Verify spectrum recorded all 6 distributions, both FAST & ACCU, and 0 quantized mismatches
    spec_256 = decoded["sections"]["spectrum"]["shapes"]["256"]
    assert spec_256["status"] == "measured"
    assert set(spec_256["distributions"]) == {d.key for d in p5.SPECTRUM_DISTRIBUTIONS}
    for d_key, d_rec in spec_256["distributions"].items():
        for mode_name in ("FAST", "ACCU"):
            rows = d_rec["modes"][mode_name]
            assert len(rows) == len(p5.QUICK_SPECTRUM_S_PRIMARY)
            for row in rows:
                assert row["quantized_max_ulp"] == 0, f"{d_key} {mode_name} s={row['s']} quantized mismatch"
                assert row["gemm_vs_phase3_mismatches"] == 0
    assert spec_256["distributions"]["uniform"]["min_s_fp64"]["FAST"] <= 16
    assert spec_256["distributions"]["hpl"]["min_s_fp64"]["FAST"] <= 16

    # Verify solver section passed info==0 & HPL backward error
    solver_sec = decoded["sections"]["solver"]
    assert solver_sec["status"] == "measured"
    assert solver_sec["summary"]["all_info_zero"] is True
    assert solver_sec["summary"]["max_hpl_backward_err"] <= p5.SOLVER_HPL_BACKWARD_ERR_LIMIT

    # Verify energy section ran cleanly
    energy_sec = decoded["sections"]["energy"]
    assert energy_sec["status"] == "measured"
    assert energy_sec["shapes"]["1024"]["status"] == "measured"

    # Verify all 3 SVG figures exist and parse cleanly as XML
    fig_dir = tmp_path / "results" / "figures"
    for suffix in ("pareto_spectrum", "solver_scaling", "energy_efficiency"):
        svg_file = fig_dir / f"{slug}_quick_{suffix}.svg"
        assert svg_file.is_file()
        assert not (fig_dir / f"{slug}_{suffix}.svg").exists()
        root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")


def test_phase5_missing_required_s16_energy_does_not_overwrite_canonical_or_shrink_denominator(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from copy import deepcopy
    import hashlib

    hist_path = Path(__file__).resolve().parents[2] / "results" / "m5_pro_phase5_acceptance.json"
    full = json.loads(hist_path.read_text(encoding="utf-8"))
    corrupt = deepcopy(full)
    ener = corrupt["sections"]["energy"]
    for k, shape in ener["shapes"].items():
        row_idx = next(i for i, rec in enumerate(shape["workloads"]) if rec["workload"] == "metal_s16")
        shape["workloads"][row_idx] = {
            "workload": "metal_s16",
            "backend": "metal",
            "s": 16,
            "shape": [int(k)] * 3,
            "status": "unavailable",
            "reason": "simulated s=16 warm-up RuntimeError",
        }
    corrupt["gates"] = p5.classify_phase5_gates(corrupt)
    telemetry = corrupt["gates"]["checks"]["energy_telemetry"]
    assert telemetry["measured_value"] == "6/8 with SoC power, 6/8 with SMC"
    assert telemetry["missing_required_workloads"] == ["4096:metal_s16", "8192:metal_s16"]
    assert telemetry["meets_target"] is False
    assert "4096:metal_s16" in telemetry["reason"]

    # Standalone plotter must protect canonical SVGs and downgrade to _partial_spectrum_solver
    assert plot_phase5.phase5_artifact_suffix(corrupt) == "_partial_spectrum_solver"
    bad_input = tmp_path / "phase5-no-s16-energy.json"
    bad_input.write_text(json.dumps(corrupt, allow_nan=False), encoding="utf-8")
    figures = tmp_path / "standalone_figs"
    assert plot_phase5.main(["--input", str(hist_path), "--out-dir", str(figures)]) == 0
    energy_svg = figures / "m5_pro_energy_efficiency.svg"
    before = hashlib.sha256(energy_svg.read_bytes()).hexdigest()
    assert plot_phase5.main(["--input", str(bad_input), "--out-dir", str(figures)]) == 0
    assert hashlib.sha256(energy_svg.read_bytes()).hexdigest() == before
    assert (figures / "m5_pro_partial_spectrum_solver_energy_efficiency.svg").is_file()

    # Optional cpu_openblas unavailable still satisfies canonical full naming when required workloads pass
    optional_only = deepcopy(full)
    for shape in optional_only["sections"]["energy"]["shapes"].values():
        shape["workloads"] = [w for w in shape["workloads"] if w["workload"] != "cpu_openblas"]
    assert plot_phase5.phase5_artifact_suffix(optional_only) == ""
    opt_gates = p5.classify_phase5_gates(optional_only)
    assert opt_gates["checks"]["energy_telemetry"]["measured_value"] == "6/6 with SoC power, 6/6 with SMC"
    assert opt_gates["checks"]["energy_telemetry"]["meets_target"] is True

    # Runner must also avoid overwriting canonical full JSON/MD/SVGs when metal_s16 is missing
    fixture = _mock_phase5_result(quick=False)
    fixture["sections"]["energy"] = deepcopy(full["sections"]["energy"])
    target = tmp_path / "runner_out"
    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "metal_is_available", lambda: True)
    monkeypatch.setattr(p5, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p5, "MetalContext", nullcontext)
    monkeypatch.setattr(p5, "collect_fingerprint", lambda *a, **kw: (deepcopy(fixture["fingerprint"]), {}))
    monkeypatch.setattr(p5, "run_section_spectrum", lambda **kw: deepcopy(fixture["sections"]["spectrum"]))
    monkeypatch.setattr(p5, "run_section_solver", lambda **kw: deepcopy(fixture["sections"]["solver"]))
    monkeypatch.setattr(p5, "run_section_energy", lambda **kw: deepcopy(fixture["sections"]["energy"]))
    assert p5.main(["--out-dir", str(target), "--build-dir", str(tmp_path), "--no-power", "--seed", "5005"]) == 0
    archive = target / "m5_pro_phase5_acceptance.json"
    markdown = target / "m5_pro_phase5_acceptance.md"
    canonical_svg = target / "figures" / "m5_pro_energy_efficiency.svg"
    canonical_bytes = {p: p.read_bytes() for p in (archive, markdown, canonical_svg)}

    monkeypatch.setattr(p5, "run_section_energy", lambda **kw: deepcopy(ener))
    assert p5.main(["--out-dir", str(target), "--build-dir", str(tmp_path), "--no-power", "--seed", "6006"]) == 0
    for p, expected in canonical_bytes.items():
        assert p.read_bytes() == expected
    assert json.loads(archive.read_text(encoding="utf-8"))["protocol"]["seed"] == 5005
    partial_json = target / "m5_pro_phase5_acceptance_partial_spectrum_solver.json"
    assert partial_json.is_file()
    assert json.loads(partial_json.read_text(encoding="utf-8"))["protocol"]["seed"] == 6006


def test_phase5_failed_markdown_replace_rolls_back_json_and_svgs(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from copy import deepcopy
    import errno
    import hashlib

    fixture = _mock_phase5_result(quick=False)
    target = tmp_path / "phase5_eio"
    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "metal_is_available", lambda: True)
    monkeypatch.setattr(p5, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p5, "MetalContext", nullcontext)
    monkeypatch.setattr(p5, "collect_fingerprint", lambda *a, **kw: (deepcopy(fixture["fingerprint"]), {}))
    for sec in ("spectrum", "solver", "energy"):
        monkeypatch.setattr(p5, f"run_section_{sec}", lambda sec=sec, **kw: deepcopy(fixture["sections"][sec]))

    cmd = ["--out-dir", str(target), "--build-dir", str(tmp_path), "--no-power"]
    assert p5.main([*cmd, "--seed", "1001"]) == 0
    archive = target / "m5_pro_phase5_acceptance.json"
    markdown = archive.with_suffix(".md")
    figs = [target / "figures" / f"m5_pro_{k}.svg" for k in ("pareto_spectrum", "solver_scaling", "energy_efficiency")]
    tracked = [archive, markdown, *figs]
    original_sha = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}

    fixture["sections"]["spectrum"]["shapes"]["4096"]["distributions"]["hpl"]["modes"]["FAST"][0]["err_elem"] *= 1.8
    real_replace = os.replace

    def fail_markdown(source, destination, *args, **kwargs):
        if Path(destination) == markdown:
            raise OSError(errno.EIO, "injected Markdown replace failure")
        return real_replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(_atomic_io.os, "replace", fail_markdown)
        with pytest.raises(OSError) as exc_info:
            p5.main([*cmd, "--seed", "2002"])
        assert exc_info.value.errno == errno.EIO

    for p, expected_sha in original_sha.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected_sha
    assert json.loads(archive.read_text(encoding="utf-8"))["protocol"]["seed"] == 1001
    assert not list(target.glob(".ozaki-*"))


def test_phase5_serializes_concurrent_publishers_under_archive_lock(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from copy import deepcopy
    from threading import Event

    fixture = _mock_phase5_result(quick=False)
    target = tmp_path / "phase5_concurrent"
    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "metal_is_available", lambda: True)
    monkeypatch.setattr(p5, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p5, "MetalContext", nullcontext)
    monkeypatch.setattr(p5, "collect_fingerprint", lambda *a, **kw: (deepcopy(fixture["fingerprint"]), {}))
    monkeypatch.setattr(p5, "run_section_spectrum", lambda **kw: deepcopy(fixture["sections"]["spectrum"]))
    monkeypatch.setattr(p5, "run_section_energy", lambda **kw: deepcopy(fixture["sections"]["energy"]))

    def solver_for_seed(*, seed, **kwargs):
        solver = deepcopy(fixture["sections"]["solver"])
        solver["lu"]["1024"][0]["gflops"] = float(seed)
        return solver

    monkeypatch.setattr(p5, "run_section_solver", solver_for_seed)

    first_svg = Event()
    second_at_lock = Event()
    second_done = Event()
    resume_first = Event()
    real_lock = _atomic_io.archive_lock
    real_replace = os.replace
    seen_first_writer = Event()

    def observe_lock(path):
        if first_svg.is_set():
            second_at_lock.set()
        return real_lock(path)

    def synchronized_replace(source, destination):
        dest_path = Path(destination)
        if dest_path.name == "m5_pro_phase5_acceptance.json":
            seed = json.loads(Path(source).read_text(encoding="utf-8"))["protocol"]["seed"]
            real_replace(source, destination)
            if seed == 3003 and not seen_first_writer.is_set():
                seen_first_writer.set()
                first_svg.set()
                if not resume_first.wait(10):
                    raise RuntimeError("test did not release first Phase 5 publisher")
            else:
                second_done.set()
            return
        real_replace(source, destination)

    monkeypatch.setattr(_atomic_io, "archive_lock", observe_lock)
    monkeypatch.setattr(_atomic_io.os, "replace", synchronized_replace)
    cmd = ["--out-dir", str(target), "--build-dir", str(tmp_path), "--no-power"]
    with ThreadPoolExecutor(2) as pool:
        writer_a = pool.submit(p5.main, [*cmd, "--seed", "3003"])
        try:
            assert first_svg.wait(10)
            writer_b = pool.submit(p5.main, [*cmd, "--seed", "4004"])
            assert second_at_lock.wait(10)
            assert not second_done.wait(0.2)
        finally:
            resume_first.set()
        assert writer_a.result(10) == 0
        assert writer_b.result(10) == 0

    archive = target / "m5_pro_phase5_acceptance.json"
    markdown = archive.with_suffix(".md")
    assert json.loads(archive.read_text(encoding="utf-8"))["protocol"]["seed"] == 4004
    assert "4004.0" in markdown.read_text(encoding="utf-8")
    assert "3003.0" not in markdown.read_text(encoding="utf-8")
