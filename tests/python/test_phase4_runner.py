"""Unit and live integration tests for run_phase4."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import run_phase4 as p4
from metal_ozaki.metal import metal_has_phase4_blas

pytestmark = pytest.mark.archive


def _solver_is_live() -> bool:
    try:
        from metal_ozaki import solver as ozaki_solver

        return bool(ozaki_solver.solver_available())
    except ImportError:
        return False


requires_phase4_metal = pytest.mark.skipif(
    not metal_has_phase4_blas(),
    reason="Phase 4 Metal BLAS unavailable in this environment",
)
requires_phase4_solver = pytest.mark.skipif(
    not (metal_has_phase4_blas() and _solver_is_live()),
    reason="Phase 4 solver not yet available in libmetal_ozaki.dylib / metal_ozaki.solver",
)


# ---------------------------------------------------------------------------
# 1. CLI parsing, ABBA ordering, page alignment, and python -O hygiene
# ---------------------------------------------------------------------------


def test_parse_args_defaults_and_quick_mode():
    full = p4.parse_args([])
    assert full.quick is False
    assert full.sections == ["coeff", "layout", "breakeven", "solver"]
    assert full.batches == 2
    assert full.samples == 3
    assert full.warmups == 1
    assert full.breakeven_per_batch_warmups is True
    assert full.omit_openblas is False
    assert full.seed == 523610
    assert full.out_dir == Path("results")
    assert full.build_dir == Path("build")
    assert full.no_write is False

    quick = p4.parse_args(["--quick", "--sections", "coeff, layout , coeff", "--no-write"])
    assert quick.quick is True
    assert quick.sections == ["coeff", "layout"]
    assert quick.batches == 1
    assert quick.samples == 2
    assert quick.warmups == 1
    assert quick.breakeven_per_batch_warmups is True
    assert quick.no_write is True

    custom = p4.parse_args(
        ["--quick", "--batches", "4", "--samples", "5", "--warmups", "0", "--seed", "77", "--sections", "solver"]
    )
    assert custom.batches == 4
    assert custom.samples == 5
    assert custom.warmups == 0
    assert custom.seed == 77
    assert custom.sections == ["solver"]

    opt_out = p4.parse_args(["--sections", "breakeven", "--no-per-batch-warmups"])
    assert opt_out.breakeven_per_batch_warmups is False
    for flag in ("--per-batch-warmups", "--breakeven-per-batch-warmups"):
        assert p4.parse_args(["--no-per-batch-warmups", flag]).breakeven_per_batch_warmups is True


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--sections", ""],
        ["--sections", "coeff,bogus"],
        ["--batches", "0"],
        ["--samples", "0"],
        ["--warmups", "-1"],
        ["--seed", "-5"],
    ],
)
def test_parse_args_rejects_invalid_values(bad_argv):
    with pytest.raises(SystemExit) as exc_info:
        p4.parse_args(bad_argv)
    assert exc_info.value.code != 0


def test_abba_ordering_helper():
    items = ["a", "b", "c", "d"]
    assert p4.abba_order(items, 0) == ["a", "b", "c", "d"]
    assert p4.abba_order(items, 1) == ["d", "c", "b", "a"]
    assert p4.abba_order(items, 2) == ["a", "b", "c", "d"]
    assert p4.abba_order(items, 3) == ["d", "c", "b", "a"]

    sched = p4.abba_schedule(items, 2)
    assert sched == [(0, ["a", "b", "c", "d"]), (1, ["d", "c", "b", "a"])]

    # Single batch (quick mode) runs forward once.
    assert p4.abba_schedule(items, 1) == [(0, ["a", "b", "c", "d"])]

    with pytest.raises(ValueError):
        p4.abba_order(items, -1)
    with pytest.raises(TypeError):
        p4.abba_order(items, True)
    with pytest.raises(ValueError):
        p4.abba_schedule(items, 0)
    with pytest.raises(TypeError):
        p4.abba_schedule(items, False)


def test_page_aligned_allocation_and_chip_slug():
    ps = p4._page_size()
    for order in ("C", "F"):
        arr = p4.alloc_page_aligned((128, 128), dtype=np.float64, order=order)
        assert arr.shape == (128, 128)
        assert arr.dtype == np.float64
        assert arr.ctypes.data % ps == 0
        assert arr.nbytes % ps == 0
        if order == "C":
            assert arr.flags.c_contiguous
        else:
            assert arr.flags.f_contiguous

    assert p4.chip_slug({"cpu_brand": "Apple M2"}) == "m2"
    assert p4.chip_slug({"cpu_brand": "Apple M5 Pro"}) == "m5_pro"
    assert p4.chip_slug({"metal": {"name": "Apple M5 Max"}}) == "m5_max"
    assert p4.chip_slug({}) == "host"


def test_run_phase4_has_no_runtime_asserts():
    src = Path(p4.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_nodes == [], f"Found runtime assert(s) in run_phase4.py: lines {[n.lineno for n in assert_nodes]}"


# ---------------------------------------------------------------------------
# 2. Gate classification (Apple8 vs Apple10) & Markdown/JSON schema generation
# ---------------------------------------------------------------------------


def _mock_result(
    *,
    apple10: bool,
    cpu_brand: str,
    shape_coeff: list[int] | None = None,
    tflops: float = 0.17,
    overhead_pct: float = 13.8,
    crossover_accel: int | str = "none_on_device",
    crossover_neon: int | str = "none_on_device",
    quant_mismatches: int = 0,
    layouts_exact: bool = True,
    swizzle_match: bool = True,
    solver_measured: bool = True,
    solver_hpl_err: float = 0.85,
    solver_info: int = 0,
) -> dict:
    shape_c = shape_coeff or [4096, 4096, 4096]
    is_quick = shape_c != [4096, 4096, 4096]
    n_samples = 2 if is_quick else 6
    tile_m, tile_n, tile_nsg = (64, 64, 2) if apple10 else (32, 32, 1)
    eff_kb = 65536 if apple10 else 1024
    kb_cnt = 1 if shape_c[2] <= eff_kb else (shape_c[2] + eff_kb - 1) // eff_kb
    eff_sw = 2 if apple10 else 0
    pso_var = "aligned" if shape_c[2] <= eff_kb else "general"
    prod_pso = f"mpp_int8_gemm_mod_u8_{'aligned_' if pso_var == 'aligned' else ''}guarded"
    raw_pso = f"mpp_int8_gemm_raw_block{'_aligned' if pso_var == 'aligned' else ''}"
    mod_pso = f"mpp_int8_gemm_mod_u8{'_aligned' if pso_var == 'aligned' else ''}"

    def _ms_samples(val: float, key: str = "native_ms", **metadata) -> list[dict]:
        return [{"batch": i // 3, key: val, "python_ms": val + 0.1, **metadata} for i in range(n_samples)]

    metal_dispatch = {"backend_name": "metal", "precision_name": "emulated_int8", "actual_s": 14}
    neon_dispatch = {"backend_name": "cpu_neon", "precision_name": "native_fp64"}
    accel_dispatch = {"backend_name": "accelerate", "precision_name": "native_fp64"}

    def _solver_row(name: str, kind: str, n: int, nb: int) -> dict:
        s_rows = [
            {
                "batch": i // 3,
                "total_ms": 18.5 if kind == "lu" else 10.1,
                "python_ms": 19.0 if kind == "lu" else 10.5,
                "info": solver_info,
                "rel_res_inf": 1.2e-15 if kind == "lu" else 8.4e-16,
                "rel_res_inf_nonfinite": False,
                "rel_res_2": 1.0e-15 if kind == "lu" else 7.0e-16,
                "rel_res_2_nonfinite": False,
                "hpl_backward_err": solver_hpl_err,
                "hpl_backward_err_nonfinite": False,
                "factor_res": 2.1e-16 if kind == "lu" else 1.4e-16,
                "factor_res_nonfinite": False,
            }
            for i in range(n_samples)
        ]
        return {
            "name": name,
            "kind": kind,
            "N": n,
            "nb": nb,
            "status": "measured",
            "info": solver_info,
            "all_samples_info_zero": solver_info == 0,
            "total_ms": 18.5 if kind == "lu" else 10.1,
            "gflops": 38.7 if kind == "lu" else 35.4,
            "cpu_panel_ms": 4.2 if kind == "lu" else 2.1,
            "gpu_trailing_ms": 13.8 if kind == "lu" else 5.9,
            "cpu_diag_syrk_ms": 0.0 if kind == "lu" else 1.8,
            "lookahead_overlap_ms": 2.9 if kind == "lu" else 0.0,
            "nocopy_active": True,
            "rel_res_inf": 1.2e-15 if kind == "lu" else 8.4e-16,
            "rel_res_inf_nonfinite": False,
            "rel_res_2": 1.0e-15 if kind == "lu" else 7.0e-16,
            "rel_res_2_nonfinite": False,
            "hpl_backward_err": solver_hpl_err,
            "hpl_backward_err_nonfinite": False,
            "factor_res": 2.1e-16 if kind == "lu" else 1.4e-16,
            "factor_res_nonfinite": False,
            "has_nonfinite_metrics": False,
            "samples": s_rows,
        }

    solver_sizes = [512] if is_quick else [1024, 2048]
    solver_nbs = [64, 128] if is_quick else [64, 128, 256, 512]

    def _full_solver_rows(kind: str, n: int) -> list[dict]:
        rows: list[dict] = []
        for nm in p4._expected_solver_config_names(kind, n, solver_nbs):
            nb_val = 128
            for cand in solver_nbs:
                if nm.endswith(f"_nb{cand}"):
                    nb_val = cand
                    break
            rows.append(_solver_row(nm, kind, n, nb_val))
        return rows

    solver_section = (
        {
            "status": "measured",
            "s": 16,
            "sizes": solver_sizes,
            "nb_values": solver_nbs,
            "lu": {str(n): _full_solver_rows("lu", n) for n in solver_sizes},
            "cholesky": {str(n): _full_solver_rows("cholesky", n) for n in solver_sizes},
        }
        if solver_measured
        else {"status": "unavailable", "reason": "mocked unavailable"}
    )

    brk_sizes = [128, 256, 512, 1024] if is_quick else [128, 256, 512, 1024, 2048, 4096]
    brk_rows = []
    for n in brk_sizes:
        mtl_ms = float(n) * 0.01
        if isinstance(crossover_accel, int) and not isinstance(crossover_accel, bool) and n >= crossover_accel:
            acc_ms = mtl_ms * 1.5
        else:
            acc_ms = mtl_ms * 0.5
        if isinstance(crossover_neon, int) and not isinstance(crossover_neon, bool) and n >= crossover_neon:
            neon_ms = mtl_ms * 1.5
        else:
            neon_ms = mtl_ms * 0.5
        brk_rows.append(
            {
                "n": n,
                "backends": {
                    "metal": {
                        "status": "measured",
                        "median_ms": mtl_ms,
                        "gflops": 153.0,
                        **metal_dispatch,
                        "samples": _ms_samples(mtl_ms, **metal_dispatch),
                    },
                    "cpu_neon": {
                        "status": "measured",
                        "median_ms": neon_ms,
                        "gflops": 107.0,
                        **neon_dispatch,
                        "samples": _ms_samples(neon_ms, **neon_dispatch),
                    },
                    "accelerate": {
                        "status": "measured",
                        "median_ms": acc_ms,
                        "gflops": 715.0,
                        **accel_dispatch,
                        "samples": _ms_samples(acc_ms, **accel_dispatch),
                    },
                },
                "speedup_metal_vs_cpu_neon": neon_ms / mtl_ms,
                "speedup_metal_vs_accelerate": acc_ms / mtl_ms,
            }
        )

    prod_geo = {
        "effective_k_block": eff_kb,
        "k_block_count": kb_cnt,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_simdgroups": tile_nsg,
        "panel_rows": shape_c[0],
        "tile_swizzle_log2": eff_sw,
        "pso_name": prod_pso,
        "pso_variant": pso_var,
        "guarded": True,
        "pso_consistent": True,
        "output_type": "f64",
        "timing_domain": "native_total_ms",
    }
    raw_geo = {
        "effective_k_block": eff_kb,
        "k_block_count": kb_cnt,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_simdgroups": tile_nsg,
        "panel_rows": shape_c[0],
        "tile_swizzle_log2": eff_sw,
        "pso_name": raw_pso,
        "pso_variant": pso_var,
        "guarded": False,
        "pso_consistent": True,
        "output_type": "i32",
        "timing_domain": "gemm_gpu_ms",
    }
    mod_geo = {
        **raw_geo,
        "pso_name": mod_pso,
        "output_type": "u8",
    }

    flops_c = 2.0 * float(shape_c[0]) * float(shape_c[1]) * float(shape_c[2])
    if isinstance(tflops, (int, float)) and not isinstance(tflops, bool) and math.isfinite(float(tflops)) and float(tflops) > 0:
        a1_med_ms = flops_c / (float(tflops) * 1e9)
    else:
        a1_med_ms = 816.0
    if isinstance(overhead_pct, (int, float)) and not isinstance(overhead_pct, bool) and math.isfinite(float(overhead_pct)) and (1.0 + float(overhead_pct) / 100.0) > 0:
        raw_med_ms = a1_med_ms / (1.0 + float(overhead_pct) / 100.0)
    else:
        raw_med_ms = 717.0

    coeff_cases = []
    for c in p4.COEFF_CASES:
        coeff_cases.append(
            {
                "name": c.name,
                "alpha": float(c.alpha),
                "beta": float(c.beta),
                "median_ms": a1_med_ms,
                "p10_ms": a1_med_ms * 0.99,
                "p90_ms": a1_med_ms * 1.01,
                "tflops": tflops,
                "overhead_vs_raw_pct": overhead_pct,
                "delta_vs_alpha1_pct": 0.0,
                "packed_a": False,
                "packed_b": False,
                "packed_c": False,
                **metal_dispatch,
                "effective_k_block": eff_kb,
                "k_block_count": kb_cnt,
                "tile_m": tile_m,
                "tile_n": tile_n,
                "tile_simdgroups": tile_nsg,
                "panel_rows": shape_c[0],
                "tile_swizzle_log2": eff_sw,
                "gemm_pso": prod_pso,
                "gemm_pso_variant": pso_var,
                "gemm_guarded": True,
                "pso_consistent": True,
                "timing_domain": "native_total_ms",
                "samples": _ms_samples(a1_med_ms, gemm_pso=prod_pso, **metal_dispatch),
            }
        )

    fraction_audits = [
        {
            "s": s_a,
            "case": cname,
            "alpha": a_v,
            "beta": b_v,
            "point_count": 64,
            "status": "passed" if quant_mismatches == 0 else "failed",
            "quantized_bit_exact": quant_mismatches == 0,
            "quantized_mismatch_count": quant_mismatches if (s_a == 14 and cname == "alpha_0p1_beta_0") else 0,
            "quantized_max_ulp": (0 if quant_mismatches == 0 else 1),
            "range_violations": 0,
            "unquantized_correctly_rounded": 60,
            "unquantized_max_ulp": 2,
            "err_elem": 1.2e-16,
        }
        for s_a in p4.COEFF_AUDIT_S_VALUES
        for cname, a_v, b_v in p4.COEFF_AUDIT_CASES
    ]

    layout_rows = [
        {
            "key": f"{on}_{tn}",
            "order": on,
            "trans": tn,
            "median_ms": 100.0,
            "p10_ms": 99.0,
            "p90_ms": 101.0,
            "tflops": 0.17,
            "delta_vs_row_nn_pct": 0.0,
            "packed_a": False,
            "packed_b": False,
            "packed_c": False,
            "c_sha256": "deadbeef" * 8,
            "canonical_bits_match": layouts_exact,
            "samples": _ms_samples(100.0),
        }
        for on, _ in p4.LAYOUT_ORDERS
        for tn, _, _ in p4.LAYOUT_TRANS
    ]
    swizzle_cases = [
        {
            "swizzle_log2": sw,
            "median_ms": 100.0 - sw,
            "p10_ms": 99.0 - sw,
            "p90_ms": 101.0 - sw,
            "tflops": 0.17,
            "speedup_vs_swizzle0": 1.0,
            "delta_vs_swizzle0_pct": 0.0,
            "c_sha256": ("deadbeef" if (sw == 0 or swizzle_match) else "cafebabe") * 8,
            "digest_matches_swizzle0": True if sw == 0 else swizzle_match,
            "samples": _ms_samples(100.0 - sw),
        }
        for sw in p4.SWIZZLE_LOG2_VALUES
    ]

    return {
        "schema_version": 1,
        "phase": "phase4",
        "platform": "m5_pro" if apple10 else "m2",
        "is_apple10": apple10,
        "source": {
            "git_sha": "9715800000000000000000000000000000000000",
            "git_short_sha": "phase4-fixture-snapshot",
            "metal_library_sha256": "a" * 64,
        },
        "fingerprint": {
            "cpu_brand": cpu_brand,
            "ncpu": 14 if apple10 else 8,
            "mem_bytes": (48 if apple10 else 24) * 2**30,
            "macos_version": "27.3",
            "macos_build": "26C5047e",
            "sdk_version": "27.2",
            "clang_version": "Apple LLVM 21.0.0",
            "metal": {
                "available": True,
                "name": cpu_brand,
                "gpu_core_count": 20 if apple10 else 10,
                "apple8": 1,
                "apple9": 1 if apple10 else 0,
                "apple10": 1 if apple10 else 0,
                "metal4": 1 if apple10 else 0,
                "power_source": "AC Power",
                "low_power_mode": False,
                "thermal_state": "nominal",
                "active_tile": [128, 64, 4] if apple10 else [32, 32, 1],
                "max_safe_k_block": 65536 if apple10 else 1024,
            },
            "end_power_thermal": {
                "power_source": "AC Power",
                "low_power_mode": False,
                "thermal_state": "nominal",
            },
        },
        "protocol": {
            "quick": is_quick,
            "sections": ["coeff", "layout", "breakeven", "solver"],
            "seed": 523610,
            "batches": 1 if is_quick else 2,
            "samples": 2 if is_quick else 3,
            "warmups": 1,
            "order_protocol": "ABBA",
            "timed_sample_dispatch": True,
        },
        "sections": {
            "coeff": {
                "status": "measured",
                "shape": shape_c,
                "s": 14,
                "scale_mode": "FAST",
                "crt_mode": "LIMB16",
                "baselines": {
                    "raw_gpu_ms": raw_med_ms,
                    "raw_denominator": "gemm_gpu_ms",
                    "numerator_timing_domain": "native_total_ms",
                    "denominator_timing_domain": "gemm_gpu_ms",
                    "mod_u8_gpu_ms": raw_med_ms * 1.01,
                    "mod_u8_efficiency_vs_raw_pct": 99.0,
                    "geometry_matched": True,
                    "production_pso": prod_pso,
                    "production_pso_variant": pso_var,
                    "raw_pso": raw_pso,
                    "raw_pso_variant": pso_var,
                    "mod_u8_pso": mod_pso,
                    "mod_u8_pso_variant": pso_var,
                    "production_geometry": prod_geo,
                    "raw_geometry": raw_geo,
                    "mod_u8_geometry": mod_geo,
                    "detail": {
                        "runs": {
                            "raw": {
                                "metadata": raw_geo,
                                "median_gpu_ms": raw_med_ms,
                                "samples": _ms_samples(raw_med_ms, key="gemm_gpu_ms", pso_name=raw_pso),
                            },
                            "mod_u8": {
                                "metadata": mod_geo,
                                "median_gpu_ms": raw_med_ms * 1.01,
                                "samples": _ms_samples(raw_med_ms * 1.01, key="gemm_gpu_ms", pso_name=mod_pso),
                            },
                        }
                    },
                },
                "cases": coeff_cases,
                "fraction_audits": fraction_audits,
            },
            "layout": {
                "status": "measured",
                "shape": [512, 512, 512] if is_quick else [2048, 2048, 2048],
                "s": 14,
                "canonical_sha256": "deadbeef" * 8,
                "canonical_rel_err_vs_fp64": 3.5e-16,
                "canonical_accurate": True,
                "all_layouts_bit_exact": layouts_exact,
                "layouts": layout_rows,
                "swizzle": {
                    "shape": [512, 512, 512] if is_quick else [2048, 2048, 2048],
                    "baseline_sha256": "deadbeef" * 8,
                    "all_digests_match": swizzle_match,
                    "cases": swizzle_cases,
                },
            },
            "breakeven": {
                "status": "measured",
                "s": 14,
                "sizes": brk_sizes,
                "rows": brk_rows,
                "crossover_vs_cpu_neon": crossover_neon,
                "crossover_vs_accelerate": crossover_accel,
                "crossover_vs_openblas": None,
                "empirical_crossover_n": crossover_accel,
            },
            "solver": solver_section,
        },
    }


def test_gate_classification_apple8_diagnostic_vs_apple10_gate():
    # Apple8 (M2): perf gates are diagnostic (never fail overall), numerical gates are hard gates.
    m2_res = _mock_result(
        apple10=False,
        cpu_brand="Apple M2",
        tflops=0.168,
        overhead_pct=13.8,
        crossover_accel="none_on_device",
    )
    m2_gates = p4.classify_gates(m2_res)
    assert m2_gates["is_apple10"] is False
    assert m2_gates["overall_passed"] is True
    assert m2_gates["any_gate_failed"] is False
    checks = m2_gates["checks"]
    for num_key in ("numerics_coeff_fraction", "numerics_layout_swizzle", "numerics_solver_backward_err"):
        assert checks[num_key]["classification"] == "gate"
        assert checks[num_key]["status"] == "passed"
    for perf_key in ("perf_tflops_4096_s14", "perf_overhead_vs_raw_pct", "perf_breakeven_n"):
        assert checks[perf_key]["classification"] == "diagnostic"
        assert checks[perf_key]["status"] == "diagnostic"
    assert checks["perf_tflops_4096_s14"]["meets_target"] is False
    assert checks["perf_overhead_vs_raw_pct"]["meets_target"] is True
    assert checks["perf_breakeven_n"]["meets_target"] is False

    # Apple8 (M2) with numerical failure MUST fail overall!
    m2_bad = _mock_result(apple10=False, cpu_brand="Apple M2", swizzle_match=False, solver_hpl_err=99.0)
    m2_bad_gates = p4.classify_gates(m2_bad)
    assert m2_bad_gates["overall_passed"] is False
    assert m2_bad_gates["any_gate_failed"] is True
    assert m2_bad_gates["checks"]["numerics_layout_swizzle"]["status"] == "failed"
    assert m2_bad_gates["checks"]["numerics_solver_backward_err"]["status"] == "failed"

    # Apple10 (M5 Pro) meeting all targets: all 6 checks are "gate" and "passed".
    m5_pass = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=3.15,
        overhead_pct=11.4,
        crossover_accel=1024,
        crossover_neon=512,
    )
    m5_pass_gates = p4.classify_gates(m5_pass)
    assert m5_pass_gates["is_apple10"] is True
    assert m5_pass_gates["overall_passed"] is True
    for g in m5_pass_gates["checks"].values():
        assert g["classification"] == "gate"
        assert g["status"] == "passed"

    # Apple10 (M5 Pro) missing perf targets: all 3 perf gates are "gate" and "failed".
    m5_fail = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=2.10,
        overhead_pct=17.5,
        crossover_accel=2048,
    )
    m5_fail_gates = p4.classify_gates(m5_fail)
    assert m5_fail_gates["overall_passed"] is False
    assert m5_fail_gates["any_gate_failed"] is True
    for perf_key in ("perf_tflops_4096_s14", "perf_overhead_vs_raw_pct", "perf_breakeven_n"):
        assert m5_fail_gates["checks"][perf_key]["classification"] == "gate"
        assert m5_fail_gates["checks"][perf_key]["status"] == "failed"

    # Apple10 (M5 Pro) in --quick mode: perf checks keep classification="gate" but status="diagnostic".
    m5_quick = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        shape_coeff=[1024, 1024, 1024],
        tflops=1.1,
        overhead_pct=25.0,
        crossover_accel="none_on_device",
    )
    m5_quick_gates = p4.classify_gates(m5_quick)
    assert m5_quick_gates["overall_passed"] is True
    for perf_key in ("perf_tflops_4096_s14", "perf_overhead_vs_raw_pct", "perf_breakeven_n"):
        assert m5_quick_gates["checks"][perf_key]["classification"] == "gate"
        assert m5_quick_gates["checks"][perf_key]["status"] == "diagnostic"


def test_find_crossover_sustained_vs_transient_blip():
    rows_blip = [
        {"n": 128, "backends": {"metal": {"median_ms": 0.7}, "cpu_neon": {"median_ms": 0.2}}},
        {"n": 256, "backends": {"metal": {"median_ms": 1.1}, "cpu_neon": {"median_ms": 1.7}}},  # transient blip
        {"n": 512, "backends": {"metal": {"median_ms": 5.8}, "cpu_neon": {"median_ms": 4.4}}},  # CPU wins again
        {"n": 1024, "backends": {"metal": {"median_ms": 18.0}, "cpu_neon": {"median_ms": 44.0}}},
    ]
    assert p4._find_crossover(rows_blip, "cpu_neon") == 1024

    rows_cpu_wins = [
        {"n": 128, "backends": {"metal": {"median_ms": 0.7}, "accelerate": {"median_ms": 0.06}}},
        {"n": 1024, "backends": {"metal": {"median_ms": 18.0}, "accelerate": {"median_ms": 3.5}}},
        {"n": 4096, "backends": {"metal": {"median_ms": 816.0}, "accelerate": {"median_ms": 720.0}}},
    ]
    assert p4._find_crossover(rows_cpu_wins, "accelerate") == "none_on_device"


def test_run_section_solver_mocked_sweep_and_nonzero_info(monkeypatch):
    class _FakeCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    class _FakeSolverMod:
        def __init__(self, fail_name: str | None = None):
            self.fail_name = fail_name
            self.calls: list[tuple[str, dict]] = []

        def solver_available(self):
            return True

        def make_lu_matrix(self, n, kind="hpl", seed=0):
            return np.eye(n, dtype=np.float64)

        def make_spd_matrix(self, n, seed=0):
            return np.eye(n, dtype=np.float64)

        def hybrid_lu_solve(self, ctx, A, b, **kwargs):
            self.calls.append(("lu", kwargs))
            info = 7 if (self.fail_name == "lu" and kwargs.get("lookahead")) else 0
            return {
                "x": b.copy() if info == 0 else None,
                "lu": A.copy(),
                "ipiv": np.arange(A.shape[0], dtype=np.int32),
                "info": info,
                "profile": {
                    "total_ms": 12.0 if kwargs.get("lookahead") else 15.0,
                    "cpu_panel_ms": 3.0,
                    "cpu_swap_ms": 0.5,
                    "cpu_trsm_ms": 1.0,
                    "gpu_trailing_ms": 7.5,
                    "cpu_diag_syrk_ms": 0.0,
                    "lookahead_overlap_ms": 2.0 if kwargs.get("lookahead") else 0.0,
                    "trailing_gpu_calls": 4,
                    "trailing_cpu_calls": 1,
                    "effective_nb": kwargs["nb"],
                    "actual_panel_backend": 2,
                    "actual_trailing_backend": 1,
                    "nocopy_active": 1,
                },
                "metrics": None if info != 0 else {
                    "rel_res_inf": 1.0e-15,
                    "rel_res_2": 8.0e-16,
                    "hpl_backward_err": 0.42,
                    "factor_res": 1.1e-16,
                },
            }

        def hybrid_cholesky_solve(self, ctx, A, b, **kwargs):
            self.calls.append(("cholesky", kwargs))
            is_syrk = kwargs.get("chol_mode") == "blocked_syrk"
            return {
                "x": b.copy(),
                "L": A.copy(),
                "info": 0,
                "profile": {
                    "total_ms": 8.0 if is_syrk else 12.0,
                    "cpu_panel_ms": 1.5,
                    "cpu_swap_ms": 0.0,
                    "cpu_trsm_ms": 0.8,
                    "gpu_trailing_ms": 4.2 if is_syrk else 9.5,
                    "cpu_diag_syrk_ms": 1.5 if is_syrk else 0.0,
                    "lookahead_overlap_ms": 0.0,
                    "trailing_gpu_calls": 6,
                    "trailing_cpu_calls": 2,
                    "effective_nb": kwargs["nb"],
                    "actual_panel_backend": 2,
                    "actual_trailing_backend": 1,
                    "nocopy_active": 1,
                },
                "metrics": {
                    "rel_res_inf": 6.0e-16,
                    "rel_res_2": 5.0e-16,
                    "hpl_backward_err": 0.31,
                    "factor_res": 9.0e-17,
                },
            }

    fake_ok = _FakeSolverMod()
    monkeypatch.setattr(p4, "MetalContext", _FakeCtx)
    monkeypatch.setattr(p4, "_import_solver_module", lambda: fake_ok)
    def unexpected_openblas_probe():
        pytest.fail("OpenBLAS LAPACK was probed despite --omit-openblas")

    monkeypatch.setattr(p4, "_openblas_lapack_available", unexpected_openblas_probe)
    sec = p4.run_section_solver(quick=True, seed=42, batches=1, samples=2, warmups=1, omit_openblas=True)
    assert sec["status"] == "measured"
    assert sec["sizes"] == [512]
    assert sec["nb_values"] == [64, 128]
    assert sec["openblas_lapack_available"] is False
    assert sec["summary"]["all_info_zero"] is True
    assert sec["summary"]["total_configs"] == 16  # (2*3 + 2) LU + (2*3 + 2) Cholesky
    assert sec["summary"]["comparisons"]["512"]["64"]["lu_lookahead_vs_serial_speedup"] == pytest.approx(1.25)
    assert sec["summary"]["comparisons"]["512"]["64"]["chol_blocked_syrk_vs_full_gemm_speedup"] == pytest.approx(1.5)

    gates_ok = p4.classify_gates({"fingerprint": {"metal": {"apple10": 0}}, "sections": {"solver": sec}})
    assert gates_ok["checks"]["numerics_solver_backward_err"]["status"] == "passed"

    # When OpenBLAS LAPACK is available, OpenBLAS panel/native configs are added cleanly and pass classify_gates.
    monkeypatch.setattr(p4, "_openblas_lapack_available", lambda: True)
    sec_ob = p4.run_section_solver(quick=True, seed=42, batches=1, samples=1, warmups=0)
    assert sec_ob["openblas_lapack_available"] is True
    assert sec_ob["summary"]["total_configs"] == 22  # (2*4 + 3) LU + (2*4 + 3) Cholesky
    lu_names_ob = {r["name"] for r in sec_ob["lu"]["512"]}
    chol_names_ob = {r["name"] for r in sec_ob["cholesky"]["512"]}
    assert {"lu_lookahead_openblas_nb64", "lu_lookahead_openblas_nb128", "lu_native_openblas"}.issubset(lu_names_ob)
    assert {
        "chol_blocked_syrk_openblas_nb64",
        "chol_blocked_syrk_openblas_nb128",
        "chol_native_openblas",
    }.issubset(chol_names_ob)
    gates_ob = p4.classify_gates({"fingerprint": {"metal": {"apple10": 0}}, "sections": {"solver": sec_ob}})
    assert gates_ob["checks"]["numerics_solver_backward_err"]["status"] == "passed"
    monkeypatch.setattr(p4, "_openblas_lapack_available", lambda: False)

    # Non-zero info must NOT crash and must fail the numerical solver gate cleanly.
    fake_bad = _FakeSolverMod(fail_name="lu")
    monkeypatch.setattr(p4, "_import_solver_module", lambda: fake_bad)
    sec_bad = p4.run_section_solver(quick=True, seed=42, batches=1, samples=1, warmups=0)
    assert sec_bad["summary"]["all_info_zero"] is False
    gates_bad = p4.classify_gates({"fingerprint": {"metal": {"apple10": 0}}, "sections": {"solver": sec_bad}})
    assert gates_bad["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert gates_bad["any_gate_failed"] is True


def test_markdown_and_json_schema_rendering():
    res = _mock_result(apple10=False, cpu_brand="Apple M2", solver_measured=True)
    res["gates"] = p4.classify_gates(res)
    payload = json.dumps(p4._sanitize_json(res), indent=2, allow_nan=False)
    decoded = json.loads(payload)
    assert decoded["schema_version"] == 1
    assert decoded["phase"] == "phase4"
    assert set(decoded["sections"]) == {"coeff", "layout", "breakeven", "solver"}

    md = p4.render_markdown(decoded)
    assert "# Metal-Ozaki-FP64 Phase 4 Acceptance Report — Apple M2" in md
    assert "## Gate Summary" in md
    assert "## Section 1 — M2 Daily Short-Suite & Coefficient Delta (`coeff`)" in md
    assert "## Section 2 — 4-Way Transpose & 2D Tile Swizzle A/B (`layout`)" in md
    assert "## Section 3 — CPU vs GPU Breakeven Sweep (`breakeven`)" in md
    assert "## Section 4 — Hybrid LU & Cholesky `n_b` Sweep (`solver`)" in md
    assert "`alpha_1_beta_0`" in md
    assert "`lu_lookahead_neon_nb128`" in md
    assert "`chol_blocked_syrk_neon_nb128`" in md

    # Also verify non-finite float sanitization produces strict JSON (no NaN/Inf).
    dirty = {"ok": 1.5, "nan": float("nan"), "inf": float("inf"), "np_bool": np.bool_(True)}
    clean_json = json.dumps(p4._sanitize_json(dirty), allow_nan=False)
    assert json.loads(clean_json) == {"ok": 1.5, "nan": None, "inf": None, "np_bool": True}


# ---------------------------------------------------------------------------
# 3. Live End-to-End Quick Runs on Metal Hardware
# ---------------------------------------------------------------------------


@requires_phase4_metal
def test_live_quick_coeff_layout_breakeven_end_to_end(tmp_path):
    # Place sentinel files simulating pre-existing Phase 3 artifacts to ensure zero modification.
    sentinel_a = tmp_path / "preexisting-phase3-sentinel.md"
    sentinel_b = tmp_path / "m2_phase3_acceptance.json"
    sentinel_a.write_text("DO NOT TOUCH A\n", encoding="utf-8")
    sentinel_b.write_text('{"sentinel": true}\n', encoding="utf-8")

    build_dir = Path(os.environ.get("OZAKI_BUILD_DIR", "build")).resolve()
    args = p4.parse_args(
        [
            "--quick",
            "--sections",
            "coeff,layout,breakeven",
            "--out-dir",
            str(tmp_path),
            "--build-dir",
            str(build_dir),
        ]
    )
    result, markdown, exit_code = p4.run_phase4(args)

    assert exit_code == 0
    slug = result["platform"]
    json_path = tmp_path / f"{slug}_phase4_acceptance_quick_partial_coeff_layout_breakeven.json"
    md_path = tmp_path / f"{slug}_phase4_acceptance_quick_partial_coeff_layout_breakeven.md"
    assert json_path.is_file()
    assert md_path.is_file()
    assert not (tmp_path / f"{slug}_phase4_acceptance.json").exists()
    assert not (tmp_path / f"{slug}_phase4_acceptance.md").exists()
    assert not (tmp_path / f"{slug}_phase4_acceptance_quick.json").exists()
    assert not (tmp_path / f"{slug}_phase4_acceptance_quick.md").exists()

    # Pre-existing sentinel files MUST be untouched.
    assert sentinel_a.read_text(encoding="utf-8") == "DO NOT TOUCH A\n"
    assert sentinel_b.read_text(encoding="utf-8") == '{"sentinel": true}\n'

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == p4.PHASE4_SCHEMA_VERSION
    assert loaded["protocol"]["quick"] is True
    assert loaded["protocol"]["batches"] == 1
    assert loaded["protocol"]["samples"] == 2
    assert loaded["protocol"]["breakeven_per_batch_warmups"] is True
    assert loaded["fingerprint"]["metal"]["available"] is True

    # Section 1 assertions: all 5 coeff cases, page-aligned NoCopy, 4 Fraction audits at s=14 & s=16 all 0 ULP!
    coeff = loaded["sections"]["coeff"]
    assert coeff["status"] == "measured"
    assert coeff["shape"] == [1024, 1024, 1024]
    assert coeff["baselines"]["raw_gpu_ms"] > 0
    assert coeff["baselines"]["mod_u8_gpu_ms"] > 0
    assert coeff["baselines"]["geometry_matched"] is True
    assert coeff["baselines"]["numerator_timing_domain"] == "native_total_ms"
    assert coeff["baselines"]["denominator_timing_domain"] == "gemm_gpu_ms"
    assert coeff["baselines"]["production_pso"].startswith("mpp_int8_gemm_mod_u8")
    assert coeff["baselines"]["raw_pso"].startswith("mpp_int8_gemm_raw_block")
    assert coeff["baselines"]["production_pso_variant"] == coeff["baselines"]["raw_pso_variant"]
    assert "Actual geometry & PSO:" in markdown
    assert len(coeff["cases"]) == 5
    for row in coeff["cases"]:
        assert row["median_ms"] > 0
        assert row["tflops"] > 0
        assert row["overhead_vs_raw_pct"] is not None
        assert row["delta_vs_alpha1_pct"] is not None
        assert row["packed_a"] is False
        assert row["packed_b"] is False
        assert row["packed_c"] is False
        assert row["backend_name"] == "metal"
        assert row["precision_name"] == "emulated_int8"
        assert row["tile_m"] > 0 and row["tile_n"] > 0 and row["tile_simdgroups"] > 0
        assert row["panel_rows"] > 0 and row["tile_swizzle_log2"] >= 0
        assert row["gemm_pso"].startswith("mpp_int8_gemm_mod_u8")
        assert row["timing_domain"] == "native_total_ms"
    assert len(coeff["fraction_audits"]) == 4
    assert {a["s"] for a in coeff["fraction_audits"]} == {14, 16}
    for aud in coeff["fraction_audits"]:
        assert aud["point_count"] == 64
        assert aud["status"] == "passed"
        assert aud["quantized_bit_exact"] is True
        assert aud["quantized_mismatch_count"] == 0
        assert aud["quantized_max_ulp"] == 0
        assert aud["range_violations"] == 0
        assert aud["err_elem"] is not None and aud["err_elem"] < 1e-12

    # Section 2 assertions: 8 layouts bit-exact + swizzle_log2 in {0, 2, 3} identical SHA256!
    layout = loaded["sections"]["layout"]
    assert layout["status"] == "measured"
    assert layout["shape"] == [512, 512, 512]
    assert layout["canonical_accurate"] is True
    assert layout["all_layouts_bit_exact"] is True
    assert len(layout["layouts"]) == 8
    for row in layout["layouts"]:
        assert row["canonical_bits_match"] is True
        assert row["c_sha256"] == layout["canonical_sha256"]
        assert row["packed_a"] is False
        assert row["packed_b"] is False
        assert row["packed_c"] is False
    sw = layout["swizzle"]
    assert sw["all_digests_match"] is True
    assert [c["swizzle_log2"] for c in sw["cases"]] == [0, 2, 3]
    for c in sw["cases"]:
        assert c["digest_matches_swizzle0"] is True
        assert c["c_sha256"] == layout["canonical_sha256"]

    # Section 3 assertions: breakeven sweep across [128, 256, 512, 1024]
    brk = loaded["sections"]["breakeven"]
    assert brk["status"] == "measured"
    assert brk["sizes"] == [128, 256, 512, 1024]
    assert len(brk["rows"]) == 4
    assert brk["protocol"]["warmups_per_batch_backend"] == 1
    assert len(brk["cold_rows"]) == sum(len(row["backends"]) for row in brk["rows"])
    for row in brk["rows"]:
        for be in ("metal", "cpu_neon", "accelerate"):
            assert row["backends"][be]["status"] == "measured"
            assert row["backends"][be]["median_ms"] > 0
            assert row["backends"][be]["gflops"] > 0
        assert row["speedup_metal_vs_cpu_neon"] > 0
        assert row["speedup_metal_vs_accelerate"] > 0
    assert brk["crossover_vs_accelerate"] in (128, 256, 512, 1024, "none_on_device")

    # Gates
    gates = loaded["gates"]["checks"]
    assert gates["numerics_coeff_fraction"]["status"] == "passed"
    assert gates["numerics_layout_swizzle"]["status"] == "passed"
    assert md_path.read_text(encoding="utf-8") == markdown


@requires_phase4_metal
def test_live_no_write_and_graceful_solver_section(tmp_path):
    build_dir = Path(os.environ.get("OZAKI_BUILD_DIR", "build")).resolve()
    args = p4.parse_args(
        [
            "--quick",
            "--sections",
            "solver",
            "--out-dir",
            str(tmp_path),
            "--build-dir",
            str(build_dir),
            "--no-write",
        ]
    )
    result, _, exit_code = p4.run_phase4(args)
    assert exit_code == 0
    assert list(tmp_path.iterdir()) == []
    solver_sec = result["sections"]["solver"]
    if _solver_is_live():
        assert solver_sec["status"] == "measured"
    else:
        assert solver_sec["status"] == "unavailable"


@requires_phase4_solver
def test_live_quick_solver_section_end_to_end(tmp_path):
    build_dir = Path(os.environ.get("OZAKI_BUILD_DIR", "build")).resolve()
    args = p4.parse_args(
        [
            "--quick",
            "--sections",
            "solver",
            "--out-dir",
            str(tmp_path),
            "--build-dir",
            str(build_dir),
        ]
    )
    result, _, exit_code = p4.run_phase4(args)
    assert exit_code == 0
    solver_sec = result["sections"]["solver"]
    assert solver_sec["status"] == "measured"
    assert solver_sec["sizes"] == [512]
    assert solver_sec["nb_values"] == [64, 128]
    assert solver_sec["summary"]["all_info_zero"] is True
    assert result["gates"]["checks"]["numerics_solver_backward_err"]["status"] == "passed"

    lu_rows = solver_sec["lu"]["512"]
    chol_rows = solver_sec["cholesky"]["512"]
    has_ob = bool(solver_sec.get("openblas_lapack_available", False))
    expected_per_kind = (2 * 4 + 3) if has_ob else (2 * 3 + 2)
    assert len(lu_rows) == expected_per_kind
    assert len(chol_rows) == expected_per_kind
    for row in (*lu_rows, *chol_rows):
        assert row["info"] == 0
        assert row["total_ms"] > 0
        assert row["gflops"] > 0
        assert row["hpl_backward_err"] is not None
        assert row["hpl_backward_err"] <= p4.SOLVER_HPL_BACKWARD_ERR_LIMIT
        assert isinstance(row["nocopy_active"], bool)
        if row["trailing_backend"] == "metal":
            assert row["nocopy_active"] is True


@pytest.mark.parametrize(
    ("per_batch", "omit_openblas"),
    [(True, False), (False, False), (True, True)],
    ids=["default", "legacy-opt-out", "omit-openblas"],
)
def test_breakeven_per_batch_warmups_and_idle_samples(monkeypatch, per_batch, omit_openblas):
    sizes = [2, 4]
    backends = ["metal", "cpu_neon", "accelerate"]
    if not omit_openblas:
        backends.append("openblas")
    calls = []
    elapsed_ns = 0
    cold_next = False

    class FakeContext:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def gemm(self, A, B, *, backend, return_info=False, **options):
            nonlocal cold_next, elapsed_ns
            n = A.shape[0]
            stage = "cold" if cold_next else ("sample" if return_info else "warm")
            calls.append((stage, n, backend))
            cold_next = False
            elapsed_ns += 3_000_000
            if not return_info:
                return options["C"]
            if stage == "cold" and backend == "openblas":
                if n == 2:
                    raise RuntimeError("cold OpenBLAS call failed")
                native_ms = math.nan
            elif stage == "cold":
                native_ms = 100.0 if backend == "metal" else 0.25
            elif backend == "metal":
                native_ms = {2: 2.0, 4: 1.0}[n]
            else:
                native_ms = {2: 1.0, 4: 2.0}[n]
            return options["C"], {
                "profile": {"native_total_ms": native_ms},
                "actual_backend": backends.index(backend) + 1,
                "backend_name": backend,
                "precision_name": "emulated_int8" if backend == "metal" else "native_fp64",
                "actual_s": int(options["s"]) if backend == "metal" else 0,
                "packed_a": False,
                "packed_b": False,
                "packed_c": False,
            }

    def fake_sleep(seconds):
        nonlocal cold_next, elapsed_ns
        assert not cold_next
        calls.append(("idle", seconds))
        cold_next = True
        elapsed_ns += round(seconds * 1e9)

    monkeypatch.delenv("OZAKI_OPENBLAS_DYLIB", raising=False)
    monkeypatch.setattr(p4, "MetalContext", FakeContext)
    monkeypatch.setattr(p4, "QUICK_BREAKEVEN_SIZES", sizes)
    def discover_openblas():
        if omit_openblas:
            pytest.fail("OpenBLAS was discovered despite --omit-openblas")
        return "/fake/libopenblas.dylib"

    monkeypatch.setattr(p4, "_discover_openblas_dylib", discover_openblas)
    monkeypatch.setattr(p4, "perf_counter_ns", lambda: elapsed_ns)
    monkeypatch.setattr(p4, "sleep", fake_sleep)

    kwargs = {} if per_batch else {"per_batch_warmups": False}
    result = p4.run_section_breakeven(
        quick=True, seed=11, batches=2, samples=2, warmups=2, omit_openblas=omit_openblas, **kwargs,
    )

    expected = []
    for n in sizes:
        if not per_batch:
            for backend in backends:
                expected.extend([("warm", n, backend)] * 2)
        for order in (backends, list(reversed(backends))):
            for backend in order:
                if per_batch:
                    expected.extend([("warm", n, backend)] * 2)
                expected.extend([("sample", n, backend)] * 2)
        if per_batch:
            for order in (backends, list(reversed(backends))):
                for backend in order:
                    expected.extend([("idle", 0.7), ("cold", n, backend)])
    assert calls == expected

    assert os.environ.get("OZAKI_OPENBLAS_DYLIB") is None
    assert result["crossover_vs_accelerate"] == 4
    assert result["crossover_vs_openblas"] == (None if omit_openblas else 4)
    for row in result["rows"]:
        for record in row["backends"].values():
            assert record["status"] == "measured"
            assert [sample["batch"] for sample in record["samples"]] == [0, 0, 1, 1]
            assert [sample["python_ms"] for sample in record["samples"]] == [3.0] * 4

    if per_batch:
        assert result["protocol"] == {
            "per_batch_warmups": True,
            "warmups_per_batch_backend": 2,
            "cold_idle_ms": 700,
            "cold_samples_per_batch_backend": 1,
            "cold_after_steady": True,
        }
        cold_rows = result["cold_rows"]
        assert len(cold_rows) == 2 * len(sizes) * len(backends)
        assert all(row["idle_ms"] == 700.0 for row in cold_rows)
        metal = [row for row in cold_rows if row["backend"] == "metal"]
        assert all(row["native_ms"] == 100.0 and row["python_ms"] == 3.0 for row in metal)
        unavailable = [row for row in cold_rows if row["status"] == "unavailable"]
        assert len(unavailable) == (0 if omit_openblas else 2)
        assert all(
            row["backend"] == "openblas" and row["reason"] == "cold OpenBLAS call failed"
            and row["native_ms"] is None and row["python_ms"] is None
            for row in unavailable
        )
        invalid_native = [r for r in cold_rows if r["n"] == 4 and r["backend"] == "openblas"]
        assert all(r["status"] == "measured" and r["native_ms"] is None for r in invalid_native)
    else:
        assert "protocol" not in result
        assert "cold_rows" not in result

    json.dumps(result, allow_nan=False)


def test_breakeven_archive_protocols_and_formal_gate():
    result = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.0, overhead_pct=10.0, crossover_accel=512,
    )
    official = p4.classify_gates(result)
    assert official["is_full_protocol"] is True
    assert official["checks"]["perf_breakeven_n"]["status"] == "passed"

    section = result["sections"]["breakeven"]
    section["protocol"] = {"per_batch_warmups": True, "warmups_per_batch_backend": 1}
    section["cold_rows"] = [{"n": 128, "backend": "accelerate", "native_ms": 0.0001}]
    experimental = p4.classify_gates(result)
    assert experimental["is_full_protocol"] is False
    check = experimental["checks"]["perf_breakeven_n"]
    assert check["classification"] == check["status"] == "diagnostic"
    assert check["measured_value"] == 512
    assert "requires the default protocol" in check["reason"]
    assert {
        key: value for key, value in experimental["checks"].items() if key != "perf_breakeven_n"
    } == {key: value for key, value in official["checks"].items() if key != "perf_breakeven_n"}

    result["schema_version"] = p4.PHASE4_SCHEMA_VERSION
    result["protocol"]["breakeven_per_batch_warmups"] = True
    steady = p4.classify_gates(result)
    assert steady == official
    del section["cold_rows"]
    assert p4.classify_gates(result) == steady

    result["protocol"]["breakeven_per_batch_warmups"] = False
    del section["protocol"]
    legacy = p4.classify_gates(result)
    assert legacy["is_full_protocol"] is False
    check = legacy["checks"]["perf_breakeven_n"]
    assert check["classification"] == check["status"] == "diagnostic"
    assert check["measured_value"] == 512
    assert "requires per-batch warmups" in check["reason"]


@pytest.mark.parametrize(
    ("run_flag", "section_protocol"),
    [
        (None, {"per_batch_warmups": True, "warmups_per_batch_backend": 1}),
        (1, {"per_batch_warmups": True, "warmups_per_batch_backend": 1}),
        (True, None),
        (True, {"per_batch_warmups": False, "warmups_per_batch_backend": 1}),
        (True, {"per_batch_warmups": True, "warmups_per_batch_backend": 2}),
        (True, {"per_batch_warmups": True, "warmups_per_batch_backend": True}),
    ],
)
def test_breakeven_v2_requires_consistent_measured_warmup_metadata(run_flag, section_protocol):
    result = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.0, overhead_pct=10.0, crossover_accel=512,
    )
    result["schema_version"] = p4.PHASE4_SCHEMA_VERSION
    if run_flag is not None:
        result["protocol"]["breakeven_per_batch_warmups"] = run_flag
    if section_protocol is not None:
        result["sections"]["breakeven"]["protocol"] = section_protocol

    gates = p4.classify_gates(result)
    assert gates["is_full_protocol"] is False
    assert gates["overall_passed"] is False
    check = gates["checks"]["perf_breakeven_n"]
    assert check["classification"] == "gate"
    assert check["status"] == "failed"
    assert "matching per-batch warmup flags and counts" in check["reason"]


def test_breakeven_cli_legacy_artifacts_are_separate(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))

    def fake_section(**kwargs):
        calls.append(kwargs)
        section = {"status": "measured", "rows": []}
        if kwargs["per_batch_warmups"]:
            section["protocol"] = {"per_batch_warmups": True, "warmups_per_batch_backend": kwargs["warmups"]}
        return section

    monkeypatch.setattr(p4, "metal_is_available", lambda: True)
    monkeypatch.setattr(p4, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p4, "MetalContext", nullcontext)
    monkeypatch.setattr(p4, "collect_fingerprint", lambda *a, **kw: ({"cpu_brand": "Apple M5 Pro"}, {}))
    monkeypatch.setattr(p4, "run_section_breakeven", fake_section)
    argv = ["--quick", "--sections", "breakeven", "--out-dir", str(tmp_path)]
    assert p4.main(argv) == 0
    assert p4.main([*argv, "--no-per-batch-warmups"]) == 0

    assert [call["per_batch_warmups"] for call in calls] == [True, False]
    steady_stem = "m5_pro_phase4_acceptance_quick_partial_breakeven"
    legacy_stem = "m5_pro_phase4_legacy_breakeven_quick_partial_breakeven"
    steady = json.loads((tmp_path / f"{steady_stem}.json").read_text())
    legacy = json.loads((tmp_path / f"{legacy_stem}.json").read_text())
    assert {path.stem for path in tmp_path.iterdir() if path.suffix in (".json", ".md")} == {
        steady_stem, legacy_stem,
    }
    assert steady["protocol"]["breakeven_per_batch_warmups"] is True
    assert steady["protocol"]["breakeven_cold_idle_ms"] == 700
    assert legacy["protocol"]["breakeven_per_batch_warmups"] is False
    assert "breakeven_cold_idle_ms" not in legacy["protocol"]
    assert "700 ms requested" in (tmp_path / f"{steady_stem}.md").read_text()
    assert "Legacy Breakeven" in (tmp_path / f"{legacy_stem}.md").read_text()


def test_warmups_zero_failure_handling_and_sticky_nonzero_info(monkeypatch):
    # 1) Breakeven with warmups=0 gracefully records unavailable backend instead of crashing.
    class _FakeBreakevenCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def gemm(self, A, B, *, backend="auto", return_info=False, **kwargs):
            if backend == "openblas":
                raise RuntimeError("openblas unavailable in timed loop")
            info = {
                "actual_backend": 1 if backend == "metal" else 2,
                "backend_name": backend,
                "precision_name": "emulated_int8" if backend == "metal" else "native_fp64",
                "actual_s": int(kwargs["s"]) if backend == "metal" else 0,
                "packed_a": False,
                "packed_b": False,
                "packed_c": False,
                "profile": {"native_total_ms": 1.5 if backend == "metal" else 1.0},
            }
            return (kwargs.get("C"), info) if return_info else kwargs.get("C")

    monkeypatch.setattr(p4, "MetalContext", _FakeBreakevenCtx)
    monkeypatch.setattr(p4, "_discover_openblas_dylib", lambda: "/fake/libopenblas.dylib")
    brk = p4.run_section_breakeven(
        quick=True, seed=11, batches=1, samples=2, warmups=0, per_batch_warmups=False,
    )
    assert brk["status"] == "measured"
    for row in brk["rows"]:
        assert row["backends"]["metal"]["status"] == "measured"
        assert row["backends"]["openblas"]["status"] == "unavailable"

    idle_calls = []
    monkeypatch.setattr(p4, "sleep", idle_calls.append)
    steady = p4.run_section_breakeven(quick=True, seed=11, batches=1, samples=2, warmups=0)
    assert [row["backends"]["metal"]["median_ms"] for row in steady["rows"]] == [
        row["backends"]["metal"]["median_ms"] for row in brk["rows"]
    ]
    unavailable = [row for row in steady["cold_rows"] if row["backend"] == "openblas"]
    assert len(unavailable) == len(steady["sizes"])
    assert all(row["status"] == "unavailable" and row["idle_ms"] is None for row in unavailable)
    assert idle_calls == [0.7] * (3 * len(steady["sizes"]))
    json.dumps(steady, allow_nan=False)

    # 2) Solver with warmups=0 catches timed exception AND sticks non-zero info across samples.
    class _FlakySolverMod:
        def __init__(self):
            self.lu_calls = 0

        def solver_available(self):
            return True

        def make_lu_matrix(self, n, kind="hpl", seed=0):
            return np.eye(n, dtype=np.float64)

        def make_spd_matrix(self, n, seed=0):
            return np.eye(n, dtype=np.float64)

        def hybrid_lu_solve(self, ctx, A, b, **kwargs):
            if kwargs["trailing_backend"] == "accelerate":
                raise RuntimeError("timed failure with warmups=0")
            self.lu_calls += 1
            # First sample of serial nb=64 returns info=3, second sample returns info=0 -> must stay 3!
            is_target = (not kwargs["lookahead"]) and kwargs["nb"] == 64 and kwargs["trailing_backend"] == "metal"
            info = 3 if (is_target and self.lu_calls == 1) else 0
            return {
                "x": b.copy() if info == 0 else None,
                "lu": A.copy(),
                "ipiv": np.arange(A.shape[0], dtype=np.int32),
                "info": info,
                "profile": {"total_ms": 5.0, "nocopy_active": 1 if kwargs["trailing_backend"] == "metal" else 0},
                "metrics": None if info != 0 else {"rel_res_inf": 1e-15, "rel_res_2": 1e-15, "hpl_backward_err": 0.5, "factor_res": 1e-16},
            }

        def hybrid_cholesky_solve(self, ctx, A, b, **kwargs):
            return {
                "x": b.copy(),
                "L": A.copy(),
                "info": 0,
                "profile": {"total_ms": 4.0, "nocopy_active": 1 if kwargs["trailing_backend"] == "metal" else 0},
                "metrics": {"rel_res_inf": 1e-15, "rel_res_2": 1e-15, "hpl_backward_err": 0.4, "factor_res": 1e-16},
            }

    monkeypatch.setattr(p4, "_import_solver_module", lambda: _FlakySolverMod())
    sol = p4.run_section_solver(quick=True, seed=11, batches=1, samples=2, warmups=0)
    lu_by_name = {r["name"]: r for r in sol["lu"]["512"]}
    assert lu_by_name["lu_native_accelerate"]["status"] == "error"
    assert lu_by_name["lu_serial_neon_nb64"]["info"] == 3
    assert sol["summary"]["all_info_zero"] is False


def test_classify_gates_rejects_direct_nan_and_bool_crossover():
    # Direct classify_gates call WITHOUT prior _sanitize_json must fail on NaN/Inf solver errors.
    res_nan_bwd = _mock_result(apple10=False, cpu_brand="Apple M2", solver_hpl_err=float("nan"))
    g_nan_bwd = p4.classify_gates(res_nan_bwd)
    assert g_nan_bwd["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g_nan_bwd["checks"]["numerics_solver_backward_err"]["measured_value"] is None
    assert g_nan_bwd["any_gate_failed"] is True

    res_nan_fres = _mock_result(apple10=False, cpu_brand="Apple M2", solver_hpl_err=0.5)
    res_nan_fres["sections"]["solver"]["lu"]["1024"][0]["factor_res"] = float("nan")
    g_nan_fres = p4.classify_gates(res_nan_fres)
    assert g_nan_fres["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g_nan_fres["any_gate_failed"] is True

    # NaN perf metrics and bool crossover on Apple10 full run MUST fail (never pass or hide as unavailable).
    res_nan_perf = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=float("nan"),
        overhead_pct=float("nan"),
        crossover_accel=True,  # type: ignore[arg-type]
    )
    g_nan_perf = p4.classify_gates(res_nan_perf)
    assert g_nan_perf["checks"]["perf_tflops_4096_s14"]["status"] == "failed"
    assert g_nan_perf["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_nan_perf["checks"]["perf_breakeven_n"]["status"] == "failed"
    assert g_nan_perf["overall_passed"] is False


def test_formal_acceptance_gates_reject_unmatched_missing_and_multisample_failures():
    from copy import deepcopy
    from types import SimpleNamespace

    # Baseline passing Apple10 full acceptance payload
    m5_ok = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=3.58,
        overhead_pct=10.0,
        crossover_accel=1024,
        crossover_neon=512,
    )
    ok_gates = p4.classify_gates(m5_ok)
    assert ok_gates["overall_passed"] is True
    assert ok_gates["is_full_protocol"] is True

    # (a) geometry_matched=False with 10% overhead MUST fail perf_overhead_vs_raw_pct and overall_passed!
    ce_geo = deepcopy(m5_ok)
    ce_geo["sections"]["coeff"]["baselines"]["geometry_matched"] = False
    g_geo = p4.classify_gates(ce_geo)
    assert g_geo["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_geo["checks"]["perf_overhead_vs_raw_pct"]["meets_target"] is False
    assert g_geo["overall_passed"] is False
    assert g_geo["any_gate_failed"] is True

    # Also fail when tile_swizzle_log2 or pso_variant mismatches even if geometry_matched=True is forged!
    ce_sw = deepcopy(m5_ok)
    ce_sw["sections"]["coeff"]["baselines"]["raw_geometry"]["tile_swizzle_log2"] = 0
    g_sw = p4.classify_gates(ce_sw)
    assert g_sw["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_sw["overall_passed"] is False

    ce_pso = deepcopy(m5_ok)
    ce_pso["sections"]["coeff"]["baselines"]["raw_pso_variant"] = "general"
    ce_pso["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_variant"] = "general"
    g_pso = p4.classify_gates(ce_pso)
    assert g_pso["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_pso["overall_passed"] is False

    # Verify M2 OZAKI_TILE_SWIZZLE_LOG2=2 mismatch detection between BLAS and replay baseline.
    sw_blas_m2 = p4._resolve_effective_swizzle(
        apple10=False, panel_rows=4096, n=4096, tile_m=32, tile_n=32, is_blas_entry=True, env_swizzle="2"
    )
    sw_base_m2 = p4._resolve_effective_swizzle(
        apple10=False, panel_rows=4096, n=4096, tile_m=32, tile_n=32, is_blas_entry=False, env_swizzle="2"
    )
    assert sw_blas_m2 == 2 and sw_base_m2 == 0
    assert not p4._geometry_matches(
        {
            "effective_k_block": 1024,
            "k_block_count": 4,
            "tile_m": 32,
            "tile_n": 32,
            "tile_simdgroups": 1,
            "panel_rows": 4096,
            "tile_swizzle_log2": sw_blas_m2,
            "pso_variant": "general",
        },
        {
            "effective_k_block": 1024,
            "k_block_count": 4,
            "tile_m": 32,
            "tile_n": 32,
            "tile_simdgroups": 1,
            "panel_rows": 4096,
            "tile_swizzle_log2": sw_base_m2,
            "pso_variant": "general",
        },
    )

    # (b) Missing overhead in full run MUST fail perf_overhead_vs_raw_pct and overall_passed!
    ce_miss_ov = deepcopy(m5_ok)
    ce_miss_ov["sections"]["coeff"]["cases"][0]["overhead_vs_raw_pct"] = None
    g_miss_ov = p4.classify_gates(ce_miss_ov)
    assert g_miss_ov["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_miss_ov["overall_passed"] is False
    assert g_miss_ov["any_gate_failed"] is True

    # Missing mandatory section in full run MUST fail overall_passed, while single-section diagnostic stays clean.
    ce_miss_sol = deepcopy(m5_ok)
    del ce_miss_sol["sections"]["solver"]
    g_miss_sol = p4.classify_gates(ce_miss_sol)
    assert g_miss_sol["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g_miss_sol["overall_passed"] is False

    diag_single = deepcopy(m5_ok)
    diag_single["protocol"]["sections"] = ["coeff"]
    diag_single["sections"] = {"coeff": diag_single["sections"]["coeff"]}
    g_diag_single = p4.classify_gates(diag_single)
    assert g_diag_single["is_full_protocol"] is False
    assert g_diag_single["checks"]["numerics_coeff_fraction"]["status"] == "passed"
    assert g_diag_single["checks"]["numerics_layout_swizzle"]["status"] == "unavailable"
    assert g_diag_single["overall_passed"] is True

    # (c) Missing n=1024 in breakeven MUST NEVER allow crossover to falsely drop to 512!
    rows_2048 = [
        {"n": 128, "backends": {"metal": {"status": "measured", "median_ms": 0.4}, "accelerate": {"status": "measured", "median_ms": 0.1}}},
        {"n": 256, "backends": {"metal": {"status": "measured", "median_ms": 0.8}, "accelerate": {"status": "measured", "median_ms": 0.3}}},
        {"n": 512, "backends": {"metal": {"status": "measured", "median_ms": 1.0}, "accelerate": {"status": "measured", "median_ms": 1.3}}},
        {"n": 1024, "backends": {"metal": {"status": "measured", "median_ms": 4.2}, "accelerate": {"status": "measured", "median_ms": 3.5}}},
        {"n": 2048, "backends": {"metal": {"status": "measured", "median_ms": 6.0}, "accelerate": {"status": "measured", "median_ms": 26.0}}},
        {"n": 4096, "backends": {"metal": {"status": "measured", "median_ms": 38.0}, "accelerate": {"status": "measured", "median_ms": 195.0}}},
    ]
    assert p4._find_crossover(rows_2048, "accelerate") == 2048

    rows_unavail_1024 = deepcopy(rows_2048)
    rows_unavail_1024[3]["backends"]["accelerate"] = {"status": "unavailable"}
    assert p4._find_crossover(rows_unavail_1024, "accelerate") is None

    rows_dropped_1024 = [r for r in rows_2048 if r["n"] != 1024]
    assert p4._find_crossover(rows_dropped_1024, "accelerate", required_sizes=p4.FULL_BREAKEVEN_SIZES) is None

    ce_brk_unavail = deepcopy(m5_ok)
    row_1024 = next(r for r in ce_brk_unavail["sections"]["breakeven"]["rows"] if r["n"] == 1024)
    row_1024["backends"]["accelerate"] = {"status": "unavailable"}
    ce_brk_unavail["sections"]["breakeven"]["crossover_vs_accelerate"] = 512
    g_brk_unavail = p4.classify_gates(ce_brk_unavail)
    assert g_brk_unavail["checks"]["perf_breakeven_n"]["status"] == "failed"
    assert g_brk_unavail["overall_passed"] is False

    ce_brk_dropped = deepcopy(m5_ok)
    ce_brk_dropped["sections"]["breakeven"]["rows"] = [
        r for r in ce_brk_dropped["sections"]["breakeven"]["rows"] if r["n"] != 1024
    ]
    ce_brk_dropped["sections"]["breakeven"]["crossover_vs_accelerate"] = 512
    g_brk_dropped = p4.classify_gates(ce_brk_dropped)
    assert g_brk_dropped["checks"]["perf_breakeven_n"]["status"] == "failed"
    assert g_brk_dropped["overall_passed"] is False

    # (d) 2nd solver sample with HPL=200.0 MUST be detected, recorded as worst-case, and fail gate!
    samples_d = iter(
        [
            {"hpl_backward_err": 0.01, "factor_res": 0.0, "rel_res_inf": 1e-16},
            {"hpl_backward_err": 200.0, "factor_res": 0.0, "rel_res_inf": 1e-12},
        ]
    )
    fake_d = SimpleNamespace(
        hybrid_lu_solve=lambda *_a, **_kw: {"info": 0, "profile": {"total_ms": 1.0}, "metrics": next(samples_d)}
    )
    rows_d = p4._run_solver_configs(
        None,
        fake_d,
        kind="lu",
        n=2,
        A=np.eye(2),
        b=np.ones(2),
        configs=[{"name": "two-sample-hpl200", "kwargs": {"nb": 2, "panel_backend": "cpu_neon", "trailing_backend": "cpu_neon"}}],
        batches=1,
        samples=2,
        warmups=0,
    )
    assert rows_d[0]["hpl_backward_err"] == 200.0
    assert rows_d[0]["samples"][0]["hpl_backward_err"] == 0.01
    assert rows_d[0]["samples"][1]["hpl_backward_err"] == 200.0
    gates_d = p4.classify_gates({"sections": {"solver": {"status": "measured", "lu": {"2": rows_d}}}})
    assert gates_d["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert gates_d["checks"]["numerics_solver_backward_err"]["measured_value"] == 200.0
    assert gates_d["overall_passed"] is False

    # (e) factor_res=NaN in 1st sample (2nd sample 0.0) MUST NOT be silently converted to None to pass!
    samples_e = iter(
        [
            {"hpl_backward_err": 0.01, "factor_res": float("nan"), "rel_res_inf": 1e-16},
            {"hpl_backward_err": 0.01, "factor_res": 0.0, "rel_res_inf": 1e-16},
        ]
    )
    fake_e = SimpleNamespace(
        hybrid_lu_solve=lambda *_a, **_kw: {"info": 0, "profile": {"total_ms": 1.0}, "metrics": next(samples_e)}
    )
    rows_e = p4._run_solver_configs(
        None,
        fake_e,
        kind="lu",
        n=2,
        A=np.eye(2),
        b=np.ones(2),
        configs=[{"name": "two-sample-nan-fres", "kwargs": {"nb": 2, "panel_backend": "cpu_neon", "trailing_backend": "cpu_neon"}}],
        batches=1,
        samples=2,
        warmups=0,
    )
    assert rows_e[0]["factor_res"] is None
    assert rows_e[0]["factor_res_nonfinite"] is True
    assert rows_e[0]["samples"][0]["factor_res_nonfinite"] is True
    assert rows_e[0]["samples"][0]["has_nonfinite_metrics"] is True
    # Must serialize as strict RFC 8259 JSON and still fail after sanitize + JSON round-trip!
    payload_e = json.loads(
        json.dumps(p4._sanitize_json({"sections": {"solver": {"status": "measured", "lu": {"2": rows_e}}}}), allow_nan=False)
    )
    gates_e = p4.classify_gates(payload_e)
    assert gates_e["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert gates_e["overall_passed"] is False
    assert "factor_res=nonfinite" in gates_e["checks"]["numerics_solver_backward_err"]["reason"]


def test_full_m5_overhead_gate_requires_raw_gpu_timestamps():
    result = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.60, overhead_pct=10.0,
        crossover_accel=1024, crossover_neon=512,
    )
    baselines = result["sections"]["coeff"]["baselines"]
    raw = baselines["detail"]["runs"]["raw"]
    raw["median_native_ms"] = baselines["raw_gpu_ms"]
    raw["median_gpu_ms"] = None
    for sample in raw["samples"]:
        sample["native_total_ms"] = sample.pop("gemm_gpu_ms")
    baselines["raw_denominator"] = baselines["denominator_timing_domain"] = "native_total_ms"
    gate = p4.classify_gates(result)["checks"]["perf_overhead_vs_raw_pct"]
    assert gate["status"] == "failed"
    assert gate["denominator_valid"] is False
    assert "requires gemm_gpu_ms" in gate["reason"]
    assert "missing valid raw baseline gemm_gpu_ms samples" in gate["reason"]


def test_classify_gates_closes_all_9_validation_bypasses():
    from copy import deepcopy

    m5_ok = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=3.60,
        overhead_pct=10.0,
        crossover_accel=1024,
        crossover_neon=512,
    )
    assert p4.classify_gates(m5_ok)["overall_passed"] is True

    # Bypass 1: Forged overhead_vs_raw_pct diverging from (median_ms / raw_gpu_ms - 1)*100
    b1 = deepcopy(m5_ok)
    b1["sections"]["coeff"]["cases"][0]["overhead_vs_raw_pct"] = 5.0
    g1 = p4.classify_gates(b1)
    assert g1["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g1["overall_passed"] is False

    # Bypass 2: Truncated solver config list (missing expected nb/mode configs in full run)
    b2 = deepcopy(m5_ok)
    b2["sections"]["solver"]["lu"]["1024"] = b2["sections"]["solver"]["lu"]["1024"][:1]
    g2 = p4.classify_gates(b2)
    assert g2["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g2["overall_passed"] is False

    # Bypass 3: Missing geometry field (None) inside mod_u8_geometry in strict_full
    b3 = deepcopy(m5_ok)
    b3["sections"]["coeff"]["baselines"]["mod_u8_geometry"]["tile_swizzle_log2"] = None
    g3 = p4.classify_gates(b3)
    assert g3["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g3["overall_passed"] is False

    # Bypass 4: Deleted per-sample hpl_backward_err / factor_res in solver sample dict
    b4a = deepcopy(m5_ok)
    del b4a["sections"]["solver"]["lu"]["1024"][0]["samples"][1]["hpl_backward_err"]
    g4a = p4.classify_gates(b4a)
    assert g4a["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g4a["overall_passed"] is False

    b4b = deepcopy(m5_ok)
    del b4b["sections"]["solver"]["cholesky"]["2048"][0]["samples"][0]["factor_res"]
    g4b = p4.classify_gates(b4b)
    assert g4b["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g4b["overall_passed"] is False

    # Bypass 5: Missing / None protocol.batches or protocol.samples in full run
    b5 = deepcopy(m5_ok)
    b5["protocol"]["batches"] = None
    g5 = p4.classify_gates(b5)
    assert g5["overall_passed"] is False
    for gk in (
        "numerics_coeff_fraction",
        "numerics_layout_swizzle",
        "numerics_solver_backward_err",
        "perf_tflops_4096_s14",
        "perf_overhead_vs_raw_pct",
        "perf_breakeven_n",
    ):
        assert g5["checks"][gk]["status"] == "failed"

    # Bypass 6: Forged tflops diverging from 2 * 4096^3 / (median_ms * 1e9)
    b6 = deepcopy(m5_ok)
    b6["sections"]["coeff"]["cases"][0]["tflops"] = 4.50
    g6 = p4.classify_gates(b6)
    assert g6["checks"]["perf_tflops_4096_s14"]["status"] == "failed"
    assert g6["overall_passed"] is False

    # Bypass 7: baselines.raw_gpu_ms diverging from detail.runs.raw.median_gpu_ms
    b7 = deepcopy(m5_ok)
    b7["sections"]["coeff"]["baselines"]["detail"]["runs"]["raw"]["median_gpu_ms"] *= 0.85
    g7 = p4.classify_gates(b7)
    assert g7["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g7["overall_passed"] is False

    # Bypass 8: breakeven median_ms diverging from recomputed samples[*]["native_ms"] median
    b8 = deepcopy(m5_ok)
    row_1024 = next(r for r in b8["sections"]["breakeven"]["rows"] if r["n"] == 1024)
    row_1024["backends"]["metal"]["samples"] = [
        {"batch": i // 3, "native_ms": 99.0} for i in range(6)
    ]
    g8 = p4.classify_gates(b8)
    assert g8["checks"]["perf_breakeven_n"]["status"] == "failed"
    assert g8["overall_passed"] is False

    # Bypass 9: Deleted "info" key in a solver sample dict
    b9 = deepcopy(m5_ok)
    del b9["sections"]["solver"]["lu"]["2048"][0]["samples"][2]["info"]
    g9 = p4.classify_gates(b9)
    assert g9["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g9["overall_passed"] is False

    # Bypass 10 (P3): bool False as aggregate solver info (False == 0 in Python)
    b10 = deepcopy(m5_ok)
    b10["sections"]["solver"]["lu"]["2048"][0]["info"] = False
    g10 = p4.classify_gates(b10)
    assert g10["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g10["overall_passed"] is False

    # Bypass 11 (P3): raw_pso name disagrees with declared raw_pso_variant
    b11 = deepcopy(m5_ok)
    b11["sections"]["coeff"]["baselines"]["raw_pso"] = "mpp_int8_gemm_raw_block"
    b11["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_name"] = "mpp_int8_gemm_raw_block"
    g11 = p4.classify_gates(b11)
    assert g11["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g11["overall_passed"] is False

    # Bypass 12 (P3): missing pso_consistent in full run
    b12 = deepcopy(m5_ok)
    del b12["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_consistent"]
    g12 = p4.classify_gates(b12)
    assert g12["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g12["overall_passed"] is False

    # Bypass 13 (P3): single-section non-quick breakeven missing n=1024
    b13 = deepcopy(m5_ok)
    b13["protocol"]["sections"] = ["breakeven"]
    b13["sections"] = {"breakeven": b13["sections"]["breakeven"]}
    b13["sections"]["breakeven"]["rows"] = [
        r for r in b13["sections"]["breakeven"]["rows"] if r["n"] != 1024
    ]
    b13["sections"]["breakeven"]["crossover_vs_accelerate"] = 512
    g13 = p4.classify_gates(b13)
    assert g13["checks"]["perf_breakeven_n"]["status"] == "failed"
    assert g13["overall_passed"] is False

    # Bypass 14 (Round 3 P3-3): conflicting baselines.raw_pso vs raw_geometry.pso_name
    b14 = deepcopy(m5_ok)
    b14["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_name"] = "mpp_int8_gemm_raw_block"
    g14 = p4.classify_gates(b14)
    assert g14["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g14["overall_passed"] is False

    # Bypass 15 (Round 3 P3-3): arbitrary bogus PSO suffix rejected by exact allowlist
    b15 = deepcopy(m5_ok)
    b15["sections"]["coeff"]["baselines"]["raw_pso"] = "mpp_int8_gemm_raw_block_bogus"
    b15["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_name"] = "mpp_int8_gemm_raw_block_bogus"
    b15["sections"]["coeff"]["baselines"]["raw_pso_variant"] = "general"
    b15["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_variant"] = "general"
    g15 = p4.classify_gates(b15)
    assert g15["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g15["overall_passed"] is False

    # P3 #5: Pre-Apple10 (M2) full run with tflops < 2.5 keeps clean diagnostic reason
    m2_full = _mock_result(apple10=False, cpu_brand="Apple M2", tflops=0.184, overhead_pct=4.8)
    g_m2 = p4.classify_gates(m2_full)
    assert g_m2["checks"]["perf_tflops_4096_s14"]["status"] == "diagnostic"
    assert g_m2["checks"]["perf_tflops_4096_s14"]["reason"] == (
        "pre-Apple10 device (M5 Pro target gate recorded as diagnostic)"
    )


@requires_phase4_metal
def test_live_ground_truth_pso_name_both_directions():
    from metal_ozaki.metal import MetalContext, OZAKI_CRT_LIMB16, OZAKI_SCALE_FAST
    from metal_ozaki.api import moduli_table

    n = 1024
    rng = np.random.default_rng(77123)
    A = p4.make_page_aligned_uniform((n, n), rng, order="C")
    B = p4.make_page_aligned_uniform((n, n), rng, order="C")
    C = p4.alloc_page_aligned((n, n), dtype=np.float64, order="C")

    tbl = moduli_table(14)
    log2_m = sum(math.log2(int(tbl.m[i])) for i in range(tbl.s))
    log2_budget = (log2_m - 1.0) + math.log2(1.0 - 1e-9)
    half_budget = 0.5 * log2_budget

    with MetalContext() as ctx:
        # Direction A: ONLY B col 7 on exact floor boundary -> b_on_cpu NEON fallback sets
        # fast_host_vectors > 0 while cb_b actually ran guarded PSO!
        B_dir_a = B.copy()
        target_exact = 2.0 ** (half_budget - math.floor(half_budget) + 2.0)
        B_dir_a[:, 7] = target_exact / math.sqrt(float(n))
        _, info_a = ctx.gemm(
            A, B_dir_a, alpha=1.0, beta=0.0, C=C, s=14,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal", return_info=True,
        )
        pso_a = ctx.last_gemm_pso_name
        assert info_a["profile"]["fast_host_vectors"] > 0
        assert pso_a.startswith("mpp_int8_gemm_mod_u8") and pso_a.endswith("_guarded")

        # Direction B: A row 0 at eps=7.10e-6 above floor boundary -> FP32 GPU ambiguous triggers
        # CB#2 unguarded replay while FP64 host check resolves with fast_host_vectors == 0!
        A_dir_b = A.copy()
        target_near = 2.0 ** (half_budget - math.floor(half_budget) + 2.0 + 7.10e-6)
        A_dir_b[0, :] = target_near / math.sqrt(float(n))
        _, info_b = ctx.gemm(
            A_dir_b, B, alpha=1.0, beta=0.0, C=C, s=14,
            scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16,
            backend="metal", return_info=True,
        )
        pso_b = ctx.last_gemm_pso_name
        assert info_b["profile"]["fast_host_vectors"] == 0
        assert pso_b.startswith("mpp_int8_gemm_mod_u8") and not pso_b.endswith("_guarded")

        # CPU fallback clears last_gemm_pso_name
        ctx.gemm(np.ones((2, 2)), np.ones((2, 2)), backend="cpu_neon")
        assert ctx.last_gemm_pso_name == ""


def test_audit_regression_v1_phase4_classifier_rejects_contradictory_ulp():
    """P3-5: contradictory quantized_max_ulp > 0 must fail numerics_coeff_fraction even if status=='passed'."""
    report = {
        "protocol": {"quick": True, "batches": 1, "samples": 2, "sections": ["coeff"]},
        "fingerprint": {"metal": {"supports_apple10": False}},
        "sections": {
            "coeff": {
                "status": "measured",
                "fraction_audits": [
                    {
                        "s": 16,
                        "case": "alpha_0.1_beta_0",
                        "status": "passed",
                        "point_count": 64,
                        "quantized_mismatch_count": 0,
                        "quantized_max_ulp": 1,
                        "range_violations": 0,
                    }
                ],
            }
        },
    }
    gates = p4.classify_gates(report)
    gate = gates["checks"]["numerics_coeff_fraction"]
    assert gates["overall_passed"] is False
    assert gate["status"] == "failed"
    assert gate["meets_target"] is False
    assert gate["measured_value"] == 1
    assert "max_q_ulp=1" in gate["reason"]


# ---------------------------------------------------------------------------
# 4. Round 2 audit regressions (layout/swizzle, coeff audits, single-section
#    strict checks, solver/breakeven hardening, malformed inputs)
# ---------------------------------------------------------------------------


def test_round2_layout_swizzle_strict_sha256_and_canonical_validation():
    from copy import deepcopy

    base = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.5, overhead_pct=10.0, crossover_accel=1024,
    )
    assert p4.classify_gates(base)["checks"]["numerics_layout_swizzle"]["status"] == "passed"

    # Empty, None, or non-64-hex canonical_sha256 must NEVER short-circuit SHA256 checks
    for bad_sha in ("", None, "deadbeef", "z" * 64, 12345):
        case = deepcopy(base)
        case["sections"]["layout"]["canonical_sha256"] = bad_sha
        gate = p4.classify_gates(case)["checks"]["numerics_layout_swizzle"]
        assert gate["status"] == "failed", f"expected failure for canonical_sha256={bad_sha!r}"
        assert gate["meets_target"] is False

    # Truthy string "false" or int 1 for canonical_accurate must fail
    for bad_flag in ("false", "true", 1, None, False):
        case = deepcopy(base)
        case["sections"]["layout"]["canonical_accurate"] = bad_flag
        gate = p4.classify_gates(case)["checks"]["numerics_layout_swizzle"]
        assert gate["status"] == "failed", f"expected failure for canonical_accurate={bad_flag!r}"

    # Missing, non-finite, negative, bool, or >= 1e-12 canonical_rel_err_vs_fp64 must fail
    for bad_err in (None, float("nan"), float("inf"), -1e-16, 1e-12, 1e-10, False, True, np.bool_(False), "0.0"):
        case = deepcopy(base)
        case["sections"]["layout"]["canonical_rel_err_vs_fp64"] = bad_err
        gate = p4.classify_gates(case)["checks"]["numerics_layout_swizzle"]
        assert gate["status"] == "failed", f"expected failure for canonical_rel_err_vs_fp64={bad_err!r}"

    # swizzle.baseline_sha256 mismatch must fail
    case_sw_base = deepcopy(base)
    case_sw_base["sections"]["layout"]["swizzle"]["baseline_sha256"] = "cafebabe" * 8
    assert p4.classify_gates(case_sw_base)["checks"]["numerics_layout_swizzle"]["status"] == "failed"

    # bool / np.bool_ for swizzle_log2 must NOT match 0
    for bad_sw in (False, np.bool_(False)):
        case_sw = deepcopy(base)
        case_sw["sections"]["layout"]["swizzle"]["cases"][0]["swizzle_log2"] = bad_sw
        gate = p4.classify_gates(case_sw)["checks"]["numerics_layout_swizzle"]
        assert gate["status"] == "failed"

    # Non-dict layout / swizzle rows must fail cleanly without AttributeError
    case_bad_l = deepcopy(base)
    case_bad_l["sections"]["layout"]["layouts"].append("not_a_dict")
    assert p4.classify_gates(case_bad_l)["checks"]["numerics_layout_swizzle"]["status"] == "failed"

    case_bad_s = deepcopy(base)
    case_bad_s["sections"]["layout"]["swizzle"]["cases"].append(None)
    assert p4.classify_gates(case_bad_s)["checks"]["numerics_layout_swizzle"]["status"] == "failed"


def test_round2_coeff_fraction_strict_audit_validation():
    from copy import deepcopy

    # Quick measured coeff with empty or non-list fraction_audits must FAIL (not unavailable)
    for bad_audits in ([], None, "not_a_list"):
        quick_empty = {
            "protocol": {"quick": True, "batches": 1, "samples": 2, "sections": ["coeff"]},
            "fingerprint": {"metal": {"apple10": 0}},
            "sections": {"coeff": {"status": "measured", "fraction_audits": bad_audits}},
        }
        gates = p4.classify_gates(quick_empty)
        assert gates["overall_passed"] is False
        assert gates["checks"]["numerics_coeff_fraction"]["status"] == "failed"
        assert gates["checks"]["numerics_coeff_fraction"]["meets_target"] is False

    base_quick = {
        "protocol": {"quick": True, "batches": 1, "samples": 2, "sections": ["coeff"]},
        "fingerprint": {"metal": {"apple10": 0}},
        "sections": {
            "coeff": {
                "status": "measured",
                "fraction_audits": [
                    {
                        "s": 14,
                        "case": "alpha_0p1_beta_0",
                        "status": "passed",
                        "point_count": 64,
                        "quantized_bit_exact": True,
                        "quantized_mismatch_count": 0,
                        "quantized_max_ulp": 0,
                        "range_violations": 0,
                    },
                    {
                        "s": 16,
                        "case": "alpha_neg1_beta_1",
                        "status": "passed",
                        "point_count": 64,
                        "quantized_bit_exact": True,
                        "quantized_mismatch_count": 0,
                        "quantized_max_ulp": 0,
                        "range_violations": 0,
                    },
                ],
            }
        },
    }
    assert p4.classify_gates(base_quick)["checks"]["numerics_coeff_fraction"]["status"] == "passed"

    # Non-dict audit item must fail cleanly
    case_nd = deepcopy(base_quick)
    case_nd["sections"]["coeff"]["fraction_audits"].append("bad_item")
    assert p4.classify_gates(case_nd)["checks"]["numerics_coeff_fraction"]["status"] == "failed"

    # Missing, None, NaN, bool, np.bool_, negative fields (and negative cancelling positive!) must fail
    for field in ("quantized_mismatch_count", "range_violations", "quantized_max_ulp", "point_count"):
        for bad_val in ("__MISSING__", None, float("nan"), False, True, np.bool_(False), -1, 0.0, "0"):
            case = deepcopy(base_quick)
            if bad_val == "__MISSING__":
                del case["sections"]["coeff"]["fraction_audits"][0][field]
            else:
                case["sections"]["coeff"]["fraction_audits"][0][field] = bad_val
            gate = p4.classify_gates(case)["checks"]["numerics_coeff_fraction"]
            assert gate["status"] == "failed", f"expected failure for {field}={bad_val!r}"

    # Negative value cannot cancel positive violation in sum
    case_cancel = deepcopy(base_quick)
    case_cancel["sections"]["coeff"]["fraction_audits"][0]["quantized_mismatch_count"] = 2
    case_cancel["sections"]["coeff"]["fraction_audits"][1]["quantized_mismatch_count"] = -2
    assert p4.classify_gates(case_cancel)["checks"]["numerics_coeff_fraction"]["status"] == "failed"

    # point_count == 0 must fail
    case_pc0 = deepcopy(base_quick)
    case_pc0["sections"]["coeff"]["fraction_audits"][0]["point_count"] = 0
    assert p4.classify_gates(case_pc0)["checks"]["numerics_coeff_fraction"]["status"] == "failed"

    # quantized_bit_exact == False or non-True must fail
    for bad_qbe in (False, None, 0, "false"):
        case_qbe = deepcopy(base_quick)
        case_qbe["sections"]["coeff"]["fraction_audits"][0]["quantized_bit_exact"] = bad_qbe
        assert p4.classify_gates(case_qbe)["checks"]["numerics_coeff_fraction"]["status"] == "failed"


def test_round2_single_section_nonquick_strict_checks_and_empty_protocol_sections():
    from copy import deepcopy

    m5_ok = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.60, overhead_pct=10.0,
        crossover_accel=1024, crossover_neon=512,
    )

    # Single-section non-quick coeff on Apple10 must enforce strict recomputed_tflops & overhead denominator
    s_coeff = deepcopy(m5_ok)
    s_coeff["protocol"]["sections"] = ["coeff"]
    s_coeff["sections"] = {"coeff": s_coeff["sections"]["coeff"]}
    assert p4.classify_gates(s_coeff)["overall_passed"] is True

    s_coeff_tflops = deepcopy(s_coeff)
    s_coeff_tflops["sections"]["coeff"]["cases"][0]["tflops"] = 9.99
    g_tf = p4.classify_gates(s_coeff_tflops)
    assert g_tf["checks"]["perf_tflops_4096_s14"]["status"] == "failed"
    assert g_tf["overall_passed"] is False

    s_coeff_ov = deepcopy(s_coeff)
    s_coeff_ov["sections"]["coeff"]["cases"][0]["overhead_vs_raw_pct"] = 2.0
    g_ov = p4.classify_gates(s_coeff_ov)
    assert g_ov["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_ov["overall_passed"] is False

    s_coeff_modgeo = deepcopy(s_coeff)
    del s_coeff_modgeo["sections"]["coeff"]["baselines"]["mod_u8_geometry"]
    del s_coeff_modgeo["sections"]["coeff"]["baselines"]["detail"]["runs"]["mod_u8"]["metadata"]
    g_mg = p4.classify_gates(s_coeff_modgeo)
    assert g_mg["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"
    assert g_mg["overall_passed"] is False

    s_coeff_samples = deepcopy(s_coeff)
    s_coeff_samples["sections"]["coeff"]["cases"][1]["samples"] = s_coeff_samples["sections"]["coeff"]["cases"][1]["samples"][:1]
    g_cs = p4.classify_gates(s_coeff_samples)
    assert g_cs["checks"]["numerics_coeff_fraction"]["status"] == "failed"
    assert g_cs["overall_passed"] is False

    # Single-section non-quick layout must enforce shape & completeness
    s_lay = deepcopy(m5_ok)
    s_lay["protocol"]["sections"] = ["layout"]
    s_lay["sections"] = {"layout": s_lay["sections"]["layout"]}
    assert p4.classify_gates(s_lay)["overall_passed"] is True
    s_lay["sections"]["layout"]["layouts"].pop()
    g_lay = p4.classify_gates(s_lay)
    assert g_lay["checks"]["numerics_layout_swizzle"]["status"] == "failed"
    assert g_lay["overall_passed"] is False

    # Single-section non-quick breakeven on Apple10 must enforce sample median & sample count
    s_brk = deepcopy(m5_ok)
    s_brk["protocol"]["sections"] = ["breakeven"]
    s_brk["sections"] = {"breakeven": s_brk["sections"]["breakeven"]}
    assert p4.classify_gates(s_brk)["overall_passed"] is True
    s_brk["sections"]["breakeven"]["rows"][0]["backends"]["metal"]["samples"] = [
        {"batch": i // 3, "native_ms": 999.0} for i in range(6)
    ]
    g_brk = p4.classify_gates(s_brk)
    assert g_brk["checks"]["perf_breakeven_n"]["status"] == "failed"
    assert g_brk["overall_passed"] is False

    # Single-section non-quick solver must enforce full config & sample completeness
    s_sol = deepcopy(m5_ok)
    s_sol["protocol"]["sections"] = ["solver"]
    s_sol["sections"] = {"solver": s_sol["sections"]["solver"]}
    assert p4.classify_gates(s_sol)["overall_passed"] is True
    s_sol["sections"]["solver"]["lu"]["1024"].pop()
    g_sol = p4.classify_gates(s_sol)
    assert g_sol["checks"]["numerics_solver_backward_err"]["status"] == "failed"
    assert g_sol["overall_passed"] is False

    # Empty or invalid protocol.sections (or non-bool quick) in non-quick run must NEVER pass with zero gates
    for bad_proto in (
        {"quick": False, "sections": []},
        {"quick": False, "sections": None},
        {"quick": False, "sections": "coeff"},
        {"quick": False, "sections": ["bogus"]},
        {"quick": "false", "sections": ["coeff", "layout", "breakeven", "solver"]},
    ):
        empty_res = {
            "fingerprint": m5_ok["fingerprint"],
            "protocol": bad_proto,
            "sections": {},
        }
        g_empty = p4.classify_gates(empty_res)
        assert g_empty["overall_passed"] is False, f"expected overall_passed=False for protocol={bad_proto!r}"
        assert g_empty["any_gate_failed"] is True


def test_round2_solver_nonfinite_flags_all_failed_none_and_breakeven_duplicates():
    from copy import deepcopy

    m5_ok = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.60, overhead_pct=10.0,
        crossover_accel=1024, crossover_neon=512,
    )

    # Parent has_nonfinite_metrics=True, sample has_nonfinite_metrics=True, parent all_samples_info_zero=False
    for mut in ("parent_nf", "sample_nf", "all_info_zero_false", "missing_rel_res_2", "missing_sample_rel_res_inf", "missing_sample_rel_res_2", "sample_rel_res_2_nf"):
        case = deepcopy(m5_ok)
        row = case["sections"]["solver"]["lu"]["1024"][0]
        if mut == "parent_nf":
            row["has_nonfinite_metrics"] = True
        elif mut == "sample_nf":
            row["samples"][0]["has_nonfinite_metrics"] = True
        elif mut == "all_info_zero_false":
            row["all_samples_info_zero"] = False
        elif mut == "missing_rel_res_2":
            del row["rel_res_2"]
        elif mut == "missing_sample_rel_res_inf":
            del row["samples"][0]["rel_res_inf"]
        elif mut == "missing_sample_rel_res_2":
            del row["samples"][0]["rel_res_2"]
        elif mut == "sample_rel_res_2_nf":
            row["samples"][0]["rel_res_2_nonfinite"] = True
        gate = p4.classify_gates(case)["checks"]["numerics_solver_backward_err"]
        assert gate["status"] == "failed", f"expected solver gate failure for mutation {mut}"

    # All-failed solver rows must report measured_value=None (not 0.0)
    all_err = {
        "fingerprint": {"metal": {"apple10": 0}},
        "sections": {
            "solver": {
                "status": "measured",
                "lu": {"512": [{"name": "lu_fail", "status": "error", "info": -1}]},
                "cholesky": {"512": ["not_a_dict"]},
            }
        },
    }
    g_err = p4.classify_gates(all_err)["checks"]["numerics_solver_backward_err"]
    assert g_err["status"] == "failed"
    assert g_err["measured_value"] is None

    # Non-list solver group fails cleanly
    bad_grp = {
        "fingerprint": {"metal": {"apple10": 0}},
        "sections": {"solver": {"status": "measured", "lu": {"512": "not_a_list"}, "cholesky": {}}},
    }
    assert p4.classify_gates(bad_grp)["checks"]["numerics_solver_backward_err"]["status"] == "failed"

    # _find_crossover & perf_breakeven_n reject duplicate n, non-dict rows, and non-measured statuses
    dup_rows = [
        {"n": 128, "backends": {"metal": {"status": "measured", "median_ms": 1.0}, "accelerate": {"status": "measured", "median_ms": 2.0}}},
        {"n": 128, "backends": {"metal": {"status": "measured", "median_ms": 1.0}, "accelerate": {"status": "measured", "median_ms": 2.0}}},
    ]
    assert p4._find_crossover(dup_rows, "accelerate") is None
    assert p4._find_crossover(["not_a_dict"], "accelerate") is None
    unknown_status_rows = [
        {"n": 128, "backends": {"metal": {"status": "skipped", "median_ms": 1.0}, "accelerate": {"status": "measured", "median_ms": 2.0}}},
    ]
    assert p4._find_crossover(unknown_status_rows, "accelerate") is None
    unknown_row_status = [
        {"n": 128, "status": "skipped", "backends": {"metal": {"status": "measured", "median_ms": 1.0}, "accelerate": {"status": "measured", "median_ms": 2.0}}},
    ]
    assert p4._find_crossover(unknown_row_status, "accelerate") is None

    # Duplicate n in full breakeven payload must fail perf_breakeven_n
    case_dup = deepcopy(m5_ok)
    case_dup["sections"]["breakeven"]["rows"].append(deepcopy(case_dup["sections"]["breakeven"]["rows"][0]))
    assert p4.classify_gates(case_dup)["checks"]["perf_breakeven_n"]["status"] == "failed"

    # Unknown backend status in breakeven payload must fail perf_breakeven_n
    case_unk = deepcopy(m5_ok)
    case_unk["sections"]["breakeven"]["rows"][0]["backends"]["metal"]["status"] = "bogus"
    assert p4.classify_gates(case_unk)["checks"]["perf_breakeven_n"]["status"] == "failed"


def test_round2_malformed_fingerprint_bool_summarize_ms_and_fmt_sci():
    # fingerprint=None must not crash classify_gates or render_markdown
    g_none = p4.classify_gates({"fingerprint": None, "sections": {}})
    assert g_none["is_apple10"] is False
    md_none = p4.render_markdown({"fingerprint": None, "gates": g_none, "sections": {}})
    assert "Phase 4 Acceptance Report" in md_none

    # summarize_ms must reject bool and np.bool_
    assert p4.summarize_ms([True, False, np.bool_(True), np.bool_(False), None, float("nan")]) is None
    stat = p4.summarize_ms([True, np.bool_(True), 12.5, 17.5])
    assert stat is not None
    assert stat["sample_count"] == 2
    assert stat["median_ms"] == pytest.approx(15.0)

    # _fmt_sci and _fmt_num must reject bool / np.bool_ and handle non-numeric strings gracefully
    for bad in (None, True, False, np.bool_(True), np.bool_(False), float("nan"), float("inf"), "not_a_number"):
        assert p4._fmt_sci(bad) == "—"
    assert p4._fmt_sci(1.25e-16) == "1.250e-16"
    for bad_bool in (True, False, np.bool_(True), np.bool_(False), float("nan")):
        assert p4._fmt_num(bad_bool) == "—"


def test_round3_unhashable_keys_fail_gates_without_type_error():
    from copy import deepcopy

    base = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=3.60,
        overhead_pct=10.0,
        crossover_accel=1024,
        crossover_neon=512,
    )
    assert p4.classify_gates(base)["overall_passed"] is True

    bad_keys = ([], ["bad"], {"nested": 1}, None, "", 123, True)
    for bad_val in bad_keys:
        # 1) coeff fraction_audits[*].case
        c_aud = deepcopy(base)
        c_aud["sections"]["coeff"]["fraction_audits"][0]["case"] = bad_val
        g_aud = p4.classify_gates(c_aud)
        assert g_aud["overall_passed"] is False
        assert g_aud["checks"]["numerics_coeff_fraction"]["status"] == "failed"

        # 2) coeff cases[*].name
        c_case = deepcopy(base)
        c_case["sections"]["coeff"]["cases"][1]["name"] = bad_val
        g_case = p4.classify_gates(c_case)
        assert g_case["overall_passed"] is False
        assert g_case["checks"]["numerics_coeff_fraction"]["status"] == "failed"

        # 3) coeff baselines PSO metadata fields
        c_pso = deepcopy(base)
        c_pso["sections"]["coeff"]["baselines"]["raw_pso"] = bad_val
        if bad_val is None:
            c_pso["sections"]["coeff"]["baselines"]["raw_geometry"]["pso_name"] = None
        g_pso = p4.classify_gates(c_pso)
        assert g_pso["overall_passed"] is False
        assert g_pso["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"

        # 4) layout layouts[*].key
        c_lay = deepcopy(base)
        c_lay["sections"]["layout"]["layouts"][0]["key"] = bad_val
        g_lay = p4.classify_gates(c_lay)
        assert g_lay["overall_passed"] is False
        assert g_lay["checks"]["numerics_layout_swizzle"]["status"] == "failed"

        # 5) solver lu[*][*].name and cholesky[*][*].name
        for fam in ("lu", "cholesky"):
            c_sol = deepcopy(base)
            c_sol["sections"]["solver"][fam]["1024"][0]["name"] = bad_val
            g_sol = p4.classify_gates(c_sol)
            assert g_sol["overall_passed"] is False
            assert g_sol["checks"]["numerics_solver_backward_err"]["status"] == "failed"

    # Quick mode must also reject unhashable case/name/key cleanly without TypeError
    quick_base = _mock_result(
        apple10=False,
        cpu_brand="Apple M2",
        shape_coeff=[1024, 1024, 1024],
    )
    assert p4.classify_gates(quick_base)["overall_passed"] is True
    for mut in ("audit_case", "coeff_case_name", "layout_key", "solver_name"):
        q = deepcopy(quick_base)
        if mut == "audit_case":
            q["sections"]["coeff"]["fraction_audits"][0]["case"] = ["bad"]
            gate_key = "numerics_coeff_fraction"
        elif mut == "coeff_case_name":
            q["sections"]["coeff"]["cases"][0]["name"] = {"bad": 1}
            gate_key = "numerics_coeff_fraction"
        elif mut == "layout_key":
            q["sections"]["layout"]["layouts"][0]["key"] = ["bad"]
            gate_key = "numerics_layout_swizzle"
        else:
            q["sections"]["solver"]["lu"]["512"][0]["name"] = ["bad"]
            gate_key = "numerics_solver_backward_err"
        gq = p4.classify_gates(q)
        assert gq["overall_passed"] is False
        assert gq["checks"][gate_key]["status"] == "failed"

    # Real committed M5 Pro Phase 4 archive with corrupted unhashable case must fail cleanly
    archive_path = Path(__file__).resolve().parents[2] / "results" / "m5_pro_phase4_acceptance.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    archive["sections"]["coeff"]["fraction_audits"][0]["case"] = []
    g_arch = p4.classify_gates(archive)
    assert g_arch["overall_passed"] is False
    assert g_arch["checks"]["numerics_coeff_fraction"]["status"] == "failed"


def test_round3_quick_artifacts_never_overwrite_full_acceptance(monkeypatch, tmp_path):
    _mock_full_phase4_runner(monkeypatch, tmp_path)

    full_json = tmp_path / "m5_pro_phase4_acceptance.json"
    full_md = tmp_path / "m5_pro_phase4_acceptance.md"
    full_quick_json = tmp_path / "m5_pro_phase4_acceptance_quick.json"
    full_quick_md = tmp_path / "m5_pro_phase4_acceptance_quick.md"
    full_legacy_json = tmp_path / "m5_pro_phase4_legacy_breakeven.json"
    full_legacy_md = tmp_path / "m5_pro_phase4_legacy_breakeven.md"
    sentinels = {
        full_json: '{"full": true}\n',
        full_md: "# Full Acceptance Sentinel\n",
        full_quick_json: '{"full_quick": true}\n',
        full_quick_md: "# Full Quick Sentinel\n",
        full_legacy_json: '{"full_legacy": true}\n',
        full_legacy_md: "# Full Legacy Sentinel\n",
    }
    for p, content in sentinels.items():
        p.write_text(content, encoding="utf-8")

    # 1) Partial --quick run writes *_quick_partial_<sec>.{json,md} and leaves BOTH full and *_quick untouched
    assert p4.main(["--quick", "--sections", "breakeven", "--out-dir", str(tmp_path)]) == 0
    assert p4.main(
        ["--quick", "--sections", "breakeven", "--no-per-batch-warmups", "--out-dir", str(tmp_path)]
    ) == 0
    assert (tmp_path / "m5_pro_phase4_acceptance_quick_partial_breakeven.json").is_file()
    assert (tmp_path / "m5_pro_phase4_acceptance_quick_partial_breakeven.md").is_file()
    assert (tmp_path / "m5_pro_phase4_legacy_breakeven_quick_partial_breakeven.json").is_file()
    assert (tmp_path / "m5_pro_phase4_legacy_breakeven_quick_partial_breakeven.md").is_file()

    # 2) Partial non-quick run (--sections solver) writes *_partial_solver.{json,md} and leaves full untouched
    assert p4.main(["--sections", "solver", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "m5_pro_phase4_acceptance_partial_solver.json").is_file()
    assert (tmp_path / "m5_pro_phase4_acceptance_partial_solver.md").is_file()

    # 3) Partial multi-section canonical ordering (--sections solver,coeff -> _partial_coeff_solver)
    assert p4.main(["--sections", "solver,coeff", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "m5_pro_phase4_acceptance_partial_coeff_solver.json").is_file()

    for p, expected in sentinels.items():
        assert p.read_text(encoding="utf-8") == expected

    # 4) Full --quick run (all 4 sections) writes *_quick.{json,md} and leaves full acceptance untouched
    full_q_dir = tmp_path / "full_quick_run"
    full_q_dir.mkdir()
    (full_q_dir / "m5_pro_phase4_acceptance.json").write_text('{"full": true}\n', encoding="utf-8")
    assert p4.main(["--quick", "--out-dir", str(full_q_dir)]) == 0
    assert (full_q_dir / "m5_pro_phase4_acceptance_quick.json").is_file()
    assert (full_q_dir / "m5_pro_phase4_acceptance_quick.md").is_file()
    assert (full_q_dir / "m5_pro_phase4_acceptance.json").read_text(encoding="utf-8") == '{"full": true}\n'

    # 5) True full run (all 4 sections, without --quick) writes canonical non-_quick, non-_partial filenames
    full_dir = tmp_path / "full_run"
    assert p4.main(["--out-dir", str(full_dir)]) == 0
    assert (full_dir / "m5_pro_phase4_acceptance.json").is_file()
    assert (full_dir / "m5_pro_phase4_acceptance.md").is_file()
    assert not (full_dir / "m5_pro_phase4_acceptance_quick.json").exists()
    assert list(full_dir.glob("*_partial_*")) == []


def test_round4_duplicate_rows_cannot_shadow_missing_measurements():
    """P3: Prepended/duplicate layout, swizzle, coeff, and solver rows must fail gates."""
    from copy import deepcopy

    repo_results = Path(__file__).resolve().parents[2] / "results"
    for archive_name in ("m2_phase4_acceptance.json", "m5_pro_phase4_acceptance.json"):
        base = json.loads((repo_results / archive_name).read_text(encoding="utf-8"))
        base_gates = p4.classify_gates(base)
        assert base_gates["checks"]["numerics_coeff_fraction"]["status"] == "passed"
        assert base_gates["checks"]["numerics_layout_swizzle"]["status"] == "passed"
        assert base_gates["checks"]["numerics_solver_backward_err"]["status"] == "passed"
        if archive_name == "m2_phase4_acceptance.json":
            assert base_gates["overall_passed"] is True

        # 1) Duplicate layout row prepended with empty samples (exact GPT probe) & with intact samples
        for clear_samples in (True, False):
            dup_l = deepcopy(base)
            extra = deepcopy(dup_l["sections"]["layout"]["layouts"][0])
            if clear_samples:
                extra["samples"] = []
            dup_l["sections"]["layout"]["layouts"].insert(0, extra)
            gate = p4.classify_gates(dup_l)["checks"]["numerics_layout_swizzle"]
            assert gate["status"] == "failed"
            assert "duplicate layout key" in gate["reason"]

        # 2) Duplicate swizzle_log2 row prepended with empty samples (exact GPT probe) & with intact samples
        for clear_samples in (True, False):
            dup_sw = deepcopy(base)
            extra = deepcopy(dup_sw["sections"]["layout"]["swizzle"]["cases"][0])
            if clear_samples:
                extra["samples"] = []
            dup_sw["sections"]["layout"]["swizzle"]["cases"].insert(0, extra)
            gate = p4.classify_gates(dup_sw)["checks"]["numerics_layout_swizzle"]
            assert gate["status"] == "failed"
            assert "duplicate swizzle_log2" in gate["reason"]

        # 3) Duplicate coeff case prepended with empty samples
        dup_c = deepcopy(base)
        extra_c = deepcopy(dup_c["sections"]["coeff"]["cases"][0])
        extra_c["samples"] = []
        dup_c["sections"]["coeff"]["cases"].insert(0, extra_c)
        gates_c = p4.classify_gates(dup_c)
        assert gates_c["overall_passed"] is False
        assert gates_c["checks"]["numerics_coeff_fraction"]["status"] == "failed"
        assert "duplicate coeff case" in gates_c["checks"]["numerics_coeff_fraction"]["reason"]
        if base.get("is_apple10"):
            assert gates_c["checks"]["perf_tflops_4096_s14"]["status"] == "failed"
            assert gates_c["checks"]["perf_overhead_vs_raw_pct"]["status"] == "failed"

        # 4) Duplicate fraction audit row
        dup_a = deepcopy(base)
        dup_a["sections"]["coeff"]["fraction_audits"].insert(
            0, deepcopy(dup_a["sections"]["coeff"]["fraction_audits"][0])
        )
        gate_a = p4.classify_gates(dup_a)["checks"]["numerics_coeff_fraction"]
        assert gate_a["status"] == "failed"
        assert "duplicate fraction audit" in gate_a["reason"]

        # 5) Duplicate solver config row in LU and Cholesky
        for fam in ("lu", "cholesky"):
            dup_s = deepcopy(base)
            dup_s["sections"]["solver"][fam]["1024"].insert(
                0, deepcopy(dup_s["sections"]["solver"][fam]["1024"][0])
            )
            gate_s = p4.classify_gates(dup_s)["checks"]["numerics_solver_backward_err"]
            assert gate_s["status"] == "failed"
            assert "duplicate:" in gate_s["reason"]

    # 6) Duplicate layout/swizzle rows and malformed containers must also fail in quick (non-strict) mode
    quick_res = _mock_result(apple10=False, cpu_brand="Apple M2")
    quick_res["protocol"]["quick"] = True
    assert p4.classify_gates(quick_res)["overall_passed"] is True
    q_dup_l = deepcopy(quick_res)
    q_dup_l["sections"]["layout"]["layouts"].insert(0, deepcopy(q_dup_l["sections"]["layout"]["layouts"][0]))
    assert p4.classify_gates(q_dup_l)["checks"]["numerics_layout_swizzle"]["status"] == "failed"
    q_dup_sw = deepcopy(quick_res)
    q_dup_sw["sections"]["layout"]["swizzle"]["cases"].insert(
        0, deepcopy(q_dup_sw["sections"]["layout"]["swizzle"]["cases"][0])
    )
    assert p4.classify_gates(q_dup_sw)["checks"]["numerics_layout_swizzle"]["status"] == "failed"
    q_missing_key = deepcopy(quick_res)
    q_missing_key["sections"]["layout"]["layouts"][0].pop("key")
    assert p4.classify_gates(q_missing_key)["checks"]["numerics_layout_swizzle"]["status"] == "failed"
    q_bad_cases = deepcopy(quick_res)
    q_bad_cases["sections"]["coeff"]["cases"] = "not_a_list"
    assert p4.classify_gates(q_bad_cases)["checks"]["numerics_coeff_fraction"]["status"] == "failed"
    q_bad_lu = deepcopy(quick_res)
    q_bad_lu["sections"]["solver"]["lu"] = "not_a_dict"
    assert p4.classify_gates(q_bad_lu)["checks"]["numerics_solver_backward_err"]["status"] == "failed"

    # 7) Malformed/unknown sections or non-bool quick must never resolve to canonical empty suffix
    assert p4.phase4_artifact_suffix(quick=False, sections=["coeff", "layout", "breakeven", "solver", "bogus"]) == "_partial"
    assert p4.phase4_artifact_suffix(quick="yes", sections=["coeff", "layout", "breakeven", "solver"]) == "_partial"
    assert p4.phase4_artifact_suffix(quick=False, sections="coeff") == "_partial"
    assert (
        p4.phase4_artifact_suffix(
            quick=False,
            sections=["coeff", "layout", "breakeven", "solver"],
            section_payloads={
                "coeff": {"status": "measured"},
                "layout": {"status": "measured"},
                "breakeven": {"status": "measured"},
                "solver": {"status": "unavailable"},
            },
        )
        == "_partial_coeff_layout_breakeven"
    )


@pytest.mark.parametrize("removed_protocol_metadata", [None, "sections", "solver"])
def test_solver_gate_rejects_rows_copied_between_matrix_sizes(removed_protocol_metadata):
    source = Path(__file__).resolve().parents[2] / "results" / "m2_phase4_acceptance.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    if removed_protocol_metadata == "sections":
        del result["protocol"]["sections"]
    elif removed_protocol_metadata == "solver":
        result["protocol"]["sections"].remove("solver")
    assert p4.classify_gates(result)["overall_passed"] is True

    solver = result["sections"]["solver"]
    for family in ("lu", "cholesky"):
        copied = [row.copy() for row in solver[family]["1024"]]
        if removed_protocol_metadata is not None:
            for row in copied:
                del row["N"]
        solver[family]["2048"] = copied
    gates = p4.classify_gates(result)
    gate = gates["checks"]["numerics_solver_backward_err"]
    assert gate["status"] == "failed"
    assert gates["overall_passed"] is False
    assert "lu[2048]" in gate["reason"]
    row_n = None if removed_protocol_metadata is not None else 1024
    assert f"N={row_n}, expected 2048 from group" in gate["reason"]


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize(("field", "value"), [("N", True), ("N", 512.0), ("kind", "lu"), ("nb", 128)])
def test_solver_gate_rejects_inconsistent_row_metadata(quick, field, value):
    result = _mock_result(
        apple10=False, cpu_brand="Apple M2", shape_coeff=[512] * 3 if quick else None,
    )
    result["protocol"]["sections"] = ["solver"]
    n_key = "512" if quick else "1024"
    row = result["sections"]["solver"]["cholesky"][n_key][0]
    if field == "N" and isinstance(value, float):
        value = float(n_key)
    row[field] = value
    gate = p4.classify_gates(result)["checks"]["numerics_solver_backward_err"]
    assert gate["status"] == "failed"
    assert f"cholesky[{n_key}]" in gate["reason"]
    assert f"{field}={value!r}" in gate["reason"]


def _load_m5_phase4_with_passing_breakeven():
    source = Path(__file__).resolve().parents[2] / "results" / "m5_pro_phase4_acceptance.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    if p4.classify_gates(result)["checks"]["perf_breakeven_n"]["status"] != "passed":
        sweep = result["sections"]["breakeven"]
        row = next(r for r in sweep["rows"] if r["n"] == 1024)
        metal_ms = float(row["backends"]["metal"]["median_ms"])
        target_ms = round(metal_ms * 1.1, 6)
        acc = row["backends"]["accelerate"]
        for sample in acc["samples"]:
            sample["native_ms"] = target_ms
            if "python_ms" in sample:
                sample["python_ms"] = round(target_ms + 0.05, 6)
        acc["median_ms"] = target_ms
        if "p10_ms" in acc:
            acc["p10_ms"] = target_ms
        if "p90_ms" in acc:
            acc["p90_ms"] = target_ms
        if "gflops" in acc:
            acc["gflops"] = row["flops"] / (target_ms * 1e6)
        if "speedup_metal_vs_accelerate" in row:
            row["speedup_metal_vs_accelerate"] = target_ms / metal_ms
        sweep["crossover_vs_accelerate"] = 1024
    return result


@pytest.mark.parametrize("missing_all", [True, False])
def test_strict_breakeven_drops_neon_summary_without_a_complete_sweep(missing_all):
    result = _load_m5_phase4_with_passing_breakeven()
    original = p4.classify_gates(result)["checks"]["perf_breakeven_n"]
    assert original["status"] == "passed"
    assert original["crossover_vs_cpu_neon"] == 256

    sweep = result["sections"]["breakeven"]
    for row in sweep["rows"] if missing_all else sweep["rows"][:1]:
        del row["backends"]["cpu_neon"]
    assert sweep["crossover_vs_cpu_neon"] == 256
    result["gates"] = p4.classify_gates(result)
    gate = result["gates"]["checks"]["perf_breakeven_n"]
    assert gate["status"] == original["status"]
    assert gate["measured_value"] == original["measured_value"]
    assert gate["meets_target"] is True
    assert gate["crossover_vs_cpu_neon"] is None
    assert "n=128 cpu_neon not measured" in gate["cpu_neon_evidence_issues"]
    assert "vs `cpu_neon` = **`n/a`**" in p4.render_markdown(result)


def test_strict_neon_crossover_uses_validated_sample_medians():
    result = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.60, overhead_pct=10.0,
        crossover_accel=512, crossover_neon=256,
    )
    sweep = result["sections"]["breakeven"]
    sweep["crossover_vs_cpu_neon"] = 4096
    row = next(row for row in sweep["rows"] if row["n"] == 256)
    metal = row["backends"]["metal"]
    neon = row["backends"]["cpu_neon"]
    # The recorded NEON median and the exact sample median are on opposite sides of the comparison.
    neon["median_ms"] = metal["median_ms"] * 0.9999
    for sample in neon["samples"]:
        sample["native_ms"] = metal["median_ms"]
    gate = p4.classify_gates(result)["checks"]["perf_breakeven_n"]
    assert gate["status"] == "passed"
    assert gate["crossover_vs_cpu_neon"] == 256


@pytest.mark.parametrize("reported_n, expected_n", [(1024, 2048), (2048, 1024)])
@pytest.mark.parametrize("omit_sections", [False, True])
def test_apple10_accelerate_crossover_uses_validated_sample_medians(reported_n, expected_n, omit_sections):
    result = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.60, overhead_pct=10.0,
        crossover_accel=reported_n,
    )
    if omit_sections:
        del result["protocol"]["sections"]
    sweep = result["sections"]["breakeven"]
    backends = next(row["backends"] for row in sweep["rows"] if row["n"] == 1024)
    metal_ms = backends["metal"]["median_ms"]
    accelerate = backends["accelerate"]
    # The timing summary differs by less than the allowed 0.1%, but flips the winner.
    accelerate["median_ms"] = metal_ms * (1.0001 if reported_n == 1024 else 0.9999)
    for sample in accelerate["samples"]:
        sample["native_ms"] = metal_ms * (1.0001 if expected_n == 1024 else 0.9999)

    result["gates"] = p4.classify_gates(result)
    gate = result["gates"]["checks"]["perf_breakeven_n"]
    meets_target = expected_n == 1024
    assert gate["classification"] == "gate"
    assert gate["recomputed_crossover_vs_accelerate"] == expected_n
    assert gate["measured_value"] == expected_n
    assert gate["meets_target"] is meets_target
    assert gate["status"] == ("passed" if meets_target else "failed")
    assert result["gates"]["overall_passed"] is meets_target
    assert f"vs `accelerate` = **`{expected_n}`**" in p4.render_markdown(result)


def test_strict_accelerate_crossover_rejects_an_inconsistent_summary():
    result = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.60, overhead_pct=10.0,
        crossover_accel=1024,
    )
    result["sections"]["breakeven"]["crossover_vs_accelerate"] = 512
    gate = p4.classify_gates(result)["checks"]["perf_breakeven_n"]
    assert gate["status"] == "failed"
    assert gate["recomputed_crossover_vs_accelerate"] == 1024
    assert "disagrees with measured rows" in gate["reason"]


def test_round5_phase4_rejects_repeated_batch_padding_across_all_sections():
    """P3: Repeating batch 0 samples to cover a missing batch 1 must fail every Phase 4 gate."""
    from copy import deepcopy

    m5_base = _mock_result(
        apple10=True,
        cpu_brand="Apple M5 Pro",
        tflops=3.60,
        overhead_pct=10.0,
        crossover_accel=1024,
        crossover_neon=512,
    )
    m2_hist = json.loads(
        (Path(__file__).resolve().parents[2] / "results" / "m2_phase4_acceptance.json").read_text(encoding="utf-8")
    )
    assert p4.classify_gates(m5_base)["overall_passed"] is True
    assert p4.classify_gates(m2_hist)["overall_passed"] is True

    def _pad_batch0(samples: list[dict]) -> list[dict]:
        b0 = [deepcopy(s) for s in samples if s.get("batch") == 0]
        assert len(b0) == 3
        return b0 + deepcopy(b0)

    # 1) layout, swizzle, solver (lu & cholesky), and coeff cases on BOTH mock M5 and archived M2
    for base in (m5_base, m2_hist):
        for label, getter, gate_name in (
            ("layout", lambda r: r["sections"]["layout"]["layouts"][0], "numerics_layout_swizzle"),
            ("swizzle", lambda r: r["sections"]["layout"]["swizzle"]["cases"][0], "numerics_layout_swizzle"),
            ("solver_lu", lambda r: next(iter(r["sections"]["solver"]["lu"].values()))[0], "numerics_solver_backward_err"),
            ("solver_chol", lambda r: next(iter(r["sections"]["solver"]["cholesky"].values()))[0], "numerics_solver_backward_err"),
            ("coeff_case", lambda r: r["sections"]["coeff"]["cases"][0], "numerics_coeff_fraction"),
        ):
            # Repeated batch 0 padding (6 samples, 0 in batch 1) -> MUST fail
            cand = deepcopy(base)
            row = getter(cand)
            row["samples"] = _pad_batch0(row["samples"])
            res = p4.classify_gates(cand)
            assert res["checks"][gate_name]["status"] == "failed", label
            assert res["overall_passed"] is False, label

            # Missing batch key -> MUST fail
            cand_nb = deepcopy(base)
            row_nb = getter(cand_nb)
            row_nb["samples"][0].pop("batch", None)
            assert p4.classify_gates(cand_nb)["checks"][gate_name]["status"] == "failed", f"{label}_no_batch"

            # Bool or out-of-range batch -> MUST fail
            for bad_b in (True, -1, 2):
                cand_bb = deepcopy(base)
                row_bb = getter(cand_bb)
                row_bb["samples"][0]["batch"] = bad_b
                assert p4.classify_gates(cand_bb)["checks"][gate_name]["status"] == "failed", f"{label}_bad_{bad_b}"

            # Extra 7th sample appended to valid 6 -> MUST fail
            cand_ex = deepcopy(base)
            row_ex = getter(cand_ex)
            row_ex["samples"].append(deepcopy(row_ex["samples"][0]))
            assert p4.classify_gates(cand_ex)["checks"][gate_name]["status"] == "failed", f"{label}_extra"

    # 2) Apple10 performance gates: raw/mod_u8 baseline and breakeven metal/accelerate/cpu_neon
    for label, mutate, gate_name in (
        (
            "raw_baseline",
            lambda r: r["sections"]["coeff"]["baselines"]["detail"]["runs"]["raw"].__setitem__(
                "samples", _pad_batch0(r["sections"]["coeff"]["baselines"]["detail"]["runs"]["raw"]["samples"])
            ),
            "perf_overhead_vs_raw_pct",
        ),
        (
            "mod_u8_baseline",
            lambda r: r["sections"]["coeff"]["baselines"]["detail"]["runs"]["mod_u8"].__setitem__(
                "samples", _pad_batch0(r["sections"]["coeff"]["baselines"]["detail"]["runs"]["mod_u8"]["samples"])
            ),
            "perf_overhead_vs_raw_pct",
        ),
        (
            "breakeven_metal",
            lambda r: r["sections"]["breakeven"]["rows"][0]["backends"]["metal"].__setitem__(
                "samples", _pad_batch0(r["sections"]["breakeven"]["rows"][0]["backends"]["metal"]["samples"])
            ),
            "perf_breakeven_n",
        ),
        (
            "breakeven_accelerate",
            lambda r: r["sections"]["breakeven"]["rows"][0]["backends"]["accelerate"].__setitem__(
                "samples", _pad_batch0(r["sections"]["breakeven"]["rows"][0]["backends"]["accelerate"]["samples"])
            ),
            "perf_breakeven_n",
        ),
        (
            "breakeven_cpu_neon",
            lambda r: r["sections"]["breakeven"]["rows"][0]["backends"]["cpu_neon"].__setitem__(
                "samples", _pad_batch0(r["sections"]["breakeven"]["rows"][0]["backends"]["cpu_neon"]["samples"])
            ),
            "perf_breakeven_n",
        ),
    ):
        cand = deepcopy(m5_base)
        mutate(cand)
        res = p4.classify_gates(cand)
        gate = res["checks"][gate_name]
        if label == "breakeven_cpu_neon":
            assert gate["status"] == "passed"
            assert gate["crossover_vs_cpu_neon"] is None
            assert any("batch coverage" in issue for issue in gate["cpu_neon_evidence_issues"])
        else:
            assert gate["status"] == "failed", label
            assert res["overall_passed"] is False, label
            if label == "breakeven_metal":
                assert gate["crossover_vs_cpu_neon"] is None

    # 3) Deleting 'samples' MUST behave identically to empty 'samples=[]' for cpu_neon, openblas, and mod_u8
    m5_hist = _load_m5_phase4_with_passing_breakeven()
    assert p4.classify_gates(m5_hist)["checks"]["perf_breakeven_n"]["status"] == "passed"
    for opt_be in ("cpu_neon", "openblas"):
        for mode in ("empty", "absent"):
            cand = deepcopy(m5_hist)
            for row in cand["sections"]["breakeven"]["rows"]:
                be_rec = row["backends"][opt_be]
                if mode == "empty":
                    be_rec["samples"] = []
                else:
                    be_rec.pop("samples", None)
            gate = p4.classify_gates(cand)["checks"]["perf_breakeven_n"]
            assert gate["status"] == "passed", mode
            assert gate[f"crossover_vs_{opt_be}"] is None
            assert gate[f"{opt_be}_evidence_issues"]

    for base_arch in (m2_hist, m5_base):
        for mode in ("empty", "absent"):
            cand = deepcopy(base_arch)
            mod_u8 = cand["sections"]["coeff"]["baselines"]["detail"]["runs"]["mod_u8"]
            if mode == "empty":
                mod_u8["samples"] = []
            else:
                mod_u8.pop("samples", None)
            gate = p4.classify_gates(cand)["checks"]["perf_overhead_vs_raw_pct"]
            assert gate["denominator_valid"] is False, f"mod_u8:{mode}"
            if base_arch.get("is_apple10"):
                assert gate["status"] == "failed"


@pytest.mark.parametrize(
    ("summary", "sample_scale", "status"),
    [(2.5005, 1.0004, "failed"), (2.4995, 0.9996, "passed")],
)
def test_phase4_throughput_threshold_uses_unrounded_samples(summary, sample_scale, status):
    report = _mock_result(apple10=True, cpu_brand="Apple M5 Pro", tflops=summary)
    alpha1 = report["sections"]["coeff"]["cases"][0]
    for sample in alpha1["samples"]:
        sample["native_ms"] *= sample_scale
    gate = p4.classify_gates(report)["checks"]["perf_tflops_4096_s14"]
    assert gate["status"] == status, gate
    assert gate["measured_value"] == pytest.approx(summary / sample_scale)


@pytest.mark.parametrize(
    ("summary", "production_scale", "raw_scale", "status"),
    [(14.98, 1.0004, 1.0, "failed"), (14.98, 1.0, 0.9996, "failed"),
     (15.02, 0.9996, 1.0, "passed")],
)
def test_phase4_overhead_threshold_uses_both_unrounded_sample_sets(summary, production_scale, raw_scale, status):
    report = _mock_result(apple10=True, cpu_brand="Apple M5 Pro", tflops=3.6, overhead_pct=summary)
    coeff = report["sections"]["coeff"]
    for sample in coeff["cases"][0]["samples"]:
        sample["native_ms"] *= production_scale
    for sample in coeff["baselines"]["detail"]["runs"]["raw"]["samples"]:
        sample["gemm_gpu_ms"] *= raw_scale
    gate = p4.classify_gates(report)["checks"]["perf_overhead_vs_raw_pct"]
    assert gate["status"] == status, gate
    assert gate["measured_value"] == pytest.approx(((1 + summary / 100) * production_scale / raw_scale - 1) * 100)


def test_phase4_checks_summary_and_sample_dispatch_provenance():
    from copy import deepcopy

    report = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.6, overhead_pct=10.0, crossover_accel=1024,
    )
    assert p4.classify_gates(report)["overall_passed"]
    for label, gate_name in (
        ("reported_actual_s", "perf_tflops_4096_s14"),
        ("sample_actual_s", "perf_tflops_4096_s14"),
        ("raw_pso", "perf_overhead_vs_raw_pct"),
        ("reported_backend", "perf_breakeven_n"),
        ("sample_backend", "perf_breakeven_n"),
        ("missing_sample_backend", "perf_breakeven_n"),
    ):
        modified = deepcopy(report)
        coeff = modified["sections"]["coeff"]
        metal = modified["sections"]["breakeven"]["rows"][0]["backends"]["metal"]
        if label == "reported_actual_s":
            coeff["cases"][0]["actual_s"] = 1
        elif label == "sample_actual_s":
            coeff["cases"][0]["samples"][0]["actual_s"] = 1
        elif label == "raw_pso":
            coeff["baselines"]["detail"]["runs"]["raw"]["samples"][0]["pso_name"] = "mpp_int8_gemm_raw_block"
        elif label == "reported_backend":
            metal.update(backend_name="accelerate", precision_name="native_fp64")
        elif label == "sample_backend":
            metal["samples"][0].update(backend_name="accelerate", precision_name="native_fp64")
        else:
            metal["samples"][0].pop("backend_name")
        gates = p4.classify_gates(modified)
        assert gates["checks"][gate_name]["status"] == "failed", (label, gates["checks"][gate_name])
        assert gates["overall_passed"] is False

    report["protocol"].pop("sections")
    report["sections"]["coeff"]["cases"][0]["actual_s"] = 1
    checks = p4.classify_gates(report)["checks"]
    assert checks["perf_tflops_4096_s14"]["status"] == "failed"
    assert checks["perf_overhead_vs_raw_pct"]["status"] == "failed"


def test_phase4_openblas_gap_is_reported_independently_of_accelerate():
    report = _load_m5_phase4_with_passing_breakeven()
    baseline = p4.classify_gates(report)["checks"]["perf_breakeven_n"]
    sweep = report["sections"]["breakeven"]
    sweep["rows"][0]["backends"]["openblas"]["samples"][0].pop("native_ms")
    gates = p4.classify_gates(report)
    gate = gates["checks"]["perf_breakeven_n"]
    assert gate["status"] == "passed"
    assert gate["recomputed_crossover_vs_accelerate"] == baseline["recomputed_crossover_vs_accelerate"]
    assert gate["crossover_vs_openblas"] is None
    assert any("native_ms" in note for note in gate["openblas_evidence_issues"])


def _mock_full_phase4_runner(monkeypatch, tmp_path, *, start=None, end=None):
    from copy import deepcopy

    report = _mock_result(
        apple10=True, cpu_brand="Apple M5 Pro", tflops=3.6, overhead_pct=10.0, crossover_accel=1024,
    )

    def fingerprint(*args, **kwargs):
        fp = deepcopy(report["fingerprint"])
        fp["metal"].update((start if "ctx" in kwargs else end) or {})
        return fp, {}

    def breakeven(*, per_batch_warmups, warmups, **kwargs):
        section = deepcopy(report["sections"]["breakeven"])
        if per_batch_warmups:
            section["protocol"] = {"per_batch_warmups": True, "warmups_per_batch_backend": warmups}
        return section

    monkeypatch.setenv("OZAKI_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(p4, "metal_is_available", lambda: True)
    monkeypatch.setattr(p4, "metal_has_phase4_blas", lambda: True)
    monkeypatch.setattr(p4, "MetalContext", nullcontext)
    monkeypatch.setattr(p4, "collect_fingerprint", fingerprint)
    for name, payload in report["sections"].items():
        monkeypatch.setattr(p4, f"run_section_{name}", lambda payload=payload, **kwargs: deepcopy(payload))
    monkeypatch.setattr(p4, "run_section_breakeven", breakeven)


def test_phase4_cli_records_optional_openblas_omission(monkeypatch, tmp_path):
    _mock_full_phase4_runner(monkeypatch, tmp_path)
    calls = {}
    for name in ("breakeven", "solver"):
        original = getattr(p4, f"run_section_{name}")

        def record(name=name, original=original, **kwargs):
            calls[name] = kwargs.get("omit_openblas")
            return original(**kwargs)

        monkeypatch.setattr(p4, f"run_section_{name}", record)

    args = p4.parse_args(["--omit-openblas", "--no-write", "--build-dir", str(tmp_path)])
    report, markdown, _ = p4.run_phase4(args)
    assert report["protocol"]["omit_openblas"] is True
    assert calls == {"breakeven": True, "solver": True}
    assert "Optional OpenBLAS benchmarks omitted" in markdown


@pytest.mark.parametrize(
    ("start", "end", "opts", "reason"),
    [
        ({"power_source": "Battery Power"}, None, [], "start power_source"),
        ({"low_power_mode": True}, None, [], "start low_power_mode"),
        (None, {"thermal_state": "serious"}, [], "end thermal_state"),
        (None, None, ["--batches", "1"], "batches >= 2"),
        (None, None, ["--samples", "1"], "samples >= 2"),
        (None, None, ["--warmups", "0"], "warmups >= 1"),
    ],
)
def test_phase4_rejects_inadmissible_full_publication(monkeypatch, tmp_path, start, end, opts, reason):
    _mock_full_phase4_runner(monkeypatch, tmp_path, start=start, end=end)
    canonical_json = tmp_path / "m5_pro_phase4_acceptance.json"
    canonical_md = canonical_json.with_suffix(".md")
    canonical_json.write_text('{"official":true}\n')
    canonical_md.write_text("previous official report\n")
    args = p4.parse_args(["--out-dir", str(tmp_path), "--build-dir", str(tmp_path), *opts])
    report, markdown, rc = p4.run_phase4(args)
    assert rc == 1
    assert report["gates"]["is_full_protocol"] is False
    assert any(reason in issue for issue in report["gates"]["protocol_issues"])
    assert "Partial Suite" in markdown and "Full protocol rejected" in markdown
    assert canonical_json.read_text() == '{"official":true}\n'
    assert canonical_md.read_text() == "previous official report\n"
    assert (tmp_path / "m5_pro_phase4_acceptance_partial.json").is_file()
    assert (tmp_path / "m5_pro_phase4_acceptance_partial.md").is_file()


def test_phase4_serializes_both_reports_for_concurrent_publishers(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import _atomic_io

    _mock_full_phase4_runner(monkeypatch, tmp_path)
    first_json = Event()
    second_at_lock = Event()
    second_json = Event()
    resume_first = Event()
    replace = os.replace
    lock = _atomic_io.archive_lock

    def observe_lock(path):
        if first_json.is_set():
            second_at_lock.set()
        return lock(path)

    def replace_in_order(source, destination):
        seed = json.loads(source.read_text())["protocol"]["seed"] if destination.suffix == ".json" else None
        replace(source, destination)
        if seed is not None:
            if seed == 1001:
                first_json.set()
                if not resume_first.wait(10):
                    raise RuntimeError("test did not release the first writer")
            else:
                second_json.set()

    monkeypatch.setattr(_atomic_io, "archive_lock", observe_lock)
    monkeypatch.setattr(_atomic_io.os, "replace", replace_in_order)
    base = ["--out-dir", str(tmp_path), "--build-dir", str(tmp_path)]
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(p4.main, [*base, "--seed", "1001"])
        try:
            assert first_json.wait(10)
            second = pool.submit(p4.main, [*base, "--seed", "2002"])
            assert second_at_lock.wait(10)
            assert not second_json.wait(0.2)
        finally:
            resume_first.set()
        assert first.result(10) == 0
        assert second.result(10) == 0

    archive = tmp_path / "m5_pro_phase4_acceptance.json"
    assert json.loads(archive.read_text())["protocol"]["seed"] == 2002
    assert "`seed=2002`" in archive.with_suffix(".md").read_text()


@pytest.mark.parametrize("previous_report", [False, True])
def test_phase4_failed_markdown_replace_rolls_back_json(monkeypatch, tmp_path, previous_report):
    import _atomic_io

    _mock_full_phase4_runner(monkeypatch, tmp_path)
    json_path = tmp_path / "m5_pro_phase4_acceptance.json"
    md_path = json_path.with_suffix(".md")
    if previous_report:
        json_path.write_text('{"previous":true}\n')
        md_path.write_text("previous report\n")
    replace = os.replace

    def replace_with_fault(source, destination):
        if destination == md_path:
            raise PermissionError("injected Markdown replace failure")
        replace(source, destination)

    monkeypatch.setattr(_atomic_io.os, "replace", replace_with_fault)
    with pytest.raises(PermissionError, match="injected Markdown replace failure"):
        p4.main(["--out-dir", str(tmp_path), "--build-dir", str(tmp_path)])
    if previous_report:
        assert json_path.read_text() == '{"previous":true}\n'
        assert md_path.read_text() == "previous report\n"
    else:
        assert not json_path.exists() and not md_path.exists()
    assert not list(tmp_path.glob(".ozaki-*"))


def test_phase4_modern_archive_requires_end_power_thermal(monkeypatch, tmp_path):
    from copy import deepcopy

    _mock_full_phase4_runner(monkeypatch, tmp_path)
    args = p4.parse_args(["--out-dir", str(tmp_path), "--build-dir", str(tmp_path), "--no-write"])
    latest, _, rc = p4.run_phase4(args)
    assert rc == 0
    assert latest["gates"]["is_full_protocol"] is True
    assert latest["protocol"]["timed_sample_dispatch"] is True

    serious = deepcopy(latest)
    serious["fingerprint"]["end_power_thermal"]["thermal_state"] = "serious"
    serious_gates = p4.classify_gates(serious)
    assert serious_gates["is_full_protocol"] is False
    assert serious_gates["any_gate_failed"] is True

    missing_end = deepcopy(latest)
    del missing_end["fingerprint"]["end_power_thermal"]
    missing_gates = p4.classify_gates(missing_end)
    assert missing_gates["is_full_protocol"] is False
    assert missing_gates["any_gate_failed"] is True
    assert any("end_power_thermal" in msg for msg in missing_gates["protocol_issues"])

    # Legacy archives without timed_sample_dispatch=True retain backward compatibility.
    legacy = deepcopy(missing_end)
    del legacy["protocol"]["timed_sample_dispatch"]
    legacy_gates = p4.classify_gates(legacy)
    assert legacy_gates["is_full_protocol"] is True
    assert legacy_gates["any_gate_failed"] is False
