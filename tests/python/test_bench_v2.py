"""Fail-closed checks for the v2 pairing protocol; no Metal device is needed."""

from contextlib import contextmanager
from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import bench_v2 as bench
import verify_m5_parity as parity


def sample(config, elapsed_ns):
    op = config["operation"]
    row = {
        "elapsed_ns": elapsed_ns,
        "native_elapsed_ms": 0.01,
        "route": bench.expected_route(config),
        "result": {
            "checked_entries": 64, "mismatches": 0, "max_abs_error": 0,
            "sha256": "f" * 64,
        },
        "host_bytes": bench.host_bytes(config),
        "process_peak_rss_bytes": 1024,
        "packed_operands": {"a": False, "b": False, "c": False},
        "gemm_pso": "",
        "allocations": "preallocated",
        "residency": "warm context",
        "sync": "synchronous",
    }
    if op == "sme_neon":
        row.update(sme_pool=dict(bench.sme_workspace(config["n"], 3, 15), svl_bytes=64, scheduler="timing"),
                   workspace_source="estimated SME packed panels, slots and worker scratch")
    elif op == "fastmm":
        is_complex = config["dtype"] == "complex_2m"
        row["route"]["algorithm"] = "smirnov"
        row["result"].update(full_sha256="d" * 64, standard_sha256="d" * 64)
        row.update(workspace_peak_bytes=64, workspace_source="native FastMM peak live bytes",
                   standard_route=bench.expected_route(dict(config, operation="zgemm" if is_complex else "dgemm")),
                   fastmm={"algo_used": 2, "algo_name": "smirnov", "tensor_rank": 40,
                           "total_ms": 0.01, "total_workspace_bytes": 64, "peak_scratch_bytes": 32,
                           "group_batch_slices": 2, "odd_slices_used": 36 if is_complex else 15,
                           "standard_slices_used": 0, "winograd_slices_used": 0 if is_complex else 1})
    elif op == "solve_mxp":
        stage = config["stage"]
        element = 16 if config["dtype"] == "complex" else 8
        row.update(
            trailing_backend_option=1,
            s_source=bench.MXP_S_SOURCE if stage != 1 else "not applicable",
            result={"info": 0, "a_unchanged": True, "sha256": "f" * 64, "native_hpl": 0.0003,
                    "hpl_by_rhs": [0.0004] * config["rhs"]},
            solver={"stage_used": stage, "escalate_reason": 0 if stage == 1 else 5,
                    "stage1_prec_used": {"fp16": 1, "bf16": 2}.get(row["route"]["precision"], 0),
                    "escalated_1_to_2": 0, "escalated_2_to_3": 0, "final_hpl_err": 0.0003,
                    "gpu_trailing_ms": 0.001, "total_ms": 0.01, "gpu_3m_calls": 1,
                    "stage1_factor_ms": 0.006 if stage == 1 else 0,
                    "stage1_krylov_ms": 0.003 if stage == 1 else 0,
                    "stage2_ms": 0.009 if stage == 2 else 0, "stage3_ms": 0.009 if stage == 3 else 0},
            factor_storage_bytes=element * config["n"] ** 2 // (4 if stage == 1 else 1),
            workspace_source="estimated factor storage only, excludes panel and IR scratch")
    else:
        row.update(workspace_peak_bytes=8, workspace_reserved_bytes=8, workspace_source="native Metal profile")
        if op == "batched":
            row["gemm_pso"] = "batched_prod_gemm_mod_u8_aligned"
    return row


def test_registry_covers_seven_families_and_missing_work_cannot_pass():
    configs = parity.gate_cases()
    assert len(configs) == len({config["id"] for config in configs}) == 42
    assert {c["operation"] for c in configs} == bench.IMPLEMENTED
    assert {config["family"] for config in configs} == {
        "batched_prepared_b", "dgemm", "fastmm", "sme_neon",
        "solve_stage1", "solve_stage23", "zgemm",
    }
    assert {(config["n"], config["s"]) for config in configs if config["family"] == "dgemm"} == {
        (4096, 14), (4096, 16), (8192, 14), (8192, 16),
    }
    assert not parity.has_full_coverage([])
    assert not parity.has_full_coverage([
        {"case": config, "status": "pass", "pairs": [{}] * 5} for config in configs
    ])
    rows = []
    for config in configs:
        sides = {name: sample(config, 100) for name in ("baseline", "candidate")}
        sides.update({name + "_prime": sample(config, 100) for name in ("baseline", "candidate")})
        pairs = [dict(sides, order=["baseline", "candidate"][::(-1) ** i]) for i in range(5)]
        rows.append(dict(case=config, status="pass", warmups=sides,
                         pairs=pairs, summary=parity.summarize_pairs(pairs)))
        if config["operation"] == "sme_neon":
            rows[-1]["sme_setup"] = deepcopy(sides)
    assert parity.has_full_coverage(rows)
    assert not parity.has_full_coverage(rows[:-1])
    assert not parity.has_full_coverage(rows[:-1] + [rows[0]])
    missing = deepcopy(rows)
    missing[0]["pairs"][0].pop("candidate_prime")
    assert not parity.paired_pass(missing)
    slow = deepcopy(rows)
    for pair in slow[0]["pairs"]:
        for side in ("baseline", "candidate"):
            pair[side]["elapsed_ns"] = 1_000_000_000
    # Identical slow timings give a perfect relative ratio but miss the absolute floor.
    assert parity.paired_pass(slow)
    assert not parity.has_full_coverage(slow)
    for below in parity.absolute_misses(slow).values():
        assert below == {"dgemm-4096-s14": {"required_tflops": 4.04, "median_tflops": 2 * 4096 ** 3 / 1e12}}
    assert sum(parity.absolute_floor(c) is not None for c in configs) == 20
    rows[-1]["pairs"][2]["candidate"]["solver"]["gpu_trailing_ms"] = 0
    assert not parity.has_full_coverage(rows)


def test_fraction_reference_real_complex_batched_and_coordinates():
    p = 2.0 ** -15
    a = np.array([[p, 2 * p], [-3 * p, p]])
    b = np.array([[p, p], [p, -p]])
    np.testing.assert_array_equal(
        bench._reference(a, b, ([0, 1], [0, 1])), np.array([3, -4]) * p**2
    )
    np.testing.assert_array_equal(
        bench._reference(a + 1j * a, b - 1j * b, ([0, 1], [0, 1])),
        np.array([6, -8]) * p**2,
    )
    np.testing.assert_array_equal(
        bench._reference(np.stack((a, -a)), np.stack((b, b)), ([0, 1], [0, 1], [0, 1])),
        np.array([3, 4]) * p**2,
    )
    indices = bench._sample_coordinates((3, 8, 8))
    assert len(set(zip(*indices))) == 64


def test_sample_requires_numerics_routes_and_pso_evidence():
    configs = {config["id"]: config for config in parity.gate_cases()}
    config = configs["batched-256x96"]
    row = sample(config, 100)
    row["gemm_pso"] = ""
    with pytest.raises(ValueError, match="wrong batched GEMM PSO"):
        bench.validate_sample(config, row)
    row["gemm_pso"] = "batched_prod_gemm_mod_u8_aligned"
    bench.validate_sample(config, row)
    row["result"]["mismatches"] = 1
    with pytest.raises(ValueError, match="numerical"):
        bench.validate_sample(config, row)

    config = configs["sme-neon-4096"]
    row = sample(config, 100)
    bench.validate_sample(config, row)
    for scheduler in ("uninit", "timing_fallback", "static"):
        bad = deepcopy(row)
        bad["sme_pool"]["scheduler"] = scheduler
        with pytest.raises(ValueError, match="scheduler"):
            bench.validate_sample(config, bad)
    row["workspace_peak_bytes"] = 0
    with pytest.raises(ValueError, match="workspace estimate"):
        bench.validate_sample(config, row)
    del row["workspace_peak_bytes"]
    row["route"]["backend"] = "accelerate"
    with pytest.raises(ValueError, match="unexpected route"):
        bench.validate_sample(config, row)

    config = configs["zgemm-8192-2m-s18"]
    row = sample(config, 100)
    row["route"]["algorithm"] = "4m"
    with pytest.raises(ValueError, match="unexpected route"):
        bench.validate_sample(config, row)

    config = configs["prepared-b-4096"]
    row = sample(config, 100)
    for name, value in (("workspace_peak_bytes", 0), ("host_bytes", 8)):
        with pytest.raises(ValueError, match=name):
            bench.validate_sample(config, dict(row, **{name: value}))
    packed = deepcopy(row)
    packed["packed_operands"]["a"] = True
    with pytest.raises(ValueError, match="packing"):
        parity.compare_outputs(row, packed)
    del row["workspace_peak_bytes"]
    with pytest.raises(ValueError, match="workspace_peak_bytes"):
        bench.validate_sample(config, row)


def test_gemm_rejects_unwritten_output_after_correct_warmup(monkeypatch):
    config = bench.diagnostic_cases()[0]
    previous = None

    def gemm(a, b, C, **options):
        nonlocal previous
        if previous is None:
            C[:] = a @ b
            previous = C
        return C, dict(backend_name="metal", actual_s=config["s"], precision_name="emulated_int8",
                       fell_back_nonfinite=False, packed_a=False, packed_b=False, packed_c=False,
                       profile=dict(native_total_ms=1, workspace_bytes=1, workspace_reserved_bytes=1))

    def context(self, config, stack):
        self.config, self.operation = config, config["operation"]
        self.ctx = SimpleNamespace(gemm=gemm, last_gemm_pso_name="")

    monkeypatch.setattr(bench.Workload, "__init__", context)
    work = bench.GemmWorkload(config, None)
    bench.validate_sample(config, work.sample())
    with pytest.raises(ValueError, match="numerical"):
        bench.validate_sample(config, work.sample())


@pytest.mark.parametrize("dtype", ["real", "complex_2m"])
def test_fastmm_requires_full_output_and_actual_fast_route(dtype):
    config = next(c for c in parity.gate_cases() if c["operation"] == "fastmm" and c["dtype"] == dtype)
    row = sample(config, 100)
    bench.validate_sample(config, row)
    for group, key, value in (
        ("result", "full_sha256", "a" * 64), ("standard_route", "backend", "cpu_neon"),
        ("fastmm", "odd_slices_used", 0), ("fastmm", "tensor_rank", 280), ("route", "algorithm", "auto"),
    ):
        bad = deepcopy(row)
        bad[group][key] = value
        with pytest.raises(ValueError):
            bench.validate_sample(config, bad)
    wino = deepcopy(row)
    wino["route"]["algorithm"] = "winograd"
    wino["fastmm"].update(algo_name="winograd", algo_used=1, tensor_rank=7, odd_slices_used=0,
                          winograd_slices_used=36 if dtype == "complex_2m" else 16)
    bench.validate_sample(config, wino)
    with pytest.raises(ValueError, match="algorithm"):
        parity.compare_outputs(row, wino)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_mxp_rejects_wrong_stage_precision_fallback_and_each_rhs(stage):
    config = next(c for c in parity.gate_cases()
                  if c.get("stage") == stage and c["dtype"] == "complex" and c["rhs"] == (16 if stage == 1 else 1))
    row = sample(config, 100)
    bench.validate_sample(config, row)
    for group, key, value in (
        ("solver", "stage_used", 0), ("solver", "stage1_prec_used", 3),
        ("solver", "escalated_2_to_3", 1), ("solver", "gpu_trailing_ms", 0),
        ("route", "requested_s", 42), ("result", "info", 1), ("result", "a_unchanged", False),
        ("result", "hpl_by_rhs", []), ("result", "native_hpl", float("nan")),
    ):
        bad = deepcopy(row)
        bad[group][key] = value
        with pytest.raises(ValueError):
            bench.validate_sample(config, bad)
    row["result"]["hpl_by_rhs"][-1] = 0.006
    with pytest.raises(ValueError, match="residual"):
        bench.validate_sample(config, row)


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_solver_inputs_and_independent_residual(dtype):
    config = bench.case("tiny", "solve_stage1", "solve_mxp", 64, None, dtype=dtype, factor="chol", rhs=16)
    a, b = bench.solver_inputs(config)
    assert a.flags.f_contiguous and b.flags.f_contiguous
    assert a.ctypes.data % bench.page_size() == 0 and b.ctypes.data % bench.page_size() == 0
    np.testing.assert_array_equal(a, a.conj().T)
    assert np.linalg.eigvalsh(a)[0] > 0
    x = np.ones_like(b)
    exact = a @ x
    norm_a = np.linalg.norm(a, np.inf)
    assert bench.hpl_by_rhs(a, exact, x, norm_a) == [0] * 16
    x[0, -1] += 1
    assert bench.hpl_by_rhs(a, exact, x, norm_a)[-1] > bench.HPL_TARGET
    assert bench._digest_arrays(a, b) == bench._digest_arrays(*bench.solver_inputs(config))


def test_solver_adapter_forwards_stage_and_moduli_to_native_call(monkeypatch):
    from metal_ozaki import _abi as mxp

    def no_context(self, config, stack):
        self.config = config
        self.ctx = SimpleNamespace(_require_open=lambda: 123)

    monkeypatch.setattr(bench.Workload, "__init__", no_context)
    monkeypatch.setenv("OZAKI_BUILD_DIR", ".")
    for c in parity.gate_cases():
        if c["operation"] != "solve_mxp":
            continue
        config = dict(c, n=16)
        stage, complex_input = config["stage"], config["dtype"] == "complex"
        family = "zmxp" if complex_input else "mxp"
        fields = sample(config, 100)["solver"]

        def init(ptr):
            assert isinstance(ptr._obj, mxp.ZMxpOptions if complex_input else mxp.MxpOptions)

        def solve(ctx, n, count, a, lda, b, ldb, options, info):
            opts = options._obj
            assert (ctx, n, count, lda, ldb) == (123, 16, c["rhs"], 16, 16)
            assert opts.solver_opts.trailing_backend == 1
            assert opts.stage1_prec == {1: 0, 2: 4, 3: 5}[stage]
            if stage in (2, 3):
                assert getattr(opts, f"stage{stage}_s") == c["s"]
            for name, value in fields.items():
                if hasattr(info._obj, name):
                    setattr(info._obj, name, value)
            return 0

        native = SimpleNamespace(**{f"ozaki_{family}_options_init": init,
                                    bench.expected_route(config)["algorithm"]: solve})
        monkeypatch.setattr(bench.ctypes, "CDLL", lambda path: native)
        work = bench.SolverWorkload(config, None)
        # With an identity coefficient matrix the stub's unchanged RHS is the solution.
        work.a.fill(0)
        np.fill_diagonal(work.a, 1)
        work.norm_a = 1
        work.input_sha256 = bench._digest_arrays(work.a, work.b)
        actual = work.sample()
        assert actual["route"]["requested_s"] == c["s"] and "s" not in actual["route"]
        if stage > 1:
            assert "no actual_s" in actual["s_source"]
        bench.validate_sample(config, actual)


@pytest.mark.parametrize(("candidate_ns", "count", "verdict", "case_id"), [
    (95, 5, "pass", "dgemm-8192-s16"),
    (95, 5, "pass", "fastmm-complex_2m-16384-performance"),
    (100, 15, "noise_control", "sme-neon-4096"),
    (101, 15, "requires_baseline_noise_control", "dgemm-8192-s16"),
    (107, 15, "regression", "dgemm-8192-s16"),
])
def test_protocol_runs_five_or_all_fifteen_and_keeps_ab_ba_order(
    tmp_path, monkeypatch, candidate_ns, count, verdict, case_id
):
    config = next(c for c in parity.gate_cases() if c["id"] == case_id)
    sides = [
        parity.Side(name, tmp_path / name, "", tmp_path / name / "build", tmp_path / name)
        for name in ("baseline", "candidate")
    ]
    libraries = {side.name: {} for side in sides}
    seen = []

    @contextmanager
    def open_fake_worker(case_path, side):
        def receive(command=None):
            if command in ("sample", "prime"):
                seen.append((side.name, command))
                ns = candidate_ns if side.name == "candidate" else 100
                if command == "prime" and side.name == "candidate":
                    ns *= 3  # Save it but never include it in the ratio.
                return {"event": "sample", "sample": sample(config, ns)}
            return {
                "schema": bench.SCHEMA, "event": "ready", "case": config,
                "package": str(side.root / parity.WRAPPERS / "metal_ozaki" / "__init__.py"),
                "shader_dir": str(side.root / parity.SHADERS),
                "libraries": {}, "input_sha256": "e" * 64, "python": sys.version,
                "environment": {
                    "device": "Apple M5 Pro", "max_safe_k_block": 65536,
                    "int8_lowbit_exact_gt24": True, "profile": config["profile"],
                    "process_profile": config["profile"], "numpy_version": "2",
                },
            }
        yield receive

    monkeypatch.setattr(parity, "open_worker", open_fake_worker)
    row = {"case": config, "workers": {}, "warmups": {}, "pairs": []}
    parity.measure_case(config, tmp_path / "case.json", sides, libraries, row, False,
                        noise_control=verdict == "noise_control")
    assert len(row["pairs"]) == count
    assert row["status"] == verdict
    assert row["summary"]["median_ratio"] == 100 / candidate_ns
    timed = [name for name, command in seen if command == "sample"]
    warm_count = 4 if config["operation"] == "sme_neon" else 2
    assert timed[:warm_count] == ["baseline", "candidate"] * (warm_count // 2)
    assert timed[warm_count:warm_count + 4] == ["baseline", "candidate", "candidate", "baseline"]
    assert len(timed) == warm_count + 2 * count
    if verdict == "noise_control":
        assert "paired_pass" not in row and row["sme_setup"]["baseline"]["sme_pool"]["scheduler"] == "timing"
    assert seen[warm_count:] == [(name, op) for name in timed[warm_count:] for op in ("prime", "sample")]
    if config["operation"] == "fastmm":
        assert row["required_tflops"] == 6.60 and row["absolute_pass"] and row["paired_pass"]
    row["pairs"][0]["order"].reverse()
    with pytest.raises(ValueError, match="AB/BA"):
        parity.summarize_pairs(row["pairs"])


def test_worker_rejects_resolving_mixed_version_images(tmp_path):
    side = parity.Side("candidate", tmp_path, "", tmp_path / "build", tmp_path / "results")
    config = bench.diagnostic_cases()[0]
    libraries = {str(side.build / name): "e" * 64 for name in bench.LIBRARIES}
    reply = {
        "schema": bench.SCHEMA, "event": "ready", "case": config, "python": sys.version,
        "package": str(side.root / parity.WRAPPERS / "metal_ozaki" / "__init__.py"),
        "shader_dir": str(side.root / parity.SHADERS), "libraries": libraries,
        "input_sha256": "e" * 64,
        "environment": {
            "device": "Apple M2", "max_safe_k_block": 1024, "int8_lowbit_exact_gt24": False,
            "profile": config["profile"], "process_profile": config["profile"], "numpy_version": "2",
        },
    }
    parity.validate_worker(config, side, libraries, reply)
    for field in ("package", "shader_dir", "libraries"):
        bad = deepcopy(reply)
        bad[field] = "injected wrong version"
        with pytest.raises(ValueError, match=field):
            parity.validate_worker(config, side, libraries, bad)
    bad = deepcopy(reply)
    bad["environment"]["process_profile"] = "performance"
    with pytest.raises(ValueError, match="profile mismatch"):
        parity.validate_worker(config, side, libraries, bad)


def _m5_snapshot():
    fingerprint = {
        "cpu_brand": "Apple M5 Pro", "mem_bytes": 64 << 30,
        "clang_version": "clang", "sdk_version": "27.2", "macos_version": "27.3", "macos_build": "27",
        "metal": {
            "name": "Apple M5 Pro", "available": True, "registry_id": 17, "apple10": 1, "metal4": 1,
            "power_source": "AC Power", "thermal_state": "nominal", "low_power_mode": False,
        },
    }
    return {
        "fingerprint": fingerprint,
        "versions": {"baseline": fingerprint, "candidate": deepcopy(fingerprint)},
        "gpu_idle": {"returncode": 0, "gpu_active_residency_pct": [1.0, 0.1, 3.2]},
    }


def test_m5_preflight_requires_idle_telemetry_hardware_power_thermal():
    snapshot = _m5_snapshot()
    parity.validate_m5_host(snapshot)
    for field, value, text in [
        ("name", "Apple M2", "M5 Pro"), ("apple10", 0, "Apple10"),
        ("power_source", "Battery Power", "AC power"), ("thermal_state", "fair", "thermal"),
        ("low_power_mode", True, "low power mode"),
    ]:
        bad = deepcopy(snapshot)
        bad["fingerprint"]["metal"][field] = value
        with pytest.raises(ValueError, match=text):
            parity.validate_m5_host(bad)
    for values in ([], [1, 10, 0], [1, float("nan"), 0]):
        bad = deepcopy(snapshot)
        bad["gpu_idle"]["gpu_active_residency_pct"] = values
        with pytest.raises(ValueError, match="idle GPU"):
            parity.validate_m5_host(bad)
    with pytest.raises(ValueError, match="invalid JSON constant"):
        parity.strict_json('{"elapsed_ns": NaN}')


def test_unprivileged_gpu_counter_distinguishes_idle_busy_and_missing(monkeypatch):
    monkeypatch.setattr(parity.os, "geteuid", lambda: 501)
    monkeypatch.setattr(parity.time, "sleep", lambda delay: None)
    output = iter(['"Device Utilization %"=0', '"Device Utilization %"=6',
                   '"Device Utilization %"=1', '"not an activity counter"=0'])

    def read(command, **kwargs):
        assert command[0] == "/usr/sbin/ioreg"
        return next(output)

    monkeypatch.setattr(parity.subprocess, "check_output", read)
    record = parity.gpu_idle_snapshot()
    assert record["gpu_utilization_pct"] == [0, 6, 1]
    assert "gpu_active_residency_pct" not in record
    assert record["powermetrics_unavailable"] == "unprivileged process"
    missing = parity.gpu_idle_snapshot()
    assert missing["returncode"] and "found 0" in missing["reason"]


def test_sme_threads_and_slab_estimates_are_not_process_rss():
    for n, slots in ((4096, 144), (8192, 72)):
        model = bench.sme_workspace(n, 3, 15)
        assert model["slot_bytes"] == slots * 128
        assert model["estimated_bytes"] == (192 << 20) + slots * 128 + 18 * 688128
        with pytest.raises(ValueError):
            bench.sme_workspace(n, 0, 18)


def test_preflight_retains_rejected_windows_and_never_retries_bad_telemetry(monkeypatch):
    busy, quiet = _m5_snapshot(), _m5_snapshot()
    busy["gpu_idle"]["gpu_active_residency_pct"][1] = 5.01
    quiet["gpu_idle"]["gpu_active_residency_pct"][0] = 5.0
    bad = _m5_snapshot()
    bad["gpu_idle"]["returncode"] = 1
    power = _m5_snapshot()
    power["fingerprint"]["metal"]["power_source"] = "Battery Power"
    snapshots = iter([busy, quiet, bad, power, busy])
    monkeypatch.setattr(parity, "host_snapshot", lambda *_: deepcopy(next(snapshots)))
    monkeypatch.setattr(parity.time, "sleep", lambda _: None)
    before = parity.preflight((), False, None)
    parity.validate_m5_host(before)
    assert before["busy_windows"] == [busy] and before["gpu_idle"] == quiet["gpu_idle"]
    assert parity.preflight((), False, None) == bad
    assert parity.preflight((), False, None) == power
    assert parity.preflight((), True, None) == busy

    monkeypatch.setattr(parity, "host_snapshot", lambda *_: deepcopy(busy))
    expired = parity.preflight((), False, None)
    assert len(expired["busy_windows"]) == 20
    with pytest.raises(parity.GpuBusy):
        parity.validate_m5_host(expired)


def test_busy_gpu_cannot_hide_invalid_candidate_or_toolchain(monkeypatch):
    for field, value, error in (("power_source", "Battery Power", "AC power"),
                                ("thermal_state", "fair", "thermal"),
                                ("registry_id", 18, "physical device"),
                                ("sdk_version", "unknown", "sdk_version")):
        bad = _m5_snapshot()
        bad["gpu_idle"]["gpu_active_residency_pct"][1] = 6.0
        candidate = bad["versions"]["candidate"]
        target = candidate if field in candidate else candidate["metal"]
        target[field] = value
        snapshots = iter((bad, _m5_snapshot()))
        monkeypatch.setattr(parity, "host_snapshot", lambda *_: next(snapshots))
        monkeypatch.setattr(parity.time, "sleep", lambda _: pytest.fail("unexpected retry"))
        before = parity.preflight((), False, None)
        with pytest.raises(ValueError, match=error):
            parity.validate_m5_host(before)


@pytest.mark.parametrize("profile", bench.PROFILES)
def test_fastmm_releases_operands_only_between_pairs(monkeypatch, profile):
    config = bench.case("tiny", "fastmm", "fastmm", 16, 18, dtype="complex_2m", profile=profile)
    calls = []

    def product(a, b, C, **options):
        np.matmul(a, b, out=C)
        if options["algo"] == "2m":
            return C, dict(backend_name="metal", precision_name="emulated_int8", actual_s=18,
                           algo_name="2m", fell_back_nonfinite=False)
        calls.append((id(a), id(b), id(C)))
        return C, sample(config, 100)["fastmm"]

    def context(self, config, stack):
        self.config, self.operation = config, config["operation"]
        self.ctx = SimpleNamespace(zgemm=product, gemm_fastmm=product, trim_workspace=lambda: None)

    monkeypatch.setattr(bench.Workload, "__init__", context)
    work = bench.GemmWorkload(config, None)
    for _ in range(2):
        assert work.a is work.b is work.c is None
        prime = work.sample(retain=True)
        assert work.c is not None
        timed = work.sample()
        assert calls[-1] == calls[-2]
        assert work.a is work.b is work.c is None
        assert prime["result"] == timed["result"]
        bench.validate_sample(config, timed)
    work.input_sha256 = "0" * 64
    with pytest.raises(ValueError, match="regenerated"):
        work.sample()
