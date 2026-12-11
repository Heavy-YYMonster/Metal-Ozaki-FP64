import json

from run_phase2_acceptance import phase0_comparison


def test_phase0_reference_is_shape_device_and_build_specific(tmp_path):
    fp = {"cpu_brand": "Apple M2", "mem_bytes": 24 * 1024**3,
          "macos_build": "sample", "clang_version": "sample"}
    data = {"device": "Apple M2", "fingerprint": fp,
            "gate2_single_mod_4096": {"raw_tops": 2.7, "mod_u8_tops": 2.5}}
    path = tmp_path / "phase0.json"
    assert phase0_comparison(data, path)["passed"] is None
    rows = [{"M": 4096, "N": 4096, "K": 4096, "tops": 3},
            {"M": 4096, "N": 4096, "K": 128, "tops": 4}]
    archive = {"fingerprint": dict(fp), "matmul2d": {"device": "Apple M2", "kernels": [
        {"name": "int8_nt_sample", "verified": True, "sweeps": rows}]}}
    path.write_text(json.dumps(archive))
    gate = phase0_comparison(data, path)
    assert gate["passed"] and gate["ratio"] == 0.9
    assert gate["mod_u8_ratio"] == 2.5 / 3
    data["gate2_single_mod_4096"]["raw_tops"] = 1.2
    assert phase0_comparison(data, path)["passed"] is False
    archive["fingerprint"]["macos_build"] = "different"
    path.write_text(json.dumps(archive))
    assert phase0_comparison(data, path)["passed"] is None


def test_phase0_reference_checks_gpu_cores_provenance_and_sweep_status(tmp_path):
    fp = {
        "cpu_brand": "Apple M5 Pro",
        "mem_bytes": 64 * 1024**3,
        "macos_build": "26C5047e",
        "sdk_version": "27.2",
        "clang_version": "clang-21",
        "metal": {"name": "Apple M5 Pro", "gpu_core_count": 20},
    }
    data = {
        "device": "Apple M5 Pro",
        "fingerprint": fp,
        "gate2_single_mod_4096": {"raw_tops": 19.0, "mod_u8_tops": 18.0},
    }
    path = tmp_path / "m5_phase0_results.json"

    # Wrong GPU core count with same RAM and device name MUST be rejected.
    wrong_cores = {
        "fingerprint": {**fp, "metal": {"name": "Apple M5 Pro", "gpu_core_count": 16}},
        "matmul2d": {
            "device": "Apple M5 Pro",
            "kernels": [{"name": "int8_nt", "verified": True, "sweeps": [
                {"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.8, "tops": 20.0}
            ]}],
        },
    }
    path.write_text(json.dumps(wrong_cores), encoding="utf-8")
    assert phase0_comparison(data, path)["passed"] is None

    # Archive missing metal.gpu_core_count when current provides it MUST be rejected.
    no_metal = {
        "fingerprint": {k: v for k, v in fp.items() if k != "metal"},
        "matmul2d": wrong_cores["matmul2d"],
    }
    path.write_text(json.dumps(no_metal), encoding="utf-8")
    assert phase0_comparison(data, path)["passed"] is None

    # Mismatched section_provenance for matmul2d MUST be rejected even if top-level fingerprint matches.
    stale_prov = {
        "fingerprint": fp,
        "section_provenance": {
            "matmul2d": {
                "fingerprint": {**fp, "metal": {"name": "Apple M5 Pro", "gpu_core_count": 16}},
                "git_sha": "oldsha",
                "quick": False,
            }
        },
        "matmul2d": wrong_cores["matmul2d"],
    }
    path.write_text(json.dumps(stale_prov), encoding="utf-8")
    assert phase0_comparison(data, path)["passed"] is None

    # Failed sweep row MUST be rejected even with positive numeric fields.
    failed_sweep = {
        "fingerprint": fp,
        "section_provenance": {"matmul2d": {"fingerprint": fp, "git_sha": "sha", "quick": False}},
        "matmul2d": {
            "device": "Apple M5 Pro",
            "kernels": [{"name": "int8_nt", "verified": True, "sweeps": [
                {"M": 4096, "N": 4096, "K": 4096, "status": "error", "median_ms": 1.5, "tops": 91.3, "error": "cb error"}
            ]}],
        },
    }
    path.write_text(json.dumps(failed_sweep), encoding="utf-8")
    assert phase0_comparison(data, path)["passed"] is None

    # Matching provenance + status="ok" sweep passes.
    good = {
        "fingerprint": fp,
        "section_provenance": {"matmul2d": {"fingerprint": fp, "git_sha": "sha", "quick": False}},
        "matmul2d": {
            "device": "Apple M5 Pro",
            "status": "ok",
            "kernels": [{"name": "int8_nt", "verified": True, "sweeps": [
                {"M": 4096, "N": 4096, "K": 4096, "status": "ok", "median_ms": 6.8, "tops": 20.0}
            ]}],
        },
    }
    path.write_text(json.dumps(good), encoding="utf-8")
    res = phase0_comparison(data, path)
    assert res["passed"] is True
    assert res["ratio"] == 19.0 / 20.0
