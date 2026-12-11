from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from metal_ozaki import _metal_profile as profile_abi
from metal_ozaki import cli, metal, zgemm as zgemm_abi


@pytest.mark.parametrize(
    ("explicit", "inherited", "expected"),
    [
        (None, None, "balanced"),
        (None, "performance", "performance"),
        (None, "balanced", "balanced"),
        (None, "background", "background"),
        (None, "invalid", "balanced"),
        ("performance", "balanced", "performance"),
        ("balanced", "background", "balanced"),
        ("background", "performance", "background"),
    ],
)
def test_context_selects_metal_policy_without_mutating_process(
    monkeypatch, explicit, inherited, expected,
):
    if inherited is None:
        monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
    else:
        monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", inherited)
    created, destroyed = [], []

    def create(tile, profile, err, capacity):
        created.append((tile, profile, capacity))
        return 7

    library = SimpleNamespace(
        ozaki_metal_create_with_resource_profile=create,
        ozaki_metal_destroy=destroyed.append,
    )
    monkeypatch.setattr(metal, "metal_lib", lambda: library)
    with metal.MetalContext(profile=explicit) as ctx:
        assert ctx.profile == expected
        assert created == [(0, expected.encode("ascii"), 2048)]
        assert metal.os.environ.get("OZAKI_RESOURCE_PROFILE") == inherited
    assert destroyed == [7]


@pytest.mark.parametrize(("value", "error"), [("quiet", ValueError), (True, TypeError)])
def test_context_rejects_bad_profile_before_loading_metal(monkeypatch, value, error):
    monkeypatch.setattr(metal, "metal_lib", lambda: pytest.fail("loaded Metal before validation"))
    with pytest.raises(error, match="profile"):
        metal.MetalContext(profile=value)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--polite"], "balanced"),
        (["--performance"], "performance"),
        (["--profile", "background"], "background"),
        ([], "balanced"),
    ],
)
def test_run_resource_profile_updates_only_child(monkeypatch, capsys, tmp_path, flags, expected):
    dylib = tmp_path / "libmetal_ozaki_interpose_accelerate.dylib"
    dylib.touch()
    monkeypatch.setattr(cli, "_resolve_target", lambda target, env: ("accelerate", dylib))
    monkeypatch.setattr(cli, "find_shader_dir", lambda *_: Path("/shaders"))
    monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", "balanced")
    monkeypatch.setenv("OZAKI_CPU_MAX_THREADS", "2")
    assert cli.main_run([*flags, "--dry-run", "--", "echo", "hello"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["OZAKI_RESOURCE_PROFILE"] == expected
    assert metal.os.environ["OZAKI_RESOURCE_PROFILE"] == "balanced"
    env, _, _ = cli.build_interpose_env(profile=expected)
    assert env["OZAKI_CPU_MAX_THREADS"] == "2"


def test_run_performance_flag_from_unset_env(monkeypatch, capsys, tmp_path):
    dylib = tmp_path / "libmetal_ozaki_interpose_accelerate.dylib"
    dylib.touch()
    monkeypatch.setattr(cli, "_resolve_target", lambda target, env: ("accelerate", dylib))
    monkeypatch.setattr(cli, "find_shader_dir", lambda *_: Path("/shaders"))
    monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)

    assert cli.main_run(["--performance", "--dry-run", "--", "echo", "hello"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["OZAKI_RESOURCE_PROFILE"] == "performance"
    assert "OZAKI_RESOURCE_PROFILE" not in metal.os.environ

    assert cli.main_run(["--dry-run", "--", "echo", "hello"]) == 0
    inherited = json.loads(capsys.readouterr().out)
    assert inherited["OZAKI_RESOURCE_PROFILE"] is None


@pytest.mark.parametrize(
    ("flags", "conflict_fragment"),
    [
        (["--polite", "--profile", "background"], "not allowed with argument --polite"),
        (["--performance", "--polite"], "not allowed with argument --performance"),
        (["--performance", "--profile", "balanced"], "not allowed with argument --performance"),
        (["--profile", "background", "--performance"], "not allowed with argument --profile"),
    ],
)
def test_run_rejects_conflicting_profile_flags(monkeypatch, capsys, flags, conflict_fragment):
    monkeypatch.setattr(cli, "_resolve_target", lambda *_: pytest.fail("resolved conflicting profiles"))
    with pytest.raises(SystemExit) as error:
        cli.main_run([*flags, "--dry-run", "--", "echo"])
    assert error.value.code == 2
    assert conflict_fragment in capsys.readouterr().err


def test_build_interpose_env_rejects_invalid_profile_before_resolving_target(monkeypatch):
    monkeypatch.setattr(cli, "_resolve_target", lambda *_: pytest.fail("resolved invalid profile"))
    with pytest.raises(ValueError, match="profile"):
        cli.build_interpose_env(profile="invalid")


def test_doctor_reports_the_policy_budget_and_pressure(monkeypatch):
    monkeypatch.setattr(cli, "_apple_performance_core_count", lambda: 18)
    monkeypatch.setattr(cli, "_native_resource_budget", lambda: 14)
    monkeypatch.delenv("OZAKI_CPU_MAX_THREADS", raising=False)
    monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "15")
    default_report = cli._cpu_thread_report(None)
    assert default_report["resource_profile"] == "balanced"
    assert default_report["effective_budget"] == 14
    assert default_report["memory_pressure_policy"] == "warn_and_critical"
    assert any("budget of 14" in warning for warning in default_report["warnings"])

    monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", "balanced")
    report = cli._cpu_thread_report(None)
    assert report["resource_profile"] == "balanced"
    assert report["effective_budget"] == 14
    assert report["memory_pressure_policy"] == "warn_and_critical"
    assert any("budget of 14" in warning for warning in report["warnings"])
    monkeypatch.setenv("OZAKI_CPU_MAX_THREADS", "3")
    assert cli._cpu_thread_report(None)["effective_budget"] == 3
    monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", "performance")
    assert cli._cpu_thread_report(None)["memory_pressure_policy"] == "critical"


def test_legacy_dylib_fallback_allows_default_and_performance_only(monkeypatch):
    created, destroyed = [], []
    legacy_lib = SimpleNamespace(
        ozaki_metal_create=lambda tile, err, cap: (created.append(tile) or 11),
        ozaki_metal_destroy=destroyed.append,
    )
    monkeypatch.setattr(metal, "metal_lib", lambda: legacy_lib)

    # Implicit default (unset, empty, invalid, or performance env) falls back to legacy
    # ozaki_metal_create() and honestly reports "performance".
    for env_val in (None, "", "invalid", "performance"):
        if env_val is None:
            monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
        else:
            monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", env_val)
        with metal.MetalContext() as ctx:
            assert ctx.profile == "performance"
            assert profile_abi.estimate_timeline_capacity(
                8192, 8192, 8192, resource_profile=ctx.profile
            ) == 288

    # Explicit profile="performance" succeeds even if env asks for balanced/background.
    for env_val in (None, "balanced", "background"):
        if env_val is None:
            monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
        else:
            monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", env_val)
        with metal.MetalContext(profile="performance") as ctx:
            assert ctx.profile == "performance"

    assert created == [0] * 7
    assert destroyed == [11] * 7

    # Explicit balanced/background (via arg or env) MUST raise RuntimeError on legacy dylib.
    monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
    with pytest.raises(RuntimeError, match="updated libmetal_ozaki.dylib"):
        metal.MetalContext(profile="balanced")
    with pytest.raises(RuntimeError, match="updated libmetal_ozaki.dylib"):
        metal.MetalContext(profile="background")

    for env_val in ("balanced", "background"):
        monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", env_val)
        with pytest.raises(RuntimeError, match="updated libmetal_ozaki.dylib"):
            metal.MetalContext()


def test_estimate_timeline_capacity_respects_resource_profile(monkeypatch):
    for var in (
        "OZAKI_METAL_LARGE_BLOCK_DIM",
        "OZAKI_METAL_Z2M_LARGE_BLOCK_DIM",
        "OZAKI_Z2M_PANEL_ROWS",
        "OZAKI_RESOURCE_PROFILE",
    ):
        monkeypatch.delenv(var, raising=False)

    # At 8192^3, performance stays unblocked (288), while balanced/background trigger 3D blocking (1088).
    assert profile_abi.estimate_timeline_capacity(8192, 8192, 8192, resource_profile="performance") == 288
    assert profile_abi.estimate_timeline_capacity(8192, 8192, 8192, resource_profile="balanced") == 1088
    assert profile_abi.estimate_timeline_capacity(8192, 8192, 8192, resource_profile="background") == 1088
    assert profile_abi.estimate_timeline_capacity(8192, 8192, 8192) == 1088

    # At 5120^3 (> 4096, <= 8192), balanced and background expand for 3D blocking; performance does not.
    assert profile_abi.estimate_timeline_capacity(5120, 5120, 5120, resource_profile="performance") == 256
    assert profile_abi.estimate_timeline_capacity(5120, 5120, 5120, resource_profile="balanced") == 314
    assert profile_abi.estimate_timeline_capacity(5120, 5120, 5120, resource_profile="background") == 314

    # Explicit context profile takes precedence over process env var in both DGEMM and ZGEMM setup.
    monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", "performance")
    _, d_info = profile_abi.setup_gemm_options(
        8192, n=8192, k=8192, profile="fused", resource_profile="balanced",
    )
    _, z_info = zgemm_abi.setup_zgemm_options(
        8192, n=8192, k=8192, profile="fused", resource_profile="background",
    )
    assert d_info.profile.event_capacity == 1088
    assert z_info.profile.event_capacity == 1088

    # Explicit large-block env var overrides profile threshold as before.
    monkeypatch.setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "256")
    assert profile_abi.estimate_timeline_capacity(512, 512, 512, resource_profile="performance") == 256
    assert profile_abi.estimate_timeline_capacity(2048, 2048, 2048, resource_profile="performance") == 1088
