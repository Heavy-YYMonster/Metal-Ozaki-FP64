"""Isolated OpenBLAS loading, thread budget and idle-CPU regressions."""

from __future__ import annotations

import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

import pytest


def _sysctl(name: str) -> str:
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", name], text=True).strip()


def _thread_count() -> int:
    system = ct.CDLL(None)
    task = ct.c_uint.in_dll(system, "mach_task_self_").value
    threads = ct.POINTER(ct.c_uint)()
    count = ct.c_uint()
    system.task_threads.argtypes = [ct.c_uint, ct.POINTER(ct.POINTER(ct.c_uint)), ct.POINTER(ct.c_uint)]
    system.task_threads.restype = ct.c_int
    system.mach_port_deallocate.argtypes = [ct.c_uint, ct.c_uint]
    system.mach_port_deallocate.restype = ct.c_int
    system.mach_vm_deallocate.argtypes = [ct.c_uint, ct.c_uint64, ct.c_uint64]
    system.mach_vm_deallocate.restype = ct.c_int
    if system.task_threads(task, ct.byref(threads), ct.byref(count)) != 0:
        raise RuntimeError("task_threads failed")
    try:
        for port in threads[:count.value]:
            system.mach_port_deallocate(task, port)
    finally:
        system.mach_vm_deallocate(task, ct.cast(threads, ct.c_void_p).value, count.value * ct.sizeof(ct.c_uint))
    return count.value


def _dyld_openblas_images() -> list[str]:
    system = ct.CDLL(None)
    system._dyld_image_count.argtypes = []
    system._dyld_image_count.restype = ct.c_uint
    system._dyld_get_image_name.argtypes = [ct.c_uint]
    system._dyld_get_image_name.restype = ct.c_char_p
    images = [system._dyld_get_image_name(i) for i in range(system._dyld_image_count())]
    return [os.fsdecode(path) for path in images if path and "openblas" in Path(os.fsdecode(path)).name.lower()]


def _openblas_query(lib, name: str) -> int:
    fn = getattr(lib, f"scipy_{name}", None) or getattr(lib, name)
    fn.argtypes = []
    fn.restype = ct.c_int
    return fn()


def _idle_cpu() -> float:
    start = resource.getrusage(resource.RUSAGE_SELF)
    time.sleep(0.5)
    stop = resource.getrusage(resource.RUSAGE_SELF)
    return ((stop.ru_utime - start.ru_utime) + (stop.ru_stime - start.ru_stime)) * 1000.0


def _performance_topology() -> tuple[int, bool]:
    cores = int(_sysctl("hw.perflevel0.physicalcpu"))
    dual = _sysctl("hw.perflevel0.name") == "Super" and _sysctl("hw.perflevel1.name") == "Performance"
    if dual:
        cores += int(_sysctl("hw.perflevel1.physicalcpu"))
    return cores, dual and int(_sysctl("hw.nperflevels")) == 2


def _probe_openblas_budget() -> dict:
    import metal_ozaki

    native = metal_ozaki.lib()
    path = native.ozaki_cpu_openblas_resolved_path()
    if not path:
        raise RuntimeError("OpenBLAS provider did not load")
    blas = ct.CDLL(os.fsdecode(path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    cores, no_efficiency_tier = _performance_topology()
    return {
        "native_budget": _openblas_query(native, "ozaki_cpu_resource_thread_budget"),
        "openblas_threads": _openblas_query(blas, "openblas_get_num_threads"),
        "p_cores": cores,
        "no_efficiency_tier": no_efficiency_tier,
    }


def _probe(mode: str) -> dict:
    if mode == "openblas-budget":
        return _probe_openblas_budget()

    import numpy as np

    images_before = _dyld_openblas_images()
    threads_before = _thread_count()
    import metal_ozaki

    with metal_ozaki.MetalContext() as ctx:
        images_at_create = _dyld_openblas_images()
        threads_at_create = _thread_count()
        if mode == "idle":
            idle_ms = _idle_cpu()
            a = np.eye(16)
            c = ctx.gemm(a, a, backend="metal")
            np.testing.assert_array_equal(c, a)
            return {
                "threads_before": threads_before,
                "threads_at_create": threads_at_create,
                "images_before": images_before,
                "images_at_create": images_at_create,
                "images_after_metal": _dyld_openblas_images(),
                "scipy_imported": "scipy_openblas32" in sys.modules,
                "idle_cpu_ms": idle_ms,
            }

        n = 512
        rows = np.arange(n, dtype=np.float64) % 7
        cols = np.arange(n, dtype=np.float64) % 5
        a = np.broadcast_to(rows[:, None], (n, n)).copy()
        b = np.broadcast_to(cols[None, :], (n, n)).copy()
        expected = n * rows[:, None] * cols[None, :]
        samples = []
        for run in range(13):
            start = time.perf_counter_ns()
            result, info = ctx.gemm(a, b, auto_min_flops=1 << 40, return_info=True)
            if run >= 4:
                samples.append((time.perf_counter_ns() - start) / 1e6)
        np.testing.assert_array_equal(result, expected)
        native = metal_ozaki.lib()
        path = native.ozaki_cpu_openblas_resolved_path()
        if not path:
            raise RuntimeError("OpenBLAS fallback did not load")
        blas = ct.CDLL(os.fsdecode(path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        from metal_ozaki.cli import _apple_performance_core_count

        p_cores, no_efficiency_tier = _performance_topology()
        return {
            "backend": info["backend_name"],
            "threads_at_create": threads_at_create,
            "threads_after_fallback": _thread_count(),
            "openblas_threads": _openblas_query(blas, "openblas_get_num_threads"),
            "openblas_parallel": _openblas_query(blas, "openblas_get_parallel"),
            "p_cores": p_cores,
            "no_efficiency_tier": no_efficiency_tier,
            "doctor_cores": _apple_performance_core_count(),
            "device": _sysctl("machdep.cpu.brand_string"),
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
            "images_after_fallback": _dyld_openblas_images(),
            "scipy_imported": "scipy_openblas32" in sys.modules,
        }


def _isolated_probe(mode: str, **thread_env: str) -> dict:
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        pytest.skip("Apple Silicon thread accounting")
    if importlib.util.find_spec("scipy_openblas32") is None:
        pytest.skip("scipy_openblas32 is required for the pthreads regression")
    if mode != "openblas-budget":
        from metal_ozaki._abi import metal_lib

        try:
            metal_available = bool(metal_lib().ozaki_metal_is_available())
        except (OSError, FileNotFoundError):
            metal_available = False
        if not metal_available:
            pytest.skip("Metal runtime is required for context and fallback tests")

    env = os.environ.copy()
    for name in (
        "OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS", "OZAKI_CPU_MAX_THREADS",
        "OZAKI_RESOURCE_PROFILE",
        "OZAKI_OPENBLAS_DYLIB", "OPENBLAS_DYLIB", "OZAKI_BACKEND", "OZAKI_AUTO_MIN_FLOPS",
        "DYLD_INSERT_LIBRARIES", "DYLD_FORCE_FLAT_NAMESPACE",
    ):
        env.pop(name, None)
    env.update(OZAKI_AUTO_FALLBACK_CPU="openblas", **thread_env)
    module_dir = str(Path(__file__).resolve().parents[2] / "wrappers" / "python")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (module_dir, env.get("PYTHONPATH")) if p)
    completed = subprocess.run(
        [sys.executable, "-O", str(Path(__file__).resolve()), mode],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    return json.loads(completed.stdout)


def test_discover_openblas_from_spec_without_import(monkeypatch, tmp_path):
    from metal_ozaki import _abi as _lib

    module = tmp_path / "scipy_openblas32"
    library_dir = module / "lib"
    library_dir.mkdir(parents=True)
    marker = module / "imported"
    (module / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError('unexpected import')\n"
    )
    ilp64 = library_dir / "libscipy_openblas64.dylib"
    ilp64.touch()
    (library_dir / "libscipy_openblas_0.dylib").symlink_to(ilp64)
    expected = library_dir / "libscipy_openblas_z.dylib"
    expected.touch()
    monkeypatch.delitem(sys.modules, "scipy_openblas32", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))

    assert _lib._discover_scipy_openblas_dylib() == str(expected)
    assert "scipy_openblas32" not in sys.modules
    assert not marker.exists()


def test_openblas_is_lazy_and_idle_metal_context_uses_less_than_50_ms_cpu():
    report = _isolated_probe("idle", OMP_NUM_THREADS="64")
    assert report["images_at_create"] == report["images_before"], report
    assert report["images_after_metal"] == report["images_before"], report
    assert not report["scipy_imported"]
    assert report["idle_cpu_ms"] < 50.0, report


def test_pthreads_openblas_ignores_omp_num_threads_and_retains_512_latency():
    default = _isolated_probe("openblas")
    omp = _isolated_probe("openblas", OMP_NUM_THREADS="64")
    for observed in (default, omp):
        assert observed["backend"] == "openblas", observed
        assert observed["openblas_parallel"] == 1, observed
        expected_threads = (
            max(1, observed["p_cores"] - 4)
            if observed["no_efficiency_tier"]
            else observed["p_cores"]
        )
        assert observed["openblas_threads"] == expected_threads, observed
        assert observed["doctor_cores"] == observed["p_cores"], observed
        assert not observed["scipy_imported"]
    if default["device"] == "Apple M2":
        assert omp["median_ms"] < 2 * default["median_ms"], (default, omp)


@pytest.mark.parametrize(("requested", "expected"), [("8", 2), ("1", 1)])
def test_cpu_budget_caps_openblas_and_preserves_a_lower_request(requested, expected):
    report = _isolated_probe(
        "openblas", OZAKI_CPU_MAX_THREADS="2", OPENBLAS_NUM_THREADS=requested, OMP_NUM_THREADS="64",
    )
    assert report["backend"] == "openblas", report
    assert report["openblas_parallel"] == 1, report
    assert report["openblas_threads"] == expected, report
    assert not report["scipy_imported"]


@pytest.mark.parametrize("profile", ["performance", "balanced", "background"])
def test_resource_profile_applies_to_first_openblas_load(profile):
    report = _isolated_probe("openblas-budget", OZAKI_RESOURCE_PROFILE=profile)
    cores = report["p_cores"]
    budget = {
        "performance": cores,
        "balanced": max(1, cores - 4) if report["no_efficiency_tier"] else cores,
        "background": (cores + 1) // 2,
    }[profile]
    assert report["native_budget"] == report["openblas_threads"] == budget


def test_explicit_cpu_budget_only_narrows_background_for_openblas():
    report = _isolated_probe(
        "openblas-budget", OZAKI_RESOURCE_PROFILE="background", OZAKI_CPU_MAX_THREADS="3",
    )
    assert report["native_budget"] == report["openblas_threads"] == min(3, (report["p_cores"] + 1) // 2)


def test_doctor_reports_openmp_and_unbounded_threads(monkeypatch):
    from metal_ozaki import cli

    monkeypatch.delenv("OZAKI_RESOURCE_PROFILE", raising=False)
    monkeypatch.setattr(cli, "_apple_performance_core_count", lambda: 4)
    monkeypatch.setattr(cli, "_native_resource_budget", lambda: 4)
    monkeypatch.setattr(cli, "_loaded_openblas_threading", lambda _path: "openmp")
    monkeypatch.setenv("OZAKI_CPU_MAX_THREADS", "2")
    monkeypatch.setenv("OMP_NUM_THREADS", "64,2")
    report = cli._cpu_thread_report("libopenblas.dylib")
    assert report["apple_performance_cores"] == 4
    assert report["effective_budget"] == 2
    assert report["openblas_threading"] == "openmp"
    assert len(report["warnings"]) == 2

    for invalid in ("1_0", "２", "2 "):
        monkeypatch.setenv("OZAKI_CPU_MAX_THREADS", invalid)
        assert cli._cpu_thread_report("libopenblas.dylib")["effective_budget"] == 4


if __name__ == "__main__":
    print(json.dumps(_probe(sys.argv[1]), allow_nan=False))
