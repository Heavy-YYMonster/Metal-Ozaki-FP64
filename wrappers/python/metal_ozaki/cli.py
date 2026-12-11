"""Command-line helpers for Metal-Ozaki-FP64 (`metal-ozaki-doctor` and `metal-ozaki-run`)."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from ._lib import (
    _RESOURCE_PROFILES, _build_dir, _find_repo_root, _resolve_resource_profile, doctor, load_lib,
)

_INTERPOSE_DYLIB_NAMES = {
    "accelerate": "libmetal_ozaki_interpose_accelerate.dylib",
    "openblas": "libmetal_ozaki_interpose_openblas.dylib",
}


def _native_dir() -> Path:
    return Path(__file__).resolve().parent / "_native"


_UINT64_MAX = (1 << 64) - 1


def _is_in_repo_src(repo_root: Path) -> bool:
    return Path(__file__).resolve().is_relative_to((repo_root / "wrappers").resolve())


def _candidate_lib_dirs(env_map: dict[str, str] | None = None) -> list[Path]:
    dirs: list[Path] = []
    source_env = os.environ if env_map is None else env_map
    env_build = source_env.get("OZAKI_BUILD_DIR")
    if env_build:
        dirs.append(Path(env_build).resolve())
    repo_root = _find_repo_root()
    repo_build = repo_root / "build"
    native = _native_dir()
    if _is_in_repo_src(repo_root):
        dirs.extend((repo_build, native))
    else:
        dirs.extend((native, repo_build))

    unique: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def find_interpose_dylib(target: str, env_map: dict[str, str] | None = None) -> Path | None:
    """Locate `libmetal_ozaki_interpose_{accelerate,openblas}.dylib` if built or bundled."""
    if target not in _INTERPOSE_DYLIB_NAMES:
        raise ValueError(
            f"Unknown interpose target {target!r}; expected 'accelerate' or 'openblas'."
        )
    filename = _INTERPOSE_DYLIB_NAMES[target]
    for directory in _candidate_lib_dirs(env_map):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def find_shader_dir(
    dylib_path: Path | None = None,
    env_map: dict[str, str] | None = None,
) -> Path | None:
    """Locate the directory containing `ozaki_gemm_mpp.metal` and sibling `ozaki_metal_shared.h`."""
    candidates: list[Path] = []
    source_env = os.environ if env_map is None else env_map
    env_shader = source_env.get("OZAKI_SHADER_DIR")
    if env_shader:
        candidates.append(Path(env_shader).resolve())
    metal_path = source_env.get("OZAKI_METAL_DYLIB")
    library_dirs = []
    if metal_path and not metal_path.startswith("@") and os.path.dirname(metal_path):
        # Match the loader's search beside the path the caller chose, even for a symlink.
        library_dirs.append(Path(metal_path).absolute().parent)
    if dylib_path is not None:
        library_dirs.append(dylib_path.resolve().parent)
    for parent in library_dirs:
        candidates.append(parent / "shaders")
        candidates.append(parent.parent / "csrc" / "metal" / "shaders")
    repo_root = _find_repo_root()
    repo_shaders = repo_root / "csrc" / "metal" / "shaders"
    native_shaders = _native_dir() / "shaders"
    if _is_in_repo_src(repo_root):
        candidates.extend((repo_shaders, native_shaders))
    else:
        candidates.extend((native_shaders, repo_shaders))

    for cand in candidates:
        if (
            (cand / "ozaki_gemm_mpp.metal").is_file()
            and (cand.parent / "ozaki_metal_shared.h").is_file()
        ):
            return cand.resolve()
    return None


def detect_mlx_status() -> dict[str, object]:
    """Inspect MLX availability and optional compiled `_ozaki_mlx` extension status."""
    try:
        from . import mlx_ext

        doc = mlx_ext.doctor()
        ext_available = bool(doc.get("native_ext_available", False))
        ext_module = doc.get("native_ext_module")
        return {
            "mlx_installed": bool(doc.get("mlx_installed", False)),
            "mlx_version": doc.get("mlx_version"),
            "extension_available": ext_available,
            "extension_module": ext_module if isinstance(ext_module, str) else None,
            "fallback_available": bool(doc.get("fallback_available", False)),
            "mode": doc.get("mode"),
            "status": str(doc.get("status", "")),
        }
    except Exception:
        pass

    mlx_spec = importlib.util.find_spec("mlx")
    mlx_installed = mlx_spec is not None
    mlx_version: str | None = None
    if mlx_installed:
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            raw_ver = getattr(mx, "__version__", None)
            mlx_version = str(raw_ver) if raw_ver is not None else None
        except Exception:
            mlx_version = None

    # Probe compiled native extension module names ONLY (never the Python `metal_ozaki.mlx_ext` facade).
    ext_module: str | None = None
    for mod_name in ("metal_ozaki._ozaki_mlx", "_ozaki_mlx"):
        try:
            if importlib.util.find_spec(mod_name) is not None:
                ext_module = mod_name
                break
        except (ImportError, ValueError):
            continue

    if mlx_installed and ext_module is not None:
        status = "available (native _ozaki_mlx C++ Primitive)"
    elif mlx_installed:
        status = "mlx installed (metal_ozaki MLX extension not built)"
    else:
        status = "not installed (pip install 'metal-ozaki-fp64[mlx]')"

    return {
        "mlx_installed": mlx_installed,
        "mlx_version": mlx_version,
        "extension_available": ext_module is not None,
        "extension_module": ext_module,
        "fallback_available": False,
        "mode": "native_primitive" if (mlx_installed and ext_module is not None) else "not_installed",
        "status": status,
    }


def _apple_performance_core_count() -> int | None:
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        return None
    sysctl = ctypes.CDLL(None).sysctlbyname
    sysctl.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                      ctypes.c_void_p, ctypes.c_size_t]
    sysctl.restype = ctypes.c_int

    def read_count(key: bytes) -> int:
        value = ctypes.c_int()
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if sysctl(key, ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            return 0
        return max(value.value, 0)

    def read_name(key: bytes) -> bytes:
        value = ctypes.create_string_buffer(32)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if sysctl(key, value, ctypes.byref(size), None, 0) != 0:
            return b""
        return value.raw[:size.value]

    count = read_count(b"hw.perflevel0.physicalcpu")
    if not count:
        return read_count(b"hw.ncpu") or 1
    if (
        read_name(b"hw.perflevel0.name") == b"Super\0"
        and read_name(b"hw.perflevel1.name") == b"Performance\0"
    ):
        extra = read_count(b"hw.perflevel1.physicalcpu")
        if extra <= 0x7FFF_FFFF - count:
            count += extra
    return count


def _loaded_openblas_threading(path: object) -> str:
    noload = getattr(os, "RTLD_NOLOAD", None)
    if noload is None or not isinstance(path, str) or not path:
        return "unknown"
    try:
        lib = ctypes.CDLL(path, mode=noload | os.RTLD_LOCAL)
    except OSError:
        return "unknown"
    for symbol in ("scipy_openblas_get_parallel", "openblas_get_parallel"):
        query = getattr(lib, symbol, None)
        if query is not None:
            query.argtypes = []
            query.restype = ctypes.c_int
            return {0: "serial", 1: "pthreads", 2: "openmp"}.get(query(), "unknown")
    return "unknown"


def _positive_thread_count(text: str) -> int | None:
    digits = text.lstrip(" \t\n\r\v\f").removeprefix("+")
    if not digits.isascii() or not digits.isdecimal():
        return None
    try:
        count = int(digits)
    except ValueError:
        return None
    return count if 0 < count <= 0x7FFF_FFFF else None


def _native_resource_budget() -> int | None:
    try:
        query = getattr(load_lib(), "ozaki_cpu_resource_thread_budget", None)
    except (FileNotFoundError, OSError):
        return None
    if query is None:
        return None
    query.argtypes = []
    query.restype = ctypes.c_int
    budget = int(query())
    return budget if 0 < budget < 0x7FFF_FFFF else None


def _cpu_thread_report(openblas_path: object) -> dict[str, object]:
    p_cores = _apple_performance_core_count()
    profile = _resolve_resource_profile()
    budget = _positive_thread_count(os.environ.get("OZAKI_CPU_MAX_THREADS", ""))
    if budget is None:
        budget = p_cores if profile == "performance" else (_native_resource_budget() or p_cores)
    threading = _loaded_openblas_threading(openblas_path)
    omp = os.environ.get("OMP_NUM_THREADS")
    warnings: list[str] = []
    if threading == "openmp":
        warnings.append("OpenBLAS uses OpenMP and shares the host process with other CPU runtimes.")
    if budget is not None and omp:
        requested = [_positive_thread_count(value) for value in omp.split(",")]
        if any(value is None or value > budget for value in requested):
            warnings.append(f"OMP_NUM_THREADS={omp} exceeds the active CPU thread budget of {budget} or is invalid.")
    return {
        "resource_profile": profile,
        "memory_pressure_policy": "critical" if profile == "performance" else "warn_and_critical",
        "apple_performance_cores": p_cores,
        "effective_budget": budget,
        "openblas_threading": threading,
        "omp_num_threads": omp,
        "warnings": warnings,
    }


def collect_cli_doctor_report(print_base_report: bool = False) -> dict[str, object]:
    """Combine `metal_ozaki.doctor()` with interpose dylib discovery and MLX status."""
    report = dict(doctor(print_report=print_base_report))
    accel_dylib = find_interpose_dylib("accelerate")
    openblas_dylib = find_interpose_dylib("openblas")
    shader_dir = find_shader_dir(accel_dylib or openblas_dylib)
    mlx_info = detect_mlx_status()

    report["interpose"] = {
        "accelerate_dylib": str(accel_dylib) if accel_dylib else None,
        "openblas_dylib": str(openblas_dylib) if openblas_dylib else None,
        "shader_dir": str(shader_dir) if shader_dir else None,
        "native_dir": str(_native_dir()) if _native_dir().is_dir() else None,
    }
    report["mlx"] = mlx_info
    report["cpu_threads"] = _cpu_thread_report(report.get("openblas_resolved_path"))
    report["resource_profile"] = report["cpu_threads"]["resource_profile"]
    report["memory_pressure_policy"] = report["cpu_threads"]["memory_pressure_policy"]
    return report


def main_doctor(argv: list[str] | None = None) -> int:
    """Entrypoint for `metal-ozaki-doctor`."""
    parser = argparse.ArgumentParser(
        prog="metal-ozaki-doctor",
        description="Inspect Metal-Ozaki-FP64 runtime, interpose libraries, and MLX extension status.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict RFC 8259 JSON report instead of human-readable text.",
    )
    args = parser.parse_args(argv)

    if args.json:
        report = collect_cli_doctor_report(print_base_report=False)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0

    report = collect_cli_doctor_report(print_base_report=True)
    ip = report["interpose"]
    mlx = report["mlx"]
    threads = report["cpu_threads"]
    if not isinstance(ip, dict) or not isinstance(mlx, dict) or not isinstance(threads, dict):
        return 1
    lines = [
        f"Interpose (Accel):   {ip['accelerate_dylib'] or 'NOT FOUND'}",
        f"Interpose (OpenBLAS):{(' ' + str(ip['openblas_dylib'])) if ip['openblas_dylib'] else ' NOT FOUND'}",
        f"Metal Shaders:       {ip['shader_dir'] or 'NOT FOUND'}",
        f"MLX Extension:       {mlx['status']}",
        f"Resource profile:    {threads['resource_profile']}",
        f"CPU thread budget:   {threads['effective_budget'] or 'system default'}",
        f"Memory pressure trim: {'critical' if threads['memory_pressure_policy'] == 'critical' else 'warn and critical'}",
        f"OpenBLAS threading: {threads['openblas_threading']}",
    ]
    lines.extend(str(message) for message in threads["warnings"])
    print("\n".join(lines))
    return 0


def _resolve_target(
    target: str, env_map: dict[str, str] | None = None
) -> tuple[str, Path | None]:
    if target == "auto":
        accel = find_interpose_dylib("accelerate", env_map)
        if accel is not None:
            return "accelerate", accel
        openblas = find_interpose_dylib("openblas", env_map)
        if openblas is not None:
            return "openblas", openblas
        return "accelerate", None
    return target, find_interpose_dylib(target, env_map)


def _prepend_dyld_insert(existing: str | None, dylib_path: Path) -> str:
    dylib_str = str(dylib_path)
    if not existing:
        return dylib_str
    parts = [p for p in existing.split(":") if p and p != dylib_str]
    return ":".join([dylib_str, *parts])


def _parse_positive_int(raw: str, name: str, lo: int, hi: int | None = None) -> int:
    try:
        val = int(raw, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be an integer, got {raw!r}") from exc
    if val < lo or (hi is not None and val > hi):
        bound = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise argparse.ArgumentTypeError(f"{name} must be {bound}, got {val}")
    return val


def build_interpose_env(
    *,
    target: str = "auto",
    s: int | None = None,
    min_flops: int | None = None,
    force_metal: bool = False,
    verbose: bool = False,
    profile: str | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], str, Path]:
    """Construct the subprocess environment for `metal-ozaki-run`."""
    if s is not None and (isinstance(s, bool) or not isinstance(s, int) or not (1 <= s <= 24)):
        raise ValueError(f"s must be an integer in [1, 24], got {s!r}")
    if min_flops is not None and (
        isinstance(min_flops, bool)
        or not isinstance(min_flops, int)
        or not (0 <= min_flops <= _UINT64_MAX)
    ):
        raise ValueError(
            f"min_flops must be an integer in [0, {_UINT64_MAX}], got {min_flops!r}"
        )
    if target not in ("auto", "accelerate", "openblas"):
        raise ValueError(f"target must be 'auto', 'accelerate', or 'openblas', got {target!r}")

    env = dict(os.environ if base_env is None else base_env)
    if profile is not None:
        env["OZAKI_RESOURCE_PROFILE"] = _resolve_resource_profile(profile)
    resolved_target, dylib_path = _resolve_target(target, env)
    if dylib_path is None:
        raise FileNotFoundError(
            f"Could not find interpose library for target={target!r} "
            f"(expected {_INTERPOSE_DYLIB_NAMES[resolved_target]} in OZAKI_BUILD_DIR, "
            f"metal_ozaki/_native/, or build/)."
        )

    env["DYLD_INSERT_LIBRARIES"] = _prepend_dyld_insert(
        env.get("DYLD_INSERT_LIBRARIES"), dylib_path
    )
    if resolved_target == "openblas" and not env.get("DYLD_FORCE_FLAT_NAMESPACE"):
        env["DYLD_FORCE_FLAT_NAMESPACE"] = "1"

    env["OZAKI_EMULATE_FP64"] = "1"
    if s is not None:
        env["OZAKI_S"] = str(s)
    if min_flops is not None:
        env["OZAKI_MIN_FLOPS"] = str(min_flops)
    if force_metal:
        env["OZAKI_FORCE_METAL"] = "1"
    if verbose:
        env["OZAKI_VERBOSE"] = "1"
    if not env.get("OZAKI_BUILD_DIR") or not (Path(env["OZAKI_BUILD_DIR"]) / dylib_path.name).is_file():
        env["OZAKI_BUILD_DIR"] = str(dylib_path.parent)
    if not env.get("OZAKI_SHADER_DIR"):
        shader_dir = find_shader_dir(dylib_path, env)
        if shader_dir is not None:
            env["OZAKI_SHADER_DIR"] = str(shader_dir)

    return env, resolved_target, dylib_path


def main_run(argv: list[str] | None = None) -> int:
    """Entrypoint for `metal-ozaki-run`."""
    parser = argparse.ArgumentParser(
        prog="metal-ozaki-run",
        description="Launch a command with Metal-Ozaki-FP64 BLAS DYLD_INTERPOSE enabled.",
        epilog=(
            "macOS arm64 dyld4 notes: standard TWOLEVEL binaries (including macOS NumPy/SciPy "
            "linked against Apple Accelerate) should use `--target accelerate` (uses Mach-O "
            "__DATA,__interpose). Standalone `--target openblas` intercepts -Wl,-flat_namespace "
            "binaries and dlsym(RTLD_DEFAULT, ...) lookups because arm64 TWOLEVEL binaries ignore "
            "DYLD_FORCE_FLAT_NAMESPACE=1; for TWOLEVEL OpenBLAS binaries, compile "
            "ozaki_interpose_openblas.c with -DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE."
        ),
    )
    parser.add_argument(
        "--s",
        type=lambda raw: _parse_positive_int(raw, "--s", 1, 24),
        default=None,
        help="Number of Ozaki-II RNS moduli (1..24; unset uses per-op defaults: 16 for DGEMM, 18 for ZGEMM).",
    )
    parser.add_argument(
        "--min-flops",
        type=lambda raw: _parse_positive_int(raw, "--min-flops", 0, _UINT64_MAX),
        default=None,
        help="Minimum GEMM FLOPs threshold to offload to Metal (sets OZAKI_MIN_FLOPS).",
    )
    parser.add_argument(
        "--target",
        choices=("auto", "accelerate", "openblas"),
        default="auto",
        help=(
            "BLAS library to interpose (default: auto). Use 'accelerate' for standard macOS "
            "TWOLEVEL binaries (NumPy/SciPy); 'openblas' intercepts -Wl,-flat_namespace "
            "binaries or dlsym(RTLD_DEFAULT, ...) lookups on arm64 dyld4."
        ),
    )
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--profile", choices=_RESOURCE_PROFILES,
        help="Select an Ozaki resource profile for the child process.",
    )
    policy.add_argument(
        "--polite", dest="profile", action="store_const", const="balanced",
        help="Run with the balanced resource profile.",
    )
    policy.add_argument(
        "--performance", dest="profile", action="store_const", const="performance",
        help="Run with the performance resource profile.",
    )
    parser.add_argument(
        "--force-metal",
        action="store_true",
        help="Enable Metal offloading on pre-Apple10 GPUs (sets OZAKI_FORCE_METAL=1).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print Metal interposition diagnostics to stderr (sets OZAKI_VERBOSE=1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved interposition environment and command without executing.",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (separate with `--`).",
    )

    args = parser.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("metal-ozaki-run: error: missing command (usage: metal-ozaki-run [options] -- <cmd...>)", file=sys.stderr)
        return 2

    try:
        env, resolved_target, dylib_path = build_interpose_env(
            target=args.target,
            s=args.s,
            min_flops=args.min_flops,
            force_metal=args.force_metal,
            verbose=args.verbose,
            profile=args.profile,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"metal-ozaki-run: error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        summary = {
            "target": resolved_target,
            "dylib": str(dylib_path),
            "DYLD_INSERT_LIBRARIES": env.get("DYLD_INSERT_LIBRARIES"),
            "DYLD_FORCE_FLAT_NAMESPACE": env.get("DYLD_FORCE_FLAT_NAMESPACE"),
            "OZAKI_EMULATE_FP64": env.get("OZAKI_EMULATE_FP64"),
            "OZAKI_S": env.get("OZAKI_S"),
            "OZAKI_MIN_FLOPS": env.get("OZAKI_MIN_FLOPS"),
            "OZAKI_FORCE_METAL": env.get("OZAKI_FORCE_METAL"),
            "OZAKI_VERBOSE": env.get("OZAKI_VERBOSE"),
            "OZAKI_RESOURCE_PROFILE": env.get("OZAKI_RESOURCE_PROFILE"),
            "OZAKI_BUILD_DIR": env.get("OZAKI_BUILD_DIR"),
            "OZAKI_SHADER_DIR": env.get("OZAKI_SHADER_DIR"),
            "cmd": cmd,
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0

    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    """Subcommand dispatcher for `python -m metal_ozaki.cli [doctor|run] ...`."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return main_doctor([])
    first = args[0]
    if first == "doctor":
        return main_doctor(args[1:])
    if first == "run":
        return main_run(args[1:])
    if first in ("-h", "--help"):
        print(
            "usage: python -m metal_ozaki.cli {doctor,run} [options]\n\n"
            "Subcommands:\n"
            "  doctor   Inspect Metal-Ozaki-FP64 runtime, interpose libraries, and MLX status.\n"
            "  run      Launch a command with Metal-Ozaki-FP64 BLAS DYLD_INTERPOSE enabled.\n\n"
            "Run `python -m metal_ozaki.cli <subcommand> --help` for subcommand options."
        )
        return 0
    if first.startswith("-"):
        return main_doctor(args)
    print(
        f"metal_ozaki.cli: error: unknown subcommand {first!r} (expected 'doctor' or 'run')",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
