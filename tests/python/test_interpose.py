"""Subprocess end-to-end tests for DYLD_INTERPOSE libraries and CLI."""

from __future__ import annotations

import glob
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import numpy as np
import pytest

from metal_ozaki import cli, metal_is_available
from _binding_checks import load_setup

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS DYLD_INTERPOSE tests")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHADER_DIR = _REPO_ROOT / "csrc" / "metal" / "shaders"
_requires_metal = pytest.mark.skipif(
    not metal_is_available(), reason="Metal GPU unavailable"
)


def _require_interpose_dylib(target: str) -> Path:
    path = cli.find_interpose_dylib(target)
    if path is None:
        pytest.fail(
            f"Interpose dylib for target={target!r} not found. "
            f"Set OZAKI_BUILD_DIR or build native libraries first."
        )
    return path


def _find_scipy_openblas_dylib() -> Path:
    import scipy_openblas32

    libs = [
        Path(p)
        for p in sorted(glob.glob(os.path.join(scipy_openblas32.get_lib_dir(), "*.dylib")))
        if "openblas64" not in p.lower()
    ]
    if not libs:
        pytest.skip("scipy_openblas32 LP64 dylib not installed")
    return libs[0]


def _base_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "DYLD_INSERT_LIBRARIES",
        "DYLD_FORCE_FLAT_NAMESPACE",
        "OZAKI_EMULATE_FP64",
        "OZAKI_S",
        "OZAKI_MIN_FLOPS",
        "OZAKI_FORCE_METAL",
        "OZAKI_VERBOSE",
        "OZAKI_BACKEND",
        "OZAKI_OPENBLAS_DYLIB",
        "OPENBLAS_DYLIB",
    ):
        env.pop(key, None)

    py_dir = str(_REPO_ROOT / "wrappers" / "python")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_dir}:{existing_pp}" if existing_pp else py_dir
    env["OZAKI_SHADER_DIR"] = str(_SHADER_DIR)
    if extra:
        env.update(extra)
    return env


_METAL_FLAGS = {
    "OZAKI_MIN_FLOPS": "100000",
    "OZAKI_FORCE_METAL": "1",
    "OZAKI_VERBOSE": "1",
}


def _interpose_env(
    dylib: Path | None = None, *, s: int | None = 16, emulate: str | None = None,
) -> dict[str, str]:
    dylib = dylib or _require_interpose_dylib("accelerate")
    env = _base_subprocess_env({
        **_METAL_FLAGS,
        "DYLD_INSERT_LIBRARIES": str(dylib),
        "OZAKI_BUILD_DIR": str(dylib.parent),
    })
    if s is not None:
        env["OZAKI_S"] = str(s)
    if emulate is not None:
        env["OZAKI_EMULATE_FP64"] = emulate
    return env


def _relocated_env(root: Path, *, wheel: bool) -> dict[str, str]:
    """Exercise discovery relative to the loaded image, even for an external BUILD_DIR."""
    interposer = _require_interpose_dylib("accelerate")
    artifacts = {name: interposer.parent / name for name in (
        interposer.name, "libmetal_ozaki.dylib", "libmetal_ozaki_core.dylib",
    )}
    if wheel:
        dest = load_setup().stage_native_bundle(_REPO_ROOT, artifacts, root / "_native")
    else:
        dest = root / "build"
        dest.mkdir(parents=True)
        for dylib in artifacts.values():
            shutil.copy2(dylib, dest)
        metal = root / "csrc" / "metal"
        shutil.copytree(_SHADER_DIR, metal / "shaders")
        for header in _SHADER_DIR.parent.glob("*shared*.h"):
            shutil.copy2(header, metal)
    env = _interpose_env(dest / interposer.name, s=None)
    env.pop("OZAKI_BUILD_DIR")
    env.pop("OZAKI_METAL_DYLIB", None)
    return env


def _run_python(
    *args: str,
    env: dict[str, str] | None = None,
    cwd: Path = _REPO_ROOT,
    timeout: float = 60.0,
    expected: int | None = 0,
) -> subprocess.CompletedProcess[str]:
    """Start a fresh optimized interpreter. Signal tests inspect the exit code themselves."""
    proc = subprocess.run(
        [sys.executable, "-O", *args],
        env=env if env is not None else _base_subprocess_env(),
        cwd=cwd, capture_output=True, text=True, timeout=timeout,
    )
    if expected is not None:
        assert proc.returncode == expected, proc.stderr
    return proc


def _matrix(hex_data, shape, dtype=np.float64):
    return np.frombuffer(bytes.fromhex(hex_data), dtype=dtype).reshape(shape)


def test_macho_linkage_and_interpose_section() -> None:
    """Verify Accelerate linkage discipline and Mach-O __interpose table."""
    accel_dylib = _require_interpose_dylib("accelerate")
    openblas_dylib = _require_interpose_dylib("openblas")
    build_dir = accel_dylib.parent

    # Core and OpenBLAS interpose libraries must have zero Accelerate linkage.
    for dylib in (
        build_dir / "libmetal_ozaki_core.dylib",
        build_dir / "libmetal_ozaki.dylib",
        openblas_dylib,
    ):
        assert dylib.is_file(), f"Missing {dylib}"
        out = subprocess.check_output(["otool", "-L", str(dylib)], text=True)
        assert "Accelerate" not in out, f"Unexpected Accelerate linkage in {dylib}:\n{out}"

    # Accelerate interposer must link Accelerate and carry __interpose section.
    accel_links = subprocess.check_output(["otool", "-L", str(accel_dylib)], text=True)
    assert "Accelerate.framework" in accel_links
    accel_cmds = subprocess.check_output(["otool", "-l", str(accel_dylib)], text=True)
    assert "sectname __interpose" in accel_cmds


@pytest.mark.parametrize("seed,shape,emulate,route,timeout", [
    pytest.param(12345, (128, 96, 112), None, "metal", 60, marks=_requires_metal),
    (7, (16, 16, 16), None, "bypass", 30),
    (99, (128, 128, 128), "0", "disabled", 60),
])
def test_accelerate_matmul(seed, shape, emulate, route, timeout):
    m, k, n = shape
    snippet = f"""
import numpy as np
rng = np.random.default_rng({seed})
A = rng.uniform(-1., 1., size=({m}, {k}))
B = rng.uniform(-1., 1., size=({k}, {n}))
print(np.matmul(A, B).tobytes().hex())
"""

    def run(env=None):
        proc = _run_python("-c", snippet, env=env, timeout=timeout)
        return _matrix(proc.stdout, (m, n)), proc.stderr

    ref, _ = run()
    got, trace = run(_interpose_env(emulate=emulate))
    if route == "metal":
        assert "[ozaki-interpose] metal " in trace, trace
        assert np.linalg.norm(got - ref) / np.linalg.norm(ref) <= 1e-14
        assert np.max(np.abs(got - ref)) <= 1e-13
    else:
        assert "[ozaki-interpose] metal " not in trace, trace
        if route == "bypass":
            assert "[ozaki-interpose] bypass " in trace, trace
        np.testing.assert_array_equal(got.view(np.uint64), ref.view(np.uint64))


@_requires_metal
def test_accelerate_interpose_nonfinite_nan_inf_propagation() -> None:
    """NaN and Inf inputs fail pre-write on Metal and propagate IEEE-754 via fallback."""
    snippet = """
import json, numpy as np
rng = np.random.default_rng(2026)
A_nan = rng.uniform(0.5, 1.5, size=(96, 96)).astype(np.float64)
B_nan = rng.uniform(0.5, 1.5, size=(96, 96)).astype(np.float64)
A_nan[3, 5] = np.nan
C_nan = np.matmul(A_nan, B_nan)

A_inf = rng.uniform(0.5, 1.5, size=(96, 96)).astype(np.float64)
B_inf = rng.uniform(0.5, 1.5, size=(96, 96)).astype(np.float64)
B_inf[7, 11] = np.inf
C_inf = np.matmul(A_inf, B_inf)

print(json.dumps({
    "nan_row_all_nan": bool(np.all(np.isnan(C_nan[3, :]))),
    "nan_other_finite": bool(np.all(np.isfinite(C_nan[0, :]))),
    "inf_col_all_posinf": bool(np.all(np.isposinf(C_inf[:, 11]))),
    "inf_other_finite": bool(np.all(np.isfinite(C_inf[:, 0]))),
    "c_nan_hex": C_nan.tobytes().hex(),
    "c_inf_hex": C_inf.tobytes().hex(),
}))
"""
    ref = json.loads(_run_python("-c", snippet).stdout)

    ip_proc = _run_python("-c", snippet, env=_interpose_env())
    assert ip_proc.stderr.count("[ozaki-interpose] fallback cblas_dgemm") == 2, (
        f"Expected Metal non-finite fallback trace in stderr, got:\n{ip_proc.stderr}"
    )

    got = json.loads(ip_proc.stdout)
    assert got["nan_row_all_nan"] is True
    assert got["nan_other_finite"] is True
    assert got["inf_col_all_posinf"] is True
    assert got["inf_other_finite"] is True

    C_nan_ref = _matrix(ref["c_nan_hex"], (96, 96))
    C_nan_got = _matrix(got["c_nan_hex"], (96, 96))
    C_inf_ref = _matrix(ref["c_inf_hex"], (96, 96))
    C_inf_got = _matrix(got["c_inf_hex"], (96, 96))

    # Include the finite entries outside the affected row and column.
    np.testing.assert_allclose(C_nan_got, C_nan_ref, rtol=1e-14, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(C_inf_got, C_inf_ref, rtol=1e-14, atol=1e-14)


@_requires_metal
def test_accelerate_interpose_c_f_order_and_transposed_arrays() -> None:
    """C-order, F-order, transposed views, and sliced strides all match <= 1e-14."""
    snippet = """
import json, numpy as np
rng = np.random.default_rng(31415)
A_c = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(96, 80)), dtype=np.float64)
B_c = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(80, 72)), dtype=np.float64)
A_f = np.asfortranarray(A_c)
B_f = np.asfortranarray(B_c)
A_t_base = np.ascontiguousarray(A_c.T)
B_t_base = np.ascontiguousarray(B_c.T)
A_slice = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(96, 100)))[:, :80]

cases = {
    "cc": np.matmul(A_c, B_c),
    "ff": np.matmul(A_f, B_f),
    "cf": np.matmul(A_c, B_f),
    "fc": np.matmul(A_f, B_c),
    "at_b": np.matmul(A_t_base.T, B_c),
    "a_bt": np.matmul(A_c, B_t_base.T),
    "at_bt": np.matmul(A_t_base.T, B_t_base.T),
    "sliced": np.matmul(A_slice, B_c),
}
out = {
    k: {"shape": list(v.shape), "hex": np.ascontiguousarray(v).tobytes().hex()}
    for k, v in cases.items()
}
print(json.dumps(out))
"""
    ref = json.loads(_run_python("-c", snippet).stdout)

    ip_proc = _run_python("-c", snippet, env=_interpose_env())
    metal_hits = ip_proc.stderr.count("[ozaki-interpose] metal ")
    assert metal_hits >= 8, f"Expected >= 8 Metal hits across layout cases, got {metal_hits}:\n{ip_proc.stderr}"

    got = json.loads(ip_proc.stdout)
    for name, ref_entry in ref.items():
        shape = tuple(ref_entry["shape"])
        C_ref = _matrix(ref_entry["hex"], shape)
        C_got = _matrix(got[name]["hex"], shape)
        rel_err = float(np.linalg.norm(C_got - C_ref) / np.linalg.norm(C_ref))
        assert rel_err <= 1e-14, f"case={name}: rel_err={rel_err:.3e}"


@_requires_metal
def test_accelerate_interpose_direct_fortran_and_lp64_symbols() -> None:
    """Verify Fortran dgemm$NEWLAPACK interposition with nontrivial alpha and beta."""
    snippet = """
import ctypes, json, numpy as np
accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

# Fortran dgemm$NEWLAPACK (ColMajor)
dgemm = getattr(accel, "dgemm$NEWLAPACK")
dgemm.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p,
    c_int_p, c_int_p, c_int_p,
    c_dbl_p, c_dbl_p, c_int_p,
    c_dbl_p, c_int_p,
    c_dbl_p, c_dbl_p, c_int_p,
]
dgemm.restype = None

rng = np.random.default_rng(777)
m, n, k = 80, 72, 64
A = np.asfortranarray(rng.uniform(-1.0, 1.0, size=(m, k)), dtype=np.float64)
B = np.asfortranarray(rng.uniform(-1.0, 1.0, size=(k, n)), dtype=np.float64)
C = np.asfortranarray(rng.uniform(-1.0, 1.0, size=(m, n)), dtype=np.float64)
C0 = C.copy()
alpha = ctypes.c_double(1.25)
beta = ctypes.c_double(-0.5)
cm, cn, ck = ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)
dgemm(
    b"N", b"N",
    ctypes.byref(cm), ctypes.byref(cn), ctypes.byref(ck),
    ctypes.byref(alpha),
    A.ctypes.data_as(c_dbl_p), ctypes.byref(cm),
    B.ctypes.data_as(c_dbl_p), ctypes.byref(ck),
    ctypes.byref(beta),
    C.ctypes.data_as(c_dbl_p), ctypes.byref(cm),
)
# A second BLAS call here could repeat the same error as the direct call.
C_expected = 1.25 * np.einsum("ik,kj->ij", A, B, optimize=False) - 0.5 * C0
rel_err = float(np.linalg.norm(C - C_expected) / np.linalg.norm(C_expected))
print(json.dumps({"rel_err": rel_err}))
"""
    ip_proc = _run_python("-c", snippet, env=_interpose_env())
    assert "[ozaki-interpose] metal dgemm$NEWLAPACK (" in ip_proc.stderr, ip_proc.stderr
    res = json.loads(ip_proc.stdout)
    assert res["rel_err"] <= 1e-14


def _compile_probe(tmp_path, name, *flags):
    exe = tmp_path / name
    source = Path(__file__).with_name("interpose_gemm.c")
    subprocess.run(
        ["clang", "-O2", "-Wall", "-Wextra", "-Werror", source, *flags, "-lm", "-o", exe],
        check=True,
    )
    return exe


def _check_probe(exe, env, symbol):
    proc = subprocess.run([exe], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert f"[ozaki-interpose] metal {symbol} (" in proc.stderr, proc.stderr
    assert f"[ozaki-interpose] bypass {symbol} (" in proc.stderr, proc.stderr
    res = json.loads(proc.stdout)
    assert res["err_lg"] <= 1e-14, res
    assert res["err_sm"] <= 1e-14, res


@_requires_metal
def test_accelerate_interpose_real_twolevel_c_binary(tmp_path: Path) -> None:
    """Real TWOLEVEL C binary linked to Accelerate intercepted via DYLD_INSERT_LIBRARIES."""
    exe = _compile_probe(
        tmp_path, "twolevel_accel_probe", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate",
    )
    hdr = subprocess.check_output(["otool", "-hv", str(exe)], text=True)
    assert "TWOLEVEL" in hdr, hdr
    _check_probe(exe, _interpose_env(), "cblas_dgemm$NEWLAPACK")


@_requires_metal
def test_openblas_interpose_real_flat_namespace_c_binary_without_env(tmp_path: Path) -> None:
    """Resolve scipy_openblas32 from the flat binary's link dependencies with no overrides."""
    scipy_dylib = _find_scipy_openblas_dylib()
    exe = _compile_probe(
        tmp_path, "flat_scipy_probe", "-Wl,-flat_namespace", scipy_dylib, f"-Wl,-rpath,{scipy_dylib.parent}",
    )
    env = _interpose_env(_require_interpose_dylib("openblas"))
    assert "OZAKI_OPENBLAS_DYLIB" not in env
    assert "OPENBLAS_DYLIB" not in env
    _check_probe(exe, env, "scipy_cblas_dgemm")


_BIND_DGEMM = """
c_dbl_p = ctypes.POINTER(ctypes.c_double)
fn = lib.scipy_cblas_dgemm
fn.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, c_dbl_p, ctypes.c_int,
    c_dbl_p, ctypes.c_int,
    ctypes.c_double, c_dbl_p, ctypes.c_int,
]
fn.restype = None

def dgemm(A, B, initial=0.0):
    m, k = A.shape
    n = B.shape[1]
    C = np.full((m, n), initial, dtype=np.float64)
    fn(101, 111, 111, m, n, k, 1.0, A.ctypes.data_as(c_dbl_p), k,
       B.ctypes.data_as(c_dbl_p), n, 0.0, C.ctypes.data_as(c_dbl_p), n)
    return C
"""


def _openblas_cpu_env(dylib, **extra):
    return _base_subprocess_env({
        "OZAKI_BUILD_DIR": str(dylib.parent),
        "OZAKI_EMULATE_FP64": "0",
        **extra,
    })


def test_openblas_interpose_rtld_local_noload_without_env() -> None:
    """_dyld_image_count + RTLD_NOLOAD resolves RTLD_LOCAL scipy_openblas32 without env vars."""
    openblas_dylib = _require_interpose_dylib("openblas")
    scipy_dylib = _find_scipy_openblas_dylib()
    snippet = f"""
import ctypes, json, os, numpy as np

# Ensure neither env var is set.
os.environ.pop("OZAKI_OPENBLAS_DYLIB", None)
os.environ.pop("OPENBLAS_DYLIB", None)

# Load scipy_openblas32 with RTLD_LOCAL so dlsym(RTLD_NEXT, ...) cannot see it.
_scipy_local = ctypes.CDLL({str(scipy_dylib)!r}, mode=ctypes.RTLD_LOCAL)
lib = ctypes.CDLL({str(openblas_dylib)!r}, mode=ctypes.RTLD_LOCAL)
{_BIND_DGEMM}

rng = np.random.default_rng(8080)
A = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
B = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
C = dgemm(A, B, initial=-999.0)
ref = A @ B
print(json.dumps({{
    "rel_err": float(np.linalg.norm(C - ref) / np.linalg.norm(ref)),
}}))
"""
    proc = _run_python("-c", snippet, env=_openblas_cpu_env(openblas_dylib))
    res = json.loads(proc.stdout)
    assert res["rel_err"] <= 1e-14, res


def test_openblas_interpose_unresolved_symbol_aborts_no_silent_drop() -> None:
    """When no underlying scipy_cblas_dgemm exists, abort() instead of silently dropping GEMM."""
    openblas_dylib = _require_interpose_dylib("openblas")
    snippet = f"""
import ctypes, os, numpy as np
os.environ.pop("OZAKI_OPENBLAS_DYLIB", None)
os.environ.pop("OPENBLAS_DYLIB", None)
lib = ctypes.CDLL({str(openblas_dylib)!r})
{_BIND_DGEMM}
A = np.ones((4, 4), dtype=np.float64)
B = np.ones((4, 4), dtype=np.float64)
dgemm(A, B)
"""
    proc = _run_python("-c", snippet, env=_openblas_cpu_env(openblas_dylib), expected=None)
    assert proc.returncode != 0, f"Expected fatal abort, got rc=0; stderr={proc.stderr}"
    assert proc.returncode == -signal.SIGABRT or proc.returncode == 128 + signal.SIGABRT, (
        f"Expected SIGABRT, got rc={proc.returncode}, stderr={proc.stderr}"
    )
    assert "FATAL" in proc.stderr and "scipy_cblas_dgemm" in proc.stderr, proc.stderr


def test_openblas_interpose_twolevel_optin_compiles_and_links_cleanly(tmp_path: Path) -> None:
    """Optional -DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE compiles with zero warnings & zero Accelerate."""
    scipy_dylib = _find_scipy_openblas_dylib()
    out_dylib = tmp_path / "libmetal_ozaki_interpose_openblas_tl.dylib"
    subprocess.run(
        [
            "clang",
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE",
            "-DOZAKI_OPENBLAS_TWOLEVEL_SCIPY",
            "-I",
            str(_REPO_ROOT / "csrc" / "include"),
            "-shared",
            str(_REPO_ROOT / "csrc" / "interpose" / "ozaki_interpose_openblas.c"),
            "-o",
            str(out_dylib),
            str(scipy_dylib),
            f"-Wl,-rpath,{scipy_dylib.parent}",
            "-ldl",
            "-lm",
        ],
        check=True,
    )
    links = subprocess.check_output(["otool", "-L", str(out_dylib)], text=True)
    assert "Accelerate" not in links, links
    cmds = subprocess.check_output(["otool", "-l", str(out_dylib)], text=True)
    assert "sectname __interpose" in cmds


@_requires_metal
def test_openblas_interpose_scipy_openblas32_metal_and_fallback() -> None:
    """Verify libmetal_ozaki_interpose_openblas.dylib intercepts large and falls back on small."""
    openblas_dylib = _require_interpose_dylib("openblas")
    snippet = f"""
import ctypes, glob, json, os, numpy as np, scipy_openblas32

scipy_libs = [
    p for p in sorted(glob.glob(os.path.join(scipy_openblas32.get_lib_dir(), "*.dylib")))
    if "openblas64" not in p.lower()
]
os.environ["OZAKI_OPENBLAS_DYLIB"] = scipy_libs[0]

lib = ctypes.CDLL({str(openblas_dylib)!r})
{_BIND_DGEMM}

rng = np.random.default_rng(4242)
# Large call -> Metal GPU
A_lg = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(96, 80)), dtype=np.float64)
B_lg = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(80, 72)), dtype=np.float64)
C_lg = dgemm(A_lg, B_lg)

# Small call -> real scipy_openblas32 fallback
A_sm = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
B_sm = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
C_sm = dgemm(A_sm, B_sm)

ref_lg = A_lg @ B_lg
ref_sm = A_sm @ B_sm
print(json.dumps({{
    "rel_err_lg": float(np.linalg.norm(C_lg - ref_lg) / np.linalg.norm(ref_lg)),
    "rel_err_sm": float(np.linalg.norm(C_sm - ref_sm) / np.linalg.norm(ref_sm)),
}}))
"""
    env = _base_subprocess_env({
        **_METAL_FLAGS, "OZAKI_BUILD_DIR": str(openblas_dylib.parent), "OZAKI_S": "16",
    })
    proc = _run_python("-c", snippet, env=env)
    assert "[ozaki-interpose] metal scipy_cblas_dgemm" in proc.stderr, proc.stderr
    assert "[ozaki-interpose] bypass scipy_cblas_dgemm" in proc.stderr, proc.stderr
    res = json.loads(proc.stdout)
    assert res["rel_err_lg"] <= 1e-14
    assert res["rel_err_sm"] <= 1e-14


def _entry_point(command, *args):
    return (
        f"from metal_ozaki.cli import main_{command}\n"
        f"raise SystemExit(main_{command}({list(args)!r}))"
    )


@pytest.mark.parametrize("module", [True, False], ids=["python-m", "entry-point"])
def test_cli_dispatch(module):
    accel = _require_interpose_dylib("accelerate")

    def invoke(command, *args, expected=0):
        env = _base_subprocess_env({"OZAKI_BUILD_DIR": str(accel.parent)})
        if module:
            argv = ["-m", "metal_ozaki.cli", command, *args]
        else:
            argv = ["-c", _entry_point(command, *args)]
        return _run_python(*argv, env=env, timeout=30, expected=expected).stdout

    payload = json.loads(invoke("doctor", "--json"))
    assert payload["interpose"]["accelerate_dylib"] == str(accel)
    assert payload["interpose"]["openblas_dylib"] is not None
    assert "status" in payload["mlx"]
    assert payload["mlx"]["extension_module"] != "metal_ozaki.mlx_ext"

    ob = json.loads(invoke("run", "--target", "openblas", "--dry-run", "--", "echo", "ob"))
    assert ob["target"] == "openblas"
    assert ob["DYLD_FORCE_FLAT_NAMESPACE"] == "1"
    assert ob["OZAKI_BUILD_DIR"] == str(accel.parent)
    assert "libmetal_ozaki_interpose_openblas.dylib" in ob["DYLD_INSERT_LIBRARIES"]

    flags = [] if module else ["--s", "14", "--min-flops", "100000", "--target", "accelerate", "--verbose"]
    cmd = ["echo", "hi" if module else "ok"]
    dry = json.loads(invoke("run", *flags, "--dry-run", "--", *cmd))
    assert dry["cmd"] == cmd
    assert dry["OZAKI_EMULATE_FP64"] == "1"
    assert dry["OZAKI_BUILD_DIR"] == str(accel.parent)
    assert "DYLD_FORCE_FLAT_NAMESPACE" in dry
    if module:
        help_text = invoke("--help")
        assert "doctor" in help_text and "run" in help_text
        invoke("bogus_subcmd", expected=2)
    else:
        assert dry["target"] == "accelerate"
        assert dry["OZAKI_S"] == "14"
        assert dry["OZAKI_MIN_FLOPS"] == "100000"
        assert dry["DYLD_FORCE_FLAT_NAMESPACE"] is None
        text = invoke("doctor")
        for section in ("Interpose (Accel):", "Interpose (OpenBLAS):", "MLX Extension:"):
            assert section in text
        invoke("run", "--s", "16", expected=2)


def test_cli_detect_mlx_status_never_probes_python_facade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_mlx_status() never reports pure-Python `metal_ozaki.mlx_ext` as compiled extension."""
    status = cli.detect_mlx_status()
    assert status["extension_module"] != "metal_ozaki.mlx_ext"
    has_compiled = (
        importlib.util.find_spec("metal_ozaki._ozaki_mlx") is not None
        or importlib.util.find_spec("_ozaki_mlx") is not None
    )
    if not has_compiled:
        assert status["extension_available"] is False
        assert status["extension_module"] is None

    # Also verify fallback branch when mlx_ext.doctor() raises: still never probes metal_ozaki.mlx_ext.
    from metal_ozaki import mlx_ext

    def _boom() -> dict[str, object]:
        raise RuntimeError("simulated mlx_ext failure")

    monkeypatch.setattr(mlx_ext, "doctor", _boom)
    fallback_status = cli.detect_mlx_status()
    assert fallback_status["extension_module"] != "metal_ozaki.mlx_ext"
    if not has_compiled:
        assert fallback_status["extension_available"] is False
        assert fallback_status["extension_module"] is None


@_requires_metal
def test_cli_run_end_to_end_metal_from_unrelated_cwd(tmp_path: Path) -> None:
    """metal-ozaki-run launches NumPy on Metal FP64 cleanly from an unrelated working directory."""
    accel_dylib = _require_interpose_dylib("accelerate")
    env = _base_subprocess_env({"OZAKI_BUILD_DIR": str(accel_dylib.parent)})
    run_code = _entry_point(
        "run", "--s", "16", "--min-flops", "100000", "--target", "auto",
        "--force-metal", "--verbose", "--", sys.executable, "-O", "-c",
        "import numpy as np; A=np.ones((96,96)); B=np.ones((96,96)); C=A@B; print(float(C[0,0]))",
    )
    run_proc = _run_python("-c", run_code, env=env, cwd=tmp_path)
    assert "[ozaki-interpose] metal " in run_proc.stderr, run_proc.stderr
    assert abs(float(run_proc.stdout.strip()) - 96.0) <= 1e-12


@_requires_metal
def test_accelerate_interpose_auto_shader_dir_and_complex128_and_threads(tmp_path: Path) -> None:
    """Constructor auto-discovers shaders from unrelated CWD; complex128 & threads are safe."""
    snippet = """
import concurrent.futures, json, numpy as np

def worker(seed):
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1.0, 1.0, size=(80, 80)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(80, 80)).astype(np.float64)
    C_lg = A @ B
    As = rng.uniform(-1.0, 1.0, size=(12, 12)).astype(np.float64)
    Bs = rng.uniform(-1.0, 1.0, size=(12, 12)).astype(np.float64)
    C_sm = As @ Bs
    return float(np.linalg.norm(C_lg)), float(np.linalg.norm(C_sm))

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(worker, [1, 2, 3, 4]))

# Complex128 matmul passes cleanly through cblas_zgemm$NEWLAPACK$ILP64
rng = np.random.default_rng(55)
Za = rng.uniform(-1.0, 1.0, size=(64, 64)) + 1j * rng.uniform(-1.0, 1.0, size=(64, 64))
Zb = rng.uniform(-1.0, 1.0, size=(64, 64)) + 1j * rng.uniform(-1.0, 1.0, size=(64, 64))
Zc = Za @ Zb
print(json.dumps({
    "thread_norms": results,
    "z_hex": np.ascontiguousarray(Zc).tobytes().hex(),
}))
"""
    ref = json.loads(_run_python("-c", snippet, cwd=tmp_path).stdout)
    env = _relocated_env(tmp_path / "checkout", wheel=False)
    env["OZAKI_S"] = "16"
    del env["OZAKI_SHADER_DIR"]
    ip_proc = _run_python("-c", snippet, env=env, cwd=tmp_path)
    assert ip_proc.stderr.count("[ozaki-interpose] metal ") >= 4, ip_proc.stderr

    got = json.loads(ip_proc.stdout)
    for (r_lg, r_sm), (g_lg, g_sm) in zip(ref["thread_norms"], got["thread_norms"], strict=True):
        assert abs(r_lg - g_lg) / max(1.0, abs(r_lg)) <= 1e-14
        assert abs(r_sm - g_sm) / max(1.0, abs(r_sm)) <= 1e-14

    Zc_ref = _matrix(ref["z_hex"], (64, 64), np.complex128)
    Zc_got = _matrix(got["z_hex"], (64, 64), np.complex128)
    z_rel = float(np.linalg.norm(Zc_got - Zc_ref) / np.linalg.norm(Zc_ref))
    assert z_rel <= 1e-14


@_requires_metal
def test_accelerate_interpose_zgemm_default_s18_and_erange_s_clamping() -> None:
    """Unset OZAKI_S uses ZGEMM true-FP64 s=18; ERANGE OZAKI_S clamps to [1, 24]."""
    z_snippet = """
import json, numpy as np
rng = np.random.default_rng(123)
Za = rng.uniform(-1.0, 1.0, size=(64, 64)) + 1j * rng.uniform(-1.0, 1.0, size=(64, 64))
Zb = rng.uniform(-1.0, 1.0, size=(64, 64)) + 1j * rng.uniform(-1.0, 1.0, size=(64, 64))
Zc = Za @ Zb
print(json.dumps({"z_hex": np.ascontiguousarray(Zc).tobytes().hex()}))
"""
    ref = json.loads(_run_python("-c", z_snippet).stdout)
    Zc_ref = _matrix(ref["z_hex"], (64, 64), np.complex128)

    # No OZAKI_S override. ZGEMM should use the 2M true-FP64 default.
    z_proc = _run_python("-c", z_snippet, env=_interpose_env(s=None))
    assert "[ozaki-interpose] metal cblas_zgemm" in z_proc.stderr, z_proc.stderr
    assert "s=18," in z_proc.stderr, f"Expected ZGEMM default s=18 in stderr, got:\n{z_proc.stderr}"
    Zc_got = _matrix(json.loads(z_proc.stdout)["z_hex"], (64, 64), np.complex128)
    z_rel = float(np.linalg.norm(Zc_got - Zc_ref) / np.linalg.norm(Zc_ref))
    assert z_rel <= 1e-14

    # ERANGE clamping on OZAKI_S: huge positive -> 24, huge negative -> 1.
    d_snippet = """
import numpy as np
A = np.ones((80, 80), dtype=np.float64)
B = np.ones((80, 80), dtype=np.float64)
C = A @ B
print(float(C[0, 0]))
"""
    for sign, limit in (("", 24), ("-", 1)):
        env = _interpose_env(s=None)
        env["OZAKI_S"] = sign + "999999999999999999999999999999999"
        proc = _run_python("-c", d_snippet, env=env)
        assert f"s={limit}," in proc.stderr, f"Expected ERANGE clamp to s={limit}, got:\n{proc.stderr}"


@_requires_metal
def test_accelerate_interpose_post_fork_disables_metal_cleanly() -> None:
    """fork() before AND after Metal init never deadlocks or crashes in child."""
    snippet = """
import json, os, numpy as np

def run_child_matmul():
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        A = np.ones((96, 96), dtype=np.float64)
        B = np.ones((96, 96), dtype=np.float64)
        C = A @ B
        payload = f"{float(C[0, 0]):.1f}".encode("utf-8")
        os.write(w_fd, payload)
        os.close(w_fd)
        os._exit(0)
    os.close(w_fd)
    data = os.read(r_fd, 64).decode("utf-8")
    os.close(r_fd)
    _, status = os.waitpid(pid, 0)
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, data

# 1. Fork BEFORE parent has initialized Metal (state == 0).
ok_pre, val_pre = run_child_matmul()

# 2. Initialize Metal in parent (state == 1), then fork again.
Ap = np.ones((96, 96), dtype=np.float64)
Bp = np.ones((96, 96), dtype=np.float64)
Cp = Ap @ Bp
ok_post, val_post = run_child_matmul()

print(json.dumps({
    "ok_pre": ok_pre,
    "val_pre": val_pre,
    "parent_val": float(Cp[0, 0]),
    "ok_post": ok_post,
    "val_post": val_post,
}))
"""
    proc = _run_python("-c", snippet, env=_interpose_env(), timeout=30)
    # Only the parent call should execute on Metal (exactly 1 hit).
    assert proc.stderr.count("[ozaki-interpose] metal ") == 1, proc.stderr
    res = json.loads(proc.stdout)
    assert res["ok_pre"] is True and res["val_pre"] == "96.0"
    assert abs(res["parent_val"] - 96.0) <= 1e-12
    assert res["ok_post"] is True and res["val_post"] == "96.0"


def test_cli_modulus_inheritance(monkeypatch):
    from metal_ozaki import _abi

    accel = _require_interpose_dylib("accelerate")
    monkeypatch.delenv("OZAKI_BUILD_DIR", raising=False)
    dirs = cli._candidate_lib_dirs()
    assert dirs.index(_abi._build_dir()) <= dirs.index(cli._native_dir())

    base = {"OZAKI_BUILD_DIR": str(accel.parent)}

    def environment(**options):
        env, _, _ = cli.build_interpose_env(target="accelerate", base_env=base, **options)
        return env

    assert "OZAKI_S" not in environment()
    assert "OZAKI_S" not in environment(s=None)
    base["OZAKI_S"] = "18"
    assert environment()["OZAKI_S"] == "18"
    assert environment(s=None)["OZAKI_S"] == "18"
    assert environment(s=14)["OZAKI_S"] == "14"


@_requires_metal
def test_accelerate_disjoint_subviews_in_wheel(tmp_path):
    # Empty shader path must still discover the wheel bundle for disjoint A22 -= L21 @ U12.
    subview_snippet = """
import ctypes, json, numpy as np
accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
fn = getattr(accel, "cblas_dgemm$NEWLAPACK")
dbl_p = ctypes.POINTER(ctypes.c_double)
fn.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, dbl_p, ctypes.c_int,
    dbl_p, ctypes.c_int,
    ctypes.c_double, dbl_p, ctypes.c_int,
]
fn.restype = None

N, NB = 160, 48
M = N - NB
rng = np.random.default_rng(314)
A = np.asfortranarray(rng.uniform(-1.0, 1.0, size=(N, N)), dtype=np.float64)
# Keep the reference outside BLAS so it cannot supply the expected Metal trace.
expected = A[NB:, NB:] - np.einsum("ik,kj->ij", A[NB:, :NB], A[:NB, NB:], optimize=False)

base = A.ctypes.data
# ColMajor offsets inside single shared buffer: L21=A[NB:, :NB], U12=A[:NB, NB:], A22=A[NB:, NB:]
p_l21 = ctypes.cast(base + NB * 8, dbl_p)
p_u12 = ctypes.cast(base + (NB * N) * 8, dbl_p)
p_a22 = ctypes.cast(base + (NB * N + NB) * 8, dbl_p)
fn(102, 111, 111, M, M, NB, -1.0, p_l21, N, p_u12, N, 1.0, p_a22, N)

rel = float(np.linalg.norm(A[NB:, NB:] - expected) / np.linalg.norm(expected))
print(json.dumps({"rel": rel}))
"""
    env = _relocated_env(tmp_path / "wheel", wheel=True)
    env["OZAKI_SHADER_DIR"] = ""
    sub_proc = _run_python("-c", subview_snippet, env=env, cwd=tmp_path)
    assert "[ozaki-interpose] metal cblas_dgemm$NEWLAPACK (" in sub_proc.stderr, sub_proc.stderr
    assert json.loads(sub_proc.stdout)["rel"] <= 1e-14


def test_ozaki_run_shader_directory_follows_explicit_metal_library(tmp_path):
    launcher = tmp_path / "launcher"
    override = tmp_path / "override"
    for root in (launcher, override):
        shaders = root / "shaders"
        shaders.mkdir(parents=True)
        (shaders / "ozaki_gemm_mpp.metal").touch()
        (root / "ozaki_metal_shared.h").touch()
    (launcher / "libmetal_ozaki_interpose_accelerate.dylib").touch()
    metal_dylib = override / "libmetal_ozaki.dylib"
    metal_dylib.touch()
    env = {"OZAKI_BUILD_DIR": str(launcher), "OZAKI_METAL_DYLIB": str(metal_dylib)}
    resolved, _, _ = cli.build_interpose_env(target="accelerate", base_env=env)
    assert Path(resolved["OZAKI_SHADER_DIR"]) == (override / "shaders").resolve()

    env["OZAKI_SHADER_DIR"] = str(launcher / "shaders")
    resolved, _, _ = cli.build_interpose_env(target="accelerate", base_env=env)
    assert resolved["OZAKI_SHADER_DIR"] == env["OZAKI_SHADER_DIR"]


def test_cli_min_flops_and_build_overrides(monkeypatch, tmp_path):
    accel_dylib = _require_interpose_dylib("accelerate")

    # min_flops >= 2^64 rejected by both build_interpose_env and CLI --min-flops; 2^64-1 accepted.
    u64_max = (1 << 64) - 1
    env_ok, _, _ = cli.build_interpose_env(
        target="accelerate", min_flops=u64_max, base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent)}
    )
    assert env_ok["OZAKI_MIN_FLOPS"] == str(u64_max)
    with pytest.raises(ValueError):
        cli.build_interpose_env(
            target="accelerate", min_flops=1 << 64, base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent)}
        )
    with pytest.raises(SystemExit) as exc_info:
        cli.main_run(["--min-flops", str(1 << 64), "--dry-run", "--", "true"])
    assert exc_info.value.code == 2

    # build_interpose_env honors base_env OZAKI_BUILD_DIR / OZAKI_SHADER_DIR and repairs empty overrides.
    custom_build = tmp_path / "custom_build"
    custom_build.mkdir()
    fake_dylib = custom_build / "libmetal_ozaki_interpose_accelerate.dylib"
    fake_dylib.write_bytes(b"fake")
    custom_shaders = custom_build / "shaders"
    custom_shaders.mkdir()
    (custom_build / "ozaki_metal_shared.h").write_text("// stub\n", encoding="utf-8")
    (custom_shaders / "ozaki_gemm_mpp.metal").write_text("// stub\n", encoding="utf-8")

    monkeypatch.setenv("OZAKI_BUILD_DIR", str(accel_dylib.parent))
    monkeypatch.setenv("OZAKI_SHADER_DIR", str(_REPO_ROOT / "csrc/metal/shaders"))
    env_custom, _, resolved_path = cli.build_interpose_env(
        target="accelerate", base_env={"OZAKI_BUILD_DIR": str(custom_build)}
    )
    assert resolved_path == fake_dylib
    assert env_custom["OZAKI_BUILD_DIR"] == str(custom_build)
    assert env_custom["OZAKI_SHADER_DIR"] == str(custom_shaders)

    with monkeypatch.context() as mp:
        if (
            not (_REPO_ROOT / "build" / accel_dylib.name).is_file()
            and not (cli._native_dir() / accel_dylib.name).is_file()
        ):
            mp.setattr(cli, "_native_dir", lambda: accel_dylib.parent)
        env_empty, _, resolved_empty = cli.build_interpose_env(
            target="accelerate", base_env={"OZAKI_BUILD_DIR": "", "OZAKI_SHADER_DIR": ""}
        )
        assert env_empty["OZAKI_BUILD_DIR"] == str(resolved_empty.parent)
        assert env_empty["OZAKI_SHADER_DIR"] != ""

        env_nonexistent, _, resolved_fb = cli.build_interpose_env(
            target="accelerate", base_env={"OZAKI_BUILD_DIR": str(tmp_path / "missing_dir")}
        )
        assert env_nonexistent["OZAKI_BUILD_DIR"] == str(resolved_fb.parent)


def test_openblas_lp64_under_ilp64_parent(tmp_path):
    openblas_ip = _require_interpose_dylib("openblas")
    scipy_dylib = _find_scipy_openblas_dylib()
    ilp64_dir = tmp_path / "ilp64_ancestor_dir"
    ilp64_dir.mkdir()
    linked_ob = ilp64_dir / "libscipy_openblas_lp64.dylib"
    linked_ob.symlink_to(scipy_dylib)
    ob_snippet = f"""
import ctypes, numpy as np
lib = ctypes.CDLL({str(openblas_ip)!r})
{_BIND_DGEMM}
A = np.array([[2.0, 1.0], [0.0, 3.0]], dtype=np.float64)
B = np.array([[4.0, 0.0], [1.0, 5.0]], dtype=np.float64)
np.testing.assert_array_equal(dgemm(A, B), A @ B)
"""
    env = _openblas_cpu_env(openblas_ip, OZAKI_OPENBLAS_DYLIB=str(linked_ob))
    _run_python("-c", ob_snippet, env=env, cwd=Path.cwd(), timeout=30)


@pytest.mark.parametrize("installed", [False, True], ids=["editable", "wheel"])
def test_cli_search_paths(monkeypatch, tmp_path, installed):
    repo = tmp_path / "repo"
    package = (tmp_path / "site-packages" if installed else repo / "wrappers/python") / "metal_ozaki"
    native, build, override = package / "_native", repo / "build", tmp_path / "override"
    metal = repo / "csrc/metal"
    name = "libmetal_ozaki_interpose_accelerate.dylib"
    for directory in (metal, native):
        (directory / "shaders").mkdir(parents=True)
        (directory / "ozaki_metal_shared.h").touch()
        (directory / "shaders/ozaki_gemm_mpp.metal").touch()
    for directory in (native, build, override):
        directory.mkdir(exist_ok=True)
        (directory / name).touch()

    monkeypatch.setattr(cli, "__file__", str(package / "cli.py"))
    monkeypatch.setattr(cli, "_find_repo_root", lambda: repo)
    monkeypatch.setattr(cli, "_native_dir", lambda: native)
    monkeypatch.delenv("OZAKI_BUILD_DIR", raising=False)
    monkeypatch.delenv("OZAKI_SHADER_DIR", raising=False)
    paths = [native, build] if installed else [build, native]
    shaders = (native if installed else metal) / "shaders"
    for env in (None, {}):
        assert cli._candidate_lib_dirs(env) == paths
        assert cli.find_interpose_dylib("accelerate", env) == paths[0] / name
    env, target, dylib = cli.build_interpose_env(target="accelerate", base_env={})
    assert target == "accelerate"
    assert dylib == paths[0] / name
    assert env["OZAKI_BUILD_DIR"] == str(paths[0])
    assert env["OZAKI_SHADER_DIR"] == str(shaders)
    assert cli.find_shader_dir(None, {}) == shaders

    explicit = {"OZAKI_BUILD_DIR": str(override)}
    assert cli._candidate_lib_dirs(explicit) == [override, *paths]
    env, _, dylib = cli.build_interpose_env(target="accelerate", base_env=explicit)
    assert dylib == override / name
    assert env["OZAKI_BUILD_DIR"] == str(override)
    monkeypatch.setenv("OZAKI_BUILD_DIR", str(override))
    assert cli._candidate_lib_dirs(None) == [override, *paths]
    assert cli._candidate_lib_dirs(dict(os.environ)) == [override, *paths]
    assert cli._candidate_lib_dirs({}) == paths


def test_ilp64_basename(tmp_path):
    from metal_ozaki import _abi as lib_mod

    assert lib_mod._is_ilp64_openblas_path("/tmp/openblas64-env/libopenblas.dylib") is False
    assert lib_mod._is_ilp64_openblas_path("/tmp/ilp64-env/libopenblas.dylib") is False
    assert lib_mod._is_ilp64_openblas_path("/tmp/dir/libopenblas64.dylib") is True
    assert lib_mod._is_ilp64_openblas_path("/tmp/dir/libopenblas_ilp64.dylib") is True
    assert lib_mod._is_ilp64_openblas_path("/tmp/dir/libOpenBLAS_ILP64.dylib") is True

    # Real symlinks: LP64 target under openblas64/ilp64 parent dirs is accepted;
    # innocuous symlink pointing to an openblas64/ilp64 basename is rejected.
    lp64_dir = tmp_path / "openblas64-env"
    lp64_target_dir = tmp_path / "ilp64-real"
    lp64_dir.mkdir()
    lp64_target_dir.mkdir()
    real_lp64 = lp64_target_dir / "libscipy_openblas.dylib"
    real_lp64.write_bytes(b"lp64")
    link_lp64 = lp64_dir / "libopenblas.dylib"
    link_lp64.symlink_to(real_lp64)
    assert lib_mod._is_ilp64_openblas_path(str(link_lp64)) is False

    real_ilp64_a = tmp_path / "libopenblas64_.dylib"
    real_ilp64_b = tmp_path / "libopenblas_ilp64.dylib"
    real_ilp64_a.write_bytes(b"ilp64a")
    real_ilp64_b.write_bytes(b"ilp64b")
    link_bad_a = tmp_path / "libopenblas_a.dylib"
    link_bad_b = tmp_path / "libopenblas_b.dylib"
    link_bad_a.symlink_to(real_ilp64_a)
    link_bad_b.symlink_to(real_ilp64_b)
    assert lib_mod._is_ilp64_openblas_path(str(link_bad_a)) is True
    assert lib_mod._is_ilp64_openblas_path(str(link_bad_b)) is True
