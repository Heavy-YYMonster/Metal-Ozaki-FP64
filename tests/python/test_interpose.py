"""Subprocess end-to-end tests for DYLD_INTERPOSE libraries, packaging, and CLI."""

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
import tomllib

import numpy as np
import pytest

from metal_ozaki import cli

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS DYLD_INTERPOSE tests")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHADER_DIR = _REPO_ROOT / "csrc" / "metal" / "shaders"
_METAL_AVAILABLE_CACHE: bool | None = None


def _metal_available() -> bool:
    global _METAL_AVAILABLE_CACHE
    if _METAL_AVAILABLE_CACHE is not None:
        return _METAL_AVAILABLE_CACHE
    try:
        from metal_ozaki.metal import metal_is_available

        _METAL_AVAILABLE_CACHE = bool(metal_is_available())
    except Exception:
        _METAL_AVAILABLE_CACHE = False
    return _METAL_AVAILABLE_CACHE


_requires_metal = pytest.mark.skipif(
    not _metal_available(), reason="Metal GPU unavailable"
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
    env.pop("DYLD_INSERT_LIBRARIES", None)
    env.pop("DYLD_FORCE_FLAT_NAMESPACE", None)
    for key in (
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


def _run_py_snippet(
    code: str,
    *,
    env_extra: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    env = _base_subprocess_env(env_extra)
    return subprocess.run(
        [sys.executable, "-O", "-c", code],
        env=env,
        cwd=str(cwd or _REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _interpose_accel_env(
    *,
    emulate: str | None = None,
    s: int | None = 16,
    min_flops: int | None = 100_000,
    force_metal: bool = True,
    verbose: bool = True,
) -> dict[str, str]:
    dylib = _require_interpose_dylib("accelerate")
    extra: dict[str, str] = {
        "DYLD_INSERT_LIBRARIES": str(dylib),
        "OZAKI_BUILD_DIR": str(dylib.parent),
    }
    if s is not None:
        extra["OZAKI_S"] = str(s)
    if emulate is not None:
        extra["OZAKI_EMULATE_FP64"] = emulate
    if min_flops is not None:
        extra["OZAKI_MIN_FLOPS"] = str(min_flops)
    if force_metal:
        extra["OZAKI_FORCE_METAL"] = "1"
    if verbose:
        extra["OZAKI_VERBOSE"] = "1"
    return extra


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


@_requires_metal
def test_accelerate_interpose_large_float64_matmul_accuracy() -> None:
    """Large NumPy float64 matmul is intercepted by Metal GPU with <= 1e-14 accuracy."""
    snippet = """
import json, numpy as np
rng = np.random.default_rng(12345)
A = rng.uniform(-1.0, 1.0, size=(128, 96)).astype(np.float64)
B = rng.uniform(-1.0, 1.0, size=(96, 112)).astype(np.float64)
C = np.matmul(A, B)
print(json.dumps({
    "shape": list(C.shape),
    "sum": float(C.sum()),
    "norm": float(np.linalg.norm(C)),
    "flat_head": [float(x) for x in C.ravel()[:16]],
    "bytes_hex": C.tobytes().hex(),
}))
"""
    ref_proc = _run_py_snippet(snippet)
    assert ref_proc.returncode == 0, ref_proc.stderr
    ref = json.loads(ref_proc.stdout)
    C_ref = np.frombuffer(bytes.fromhex(ref["bytes_hex"]), dtype=np.float64).reshape(128, 112)

    ip_proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True),
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    assert "[ozaki-interpose] metal " in ip_proc.stderr, (
        f"Expected Metal interception trace in stderr, got:\n{ip_proc.stderr}"
    )

    got = json.loads(ip_proc.stdout)
    C_got = np.frombuffer(bytes.fromhex(got["bytes_hex"]), dtype=np.float64).reshape(128, 112)

    rel_err = float(np.linalg.norm(C_got - C_ref) / np.linalg.norm(C_ref))
    max_abs = float(np.max(np.abs(C_got - C_ref)))
    assert rel_err <= 1e-14, f"rel_err={rel_err:.3e}, max_abs={max_abs:.3e}"
    assert max_abs <= 1e-13, f"max_abs={max_abs:.3e}"


def test_accelerate_interpose_small_matmul_fallback_zero_recursion() -> None:
    """Small 16x16 matmul falls back cleanly to real Accelerate with 0 infinite recursion."""
    snippet = """
import json, numpy as np
rng = np.random.default_rng(7)
A = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float64)
B = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float64)
C = np.matmul(A, B)
print(json.dumps({"bytes_hex": C.tobytes().hex()}))
"""
    ref_proc = _run_py_snippet(snippet)
    assert ref_proc.returncode == 0, ref_proc.stderr
    C_ref = np.frombuffer(
        bytes.fromhex(json.loads(ref_proc.stdout)["bytes_hex"]), dtype=np.float64
    ).reshape(16, 16)

    ip_proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True),
        timeout=30.0,
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    assert "[ozaki-interpose] metal " not in ip_proc.stderr, ip_proc.stderr
    assert "[ozaki-interpose] bypass " in ip_proc.stderr, ip_proc.stderr

    C_got = np.frombuffer(
        bytes.fromhex(json.loads(ip_proc.stdout)["bytes_hex"]), dtype=np.float64
    ).reshape(16, 16)
    np.testing.assert_array_equal(C_got, C_ref)


def test_accelerate_interpose_emulate_zero_bypasses() -> None:
    """OZAKI_EMULATE_FP64=0 passes straight through to real Accelerate."""
    snippet = """
import json, numpy as np
rng = np.random.default_rng(99)
A = rng.uniform(-1.0, 1.0, size=(128, 128)).astype(np.float64)
B = rng.uniform(-1.0, 1.0, size=(128, 128)).astype(np.float64)
C = np.matmul(A, B)
print(json.dumps({"bytes_hex": C.tobytes().hex()}))
"""
    ref_proc = _run_py_snippet(snippet)
    assert ref_proc.returncode == 0, ref_proc.stderr
    C_ref = np.frombuffer(
        bytes.fromhex(json.loads(ref_proc.stdout)["bytes_hex"]), dtype=np.float64
    ).reshape(128, 128)

    ip_proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(
            emulate="0", s=16, min_flops=100_000, force_metal=True, verbose=True
        ),
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    assert "[ozaki-interpose] metal " not in ip_proc.stderr, ip_proc.stderr

    C_got = np.frombuffer(
        bytes.fromhex(json.loads(ip_proc.stdout)["bytes_hex"]), dtype=np.float64
    ).reshape(128, 128)
    np.testing.assert_array_equal(C_got, C_ref)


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
    ref_proc = _run_py_snippet(snippet)
    assert ref_proc.returncode == 0, ref_proc.stderr
    ref = json.loads(ref_proc.stdout)

    ip_proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True),
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    assert "[ozaki-interpose] fallback " in ip_proc.stderr, (
        f"Expected Metal non-finite fallback trace in stderr, got:\n{ip_proc.stderr}"
    )

    got = json.loads(ip_proc.stdout)
    assert got["nan_row_all_nan"] is True
    assert got["nan_other_finite"] is True
    assert got["inf_col_all_posinf"] is True
    assert got["inf_other_finite"] is True

    C_nan_ref = np.frombuffer(bytes.fromhex(ref["c_nan_hex"]), dtype=np.float64).reshape(96, 96)
    C_nan_got = np.frombuffer(bytes.fromhex(got["c_nan_hex"]), dtype=np.float64).reshape(96, 96)
    C_inf_ref = np.frombuffer(bytes.fromhex(ref["c_inf_hex"]), dtype=np.float64).reshape(96, 96)
    C_inf_got = np.frombuffer(bytes.fromhex(got["c_inf_hex"]), dtype=np.float64).reshape(96, 96)

    np.testing.assert_array_equal(np.isnan(C_nan_got), np.isnan(C_nan_ref))
    np.testing.assert_array_equal(np.isposinf(C_inf_got), np.isposinf(C_inf_ref))
    finite_mask = np.isfinite(C_nan_ref)
    np.testing.assert_allclose(C_nan_got[finite_mask], C_nan_ref[finite_mask], rtol=1e-14, atol=1e-14)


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
    ref_proc = _run_py_snippet(snippet)
    assert ref_proc.returncode == 0, ref_proc.stderr
    ref = json.loads(ref_proc.stdout)

    ip_proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True),
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    metal_hits = ip_proc.stderr.count("[ozaki-interpose] metal ")
    assert metal_hits >= 8, f"Expected >= 8 Metal hits across layout cases, got {metal_hits}:\n{ip_proc.stderr}"

    got = json.loads(ip_proc.stdout)
    for name, ref_entry in ref.items():
        shape = tuple(ref_entry["shape"])
        C_ref = np.frombuffer(bytes.fromhex(ref_entry["hex"]), dtype=np.float64).reshape(shape)
        C_got = np.frombuffer(bytes.fromhex(got[name]["hex"]), dtype=np.float64).reshape(shape)
        rel_err = float(np.linalg.norm(C_got - C_ref) / np.linalg.norm(C_ref))
        assert rel_err <= 1e-14, f"case={name}: rel_err={rel_err:.3e}"


@_requires_metal
def test_accelerate_interpose_direct_fortran_and_lp64_symbols() -> None:
    """Verify Fortran dgemm$NEWLAPACK and legacy cblas_dgemm interposition + fallback."""
    snippet = """
import ctypes, json, numpy as np
accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

# 1. Fortran dgemm$NEWLAPACK (ColMajor)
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
C_expected = 1.25 * (A @ B) - 0.5 * C0
rel_err = float(np.linalg.norm(C - C_expected) / np.linalg.norm(C_expected))
print(json.dumps({"rel_err": rel_err}))
"""
    ip_proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True),
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    assert "[ozaki-interpose] metal dgemm$NEWLAPACK" in ip_proc.stderr, ip_proc.stderr
    res = json.loads(ip_proc.stdout)
    assert res["rel_err"] <= 1e-14


@_requires_metal
def test_accelerate_interpose_real_twolevel_c_binary(tmp_path: Path) -> None:
    """Real TWOLEVEL C binary linked to Accelerate intercepted via DYLD_INSERT_LIBRARIES."""
    accel_dylib = _require_interpose_dylib("accelerate")
    src = tmp_path / "twolevel_accel_probe.c"
    exe = tmp_path / "twolevel_accel_probe"
    src.write_text(
        r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double check_case(int M, int N, int K, double alpha, double beta) {
    double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
    double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
    double *C = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
    double *R = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
    for (int i = 0; i < M * K; i++) A[i] = sin(0.013 * (double)(i + 1));
    for (int i = 0; i < K * N; i++) B[i] = cos(0.017 * (double)(i + 2));
    for (int i = 0; i < M * N; i++) {
        double v = 0.25 * sin(0.019 * (double)(i + 3));
        C[i] = v;
        R[i] = v;
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, alpha, A, K, B, N, beta, C, N);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += A[i * K + k] * B[k * N + j];
            double ref = alpha * acc + beta * R[i * N + j];
            double d = C[i * N + j] - ref;
            num += d * d;
            den += ref * ref;
        }
    }
    free(A); free(B); free(C); free(R);
    return sqrt(num) / sqrt(den);
}

int main(void) {
    double err_lg = check_case(96, 72, 80, 1.25, -0.5);
    double err_sm = check_case(12, 12, 12, 1.0, 0.25);
    printf("{\"err_lg\": %.16e, \"err_sm\": %.16e}\n", err_lg, err_sm);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "clang",
            "-O2",
            "-DACCELERATE_NEW_LAPACK",
            str(src),
            "-framework",
            "Accelerate",
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    hdr = subprocess.check_output(["otool", "-hv", str(exe)], text=True)
    assert "TWOLEVEL" in hdr, hdr

    env = _base_subprocess_env(
        _interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True)
    )
    proc = subprocess.run(
        [str(exe)], env=env, capture_output=True, text=True, timeout=60.0, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "[ozaki-interpose] metal cblas_dgemm$NEWLAPACK" in proc.stderr, proc.stderr
    assert "[ozaki-interpose] bypass cblas_dgemm$NEWLAPACK" in proc.stderr, proc.stderr
    res = json.loads(proc.stdout)
    assert res["err_lg"] <= 1e-14, res
    assert res["err_sm"] <= 1e-14, res


@_requires_metal
def test_openblas_interpose_real_flat_namespace_c_binary_without_env(tmp_path: Path) -> None:
    """Real -Wl,-flat_namespace C binary linked to scipy_openblas32 WITHOUT OZAKI_OPENBLAS_DYLIB."""
    openblas_dylib = _require_interpose_dylib("openblas")
    scipy_dylib = _find_scipy_openblas_dylib()

    src = tmp_path / "flat_scipy_probe.c"
    exe = tmp_path / "flat_scipy_probe"
    src.write_text(
        r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void scipy_cblas_dgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

static double check_case(int M, int N, int K, double alpha, double beta) {
    double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
    double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
    double *C = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
    double *R = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
    for (int i = 0; i < M * K; i++) A[i] = sin(0.011 * (double)(i + 1));
    for (int i = 0; i < K * N; i++) B[i] = cos(0.015 * (double)(i + 2));
    for (int i = 0; i < M * N; i++) {
        double v = 0.5 * cos(0.021 * (double)(i + 3));
        C[i] = v;
        R[i] = v;
    }
    scipy_cblas_dgemm(101, 111, 111, M, N, K, alpha, A, K, B, N, beta, C, N);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += A[i * K + k] * B[k * N + j];
            double ref = alpha * acc + beta * R[i * N + j];
            double d = C[i * N + j] - ref;
            num += d * d;
            den += ref * ref;
        }
    }
    free(A); free(B); free(C); free(R);
    return sqrt(num) / sqrt(den);
}

int main(void) {
    double err_lg = check_case(96, 72, 80, 1.0, 0.0);
    double err_sm = check_case(12, 12, 12, 1.5, -0.25);
    printf("{\"err_lg\": %.16e, \"err_sm\": %.16e}\n", err_lg, err_sm);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "clang",
            "-O2",
            "-Wl,-flat_namespace",
            str(src),
            str(scipy_dylib),
            f"-Wl,-rpath,{scipy_dylib.parent}",
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )

    env = _base_subprocess_env({
        "DYLD_INSERT_LIBRARIES": str(openblas_dylib),
        "OZAKI_BUILD_DIR": str(openblas_dylib.parent),
        "OZAKI_S": "16",
        "OZAKI_MIN_FLOPS": "100000",
        "OZAKI_FORCE_METAL": "1",
        "OZAKI_VERBOSE": "1",
    })
    assert "OZAKI_OPENBLAS_DYLIB" not in env
    assert "OPENBLAS_DYLIB" not in env

    proc = subprocess.run(
        [str(exe)], env=env, capture_output=True, text=True, timeout=60.0, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "[ozaki-interpose] metal scipy_cblas_dgemm" in proc.stderr, proc.stderr
    assert "[ozaki-interpose] bypass scipy_cblas_dgemm" in proc.stderr, proc.stderr
    res = json.loads(proc.stdout)
    assert res["err_lg"] <= 1e-14, res
    assert res["err_sm"] <= 1e-14, res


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

rng = np.random.default_rng(8080)
A = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
B = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
C = np.full((12, 12), -999.0, dtype=np.float64)
fn(101, 111, 111, 12, 12, 12, 1.0, A.ctypes.data_as(c_dbl_p), 12,
   B.ctypes.data_as(c_dbl_p), 12, 0.0, C.ctypes.data_as(c_dbl_p), 12)
ref = A @ B
print(json.dumps({{
    "rel_err": float(np.linalg.norm(C - ref) / np.linalg.norm(ref)),
}}))
"""
    proc = _run_py_snippet(
        snippet,
        env_extra={
            "OZAKI_BUILD_DIR": str(openblas_dylib.parent),
            "OZAKI_EMULATE_FP64": "0",
        },
    )
    assert proc.returncode == 0, proc.stderr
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
A = np.ones((4, 4), dtype=np.float64)
B = np.ones((4, 4), dtype=np.float64)
C = np.zeros((4, 4), dtype=np.float64)
fn(101, 111, 111, 4, 4, 4, 1.0, A.ctypes.data_as(c_dbl_p), 4,
   B.ctypes.data_as(c_dbl_p), 4, 0.0, C.ctypes.data_as(c_dbl_p), 4)
"""
    proc = _run_py_snippet(
        snippet,
        env_extra={
            "OZAKI_BUILD_DIR": str(openblas_dylib.parent),
            "OZAKI_EMULATE_FP64": "0",
        },
    )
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

rng = np.random.default_rng(4242)
# Large call -> Metal GPU
A_lg = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(96, 80)), dtype=np.float64)
B_lg = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(80, 72)), dtype=np.float64)
C_lg = np.zeros((96, 72), dtype=np.float64)
fn(101, 111, 111, 96, 72, 80, 1.0, A_lg.ctypes.data_as(c_dbl_p), 80,
   B_lg.ctypes.data_as(c_dbl_p), 72, 0.0, C_lg.ctypes.data_as(c_dbl_p), 72)

# Small call -> real scipy_openblas32 fallback
A_sm = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
B_sm = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(12, 12)), dtype=np.float64)
C_sm = np.zeros((12, 12), dtype=np.float64)
fn(101, 111, 111, 12, 12, 12, 1.0, A_sm.ctypes.data_as(c_dbl_p), 12,
   B_sm.ctypes.data_as(c_dbl_p), 12, 0.0, C_sm.ctypes.data_as(c_dbl_p), 12)

ref_lg = A_lg @ B_lg
ref_sm = A_sm @ B_sm
print(json.dumps({{
    "rel_err_lg": float(np.linalg.norm(C_lg - ref_lg) / np.linalg.norm(ref_lg)),
    "rel_err_sm": float(np.linalg.norm(C_sm - ref_sm) / np.linalg.norm(ref_sm)),
}}))
"""
    proc = _run_py_snippet(
        snippet,
        env_extra={
            "OZAKI_BUILD_DIR": str(openblas_dylib.parent),
            "OZAKI_S": "16",
            "OZAKI_MIN_FLOPS": "100000",
            "OZAKI_FORCE_METAL": "1",
            "OZAKI_VERBOSE": "1",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "[ozaki-interpose] metal scipy_cblas_dgemm" in proc.stderr, proc.stderr
    assert "[ozaki-interpose] bypass scipy_cblas_dgemm" in proc.stderr, proc.stderr
    res = json.loads(proc.stdout)
    assert res["rel_err_lg"] <= 1e-14
    assert res["rel_err_sm"] <= 1e-14


def test_cli_module_subcommands_doctor_run_and_dry_run() -> None:
    """Verify `python -m metal_ozaki.cli {doctor,run}` subcommand dispatch and full --dry-run env."""
    accel_dylib = _require_interpose_dylib("accelerate")
    env = _base_subprocess_env({"OZAKI_BUILD_DIR": str(accel_dylib.parent)})

    # 1. `python -m metal_ozaki.cli doctor --json`
    doc_proc = subprocess.run(
        [sys.executable, "-O", "-m", "metal_ozaki.cli", "doctor", "--json"],
        env=env,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert doc_proc.returncode == 0, doc_proc.stderr
    payload = json.loads(doc_proc.stdout)
    assert payload["interpose"]["accelerate_dylib"] == str(accel_dylib)
    assert payload["interpose"]["openblas_dylib"] is not None
    assert "status" in payload["mlx"]

    # 2. `python -m metal_ozaki.cli run --dry-run -- echo hi`
    run_dry = subprocess.run(
        [sys.executable, "-O", "-m", "metal_ozaki.cli", "run", "--dry-run", "--", "echo", "hi"],
        env=env,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert run_dry.returncode == 0, run_dry.stderr
    dry_info = json.loads(run_dry.stdout)
    assert dry_info["cmd"] == ["echo", "hi"]
    assert dry_info["OZAKI_EMULATE_FP64"] == "1"
    assert dry_info["OZAKI_BUILD_DIR"] == str(accel_dylib.parent)
    assert "DYLD_FORCE_FLAT_NAMESPACE" in dry_info

    # 3. `python -m metal_ozaki.cli run --target openblas --dry-run -- echo ob` exposes DYLD_FORCE_FLAT_NAMESPACE
    ob_dry = subprocess.run(
        [
            sys.executable,
            "-O",
            "-m",
            "metal_ozaki.cli",
            "run",
            "--target",
            "openblas",
            "--dry-run",
            "--",
            "echo",
            "ob",
        ],
        env=env,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert ob_dry.returncode == 0, ob_dry.stderr
    ob_info = json.loads(ob_dry.stdout)
    assert ob_info["target"] == "openblas"
    assert ob_info["DYLD_FORCE_FLAT_NAMESPACE"] == "1"
    assert ob_info["OZAKI_BUILD_DIR"] == str(accel_dylib.parent)
    assert "libmetal_ozaki_interpose_openblas.dylib" in ob_info["DYLD_INSERT_LIBRARIES"]

    # 4. `python -m metal_ozaki.cli --help` lists subcommands; unknown subcommand returns 2
    help_proc = subprocess.run(
        [sys.executable, "-O", "-m", "metal_ozaki.cli", "--help"],
        env=env,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "doctor" in help_proc.stdout and "run" in help_proc.stdout

    bad_sub = subprocess.run(
        [sys.executable, "-O", "-m", "metal_ozaki.cli", "bogus_subcmd"],
        env=env,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert bad_sub.returncode == 2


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


def test_cli_doctor_and_run_smoke() -> None:
    """Smoke test metal-ozaki-doctor and metal-ozaki-run helpers under python -O (zero bare asserts)."""
    accel_dylib = _require_interpose_dylib("accelerate")
    build_env = {"OZAKI_BUILD_DIR": str(accel_dylib.parent)}

    # 1. metal-ozaki-doctor human & JSON output
    doc_proc = _run_py_snippet(
        "import sys; from metal_ozaki.cli import main_doctor; sys.exit(main_doctor([]))",
        env_extra=build_env,
    )
    assert doc_proc.returncode == 0, doc_proc.stderr
    assert "Interpose (Accel):" in doc_proc.stdout
    assert "Interpose (OpenBLAS):" in doc_proc.stdout
    assert "MLX Extension:" in doc_proc.stdout

    doc_json_proc = _run_py_snippet(
        "import sys; from metal_ozaki.cli import main_doctor; sys.exit(main_doctor(['--json']))",
        env_extra=build_env,
    )
    assert doc_json_proc.returncode == 0, doc_json_proc.stderr
    payload = json.loads(doc_json_proc.stdout)
    assert payload["interpose"]["accelerate_dylib"] == str(accel_dylib)
    assert payload["interpose"]["openblas_dylib"] is not None
    assert "status" in payload["mlx"]
    assert payload["mlx"]["extension_module"] != "metal_ozaki.mlx_ext"

    # 2. metal-ozaki-run --dry-run
    dry_proc = _run_py_snippet(
        "import sys; from metal_ozaki.cli import main_run; "
        "sys.exit(main_run(['--s', '14', '--min-flops', '100000', '--target', 'accelerate', "
        "'--verbose', '--dry-run', '--', 'echo', 'ok']))",
        env_extra=build_env,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    dry_info = json.loads(dry_proc.stdout)
    assert dry_info["target"] == "accelerate"
    assert dry_info["OZAKI_S"] == "14"
    assert dry_info["OZAKI_MIN_FLOPS"] == "100000"
    assert dry_info["OZAKI_EMULATE_FP64"] == "1"
    assert dry_info["OZAKI_BUILD_DIR"] == str(accel_dylib.parent)
    assert dry_info["DYLD_FORCE_FLAT_NAMESPACE"] is None
    assert dry_info["cmd"] == ["echo", "ok"]

    # 3. metal-ozaki-run --target openblas --dry-run sets DYLD_FORCE_FLAT_NAMESPACE=1
    ob_dry_proc = _run_py_snippet(
        "import sys; from metal_ozaki.cli import main_run; "
        "sys.exit(main_run(['--target', 'openblas', '--dry-run', '--', 'echo', 'ob']))",
        env_extra=build_env,
    )
    assert ob_dry_proc.returncode == 0, ob_dry_proc.stderr
    ob_dry = json.loads(ob_dry_proc.stdout)
    assert ob_dry["target"] == "openblas"
    assert ob_dry["DYLD_FORCE_FLAT_NAMESPACE"] == "1"
    assert ob_dry["OZAKI_BUILD_DIR"] == str(accel_dylib.parent)
    assert "libmetal_ozaki_interpose_openblas.dylib" in ob_dry["DYLD_INSERT_LIBRARIES"]

    # 4. Error handling: missing command returns 2
    bad_proc = _run_py_snippet(
        "import sys; from metal_ozaki.cli import main_run; sys.exit(main_run(['--s', '16']))",
        env_extra=build_env,
    )
    assert bad_proc.returncode == 2


@_requires_metal
def test_cli_run_end_to_end_metal_from_unrelated_cwd(tmp_path: Path) -> None:
    """metal-ozaki-run launches NumPy on Metal FP64 cleanly from an unrelated working directory."""
    accel_dylib = _require_interpose_dylib("accelerate")
    build_env = {"OZAKI_BUILD_DIR": str(accel_dylib.parent)}
    run_code = (
        "import sys; from metal_ozaki.cli import main_run; "
        "sys.exit(main_run(["
        "'--s', '16', '--min-flops', '100000', '--target', 'auto', "
        "'--force-metal', '--verbose', '--', "
        f"{sys.executable!r}, '-O', '-c', "
        "\"import numpy as np; A=np.ones((96,96)); B=np.ones((96,96)); C=A@B; "
        "print(float(C[0,0]))\""
        "]))"
    )
    run_proc = _run_py_snippet(run_code, env_extra=build_env, cwd=tmp_path)
    assert run_proc.returncode == 0, run_proc.stderr
    assert "[ozaki-interpose] metal " in run_proc.stderr, run_proc.stderr
    assert abs(float(run_proc.stdout.strip()) - 96.0) <= 1e-12


@_requires_metal
def test_accelerate_interpose_auto_shader_dir_and_complex128_and_threads(tmp_path: Path) -> None:
    """Constructor auto-discovers shaders from unrelated CWD; complex128 & threads are safe."""
    accel_dylib = _require_interpose_dylib("accelerate")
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
    ref_proc = _run_py_snippet(snippet, cwd=tmp_path)
    assert ref_proc.returncode == 0, ref_proc.stderr
    ref = json.loads(ref_proc.stdout)

    # Explicitly drop OZAKI_SHADER_DIR to verify constructor auto-discovery from tmp_path.
    env = _base_subprocess_env({
        "DYLD_INSERT_LIBRARIES": str(accel_dylib),
        "OZAKI_S": "16",
        "OZAKI_MIN_FLOPS": "100000",
        "OZAKI_FORCE_METAL": "1",
        "OZAKI_VERBOSE": "1",
    })
    env.pop("OZAKI_SHADER_DIR", None)
    env.pop("OZAKI_BUILD_DIR", None)
    ip_proc = subprocess.run(
        [sys.executable, "-O", "-c", snippet],
        env=env,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert ip_proc.returncode == 0, ip_proc.stderr
    assert ip_proc.stderr.count("[ozaki-interpose] metal ") >= 4, ip_proc.stderr

    got = json.loads(ip_proc.stdout)
    for (r_lg, r_sm), (g_lg, g_sm) in zip(ref["thread_norms"], got["thread_norms"], strict=True):
        assert abs(r_lg - g_lg) / max(1.0, abs(r_lg)) <= 1e-14
        assert abs(r_sm - g_sm) / max(1.0, abs(r_sm)) <= 1e-14

    Zc_ref = np.frombuffer(bytes.fromhex(ref["z_hex"]), dtype=np.complex128).reshape(64, 64)
    Zc_got = np.frombuffer(bytes.fromhex(got["z_hex"]), dtype=np.complex128).reshape(64, 64)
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
    ref_z = _run_py_snippet(z_snippet)
    assert ref_z.returncode == 0, ref_z.stderr
    Zc_ref = np.frombuffer(
        bytes.fromhex(json.loads(ref_z.stdout)["z_hex"]), dtype=np.complex128
    ).reshape(64, 64)

    # OZAKI_S explicitly omitted -> ZGEMM must run s=18 (2M true-FP64 default), not 16.
    z_proc = _run_py_snippet(
        z_snippet,
        env_extra=_interpose_accel_env(s=None, min_flops=100_000, force_metal=True, verbose=True),
    )
    assert z_proc.returncode == 0, z_proc.stderr
    assert "[ozaki-interpose] metal cblas_zgemm" in z_proc.stderr, z_proc.stderr
    assert "s=18," in z_proc.stderr, f"Expected ZGEMM default s=18 in stderr, got:\n{z_proc.stderr}"
    Zc_got = np.frombuffer(
        bytes.fromhex(json.loads(z_proc.stdout)["z_hex"]), dtype=np.complex128
    ).reshape(64, 64)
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
    hi_env = _interpose_accel_env(s=None, min_flops=100_000, force_metal=True, verbose=True)
    hi_env["OZAKI_S"] = "999999999999999999999999999999999"
    hi_proc = _run_py_snippet(d_snippet, env_extra=hi_env)
    assert hi_proc.returncode == 0, hi_proc.stderr
    assert "s=24," in hi_proc.stderr, f"Expected ERANGE clamp to s=24, got:\n{hi_proc.stderr}"

    lo_env = _interpose_accel_env(s=None, min_flops=100_000, force_metal=True, verbose=True)
    lo_env["OZAKI_S"] = "-999999999999999999999999999999999"
    lo_proc = _run_py_snippet(d_snippet, env_extra=lo_env)
    assert lo_proc.returncode == 0, lo_proc.stderr
    assert "s=1," in lo_proc.stderr, f"Expected ERANGE clamp to s=1, got:\n{lo_proc.stderr}"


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
    proc = _run_py_snippet(
        snippet,
        env_extra=_interpose_accel_env(s=16, min_flops=100_000, force_metal=True, verbose=True),
        timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr
    # Only the parent call should execute on Metal (exactly 1 hit).
    assert proc.stderr.count("[ozaki-interpose] metal ") == 1, proc.stderr
    res = json.loads(proc.stdout)
    assert res["ok_pre"] is True and res["val_pre"] == "96.0"
    assert abs(res["parent_val"] - 96.0) <= 1e-12
    assert res["ok_post"] is True and res["val_post"] == "96.0"


def test_setup_py_packaging_portable_flag_flip_manifest_and_wheel_tag(tmp_path: Path) -> None:
    """Verify pyproject.toml, MANIFEST.in, portable default wheel build, flag-flip & wheel tag."""
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    build_reqs = pyproject["build-system"]["requires"]
    assert any(r.startswith("setuptools") for r in build_reqs)
    assert any(r.startswith("wheel") for r in build_reqs)

    scripts = pyproject["project"]["scripts"]
    assert scripts["metal-ozaki-doctor"] == "metal_ozaki.cli:main_doctor"
    assert scripts["metal-ozaki-run"] == "metal_ozaki.cli:main_run"
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert any(d.startswith("mlx") for d in opt_deps["mlx"])
    assert any(d.startswith("nanobind") for d in opt_deps["mlx"])
    assert any(d.startswith("pytest") for d in opt_deps["dev"])

    # Verify MANIFEST.in & .gitignore hygiene.
    manifest_text = (_REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    required_entries = [
        "recursive-include csrc *",
        "recursive-include extensions/mlx *",
        "include Makefile",
        "include README.md",
        "include build_manifest.json",
        "include pyproject.toml",
        "include setup.py",
        "prune build",
        "prune archive",
        "prune tools",
        "prune wrappers/python/metal_ozaki/_native",
    ]
    if (_REPO_ROOT / "AGENTS.md").is_file():
        required_entries.append("include AGENTS.md")
    for required_entry in required_entries:
        assert required_entry in manifest_text, f"Missing {required_entry!r} in MANIFEST.in"

    gitignore_text = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "wrappers/python/metal_ozaki/_native/" in gitignore_text

    spec = importlib.util.spec_from_file_location("ozaki_setup_mod", _REPO_ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    setup_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_mod)

    pkg_build = tmp_path / "pkg_build"
    native_stage = tmp_path / "ozaki_native"
    stale_shader = native_stage / "shaders" / "ozaki_batched_proto.metal"
    stale_shader.parent.mkdir(parents=True)
    stale_shader.write_text("// From an older wheel build", encoding="utf-8")
    env_keys = ("MPFR_DIR", "GMP_DIR", "LIBOMP_DIR", "OZAKI_WHEEL_WITH_MPFR", "OZAKI_WHEEL_WITH_OMP")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        # 1. Default portable build (ALL opt-in vars unset -> ZERO /opt/homebrew/ deps!).
        for k in env_keys:
            os.environ.pop(k, None)
        artifacts = setup_mod.build_native_libraries(
            _REPO_ROOT, pkg_build, native_stage, force=True
        )
        assert len(artifacts) == 4
        assert (pkg_build / "obj_pkg" / ".ozaki_build_flags.json").is_file()

        for dylib_name in (
            "libmetal_ozaki_core.dylib",
            "libmetal_ozaki.dylib",
            "libmetal_ozaki_interpose_accelerate.dylib",
            "libmetal_ozaki_interpose_openblas.dylib",
        ):
            staged_dylib = native_stage / dylib_name
            assert staged_dylib.is_file(), f"Missing staged {dylib_name}"
            links = subprocess.check_output(["otool", "-L", str(staged_dylib)], text=True)
            assert "/opt/homebrew/" not in links, f"Homebrew dep leaked in {dylib_name}:\n{links}"
            assert "libmpfr" not in links, links
            assert "libomp" not in links, links
            if dylib_name != "libmetal_ozaki_interpose_accelerate.dylib":
                assert "Accelerate" not in links, links

        assert (native_stage / "ozaki_metal_shared.h").is_file()
        assert (native_stage / "shaders" / "ozaki_gemm_mpp.metal").is_file()
        assert (native_stage / "shaders" / "ozaki_crt.metal").is_file()
        assert (native_stage / "shaders" / "ozaki_crt_high_s.metal").is_file()
        assert (native_stage / "shaders" / "ozaki_batched.metal").is_file()
        assert not stale_shader.exists()

        # 2. Stale-object flag-flip cache invalidation test (force=False!).
        has_brew_mpfr = Path("/opt/homebrew/opt/mpfr").is_dir() and Path("/opt/homebrew/opt/gmp").is_dir()
        has_brew_omp = Path("/opt/homebrew/opt/libomp").is_dir()
        if has_brew_mpfr or has_brew_omp:
            if has_brew_mpfr:
                os.environ["OZAKI_WHEEL_WITH_MPFR"] = "1"
            if has_brew_omp:
                os.environ["OZAKI_WHEEL_WITH_OMP"] = "1"
            setup_mod.build_native_libraries(_REPO_ROOT, pkg_build, native_stage, force=False)
            opt_links = subprocess.check_output(
                ["otool", "-L", str(native_stage / "libmetal_ozaki_core.dylib")], text=True
            )
            if has_brew_mpfr:
                assert "libmpfr" in opt_links
            if has_brew_omp:
                assert "libomp" in opt_links

            # Flip BACK to portable default with force=False -> must invalidate stale .o files!
            for k in env_keys:
                os.environ.pop(k, None)
            setup_mod.build_native_libraries(_REPO_ROOT, pkg_build, native_stage, force=False)
            clean_links = subprocess.check_output(
                ["otool", "-L", str(native_stage / "libmetal_ozaki_core.dylib")], text=True
            )
            assert "/opt/homebrew/" not in clean_links, clean_links
            assert "libmpfr" not in clean_links, clean_links
            assert "libomp" not in clean_links, clean_links
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 3. Verify wheel tag helper inspects build_py.build_lib & build_ext.build_lib
    #    even when bdist_dir is empty (works with or without setuptools installed).
    build_lib_dir = tmp_path / "fake_build_lib"
    empty_bdist_dir = tmp_path / "empty_bdist_dir"
    (build_lib_dir / "metal_ozaki").mkdir(parents=True)
    empty_bdist_dir.mkdir(parents=True)

    class _FakeSubCmd:
        def __init__(self, build_lib: Path) -> None:
            self.build_lib = str(build_lib)

    class _FakeBdistWheel:
        def __init__(self, bdist_dir: Path, build_lib: Path) -> None:
            self.bdist_dir = str(bdist_dir)
            self._build_lib = build_lib

        def get_finalized_command(self, name: str) -> _FakeSubCmd:
            if name in ("build_py", "build_ext"):
                return _FakeSubCmd(self._build_lib)
            raise KeyError(name)

    fake_bdist = _FakeBdistWheel(empty_bdist_dir, build_lib_dir)
    saved_deploy_target = os.environ.pop("MACOSX_DEPLOYMENT_TARGET", None)
    try:
        tag_no_mlx = setup_mod._compute_wheel_tag(
            fake_bdist, "cp312", "cp312", "macosx_15_0_arm64"
        )
        assert tag_no_mlx == ("py3", "none", "macosx_15_0_arm64"), tag_no_mlx

        fake_so = build_lib_dir / "metal_ozaki" / "_ozaki_mlx.cpython-312-darwin.so"
        fake_so.write_bytes(b"")
        tag_with_mlx = setup_mod._compute_wheel_tag(
            fake_bdist, "cp312", "cp312", "macosx_15_0_arm64"
        )
        assert tag_with_mlx == ("cp312", "cp312", "macosx_15_0_arm64"), tag_with_mlx
    finally:
        if saved_deploy_target is not None:
            os.environ["MACOSX_DEPLOYMENT_TARGET"] = saved_deploy_target

    # 4. Verify single-compilation guard across build_py + build_ext and build_temp isolation.
    class _FakeDist:
        pass

    class _FakeBuildCmd:
        def __init__(self, dist: _FakeDist, build_temp: Path, build_lib: Path) -> None:
            self.distribution = dist
            self.build_temp = str(build_temp)
            self.build_lib = str(build_lib)
            self.force = False

    fake_dist = _FakeDist()
    fake_temp = tmp_path / "setuptools_temp"
    fake_stage_lib = tmp_path / "setuptools_lib"
    fake_pkg_dest = fake_stage_lib / "metal_ozaki"
    build_calls: list[Path] = []
    stage_calls: list[Path] = []
    orig_build_native = setup_mod.build_native_libraries
    orig_stage_bundle = setup_mod.stage_native_bundle
    orig_mlx_build = setup_mod.maybe_build_mlx_extension
    try:
        def _fake_build(repo_root: Path, build_dir: Path, **kwargs: object) -> dict[str, Path]:
            build_calls.append(build_dir)
            return artifacts

        def _fake_stage(repo_root: Path, arts: dict[str, Path], ndir: Path) -> Path:
            stage_calls.append(ndir)
            return ndir

        setup_mod.build_native_libraries = _fake_build
        setup_mod.stage_native_bundle = _fake_stage
        setup_mod.maybe_build_mlx_extension = lambda *a, **kw: None

        cmd_py = _FakeBuildCmd(fake_dist, fake_temp, fake_stage_lib)
        cmd_ext = _FakeBuildCmd(fake_dist, fake_temp, fake_stage_lib)
        setup_mod._ensure_native_built_and_staged(cmd_py, fake_pkg_dest)
        setup_mod._ensure_native_built_and_staged(cmd_ext, fake_pkg_dest)
    finally:
        setup_mod.build_native_libraries = orig_build_native
        setup_mod.stage_native_bundle = orig_stage_bundle
        setup_mod.maybe_build_mlx_extension = orig_mlx_build

    assert len(build_calls) == 1, f"Expected 1 native build across build_py+build_ext, got {build_calls}"
    assert len(stage_calls) == 1, f"Expected 1 stage across build_py+build_ext, got {stage_calls}"
    assert build_calls[0].is_relative_to(fake_temp.resolve()), build_calls[0]

    # Also exercise real OzakiBdistWheel when setuptools is installed.
    if importlib.util.find_spec("setuptools") is not None:
        dist_cls, cmdclass = setup_mod._build_cmdclass()
        if "bdist_wheel" in cmdclass:
            dist = dist_cls({"name": "metal-ozaki-fp64", "version": "0.1.0"})
            dist.cmdclass = cmdclass
            bdist_cmd = cmdclass["bdist_wheel"](dist)
            bdist_cmd.bdist_dir = str(empty_bdist_dir)
            build_py_cmd = dist.get_command_obj("build_py")
            build_py_cmd.build_lib = str(build_lib_dir)
            build_py_cmd.ensure_finalized()
            build_ext_cmd = dist.get_command_obj("build_ext")
            build_ext_cmd.build_lib = str(build_lib_dir)
            build_ext_cmd.ensure_finalized()
            bdist_cmd.ensure_finalized()
            real_tag = bdist_cmd.get_tag()
            assert real_tag[0] != "py3" and real_tag[1] != "none", real_tag
    shutil.rmtree(build_lib_dir)


@_requires_metal
def test_audit_closeout_strided_subview_empty_shader_cli_and_stale_mlx(tmp_path: Path, monkeypatch) -> None:
    """Regressions: blocked strided subview GPU offload, empty OZAKI_SHADER_DIR, CLI defaults, stale .so purge."""
    from metal_ozaki import cli as cli_mod

    accel_dylib = _require_interpose_dylib("accelerate")

    # 1. _candidate_lib_dirs() puts _build_dir() ahead of _native_dir().
    monkeypatch.delenv("OZAKI_BUILD_DIR", raising=False)
    cand = cli_mod._candidate_lib_dirs()
    assert cand.index(cli_mod._build_dir()) <= cand.index(cli_mod._native_dir())

    # 2. build_interpose_env(s=None) leaves OZAKI_S unset & preserves inherited OZAKI_S.
    env_unset, _, _ = cli_mod.build_interpose_env(
        target="accelerate", base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent)}
    )
    assert "OZAKI_S" not in env_unset
    env_inherit, _, _ = cli_mod.build_interpose_env(
        target="accelerate", base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent), "OZAKI_S": "18"}
    )
    assert env_inherit["OZAKI_S"] == "18"
    env_explicit, _, _ = cli_mod.build_interpose_env(
        target="accelerate", s=14, base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent), "OZAKI_S": "18"}
    )
    assert env_explicit["OZAKI_S"] == "14"

    # 3. Empty OZAKI_SHADER_DIR="" still auto-discovers shaders, AND disjoint strided
    #    blocked ColMajor subviews (A22 -= L21 @ U12 in one shared array) offload to Metal!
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
expected = A[NB:, NB:] - A[NB:, :NB] @ A[:NB, NB:]

base = A.ctypes.data
# ColMajor offsets inside single shared buffer: L21=A[NB:, :NB], U12=A[:NB, NB:], A22=A[NB:, NB:]
p_l21 = ctypes.cast(base + NB * 8, dbl_p)
p_u12 = ctypes.cast(base + (NB * N) * 8, dbl_p)
p_a22 = ctypes.cast(base + (NB * N + NB) * 8, dbl_p)
fn(102, 111, 111, M, M, NB, -1.0, p_l21, N, p_u12, N, 1.0, p_a22, N)

rel = float(np.linalg.norm(A[NB:, NB:] - expected) / np.linalg.norm(expected))
print(json.dumps({"rel": rel}))
"""
    env_sub = _base_subprocess_env({
        "DYLD_INSERT_LIBRARIES": str(accel_dylib),
        "OZAKI_SHADER_DIR": "",
        "OZAKI_MIN_FLOPS": "100000",
        "OZAKI_FORCE_METAL": "1",
        "OZAKI_VERBOSE": "1",
    })
    env_sub.pop("OZAKI_BUILD_DIR", None)
    env_sub.pop("OZAKI_S", None)
    sub_proc = subprocess.run(
        [sys.executable, "-O", "-c", subview_snippet],
        env=env_sub,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert sub_proc.returncode == 0, sub_proc.stderr
    assert "[ozaki-interpose] metal cblas_dgemm" in sub_proc.stderr, sub_proc.stderr
    assert json.loads(sub_proc.stdout)["rel"] <= 1e-14

    # 4. setup.py purges stale _ozaki_mlx*.so from staged build_lib when OZAKI_BUILD_MLX=0.
    setup_spec = importlib.util.spec_from_file_location("ozaki_setup_purge", _REPO_ROOT / "setup.py")
    assert setup_spec is not None and setup_spec.loader is not None
    setup_mod = importlib.util.module_from_spec(setup_spec)
    setup_spec.loader.exec_module(setup_mod)

    staged_pkg = tmp_path / "staged_build_lib" / "metal_ozaki"
    staged_pkg.mkdir(parents=True)
    stale_so = staged_pkg / "_ozaki_mlx.cpython-312-darwin.so"
    stale_so.write_bytes(b"stale")
    monkeypatch.setenv("OZAKI_BUILD_MLX", "0")
    res = setup_mod.maybe_build_mlx_extension(_REPO_ROOT, tmp_path / "btemp", staged_pkg)
    assert res is None
    assert not stale_so.exists()


def test_ozaki_run_shader_directory_follows_explicit_metal_library(tmp_path):
    from metal_ozaki import cli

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


def test_audit_regression_v1_cli_bounds_base_env_setup_and_ilp64_path(monkeypatch, tmp_path):
    """Regressions: P3-3 CLI UINT64_MAX, P2-5 stale .so on CMake failure, base_env isolation, CC split."""
    from metal_ozaki import cli as cli_mod

    accel_dylib = _require_interpose_dylib("accelerate")

    # 1. P3-3: min_flops >= 2^64 rejected by both build_interpose_env and CLI --min-flops; 2^64-1 accepted.
    u64_max = (1 << 64) - 1
    env_ok, _, _ = cli_mod.build_interpose_env(
        target="accelerate", min_flops=u64_max, base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent)}
    )
    assert env_ok["OZAKI_MIN_FLOPS"] == str(u64_max)
    with pytest.raises(ValueError):
        cli_mod.build_interpose_env(
            target="accelerate", min_flops=1 << 64, base_env={"OZAKI_BUILD_DIR": str(accel_dylib.parent)}
        )
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main_run(["--min-flops", str(1 << 64), "--dry-run", "--", "true"])
    assert exc_info.value.code == 2

    # 2. build_interpose_env honors base_env OZAKI_BUILD_DIR / OZAKI_SHADER_DIR and repairs empty overrides.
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
    env_custom, _, resolved_path = cli_mod.build_interpose_env(
        target="accelerate", base_env={"OZAKI_BUILD_DIR": str(custom_build)}
    )
    assert resolved_path == fake_dylib
    assert env_custom["OZAKI_BUILD_DIR"] == str(custom_build)
    assert env_custom["OZAKI_SHADER_DIR"] == str(custom_shaders)

    with monkeypatch.context() as mp:
        if (
            not (_REPO_ROOT / "build" / accel_dylib.name).is_file()
            and not (cli_mod._native_dir() / accel_dylib.name).is_file()
        ):
            mp.setattr(cli_mod, "_native_dir", lambda: accel_dylib.parent)
        env_empty, _, resolved_empty = cli_mod.build_interpose_env(
            target="accelerate", base_env={"OZAKI_BUILD_DIR": "", "OZAKI_SHADER_DIR": ""}
        )
        assert env_empty["OZAKI_BUILD_DIR"] == str(resolved_empty.parent)
        assert env_empty["OZAKI_SHADER_DIR"] != ""

        env_nonexistent, _, resolved_fb = cli_mod.build_interpose_env(
            target="accelerate", base_env={"OZAKI_BUILD_DIR": str(tmp_path / "missing_dir")}
        )
        assert env_nonexistent["OZAKI_BUILD_DIR"] == str(resolved_fb.parent)

    # 3. P2-5: setup.py purges stale _ozaki_mlx*.so when optional CMake build fails.
    setup_spec = importlib.util.spec_from_file_location("ozaki_setup_regression_v1", _REPO_ROOT / "setup.py")
    assert setup_spec is not None and setup_spec.loader is not None
    setup_mod = importlib.util.module_from_spec(setup_spec)
    setup_spec.loader.exec_module(setup_mod)

    staged_pkg = tmp_path / "staged_fail" / "metal_ozaki"
    staged_pkg.mkdir(parents=True)
    stale_so = staged_pkg / "_ozaki_mlx.cpython-312-darwin.so"
    stale_so.write_bytes(b"stale")
    monkeypatch.delenv("OZAKI_BUILD_MLX", raising=False)
    monkeypatch.setattr(setup_mod.shutil, "which", lambda name: "/usr/bin/cmake" if name == "cmake" else None)
    monkeypatch.setattr(setup_mod.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(setup_mod, "_run_cmd", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("cmake fail 71")))
    assert setup_mod.maybe_build_mlx_extension(_REPO_ROOT, tmp_path / "btemp2", staged_pkg) is None
    assert not stale_so.exists()

    # 4. setup.py splits multi-token CC/CXX and falls back on empty CC="".
    seen_cmds: list[list[str]] = []
    monkeypatch.setenv("CC", "ccache clang")
    monkeypatch.setenv("CXX", "")
    monkeypatch.setattr(setup_mod, "_run_cmd", lambda cmd, cwd: seen_cmds.append(list(cmd)))
    setup_mod.build_native_libraries(
        repo_root=_REPO_ROOT,
        build_dir=tmp_path / "cc_split_build",
        force=True,
    )
    assert any(cmd[:2] == ["ccache", "clang"] for cmd in seen_cmds)
    assert any(cmd[0] == "clang++" for cmd in seen_cmds)

    # 5. OpenBLAS interposer accepts valid LP64 dylib under an ancestor dir containing "ilp64".
    openblas_ip = _require_interpose_dylib("openblas")
    scipy_dylib = _find_scipy_openblas_dylib()
    ilp64_dir = tmp_path / "ilp64_ancestor_dir"
    ilp64_dir.mkdir()
    linked_ob = ilp64_dir / "libscipy_openblas_lp64.dylib"
    linked_ob.symlink_to(scipy_dylib)
    ob_snippet = f"""
import ctypes, numpy as np
lib = ctypes.CDLL({str(openblas_ip)!r})
fn = lib.scipy_cblas_dgemm
dbl_p = ctypes.POINTER(ctypes.c_double)
fn.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, dbl_p, ctypes.c_int,
    dbl_p, ctypes.c_int,
    ctypes.c_double, dbl_p, ctypes.c_int,
]
fn.restype = None
A = np.array([[2.0, 1.0], [0.0, 3.0]], dtype=np.float64)
B = np.array([[4.0, 0.0], [1.0, 5.0]], dtype=np.float64)
C = np.zeros((2, 2), dtype=np.float64)
fn(101, 111, 111, 2, 2, 2, 1.0, A.ctypes.data_as(dbl_p), 2, B.ctypes.data_as(dbl_p), 2, 0.0, C.ctypes.data_as(dbl_p), 2)
assert np.allclose(C, A @ B)
"""
    ob_env = _base_subprocess_env({
        "OZAKI_BUILD_DIR": str(openblas_ip.parent),
        "OZAKI_OPENBLAS_DYLIB": str(linked_ob),
        "OZAKI_EMULATE_FP64": "0",
    })
    ob_proc = subprocess.run(
        [sys.executable, "-c", ob_snippet],
        env=ob_env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert ob_proc.returncode == 0, ob_proc.stderr


def test_round2_cli_candidate_lib_dirs_precedence_and_ilp64_basename(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regressions: editable vs wheel _candidate_lib_dirs(env_map) parity and ILP64 basename filter."""
    from metal_ozaki import _lib as lib_mod

    # 1. Editable repo checkout with BOTH build/ and _native/ present:
    #    repo_build wins ahead of _native_dir() for both env_map=None and env_map=dict.
    fake_repo = tmp_path / "repo"
    repo_build = fake_repo / "build"
    repo_shaders = fake_repo / "csrc" / "metal" / "shaders"
    editable_pkg = fake_repo / "wrappers" / "python" / "metal_ozaki"
    editable_native = editable_pkg / "_native"
    editable_native_shaders = editable_native / "shaders"
    explicit_build = tmp_path / "explicit_build"

    for d in (repo_build, repo_shaders, editable_native_shaders, explicit_build):
        d.mkdir(parents=True)
    (fake_repo / "csrc" / "metal" / "ozaki_metal_shared.h").write_text("// repo\n", encoding="utf-8")
    (repo_shaders / "ozaki_gemm_mpp.metal").write_text("// repo\n", encoding="utf-8")
    (editable_native / "ozaki_metal_shared.h").write_text("// native\n", encoding="utf-8")
    (editable_native_shaders / "ozaki_gemm_mpp.metal").write_text("// native\n", encoding="utf-8")

    repo_accel = repo_build / "libmetal_ozaki_interpose_accelerate.dylib"
    native_accel = editable_native / "libmetal_ozaki_interpose_accelerate.dylib"
    explicit_accel = explicit_build / "libmetal_ozaki_interpose_accelerate.dylib"
    repo_accel.write_bytes(b"repo")
    native_accel.write_bytes(b"native")
    explicit_accel.write_bytes(b"explicit")

    with monkeypatch.context() as mp:
        mp.delenv("OZAKI_BUILD_DIR", raising=False)
        mp.delenv("OZAKI_SHADER_DIR", raising=False)
        mp.setattr(cli, "__file__", str(editable_pkg / "cli.py"))
        mp.setattr(cli, "_find_repo_root", lambda: fake_repo)
        mp.setattr(cli, "_native_dir", lambda: editable_native)

        cand_none = cli._candidate_lib_dirs(None)
        cand_dict = cli._candidate_lib_dirs({})
        assert cand_none == [repo_build, editable_native]
        assert cand_dict == cand_none

        assert cli.find_interpose_dylib("accelerate", None) == repo_accel
        assert cli.find_interpose_dylib("accelerate", {}) == repo_accel

        env_ed, target_ed, dylib_ed = cli.build_interpose_env(target="accelerate", base_env={})
        assert target_ed == "accelerate"
        assert dylib_ed == repo_accel
        assert env_ed["OZAKI_BUILD_DIR"] == str(repo_build)
        assert env_ed["OZAKI_SHADER_DIR"] == str(repo_shaders)
        assert cli.find_shader_dir(None, {}) == repo_shaders

        # Explicit OZAKI_BUILD_DIR takes first precedence for both None (via env) and dict.
        cand_explicit = cli._candidate_lib_dirs({"OZAKI_BUILD_DIR": str(explicit_build)})
        assert cand_explicit == [explicit_build.resolve(), repo_build, editable_native]
        env_ex, _, dylib_ex = cli.build_interpose_env(
            target="accelerate", base_env={"OZAKI_BUILD_DIR": str(explicit_build)}
        )
        assert dylib_ex == explicit_accel.resolve()
        assert env_ex["OZAKI_BUILD_DIR"] == str(explicit_build)

        mp.setenv("OZAKI_BUILD_DIR", str(explicit_build))
        assert cli._candidate_lib_dirs(None) == [explicit_build.resolve(), repo_build, editable_native]
        assert cli._candidate_lib_dirs(dict(os.environ)) == cli._candidate_lib_dirs(None)
        # Passing an isolated dict without OZAKI_BUILD_DIR does not inherit ambient os.environ.
        assert cli._candidate_lib_dirs({}) == [repo_build, editable_native]

    # 2. Installed wheel (outside repo/wrappers): _native_dir() wins ahead of repo_build
    #    for both env_map=None and env_map=dict, while explicit OZAKI_BUILD_DIR still wins first.
    wheel_pkg = tmp_path / "site-packages" / "metal_ozaki"
    wheel_native = wheel_pkg / "_native"
    wheel_native_shaders = wheel_native / "shaders"
    wheel_native_shaders.mkdir(parents=True)
    (wheel_native / "ozaki_metal_shared.h").write_text("// wheel\n", encoding="utf-8")
    (wheel_native_shaders / "ozaki_gemm_mpp.metal").write_text("// wheel\n", encoding="utf-8")
    wheel_accel = wheel_native / "libmetal_ozaki_interpose_accelerate.dylib"
    wheel_accel.write_bytes(b"wheel")

    with monkeypatch.context() as mp:
        mp.delenv("OZAKI_BUILD_DIR", raising=False)
        mp.delenv("OZAKI_SHADER_DIR", raising=False)
        mp.setattr(cli, "__file__", str(wheel_pkg / "cli.py"))
        mp.setattr(cli, "_find_repo_root", lambda: fake_repo)
        mp.setattr(cli, "_native_dir", lambda: wheel_native)

        cand_none_w = cli._candidate_lib_dirs(None)
        cand_dict_w = cli._candidate_lib_dirs({})
        assert cand_none_w == [wheel_native, repo_build]
        assert cand_dict_w == cand_none_w

        assert cli.find_interpose_dylib("accelerate", None) == wheel_accel
        assert cli.find_interpose_dylib("accelerate", {}) == wheel_accel

        env_w, _, dylib_w = cli.build_interpose_env(target="accelerate", base_env={})
        assert dylib_w == wheel_accel
        assert env_w["OZAKI_BUILD_DIR"] == str(wheel_native)
        assert env_w["OZAKI_SHADER_DIR"] == str(wheel_native_shaders)
        assert cli.find_shader_dir(None, {}) == wheel_native_shaders

        cand_ex_w = cli._candidate_lib_dirs({"OZAKI_BUILD_DIR": str(explicit_build)})
        assert cand_ex_w == [explicit_build.resolve(), wheel_native, repo_build]

    # 3. _lib._is_ilp64_openblas_path checks basenames only (not parent directory names).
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


def _parse_otool_minos(dylib_path: Path) -> tuple[int, int, int]:
    """Parse `LC_BUILD_VERSION` minos (or legacy `LC_VERSION_MIN_MACOSX`) via `otool -l`."""
    out = subprocess.check_output(["otool", "-l", str(dylib_path)], text=True)
    lines = out.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "cmd LC_BUILD_VERSION":
            for sub in lines[idx + 1 : idx + 8]:
                s = sub.strip()
                if s.startswith("minos "):
                    parts = [int(p) for p in s.split()[1].split(".")]
                    while len(parts) < 3:
                        parts.append(0)
                    return (parts[0], parts[1], parts[2])
        elif stripped == "cmd LC_VERSION_MIN_MACOSX":
            for sub in lines[idx + 1 : idx + 6]:
                s = sub.strip()
                if s.startswith("version "):
                    parts = [int(p) for p in s.split()[1].split(".")]
                    while len(parts) < 3:
                        parts.append(0)
                    return (parts[0], parts[1], parts[2])
    raise AssertionError(f"No LC_BUILD_VERSION / LC_VERSION_MIN_MACOSX in {dylib_path}")


def _make_synthetic_macho64(minos: tuple[int, int, int]) -> bytes:
    """Construct a minimal valid 64-bit little-endian Mach-O header carrying `LC_BUILD_VERSION`."""
    import struct

    packed_minos = (minos[0] << 16) | (minos[1] << 8) | minos[2]
    # mach_header_64 (32B): magic, cputype, cpusubtype, filetype, ncmds=1, sizeofcmds=24, flags, reserved
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, 1, 24, 0, 0)
    # build_version_command (24B): cmd=LC_BUILD_VERSION(0x32), cmdsize=24, platform=1(macOS), minos, sdk, ntools=0
    lc = struct.pack("<IIIIII", 0x32, 24, 1, packed_minos, packed_minos, 0)
    return hdr + lc


def test_setup_py_macosx_deployment_target_and_wheel_tag_alignment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify `setup.py` aligns dylib `LC_BUILD_VERSION` minos, CMake, and wheel tags."""
    spec = importlib.util.spec_from_file_location("ozaki_setup_deploy", _REPO_ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    setup_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_mod)

    class _FakeSubCmd:
        def __init__(self, build_lib: Path) -> None:
            self.build_lib = str(build_lib)

    class _FakeBdistWheel:
        def __init__(self, bdist_dir: Path, build_lib: Path) -> None:
            self.bdist_dir = str(bdist_dir)
            self._build_lib = build_lib

        def get_finalized_command(self, name: str) -> _FakeSubCmd:
            if name in ("build_py", "build_ext"):
                return _FakeSubCmd(self._build_lib)
            raise KeyError(name)

    # 1. Version parsing, normalization, and validation.
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "26")
    assert setup_mod._resolve_deployment_target() == ("26.0", True)
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "26.0")
    assert setup_mod._resolve_deployment_target() == ("26.0", True)
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "27.0.0")
    assert setup_mod._resolve_deployment_target() == ("27.0", True)
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "10.15")
    assert setup_mod._resolve_deployment_target() == ("10.15", True)
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "invalid-ver")
    with pytest.raises(ValueError):
        setup_mod._resolve_deployment_target()

    # macOS 11+ minor/patch deployment targets conflict with pip's `<major>_0` tags and MUST fail upfront.
    for bad_target in ("27.2", "15.2.1", "27.0.1", "11.1"):
        monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", bad_target)
        with pytest.raises(ValueError, match=r"<major>_0"):
            setup_mod._resolve_deployment_target()
        with pytest.raises(ValueError, match=r"<major>_0"):
            setup_mod.build_native_libraries(
                repo_root=_REPO_ROOT,
                build_dir=tmp_path / f"rejected_{bad_target.replace('.', '_')}",
                force=True,
            )
        assert not (tmp_path / f"rejected_{bad_target.replace('.', '_')}").exists()

    # 2. Every C/SME/ObjC++/link and CMake invocation receives the deployment target.
    with monkeypatch.context() as mp:
        mp.setenv("MACOSX_DEPLOYMENT_TARGET", "26.0")
        seen_cmds: list[list[str]] = []
        mp.setattr(setup_mod, "_run_cmd", lambda cmd, cwd: seen_cmds.append(list(cmd)))
        setup_mod.build_native_libraries(
            repo_root=_REPO_ROOT,
            build_dir=tmp_path / "mock_build_26",
            force=True,
        )
        assert len(seen_cmds) >= 6
        for cmd in seen_cmds:
            assert "-mmacosx-version-min=26.0" in cmd, f"Missing minos flag in {cmd}"

        seen_cmake: list[list[str]] = []
        mp.setattr(setup_mod.shutil, "which", lambda name: "/usr/bin/cmake" if name == "cmake" else None)
        mp.setattr(setup_mod.importlib.util, "find_spec", lambda name: object())
        mp.setattr(setup_mod, "_run_cmd", lambda cmd, cwd: seen_cmake.append(list(cmd)))
        mp.delenv("OZAKI_BUILD_MLX", raising=False)
        setup_mod.maybe_build_mlx_extension(
            _REPO_ROOT, tmp_path / "mock_build_26", tmp_path / "mock_pkg_26", force=True
        )
        assert seen_cmake and "-DCMAKE_OSX_DEPLOYMENT_TARGET=26.0" in seen_cmake[0], seen_cmake

    # 3. Live compile check: default build (unset env) -> minos <= wheel tag (exact <M>.0 match),
    #    then flip to MACOSX_DEPLOYMENT_TARGET=26.0 with force=False -> cache invalidates and
    #    all 4 dylibs emit minos 26.0 while wheel tag aligns to macosx_26_0_arm64.
    pkg_build = tmp_path / "live_deploy_build"
    stage_root = tmp_path / "live_stage_lib"
    empty_bdist = tmp_path / "live_empty_bdist"
    empty_bdist.mkdir()
    native_stage = stage_root / "metal_ozaki" / "_native"
    fake_bdist = _FakeBdistWheel(empty_bdist, stage_root)

    for var in ("MPFR_DIR", "GMP_DIR", "LIBOMP_DIR", "OZAKI_WHEEL_WITH_MPFR", "OZAKI_WHEEL_WITH_OMP"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
    default_target, is_explicit = setup_mod._resolve_deployment_target()
    assert not is_explicit and default_target is not None
    default_ver = setup_mod._parse_version_tuple(default_target)
    if default_ver[0] >= 11:
        assert default_ver[1] == 0 and default_ver[2] == 0, default_target

    artifacts_default = setup_mod.build_native_libraries(
        _REPO_ROOT, pkg_build, native_stage, force=True
    )
    assert len(artifacts_default) == 4
    for dylib in artifacts_default.values():
        staged = native_stage / dylib.name
        otool_minos = _parse_otool_minos(staged)
        parsed_minos = setup_mod._read_macho_minos(staged)
        assert parsed_minos == otool_minos, f"{dylib.name}: {parsed_minos} != {otool_minos}"
        assert otool_minos == default_ver, f"{dylib.name}: {otool_minos} != {default_ver}"

    # Even if setuptools handed in a lower base platform tag (e.g. macosx_11_0_arm64),
    # _compute_wheel_tag clamps >= bundled minos.
    default_tag = setup_mod._compute_wheel_tag(
        fake_bdist, "cp312", "cp312", "macosx_11_0_arm64"
    )
    assert default_tag == ("py3", "none", f"macosx_{default_ver[0]}_{default_ver[1]}_arm64"), default_tag

    # Flip to explicit MACOSX_DEPLOYMENT_TARGET=26.0 with force=False (fingerprint invalidation).
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "26.0")
    artifacts_26 = setup_mod.build_native_libraries(
        _REPO_ROOT, pkg_build, native_stage, force=False
    )
    assert len(artifacts_26) == 4
    for dylib in artifacts_26.values():
        staged = native_stage / dylib.name
        otool_minos = _parse_otool_minos(staged)
        parsed_minos = setup_mod._read_macho_minos(staged)
        assert parsed_minos == otool_minos == (26, 0, 0), f"{dylib.name}: {otool_minos}"

    tag_26_from_low = setup_mod._compute_wheel_tag(
        fake_bdist, "cp312", "cp312", "macosx_11_0_arm64"
    )
    tag_26_from_high = setup_mod._compute_wheel_tag(
        fake_bdist, "cp312", "cp312", "macosx_27_0_arm64"
    )
    assert tag_26_from_low == ("py3", "none", "macosx_26_0_arm64"), tag_26_from_low
    assert tag_26_from_high == ("py3", "none", "macosx_26_0_arm64"), tag_26_from_high

    # 4. Wheel-tag pip installability check via packaging.tags + parse_wheel_filename,
    #    plus defensive clamping for bundled Mach-O binaries carrying non-zero macOS 11+ minor/patch minos.
    import packaging.tags as pkg_tags
    import packaging.utils as pkg_utils

    supported_tags = set(pkg_tags.sys_tags())

    def _assert_wheel_tag_installable_and_covers_minos(
        tag: tuple[str, str, str], minos: tuple[int, int, int]
    ) -> None:
        py_t, abi_t, plat_t = tag
        whl_name = f"metal_ozaki_fp64-1.2.0-{py_t}-{abi_t}-{plat_t}.whl"
        _, _, _, parsed_tags = pkg_utils.parse_wheel_filename(whl_name)
        assert parsed_tags & supported_tags, f"{whl_name} is not installable on this host"
        m = setup_mod._MACOSX_PLAT_RE.match(plat_t)
        assert m is not None
        tag_maj, tag_min = int(m.group(1)), int(m.group(2))
        if tag_maj >= 11:
            assert tag_min == 0, f"macOS 11+ wheel tag must use <major>_0 granularity: {plat_t}"
        assert (tag_maj, tag_min, 0) >= minos, f"wheel tag {plat_t} understates minos {minos}"

    # Verify both live-compiled default and explicit 26.0 builds produce pip-installable tags >= minos.
    _assert_wheel_tag_installable_and_covers_minos(default_tag, default_ver)
    _assert_wheel_tag_installable_and_covers_minos(tag_26_from_low, (26, 0, 0))
    _assert_wheel_tag_installable_and_covers_minos(tag_26_from_high, (26, 0, 0))

    # Confirm pip's macOS 11+ tags reject minor-versioned wheels like macosx_27_2_arm64.
    _, _, _, minor_whl_tags = pkg_utils.parse_wheel_filename(
        "metal_ozaki_fp64-1.2.0-py3-none-macosx_27_2_arm64.whl"
    )
    assert not (minor_whl_tags & supported_tags)

    # Explicit 27.0 maps to macosx_27_0_arm64 and is pip-installable when host >= 27.0.
    synth_root = tmp_path / "synth_lib"
    synth_native = synth_root / "metal_ozaki" / "_native"
    synth_native.mkdir(parents=True)
    synth_dylib = synth_native / "libmetal_ozaki.dylib"
    synth_bdist = _FakeBdistWheel(empty_bdist, synth_root)

    synth_dylib.write_bytes(_make_synthetic_macho64((27, 0, 0)))
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "27.0")
    tag_27 = setup_mod._compute_wheel_tag(synth_bdist, "cp312", "cp312", "macosx_11_0_arm64")
    assert tag_27 == ("py3", "none", "macosx_27_0_arm64"), tag_27
    if default_ver >= (27, 0, 0):
        _assert_wheel_tag_installable_and_covers_minos(tag_27, (27, 0, 0))

    # Explicit non-zero minor/patch targets are also rejected during wheel tag computation.
    for bad_target in ("27.2", "15.2.1"):
        monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", bad_target)
        with pytest.raises(ValueError, match=r"<major>_0"):
            setup_mod._compute_wheel_tag(synth_bdist, "cp312", "cp312", "macosx_27_0_arm64")

    # Legacy macOS 10.x retains minor granularity.
    synth_dylib.write_bytes(_make_synthetic_macho64((10, 15, 0)))
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "10.15")
    tag_10 = setup_mod._compute_wheel_tag(synth_bdist, "cp312", "cp312", "macosx_10_14_x86_64")
    assert tag_10 == ("py3", "none", "macosx_10_15_x86_64"), tag_10

    # Defensive invariant: a bundled macOS 11+ Mach-O carrying a non-zero minor/patch minos
    # (e.g., 27.2.0 or 26.1.3) rounds up to the next pip-valid `<major+1>_0` tag so the
    # wheel tag stays pip-supported and never understates minos.
    synth_dylib.write_bytes(_make_synthetic_macho64((27, 2, 0)))
    monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
    clamped_unset = setup_mod._compute_wheel_tag(
        synth_bdist, "cp312", "cp312", "macosx_27_0_arm64"
    )
    assert clamped_unset == ("py3", "none", "macosx_28_0_arm64"), clamped_unset
    assert "macosx_28_0_arm64" in set(pkg_tags.mac_platforms((28, 0), "arm64"))

    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "26.0")
    clamped_env = setup_mod._compute_wheel_tag(
        synth_bdist, "cp312", "cp312", "macosx_26_0_arm64"
    )
    assert clamped_env == ("py3", "none", "macosx_28_0_arm64"), clamped_env

    synth_dylib.write_bytes(_make_synthetic_macho64((26, 1, 3)))
    monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
    clamped_patch = setup_mod._compute_wheel_tag(
        synth_bdist, "cp312", "cp312", "macosx_26_0_arm64"
    )
    assert clamped_patch == ("py3", "none", "macosx_27_0_arm64"), clamped_patch
    if default_ver >= (27, 0, 0):
        _assert_wheel_tag_installable_and_covers_minos(clamped_patch, (26, 1, 3))
