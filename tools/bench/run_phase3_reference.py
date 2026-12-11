"""Independent sampled truth and matched native CPU BLAS for Phase 3."""

from __future__ import annotations

import ctypes
from fractions import Fraction
import math
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from metal_ozaki._lib import _is_ilp64_openblas_path
from py_oracle import f64_bits, trunc_scaled_int
from run_phase3_telemetry import power_window


def sample_coordinates(m: int, n: int, seed: int, limit: int = 64) -> list[tuple[int, int]]:
    count = m * n
    if count <= limit:
        return [divmod(index, n) for index in range(count)]
    rng = np.random.default_rng(seed)
    interior = rng.choice(count - 2, limit - 2, replace=False) + 1
    return [divmod(index, n) for index in [0, *sorted(interior.tolist()), count - 1]]


def _rounded(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf


def _ulp_distance(x: float, y: float) -> int:
    if math.isnan(x) or math.isnan(y):
        return (1 << 64) - 1
    sign = 1 << 63

    def ordered(value: float) -> int:
        bits = f64_bits(value)
        return sign - (bits & (sign - 1)) if bits & sign else sign + bits

    return abs(ordered(x) - ordered(y))


def verify_samples(a: np.ndarray, b: np.ndarray, c: np.ndarray, points: list[tuple[int, int]],
                   moduli: tuple[int, ...], samples: dict, cache: dict) -> dict:
    """Use original binary64 inputs and the device's sampled shifts and residues."""
    m_prod = math.prod(moduli)
    weights = [(m_prod // modulus) * pow(m_prod // modulus, -1, modulus) for modulus in moduli]
    actual_residues = samples["remainders"]
    records = []
    for point, (i, j) in enumerate(points):
        if (i, j) not in cache:
            products = [Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a[i], b[:, j], strict=True)]
            cache[i, j] = (sum(products, Fraction(0)), sum((abs(p) for p in products), Fraction(0)))
        truth, denominator = cache[i, j]
        mu = int(samples["mu"][point])
        nu = int(samples["nu"][point])
        if (i, j, mu, nu) not in cache:
            cache[i, j, mu, nu] = sum(trunc_scaled_int(float(x), mu) * trunc_scaled_int(float(y), nu)
                                     for x, y in zip(a[i], b[:, j], strict=True))
        exact_int = cache[i, j, mu, nu]
        expected_residues = [exact_int % modulus for modulus in moduli]
        residues = [int(x) for x in actual_residues[point]]
        reconstructed = sum(r * w for r, w in zip(residues, weights, strict=True)) % m_prod
        if reconstructed > m_prod // 2:
            reconstructed -= m_prod
        quantized = Fraction(exact_int) * (Fraction(2) ** (-(mu + nu)))
        original_rounded = _rounded(truth)
        quantized_rounded = _rounded(quantized)
        actual = float(c[i, j])
        error = abs(Fraction(actual) - truth) if math.isfinite(actual) else None
        normalized = _rounded(error / denominator) if denominator and error is not None else None
        records.append({
            "i": i, "j": j, "mu": mu, "nu": nu,
            "in_signed_crt_range": 2 * abs(exact_int) < m_prod,
            "residues_match": residues == expected_residues,
            "residues": residues, "expected_residues": expected_residues,
            "wide_integer": str(exact_int), "integer_from_device_residues": str(reconstructed),
            "integer_match": reconstructed == exact_int,
            "c_bits": f"0x{f64_bits(actual):016x}",
            "fraction_bits": f"0x{f64_bits(original_rounded):016x}",
            "quantized_bits": f"0x{f64_bits(quantized_rounded):016x}",
            "quantized_bits_match": f64_bits(actual) == f64_bits(quantized_rounded),
            "original_bits_match": f64_bits(actual) == f64_bits(original_rounded),
            "original_ulp_distance": _ulp_distance(actual, original_rounded),
            "normalized_abs_error": normalized if normalized is None or math.isfinite(normalized) else None,
        })
    exact = all(r["in_signed_crt_range"] and r["residues_match"] and r["integer_match"]
                and r["quantized_bits_match"] for r in records)
    return {
        "count": len(records),
        "status": "passed" if exact else "failed",
        "original_correctly_rounded": sum(r["original_bits_match"] for r in records),
        "max_original_ulp_distance": max((r["original_ulp_distance"] for r in records), default=0),
        "max_normalized_abs_error": max((r["normalized_abs_error"] for r in records
                                         if r["normalized_abs_error"] is not None), default=None),
        "records": records,
    }


def _portable_path(path: Path | str) -> str:
    p = Path(path)
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return str(p.resolve().relative_to(repo_root))
    except Exception:
        pass
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return p.name if not {"Users", "home"}.isdisjoint(p.parts[1:-1]) else str(p)


class CpuBlas:
    def __init__(self, backend: str, path: str, threads: int | None = None):
        if backend == "OpenBLAS" and _is_ilp64_openblas_path(path):
            raise ValueError("ILP64 OpenBLAS (USE64BITINT) is incompatible with LP64 c_int binding")
        self.library = ctypes.CDLL(path)
        prefix = "scipy_" if hasattr(self.library, "scipy_cblas_dgemm") else ""
        if backend == "OpenBLAS":
            for cfg_sym in dict.fromkeys((prefix + "openblas_get_config", "openblas_get_config", "scipy_openblas_get_config")):
                get_cfg = getattr(self.library, cfg_sym, None)
                if get_cfg is not None:
                    get_cfg.argtypes = []
                    get_cfg.restype = ctypes.c_char_p
                    raw_cfg = get_cfg()
                    if isinstance(raw_cfg, bytes):
                        cfg_text = raw_cfg.decode("utf-8", "replace")
                    elif isinstance(raw_cfg, str):
                        cfg_text = raw_cfg
                    else:
                        cfg_text = ""
                    if "use64bitint" in cfg_text.lower():
                        raise ValueError("ILP64 OpenBLAS (USE64BITINT) is incompatible with LP64 c_int binding")
                    break
        self.function = getattr(self.library, prefix + "cblas_dgemm")
        pointer = ctypes.POINTER(ctypes.c_double)
        self.function.argtypes = [ctypes.c_int] * 6 + [ctypes.c_double, pointer, ctypes.c_int,
                                                      pointer, ctypes.c_int, ctypes.c_double, pointer, ctypes.c_int]
        self.function.restype = None
        self.metadata = {"backend": backend, "library": _portable_path(path), "thread_request": threads}
        if backend == "OpenBLAS":
            set_threads = getattr(self.library, prefix + "openblas_set_num_threads")
            set_threads.argtypes = [ctypes.c_int]
            set_threads.restype = None
            if threads is not None:
                set_threads(threads)
            get_threads = getattr(self.library, prefix + "openblas_get_num_threads")
            get_threads.restype = ctypes.c_int
            self.metadata["active_threads"] = get_threads()
        else:
            self.metadata["veclib_maximum_threads"] = os.environ.get("VECLIB_MAXIMUM_THREADS", "default")

    def measure(self, a: np.ndarray, b: np.ndarray, *, batches: int, samples: int,
                warmups: int, measure_power: bool) -> dict:
        m, k = a.shape
        _, n = b.shape
        c = np.empty((m, n), dtype=np.float64)
        pointer = ctypes.POINTER(ctypes.c_double)
        args = (101, 111, 111, m, n, k, 1.0, a.ctypes.data_as(pointer), k,
                b.ctypes.data_as(pointer), n, 0.0, c.ctypes.data_as(pointer), n)
        times = []
        for batch in range(batches):
            for _ in range(warmups):
                self.function(*args)
            for _ in range(samples):
                start = perf_counter_ns()
                self.function(*args)
                times.append({"batch": batch, "wall_ms": (perf_counter_ns() - start) / 1e6})
        with power_window(measure_power) as power:
            if power["status"] == "collecting":
                start = perf_counter_ns()
                deadline = start + 12_000_000_000
                calls = 0
                while perf_counter_ns() < deadline:
                    self.function(*args)
                    calls += 1
                duration_seconds = (perf_counter_ns() - start) / 1e9
                power["elapsed_seconds"] = duration_seconds
                gflops = calls * 2 * m * n * k / (duration_seconds * 1e9) if duration_seconds > 0.0 else None
                power["gflops"] = gflops if (gflops is not None and math.isfinite(gflops)) else None
        checksum = float(c[0, 0]) if (m > 0 and n > 0) else None
        if checksum is not None and not math.isfinite(checksum):
            checksum = None
        return {**self.metadata, "status": "measured", "samples": times, "power": power,
                "checksum_c00": checksum}


def _safe_ncpu(fingerprint: dict | None) -> int:
    if not isinstance(fingerprint, dict):
        return 1
    raw = fingerprint.get("ncpu")
    if raw is None:
        raw = fingerprint.get("hw.ncpu")
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return 1
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1


def cpu_benchmarks(a: np.ndarray, b: np.ndarray, fingerprint: dict, *, batches: int,
                   samples: int, warmups: int, measure_power: bool) -> list[dict]:
    apple = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    records = []
    for name in ("Accelerate", "OpenBLAS"):
        try:
            if name == "Accelerate":
                backend = CpuBlas(name, apple)
            else:
                path = os.environ.get("OPENBLAS_DYLIB") or os.environ.get("OZAKI_OPENBLAS_DYLIB")
                if not path:
                    import scipy_openblas32

                    path = str(next(iter(sorted(Path(scipy_openblas32.get_lib_dir()).glob("*.dylib")))))
                backend = CpuBlas(name, path, _safe_ncpu(fingerprint))
            records.append(backend.measure(a, b, batches=batches, samples=samples,
                                           warmups=warmups, measure_power=measure_power))
        except (OSError, AttributeError, ImportError, StopIteration, ValueError) as exc:
            records.append({"backend": name, "status": "unavailable", "reason": str(exc)})
    return records
