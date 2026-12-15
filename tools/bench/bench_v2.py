"""Short synchronous Metal benchmark and worker for the version-pairing driver."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
from time import perf_counter_ns

from _atomic_io import write_text_atomic
from acceptance_arrays import alloc_page_aligned, page_size


SCHEMA = 2
PROFILES = ("performance", "balanced", "background")
IMPLEMENTED = frozenset({"dgemm", "zgemm", "batched", "prepared_b", "sme_neon", "fastmm", "solve_mxp"})
LIBRARIES = ("libmetal_ozaki.dylib", "libmetal_ozaki_core.dylib")
HPL_TARGET = 0.005
MXP_S_SOURCE = ("Requested modulus count from native options. Inferred from the explicit stage, "
                "matching stage_used and no escalation. The native MXP profile has no actual_s.")


def json_text(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def case(case_id, family, operation, n, s, *, profile="performance", **parameters):
    return {
        "id": case_id, "family": family, "operation": operation, "n": n, "s": s,
        "profile": profile, "seed": 523610, **parameters,
    }


def diagnostic_cases():
    return [
        case(f"dgemm-96-s{s}", "dgemm", "dgemm", 96, s, profile="balanced")
        for s in (14, 16)
    ]


def loaded_libraries():
    """Report the actual mapped project images, including the re-exported core."""
    if sys.platform != "darwin":
        raise RuntimeError("the Metal benchmark requires macOS")
    runtime = ctypes.CDLL(None)
    count = runtime._dyld_image_count
    count.argtypes = []
    count.restype = ctypes.c_uint32
    name = runtime._dyld_get_image_name
    name.argtypes = [ctypes.c_uint32]
    name.restype = ctypes.c_char_p
    images = (Path(os.fsdecode(name(i))).resolve() for i in range(count()))
    return {
        str(path): file_sha256(path)
        for path in images
        if path.name.startswith("libmetal_ozaki") and path.suffix == ".dylib"
    }


def _matrix(rng, shape, complex_input, order="C"):
    import numpy as np

    dtype = np.complex128 if complex_input else np.float64
    result = alloc_page_aligned(shape, dtype=dtype, order=order)
    # Dyadic input gives exactly representable reference dot products at every registry size.
    # Fill in chunks to limit the temporary allocation on the large M5 cases.
    flat = result.ravel(order="K")
    for start in range(0, flat.size, 1 << 20):
        block = flat[start:start + (1 << 20)]
        block.real = rng.integers(-32768, 32768, block.size, dtype=np.int16)
        if complex_input:
            block.imag = rng.integers(-32768, 32768, block.size, dtype=np.int16)
        block *= 2.0 ** -15
    return result


def _digest_arrays(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(memoryview(array.ravel(order="K")).cast("B"))
    return digest.hexdigest()


def _sample_coordinates(shape):
    import numpy as np

    rng = np.random.default_rng(11007)
    return np.unravel_index(rng.choice(math.prod(shape), 64, replace=False), shape)


def _reference(a, b, coordinates):
    import numpy as np

    def numerator(values):
        return [int(value) for value in values * (1 << 15)]

    result = []
    for *batch, row, col in zip(*coordinates):
        left = a[(*batch, row, slice(None))]
        right = b[(*batch, slice(None), col)]
        ar, br = numerator(left.real), numerator(right.real)
        real = sum(x * y for x, y in zip(ar, br))
        if a.dtype.kind == "c":
            ai, bi = numerator(left.imag), numerator(right.imag)
            real -= sum(x * y for x, y in zip(ai, bi))
            imag = sum(x * y + u * v for x, y, u, v in zip(ar, bi, ai, br))
            result.append(complex(Fraction(real, 1 << 30), Fraction(imag, 1 << 30)))
        else:
            result.append(float(Fraction(real, 1 << 30)))
    return np.asarray(result)


def sme_workspace(n, sme_threads, neon_threads):
    """Model run_dgemm's full square slabs, excluding pool metadata and thread stacks."""
    if n not in (4096, 8192) or any(type(x) is not int or x <= 0 for x in (sme_threads, neon_threads)):
        raise ValueError("expected square M5 SME+NEON case with both worker types")
    shared_a = min(n * n * 8, 128 << 20)
    shared_b = min(n * n * 8, 64 << 20)
    slots = 128 * (shared_a // (32 * n * 8) + shared_b // (128 * n * 8))
    scratch = (sme_threads + neon_threads) * (32 * 512 + 128 * 512 + 32 * 128) * 8
    return {
        "sme_threads": sme_threads, "neon_threads": neon_threads,
        "shared_a_bytes": shared_a, "shared_b_bytes": shared_b,
        "slot_bytes": slots, "scratch_bytes": scratch,
        "estimated_bytes": shared_a + shared_b + slots + scratch,
    }


def _sme_pool(n):
    core = ctypes.CDLL(str(Path(os.environ["OZAKI_BUILD_DIR"]) / LIBRARIES[1]))
    svl, sme, neon = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if not core.ozaki_cpu_sme_neon_get_config(ctypes.byref(svl), ctypes.byref(sme), ctypes.byref(neon)):
        raise ValueError("SME+NEON configuration unavailable")
    scheduler = core.ozaki_sme_neon_scheduler_name
    scheduler.argtypes = []
    scheduler.restype = ctypes.c_char_p
    return dict(sme_workspace(n, sme.value, neon.value), svl_bytes=svl.value,
                scheduler=(scheduler() or b"").decode("ascii"))


def host_bytes(config):
    n = config["n"]
    complex_input = config["operation"] == "zgemm" or config.get("dtype") in ("complex", "complex_2m")
    count = (n * n + 2 * n * config["rhs"] if config["operation"] == "solve_mxp"
             else 3 * n * n * config.get("batch", 1))
    return count * (16 if complex_input else 8)


class Workload:
    def __init__(self, config, stack):
        import numpy as np
        from metal_ozaki import MetalContext

        self.config = config
        self.operation = config["operation"]
        if self.operation not in IMPLEMENTED:
            raise RuntimeError(f"unsupported benchmark operation {self.operation!r}")
        self.ctx = stack.enter_context(MetalContext(profile=config["profile"]))
        self.environment = {
            "device": self.ctx.device_name,
            "int8_lowbit_exact_gt24": self.ctx.int8_lowbit_exact_gt24,
            "max_safe_k_block": self.ctx.max_safe_k_block,
            "profile": self.ctx.profile,
            "numpy_version": np.__version__,
            "page_size": page_size(),
        }

    def evidence(self, elapsed, native_ms, route, result):
        return {
            "elapsed_ns": elapsed, "native_elapsed_ms": native_ms,
            "route": route, "result": result,
            "host_bytes": self.a.nbytes + self.b.nbytes + self.c.nbytes,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "allocations": "page-aligned preallocated inputs/output, native allocations timed",
            "residency": "live MetalContext until worker exit",
            "sync": "wall time around synchronous Python BLAS call",
        }


class GemmWorkload(Workload):
    def _allocate(self):
        import numpy as np

        config = self.config
        n = config["n"]
        complex_input = self.operation == "zgemm" or config.get("dtype") == "complex_2m"
        rng = np.random.default_rng(config["seed"])
        shape = (config["batch"], n, n) if self.operation == "batched" else (n, n)
        self.a = _matrix(rng, shape, complex_input)
        self.b = _matrix(rng, shape, complex_input)
        self.c = alloc_page_aligned(shape, dtype=self.a.dtype)
        # First touch and page residency stay outside all measured calls.
        self.c.fill(0)
        return _digest_arrays(self.a, self.b)

    def __init__(self, config, stack):
        super().__init__(config, stack)
        self.input_sha256 = self._allocate()
        self.coordinates = _sample_coordinates(self.a.shape)
        self.reference = _reference(self.a, self.b, self.coordinates)
        self.options = {"s": config["s"], "backend": "metal", "return_info": True}
        if self.operation == "prepared_b":
            self.prepared = stack.enter_context(
                self.ctx.prepare_b(self.b, s=config["s"], backend="metal")
            )
        if self.operation == "sme_neon":
            self.options.update(s=16, backend="sme_neon")
        if self.operation == "fastmm":
            # Reuse C instead of retaining another 4 GiB for the standard result.
            complex_input = config["dtype"] == "complex_2m"
            if complex_input:
                _, info = self.ctx.zgemm(self.a, self.b, C=self.c, algo="2m", **self.options)
            else:
                _, info = self.ctx.gemm(self.a, self.b, C=self.c, **self.options)
            reference_case = dict(config, operation="zgemm" if complex_input else "dgemm")
            self.standard_route = _gemm_route(reference_case["operation"], info)
            if self.standard_route != expected_route(reference_case):
                raise ValueError(f"wrong FastMM reference route {self.standard_route}")
            self.standard_sha256 = _digest_arrays(self.c)
            self.ctx.trim_workspace()
            self.options = {"s": config["s"], "algo": "auto", "return_info": True}
            self.a = self.b = self.c = None

    def sample(self, *, retain=False):
        import numpy as np

        if self.a is None and self._allocate() != self.input_sha256:
            raise ValueError("regenerated FastMM operands changed")
        if self.operation == "fastmm":
            self.c.fill(np.nan)
        else:
            # An unwritten output must not pass by reusing the previous sample.
            self.c[self.coordinates] = np.nan
        start = perf_counter_ns()
        if self.operation == "zgemm":
            _, info = self.ctx.zgemm(self.a, self.b, C=self.c, algo="2m", **self.options)
        elif self.operation == "batched":
            _, info = self.ctx.gemm_batched(self.a, self.b, C_batch=self.c, **self.options)
        elif self.operation == "prepared_b":
            _, info = self.prepared.gemm(self.a, C=self.c, **self.options)
        elif self.operation == "fastmm":
            _, info = self.ctx.gemm_fastmm(self.a, self.b, C=self.c, **self.options)
        else:
            _, info = self.ctx.gemm(self.a, self.b, C=self.c, **self.options)
        elapsed = perf_counter_ns() - start
        points = self.c[self.coordinates]
        mismatches = int(np.count_nonzero(points != self.reference))
        # Dyadic equality is numerical equality. Signed zero is retained in the result digest.
        result = {
            "checked_entries": int(points.size), "mismatches": mismatches,
            "sha256": _digest_arrays(points),
            "max_abs_error": float(np.max(np.abs(points - self.reference)))
            if np.all(np.isfinite(points)) else None,
        }
        if self.operation == "fastmm":
            result.update(full_sha256=_digest_arrays(self.c), standard_sha256=self.standard_sha256)
            route = _fastmm_route(self.config, info)
            row = self.evidence(elapsed, info["total_ms"], route, result)
            row.update(fastmm=info, standard_route=self.standard_route,
                       workspace_peak_bytes=info["total_workspace_bytes"],
                       workspace_source="native FastMM peak live bytes")
            if not retain:
                self.ctx.trim_workspace()
                self.a = self.b = self.c = None
                row["residency"] = "live context, release operands and workspace after sample outside timing"
            return row

        profile = info["profile"]
        row = self.evidence(elapsed, profile["native_total_ms"], _gemm_route(self.operation, info), result)
        row.update(gemm_pso=self.ctx.last_gemm_pso_name,
                   packed_operands={axis: info[f"packed_{axis}"] for axis in ("a", "b", "c")})
        if self.operation == "sme_neon":
            row.update(sme_pool=_sme_pool(self.config["n"]),
                       workspace_source="estimated SME packed panels, slots and worker scratch",
                       residency="live process-local SME+NEON pool")
        else:
            row.update(workspace_peak_bytes=profile["workspace_bytes"],
                       workspace_reserved_bytes=profile["workspace_reserved_bytes"],
                       workspace_source="native Metal profile")
            if self.operation == "prepared_b":
                row["residency"] += ", one prepared GPU B reused"
        return row


def _gemm_route(operation, info):
    return {
        "backend": info["backend_name"], "precision": info["precision_name"],
        "s": info["actual_s"], "algorithm": info.get("algo_name", operation),
        "fallback": info["fell_back_nonfinite"] or info.get("fell_back_imbalance", False),
    }


def _fastmm_route(config, info):
    planes = info["odd_slices_used"] + info["winograd_slices_used"] + info["standard_slices_used"]
    factor = 2 if config["dtype"] == "complex_2m" else 1
    return {
        "backend": "metal", "precision": "emulated_int8",
        "s": planes // factor, "algorithm": info["algo_name"],
        "fallback": info["algo_used"] == 0,
    }


def solver_inputs(config):
    import numpy as np

    n, rhs = config["n"], config["rhs"]
    rng = np.random.default_rng(config["seed"])
    complex_input = config["dtype"] == "complex"
    a = _matrix(rng, (n, n), complex_input, order="F")
    b = _matrix(rng, (n, rhs), complex_input, order="F")
    if config["factor"] == "chol":
        # Strictly diagonally dominant Hermitian matrix, including both triangles
        # for the independent residual. No extra dense transpose or index arrays.
        a *= 0.5
        for j in range(n):
            a[:j, j] = a[j, :j].conj()
        np.fill_diagonal(a, n + 2.5)
    else:
        indices = np.arange(n)
        boost = math.sqrt(n) + (2.5 if complex_input else 2)
        a[indices, indices] += (1 - 2 * (indices % 2)) * boost
        if complex_input:
            a[indices, indices] += 0.5j * (1 - (indices & 2)) * boost
    # As in the production benchmarks, form b from a dense known solution.
    np.copyto(b, a @ b)
    return a, b


def hpl_by_rhs(a, b, x, norm_a):
    """Independent binary64 HPL check, one scaled backward error per column."""
    import numpy as np

    r = np.max(np.abs(b - a @ x), axis=0)
    scale = norm_a * np.max(np.abs(x), axis=0) + np.max(np.abs(b), axis=0)
    return (r / (a.shape[0] * np.finfo(np.float64).eps * scale)).tolist()


class SolverWorkload(Workload):
    def __init__(self, config, stack):
        import numpy as np
        # Use the snapshot's own ABI for explicit Stage 2/3 moduli.
        try:
            from metal_ozaki._abi import MxpInfo, MxpOptions, ZMxpInfo, ZMxpOptions
        except ModuleNotFoundError as exc:
            if exc.name != "metal_ozaki._abi":
                raise
            from metal_ozaki.mxp import MxpInfo, MxpOptions, ZMxpInfo, ZMxpOptions  # paper-v1

        super().__init__(config, stack)
        self.a, self.b = solver_inputs(config)
        self.c = alloc_page_aligned(self.b.shape, dtype=self.b.dtype, order="F")
        self.input_sha256 = _digest_arrays(self.a, self.b)
        n = config["n"]
        row_sums = np.zeros(n)
        for i in range(0, n, 128):
            row_sums += np.abs(self.a[:, i:i + 128]).sum(axis=1)
        self.norm_a = row_sums.max()
        lib = ctypes.CDLL(str(Path(os.environ["OZAKI_BUILD_DIR"]) / LIBRARIES[0]))
        if config["dtype"] == "complex":
            prefix, family, options, self.info_type = "z", "zmxp", ZMxpOptions, ZMxpInfo
        else:
            prefix, family, options, self.info_type = "d", "mxp", MxpOptions, MxpInfo
        self.opts = options()
        init = getattr(lib, f"ozaki_{family}_options_init")
        init.restype = None
        init(ctypes.byref(self.opts))
        stage = config["stage"]
        self.opts.stage1_prec = {1: 0, 2: 4, 3: 5}[stage]  # AUTO, Stage 2 only, Stage 3 only
        self.opts.target_hpl_err = HPL_TARGET
        self.opts.solver_opts.trailing_backend = 1  # explicit METAL, no CPU budget fallback
        if stage == 2:
            self.opts.stage2_s = config["s"]
        if stage == 3:
            self.opts.stage3_s = config["s"]
        op = "posv" if config["factor"] == "chol" else "gesv"
        self.symbol = f"ozaki_metal_{prefix}{op}_mxp"
        self.solve = getattr(lib, self.symbol)
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.solve.argtypes = [ptr, integer, integer, ptr, integer, ptr, integer,
                               ctypes.POINTER(options), ctypes.POINTER(self.info_type)]
        self.solve.restype = integer
        self.args = (self.ctx._require_open(), n, config["rhs"], self.a.ctypes.data, n,
                     self.c.ctypes.data, n, ctypes.byref(self.opts))

    def sample(self):
        import numpy as np

        np.copyto(self.c, self.b)
        info = self.info_type()
        start = perf_counter_ns()
        rc = self.solve(*self.args, ctypes.byref(info))
        elapsed = perf_counter_ns() - start
        if rc != 0:
            raise ValueError(f"{self.symbol} failed with info={rc}")
        if _digest_arrays(self.a, self.b) != self.input_sha256:
            raise ValueError("solver modified the coefficient matrix or original RHS")
        stage = info.stage_used
        if stage == 1:
            precision = {1: "fp16", 2: "bf16"}.get(info.stage1_prec_used, "unexpected")
        else:
            precision = "emulated_int8"
        requested_s = {1: None, 2: self.opts.stage2_s, 3: self.opts.stage3_s}[self.config["stage"]]
        route = {
            "stage": stage, "algorithm": self.symbol, "precision": precision,
            "backend": "metal" if info.gpu_trailing_ms > 0 else "no_gpu_trailing",
            "requested_s": requested_s, "fallback": bool(info.escalated_1_to_2 or info.escalated_2_to_3),
        }
        result = {
            "info": rc, "sha256": _digest_arrays(self.c),
            "hpl_by_rhs": hpl_by_rhs(self.a, self.b, self.c, self.norm_a),
            "native_hpl": info.final_hpl_err, "a_unchanged": True,
        }
        row = self.evidence(elapsed, info.total_ms, route, result)
        row.update(solver={key: getattr(info, key) for key, _ in info._fields_},
                   s_source=MXP_S_SOURCE if self.config["stage"] != 1 else "not applicable",
                   trailing_backend_option=self.opts.solver_opts.trailing_backend,
                   workspace_source="estimated factor storage only, excludes panel and IR scratch",
                   factor_storage_bytes=self.a.nbytes // (4 if stage == 1 else 1),
                   sync="synchronous native solve, RHS reset and residual outside timing",
                   residency="live MetalContext and solver caches until worker exit")
        return row


def expected_route(config):
    operation = config["operation"]
    if operation == "solve_mxp":
        complex_input = config["dtype"] == "complex"
        chol = config["factor"] == "chol"
        precision = "emulated_int8"
        if config["stage"] == 1:
            precision = "bf16" if chol and not complex_input else "fp16"
        return {
            "stage": config["stage"], "precision": precision, "backend": "metal",
            "requested_s": config["s"], "fallback": False,
            "algorithm": f"ozaki_metal_{'z' if complex_input else 'd'}{'posv' if chol else 'gesv'}_mxp",
        }
    if operation == "sme_neon":
        return {
            "backend": "sme_neon", "precision": "native_fp64", "s": 0,
            "algorithm": operation, "fallback": False,
        }
    return {
        "backend": "metal", "precision": "emulated_int8", "s": config["s"],
        "algorithm": "2m" if operation == "zgemm" else operation, "fallback": False,
    }


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _validate_solver(config, sample):
    result = sample.get("result", {})
    info = sample.get("solver", {})
    stage = config["stage"]
    if (not isinstance(info, dict) or info.get("stage_used") != stage or sample.get("trailing_backend_option") != 1
            or sample.get("s_source") != (MXP_S_SOURCE if stage != 1 else "not applicable")
            or info.get("stage1_prec_used") != {"fp16": 1, "bf16": 2}.get(sample["route"]["precision"], 0)
            or info.get("escalate_reason") != (0 if stage == 1 else 5)
            or info.get("escalated_1_to_2") != 0 or info.get("escalated_2_to_3") != 0
            or not _positive(info.get("gpu_trailing_ms")) or info.get("total_ms") != sample["native_elapsed_ms"]):
        raise ValueError(f"invalid solver backend or stage evidence {info!r}")
    for name, required in (("stage1_factor_ms", 1), ("stage1_krylov_ms", 1), ("stage2_ms", 2), ("stage3_ms", 3)):
        if not (_positive(info.get(name)) if stage == required else info.get(name) == 0):
            raise ValueError(f"wrong solver timing for {name}")
    if stage == 1 and config["dtype"] == "complex" and not _positive(info.get("gpu_3m_calls")):
        raise ValueError("complex Stage 1 missing 3M execution evidence")
    errors = result.get("hpl_by_rhs") if isinstance(result, dict) else None
    if (not isinstance(errors, list) or len(errors) != config["rhs"] or result.get("info") != 0
            or result.get("a_unchanged") is not True or not is_sha256(result.get("sha256"))
            or result.get("native_hpl") != info.get("final_hpl_err")
            or any(type(e) not in (int, float) or not 0 <= e <= HPL_TARGET
                   for e in [*errors, result.get("native_hpl")])):
        raise ValueError(f"failed solver residual or input preservation: {result!r}")
    size = 16 if config["dtype"] == "complex" else 8
    if (sample.get("factor_storage_bytes") != config["n"] ** 2 * size // (4 if stage == 1 else 1)
            or sample.get("workspace_source") != "estimated factor storage only, excludes panel and IR scratch"):
        raise ValueError("missing estimated solver factor storage")


def _validate_fastmm(config, sample):
    info = sample.get("fastmm", {})
    if not isinstance(info, dict):
        raise ValueError("missing native FastMM profile")
    result = sample["result"]
    complex_input = config["dtype"] == "complex_2m"
    standard = expected_route(dict(config, operation="zgemm" if complex_input else "dgemm"))
    if (sample.get("standard_route") != standard or not is_sha256(result.get("full_sha256"))
            or result["full_sha256"] != result.get("standard_sha256")):
        raise ValueError("FastMM full-matrix bitwise comparison with standard Metal GEMM failed")
    algorithm = sample["route"]["algorithm"]
    planes = config["s"] * (2 if complex_input else 1)
    odd = (planes if complex_input else planes - 1) if algorithm == "smirnov" else 0
    normal = info.get("standard_slices_used")
    if (not isinstance(normal, int) or normal not in (0, 1) or normal > planes - odd
            or (normal and (algorithm != "smirnov" or complex_input))
            or (info.get("algo_used"), info.get("tensor_rank")) != {"winograd": (1, 7), "smirnov": (2, 40)}[algorithm]
            or info.get("algo_name") != algorithm or info.get("odd_slices_used") != odd
            or info.get("winograd_slices_used") != planes - odd - normal
            or not _positive(info.get("group_batch_slices")) or info.get("total_ms") != sample["native_elapsed_ms"]
            or not _positive(info.get("total_workspace_bytes")) or not _positive(info.get("peak_scratch_bytes"))
            or info["total_workspace_bytes"] != sample.get("workspace_peak_bytes")
            or sample.get("workspace_source") != "native FastMM peak live bytes"):
        raise ValueError(f"invalid FastMM algorithm, slices or workspace evidence {info!r}")


def validate_sample(config, sample):
    if config["operation"] not in IMPLEMENTED:
        raise ValueError(f"{config['id']} has no benchmark adapter")
    if not isinstance(sample, dict):
        raise ValueError("missing sample")
    ns = sample.get("elapsed_ns")
    if type(ns) is not int or ns <= 0:
        raise ValueError("elapsed_ns must be a positive integer")
    native_ms = sample.get("native_elapsed_ms")
    if not _positive(native_ms):
        raise ValueError("native_elapsed_ms must be positive and finite")
    route = sample.get("route")
    expected = expected_route(config)
    if config["operation"] == "fastmm":
        if not isinstance(route, dict) or route.get("algorithm") not in ("smirnov", "winograd"):
            raise ValueError(f"unexpected FastMM route {route!r}")
        expected["algorithm"] = route["algorithm"]
    count_key = "requested_s" if config["operation"] == "solve_mxp" else "s"
    if (route != expected or type(route[count_key]) is not type(config["s"]) or route["fallback"] is not False):
        raise ValueError(f"{config['id']} unexpected route {route!r}")
    for name in ("allocations", "residency", "sync"):
        if not isinstance(sample.get(name), str) or not sample[name].strip():
            raise ValueError(f"missing {name}")
    for name in ("host_bytes", "process_peak_rss_bytes"):
        if type(sample.get(name)) is not int or sample[name] <= 0:
            raise ValueError(f"missing {name}")
    if sample["host_bytes"] != host_bytes(config):
        raise ValueError("host_bytes differs from the registered operands")
    if config["operation"] == "solve_mxp":
        return _validate_solver(config, sample)
    result = sample.get("result")
    if (not isinstance(result, dict) or type(result.get("checked_entries")) is not int
            or result["checked_entries"] != 64 or type(result.get("mismatches")) is not int
            or result["mismatches"] != 0 or type(result.get("max_abs_error")) not in (int, float)
            or result["max_abs_error"] != 0 or not is_sha256(result.get("sha256"))):
        raise ValueError(f"{config['id']} missing or failed numerical check: {result!r}")
    if config["operation"] == "fastmm":
        return _validate_fastmm(config, sample)
    pso = sample.get("gemm_pso")
    if not isinstance(pso, str):
        raise ValueError(f"{config['id']} missing GEMM PSO evidence")
    if config["operation"] == "batched" and pso not in (
        "batched_prod_gemm_mod_u8_aligned", "batched_prod_gemm_mod_u8_general"
    ):
        raise ValueError(f"{config['id']} wrong batched GEMM PSO {pso!r}")
    if config["operation"] == "sme_neon" and pso:
        raise ValueError(f"{config['id']} SME returned a GPU PSO {pso!r}")
    packed = sample.get("packed_operands")
    if not isinstance(packed, dict) or set(packed) != {"a", "b", "c"} or any(
        type(value) is not bool for value in packed.values()
    ):
        raise ValueError("missing operand packing evidence")
    if config["operation"] == "sme_neon":
        pool = sample.get("sme_pool")
        if not isinstance(pool, dict) or pool.get("scheduler") != "timing":
            raise ValueError(f"inactive or unexpected SME scheduler {pool!r}")
        estimate = sme_workspace(config["n"], pool.get("sme_threads"), pool.get("neon_threads"))
        if (sample.get("workspace_source") != "estimated SME packed panels, slots and worker scratch"
                or pool != dict(estimate, svl_bytes=64, scheduler="timing")
                or "workspace_peak_bytes" in sample or "workspace_reserved_bytes" in sample):
            raise ValueError("invalid SME workspace estimate or worker configuration")
        return
    if sample.get("workspace_source") != "native Metal profile":
        raise ValueError(f"{config['id']} missing or invalid workspace source")
    for name in ("workspace_peak_bytes", "workspace_reserved_bytes"):
        if type(sample.get(name)) is not int or sample[name] < (1 if name == "workspace_peak_bytes" else 0):
            raise ValueError(f"missing or invalid {name}")


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _emit(value):
    print(json_text(value), flush=True)


def worker(config):
    # SME selects its CPU pool policy from the process profile. Set it before loading native code.
    os.environ["OZAKI_RESOURCE_PROFILE"] = config["profile"]
    import metal_ozaki

    try:
        with ExitStack() as stack:
            adapter = SolverWorkload if config["operation"] == "solve_mxp" else GemmWorkload
            workload = adapter(config, stack)
            _emit({
                "schema": SCHEMA, "event": "ready", "case": config,
                "package": str(Path(metal_ozaki.__file__).resolve()),
                "libraries": loaded_libraries(),
                "shader_dir": str(Path(os.environ["OZAKI_SHADER_DIR"]).resolve()),
                "input_sha256": workload.input_sha256,
                "environment": dict(workload.environment, process_profile=os.environ["OZAKI_RESOURCE_PROFILE"]),
                "python": sys.version,
            })
            for command in sys.stdin:
                if command.strip() == "stop":
                    break
                if command.strip() == "prime" and config["operation"] == "fastmm":
                    sample = workload.sample(retain=True)
                elif command.strip() in ("prime", "sample"):
                    sample = workload.sample()
                else:
                    raise ValueError("unrecognized worker command")
                _emit({"event": "sample", "sample": sample})
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        _emit({"event": "error", "reason": str(exc)})
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="use 512³ cases and 15 samples each")
    parser.add_argument("--profile", choices=PROFILES, default="balanced")
    parser.add_argument("--output", type=Path, help="write JSON to a file instead of standard output")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        return worker(json.loads(args.worker.read_text(encoding="utf-8")))
    if args.long:
        configs = [
            case(f"dgemm-512-s{s}", "dgemm", "dgemm", 512, s, profile=args.profile)
            for s in (14, 16)
        ]
    else:
        configs = [dict(config, profile=args.profile) for config in diagnostic_cases()]
    report = {"schema": SCHEMA, "mode": "long" if args.long else "short", "cases": []}
    try:
        for config in configs:
            with ExitStack() as stack:
                workload = GemmWorkload(config, stack)
                warmup = workload.sample()
                validate_sample(config, warmup)
                samples = [workload.sample() for _ in range(15 if args.long else 5)]
                for sample in samples:
                    validate_sample(config, sample)
                    if sample["result"] != warmup["result"]:
                        raise ValueError("output changed between calls on identical operands")
                row = {
                    "case": config, "warmup": warmup, "samples": samples,
                    "environment": workload.environment,
                    "median_ns": statistics.median(sample["elapsed_ns"] for sample in samples),
                    "input_sha256": workload.input_sha256,
                }
                report["cases"].append(row)
        report["status"] = "measured"
    except (OSError, RuntimeError, ValueError) as exc:
        report.update(status="failed", reason=str(exc))
    output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output is None:
        print(output)
    else:
        write_text_atomic(args.output, output + "\n")
        print(args.output)
    return 0 if report["status"] == "measured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
