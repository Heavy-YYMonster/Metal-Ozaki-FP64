"""Pair paper-v1 and v2 on one M5 Pro, or exercise the protocol on an M2.

Supply two exported source trees and the full candidate SHA. M5 measurements
use fresh per-side builds and require GPU-idle telemetry.
M2 diagnostics use existing builds of the same commit in separate locations.
M5 noise controls use two isolated paper-v1 snapshots for one registered case.
Each run creates a new evidence directory containing the worker transcripts,
build logs, and report.json. Only a full gate can set gate_passed to true.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha1
import itertools
import json
import os
from pathlib import Path
import re
import select
import statistics
import subprocess
import sys
import time

from _atomic_io import write_text_atomic
from bench_v2 import (
    IMPLEMENTED, LIBRARIES, SCHEMA, case, diagnostic_cases, file_sha256, is_sha256,
    json_text, validate_sample,
)


REPO = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("bench_v2.py").resolve()
WRAPPERS = Path("wrappers/python")
SHADERS = Path("csrc/metal/shaders")
SOURCE_PATHS = ("Makefile", "build_manifest.json", "csrc", str(WRAPPERS))
MIN_PAIRS = 5
MAX_PAIRS = 15
THROUGHPUT_GOAL = 1.0
PERFORMANCE_FLOOR = 0.98
MAX_SCALED_MAD = 0.01
GPU_IDLE_PCT = 5.0


def gate_cases():
    """All mandatory routes, with each size, profile and precision paired separately."""
    configs = [
        case(f"dgemm-{n}-s{s}", "dgemm", "dgemm", n, s)
        for n, s in itertools.product((4096, 8192), (14, 16))
    ] + [
        case(f"zgemm-8192-2m-s{s}", "zgemm", "zgemm", 8192, s, algorithm="2M")
        for s in (16, 18)
    ] + [
        case(f"fastmm-{dtype}-{n}-{profile}", "fastmm", "fastmm", n, s,
             profile=profile, dtype=dtype)
        for (dtype, s), n, profile in itertools.product(
            (("real", 16), ("complex_2m", 18)), (12288, 16384), ("performance", "balanced")
        )
    ] + [
        case("batched-256x96", "batched_prepared_b", "batched", 96, 16, batch=256),
        case("prepared-b-4096", "batched_prepared_b", "prepared_b", 4096, 16),
    ] + [
        case(f"sme-neon-{n}", "sme_neon", "sme_neon", n, 0)
        for n in (4096, 8192)
    ] + [
        case(f"solve-stage1-{dtype}-{factor}-{rhs}rhs", "solve_stage1", "solve_mxp",
             16384, None, dtype=dtype, factor=factor, rhs=rhs, stage=1)
        for dtype, factor, rhs in itertools.product(("real", "complex"), ("lu", "chol"), (1, 16))
    ] + [
        case(f"solve-stage{stage}-{dtype}-{factor}-s{s}", "solve_stage23", "solve_mxp",
             16384, s, dtype=dtype, factor=factor, rhs=1, stage=stage)
        for stage, dtype, counts in (
            (2, "real", (8, 9, 10)), (2, "complex", (8, 9, 10)),
            (3, "real", (16,)), (3, "complex", (18,)),
        )
        for factor, s in itertools.product(("lu", "chol"), counts)
    ]
    return configs


def strict_json(text):
    def invalid(token):
        raise ValueError(f"invalid JSON constant {token!r}")

    return json.loads(text, parse_constant=invalid)


def clean_environment():
    # Ambient overrides can silently change dispatch, compilation, or image search.
    forbidden = ("OZAKI_", "DYLD_", "PYTHON", "VECLIB_", "OPENBLAS_", "OMP_", "GOTO_")
    consumed_by_make = {"MAKEFLAGS", "MFLAGS", "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS"}
    return {
        key: value for key, value in os.environ.items()
        if not key.startswith(forbidden) and key not in consumed_by_make
    }


def resolve_revision(revision):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], cwd=REPO, text=True
    ).strip()


def verified_source(root, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("a full 40-character Git commit SHA is required")
    resolved = resolve_revision(revision)
    if resolved != revision:
        raise ValueError(f"{revision} is not the resolved commit SHA")
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", revision, "--", *SOURCE_PATHS], cwd=REPO
    )
    tracked = {}
    for entry in tree.split(b"\0")[:-1]:
        metadata, filename = entry.split(b"\t", 1)
        mode, kind, expected = metadata.split()
        relative = Path(os.fsdecode(filename))
        path = root / relative
        if (kind != b"blob" or mode == b"120000" or not path.is_file()
                or path.resolve() != path):
            raise ValueError(f"missing or nonisolated source at {path}")
        data = path.read_bytes()
        actual = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != expected.decode():
            raise ValueError(f"{path} differs from {revision}")
        tracked[relative] = actual
    if not tracked or Path("Makefile") not in tracked:
        raise ValueError(f"empty source manifest for {revision}")
    for subtree in (root / "csrc", root / WRAPPERS):
        unexpected = [
            str(path.relative_to(root)) for path in subtree.rglob("*")
            if (path.is_file() or path.is_symlink())
            and "__pycache__" not in path.parts and path.relative_to(root) not in tracked
        ]
        if unexpected:
            raise ValueError(f"unexpected source files in {root}: {', '.join(sorted(unexpected)[:5])}")
    return tracked


@dataclass(frozen=True)
class Side:
    name: str
    root: Path
    revision: str
    build: Path
    results: Path

    def environment(self):
        return {
            **clean_environment(),
            "PYTHONPATH": str(self.root / WRAPPERS),
            "OZAKI_BUILD_DIR": str(self.build),
            "OZAKI_SHADER_DIR": str(self.root / SHADERS),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def library_digests(self):
        libraries = [self.build / name for name in LIBRARIES]
        for path in libraries:
            if not path.is_file() or path.resolve() != path:
                raise ValueError(f"missing or nonisolated library at {path}")
        return {str(path): file_sha256(path) for path in libraries}

    def build_fresh(self):
        # Both revisions expose the dylib targets. The tag's aggregate build also
        # requires archived benchmarks and test sources outside our manifest.
        command = ["make", f"BUILD_DIR={self.build}", f"PYTHON={sys.executable}",
                   *(str(self.build / name) for name in LIBRARIES)]
        if self.build.exists():
            raise ValueError(f"fresh build already exists at {self.build}")
        with (self.results / "build.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=self.root, env=clean_environment(), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        return command


def validate_worker(config, side, libraries, reply):
    if not isinstance(reply, dict) or reply.get("event") != "ready":
        raise ValueError(f"missing ready evidence from {side.name}")
    expected = {
        "schema": SCHEMA,
        "case": config,
        "package": str(side.root / WRAPPERS / "metal_ozaki" / "__init__.py"),
        "shader_dir": str(side.root / SHADERS),
        "libraries": libraries,
        "python": sys.version,
    }
    for name, value in expected.items():
        if reply.get(name) != value:
            raise ValueError(f"{side.name} worker provenance mismatch for {name}")
    if not is_sha256(reply.get("input_sha256")):
        raise ValueError(f"missing input digest from {side.name}")
    env = reply.get("environment")
    if (not isinstance(env, dict) or env.get("profile") != config["profile"]
            or env.get("process_profile") != config["profile"]):
        raise ValueError(f"{side.name} Metal profile mismatch")
    if (not isinstance(env.get("device"), str) or not env["device"].startswith("Apple M")
            or type(env.get("max_safe_k_block")) is not int
            or type(env.get("int8_lowbit_exact_gt24")) is not bool
            or not env.get("numpy_version")):
        raise ValueError(f"{side.name} device or toolchain evidence missing")
    return env


@contextmanager
def open_worker(case_path, side):
    prefix = side.results / case_path.stem
    with prefix.with_suffix(".stderr").open("w", encoding="utf-8") as stderr, \
            prefix.with_suffix(".jsonl").open("w", encoding="utf-8", buffering=1) as transcript:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-s", "-X", f"pycache_prefix={side.results / 'pycache'}",
             str(WORKER), "--worker", str(case_path)],
            env=side.environment(), cwd=side.results, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, text=True,
        )

        def receive(command=None):
            if command:
                proc.stdin.write(f"{command}\n")
                proc.stdin.flush()
            readable, _, _ = select.select([proc.stdout], [], [], 240)
            if not readable:
                raise TimeoutError(f"{side.name} timed out for {case_path.stem}")
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{side.name} exited early; see {prefix.with_suffix('.stderr')}")
            transcript.write(line)
            reply = strict_json(line)
            if not isinstance(reply, dict):
                raise ValueError(f"{side.name} worker replied with invalid evidence")
            if reply.get("event") == "error":
                raise RuntimeError(f"{side.name} worker failed: {reply.get('reason')}")
            return reply

        try:
            yield receive
            proc.stdin.write("stop\n")
            proc.stdin.flush()
            if proc.wait(timeout=15) != 0:
                raise RuntimeError(f"{side.name} worker did not exit successfully")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
            proc.stdout.close()


def observation(receive, config, command="sample"):
    record = receive(command)
    if record.get("event") != "sample":
        raise ValueError("worker did not return a sample")
    sample = record.get("sample")
    validate_sample(config, sample)
    return sample


def compare_outputs(first, second):
    if first["route"] != second["route"]:
        raise ValueError("actual backend, algorithm or precision changed across paired calls")
    if first.get("sme_pool") != second.get("sme_pool"):
        raise ValueError("SME worker configurations differ")
    if first.get("packed_operands") != second.get("packed_operands"):
        raise ValueError("operand packing differs between paired calls")
    for name in ("odd_slices_used", "winograd_slices_used", "standard_slices_used"):
        if first.get("fastmm", {}).get(name) != second.get("fastmm", {}).get(name):
            raise ValueError(f"FastMM changed {name}")
    # Floating-point refinement can legitimately take different iterations.
    # Each solution has already passed an independent full residual check.
    if "stage" not in first["route"] and first["result"] != second["result"]:
        raise ValueError("checked outputs differ between calls with the same inputs")


def summarize_pairs(pairs):
    count = len(pairs)
    if count not in (MIN_PAIRS, MAX_PAIRS):
        raise ValueError("paired decisions require 5 or 15 observations")
    ratios = []
    for i, pair in enumerate(pairs):
        expected = ["baseline", "candidate"] if i % 2 == 0 else ["candidate", "baseline"]
        if pair.get("order") != expected:
            raise ValueError("invalid AB/BA sample order")
        times = [pair.get(name, {}).get("elapsed_ns") for name in ("baseline", "candidate")]
        if any(type(value) is not int or value <= 0 for value in times):
            raise ValueError("invalid raw pair time")
        ratios.append(times[0] / times[1])
    median = statistics.median(ratios)
    scaled_mad = 1.4826 * statistics.median(abs(ratio - median) for ratio in ratios) / median
    # Distribution-free one-sided lower bound for the paired median (sign test).
    # The first of 5 and fourth of 15 both have coverage above 95%.
    lower = sorted(ratios)[0 if count == MIN_PAIRS else 3]
    return {
        "ratios_baseline_over_candidate": ratios, "median_ratio": median,
        "scaled_mad": scaled_mad, "lower_bound_95": lower,
    }


def boundary(summary):
    return (
        summary["median_ratio"] < THROUGHPUT_GOAL
        or summary["scaled_mad"] > MAX_SCALED_MAD
        or summary["lower_bound_95"] < PERFORMANCE_FLOOR
    )


def performance_verdict(summary):
    if summary["median_ratio"] < PERFORMANCE_FLOOR:
        return "regression"
    if summary["lower_bound_95"] < PERFORMANCE_FLOOR or summary["scaled_mad"] > MAX_SCALED_MAD:
        return "inconclusive"
    if summary["median_ratio"] < THROUGHPUT_GOAL:
        return "requires_baseline_noise_control"
    return "pass"


def throughput(config, pairs):
    """Effective TFLOPS, counting one factorization for each complete solve."""
    multiplier = 2 * config.get("batch", 1)
    if config["operation"] == "solve_mxp":
        multiplier = (2 if config["factor"] == "lu" else 1) / 3
    if config["operation"] == "zgemm" or config.get("dtype") in ("complex", "complex_2m"):
        multiplier *= 4
    flops = multiplier * config["n"] ** 3
    return {
        name: flops / (1000 * statistics.median(pair[name]["elapsed_ns"] for pair in pairs))
        for name in ("baseline", "candidate")
    }


def absolute_floor(config):
    """Required M5 Pro throughput in TFLOPS. FastMM includes both profiles."""
    op = config["operation"]
    if op == "dgemm" and config["n"] in (4096, 8192):
        return {14: 4.04, 16: 3.55}[config["s"]]
    if op == "zgemm":
        return {16: 6.88, 18: 6.18}[config["s"]]
    if op == "fastmm":
        return {"real": 3.82, "complex_2m": 6.60}[config["dtype"]]
    if op == "sme_neon":
        return {4096: 1.45, 8192: 1.28}[config["n"]]
    if config.get("stage") == 1 and config["rhs"] == 1:
        return {("real", "lu"): 9.1, ("real", "chol"): 10.8,
                ("complex", "lu"): 13.6, ("complex", "chol"): 16.1}[config["dtype"], config["factor"]]
    return None


def measure_case(config, case_path, sides, libraries, row, diagnostic, *, noise_control=False):
    floor = absolute_floor(config)
    with ExitStack() as stack:
        receive = {}
        for side in sides:
            read = stack.enter_context(open_worker(case_path, side))
            ready = read()
            env = validate_worker(config, side, libraries[side.name], ready)
            if diagnostic and env["device"] != "Apple M2":
                raise ValueError(f"{side.name} did not report an Apple M2 device")
            if not diagnostic and (
                env["device"] != "Apple M5 Pro" or env["int8_lowbit_exact_gt24"] is not True
                or env["max_safe_k_block"] != 65536
            ):
                raise ValueError(f"{side.name} lacks the required M5 Pro Metal capability probes")
            row["workers"][side.name] = ready
            receive[side.name] = read
        first, second = (row["workers"][side.name] for side in sides)
        if first["input_sha256"] != second["input_sha256"]:
            raise ValueError("operands differ between workers")
        if first["environment"] != second["environment"]:
            raise ValueError("device, profile or toolchain differs between workers")

        warmups = row["warmups"]
        if config["operation"] == "sme_neon":
            # The first large call only accrues the active-time budget. The next
            # call runs the initial cluster election before any timed pair.
            row["sme_setup"] = {name: observation(read, config) for name, read in receive.items()}
        for name, read in receive.items():
            warmups[name] = observation(read, config)
            if "sme_setup" in row:
                compare_outputs(row["sme_setup"][name], warmups[name])
        compare_outputs(warmups["baseline"], warmups["candidate"])
        pairs = row["pairs"]
        for i in range(MAX_PAIRS):
            order = list(receive) if i % 2 == 0 else list(reversed(receive))
            pair = {"order": order}
            for name in order:
                # Give each worker the same immediate predecessor, even
                # when the AB/BA order changes. Only the next call is timed.
                prime = observation(receive[name], config, "prime")
                compare_outputs(warmups[name], prime)
                pair[f"{name}_prime"] = prime
                pair[name] = observation(receive[name], config)
                compare_outputs(warmups[name], pair[name])
            pairs.append(pair)
            if len(pairs) == MIN_PAIRS:
                row["first_five"] = summarize_pairs(pairs)
                below_floor = floor is not None and throughput(config, pairs)["candidate"] < floor
                if not noise_control and not below_floor and not boundary(row["first_five"]):
                    break
        row["summary"] = summarize_pairs(pairs)
        row["median_tflops"] = throughput(config, pairs)
    if diagnostic or noise_control:
        row["status"] = "diagnostic" if diagnostic else "noise_control"
        return
    row["required_tflops"] = floor
    row["absolute_pass"] = None if floor is None else row["median_tflops"]["candidate"] >= floor
    row["paired_status"] = performance_verdict(row["summary"])
    row["paired_pass"] = row["paired_status"] == "pass"
    row["status"] = "below_absolute_floor" if row["paired_pass"] and row["absolute_pass"] is False else row["paired_status"]


def gpu_idle_snapshot():
    # No privilege escalation. Keep HW residency and sampled utilization distinct.
    error = ""
    if os.geteuid() == 0:
        command = ["/usr/bin/powermetrics", "--samplers", "gpu_power", "-i", "1000", "-n", "3"]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=True)
            values = re.findall(r"(?im)^\s*GPU HW active residency:\s*([0-9.]+)%", result.stdout)
            if len(values) == 3:
                return {"command": command, "returncode": 0, "gpu_active_residency_pct": list(map(float, values))}
            error = "missing GPU active residency"
        except (OSError, subprocess.SubprocessError) as exc:
            error = str(exc)
    command = ["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-l", "-w", "0"]
    samples = []
    record = {"command": command, "gpu_utilization_pct": samples, "returncode": 1,
              "powermetrics_unavailable": error or "unprivileged process"}
    try:
        for i in range(3):
            if i:
                time.sleep(1)
            output = subprocess.check_output(command, text=True, timeout=5)
            values = re.findall(r'"Device Utilization %"\s*=\s*([0-9.]+)', output)
            if len(values) != 1:
                raise ValueError(f"expected one GPU utilization counter, found {len(values)}")
            samples.append(float(values[0]))
        record["returncode"] = 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        record["reason"] = str(exc)
    return record


class GpuBusy(ValueError):
    """A working counter measured an occupied GPU before or after a run."""


def validate_m5_device(fingerprint):
    metal = fingerprint.get("metal", {})
    if fingerprint.get("cpu_brand") != "Apple M5 Pro" or metal.get("name") != "Apple M5 Pro":
        raise ValueError("the parity gate requires an Apple M5 Pro")
    if (metal.get("available") is not True or metal.get("apple10") != 1
            or metal.get("metal4") != 1):
        raise ValueError("required Apple10/Metal 4 probe is unavailable")
    if (metal.get("power_source") != "AC Power" or metal.get("thermal_state") != "nominal"
            or metal.get("low_power_mode") is not False):
        raise ValueError("requires AC power, nominal thermal state and low power mode disabled")


def validate_m5_host(snapshot):
    # Both device probes and the toolchain must pass before GPU activity
    # can be treated as a retryable pre-timing condition.
    validate_m5_device(snapshot.get("fingerprint", {}))
    validate_toolchain(snapshot)
    gpu_idle = snapshot.get("gpu_idle", {})
    residency = gpu_idle.get("gpu_active_residency_pct", gpu_idle.get("gpu_utilization_pct"))
    if (gpu_idle.get("returncode") != 0 or not isinstance(residency, list) or len(residency) != 3
            or any(type(value) not in (int, float) or not 0 <= value <= 100
                   for value in residency)):
        raise ValueError("missing or invalid idle GPU telemetry")
    if max(residency) > GPU_IDLE_PCT:
        raise GpuBusy(f"idle GPU activity exceeds {GPU_IDLE_PCT:g}%")


DEVICE_PROBE = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/ps/IOPowerSources.h>
int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSProcessInfo *process = NSProcessInfo.processInfo;
        if (!device) return 1;
        CFTypeRef power = IOPSCopyPowerSourcesInfo();
        NSString *source = power ? (__bridge NSString *)IOPSGetProvidingPowerSourceType(power) : nil;
        NSArray *states = @[@"nominal", @"fair", @"serious", @"critical"];
        NSDictionary *report = @{
            @"available": @YES, @"name": device.name, @"registry_id": @(device.registryID),
            @"apple10": @([device supportsFamily:MTLGPUFamilyApple10]),
            @"metal4": @([device supportsFamily:MTLGPUFamilyMetal4]),
            @"power_source": source ?: @"unknown", @"thermal_state": states[process.thermalState],
            @"low_power_mode": @(process.isLowPowerModeEnabled),
            @"recommended_max_working_set_bytes": @(device.recommendedMaxWorkingSetSize)
        };
        NSData *json = [NSJSONSerialization dataWithJSONObject:report options:0 error:nil];
        if (power) CFRelease(power);
        if (!json) return 2;
        fwrite(json.bytes, 1, json.length, stdout);
    }
    return 0;
}
"""


def build_probe(path):
    command = ["clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc", "-x", "objective-c", "-",
               "-framework", "Foundation", "-framework", "Metal", "-framework", "IOKit", "-o", str(path)]
    subprocess.run(command, input=DEVICE_PROBE, text=True, check=True, env=clean_environment())


def get_fingerprint(probe, side):
    def read(*command):
        return subprocess.check_output(command, cwd=side.root, env=clean_environment(), text=True).strip()

    return {
        "cpu_brand": read("sysctl", "-n", "machdep.cpu.brand_string"),
        "mem_bytes": int(read("sysctl", "-n", "hw.memsize")),
        "clang_version": read("clang", "--version").splitlines()[0],
        "sdk_version": read("xcrun", "--show-sdk-version"),
        "macos_version": read("sw_vers", "-productVersion"),
        "macos_build": read("sw_vers", "-buildVersion"),
        "metal": strict_json(read(str(probe))),
    }


def host_snapshot(sides, diagnostic, probe):
    fingerprints = {side.name: get_fingerprint(probe, side) for side in sides}
    snapshot = {"fingerprint": fingerprints["baseline"], "versions": fingerprints}
    if not diagnostic:
        snapshot["gpu_idle"] = gpu_idle_snapshot()
    return snapshot


def preflight(sides, diagnostic, probe):
    """Retry only busy pre-timing windows, never a timed pair or the final check."""
    snapshot = host_snapshot(sides, diagnostic, probe)
    if diagnostic:
        return snapshot
    rejected = []
    for _ in range(20):
        try:
            validate_m5_host(snapshot)
        except GpuBusy:
            rejected.append(snapshot)
            time.sleep(3)
            snapshot = host_snapshot(sides, False, probe)
        except ValueError:
            break  # Return the evidence so the normal gate records the failure.
        else:
            break
    if rejected:
        snapshot["busy_windows"] = rejected
    return snapshot


def verify_isolation(sides, out):
    left, right = sides
    if not all(side.root.is_dir() for side in sides):
        raise ValueError("both source trees must exist")
    if left.root.is_relative_to(right.root) or right.root.is_relative_to(left.root):
        raise ValueError("use separate source snapshot directories")
    if left.build.is_relative_to(right.build) or right.build.is_relative_to(left.build):
        raise ValueError("use separate build directories")
    for side, other in ((left, right), (right, left)):
        if (out.is_relative_to(side.root) or side.root.is_relative_to(out)
                or side.build.is_relative_to(other.root) or other.root.is_relative_to(side.build)
                or side.root.is_relative_to(side.build)):
            raise ValueError("results and build paths must be isolated from the source snapshots")
    for name in LIBRARIES:
        a, b = left.build / name, right.build / name
        if a.is_file() and b.is_file() and a.samefile(b):
            raise ValueError(f"the two sides share {name}")


def validate_toolchain(snapshot):
    baseline, candidate = snapshot["versions"]["baseline"], snapshot["versions"]["candidate"]
    for key in ("clang_version", "sdk_version", "macos_version", "macos_build"):
        value = baseline.get(key)
        if not isinstance(value, str) or value in ("", "unknown") or value != candidate.get(key):
            raise ValueError(f"matched {key} evidence is required")
    if (baseline["metal"]["registry_id"] != candidate["metal"]["registry_id"]
            or baseline["mem_bytes"] != candidate["mem_bytes"]):
        raise ValueError("physical device evidence differs between sides")
    validate_m5_device(candidate)


def paired_pass(rows):
    by_id = {row["case"]["id"]: row for row in rows}
    configs = gate_cases()
    if len(rows) != len(configs) or len(by_id) != len(configs):
        return False
    for config in configs:
        row = by_id.get(config["id"])
        if (not row or row["case"] != config or row.get("paired_status", row.get("status")) != "pass"
                or config["operation"] not in IMPLEMENTED
                or len(row.get("pairs", [])) not in (MIN_PAIRS, MAX_PAIRS)):
            return False
        try:
            summary = summarize_pairs(row["pairs"])
            if (summary != row["summary"] or performance_verdict(summary) != "pass"
                    or (len(row["pairs"]) == MIN_PAIRS and boundary(summary))):
                return False
            for name in ("baseline", "candidate"):
                validate_sample(config, row["warmups"][name])
                compare_outputs(row["warmups"]["baseline"], row["warmups"][name])
                if config["operation"] == "sme_neon":
                    validate_sample(config, row["sme_setup"][name])
                    compare_outputs(row["sme_setup"][name], row["warmups"][name])
                keys = (name, f"{name}_prime")
                for pair in row["pairs"]:
                    for key in keys:
                        validate_sample(config, pair[key])
                        compare_outputs(row["warmups"][name], pair[key])
        except (KeyError, ValueError, TypeError):
            return False
    return True


def absolute_misses(rows):
    """Recompute from the raw pairs so an unchecked or omitted point cannot pass."""
    by_id = {row["case"]["id"]: row for row in rows}
    misses = {"baseline": {}, "candidate": {}}
    for config in gate_cases():
        floor = absolute_floor(config)
        if floor is None:
            continue
        row = by_id.get(config["id"], {})
        pairs = row.get("pairs", [])
        rates = {}
        if row.get("case") == config and len(pairs) in (MIN_PAIRS, MAX_PAIRS) and row.get("summary"):
            rates = throughput(config, pairs)
        for name, values in misses.items():
            actual = rates.get(name)
            if actual is None or actual < floor:
                values[config["id"]] = {"required_tflops": floor, "median_tflops": actual}
    return misses


def has_full_coverage(rows):
    return paired_pass(rows) and not absolute_misses(rows)["candidate"]


def run(args, out, report):
    diagnostic = args.diagnostic
    baseline_sha = args.baseline_sha or resolve_revision("refs/tags/paper-v1")
    if diagnostic:
        if args.candidate_sha != baseline_sha:
            raise ValueError("diagnostic self-comparison requires identical commit SHAs")
    else:
        paper_v1 = resolve_revision("refs/tags/paper-v1")
        if args.noise_control:
            if baseline_sha != paper_v1 or args.candidate_sha != paper_v1:
                raise ValueError("M5 noise control requires two paper-v1 snapshots")
        elif baseline_sha != paper_v1 or args.candidate_sha == paper_v1:
            raise ValueError("the M5 gate requires paper-v1 and a distinct v2 candidate")
    sides = tuple(
        Side(name, root.resolve(), revision, (build or (
            root / "build" if diagnostic else out / name / "build")).resolve(), out / name)
        for name, root, revision, build in (
            ("baseline", args.baseline_root, baseline_sha, args.baseline_build),
            ("candidate", args.candidate_root, args.candidate_sha, args.candidate_build),
        )
    )
    verify_isolation(sides, out)
    sources = {}
    libraries = {}
    for side in sides:
        side.results.mkdir()
        source = verified_source(side.root, side.revision)
        sources[side.name] = source
        report["versions"][side.name] = {
            "sha": side.revision, "root": str(side.root), "build": str(side.build),
            "source_manifest": {str(path): digest for path, digest in source.items()},
        }
        evidence = report["versions"][side.name]
        if not diagnostic:
            evidence["build_command"] = side.build_fresh()
        libraries[side.name] = side.library_digests()
        evidence["libraries"] = libraries[side.name]

    probe = out / "device_probe"
    build_probe(probe)
    report["before"] = preflight(sides, diagnostic, probe)
    try:
        if not diagnostic:
            validate_m5_host(report["before"])
        configs = diagnostic_cases() if diagnostic else gate_cases()
        if args.noise_control:
            configs = [c for c in configs if c["id"] == args.noise_control]
        for config in configs:
            row = {
                "case": config, "workers": {}, "warmups": {}, "pairs": [],
                "status": "unmeasured",
            }
            report["cases"].append(row)
            case_path = out / f"{config['id']}.json"
            write_text_atomic(case_path, json_text(config) + "\n")
            try:
                measure_case(config, case_path, sides, libraries, row, diagnostic,
                             noise_control=bool(args.noise_control))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                row.update(status="failed", reason=str(exc))
            print(f"{config['id']}: {row['status']}", flush=True)
            write_text_atomic(out / "progress.json", json_text(report) + "\n")
    finally:
        report["after"] = host_snapshot(sides, diagnostic, probe)
    if not diagnostic:
        validate_m5_host(report["after"])
        if report["before"]["fingerprint"] != report["after"]["fingerprint"]:
            raise ValueError("host, power state, or toolchain changed during the run")
    for side in sides:
        if verified_source(side.root, side.revision) != sources[side.name]:
            raise ValueError(f"{side.name} changed source or shaders during the run")
        if side.library_digests() != libraries[side.name]:
            raise ValueError(f"{side.name} changed libraries during the run")
    if report["worker_sha256"] != file_sha256(WORKER):
        raise ValueError("the benchmark adapter changed during measurement")
    if diagnostic or args.noise_control:
        mode = "diagnostic" if diagnostic else "noise_control"
        return mode if report["cases"] and all(row["status"] == mode for row in report["cases"]) else "failed"
    report["paired_pass"] = paired_pass(report["cases"])
    report["below_absolute_floor"] = absolute_misses(report["cases"])
    report["absolute_pass"] = not report["below_absolute_floor"]["candidate"]
    return "pass" if report["paired_pass"] and report["absolute_pass"] else "failed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--baseline-sha", help="full baseline SHA, defaults to the paper-v1 tag")
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--baseline-build", type=Path, help="override the diagnostic baseline build")
    parser.add_argument("--candidate-build", type=Path, help="override the diagnostic candidate build")
    parser.add_argument("--output-dir", type=Path, required=True, help="a new evidence directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diagnostic", action="store_true", help="M2 self-comparison of one SHA")
    modes.add_argument("--noise-control", metavar="CASE_ID", choices=[c["id"] for c in gate_cases()],
                       help="M5 Pro paper-v1 self-comparison, 15 pairs, never counts as acceptance")
    args = parser.parse_args(argv)
    if not args.diagnostic and (args.baseline_build or args.candidate_build):
        parser.error("build overrides are available only for diagnostic self-comparison")
    out = args.output_dir.resolve()
    if any(out.is_relative_to(root.resolve()) or root.resolve().is_relative_to(out)
           for root in (args.baseline_root, args.candidate_root)):
        parser.error("put the evidence directory outside both source snapshots")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))
    report = {
        "schema": SCHEMA, "mode": "diagnostic" if args.diagnostic else "noise_control" if args.noise_control else "m5_gate",
        "gate_passed": False, "paired_pass": None, "absolute_pass": None, "cases": [], "versions": {},
        "required_cases": [config["id"] for config in gate_cases()],
        "unimplemented_cases": [config["id"] for config in gate_cases()
                                if config["operation"] not in IMPLEMENTED],
        "worker_sha256": file_sha256(WORKER),
        "protocol": {
            "warmups_per_side": 1, "sme_warmups_per_side": 2,
            "primes_per_side_per_pair": 1,
            "initial_pairs": MIN_PAIRS, "max_pairs": MAX_PAIRS,
            "order": "AB/BA", "median_target": THROUGHPUT_GOAL,
            "ratio_floor": PERFORMANCE_FLOOR, "scaled_mad_limit": MAX_SCALED_MAD,
            "gpu_idle_max_active_pct": GPU_IDLE_PCT,
            "large_fastmm": "recreate FastMM inputs before prime, release operands and scratch after sample",
        },
    }
    try:
        report["status"] = run(args, out, report)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report.update(status="failed" if args.diagnostic else "blocked", reason=str(exc))
    report["families"] = {
        family: {row["case"]["id"]: row["status"] for row in report["cases"]
                 if row["case"]["family"] == family}
        for family in sorted({config["family"] for config in gate_cases()})
    }
    report["gate_passed"] = report["status"] == "pass"
    write_text_atomic(out / "report.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"{report['status']}: {out / 'report.json'}")
    return 0 if report["status"] in ("diagnostic", "noise_control", "pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
