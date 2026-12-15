"""Shared checks for the ctypes ABI and for calls made through real Python owners."""

from contextlib import contextmanager
import ast
import importlib.util
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest

import metal_ozaki as mo
from metal_ozaki import _abi, _validation


class NativeFunction:
    """Callable that also accepts the argtypes/restype assignments made by ctypes."""

    def __init__(self, body=None):
        self.body = body

    def __call__(self, *args):
        if self.body is not None:
            return self.body(*args)


def check_layout(cls, size, alignment, *groups):
    """Each group lists consecutive fields of one width, without implicit padding."""
    if (ct.sizeof(cls), ct.alignment(cls)) != (size, alignment):
        pytest.fail(f"{cls.__name__} expected size {size}, alignment {alignment}")
    names = [name for _, fields in groups for name in fields.split()]
    if [name for name, _ in cls._fields_] != names:
        pytest.fail(f"{cls.__name__} expected fields {names}, got {cls._fields_}")
    offset = 0
    for width, fields in groups:
        for name in fields.split():
            field = getattr(cls, name)
            if (field.offset, field.size) != (offset, width):
                pytest.fail(f"{cls.__name__}.{name} expected offset {offset}, size {width}, got {field}")
            offset += width
    if offset != size:
        pytest.fail(f"{cls.__name__} fields total {offset} bytes, expected {size}")


def check_signatures(bind, signatures):
    """An older library can supply any subset, including just one symbol."""
    bind(SimpleNamespace())
    cases = [[name] for name in signatures] + [list(signatures)]
    for names in cases:
        lib = SimpleNamespace(**{name: NativeFunction() for name in names})
        bind(lib)
        for name in names:
            fn = getattr(lib, name)
            args, result = signatures[name]
            if fn.argtypes != args or fn.restype is not result:
                pytest.fail(f"{name} expected {args} -> {result}, got {fn.argtypes} -> {fn.restype}")

    return lib


@contextmanager
def recording_context(monkeypatch, symbols, *, pointer, bind, hook=None):
    """Record exactly what the wrapper passes to each fake native function."""
    calls = []

    def record(name, status):
        def invoke(*args):
            calls.append((name, args))
            if hook is not None:
                hook(name, args)
            return status
        return NativeFunction(invoke)

    lib = SimpleNamespace(
        ozaki_metal_is_available=lambda: 1,
        ozaki_metal_create=lambda preset, buf, cap: pointer,
        ozaki_metal_destroy=lambda ptr: None,
        **{name: record(name, status) for name, status in symbols.items()},
    )
    bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(_abi, "metal_lib", lambda: lib)
        try:
            with mo.MetalContext() as ctx:
                yield ctx, lib, calls
        finally:
            mo.close_default_context()


def extract_struct(arg, cls):
    obj = getattr(arg, "_obj", arg)
    if not isinstance(obj, cls):
        raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
    return obj


def ptr_addr(arg):
    return ct.cast(arg, ct.c_void_p).value or 0


def check_no_asserts(*files):
    root = Path(mo.__file__).resolve().parent
    for name in files:
        tree = ast.parse((root / name).read_text(encoding="utf-8"), filename=name)
        lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        if lines:
            pytest.fail(f"Runtime assertions in {name} at lines {lines}")


def run_optimized(script):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(Path(mo.__file__).resolve().parents[1]),
                                        str(Path(__file__).resolve().parent)))
    proc = subprocess.run([sys.executable, "-O", "-c", dedent(script)],
                          env=env, capture_output=True, text=True)
    if proc.returncode:
        pytest.fail(f"python -O failed ({proc.returncode}): {proc.stderr}{proc.stdout}")
    return proc.stdout


def check_blocked_timeline(monkeypatch, multiply, dtype, **options):
    """A clipped timeline must keep the event prefix and the already written result."""
    n = 257
    A = np.full((n, n), 2.0, dtype=dtype)
    B = np.ones((n, n), dtype=dtype)
    C = np.full((n, n), 3.0, dtype=dtype)
    expected = np.full((n, n), 2.0 * n + 0.5 * 3.0, dtype=dtype)

    def run():
        dest = C.copy()
        out, info = multiply(
            A, B, alpha=1.0, beta=0.5, C=dest, backend="metal", profile="fused",
            return_info=True, **options,
        )
        if out is not dest:
            pytest.fail("GEMM did not return the supplied C")
        np.testing.assert_array_equal(dest.view(np.uint64), expected.view(np.uint64))
        profile = info["profile"]
        if profile["events_total"] <= 64:
            pytest.fail(f"Expected >64 events, got {profile['events_total']}")
        return profile

    full = run()
    if full["events_truncated"] is not False or full["events_capacity"] < full["events_total"]:
        pytest.fail("Dynamic timeline capacity was insufficient")
    if len(full["events"]) != full["events_total"]:
        pytest.fail("Full timeline is missing events")

    monkeypatch.setattr(_validation, "estimate_timeline_capacity", lambda *args, **kwargs: 8)
    clipped = run()
    if clipped["events_truncated"] is not True or clipped["events_capacity"] != 8:
        pytest.fail("Clipped timeline did not report truncation at capacity 8")

    def coordinates(events):
        return [(e["stage"], e["panel"], e["row_begin"], e["rows"]) for e in events]

    if len(clipped["events"]) != 8 or coordinates(clipped["events"]) != coordinates(full["events"][:8]):
        pytest.fail("Clipped timeline must contain the first eight events in order")


def load_setup():
    path = Path(__file__).resolve().parents[2] / "setup.py"
    spec = importlib.util.spec_from_file_location("ozaki_setup", path)
    if spec is None or spec.loader is None:
        pytest.fail(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
