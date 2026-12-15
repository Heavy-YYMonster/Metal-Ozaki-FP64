"""Fresh-process OpenBLAS checks. Child processes do not run pytest assertion rewriting."""

import ctypes as ct
import os
import sys

from metal_ozaki import _abi as abi


def equal(got, expected):
    if got != expected:
        raise AssertionError(f"expected {expected!r}, got {got!r}")


def thread_api(library, name):
    return getattr(library, "scipy_" + name, None) or getattr(library, name)


def resolved(library):
    equal(library.ozaki_cpu_openblas_available(), 1)
    return library.ozaki_cpu_openblas_resolved_path().decode()


def probe(case, expected):
    if case == "shared":
        raw = ct.CDLL(str(abi._build_dir() / "libmetal_ozaki.dylib"))
        for symbol in ("ozaki_cpu_set_openblas_path", "ozaki_cpu_openblas_resolved_path",
                       "ozaki_cpu_openblas_available", "ozaki_cpu_openblas_has_lapack",
                       "ozaki_cpu_accelerate_available", "ozaki_cpu_resolve_auto_backend"):
            getattr(raw, symbol)
        core = abi.lib()
        core.ozaki_cpu_set_openblas_path(os.fsencode(expected))
        equal(resolved(abi.metal_lib()), expected)
        equal(core.ozaki_cpu_openblas_resolved_path().decode(), expected)
    elif case in ("threads", "programmatic"):
        # A programmatic limit must be in place before Ozaki opens the library.
        manual = case == "programmatic"
        blas = ct.CDLL(expected if manual else resolved(abi.lib()))
        get_threads = thread_api(blas, "openblas_get_num_threads")
        get_threads.restype = ct.c_int
        if manual:
            set_threads = thread_api(blas, "openblas_set_num_threads")
            set_threads.argtypes = [ct.c_int]
            set_threads.restype = None
            set_threads(1)
            equal(get_threads(), 1)
            resolved(abi.lib())
        equal(get_threads(), 1)
    elif case in ("override", "clear", "relative"):
        core = abi.lib()
        if case == "clear":
            os.environ.pop("OZAKI_OPENBLAS_DYLIB")
        got = resolved(core)
        if case == "override":
            equal(got, expected)
        else:
            equal(os.path.realpath(got), os.path.realpath(expected))
    else:
        raise ValueError(case)


if __name__ == "__main__":
    probe(*sys.argv[1:])
