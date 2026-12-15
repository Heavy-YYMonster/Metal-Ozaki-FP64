"""Context lifetime, module-level dispatch and factor reuse."""

from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes as ct
import gc
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import weakref

import numpy as np
import pytest

import metal_ozaki as mo
from metal_ozaki import linalg


@pytest.mark.parametrize("fn", [mo.gemm, mo.zgemm, mo.gemm_batched])
def test_invalid_module_options_do_not_initialize_a_device(mock_native, fn):
    _, _, lifecycle = mock_native
    a = np.eye(2)
    if fn is mo.gemm_batched:
        a = a[None]
    for options, error in (({"s": True}, TypeError), ({"s": 16.5}, TypeError),
                           ({"backend": 5}, ValueError), ({"profile": "invalid"}, ValueError)):
        with pytest.raises(error):
            fn(a, a, **options)
    assert lifecycle == []


def test_default_creation_is_lazy_atomic_and_retryable(mock_native):
    lib, _, lifecycle = mock_native
    mo.trim_workspace()
    assert lifecycle == []
    lib.pointer = None
    with pytest.raises(RuntimeError, match="create failed"):
        mo.default_context()

    lib.pointer = 17
    barrier = threading.Barrier(8)

    def acquire(_):
        barrier.wait(timeout=10)
        return mo.default_context()

    with ThreadPoolExecutor(max_workers=8) as pool:
        contexts = list(pool.map(acquire, range(8)))
    assert all(ctx is contexts[0] for ctx in contexts)
    assert lifecycle == ["create", "create"]
    contexts[0].close()
    mo.close_default_context()
    assert lifecycle[-1] == "close"
    assert mo.default_context() is not contexts[0]
    assert lifecycle == ["create", "create", "close", "create"]


def test_close_default_releases_cached_owner(mock_native):
    _, _, lifecycle = mock_native
    owner = weakref.ref(mo.default_context())
    gc.collect()
    assert owner() is not None
    mo.close_default_context()
    gc.collect()
    assert owner() is None and lifecycle == ["create", "close"]


def test_profile_replacement_preserves_explicit_context_and_environment(mock_native, monkeypatch):
    _, context, lifecycle = mock_native
    monkeypatch.setenv("OZAKI_RESOURCE_PROFILE", "background")
    with context(profile="performance") as explicit:
        original = mo.default_context()
        assert original.profile == "background"
        try:
            for bad, error in ((True, TypeError), ("unknown", ValueError)):
                with pytest.raises(error):
                    mo.set_default_profile(bad)
            mo.set_default_profile("background")
            assert mo.default_context() is original
            mo.set_default_profile("balanced")
            assert original.closed and not explicit.closed
            assert lifecycle == ["create", "create", "close"]
            assert mo.default_context().profile == "balanced"
            assert os.environ["OZAKI_RESOURCE_PROFILE"] == "background"
        finally:
            mo.set_default_profile(None)
        assert mo.default_context().profile == "background"
        assert explicit.profile == "performance" and not explicit.closed


def test_trim_does_not_construct_or_hold_global_lock(mock_native):
    lib, _, lifecycle = mock_native

    def trim(ptr):
        assert ptr == 17
        # A concurrent close may retire the owner, but not destroy its buffers yet.
        closer = threading.Thread(target=mo.close_default_context, daemon=True)
        closer.start()
        closer.join(timeout=5)
        assert not closer.is_alive()
        assert lifecycle == ["create"]
        lifecycle.append("trim")

    lib.ozaki_metal_trim_workspace = trim
    mo.trim_workspace()
    ctx = mo.default_context()
    mo.trim_workspace()
    assert ctx.closed and lifecycle == ["create", "trim", "close"]
    mo.trim_workspace()
    assert lifecycle[-1] == "close"
    with pytest.raises(RuntimeError, match="closed"):
        ctx.trim_workspace()


def _observe_queue(ctx):
    """Notify the test when a second caller actually encounters a busy context."""
    waiting = threading.Event()
    lock = ctx._call_lock

    class Probe:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                waiting.set()
                if not lock.acquire(timeout=5):
                    pytest.fail("queued call was never released")

        def __exit__(self, *exc):
            lock.release()

    ctx._call_lock = Probe()
    return waiting


@pytest.mark.parametrize("retire", ["close", "change_profile"])
def test_default_queues_gemm_until_lu_finishes_even_after_retirement(mock_native, retire):
    lib, _, lifecycle = mock_native
    mo.set_default_profile("balanced")
    old = mo.default_context()
    queued = _observe_queue(old)
    factoring, release = threading.Event(), threading.Event()
    calls = []

    def factor(ptr, *args):
        calls.append(("LU", ptr))
        factoring.set()
        assert release.wait(timeout=5)
        return 0

    def multiply(ptr, *args):
        assert release.is_set()
        calls.append(("GEMM", ptr))
        return -3

    lib.ozaki_metal_is_available = lambda: 1
    lib.ozaki_solver_options_init = lambda opts: None
    lib.ozaki_metal_dgetrf = factor
    lib.ozaki_metal_dgemm_blas = multiply
    a = np.eye(2)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(mo.lu_factor, a)
            try:
                assert factoring.wait(timeout=5)
                second = pool.submit(mo.gemm, a, a, backend="metal")
                assert queued.wait(timeout=5)
                if retire == "close":
                    mo.close_default_context()
                else:
                    mo.set_default_profile("performance")
                lib.pointer = 23
                replacement = mo.default_context()
                assert old.closed and replacement is not old
                with pytest.raises(RuntimeError, match="closed"):
                    old.gemm(a, a)
                assert lifecycle == ["create", "create"]
                assert calls == [("LU", 17)]
            finally:
                release.set()
            assert first.result(timeout=5)["info"] == 0
            with pytest.raises(RuntimeError, match="rc=-3"):
                second.result(timeout=5)
            assert calls == [("LU", 17), ("GEMM", 17)]
            assert lifecycle == ["create", "create", "close"]
            assert mo.default_context() is replacement
    finally:
        mo.set_default_profile(None)


def test_independent_contexts_can_run_in_parallel_and_reenter(mock_native):
    lib, context, _ = mock_native
    barrier = threading.Barrier(2)
    trimmed = []

    def multiply(ptr, *args):
        barrier.wait(timeout=5)
        # A regression to a non-reentrant lock should fail without deadlocking.
        owner = shared if ptr == 17 else explicit
        assert owner._call_lock.acquire(blocking=False)
        owner._call_lock.release()
        owner.trim_workspace()
        return 0

    shared = mo.default_context()
    lib.ozaki_metal_dgemm_blas = multiply
    lib.ozaki_metal_trim_workspace = trimmed.append
    a = np.eye(2)
    with context(23) as explicit, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(mo.gemm, a, a), pool.submit(explicit.gemm, a, a)]
        for job in jobs:
            job.result(timeout=6)
    assert sorted(trimmed) == [17, 23]


def test_initializing_default_does_not_block_an_independent_context(mock_native):
    lib, context, _ = mock_native
    creating, finished = threading.Event(), threading.Event()

    def create(*args):
        creating.set()
        assert finished.wait(timeout=5)
        return 23

    with context() as explicit, ThreadPoolExecutor(max_workers=1) as pool:
        lib.ozaki_metal_create_with_resource_profile = create
        lib.ozaki_metal_trim_workspace = lambda ptr: finished.set()
        job = pool.submit(mo.default_context)
        assert creating.wait(timeout=5)
        explicit.trim_workspace()
        assert job.result(timeout=5) is mo.default_context()


@pytest.mark.parametrize("complex_input", [False, True])
def test_prepared_and_context_close_during_an_active_call(mock_native, complex_input):
    lib, context, lifecycle = mock_native
    started = threading.Event()
    release = threading.Event()
    a = np.eye(2)

    def prepare(ptr, *args):
        args[-1]._obj.value = 91
        return 0

    def multiply(ptr, *args):
        assert ptr == 17 and args[8] == 91
        started.set()
        assert release.wait(timeout=5)
        return 0

    def destroy(ptr):
        assert ptr == 91
        lifecycle.append("release_b")

    lib.ozaki_metal_prepare_b_dgemm = lib.ozaki_metal_prepare_b_zgemm = prepare
    lib.ozaki_metal_dgemm_prepared_b = lib.ozaki_metal_zgemm_prepared_b = multiply
    lib.ozaki_metal_prepared_b_destroy = lib.ozaki_metal_prepared_b_zgemm_destroy = destroy
    owner = context()
    pb = owner.prepare_b_complex(a) if complex_input else owner.prepare_b(a)
    call = pb.zgemm if complex_input else pb.gemm
    with context(23) as other:
        with pytest.raises(ValueError, match="different MetalContext"):
            (other.zgemm_prepared_b if complex_input else other.gemm_prepared_b)(a, pb)
    queued = _observe_queue(owner)
    with ThreadPoolExecutor(max_workers=2) as pool:
        job = pool.submit(call, a)
        try:
            assert started.wait(timeout=5)
            second = pool.submit(call, a)
            assert queued.wait(timeout=5)
            owner.close()
            pb.close()
            assert owner.closed and pb.closed
            assert lifecycle == ["create", "create", "close"]
        finally:
            release.set()
        job.result(timeout=5)
        second.result(timeout=5)
    assert lifecycle[-2:] == ["release_b", "close"]
    pb.close()
    owner.close()
    assert len(lifecycle) == 5


def test_prepared_keeps_its_owner_alive_and_cannot_be_duplicated(mock_native):
    lib, context, lifecycle = mock_native

    def prepare(*args):
        args[-1]._obj.value = 31
        return 0

    lib.ozaki_metal_prepare_b_dgemm = prepare
    lib.ozaki_metal_prepared_b_destroy = lambda ptr: lifecycle.append("release_b")
    owner = context()
    ref = weakref.ref(owner)
    pb = owner.prepare_b(np.eye(2))
    for handle in (owner, pb):
        for duplicate in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError, match="native storage"):
                duplicate(handle)
    del handle, owner
    gc.collect()
    assert ref() is not None and lifecycle == ["create"]
    del pb
    gc.collect()
    assert ref() is None and lifecycle == ["create", "release_b", "close"]


def test_converted_batch_pointer_tables_keep_temporaries_alive(mock_native, monkeypatch):
    lib, _, _ = mock_native
    refs = {}
    original = linalg._data

    def remember(array):
        refs[array.ctypes.data] = weakref.ref(array)
        return original(array)

    def multiply(*args):
        gc.collect()
        for table in (args[8], args[10]):
            for index in range(2):
                address = np.ctypeslib.as_array(table[index], shape=(1,)).ctypes.data
                assert refs[address]() is not None
                assert table[index][0] == 1.5 + index
        return 0

    monkeypatch.setattr(linalg, "_data", remember)
    lib.ozaki_metal_dgemm_batch = multiply
    sources = [np.full((2, 2), i + 1.5, dtype=np.float32) for i in range(2)]
    mo.gemm_batched(sources, sources)
    gc.collect()
    assert len(refs) == 6 and all(ref() is None for ref in refs.values())


@pytest.mark.parametrize("pointer_batch", [False, True])
def test_converted_batch_alias_is_rejected_before_writes(mock_native, pointer_batch):
    _, _, lifecycle = mock_native
    out = np.arange(8.).reshape(2, 2, 2)
    before = out.copy()
    a = out.view(np.int64)
    b = np.ones_like(out)
    if pointer_batch:
        a = [np.ones((2, 2), dtype=np.int64), a[0]]
        b = list(b)
    with pytest.raises(RuntimeError, match="overlaps"):
        mo.gemm_batched(a, b, C_batch=out)
    assert lifecycle == []
    np.testing.assert_array_equal(out, before)


def test_missing_or_overlapping_batch_output_invalidates_the_whole_batch(mock_native):
    _, _, lifecycle = mock_native
    a = np.eye(2)
    out = np.full((2, 2), 7.0)
    with pytest.raises(TypeError, match="C_batch"):
        mo.gemm_batched([a, a], [a, a], C_batch=[out, None])
    shared = memoryview(out.view(np.int64))
    with pytest.raises(RuntimeError, match="overlaps"):
        mo.gemm(shared, a, C=out)
    with pytest.raises(RuntimeError, match="overlaps"):
        mo.gemm_batched([a, shared], [a, a], C_batch=[out, out.copy()])
    assert lifecycle == []
    np.testing.assert_array_equal(out, 7.0)


def test_fork_invalidates_inherited_handles_and_atexit_releases_default_once():
    # Fork only in a clean single-threaded helper with an inert native library.
    # The real Objective-C runtime must never be inherited from a pytest worker.
    script = """
import atexit, os
from types import SimpleNamespace

events = []
atexit.register(lambda: print(','.join(events)))
import metal_ozaki as mo
from metal_ozaki import _abi

def create(*args):
    events.append('create')
    return 17

_abi.metal_lib = lambda: SimpleNamespace(
    ozaki_metal_create_with_resource_profile=create,
    ozaki_metal_destroy=lambda ptr: events.append('destroy'),
)
owner = mo.default_context()
pid = os.fork()
if not pid:
    if not owner.closed:
        os._exit(1)
    owner.close()
    try:
        owner.trim_workspace()
    except RuntimeError:
        pass
    else:
        os._exit(4)
    if events != ['create'] or mo.default_context() is owner:
        os._exit(2)
    mo.close_default_context()
    os._exit(0 if events == ['create', 'create', 'destroy'] else 3)
if os.waitpid(pid, 0)[1] or owner.closed or mo.default_context() is not owner:
    raise RuntimeError('fork isolation failed')
"""
    env = dict(os.environ, PYTHONPATH=str(Path(mo.__file__).resolve().parents[1]), OPENBLAS_NUM_THREADS="1")
    process = subprocess.run([sys.executable, "-O", "-c", script], timeout=20,
                             env=env, text=True, capture_output=True, check=True)
    assert process.stdout.strip() == "create,destroy"


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("sym_pos", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_solve_and_reuse_factor_on_cpu(complex_input, sym_pos, vector, monkeypatch):
    def unexpected():
        pytest.fail("explicit CPU solver created a GPU context")

    monkeypatch.setattr(linalg, "default_context", unexpected)
    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    if complex_input:
        a = a.astype(np.complex128)
        a[0, 1], a[1, 0] = 1 - 2j, 1 + 2j
    matrix = a.copy()
    if sym_pos:
        matrix[0, 1] = np.nan
    b = np.array([1, 3]) if vector else np.array([[1, 2], [3, 4]])
    options = dict(panel_backend="cpu_neon", trailing_backend="cpu_neon")
    x, info = mo.solve(matrix, b, sym_pos=sym_pos, return_info=True, **options)
    factorize = mo.cholesky if sym_pos else mo.lu_factor
    reuse = mo.cholesky_solve if sym_pos else mo.lu_solve
    factor = factorize(matrix, **options)
    assert factor["info"] == 0 and "factor_profile" in info
    for result in (x, reuse(factor, b), reuse(factor, 2 * b) / 2):
        assert result.shape == b.shape and result.dtype == a.dtype
        np.testing.assert_allclose(a @ result, b, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("bad", [[True, 1], [1, 0], [-1, 1], [0, 2], [0.0, 1.0],
                                 [0], np.array([0, 2**64 - 1], dtype=np.uint64)])
def test_lu_solve_rejects_invalid_pivots_before_int32_conversion(bad):
    with pytest.raises((TypeError, ValueError), match="ipiv|pivot"):
        mo.lu_solve((np.eye(2), bad), [1.0, 1.0])


@pytest.mark.parametrize("kind", ["ctypes", "array_protocol"])
@pytest.mark.parametrize("route", ["gemm", "zgemm", "batch"])
def test_alias_checks_use_the_original_array_once(mock_native, kind, route):
    lib, _, lifecycle = mock_native
    out = np.eye(2, dtype=np.complex128 if route == "zgemm" else np.float64)
    raw = ((ct.c_float * 2) * 2).from_buffer(out)
    seen = []

    class Source:
        def __array__(self, dtype=None, copy=None):
            seen.append(1)
            # Conjugation without transposition copies even native complex input.
            return np.asarray(out if route == "zgemm" else raw, dtype=dtype)

    source = Source() if kind == "array_protocol" else raw
    other = out.copy()

    def call(alpha):
        if route == "gemm":
            return mo.gemm(source, other, alpha=alpha, trans_a=True, C=out)
        if route == "zgemm":
            return mo.zgemm(other, source, alpha=alpha, conj_b=True, C=out)
        return mo.gemm_batched([other, other], [other, source], alpha=alpha, C_batch=[out, other.copy()])

    with pytest.raises(RuntimeError, match="overlaps"):
        call(1)
    np.testing.assert_array_equal(out, other)
    assert not lifecycle
    lib.ozaki_metal_dgemm_blas = lib.ozaki_metal_zgemm_blas = lib.ozaki_metal_dgemm_batch = lambda *args: 0
    call(0)
    assert len(seen) == (2 if kind == "array_protocol" else 0)


@pytest.mark.parametrize("fn", [mo.gemm, mo.zgemm])
def test_numpy_time_scalars_are_neither_coefficients_nor_enums(mock_native, fn):
    _, _, lifecycle = mock_native
    a = np.eye(2)
    for key, code in (("alpha", 1), ("beta", 0), ("backend", 1), ("s", 16),
                      ("order", 101), ("trans_a", 112), ("trans_b", 113)):
        for value in (np.timedelta64(code, "ns"), np.datetime64(code, "ns")):
            with pytest.raises(TypeError, match=key):
                fn(a, a, **{key: value})
    assert not lifecycle


@pytest.mark.parametrize("factor,complex_factor", [
    (mo.lu_factor, False), (mo.cholesky, False), (mo.zlu_factor, True), (mo.zcholesky, True),
])
def test_factor_initializes_before_applying_python_options(mock_native, factor, complex_factor):
    lib, _, _ = mock_native
    initialized = []
    calls = []

    def initialize(opts):
        opts = opts._obj
        assert isinstance(opts, linalg.abi.ZSolverOptions if complex_factor else linalg.abi.SolverOptions)
        opts.nb, opts.trailing_backend = 32, 1
        initialized.append(opts)

    def record(*args):
        opts = args[-3 if complex_factor else -2]._obj
        initialized_opts = initialized.pop()
        assert opts is initialized_opts
        calls.append((opts.nb, opts.trailing_backend))
        return 0

    lib.ozaki_metal_is_available = lambda: 1
    if complex_factor:
        lib.ozaki_zsolver_options_init = initialize
        lib.ozaki_metal_zgetrf = lib.ozaki_metal_zpotrf = record
        default_nb, default_backend = 0, 0
    else:
        lib.ozaki_solver_options_init = initialize
        lib.ozaki_metal_dgetrf = lib.ozaki_metal_dpotrf = record
        default_nb, default_backend = 256, 1
    a = np.eye(2)
    factor(a)
    factor(a, nb=0)
    factor(a, trailing_backend="auto")
    factor(a, nb=0, trailing_backend="auto")
    factor(a, nb=7, trailing_backend="metal")
    assert calls == [(default_nb, default_backend), (0, default_backend),
                     (default_nb, 0), (0, 0), (7, 1)]
    assert not initialized


def test_real_factor_nonfinite_checks_preserve_cholesky_info():
    options = dict(panel_backend="cpu_neon", trailing_backend="cpu_neon")
    for bad in (np.nan, np.inf, -np.inf):
        for where in ((0, 1), (1, 0), (1, 1)):
            a = np.eye(2)
            a[where] = bad
            with pytest.raises(ValueError, match="finite"):
                mo.lu_factor(a, **options)
            if where == (0, 1):
                factor = mo.cholesky(a, **options)
                assert factor["info"] == 0
                np.testing.assert_array_equal(factor["L"].view(np.uint64), a.view(np.uint64))
            elif where == (1, 1) and not np.isposinf(bad):
                assert mo.cholesky(a, **options)["info"] == 2
            else:
                with pytest.raises(ValueError, match="lower triangle"):
                    mo.cholesky(a, **options)


def test_module_calls_share_a_live_context():
    if not mo.metal_is_available():
        pytest.skip("requires Metal")
    mo.close_default_context()
    a = np.diag([1., 2., 4., 8.])
    b = np.arange(1., 5.)
    try:
        np.testing.assert_array_equal(mo.dgemm(a, a, backend="metal"), a @ a)
        owner = mo.default_context()
        np.testing.assert_array_equal(mo.zgemm(a, a, backend="metal"), a @ a)
        np.testing.assert_array_equal(mo.gemm_fastmm(a, a), a @ a)
        np.testing.assert_array_equal(mo.solve(a, b), b / a.diagonal())
        np.testing.assert_array_equal(mo.solve_mxp(a, b, prec="stage3"), b / a.diagonal())
        mo.trim_workspace()
        assert mo.default_context() is owner and not owner.closed
    finally:
        mo.close_default_context()
