"""Double-precision GEMM, cached operands and linear solvers for NumPy arrays."""

from __future__ import annotations

import atexit
from contextlib import contextmanager, nullcontext
import ctypes as ct
import math
import os
import threading

import numpy as np

from . import _abi as abi, _validation as v
from ._abi import (
    Complex64, OPENBLAS_INSTALL_HINT, OZAKI_BACKEND_AUTO, OZAKI_BACKEND_CPU_SME_NEON,
    OZAKI_BACKEND_METAL, OZAKI_BACKEND_OPENBLAS, OZAKI_CHOL_GPU_DSYRK,
    OZAKI_NO_TRANS, OZAKI_ROW_MAJOR, OZAKI_SCALE_FAST,
)
from ._validation import (
    _NATIVE_C128, _NATIVE_F64, _prepare_input_operand, _prepare_output_c, _validate_bool,
    bounded_int, validate_complex_scalar, _validate_real_scalar,
)


def _symbol(lib, name):
    fn = getattr(lib, name, None)
    if fn is None:
        raise NotImplementedError(f"libmetal_ozaki.dylib does not export {name!r}. Rebuild the native library.")
    return fn


def metal_is_available():
    try:
        return bool(abi.metal_lib().ozaki_metal_is_available())
    except (OSError, AttributeError):
        return False


# Serialize default construction separately so unrelated contexts can make
# progress while the driver initializes. Only _state guards handle ownership.
_default_lock = threading.RLock()
_state = threading.RLock()
_default = None
_default_profile = None


class _NativeHandle:
    _ptr = None
    _users = 0
    _deferred = None

    def __init__(self, ptr, destroy):
        self._pid = os.getpid()
        self._destroy = destroy
        self._ptr = ptr

    @property
    def closed(self):
        return not self._ptr or self._pid != os.getpid()

    def _require_open(self):
        with _state:
            if self.closed:
                raise RuntimeError(f"{type(self).__name__} is closed")
            return self._ptr

    def close(self):
        """Reject new calls immediately. Release storage when outstanding calls return."""
        global _default
        with _state:
            if self.closed:
                return
            if _default is self:
                _default = None
            ptr, self._ptr = self._ptr, None
            if self._users:
                self._deferred = ptr
                return
        self._destroy(ptr)

    def _release(self):
        with _state:
            self._users -= 1
            if self._users or not self._deferred or self._pid != os.getpid():
                return
            ptr, self._deferred = self._deferred, None
        self._destroy(ptr)

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def __reduce_ex__(self, protocol):
        raise TypeError(f"{type(self).__name__} owns native storage and cannot be copied or pickled")

    def __del__(self):
        if self._ptr:
            self.close()


def default_context() -> MetalContext:
    """Get the process's shared Metal context, creating it on first use.

    Never share native handles across processes. Prefer spawn for Metal workers.
    """
    global _default
    with _default_lock:
        with _state:
            if _default is not None:
                return _default
        created = MetalContext(profile=_default_profile)
        with _state:
            _default = created
        return created


def close_default_context():
    """Close the shared context, if present. The next call creates it lazily."""
    global _default
    with _default_lock, _state:
        previous, _default = _default, None
    if previous is not None:
        previous.close()


def set_default_profile(profile: str | None):
    """Set the shared Metal and library CPU worker policy. None follows the environment.

    A change retires the current shared context and invalidates its prepared
    operands. Explicit contexts and shared BLAS settings are unaffected.
    """
    global _default, _default_profile
    policy = abi._resolve_resource_profile(profile)
    with _default_lock, _state:
        _default_profile = profile
        if _default is None or _default.profile == policy:
            return
        previous, _default = _default, None
    previous.close()


def _after_fork():
    # Do not destroy a parent's GPU objects or acquire its possibly held locks.
    global _default_lock, _state, _default
    _default_lock = threading.RLock()
    _state = threading.RLock()
    _default = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(close_default_context)


def _validate_context(ctx):
    if ctx is not None:
        if not isinstance(ctx, MetalContext):
            raise TypeError("ctx must be a MetalContext or None")
        ctx._require_open()


@contextmanager
def _use(ctx, prepared=None, *, create=True):
    # Pin both pointers before joining the per-context queue. A concurrent
    # close retires the handles without invalidating already accepted calls.
    while True:
        with _state:
            if ctx is None:
                ctx = _default
            if ctx is not None or not create:
                ptr = ctx._require_open() if ctx is not None else None
                pb = prepared._require_open() if prepared is not None else None
                if ctx is not None:
                    ctx._users += 1
                if prepared is not None:
                    prepared._users += 1
                break
        # Construction and waiting must never hold _state. Recheck the shared
        # owner under _state in case another thread already closed it.
        default_context()
    try:
        # A native LU call releases its internal mutex during panel lookahead.
        # Keep the whole operation exclusive on this context, including wait.
        with ctx._call_lock if ctx is not None else nullcontext():
            yield ctx, ptr, pb
    finally:
        try:
            if prepared is not None:
                prepared._release()
        finally:
            if ctx is not None:
                ctx._release()


def trim_workspace(ctx=None):
    """Release idle scratch buffers without creating a new default context."""
    _validate_context(ctx)
    with _use(ctx, create=False) as (active, ptr, _):
        if active is not None:
            active._lib.ozaki_metal_trim_workspace(ptr)


class MetalContext(_NativeHandle):
    """Own a Metal context with an independent resource policy.

    Calls on the same context run serially. Use separate contexts to run
    operations concurrently. Closing accepts no new calls and lets queued
    operations finish before releasing their storage.
    """

    def __init__(self, tile_preset=0, *, profile=None):
        if hasattr(self, "_pid"):
            raise RuntimeError("MetalContext is already initialized")
        preset = bounded_int(tile_preset, "tile_preset", 0, 2)
        policy = abi._resolve_resource_profile(profile)
        err = ct.create_string_buffer(2048)
        self._call_lock = threading.RLock()
        self._lib = lib = abi.metal_lib()
        create = getattr(lib, "ozaki_metal_create_with_resource_profile", None)
        if create is not None:
            ptr = create(preset, policy.encode("ascii"), err, len(err))
        elif policy == "performance" or (
            profile is None and os.environ.get("OZAKI_RESOURCE_PROFILE") not in ("balanced", "background")
        ):
            policy = "performance"
            ptr = lib.ozaki_metal_create(preset, err, len(err))
        else:
            raise RuntimeError(f"Resource profile {policy!r} requires an updated libmetal_ozaki.dylib")
        if not ptr:
            raise RuntimeError(f"ozaki_metal_create failed ({err.value.decode('utf-8', 'replace')})")
        self._profile = policy
        super().__init__(ptr, lib.ozaki_metal_destroy)

    @property
    def profile(self):
        return self._profile

    def _query(self, name, *args):
        with _use(self) as (_, ptr, _):
            return _symbol(self._lib, "ozaki_metal_" + name)(ptr, *args)

    def _query_string(self, name):
        buf = ct.create_string_buffer(256)
        self._query(name, buf, len(buf))
        return buf.value.decode("utf-8", "replace")

    @property
    def device_name(self):
        return self._query_string("device_name")

    @property
    def last_gemm_pso_name(self):
        return self._query_string("last_gemm_pso_name")

    @property
    def active_tile(self):
        m, n, sg = ct.c_int(), ct.c_int(), ct.c_int()
        self._query("active_tile", ct.byref(m), ct.byref(n), ct.byref(sg))
        return m.value, n.value, sg.value

    @property
    def max_safe_k_block(self):
        return int(self._query("max_safe_k_block"))

    @property
    def int8_lowbit_exact_gt24(self):
        return bool(self._query("int8_lowbit_exact_gt24"))

    @property
    def memory_limits(self):
        maximum, recommended = ct.c_uint64(), ct.c_uint64()
        self._query("device_memory_limits", ct.byref(maximum), ct.byref(recommended))
        return {"max_buffer_length_bytes": maximum.value, "recommended_working_set_bytes": recommended.value}

    def trim_workspace(self):
        trim_workspace(self)

    def gemm(self, A, B, **options):
        """Real GEMM. On rc == -3 discard C because partial writes are possible."""
        return gemm(A, B, ctx=self, **options)

    dgemm = gemm

    def zgemm(self, A, B, **options):
        """Complex GEMM. On rc == -3 discard C because partial writes are possible."""
        return zgemm(A, B, ctx=self, **options)

    def gemm_batched(self, A_batch, B_batch, **options):
        """Real batched GEMM. On rc == -2 or rc == -3 some slices may have been
        updated. Restore C_batch before retrying with beta != 0.
        """
        return gemm_batched(A_batch, B_batch, ctx=self, **options)

    def prepare_b(self, B, *, trans_b=False, order="C", **options):
        """Cache the scales and encoded planes of op(B) for subsequent real GEMM calls."""
        return _prepare(self, B, False, order, trans_b, False, options)

    def prepare_b_complex(self, B, *, trans_b=False, conj_b=False, order="C", **options):
        """Cache a complex right operand for subsequent 2M or 4M calls."""
        return _prepare(self, B, True, order, trans_b, conj_b, options)

    def gemm_prepared_b(self, A, prepared_b, **options):
        return _prepared(self, A, prepared_b, PreparedB, **options)

    def zgemm_prepared_b(self, A, prepared_b, **options):
        return _prepared(self, A, prepared_b, PreparedBComplex, **options)

    def gemm_fastmm(self, A, B, *, algo="auto", s=0, alpha=1.0, beta=0.0, C=None, return_info=False):
        """Use lossless Winograd or Smirnov. Auto selects the algorithm by shape."""
        return gemm_fastmm(A, B, ctx=self, algo=algo, s=s, alpha=alpha, beta=beta, C=C, return_info=return_info)

    def solve_mxp(self, A, b, **options):
        return solve_mxp(A, b, ctx=self, **options)

    def solve(self, A, b, **options):
        return solve(A, b, ctx=self, **options)

    def lu_factor(self, A, **options):
        return lu_factor(A, ctx=self, **options)

    def cholesky(self, A, **options):
        return cholesky(A, ctx=self, **options)

    def zlu_factor(self, A, **options):
        return zlu_factor(A, ctx=self, **options)

    def zcholesky(self, A, **options):
        return zcholesky(A, ctx=self, **options)

    def zsolve(self, A, b, **options):
        return zsolve(A, b, ctx=self, **options)


class _Prepared(_NativeHandle):
    """Strong ownership keeps the originating context alive while B is cached."""

    def __init__(self, ctx, lib, ptr, *, order, K, N, s, trans_b, **options):
        self._ctx = ctx
        self._order = order
        self._shape = K, N
        self._options = dict(s=s, **options)
        super().__init__(ptr, _symbol(lib, self._destroy_name))

    @property
    def order(self):
        return self._order

    @property
    def shape(self):
        return self._shape

    @property
    def s(self):
        return self._options["s"]


class PreparedB(_Prepared):
    """A cached real right operand owned by one context. Close it after use."""

    _destroy_name = "ozaki_metal_prepared_b_destroy"

    def gemm(self, A, **options):
        """Compute against cached B. On rc == -3 the output may be partially updated."""
        return self._ctx.gemm_prepared_b(A, self, **options)


class PreparedBComplex(_Prepared):
    """A complex, context-specific encoded B."""

    _destroy_name = "ozaki_metal_prepared_b_zgemm_destroy"

    @property
    def algo(self):
        return self._options["algo"]

    def zgemm(self, A, **options):
        """Compute against cached B. On rc == -3 the output may be partially updated."""
        return self._ctx.zgemm_prepared_b(A, self, **options)


def _data(array):
    dtype = Complex64 if array.dtype.kind == "c" else ct.c_double
    return array.ctypes.data_as(ct.POINTER(dtype))


def _check_backend(lib, key, backend, *, lapack=False):
    if backend == OZAKI_BACKEND_CPU_SME_NEON:
        abi._require_sme_neon(lib, key)
    if backend == OZAKI_BACKEND_OPENBLAS:
        probe = "ozaki_cpu_openblas_has_lapack" if lapack else "ozaki_cpu_openblas_available"
        check = getattr(lib, probe, None)
        if check is not None and not check():
            kind = "OpenBLAS LAPACK" if lapack else "OpenBLAS"
            raise RuntimeError(f"{kind} unavailable for {key}='openblas'. {OPENBLAS_INSTALL_HINT}")


def _gemm_status(lib, name, rc, opts):
    if rc:
        msg = f"{name} failed (rc={rc})"
        if rc == -1:
            backend = opts.backend or os.getenv("OZAKI_BACKEND", "auto").lower()
            if backend in ("", "auto"):
                backend = opts.cpu_fallback_backend or os.getenv("OZAKI_AUTO_FALLBACK_CPU", "").lower()
            if backend in ("openblas", OZAKI_BACKEND_OPENBLAS):
                if not getattr(lib, "ozaki_cpu_openblas_available", lambda: False)():
                    msg += f". OpenBLAS backend is unavailable. {OPENBLAS_INSTALL_HINT}"
        raise RuntimeError(msg)


def _options(ctx, z, m, n, k, options):
    # A profile snapshot only sizes the event buffer. Validate Python arguments
    # before creating a context or asking the driver about backend support.
    with _state:
        owner = ctx if ctx is not None else _default
        policy = owner.profile if owner is not None else _default_profile
    setup = v.setup_zgemm_options if z else v.setup_gemm_options
    return setup(m, n=n, k=k, resource_profile=policy, **options)


def _check_gemm_backend(lib, opts, *, preparing=False):
    if not preparing or opts.backend == OZAKI_BACKEND_CPU_SME_NEON:
        _check_backend(lib, "backend", opts.backend)
    if (opts.cpu_fallback_backend == OZAKI_BACKEND_CPU_SME_NEON and not opts.backend
            and os.getenv("OZAKI_BACKEND", "").lower() in ("", "auto")):
        _check_backend(lib, "cpu_fallback", opts.cpu_fallback_backend)


def _input(raw, name, order, z, trans, conj):
    flag = name.lower()
    if z:
        trans, conj = v.parse_complex_trans_conj(trans, conj, "trans_" + flag, "conj_" + flag)
    else:
        trans = v._parse_trans(trans, "trans_" + flag)
    dtype = _NATIVE_C128 if z else _NATIVE_F64
    return _prepare_input_operand(raw, trans, order, name, dtype=dtype, conj=conj)


def _prepare(ctx, B, z, order, trans_b, conj_b, options):
    _validate_context(ctx)
    order = v._parse_order(order)
    _, view, (k, n), trans, ld = _input(B, "B", order, z, trans_b, conj_b)
    name = "ozaki_metal_prepare_b_zgemm" if z else "ozaki_metal_prepare_b_dgemm"
    handle = PreparedBComplex if z else PreparedB
    opts, _ = _options(ctx, z, 1, n, k, options)
    _check_gemm_backend(ctx._lib, opts, preparing=True)
    if opts.scale_mode != OZAKI_SCALE_FAST:
        raise ValueError("prepare_b requires scale_mode=OZAKI_SCALE_FAST (0)")
    defaults = dict(s=opts.s, scale_mode=opts.scale_mode, crt_mode=opts.crt_mode,
                    backend=opts.backend, cpu_fallback=opts.cpu_fallback_backend,
                    tile_swizzle_log2=opts.tile_swizzle_log2, auto_min_flops=opts.auto_min_flops)
    if z:
        defaults.update(algo=options.get("algo", "auto"), imbalance_delta_bits=opts.imbalance_delta_bits)
    lib = ctx._lib
    prepare = _symbol(lib, name)
    destroy = _symbol(lib, handle._destroy_name)
    out = ct.c_void_p()
    with _use(ctx) as (_, ptr, _):
        rc = prepare(ptr, order, trans, k, n, _data(view) if view.size else None, ld, ct.byref(opts), ct.byref(out))
        if rc or not out.value:
            raise RuntimeError(f"{name} failed (rc={rc})")
        try:
            return handle(ctx, lib, out.value, order=order, trans_b=trans, K=k, N=n, **defaults)
        except BaseException:
            destroy(out.value)
            raise


def _prepared(ctx, A, pb, family, *, alpha=1.0, beta=0.0, C=None, trans_a=False, conj_a=False,
              return_info=False, **options):
    _validate_context(ctx)
    if not isinstance(pb, family):
        raise TypeError(f"prepared_b must be a {family.__name__} handle")
    if pb._ctx is not ctx:
        raise ValueError("prepared_b belongs to a different MetalContext")
    pb._require_open()
    z = family is PreparedBComplex
    effective = pb._options | {k: val for k, val in options.items() if val is not None}
    if z and options.get("s") is None:
        algo = v.parse_zgemm_algo(effective["algo"])
        if algo:
            counts = v.resolve_prepared_complex_s(v.parse_zgemm_algo(pb.algo), pb.s)
            effective["s"] = counts[algo - 1] or pb.s
    if not z and conj_a is not False:
        raise TypeError("conj_a is only defined for complex GEMM")
    return _gemm(A, None, ctx=ctx, z=z, alpha=alpha, beta=beta, C=C, trans_a=trans_a,
                 conj_a=conj_a, order=pb.order, return_info=return_info, options=effective, prepared=pb)


def _gemm(A, B, *, ctx, z, alpha, beta, C, trans_a, order, return_info, options,
          trans_b=False, conj_a=False, conj_b=False, prepared=None):
    _validate_context(ctx)
    report = _validate_bool(return_info, "return_info")
    scalar = validate_complex_scalar if z else _validate_real_scalar
    alpha, beta = scalar(alpha, "alpha"), scalar(beta, "beta")
    dtype = _NATIVE_C128 if z else _NATIVE_F64
    order = v.output_order(C, order, dtype)
    source_a, a, (m, k), ta, lda = _input(A, "A", order, z, trans_a, conj_a)
    if prepared is not None:
        kb, n = prepared.shape
    else:
        source_b, b, (kb, n), tb, ldb = _input(B, "B", order, z, trans_b, conj_b)
    if k != kb:
        raise ValueError(f"Incompatible gemm shapes op(A)={(m, k)}, op(B)={(kb, n)}")
    c, ldc = _prepare_output_c(C, m, n, beta, order, dtype=dtype)
    if C is not None and m and n and k and not v.is_zero(alpha):
        v.check_overlap(c, source_a, "A")
        if prepared is None:
            v.check_overlap(c, source_b, "B")
    prefix = "zgemm" if z else "dgemm"
    name = f"ozaki_metal_{prefix}_" + ("prepared_b" if prepared is not None else "blas")
    opts, info = _options(ctx, z, m, n, k, options)
    with _use(ctx, prepared) as (active, ptr, pb):
        fn = _symbol(active._lib, name)
        _check_gemm_backend(active._lib, opts)
        tail = (beta, _data(c), ldc, ct.byref(opts), ct.byref(info))
        if prepared is not None:
            rc = fn(ptr, order, ta, m, n, k, alpha, _data(a), lda, pb, *tail)
        else:
            rc = fn(ptr, order, ta, tb, m, n, k, alpha, _data(a), lda, _data(b), ldb, *tail)
        _gemm_status(active._lib, name, rc, opts)
    return (c, abi.report_gemm_info(info)) if report else c


def gemm(A, B, *, ctx=None, alpha=1.0, beta=0.0, C=None, trans_a=False, trans_b=False,
         order=None, s=16, backend="auto", return_info=False, **options):
    """Real FP64 GEMM with 16 moduli by default. Reuses the process context.

    Compute C = alpha * op(A) @ op(B) + beta * C. Native float64 C and F
    views are passed directly. Use return_info=True for the selected backend
    and profile='stages' or 'fused' to capture a bounded event timeline.
    Discard a partially written output after a native GPU error (rc == -3).
    """
    return _gemm(A, B, ctx=ctx, z=False, alpha=alpha, beta=beta, C=C, trans_a=trans_a,
                 trans_b=trans_b, order=order, return_info=return_info,
                 options=dict(options, s=s, backend=backend))


dgemm = gemm


def zgemm(A, B, *, ctx=None, alpha=1.0, beta=0.0, C=None, trans_a=False, trans_b=False,
          conj_a=False, conj_b=False, order=None, s=0, algo="auto", backend="auto",
          return_info=False, **options):
    """Complex FP64 GEMM. Metal uses Caday's Gaussian CRT (2M) with a 4M fallback.

    An explicit 'H' transpose includes conjugation. Metal defaults to 18
    moduli for 2M or 16 for 4M. The native 'sme_neon' backend chooses
    guarded Gauss 3M or split 4M. On rc == -3 discard the output.
    """
    return _gemm(A, B, ctx=ctx, z=True, alpha=alpha, beta=beta, C=C, trans_a=trans_a,
                 trans_b=trans_b, conj_a=conj_a, conj_b=conj_b, order=order,
                 return_info=return_info, options=dict(options, s=s, algo=algo, backend=backend))


def _strided_batch(a, b, c, ta, tb, order, alpha, beta):
    source_a, av, (m, k), ta, lda = _prepare_input_operand(a, ta, order, "A_batch", batched=True)
    source_b, bv, (kb, n), tb, ldb = _prepare_input_operand(b, tb, order, "B_batch", batched=True)
    if k != kb:
        raise ValueError(f"Incompatible gemm_batched shapes op(A)={(m, k)}, op(B)={(kb, n)}")
    out, ldc = _prepare_output_c(c, m, n, beta, order, batch=len(a))

    if c is not None and alpha and m and n and k:
        for source, name in ((source_a, "A_batch"), (source_b, "B_batch")):
            if source.dtype != _NATIVE_F64:
                v.check_overlap(out, source, name)

    def view(array, ld):
        return _data(array), ld, array.strides[0] // array.itemsize

    return (ta, tb, m, n, k), view(av, lda), view(bv, ldb), view(out, ldc), out


def _pointer_batch(a, b, c, ta, tb, order, alpha, beta):
    # Each pointer list has one common transform and leading dimension.
    count = len(a)
    sources_a, sources_b, outputs, copied = [], [], [], []
    dims = (OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0, 0)
    lda = ldb = ldc = 1
    for i in range(count):
        ai, av, (m, k), tra, la = _prepare_input_operand(a[i], ta, order, f"A_batch[{i}]")
        bi, bv, (kb, n), trb, lb = _prepare_input_operand(b[i], tb, order, f"B_batch[{i}]")
        if c is not None and alpha and m and n and k:
            for source, name in ((ai, "A_batch"), (bi, "B_batch")):
                if source.dtype != _NATIVE_F64:
                    copied.append((source, name))
        if k != kb:
            raise ValueError(f"Incompatible gemm_batched shapes at index {i}")
        target = c[i] if c is not None else None
        if c is not None and target is None:
            raise TypeError(f"C_batch[{i}] must be a writeable numpy.ndarray")
        cv, lc = _prepare_output_c(target, m, n, beta, order)
        layout = (tra, trb, m, n, k)
        if i and (dims, lda, ldb, ldc) != (layout, la, lb, lc):
            raise ValueError(f"Batch element {i} must have the same shape, layout and leading dimension")
        dims, lda, ldb, ldc = layout, la, lb, lc
        sources_a.append(av)
        sources_b.append(bv)
        outputs.append(cv)
    if c is not None:
        v._check_disjoint_c_views(outputs, dims[2], dims[3], ldc, order, copied)

    def pointers(views):
        # Pin the temporary arrays themselves. ctypes pointer arrays do not
        # keep the NumPy _arr references of their elements alive.
        table = (ct.POINTER(ct.c_double) * max(1, count))(*map(_data, views))
        table._owners = views
        return table

    return (dims, (pointers(sources_a), lda), (pointers(sources_b), ldb),
            (pointers(outputs), ldc), outputs if c is None else c)


def gemm_batched(A_batch, B_batch, *, ctx=None, alpha=1.0, beta=0.0, C_batch=None, trans_a=False,
                 trans_b=False, order=None, return_info=False, **options):
    """Apply real GEMM to 3-D arrays or equal-layout sequences of 2-D matrices.

    Native argument errors leave C_batch untouched. On allocation or GPU
    failure (rc == -2 or rc == -3), earlier slices may have been updated.
    Restore C_batch before retrying with beta != 0.
    """
    _validate_context(ctx)
    report = _validate_bool(return_info, "return_info")
    ta, tb = v._parse_trans(trans_a, "trans_a"), v._parse_trans(trans_b, "trans_b")
    alpha, beta = _validate_real_scalar(alpha, "alpha"), _validate_real_scalar(beta, "beta")
    arrays = (A_batch, B_batch) if C_batch is None else (A_batch, B_batch, C_batch)
    strided = all(isinstance(x, np.ndarray) for x in arrays)
    for name, value in zip(("A_batch", "B_batch", "C_batch"), arrays):
        v._validate_batch_container(value, name)
    count = bounded_int(len(A_batch), "batch_count", 0)
    if any(len(x) != count for x in arrays):
        raise ValueError("Incompatible gemm_batched batch counts")
    if not count and not strided:
        for x in (A_batch, B_batch):
            if isinstance(x, np.ndarray):
                v._as_numeric_array(x, "input batch", real=True)
                if x.dtype == _NATIVE_F64:
                    v._strides(x, "input batch")
        if isinstance(C_batch, np.ndarray):
            v._check_output(C_batch, _NATIVE_F64, "C_batch", 3)
            v._strides(C_batch, "C_batch")

    target = C_batch if strided else (C_batch[0] if count and C_batch is not None else None)
    order = v.output_order(target, order, batched=strided)
    layout = _strided_batch if strided else _pointer_batch
    dims, a, b, c, out = layout(A_batch, B_batch, C_batch, ta, tb, order, alpha, beta)
    name = "ozaki_metal_dgemm_strided_batched" if strided else "ozaki_metal_dgemm_batch"
    opts, info = _options(ctx, False, *dims[2:], dict(options, batch_count=count))
    with _use(ctx) as (active, ptr, _):
        fn = _symbol(active._lib, name)
        _check_gemm_backend(active._lib, opts)
        rc = fn(ptr, order, *dims, alpha, *a, *b, beta, *c, count, ct.byref(opts), ct.byref(info))
        _gemm_status(active._lib, name, rc, opts)
    return (out, abi.report_gemm_info(info)) if report else out


_FASTMM_ALGORITHMS = {
    "auto": abi.OZAKI_FASTMM_ALGO_AUTO,
    "winograd": abi.OZAKI_FASTMM_ALGO_WINOGRAD,
    "smirnov": abi.OZAKI_FASTMM_ALGO_SMIRNOV,
}


def _fast_input(matrix, dtype):
    rows, cols = matrix.shape
    item = dtype.itemsize
    if matrix.dtype == dtype and matrix.flags.aligned and all(s >= 0 and s % item == 0 for s in matrix.strides):
        ld = v._leading_dimensions(matrix, "input")[0]
        if ld is not None:
            return matrix, ld
    return np.require(matrix, dtype=dtype, requirements=("C", "A")), max(1, cols)


def gemm_fastmm(A, B, *, ctx=None, algo="auto", s=0, alpha=1.0, beta=0.0, C=None, return_info=False):
    """Compute a lossless finite-ring product with Winograd or Smirnov.

    Complex inputs, coefficients or output select complex 2M. With s=0
    the default is 16 moduli for real GEMM and 18 for complex GEMM.
    """
    _validate_context(ctx)
    report = _validate_bool(return_info, "return_info")
    a, b = v._as_numeric_array(A, "A"), v._as_numeric_array(B, "B")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible FastMM shapes A={a.shape}, B={b.shape}")
    m, k = a.shape
    n = b.shape[1]
    bounded_int(max(m, n, k), "matrix dimension", 0)
    if C is not None and not isinstance(C, np.ndarray):
        raise TypeError("C must be a writeable numpy.ndarray")
    complex_scalar = (complex, np.complexfloating, Complex64)
    z = (a.dtype.kind == "c" or b.dtype.kind == "c" or (C is not None and C.dtype.kind == "c")
         or isinstance(alpha, complex_scalar) or isinstance(beta, complex_scalar))
    dtype = _NATIVE_C128 if z else _NATIVE_F64
    scalar = validate_complex_scalar if z else _validate_real_scalar
    alpha, beta = scalar(alpha, "alpha"), scalar(beta, "beta")
    for name, value in (("alpha", alpha), ("beta", beta)):
        if not all(map(math.isfinite, (value.re, value.im) if z else (value,))):
            raise ValueError(f"{name} must be finite")
    s = bounded_int(s, "s", 0, abi.OZAKI_Z2M_MAX_MODULI if z else abi.OZAKI_MAX_MODULI)
    algo = v.enum(algo.strip() if isinstance(algo, str) else algo, "algo", _FASTMM_ALGORITHMS)
    order = v.output_order(C, None, dtype)
    out, ldc = _prepare_output_c(C, m, n, beta, order, dtype=dtype)
    if m and n and k and not v.is_zero(alpha):
        if C is not None:
            v.check_overlap(out, a, "A")
            v.check_overlap(out, b, "B")
        a, lda = _fast_input(a, dtype)
        b, ldb = _fast_input(b, dtype)
        ap, bp = _data(a), _data(b)
    else:
        ap, bp, lda, ldb = None, None, max(1, k), max(1, n)

    work = out
    if order != OZAKI_ROW_MAJOR:
        work = np.empty((m, n), dtype=dtype) if v.is_zero(beta) else np.array(out, order="C")
        ldc = max(1, n)
    info = abi.SmirnovInfo() if report else None
    name = "ozaki_metal_zgemm_2m_fastmm" if z else "ozaki_metal_dgemm_fastmm"
    fn = _symbol(abi.metal_lib() if ctx is None else ctx._lib, name)
    with _use(ctx) as (_, ptr, _):
        rc = fn(ptr, m, n, k, alpha, ap, lda, bp, ldb, beta, _data(work), ldc,
                s, algo, ct.byref(info) if report else None)
    if rc:
        reason = {-1: "invalid input, non-finite value, or overlap", -2: "out of memory", -3: "Metal failure"}
        raise RuntimeError(f"{name} failed (rc={rc}, {reason.get(rc, 'unexpected native status')})")
    if work is not out:
        np.copyto(out, work)
    if not report:
        return out
    data = abi.as_dict(info)
    data["algo_name"] = {value: key for key, value in _FASTMM_ALGORITHMS.items()}.get(info.algo_used, "unknown")
    return out, data


_PRECISIONS = {"auto": 0, "fp16": 1, "bf16": 2, "fp32": 3, "stage2": 4, "stage3": 5, "fp8": 6}
_Z_CPU = {name: abi.BACKEND_MAP[name] for name in ("auto", "cpu_neon", "sme_neon")}
_Z_BACKENDS = {**_Z_CPU, "metal": OZAKI_BACKEND_METAL}


def _real_options(opts, *, s=16, crt_mode=1, chol_mode="gpu_dsyrk", syrk_leaf=0):
    opts.s = bounded_int(s, "s", 1, abi.OZAKI_MAX_MODULI)
    opts.crt_mode = bounded_int(crt_mode, "crt_mode", 0, 1)
    opts.chol_mode = v.enum(chol_mode, "chol_mode", {"gpu_dsyrk": OZAKI_CHOL_GPU_DSYRK})
    opts.syrk_leaf = bounded_int(syrk_leaf, "syrk_leaf", 0)


def _complex_options(opts, *, s=0, zgemm_algo="auto", imbalance_delta_bits=12, her_leaf=0):
    opts.zgemm_algo = v.parse_zgemm_algo(zgemm_algo, "zgemm_algo")
    limit = abi.OZAKI_Z2M_MAX_MODULI if opts.zgemm_algo == abi.OZAKI_ZGEMM_ALGO_2M else abi.OZAKI_MAX_MODULI
    opts.s = bounded_int(s, "s", 0, limit)
    opts.imbalance_delta_bits = bounded_int(imbalance_delta_bits, "imbalance_delta_bits", 0)
    opts.her_leaf = bounded_int(her_leaf, "her_leaf", 0)


def _solver_options(opts, *, nb=0, scale_mode=OZAKI_SCALE_FAST, panel_backend="auto",
                    trailing_backend="auto", lookahead=True, gpu_min_trailing=None,
                    tile_swizzle_log2=0, **specific):
    z = isinstance(opts, abi.ZSolverOptions)
    if z:
        _complex_options(opts, **specific)
    else:
        _real_options(opts, **specific)
    opts.nb = bounded_int(nb, "nb", 0)
    opts.scale_mode = bounded_int(scale_mode, "scale_mode", 0, 1)
    opts.panel_backend = v.enum(panel_backend, "panel_backend", _Z_CPU if z else abi.CPU_FALLBACK_MAP,
                                allow_none=True)
    opts.trailing_backend = v.enum(trailing_backend, "trailing_backend", _Z_BACKENDS if z else abi.BACKEND_MAP,
                                   allow_none=True)
    opts.lookahead = _validate_bool(lookahead, "lookahead")
    if gpu_min_trailing is None:
        gpu_min_trailing = 256 if z else 128
    opts.gpu_min_trailing = bounded_int(gpu_min_trailing, "gpu_min_trailing", 0)
    opts.tile_swizzle_log2 = bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)


def _solver_context(lib, ctx, opts):
    _check_backend(lib, "panel_backend", opts.panel_backend, lapack=True)
    _check_backend(lib, "trailing_backend", opts.trailing_backend)
    if ctx is None:
        # Explicit CPU backends must also work on a machine with no Metal device.
        if _default_profile is None and opts.trailing_backend not in (OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL):
            return nullcontext((None, None, None))
        if not metal_is_available():
            if opts.trailing_backend == OZAKI_BACKEND_METAL:
                raise ValueError("trailing_backend='metal' requires an open MetalContext")
            return nullcontext((None, None, None))
    return _use(ctx)


def _solver_error(name, rc, sym_pos):
    if rc > 0:
        reason = (f"leading principal minor {rc} is not positive definite" if sym_pos
                  else f"matrix is singular at pivot {rc}")
        raise np.linalg.LinAlgError(f"{reason} (info={rc})")
    if rc == -2 and name.endswith("_mxp"):
        raise MemoryError(f"{name} could not allocate solver workspace")
    if rc < 0:
        raise RuntimeError(f"{name} failed (rc={rc})")


def _run_solve(fn, ptr, a, x, opts, info):
    n, nrhs = x.shape
    return fn(ptr, n, nrhs, _data(a), n, _data(x), n, ct.byref(opts), ct.byref(info))


def solve_mxp(A, b, *, ctx=None, sym_pos=False, prec="auto", target_hpl_err=0.01, return_info=False):
    """Solve A @ x = b using mixed precision and a private copy of b.

    A complex input selects complex128. Other inputs use float64.
    Choose auto, fp16, bf16, fp32, fp8, stage2 or stage3. With sym_pos=True,
    only the lower triangle of a symmetric or Hermitian positive definite A
    is used. Stage 1 has an HPL tolerance floor of 1 / N for N < 100.
    return_info=True gives (x, info) with the actual stage and precision.
    """
    _validate_context(ctx)
    _validate_bool(return_info, "return_info")
    if not isinstance(prec, str):
        raise TypeError("prec must be a precision name")
    precision = v.enum(prec, "prec", _PRECISIONS)
    target = v._validate_target_hpl_err(target_hpl_err)
    a, x, vector = v._prepare_solve_inputs(A, b, sym_pos=sym_pos)
    if a.dtype.kind == "c":
        prefix, family, opts, info = "z", "zmxp", abi.ZMxpOptions(), abi.ZMxpInfo()
    else:
        prefix, family, opts, info = "d", "mxp", abi.MxpOptions(), abi.MxpInfo()
    op = "posv" if sym_pos else "gesv"
    name = f"ozaki_metal_{prefix}{op}_mxp"
    lib = abi.metal_lib()
    fn = _symbol(lib, name)
    _symbol(lib, f"ozaki_{family}_options_init")(ct.byref(opts))
    opts.stage1_prec = precision
    opts.target_hpl_err = target
    with _use(ctx) as (active, ptr, _):
        if active.profile != "performance":
            # Permit the native workspace-budget fallback to run on CPU.
            opts.solver_opts.trailing_backend = OZAKI_BACKEND_AUTO
        rc = _run_solve(fn, ptr, a, x, opts, info)
    _solver_error(name, rc, sym_pos)
    result = x[:, 0] if vector else x
    return (result, abi.as_dict(info)) if return_info else result


def _solve(A, b, dtype, *, ctx=None, sym_pos=False, s_factor=0, s_fallback=0, max_iters=0,
           target_hpl_err=0.01, use_gpu_residual=False, return_info=False, **solver_options):
    _validate_context(ctx)
    _validate_bool(return_info, "return_info")
    target = v._validate_target_hpl_err(target_hpl_err)
    a, x, vector = v._prepare_solve_inputs(A, b, sym_pos=sym_pos, dtype=dtype)
    z = a.dtype.kind == "c"
    if z:
        prefix, init, opts, info = "z", "ozaki_zir_options_init", abi.ZIROptions(), abi.ZIRInfo()
    else:
        prefix, init, opts, info = "d", "ozaki_ir_options_init", abi.IROptions(), abi.IRInfo()
    op = "posv" if sym_pos else "gesv"
    name = f"ozaki_metal_{prefix}{op}_ir"
    lib = abi.metal_lib()
    fn = _symbol(lib, name)
    _symbol(lib, init)(ct.byref(opts))
    limit = abi.OZAKI_Z2M_MAX_MODULI if z else abi.OZAKI_MAX_MODULI
    alias = bounded_int(solver_options.pop("s", 0), "s", 0, limit)
    _solver_options(opts.solver_opts, **solver_options)
    factor = bounded_int(s_factor, "s_factor", 0, limit)
    if alias and factor and alias != factor:
        raise ValueError("s and s_factor specify different moduli counts")
    opts.s_factor = alias or factor
    opts.s_fallback = bounded_int(s_fallback, "s_fallback", 0, limit)
    if 0 < opts.s_factor < 8:
        raise ValueError(f"s_factor must be 0 or between 8 and {limit}")
    minimum = 15 if z else 14
    if 0 < opts.s_fallback < minimum:
        raise ValueError(f"s_fallback must be 0 or between {minimum} and {limit}")
    opts.max_iters = bounded_int(max_iters, "max_iters", 0, 64)
    opts.target_hpl_err = target
    opts.use_gpu_residual = _validate_bool(use_gpu_residual, "use_gpu_residual")
    with _solver_context(lib, ctx, opts.solver_opts) as (_, ptr, _):
        rc = _run_solve(fn, ptr, a, x, opts, info)
    _solver_error(name, rc, sym_pos)
    result = x[:, 0] if vector else x
    if not return_info:
        return result
    data = abi.as_dict(info, omit=("factor_profile",))
    data["factor_profile"] = abi.report_solver_profile(info.factor_profile)
    return result, data


def solve(A, b, *, ctx=None, sym_pos=False, return_info=False, **options):
    """Solve A @ x = b with iterative refinement, preserving A and b.

    A complex operand selects complex128, otherwise the result is float64.
    sym_pos=True uses only the lower triangle of a positive definite matrix.
    Set s_factor (alias s) and s_fallback for the initial and fallback moduli
    counts. return_info=True returns (x, info) including the final HPL error.
    """
    return _solve(A, b, None, ctx=ctx, sym_pos=sym_pos, return_info=return_info, **options)


def zsolve(A, b, *, ctx=None, **options):
    """Like solve, always using the complex128 solver."""
    return _solve(A, b, _NATIVE_C128, ctx=ctx, **options)


def _factor(A, ctx, sym_pos, *, complex_only=False, page_align=True, **options):
    _validate_context(ctx)
    _validate_bool(page_align, "page_align")
    a = v._square_matrix(A, allow_empty=True)
    n = a.shape[0]
    z = complex_only or a.dtype.kind == "c"
    lib = abi.metal_lib()
    if z:
        opts, profile = abi.ZSolverOptions(), abi.ZSolverProfile()
        init = "ozaki_zsolver_options_init"
        name = "ozaki_metal_zpotrf" if sym_pos else "ozaki_metal_zgetrf"
    else:
        opts, profile = abi.SolverOptions(), abi.SolverProfile()
        init = "ozaki_solver_options_init"
        name = "ozaki_metal_dpotrf" if sym_pos else "ozaki_metal_dgetrf"
        options.setdefault("nb", 256)
        options.setdefault("trailing_backend", "metal")
    fn = _symbol(lib, name)
    _symbol(lib, init)(ct.byref(opts))
    _solver_options(opts, **options)
    if z:
        work = v._prepare_matrix(a, _NATIVE_C128, sym_pos, copy=True, lapack_diagonal=sym_pos)
        ld = max(1, n)
    else:
        work, ld, _ = v.alloc_page_aligned_col_major(a, page_align=page_align)
        v.check_matrix_finite(work[:n], sym_pos, lapack_diagonal=sym_pos)
    # zgetrf takes both dimensions. Both complex routines return LAPACK info
    # through an output pointer, while the real routines return it directly.
    args = [n, n] if z and not sym_pos else [n]
    args.extend((_data(work), ld))
    if not sym_pos:
        ipiv = np.zeros(n, dtype=np.intc)
        args.append(ipiv.ctypes.data_as(ct.POINTER(ct.c_int)))
    args.append(ct.byref(opts))
    info = ct.c_int()
    if z:
        args.append(ct.byref(info))
    with _solver_context(lib, ctx, opts) as (_, ptr, _):
        rc = fn(ptr, *args, ct.byref(profile))
    if rc < 0:
        raise RuntimeError(f"{name} failed (rc={rc})")
    factor = work if ld == n or not n else work[:n].copy(order="F")
    result = {"L": factor} if sym_pos else {"lu": factor, "ipiv": ipiv}
    result.update(info=rc or info.value, profile=abi.report_solver_profile(profile))
    return result


def lu_factor(A, *, ctx=None, **options):
    """Factor P @ A = L @ U. Return a dict with lu, zero-based ipiv, info and profile.

    Pass the result to lu_solve to reuse these factors for other right-hand sides.
    The pivots are sequential row swaps. A positive info identifies a zero pivot.
    Real LU defaults to nb=256 and trailing_backend="metal". Specify nb=0
    and trailing_backend="auto" for adaptive selection.
    """
    return _factor(A, ctx, False, **options)


def cholesky(A, *, ctx=None, **options):
    """Factor a symmetric or Hermitian matrix. Return L, LAPACK info and profile.

    Only the lower triangle holds the factor. Pass the result to cholesky_solve
    for additional right-hand sides. Real Cholesky defaults to nb=256 and
    trailing_backend="metal". Use nb=0 and trailing_backend="auto" for adaptive
    selection. A positive info identifies the first nonpositive or NaN pivot.
    """
    return _factor(A, ctx, True, **options)


def zlu_factor(A, *, ctx=None, **options):
    """Like lu_factor, always using the complex128 solver."""
    return _factor(A, ctx, False, complex_only=True, **options)


def zcholesky(A, *, ctx=None, **options):
    """Like cholesky, always using the complex128 solver."""
    return _factor(A, ctx, True, complex_only=True, **options)


def _backsolve(factor, b, sym_pos):
    backend = OZAKI_BACKEND_AUTO
    if isinstance(factor, dict):
        _solver_error("factorization", factor["info"], sym_pos)
        backend = factor.get("profile", {}).get("actual_panel_backend", OZAKI_BACKEND_AUTO)
        factor = factor["L"] if sym_pos else (factor["lu"], factor["ipiv"])
    matrix = factor if sym_pos else factor[0]
    a, x, vector = v._prepare_solve_inputs(matrix, b, sym_pos=sym_pos, allow_empty=True)
    n, nrhs = x.shape
    ld = max(1, n)
    args = [n, nrhs, _data(a), ld]
    if not sym_pos:
        ipiv = v._validate_ipiv(factor[1], n).astype(np.intc, copy=False)
        args.append(ipiv.ctypes.data_as(ct.POINTER(ct.c_int)))
    args.extend((_data(x), ld))
    op = "potrs" if sym_pos else "getrs"
    if a.dtype.kind == "c":
        name = f"ozaki_metal_z{op}"
    else:
        name = f"ozaki_d{op}"
        backend = v.enum(backend, "panel_backend", abi.CPU_FALLBACK_MAP)
        if backend != OZAKI_BACKEND_AUTO:
            name += "_with_backend"
            args.append(backend)
    rc = _symbol(abi.metal_lib(), name)(*args)
    _solver_error(name, rc, sym_pos)
    return x[:, 0] if vector else x


def lu_solve(factor, b):
    """Solve with the result of lu_factor or a (lu, ipiv) pair."""
    if not isinstance(factor, dict) and not (isinstance(factor, tuple) and len(factor) == 2):
        raise TypeError("factor must be a lu_factor result or (lu, ipiv) pair")
    return _backsolve(factor, b, False)


def cholesky_solve(factor, b):
    """Solve with the result of cholesky or a lower triangular factor."""
    return _backsolve(factor, b, True)
