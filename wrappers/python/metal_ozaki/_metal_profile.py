"""ctypes layout and marshalling for the Metal Phase 3 profiling API."""

import ctypes as ct
from operator import index
import os

import numpy as np

from ._lib import OZAKI_MAX_MODULI, OzakiTrace, _resolve_resource_profile

OZAKI_BACKEND_AUTO = 0
OZAKI_BACKEND_METAL = 1
OZAKI_BACKEND_CPU_NEON = 2
OZAKI_BACKEND_ACCELERATE = 3
OZAKI_BACKEND_OPENBLAS = 4
OZAKI_BACKEND_CPU_SME_NEON = 6

OZAKI_PRECISION_NONE = 0
OZAKI_PRECISION_EMULATED_INT8 = 1
OZAKI_PRECISION_NATIVE_FP64 = 2

BACKEND_MAP = {
    "auto": OZAKI_BACKEND_AUTO,
    "metal": OZAKI_BACKEND_METAL,
    "cpu_neon": OZAKI_BACKEND_CPU_NEON,
    "accelerate": OZAKI_BACKEND_ACCELERATE,
    "openblas": OZAKI_BACKEND_OPENBLAS,
    "sme_neon": OZAKI_BACKEND_CPU_SME_NEON,
}
CPU_FALLBACK_MAP = {
    "auto": OZAKI_BACKEND_AUTO,
    "cpu_neon": OZAKI_BACKEND_CPU_NEON,
    "accelerate": OZAKI_BACKEND_ACCELERATE,
    "openblas": OZAKI_BACKEND_OPENBLAS,
    "sme_neon": OZAKI_BACKEND_CPU_SME_NEON,
}
BACKEND_NAMES = {value: name for name, value in BACKEND_MAP.items()}
PRECISION_NAMES = {
    OZAKI_PRECISION_NONE: "none",
    OZAKI_PRECISION_EMULATED_INT8: "emulated_int8",
    OZAKI_PRECISION_NATIVE_FP64: "native_fp64",
}

_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_MAX_TIMELINE_EVENT_CAPACITY = 65536
_MIN_FULL_MATRIX_TIMELINE_CAPACITY = 256
_PROFILE_3D_BLOCK_THRESHOLD = {
    "performance": 8192,
    "balanced": 4096,
    "background": 2048,
}


def _parse_large_block_dim_env(env_name: str) -> int:
    raw = os.environ.get(env_name, "")
    if not raw or not (raw.isascii() and raw.isdigit()):
        return 0
    try:
        val = int(raw)
    except ValueError:
        return 0
    if val < 64 or val > 16384 or (val % 64) != 0:
        return 0
    return val


def _parse_positive_int_env(env_name: str) -> int:
    raw = os.environ.get(env_name, "").strip()
    if not raw or not (raw.isascii() and raw.isdigit()):
        return 0
    try:
        val = int(raw)
    except ValueError:
        return 0
    return val if 0 < val <= _INT64_MAX else 0


def estimate_timeline_capacity(
    m: int,
    n: int = 0,
    k: int = 0,
    *,
    panel_rows: int = 0,
    batch_count: int = 1,
    block_env: str = "OZAKI_METAL_LARGE_BLOCK_DIM",
    panel_env: str | None = None,
    resource_profile: str | None = None,
) -> int:
    """Compute a generous bounded pre-call timeline event capacity."""
    eff_batch = max(1, batch_count)
    if panel_rows > 0:
        n_panels = max(1, (m + panel_rows - 1) // panel_rows)
        return min(32 * (n_panels + 1) * eff_batch, _MAX_TIMELINE_EVENT_CAPACITY)

    per_call = _MIN_FULL_MATRIX_TIMELINE_CAPACITY

    env_panel = _parse_positive_int_env(panel_env) if panel_env else 0
    if env_panel > 0 and m > 0:
        n_panels = max(1, (m + env_panel - 1) // env_panel)
        per_call = max(per_call, 32 * (n_panels + 1))
    elif m > 1024:
        auto_panels = max(1, (m + 1023) // 1024)
        per_call = max(per_call, 32 * (auto_panels + 1))

    env_block = _parse_large_block_dim_env(block_env)
    resolved_profile = _resolve_resource_profile(resource_profile)
    profile_threshold = _PROFILE_3D_BLOCK_THRESHOLD[resolved_profile]
    block_dim = 0
    if env_block > 0 and (m > env_block or n > env_block or k > env_block):
        block_dim = env_block
    elif env_block == 0 and (
        m > profile_threshold or n > profile_threshold or k > profile_threshold
    ):
        block_dim = 1024

    if block_dim > 0:
        tm = max(1, (m + block_dim - 1) // block_dim) if m > 0 else 1
        tn = max(1, (n + block_dim - 1) // block_dim) if n > 0 else 1
        tk = max(1, (k + block_dim - 1) // block_dim) if k > 0 else 1
        tiles = tm * tn * tk
        per_call = max(per_call, 2 * tiles + 64)

    return min(per_call * eff_batch, _MAX_TIMELINE_EVENT_CAPACITY)


class Options(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in
                ("schedule", "panel_rows", "scale_backend", "encode_backend",
                 "k_block_size", "collect_timeline")]


class Event(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in
                ("stage", "source", "panel", "slot", "row_begin", "rows", "rows_pad")] + [
                    ("start_ms", ct.c_double), ("end_ms", ct.c_double)]


class Points(ct.Structure):
    _fields_ = [("count", ct.c_size_t)] + [
        (name, ct.POINTER(ct.c_int32)) for name in ("row_indices", "col_indices", "mu", "nu")
    ] + [("remainders", ct.POINTER(ct.c_uint8))]


class Profile(ct.Structure):
    _fields_ = [
        ("events", ct.POINTER(Event)), ("event_capacity", ct.c_size_t), ("event_count", ct.c_size_t),
    ] + [(name, ct.c_double) for name in ("native_total_ms", "gemm_gpu_ms", "gemm_wall_ms")] + [
        (name, ct.c_int) for name in (
            "gpu_timestamps_available", "gpu_timeline_comparable", "stage_counters_available",
            "effective_k_block", "k_block_count", "actual_scale_backend", "actual_encode_backend",
            "actual_crt_backend", "actual_crt_mode", "panel_rows", "panel_count", "slot_count",
            "tile_m", "tile_n", "tile_simdgroups")
    ] + [(name, ct.c_uint64) for name in
         ("workspace_bytes", "workspace_reserved_bytes", "b_read_bytes_estimate")] + [
             ("fast_host_vectors", ct.c_uint32), ("gemm_gpu_sum_ms", ct.c_double)]


STAGES = ("validate", "allocate", "input_copy", "scale", "encode_a", "encode_b", "gemm_raw",
          "gemm_mod_u8", "crt", "output", "gpu_panel", "submit", "wait", "gemm_mod_i32")
SOURCES = ("cpu_wall", "gpu_command_buffer", "command_buffer_wall")


def bind(lib):
    p = ct.POINTER
    i8, u8, u16, f64 = p(ct.c_int8), p(ct.c_uint8), p(ct.c_uint16), p(ct.c_double)
    dims = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
    lib.ozaki_metal_dgemm_profile.argtypes = [
        *dims, f64, f64, f64, ct.c_int, ct.c_int, ct.c_int,
        p(Options), p(OzakiTrace), p(Points), p(Profile)]
    lib.ozaki_metal_dgemm_profile.restype = ct.c_int
    lib.ozaki_metal_int8_gemm_profile.argtypes = [
        *dims, ct.c_int, i8, i8, u16, ct.c_int, p(Options), u8, p(Profile)]
    lib.ozaki_metal_int8_gemm_profile.restype = ct.c_int
    lib.ozaki_metal_device_memory_limits.argtypes = [ct.c_void_p, p(ct.c_uint64), p(ct.c_uint64)]
    lib.ozaki_metal_device_memory_limits.restype = None


def bounded_int(value, name, lo, hi=2**31-1):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return value


def _contains_bool(obj) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def setup(m, panel_rows, slots, scale, encode, k_block, mode):
    rows = bounded_int(panel_rows, "panel_rows", 0)
    slots = bounded_int(slots, "slots", 1, 2)
    if rows == 0 and slots != 1:
        raise ValueError("Use a positive panel_rows with two slots")
    backends = {"cpu": 0, "gpu": 1}
    if scale not in backends or encode not in backends:
        raise ValueError("Unknown scaling, encoding, or timeline mode")
    if isinstance(mode, bool):
        timeline_mode = 1 if mode else 0
    elif mode == "stages":
        timeline_mode = 1
    elif mode == "fused":
        timeline_mode = 2
    else:
        raise ValueError("Unknown scaling, encoding, or timeline mode")
    opts = Options(0 if rows == 0 else slots, rows, backends[scale], backends[encode],
                   bounded_int(k_block, "k_block_size", 0), timeline_mode)
    result = Profile()
    if opts.collect_timeline:
        n_panels = (m + rows - 1) // rows if rows else 1
        # One event per stage/submit/wait, with separate call-wide setup and drain.
        cap = min(32 * (n_panels + 1), _MAX_TIMELINE_EVENT_CAPACITY)
        result.event_capacity = cap
        result.events = (Event * cap)()
    return opts, result


def sample_buffers(points, m, n, s):
    if points is None:
        return None, {}
    if _contains_bool(points):
        raise ValueError("points must be an integer array of (row, col) pairs")
    coords = np.asarray(points)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in "iu":
        raise ValueError("points must be an integer array of (row, col) pairs")
    if np.any(coords < 0) or np.any(coords[:, 0] >= m) or np.any(coords[:, 1] >= n):
        raise ValueError("sample coordinate outside output matrix")
    rows, cols = (np.ascontiguousarray(axis, dtype=np.int32) for axis in coords.T)
    count = len(coords)
    values = {"mu": np.empty(count, dtype=np.int32), "nu": np.empty(count, dtype=np.int32),
              "remainders": np.empty((count, s), dtype=np.uint8)}
    ptr = ct.POINTER(ct.c_int32)
    native = Points(count, rows.ctypes.data_as(ptr), cols.ctypes.data_as(ptr),
                    values["mu"].ctypes.data_as(ptr), values["nu"].ctypes.data_as(ptr),
                    values["remainders"].ctypes.data_as(ct.POINTER(ct.c_uint8)))
    # Keep NumPy's backing storage alive until the synchronous C call returns.
    native._coordinates = (rows, cols)
    return native, values


def report(result):
    data = {name: getattr(result, name) for name, _ in Profile._fields_[3:]}
    total_events = int(result.event_count)
    capacity = int(result.event_capacity)
    captured = min(total_events, capacity) if bool(result.events) else 0
    events = []
    for event in result.events[:captured] if captured else ():
        row = {name: getattr(event, name) for name, _ in Event._fields_[2:]}
        stage_name = (
            STAGES[event.stage] if 0 <= event.stage < len(STAGES) else f"unknown({event.stage})"
        )
        source_name = (
            SOURCES[event.source] if 0 <= event.source < len(SOURCES) else f"unknown({event.source})"
        )
        row.update(stage=stage_name, source=source_name)
        events.append(row)
    data["events"] = events
    data["events_total"] = total_events
    data["events_capacity"] = capacity
    data["events_truncated"] = total_events > captured
    return data


class GemmOptions(ct.Structure):
    _fields_ = [
        ("s", ct.c_int),
        ("scale_mode", ct.c_int),
        ("crt_mode", ct.c_int),
        ("backend", ct.c_int),
        ("cpu_fallback_backend", ct.c_int),
        ("schedule", ct.c_int),
        ("panel_rows", ct.c_int),
        ("scale_backend", ct.c_int),
        ("encode_backend", ct.c_int),
        ("k_block_size", ct.c_int),
        ("tile_swizzle_log2", ct.c_int),
        ("collect_timeline", ct.c_int),
        ("auto_min_flops", ct.c_uint64),
    ]


class GemmInfo(ct.Structure):
    _fields_ = [
        ("profile", Profile),
        ("actual_backend", ct.c_int),
        ("precision_semantics", ct.c_int),
        ("actual_s", ct.c_int),
        ("fell_back_nonfinite", ct.c_int),
        ("packed_a", ct.c_int),
        ("packed_b", ct.c_int),
        ("packed_c", ct.c_int),
        ("pad0", ct.c_int),
    ]


def bind_phase4(lib):
    p = ct.POINTER
    f64 = p(ct.c_double)
    f64_pp = p(f64)
    opts_p = p(GemmOptions)
    info_p = p(GemmInfo)

    if hasattr(lib, "ozaki_metal_gemm_options_init"):
        lib.ozaki_metal_gemm_options_init.argtypes = [opts_p]
        lib.ozaki_metal_gemm_options_init.restype = None

    if hasattr(lib, "ozaki_metal_dgemm_blas"):
        lib.ozaki_metal_dgemm_blas.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            ct.c_double, f64, ct.c_int,
            f64, ct.c_int,
            ct.c_double, f64, ct.c_int,
            opts_p, info_p,
        ]
        lib.ozaki_metal_dgemm_blas.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_dgemm_strided_batched"):
        lib.ozaki_metal_dgemm_strided_batched.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            ct.c_double, f64, ct.c_int, ct.c_int64,
            f64, ct.c_int, ct.c_int64,
            ct.c_double, f64, ct.c_int, ct.c_int64,
            ct.c_int, opts_p, info_p,
        ]
        lib.ozaki_metal_dgemm_strided_batched.restype = ct.c_int

    if hasattr(lib, "ozaki_metal_dgemm_batch"):
        lib.ozaki_metal_dgemm_batch.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int,
            ct.c_double, f64_pp, ct.c_int,
            f64_pp, ct.c_int,
            ct.c_double, f64_pp, ct.c_int,
            ct.c_int, opts_p, info_p,
        ]
        lib.ozaki_metal_dgemm_batch.restype = ct.c_int


def parse_backend(value, name="backend"):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a backend name or int enum, not bool")
    if isinstance(value, str):
        key = value.lower()
        if key in BACKEND_MAP:
            return BACKEND_MAP[key]
        raise ValueError(
            f"Unknown {name} {value!r}; expected one of {tuple(BACKEND_MAP)}"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in BACKEND_NAMES:
            return iv
        raise ValueError(
            f"Unknown {name} enum {iv}; expected one of {tuple(BACKEND_NAMES)}"
        )
    raise TypeError(f"{name} must be str or int enum, got {type(value).__name__}")


def parse_cpu_fallback(value, name="cpu_fallback"):
    if value is None:
        return OZAKI_BACKEND_AUTO
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a CPU fallback backend name, int enum, or None, not bool")
    if isinstance(value, str):
        key = value.lower()
        if key in CPU_FALLBACK_MAP:
            return CPU_FALLBACK_MAP[key]
        raise ValueError(
            f"Unknown {name} {value!r}; expected one of {tuple(CPU_FALLBACK_MAP)}"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in CPU_FALLBACK_MAP.values():
            return iv
        raise ValueError(
            f"Invalid {name} enum {iv}; expected one of {tuple(CPU_FALLBACK_MAP.values())}"
        )
    raise TypeError(f"{name} must be str, int enum, or None, got {type(value).__name__}")


def _parse_stage_backend(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, str):
        raise TypeError(f"{name} must be 'cpu' or 'gpu', got {type(value).__name__}")
    backends = {"cpu": 0, "gpu": 1}
    if value not in backends:
        raise ValueError(f"Unknown {name} {value!r}; expected 'cpu' or 'gpu'")
    return backends[value]


def _parse_timeline_mode(mode):
    if isinstance(mode, (bool, np.bool_)):
        return 1 if bool(mode) else 0
    if isinstance(mode, str):
        if mode == "stages":
            return 1
        if mode == "fused":
            return 2
        raise ValueError(f"Unknown profile timeline mode {mode!r}; expected False, True, 'stages', or 'fused'")
    raise TypeError(f"profile must be bool or str ('stages', 'fused'), got {type(mode).__name__}")


def setup_gemm_options(
    m,
    *,
    n=0,
    k=0,
    s=16,
    scale_mode=0,
    crt_mode=1,
    backend="auto",
    cpu_fallback="auto",
    panel_rows=0,
    slots=1,
    scale_backend="gpu",
    encode_backend="gpu",
    k_block_size=0,
    tile_swizzle_log2=0,
    auto_min_flops=0,
    profile=False,
    batch_count=1,
    resource_profile=None,
):
    m_i = bounded_int(m, "m", 0)
    n_i = bounded_int(n, "n", 0)
    k_i = bounded_int(k, "k", 0)
    batch_i = bounded_int(batch_count, "batch_count", 0)
    s_i = bounded_int(s, "s", 1, OZAKI_MAX_MODULI)
    scale_i = bounded_int(scale_mode, "scale_mode", 0, 1)
    crt_i = bounded_int(crt_mode, "crt_mode", 0, 4)
    backend_i = parse_backend(backend, "backend")
    fallback_i = parse_cpu_fallback(cpu_fallback, "cpu_fallback")
    rows = bounded_int(panel_rows, "panel_rows", 0)
    slot_count = bounded_int(slots, "slots", 1, 2)
    if rows == 0 and slot_count != 1:
        raise ValueError("Use a positive panel_rows with two slots")
    scale_be = _parse_stage_backend(scale_backend, "scale_backend")
    encode_be = _parse_stage_backend(encode_backend, "encode_backend")
    kb = bounded_int(k_block_size, "k_block_size", 0)
    swizzle = bounded_int(tile_swizzle_log2, "tile_swizzle_log2", 0, 4)
    min_flops = bounded_int(auto_min_flops, "auto_min_flops", 0, _UINT64_MAX)
    timeline = _parse_timeline_mode(profile)

    opts = GemmOptions(
        s_i,
        scale_i,
        crt_i,
        backend_i,
        fallback_i,
        0 if rows == 0 else slot_count,
        rows,
        scale_be,
        encode_be,
        kb,
        swizzle,
        timeline,
        min_flops,
    )
    info = GemmInfo()
    if opts.collect_timeline:
        cap = estimate_timeline_capacity(
            m_i,
            n_i,
            k_i,
            panel_rows=rows,
            batch_count=batch_i,
            block_env="OZAKI_METAL_LARGE_BLOCK_DIM",
            resource_profile=resource_profile,
        )
        events_buf = (Event * cap)()
        info.profile.event_capacity = cap
        info.profile.events = events_buf
        # Anchor backing storage directly on GemmInfo so ephemeral Profile wrappers cannot GC it.
        info._events_buf = events_buf
    return opts, info


def report_gemm_info(info):
    prof = report(info.profile)
    actual_backend = int(info.actual_backend)
    precision_semantics = int(info.precision_semantics)
    return {
        "actual_backend": actual_backend,
        "backend_name": BACKEND_NAMES.get(actual_backend, f"unknown({actual_backend})"),
        "precision_semantics": precision_semantics,
        "precision_name": PRECISION_NAMES.get(precision_semantics, f"unknown({precision_semantics})"),
        "actual_s": int(info.actual_s),
        "fell_back_nonfinite": bool(info.fell_back_nonfinite),
        "packed_a": bool(info.packed_a),
        "packed_b": bool(info.packed_b),
        "packed_c": bool(info.packed_c),
        "profile": prof,
    }
