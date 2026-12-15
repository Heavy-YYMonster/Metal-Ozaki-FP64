"""Native ABI, lazy library loading and wheel resource discovery."""

from __future__ import annotations

import ctypes as ct
import importlib.util
import os
from pathlib import Path
import threading

_HOMEBREW_OPENBLAS_CANDIDATES = (
    "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
    "/usr/local/opt/openblas/lib/libopenblas.dylib",
)

_RESOURCE_PROFILES = ("performance", "balanced", "background")
_DEFAULT_RESOURCE_PROFILE = "balanced"


def _resolve_resource_profile(profile: str | None = None) -> str:
    if profile is None:
        inherited = os.environ.get("OZAKI_RESOURCE_PROFILE", _DEFAULT_RESOURCE_PROFILE)
        return inherited if inherited in _RESOURCE_PROFILES else _DEFAULT_RESOURCE_PROFILE
    if not isinstance(profile, str):
        raise TypeError("profile must be a string or None")
    if profile not in _RESOURCE_PROFILES:
        raise ValueError("profile must be 'performance', 'balanced', or 'background'")
    return profile


OPENBLAS_INSTALL_HINT = (
    "Install LP64 OpenBLAS via `brew install openblas` or "
    "`uv pip install scipy-openblas32` (or `pip install scipy-openblas32`), "
    "or set `OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib`."
)

OZAKI_MAX_MODULI = 24

OZAKI_SCALE_FAST = 0
OZAKI_SCALE_ACCU = 1

OZAKI_CRT_EXACT_INT = 0
OZAKI_CRT_LIMB16 = 1

OZAKI_ROW_MAJOR = 101
OZAKI_COL_MAJOR = 102

OZAKI_NO_TRANS = 111
OZAKI_TRANS = 112
OZAKI_CONJ_TRANS = 113
OZAKI_Z2M_MAX_MODULI = 22

OZAKI_ZGEMM_ALGO_AUTO = 0
OZAKI_ZGEMM_ALGO_2M = 1
OZAKI_ZGEMM_ALGO_4M = 2

ZGEMM_ALGO_MAP = {
    "auto": OZAKI_ZGEMM_ALGO_AUTO,
    "2m": OZAKI_ZGEMM_ALGO_2M,
    "4m": OZAKI_ZGEMM_ALGO_4M,
}
ACTUAL_ZGEMM_ALGO_NAMES = {
    0: "native_cpu",
    OZAKI_ZGEMM_ALGO_2M: "2m",
    OZAKI_ZGEMM_ALGO_4M: "4m",
}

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
CPU_FALLBACK_MAP = {k: v for k, v in BACKEND_MAP.items() if k != "metal"}
BACKEND_NAMES = {value: name for name, value in BACKEND_MAP.items()}
PRECISION_NAMES = {
    OZAKI_PRECISION_NONE: "none",
    OZAKI_PRECISION_EMULATED_INT8: "emulated_int8",
    OZAKI_PRECISION_NATIVE_FP64: "native_fp64",
}

OZAKI_METAL_TILE_AUTO = 0
OZAKI_METAL_TILE_32x32_1SG = 1
OZAKI_METAL_TILE_128x64_4SG = 2
OZAKI_CHOL_GPU_DSYRK = 2
OZAKI_FASTMM_ALGO_AUTO = 0
OZAKI_FASTMM_ALGO_WINOGRAD = 1
OZAKI_FASTMM_ALGO_SMIRNOV = 2


def _fields(kind, names):
    return [(name, kind) for name in names.split()]


class Complex64(ct.Structure):
    _fields_ = [("re", ct.c_double), ("im", ct.c_double)]


class Event(ct.Structure):
    _fields_ = (
        _fields(ct.c_int, "stage source panel slot row_begin rows rows_pad")
        + _fields(ct.c_double, "start_ms end_ms")
    )


class Profile(ct.Structure):
    _fields_ = (
        [("events", ct.POINTER(Event)), ("event_capacity", ct.c_size_t), ("event_count", ct.c_size_t)]
        + _fields(ct.c_double, "native_total_ms gemm_gpu_ms gemm_wall_ms")
        + _fields(ct.c_int,
                  "gpu_timestamps_available gpu_timeline_comparable stage_counters_available "
                  "effective_k_block k_block_count actual_scale_backend actual_encode_backend "
                  "actual_crt_backend actual_crt_mode panel_rows panel_count slot_count "
                  "tile_m tile_n tile_simdgroups")
        + _fields(ct.c_uint64, "workspace_bytes workspace_reserved_bytes b_read_bytes_estimate")
        + [("fast_host_vectors", ct.c_uint32), ("gemm_gpu_sum_ms", ct.c_double)]
    )


class GemmOptions(ct.Structure):
    _fields_ = _fields(ct.c_int,
                       "s scale_mode crt_mode backend cpu_fallback_backend schedule panel_rows "
                       "scale_backend encode_backend k_block_size tile_swizzle_log2 collect_timeline"
                       ) + [("auto_min_flops", ct.c_uint64)]


class ZgemmOptions(ct.Structure):
    _fields_ = _fields(ct.c_int,
                       "s scale_mode crt_mode backend cpu_fallback_backend zgemm_algo "
                       "imbalance_delta_bits tile_swizzle_log2 collect_timeline pad0"
                       ) + [("auto_min_flops", ct.c_uint64)]


class GemmInfo(ct.Structure):
    _fields_ = [("profile", Profile)] + _fields(
        ct.c_int, "actual_backend precision_semantics actual_s fell_back_nonfinite packed_a packed_b packed_c pad0"
    )


class ZgemmInfo(ct.Structure):
    _fields_ = [("profile", Profile)] + _fields(
        ct.c_int, "actual_backend precision_semantics actual_s actual_zgemm_algo fell_back_nonfinite "
                  "fell_back_imbalance packed_a packed_b packed_c pad0"
    )


class SmirnovInfo(ct.Structure):
    _fields_ = (
        _fields(ct.c_double, "total_ms encode_ms uv_ms gemm_ms accum_ms crt_ms")
        + _fields(ct.c_uint64, "peak_scratch_bytes total_workspace_bytes")
        + _fields(ct.c_int, "tensor_rank odd_slices_used standard_slices_used group_batch_slices "
                            "algo_used winograd_slices_used")
    )


class SolverOptions(ct.Structure):
    _fields_ = _fields(ct.c_int, "nb s scale_mode crt_mode panel_backend trailing_backend lookahead "
                                 "chol_mode syrk_leaf gpu_min_trailing tile_swizzle_log2")


class ZSolverOptions(ct.Structure):
    _fields_ = _fields(ct.c_int, "nb s scale_mode zgemm_algo imbalance_delta_bits panel_backend "
                                 "trailing_backend lookahead her_leaf gpu_min_trailing tile_swizzle_log2 pad0")


class SolverProfile(ct.Structure):
    _fields_ = (
        _fields(ct.c_double, "total_ms cpu_panel_ms cpu_swap_ms cpu_trsm_ms gpu_trailing_ms "
                             "cpu_diag_syrk_ms lookahead_overlap_ms")
        + _fields(ct.c_int, "trailing_gpu_calls trailing_cpu_calls effective_nb actual_panel_backend "
                            "actual_trailing_backend nocopy_active")
    )


class ZSolverProfile(ct.Structure):
    _fields_ = (
        _fields(ct.c_double, "total_ms cpu_panel_ms cpu_swap_ms cpu_trsm_ms gpu_trailing_ms "
                             "cpu_diag_herk_ms lookahead_overlap_ms")
        + _fields(ct.c_int, "trailing_gpu_calls trailing_cpu_calls effective_nb actual_s actual_panel_backend "
                            "actual_trailing_backend fell_back_4m_calls pad0")
    )


_IR_OPTIONS = _fields(ct.c_int, "s_factor s_fallback max_iters") + [
    ("target_hpl_err", ct.c_double), ("use_gpu_residual", ct.c_int),
]
_IR_INFO = (
    _fields(ct.c_double, "total_ms factor_ms solve_ms refine_ms fallback_ms final_hpl_err")
    + _fields(ct.c_int, "iterations used_s_factor fell_back_full_s")
)


class IROptions(ct.Structure):
    _fields_ = [("solver_opts", SolverOptions)] + _IR_OPTIONS


class ZIROptions(ct.Structure):
    _fields_ = [("solver_opts", ZSolverOptions)] + _IR_OPTIONS


class IRInfo(ct.Structure):
    _fields_ = _IR_INFO + [("factor_profile", SolverProfile)]


class ZIRInfo(ct.Structure):
    _fields_ = _IR_INFO + [("factor_profile", ZSolverProfile)]


_MXP_OPTIONS = _fields(ct.c_int, "stage1_prec stage2_s stage3_s max_krylov_iters nb disable_stage1") + [
    ("target_hpl_err", ct.c_double), ("disable_stage2", ct.c_int),
]
_MXP_INFO = (
    _fields(ct.c_double, "total_ms stage1_factor_ms stage1_krylov_ms stage2_ms stage3_ms final_hpl_err "
                         "gpu_trailing_ms cpu_panel_ms cpu_trsm_ms cpu_swap_ms lookahead_overlap_ms")
    + _fields(ct.c_int, "krylov_iters stage_used stage1_prec_used escalated_1_to_2 escalated_2_to_3 escalate_reason")
)


class MxpOptions(ct.Structure):
    _fields_ = _MXP_OPTIONS + [("solver_opts", SolverOptions)]


class ZMxpOptions(ct.Structure):
    _fields_ = _MXP_OPTIONS + [("zgemm_mode", ct.c_int), ("solver_opts", ZSolverOptions)]


class MxpInfo(ct.Structure):
    _fields_ = _MXP_INFO


class ZMxpInfo(ct.Structure):
    _fields_ = _MXP_INFO + _fields(ct.c_int, "gpu_3m_calls gpu_4m_calls")


for _struct, _size in (
    (Complex64, 16), (Event, 48), (Profile, 152),
    (GemmOptions, 56), (GemmInfo, 184), (ZgemmOptions, 48), (ZgemmInfo, 192),
    (SmirnovInfo, 88), (SolverOptions, 44), (SolverProfile, 80),
    (ZSolverOptions, 48), (ZSolverProfile, 88), (IROptions, 72), (IRInfo, 144),
    (ZIROptions, 80), (ZIRInfo, 152), (MxpOptions, 80), (MxpInfo, 112),
    (ZMxpOptions, 88), (ZMxpInfo, 120),
):
    if ct.sizeof(_struct) != _size:
        raise RuntimeError(f"{_struct.__name__} ABI size mismatch, expected {_size}, got {ct.sizeof(_struct)}")


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "pyproject.toml").exists():
            return p
    return here.parents[3] if len(here.parents) > 3 else here.parent


def _native_dir() -> Path:
    return Path(__file__).resolve().parent / "_native"


def _has_native_dylib(directory: Path) -> bool:
    return (
        (directory / "libmetal_ozaki_core.dylib").is_file()
        or (directory / "libmetal_ozaki.dylib").is_file()
    )


def _build_dir() -> Path:
    override = os.environ.get("OZAKI_BUILD_DIR")
    if override:
        return Path(override).resolve()
    repo_root = _find_repo_root()
    repo_build = repo_root / "build"
    native = _native_dir()
    is_in_repo_src = Path(__file__).resolve().is_relative_to(repo_root / "wrappers")
    if is_in_repo_src:
        if _has_native_dylib(repo_build):
            return repo_build
        if _has_native_dylib(native):
            return native
        return repo_build
    if _has_native_dylib(native):
        return native
    if _has_native_dylib(repo_build):
        return repo_build
    return native if native.is_dir() else repo_build


def _is_valid_shader_dir(candidate: Path) -> bool:
    return (
        (candidate / "ozaki_gemm_mpp.metal").is_file()
        and (candidate.parent / "ozaki_metal_shared.h").is_file()
    )


def _find_shader_dir(build_dir: Path | None = None) -> Path | None:
    """Locate the directory containing Metal shaders and sibling ozaki_metal_shared.h."""
    candidates: list[Path] = []
    env_shader = os.environ.get("OZAKI_SHADER_DIR")
    if env_shader:
        candidates.append(Path(env_shader).resolve())
    bdir = build_dir.resolve() if build_dir is not None else _build_dir()
    candidates.append(bdir / "shaders")
    candidates.append(bdir.parent / "csrc" / "metal" / "shaders")
    candidates.append(_native_dir() / "shaders")
    candidates.append(_find_repo_root() / "csrc" / "metal" / "shaders")

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if _is_valid_shader_dir(cand):
            return cand
    return None


def _ensure_shader_dir_env(build_dir: Path | None = None) -> Path | None:
    """Populate OZAKI_SHADER_DIR when unset so wheel-bundled shaders resolve from any CWD."""
    existing = os.environ.get("OZAKI_SHADER_DIR")
    if existing:
        return Path(existing).resolve()
    found = _find_shader_dir(build_dir)
    if found is not None:
        os.environ["OZAKI_SHADER_DIR"] = str(found)
    return found


def _is_ilp64_openblas_path(path: str) -> bool:
    for candidate in (path, os.path.realpath(path)):
        base = os.path.basename(candidate).lower()
        if "openblas64" in base or "ilp64" in base:
            return True
    return False


def _discover_scipy_openblas_dylib() -> str | None:
    """Find the bundled LP64 dylib without importing scipy_openblas32."""
    try:
        spec = importlib.util.find_spec("scipy_openblas32")
        if spec is None:
            return None
        for location in spec.submodule_search_locations or ():
            package_dir = Path(location)
            for directory in (package_dir / "lib", package_dir):
                for candidate in sorted(directory.glob("libscipy_openblas*.dylib")):
                    if candidate.is_file() and not _is_ilp64_openblas_path(str(candidate)):
                        return str(candidate)
    except (ImportError, OSError, ValueError):
        pass
    return None


def _discover_openblas_dylib() -> str | None:
    """Discover an LP64 OpenBLAS dylib via env vars, scipy_openblas32, or Homebrew."""
    for var in ("OZAKI_OPENBLAS_DYLIB", "OPENBLAS_DYLIB"):
        val = os.environ.get(var)
        if val and not _is_ilp64_openblas_path(val) and os.path.isfile(val):
            return val
    scipy_path = _discover_scipy_openblas_dylib()
    if scipy_path:
        return scipy_path
    for candidate in _HOMEBREW_OPENBLAS_CANDIDATES:
        if not _is_ilp64_openblas_path(candidate) and os.path.isfile(candidate):
            return candidate
    return None


def _sme_neon_available(lib: ct.CDLL) -> bool:
    probe = getattr(lib, "ozaki_cpu_sme_neon_available", None)
    return probe is not None and bool(probe())


def _require_sme_neon(lib: ct.CDLL, option: str) -> None:
    if not _sme_neon_available(lib):
        raise RuntimeError(
            f"{option}='sme_neon' is unavailable with the loaded Ozaki library on this host. "
            "It requires FP64 SME with a 512-bit streaming vector length."
        )


def _autoregister_scipy_openblas(lib: ct.CDLL) -> None:
    """Register scipy_openblas32 as the C fallback OpenBLAS path at library load.

    C always probes OZAKI_OPENBLAS_DYLIB and OPENBLAS_DYLIB ahead of the
    registered fallback path, so registering unconditionally never overrides
    caller env vars and avoids sticky-skip if env vars are cleared before load.
    """
    if not hasattr(lib, "ozaki_cpu_set_openblas_path"):
        return
    scipy_path = _discover_scipy_openblas_dylib()
    if scipy_path:
        lib.ozaki_cpu_set_openblas_path(os.fsencode(scipy_path))


def _bind(lib, name, result, *args):
    fn = getattr(lib, name, None)
    if fn is not None:
        fn.argtypes = list(args)
        fn.restype = result


def _bind_cpu_blas_symbols(lib):
    ip = ct.POINTER(ct.c_int)
    _bind(lib, "ozaki_version", ct.c_char_p)
    _bind(lib, "ozaki_cpu_set_openblas_path", None, ct.c_char_p)
    _bind(lib, "ozaki_cpu_openblas_resolved_path", ct.c_char_p)
    _bind(lib, "ozaki_cpu_sme_neon_get_config", ct.c_int, ip, ip, ip)
    _bind(lib, "ozaki_cpu_resolve_auto_backend", ct.c_int, ct.c_int)
    for name in ("ozaki_has_openmp", "ozaki_cpu_openblas_available", "ozaki_cpu_openblas_has_lapack",
                 "ozaki_cpu_accelerate_available", "ozaki_cpu_sme_neon_available",
                 "ozaki_cpu_openblas_has_zgemm", "ozaki_cpu_accelerate_has_zgemm",
                 "ozaki_cpu_resolve_auto_zgemm_backend"):
        _bind(lib, name, ct.c_int)


def bind_gemm(lib):
    ptr, i, handle = ct.POINTER, ct.c_int, ct.c_void_p
    dims = [i, i, i]  # m, n, k
    flags = [i, i, i]  # order, trans_a, trans_b
    for prefix, scalar, options, info, initializer, destructor in (
        ("dgemm", ct.c_double, GemmOptions, GemmInfo, "ozaki_metal_gemm_options_init",
         "ozaki_metal_prepared_b_destroy"),
        ("zgemm", Complex64, ZgemmOptions, ZgemmInfo, "ozaki_zgemm_options_init",
         "ozaki_metal_prepared_b_zgemm_destroy"),
    ):
        matrix = [ptr(scalar), i]
        tail = [ptr(options), ptr(info)]
        blas = [*flags, *dims, scalar, *matrix, *matrix, scalar, *matrix]
        _bind(lib, initializer, None, ptr(options))
        _bind(lib, f"ozaki_metal_{prefix}_blas", i, handle, *blas, *tail)
        _bind(lib, f"ozaki_metal_prepare_b_{prefix}", i, handle, i, i, i, i, *matrix,
              ptr(options), ptr(handle))
        _bind(lib, f"ozaki_metal_{prefix}_prepared_b", i, handle, i, i, *dims,
              scalar, *matrix, handle, scalar, *matrix, *tail)
        _bind(lib, destructor, None, handle)
        if prefix == "zgemm":
            for backend in ("neon", "accelerate", "openblas"):
                _bind(lib, f"ozaki_cpu_{backend}_zgemm", i, *blas)

    for suffix, view in (("strided_batched", [ptr(ct.c_double), i, ct.c_int64]),
                         ("batch", [ptr(ptr(ct.c_double)), i])):
        _bind(lib, f"ozaki_metal_dgemm_{suffix}", i, handle, *flags, *dims, ct.c_double,
              *view, *view, ct.c_double, *view, i, ptr(GemmOptions), ptr(GemmInfo))


def bind_fastmm(lib):
    for name, scalar in (("ozaki_metal_dgemm_fastmm", ct.c_double),
                         ("ozaki_metal_zgemm_2m_fastmm", Complex64)):
        p, i = ct.POINTER(scalar), ct.c_int
        _bind(lib, name, i, ct.c_void_p, i, i, i, scalar, p, i, p, i, scalar, p, i,
              i, i, ct.POINTER(SmirnovInfo))
    _bind(lib, "ozaki_smirnov_trim_workspace", None, ct.c_void_p)
    _bind(lib, "ozaki_fastmm_algo_name", ct.c_char_p, ct.c_int)


def bind_solver(lib):
    ptr, i, handle = ct.POINTER, ct.c_int, ct.c_void_p
    ip = ptr(i)
    d, z = [ptr(ct.c_double), i], [ptr(Complex64), i]
    # The complex factor routines have a separate LAPACK info pointer.
    _bind(lib, "ozaki_metal_dgetrf", i, handle, i, *d, ip, ptr(SolverOptions), ptr(SolverProfile))
    _bind(lib, "ozaki_metal_dpotrf", i, handle, i, *d, ptr(SolverOptions), ptr(SolverProfile))
    _bind(lib, "ozaki_metal_zgetrf", i, handle, i, i, *z, ip, ptr(ZSolverOptions), ip, ptr(ZSolverProfile))
    _bind(lib, "ozaki_metal_zpotrf", i, handle, i, *z, ptr(ZSolverOptions), ip, ptr(ZSolverProfile))
    for op, pivots in (("getrs", [ip]), ("potrs", [])):
        args = [i, i, *d, *pivots, *d]
        _bind(lib, f"ozaki_d{op}", i, *args)
        _bind(lib, f"ozaki_d{op}_with_backend", i, *args, i)
        _bind(lib, f"ozaki_metal_z{op}", i, i, i, *z, *pivots, *z)

    for prefix, matrix, solver, ir, info in (
        ("d", d, SolverOptions, IROptions, IRInfo),
        ("z", z, ZSolverOptions, ZIROptions, ZIRInfo),
    ):
        family = "z" if prefix == "z" else ""
        _bind(lib, f"ozaki_{family}solver_options_init", None, ptr(solver))
        _bind(lib, f"ozaki_{family}ir_options_init", None, ptr(ir))
        for op in ("gesv", "posv"):
            _bind(lib, f"ozaki_metal_{prefix}{op}_ir", i, handle, i, i, *matrix, *matrix, ptr(ir), ptr(info))


def bind_mxp(lib):
    for prefix, family, scalar, options, info in (
        ("d", "mxp", ct.c_double, MxpOptions, MxpInfo),
        ("z", "zmxp", Complex64, ZMxpOptions, ZMxpInfo),
    ):
        _bind(lib, f"ozaki_{family}_options_init", None, ct.POINTER(options))
        _bind(lib, f"ozaki_{family}_trim_workspace", None, ct.c_void_p)
        matrix = [ct.POINTER(scalar), ct.c_int]
        for op in ("gesv", "posv"):
            _bind(lib, f"ozaki_metal_{prefix}{op}_mxp", ct.c_int, ct.c_void_p, ct.c_int, ct.c_int,
                  *matrix, *matrix, ct.POINTER(options), ct.POINTER(info))


def _bind_metal(lib):
    i, handle = ct.c_int, ct.c_void_p
    ip, up = ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint64)
    text = [ct.c_char_p, ct.c_size_t]
    _bind(lib, "ozaki_metal_is_available", i)
    _bind(lib, "ozaki_metal_create", handle, i, *text)
    _bind(lib, "ozaki_metal_create_with_resource_profile", handle, i, ct.c_char_p, *text)
    _bind(lib, "ozaki_metal_destroy", None, handle)
    _bind(lib, "ozaki_metal_trim_workspace", None, handle)
    _bind(lib, "ozaki_metal_device_name", None, handle, *text)
    _bind(lib, "ozaki_metal_last_gemm_pso_name", None, handle, *text)
    _bind(lib, "ozaki_metal_active_tile", None, handle, ip, ip, ip)
    _bind(lib, "ozaki_metal_max_safe_k_block", i, handle)
    _bind(lib, "ozaki_metal_int8_lowbit_exact_gt24", i, handle)
    _bind(lib, "ozaki_metal_device_memory_limits", None, handle, up, up)
    bind_gemm(lib)
    bind_fastmm(lib)
    bind_solver(lib)
    bind_mxp(lib)


_load_lock = threading.RLock()
_loaded = {}
_SCIPY_OPENBLAS_AUTOREGISTERED = False


def _autoregister_scipy_openblas_once(lib):
    global _SCIPY_OPENBLAS_AUTOREGISTERED
    with _load_lock:
        _ensure_shader_dir_env()
        if not _SCIPY_OPENBLAS_AUTOREGISTERED and hasattr(lib, "ozaki_cpu_set_openblas_path"):
            _autoregister_scipy_openblas(lib)
            _SCIPY_OPENBLAS_AUTOREGISTERED = True


def _load(name):
    with _load_lock:
        if name not in _loaded:
            path = _build_dir() / name
            if not path.exists():
                raise FileNotFoundError(f"Shared library not found at {path}. Run `make build` first.")
            library = ct.CDLL(str(path))
            _bind_cpu_blas_symbols(library)
            if name == "libmetal_ozaki.dylib":
                _bind_metal(library)
            _autoregister_scipy_openblas_once(library)
            _loaded[name] = library
        return _loaded[name]


def lib():
    """Return the C11 runtime library."""
    return _load("libmetal_ozaki_core.dylib")


def metal_lib():
    """Return the Metal runtime library."""
    return _load("libmetal_ozaki.dylib")


def _after_fork():
    global _load_lock
    _load_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


STAGES = ("validate", "allocate", "input_copy", "scale", "encode_a", "encode_b", "gemm_raw",
          "gemm_mod_u8", "crt", "output", "gpu_panel", "submit", "wait", "gemm_mod_i32")
SOURCES = ("cpu_wall", "gpu_command_buffer", "command_buffer_wall")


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


def as_dict(value, *, omit=()):
    return {name: getattr(value, name) for name, _ in value._fields_ if name != "pad0" and name not in omit}


def report_gemm_info(info):
    data = as_dict(info, omit=("profile",))
    data["profile"] = report(info.profile)
    data["backend_name"] = BACKEND_NAMES.get(info.actual_backend, f"unknown({info.actual_backend})")
    data["precision_name"] = PRECISION_NAMES.get(info.precision_semantics, f"unknown({info.precision_semantics})")
    if isinstance(info, ZgemmInfo):
        algo = info.actual_zgemm_algo
        data["algo_name"] = ACTUAL_ZGEMM_ALGO_NAMES.get(algo, f"unknown({algo})")
        data["fell_back_imbalance"] = bool(info.fell_back_imbalance)
    for name in ("fell_back_nonfinite", "packed_a", "packed_b", "packed_c"):
        data[name] = bool(data[name])
    return data


def report_solver_profile(profile):
    data = as_dict(profile)
    for name in ("actual_panel_backend", "actual_trailing_backend"):
        code = data[name]
        data[name + "_name"] = BACKEND_NAMES.get(code, f"unknown({code})")
    if "nocopy_active" in data:
        data["nocopy_active"] = bool(data["nocopy_active"])
    return data


def _probe(loader):
    try:
        return loader()
    except OSError:
        return None


def doctor(print_report: bool = True) -> dict:
    """Report available devices, CPU providers and the current default routes."""
    from ._validation import _validate_bool

    _validate_bool(print_report, "print_report")
    core = _probe(lib)
    metal = _probe(metal_lib)
    cpu = metal if hasattr(metal, "ozaki_cpu_openblas_available") else core
    gpu = bool(getattr(metal, "ozaki_metal_is_available", lambda: 0)())
    ob = bool(getattr(cpu, "ozaki_cpu_openblas_available", lambda: 0)())
    lapack = bool(getattr(cpu, "ozaki_cpu_openblas_has_lapack", lambda: 0)())
    accelerate = bool(getattr(cpu, "ozaki_cpu_accelerate_available", lambda: 0)())
    path = getattr(cpu, "ozaki_cpu_openblas_resolved_path", lambda: None)() or None
    if isinstance(path, bytes):
        path = path.decode("utf-8", "replace")
    svl = sme_threads = neon_threads = None
    sme = metal_sme = False
    for provider in (metal, core):
        config = getattr(provider, "ozaki_cpu_sme_neon_get_config", None)
        if config is not None:
            size, count, neon = ct.c_int(), ct.c_int(), ct.c_int()
            sme = bool(config(ct.byref(size), ct.byref(count), ct.byref(neon)))
            metal_sme = sme and provider is metal
            svl, sme_threads, neon_threads = 8 * size.value, count.value, neon.value
            break

    # Mirror native automatic selection without triggering its stderr hint.
    fallback = "accelerate" if accelerate else "cpu_neon"
    dgemm = "openblas" if ob else fallback
    solver = "openblas" if lapack else fallback
    available = cpu is not None
    env = {key: os.environ.get(key) for key in (
        "OZAKI_BACKEND", "OZAKI_AUTO_FALLBACK_CPU", "OZAKI_OPENBLAS_DYLIB", "OPENBLAS_DYLIB",
    )}
    override = (env["OZAKI_AUTO_FALLBACK_CPU"] or "").lower()
    status = {"cpu_neon": True, "accelerate": accelerate, "openblas": ob, "sme_neon": metal_sme}
    if metal is not None and override in status:
        if override != "sme_neon" or metal_sme:
            dgemm, available = override, status[override]
        solver_ready = lapack if override == "openblas" else status[override]
        if solver_ready and hasattr(metal, "ozaki_dgetrs_with_backend") and hasattr(metal, "ozaki_dpotrs_with_backend"):
            solver = override
    hints = [] if ob and lapack else [
        "brew install openblas", "uv pip install scipy-openblas32",
        "OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib",
    ]
    discovered = _discover_openblas_dylib()
    if print_report:
        print("=== Metal-Ozaki-FP64 Runtime Doctor ===")
        print(f"Metal GPU:           {'available' if gpu else 'unavailable'}")
        details = f"available (lapack={'yes' if lapack else 'no'}, path={path or discovered or 'unknown'})"
        print(f"OpenBLAS (LP64):     {details if ob else 'NOT FOUND'}")
        print(f"Accelerate (dlsym):  {'available' if accelerate else 'unavailable'}")
        workers = f"available (SVL={svl} bits, SME workers={sme_threads}, NEON workers={neon_threads})"
        print(f"FP64 SME/NEON:       {workers if sme else 'unavailable'}")
        print(f"Auto CPU (DGEMM):    {dgemm} ({BACKEND_MAP[dgemm]})" + ("" if available else " (unavailable)"))
        print(f"Auto CPU (Solver):   {solver} ({BACKEND_MAP[solver]})")
        for key in ("OZAKI_BACKEND", "OZAKI_AUTO_FALLBACK_CPU"):
            if env[key]:
                print(f"{key}: {env[key]}")
        if hints:
            print("OpenBLAS Install Hints:", *hints, sep="\n  ")
    return {
        "core_lib_loaded": core is not None,
        "metal_lib_loaded": metal is not None,
        "metal_available": gpu,
        "openblas_available": ob,
        "openblas_has_lapack": lapack,
        "openblas_resolved_path": path,
        "openblas_discovered_path": discovered,
        "accelerate_available": accelerate,
        "sme_neon_available": sme,
        "sme_neon_svl_bits": svl,
        "sme_neon_sme_threads": sme_threads,
        "sme_neon_neon_threads": neon_threads,
        "auto_cpu_backend_dgemm": BACKEND_MAP[dgemm],
        "auto_cpu_backend_dgemm_name": dgemm,
        "auto_cpu_backend_dgemm_available": available,
        "auto_cpu_backend_solver": BACKEND_MAP[solver],
        "auto_cpu_backend_solver_name": solver,
        "env": env,
        "install_hints": hints,
    }
