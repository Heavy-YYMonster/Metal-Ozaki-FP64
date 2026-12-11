"""ctypes loader for build/libmetal_ozaki_core.dylib."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path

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
OZAKI_MAX_LIMBS = 24

OZAKI_SCALE_FAST = 0
OZAKI_SCALE_ACCU = 1

OZAKI_CRT_EXACT_INT = 0
OZAKI_CRT_LIMB16 = 1
OZAKI_CRT_FIXED_MOD1_96 = 2
OZAKI_CRT_FIXED_MOD1_128 = 3
OZAKI_CRT_DF32 = 4

OZAKI_ENCODE_NATIVE_F64 = 0
OZAKI_ENCODE_U32_BITOPS = 1

OZAKI_DIST_UNIFORM = 0
OZAKI_DIST_PHI = 1
OZAKI_DIST_CANCEL = 2

OZAKI_ROW_MAJOR = 101
OZAKI_COL_MAJOR = 102

OZAKI_NO_TRANS = 111
OZAKI_TRANS = 112

OZAKI_ALPHA_ZERO = 0
OZAKI_ALPHA_ONE = 1
OZAKI_ALPHA_POW2 = 2
OZAKI_ALPHA_GENERAL = 3


class U32Pair(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]


class AlphaDecomp(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("sign", ctypes.c_int),
        ("exp2_shift", ctypes.c_int),
        ("mant_nlimbs", ctypes.c_int),
        ("mant_limbs", ctypes.c_uint16 * 4),
    ]


class ModuliTable(ctypes.Structure):
    _fields_ = [
        ("s", ctypes.c_int),
        ("custom", ctypes.c_int),
        ("m", ctypes.c_uint16 * OZAKI_MAX_MODULI),
        ("y_inv", ctypes.c_uint16 * OZAKI_MAX_MODULI),
        ("q_weight_f32", ctypes.c_float * OZAKI_MAX_MODULI),
        ("inv_m_f32", ctypes.c_float * OZAKI_MAX_MODULI),
        ("M_limbs", ctypes.c_uint16 * OZAKI_MAX_LIMBS),
        ("M_nlimbs", ctypes.c_int),
        ("M_half_limbs", ctypes.c_uint16 * OZAKI_MAX_LIMBS),
        ("M_half_nlimbs", ctypes.c_int),
        ("Mi_yi_limbs", (ctypes.c_uint16 * OZAKI_MAX_LIMBS) * OZAKI_MAX_MODULI),
        ("Mi_yi_nlimbs", ctypes.c_int * OZAKI_MAX_MODULI),
        ("fixed96_w", (ctypes.c_uint32 * 3) * OZAKI_MAX_MODULI),
        ("fixed128_w", (ctypes.c_uint32 * 4) * OZAKI_MAX_MODULI),
        ("df32_w_hi", ctypes.c_float * OZAKI_MAX_MODULI),
        ("df32_w_lo", ctypes.c_float * OZAKI_MAX_MODULI),
        ("barrett_recip", ctypes.c_uint64 * OZAKI_MAX_MODULI),
        ("log2_M", ctypes.c_double),
    ]


class OzakiTrace(ctypes.Structure):
    _fields_ = [
        ("A_mod", ctypes.POINTER(ctypes.c_int8)),
        ("B_mod", ctypes.POINTER(ctypes.c_int8)),
        ("C_rem", ctypes.POINTER(ctypes.c_uint8)),
        ("Z_exact_i64", ctypes.POINTER(ctypes.c_int64)),
        ("Z_exact_overflow", ctypes.c_int),
        ("C_layer2", ctypes.POINTER(ctypes.c_double)),
        ("C_layer3", ctypes.POINTER(ctypes.c_double)),
        ("mu_A", ctypes.POINTER(ctypes.c_int32)),
        ("nu_B", ctypes.POINTER(ctypes.c_int32)),
        ("range_violations", ctypes.c_int64),
        ("M", ctypes.c_int),
        ("N", ctypes.c_int),
        ("K", ctypes.c_int),
        ("s", ctypes.c_int),
    ]


class OzakiMetrics(ctypes.Structure):
    _fields_ = [
        ("err_elem", ctypes.c_double),
        ("err_norm", ctypes.c_double),
        ("max_abs_err", ctypes.c_double),
        ("zero_denom_count", ctypes.c_uint64),
        ("zero_denom_max_abs_err", ctypes.c_double),
        ("max_ulp_diff", ctypes.c_uint64),
        ("total_elements", ctypes.c_uint64),
    ]


class KBlockReport(ctypes.Structure):
    _fields_ = [
        ("k_req", ctypes.c_int),
        ("unblocked_overflow", ctypes.c_int),
        ("blocked_exact", ctypes.c_int),
        ("unblocked_val", ctypes.c_int32),
        ("blocked_res", ctypes.c_uint8),
        ("exact_res", ctypes.c_uint8),
    ]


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


def _bind_cpu_blas_symbols(lib: ctypes.CDLL) -> None:
    """Bind the CPU backend discovery symbols provided by this library."""
    if hasattr(lib, "ozaki_cpu_set_openblas_path"):
        lib.ozaki_cpu_set_openblas_path.argtypes = [ctypes.c_char_p]
        lib.ozaki_cpu_set_openblas_path.restype = None
    if hasattr(lib, "ozaki_cpu_openblas_resolved_path"):
        lib.ozaki_cpu_openblas_resolved_path.argtypes = []
        lib.ozaki_cpu_openblas_resolved_path.restype = ctypes.c_char_p
    if hasattr(lib, "ozaki_cpu_openblas_available"):
        lib.ozaki_cpu_openblas_available.argtypes = []
        lib.ozaki_cpu_openblas_available.restype = ctypes.c_int
    if hasattr(lib, "ozaki_cpu_openblas_has_lapack"):
        lib.ozaki_cpu_openblas_has_lapack.argtypes = []
        lib.ozaki_cpu_openblas_has_lapack.restype = ctypes.c_int
    if hasattr(lib, "ozaki_cpu_accelerate_available"):
        lib.ozaki_cpu_accelerate_available.argtypes = []
        lib.ozaki_cpu_accelerate_available.restype = ctypes.c_int
    if hasattr(lib, "ozaki_cpu_sme_neon_available"):
        lib.ozaki_cpu_sme_neon_available.argtypes = []
        lib.ozaki_cpu_sme_neon_available.restype = ctypes.c_int
    if hasattr(lib, "ozaki_cpu_sme_neon_get_config"):
        int_p = ctypes.POINTER(ctypes.c_int)
        lib.ozaki_cpu_sme_neon_get_config.argtypes = [int_p, int_p, int_p]
        lib.ozaki_cpu_sme_neon_get_config.restype = ctypes.c_int
    if hasattr(lib, "ozaki_cpu_resolve_auto_backend"):
        lib.ozaki_cpu_resolve_auto_backend.argtypes = [ctypes.c_int]
        lib.ozaki_cpu_resolve_auto_backend.restype = ctypes.c_int
    if hasattr(lib, "ozaki_cpu_resolve_auto_zgemm_backend"):
        lib.ozaki_cpu_resolve_auto_zgemm_backend.argtypes = []
        lib.ozaki_cpu_resolve_auto_zgemm_backend.restype = ctypes.c_int


def _sme_neon_available(lib: ctypes.CDLL) -> bool:
    probe = getattr(lib, "ozaki_cpu_sme_neon_available", None)
    return probe is not None and bool(probe())


def _require_sme_neon(lib: ctypes.CDLL, option: str) -> None:
    if not _sme_neon_available(lib):
        raise RuntimeError(
            f"{option}='sme_neon' is unavailable with the loaded Ozaki library on this host. "
            "It requires FP64 SME with a 512-bit streaming vector length."
        )


_SCIPY_OPENBLAS_AUTOREGISTERED = False


def _autoregister_scipy_openblas(lib: ctypes.CDLL) -> None:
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


def _autoregister_scipy_openblas_once(lib: ctypes.CDLL) -> None:
    """Register scipy_openblas32 at most once per process across shared dylibs."""
    global _SCIPY_OPENBLAS_AUTOREGISTERED
    _ensure_shader_dir_env()
    if _SCIPY_OPENBLAS_AUTOREGISTERED or not hasattr(lib, "ozaki_cpu_set_openblas_path"):
        return
    _autoregister_scipy_openblas(lib)
    _SCIPY_OPENBLAS_AUTOREGISTERED = True


def load_lib() -> ctypes.CDLL:
    lib_path = _build_dir() / "libmetal_ozaki_core.dylib"
    if not lib_path.exists():
        raise FileNotFoundError(f"Shared library not found at {lib_path}; run `make build` first.")
    lib = ctypes.CDLL(str(lib_path))

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.ozaki_version.argtypes = []
    lib.ozaki_version.restype = ctypes.c_char_p
    lib.ozaki_has_mpfr.argtypes = []
    lib.ozaki_has_mpfr.restype = ctypes.c_int
    lib.ozaki_has_openmp.argtypes = []
    lib.ozaki_has_openmp.restype = ctypes.c_int

    lib.ozaki_init_moduli_table.argtypes = [ctypes.c_int, ctypes.POINTER(ModuliTable)]
    lib.ozaki_init_moduli_table.restype = ctypes.c_int

    lib.ozaki_init_custom_moduli_table.argtypes = [
        ctypes.c_int, c_u16_p, ctypes.POINTER(ModuliTable)
    ]
    lib.ozaki_init_custom_moduli_table.restype = ctypes.c_int

    lib.ozaki_fixed_mod1_is_exact_safe.argtypes = [ctypes.POINTER(ModuliTable), ctypes.c_int]
    lib.ozaki_fixed_mod1_is_exact_safe.restype = ctypes.c_int

    lib.ozaki_dgemm_mpfr.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_int
    ]
    lib.ozaki_dgemm_mpfr.restype = ctypes.c_int

    lib.ozaki_dgemm_ref.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dbl_p, c_dbl_p, c_dbl_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(OzakiTrace),
    ]
    lib.ozaki_dgemm_ref.restype = ctypes.c_int

    lib.ozaki_dgemm_custom_moduli.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dbl_p, c_dbl_p, c_dbl_p,
        ctypes.POINTER(ModuliTable),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(OzakiTrace),
    ]
    lib.ozaki_dgemm_custom_moduli.restype = ctypes.c_int

    lib.ozaki_trace_alloc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ozaki_trace_alloc.restype = ctypes.POINTER(OzakiTrace)
    lib.ozaki_trace_free.argtypes = [ctypes.POINTER(OzakiTrace)]
    lib.ozaki_trace_free.restype = None

    lib.ozaki_int8_gemm_kblock_test.argtypes = [
        ctypes.c_int, ctypes.c_uint16, ctypes.c_int, ctypes.c_int8, ctypes.c_int8,
        ctypes.POINTER(KBlockReport),
    ]
    lib.ozaki_int8_gemm_kblock_test.restype = ctypes.c_int

    lib.ozaki_compute_metrics.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
        ctypes.POINTER(OzakiMetrics),
    ]
    lib.ozaki_compute_metrics.restype = None

    lib.ozaki_generate_matrix.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_uint64, c_dbl_p
    ]
    lib.ozaki_generate_matrix.restype = None

    lib.ozaki_generate_cancel_pair.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_uint64, c_dbl_p, c_dbl_p
    ]
    lib.ozaki_generate_cancel_pair.restype = None

    if hasattr(lib, "ozaki_f64_to_u32pair"):
        lib.ozaki_f64_to_u32pair.argtypes = [ctypes.c_double]
        lib.ozaki_f64_to_u32pair.restype = U32Pair

    if hasattr(lib, "ozaki_u32pair_to_f64"):
        lib.ozaki_u32pair_to_f64.argtypes = [U32Pair]
        lib.ozaki_u32pair_to_f64.restype = ctypes.c_double

    if hasattr(lib, "ozaki_decompose_alpha"):
        lib.ozaki_decompose_alpha.argtypes = [ctypes.c_double, ctypes.POINTER(AlphaDecomp)]
        lib.ozaki_decompose_alpha.restype = ctypes.c_int

    if hasattr(lib, "ozaki_limbs_mul_alpha_to_f64_rne"):
        lib.ozaki_limbs_mul_alpha_to_f64_rne.argtypes = [
            ctypes.c_int, c_u16_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(AlphaDecomp)
        ]
        lib.ozaki_limbs_mul_alpha_to_f64_rne.restype = U32Pair

    if hasattr(lib, "ozaki_soft_f64_mul"):
        lib.ozaki_soft_f64_mul.argtypes = [U32Pair, U32Pair]
        lib.ozaki_soft_f64_mul.restype = U32Pair

    if hasattr(lib, "ozaki_soft_f64_add"):
        lib.ozaki_soft_f64_add.argtypes = [U32Pair, U32Pair]
        lib.ozaki_soft_f64_add.restype = U32Pair

    if hasattr(lib, "ozaki_dgemm_blas_ref"):
        lib.ozaki_dgemm_blas_ref.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, c_dbl_p, ctypes.c_int,
            c_dbl_p, ctypes.c_int,
            ctypes.c_double, c_dbl_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.ozaki_dgemm_blas_ref.restype = ctypes.c_int

    _bind_cpu_blas_symbols(lib)
    _autoregister_scipy_openblas_once(lib)

    return lib


def _is_bool_like(value) -> bool:
    if isinstance(value, bool):
        return True
    cls = type(value)
    return cls.__module__ == "numpy" and cls.__name__ == "bool_"


def doctor(print_report: bool = True) -> dict:
    """Inspect Metal, CPU backends, and FP64 SME runtime configuration.

    Returns a JSON-friendly dictionary summarizing runtime backend discovery and
    prints actionable install hints when LP64 OpenBLAS (or its LAPACK symbols) is absent.
    """
    if not _is_bool_like(print_report):
        raise TypeError(f"print_report must be a bool, got {type(print_report).__name__}")
    do_print = bool(print_report)

    from . import api as _api_mod
    from . import metal as _metal_mod
    from ._metal_profile import (
        BACKEND_NAMES,
        OZAKI_BACKEND_ACCELERATE,
        OZAKI_BACKEND_CPU_NEON,
        OZAKI_BACKEND_CPU_SME_NEON,
        OZAKI_BACKEND_OPENBLAS,
    )

    core_loaded = False
    metal_loaded = False
    metal_available = False
    clib = None
    mlib = None

    try:
        clib = _api_mod.lib()
        core_loaded = True
    except (FileNotFoundError, OSError):
        clib = None

    try:
        mlib = _metal_mod.metal_lib()
        metal_loaded = True
        if hasattr(mlib, "ozaki_metal_is_available"):
            metal_available = bool(mlib.ozaki_metal_is_available())
    except (FileNotFoundError, OSError):
        mlib = None

    probe_lib = mlib if (mlib is not None and hasattr(mlib, "ozaki_cpu_openblas_available")) else clib

    openblas_available = False
    openblas_has_lapack = False
    openblas_resolved_path: str | None = None
    accelerate_available = False

    if probe_lib is not None:
        if hasattr(probe_lib, "ozaki_cpu_openblas_available"):
            openblas_available = bool(probe_lib.ozaki_cpu_openblas_available())
        if hasattr(probe_lib, "ozaki_cpu_openblas_has_lapack"):
            openblas_has_lapack = bool(probe_lib.ozaki_cpu_openblas_has_lapack())
        if hasattr(probe_lib, "ozaki_cpu_openblas_resolved_path"):
            raw_path = probe_lib.ozaki_cpu_openblas_resolved_path()
            if isinstance(raw_path, bytes) and raw_path:
                openblas_resolved_path = raw_path.decode("utf-8", "replace")
            elif isinstance(raw_path, str) and raw_path:
                openblas_resolved_path = raw_path
        if hasattr(probe_lib, "ozaki_cpu_accelerate_available"):
            accelerate_available = bool(probe_lib.ozaki_cpu_accelerate_available())

        # Derive Option A resolution without invoking ozaki_cpu_resolve_auto_backend()
        # so doctor(print_report=False) never emits C stderr fallback hints as a side effect.
        auto_dgemm = (
            OZAKI_BACKEND_OPENBLAS
            if openblas_available
            else (OZAKI_BACKEND_ACCELERATE if accelerate_available else OZAKI_BACKEND_CPU_NEON)
        )
        auto_solver = (
            OZAKI_BACKEND_OPENBLAS
            if openblas_has_lapack
            else (OZAKI_BACKEND_ACCELERATE if accelerate_available else OZAKI_BACKEND_CPU_NEON)
        )
    else:
        auto_dgemm = OZAKI_BACKEND_CPU_NEON
        auto_solver = OZAKI_BACKEND_CPU_NEON

    sme_available = False
    metal_sme_available = False
    sme_svl_bits = sme_threads = neon_threads = None
    for lib in (mlib, clib):
        get_config = getattr(lib, "ozaki_cpu_sme_neon_get_config", None)
        if get_config is not None:
            svl, sme, neon = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            sme_available = bool(get_config(ctypes.byref(svl), ctypes.byref(sme), ctypes.byref(neon)))
            metal_sme_available = sme_available and lib is mlib
            sme_svl_bits, sme_threads, neon_threads = 8 * svl.value, sme.value, neon.value
            break

    auto_fallback_override = os.environ.get("OZAKI_AUTO_FALLBACK_CPU")
    auto_dgemm_available = probe_lib is not None
    override = {
        "cpu_neon": (OZAKI_BACKEND_CPU_NEON, True, True),
        "accelerate": (OZAKI_BACKEND_ACCELERATE, accelerate_available, accelerate_available),
        "openblas": (OZAKI_BACKEND_OPENBLAS, openblas_available, openblas_has_lapack),
        "sme_neon": (OZAKI_BACKEND_CPU_SME_NEON, metal_sme_available, metal_sme_available),
    }.get((auto_fallback_override or "").lower())
    if mlib is not None and override is not None:
        backend, dgemm_ready, solver_ready = override
        # DGEMM keeps an explicitly configured dynamic provider even if it is missing.
        # An unsupported SME override and unavailable solver panel overrides use Option A.
        if backend != OZAKI_BACKEND_CPU_SME_NEON or dgemm_ready:
            auto_dgemm, auto_dgemm_available = backend, dgemm_ready
        if (
            solver_ready
            and hasattr(mlib, "ozaki_dgetrs_with_backend")
            and hasattr(mlib, "ozaki_dpotrs_with_backend")
        ):
            auto_solver = backend

    discovered_openblas = _discover_openblas_dylib()
    dgemm_name = BACKEND_NAMES.get(auto_dgemm, f"unknown({auto_dgemm})")
    solver_name = BACKEND_NAMES.get(auto_solver, f"unknown({auto_solver})")

    install_hints: list[str] = []
    if not openblas_available or not openblas_has_lapack:
        install_hints = [
            "brew install openblas",
            "uv pip install scipy-openblas32",
            "OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib",
        ]

    env_info = {
        "OZAKI_BACKEND": os.environ.get("OZAKI_BACKEND"),
        "OZAKI_AUTO_FALLBACK_CPU": auto_fallback_override,
        "OZAKI_OPENBLAS_DYLIB": os.environ.get("OZAKI_OPENBLAS_DYLIB"),
        "OPENBLAS_DYLIB": os.environ.get("OPENBLAS_DYLIB"),
    }

    report = {
        "core_lib_loaded": core_loaded,
        "metal_lib_loaded": metal_loaded,
        "metal_available": metal_available,
        "openblas_available": openblas_available,
        "openblas_has_lapack": openblas_has_lapack,
        "openblas_resolved_path": openblas_resolved_path,
        "openblas_discovered_path": discovered_openblas,
        "accelerate_available": accelerate_available,
        "sme_neon_available": sme_available,
        "sme_neon_svl_bits": sme_svl_bits,
        "sme_neon_sme_threads": sme_threads,
        "sme_neon_neon_threads": neon_threads,
        "auto_cpu_backend_dgemm": auto_dgemm,
        "auto_cpu_backend_dgemm_name": dgemm_name,
        "auto_cpu_backend_dgemm_available": auto_dgemm_available,
        "auto_cpu_backend_solver": auto_solver,
        "auto_cpu_backend_solver_name": solver_name,
        "env": env_info,
        "install_hints": install_hints,
    }

    if do_print:
        ob_status = (
            f"available (lapack={'yes' if openblas_has_lapack else 'no'}, "
            f"path={openblas_resolved_path or discovered_openblas or 'unknown'})"
            if openblas_available
            else "NOT FOUND"
        )
        sme_status = (
            f"available (SVL={sme_svl_bits} bits, SME workers={sme_threads}, NEON workers={neon_threads})"
            if sme_available else "unavailable"
        )
        lines = [
            "=== Metal-Ozaki-FP64 Runtime Doctor ===",
            f"Metal GPU:           {'available' if metal_available else 'unavailable'}"
            + ("" if metal_loaded else " (libmetal_ozaki.dylib not built)"),
            f"OpenBLAS (LP64):     {ob_status}",
            f"Accelerate (dlsym):  {'available' if accelerate_available else 'unavailable'}",
            f"FP64 SME/NEON:      {sme_status}",
            f"Auto CPU (DGEMM):    {dgemm_name} ({auto_dgemm})"
            + ("" if auto_dgemm_available else " (unavailable)"),
            f"Auto CPU (Solver):   {solver_name} ({auto_solver})",
        ]
        if env_info["OZAKI_BACKEND"]:
            lines.append(f"OZAKI_BACKEND:       {env_info['OZAKI_BACKEND']}")
        if env_info["OZAKI_AUTO_FALLBACK_CPU"]:
            lines.append(f"OZAKI_AUTO_FALLBACK: {env_info['OZAKI_AUTO_FALLBACK_CPU']}")
        if install_hints:
            lines.append("OpenBLAS Install Hints:")
            lines.append("  brew install openblas")
            lines.append("  uv pip install scipy-openblas32")
            lines.append("  # or set OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib")
        print("\n".join(lines))

    return report
