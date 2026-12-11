"""Setuptools build script that auto-compiles Metal-Ozaki-FP64 native dylibs."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys

_REPO_ROOT = Path(__file__).resolve().parent

_BUILD_FLAGS_FINGERPRINT_NAME = ".ozaki_build_flags.json"

_MACHO_MH_MAGIC = 0xFEEDFACE
_MACHO_MH_CIGAM = 0xCEFAEDFE
_MACHO_MH_MAGIC_64 = 0xFEEDFACF
_MACHO_MH_CIGAM_64 = 0xCFFAEDFE
_MACHO_FAT_MAGIC = 0xCAFEBABE
_MACHO_FAT_MAGIC_64 = 0xCAFEBABF
_MACHO_LC_VERSION_MIN_MACOSX = 0x24
_MACHO_LC_BUILD_VERSION = 0x32
_MACHO_PLATFORM_MACOS = 1

_MACOSX_PLAT_RE = re.compile(r"^macosx_(\d+)_(\d+)_(.+)$")
_VERSION_RE = re.compile(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?$")


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _resolve_opt_prefix(
    env_var: str,
    opt_in_env: str,
    candidates: tuple[str, ...],
    *,
    allow_autodetect: bool = False,
) -> Path | None:
    """Resolve an optional Homebrew dependency prefix.

    Wheel builds default to portable zero-Homebrew-dependency mode (`None`)
    unless the caller explicitly sets a non-empty `env_var` (e.g. `MPFR_DIR` or
    `LIBOMP_DIR`) or explicitly opts in via `opt_in_env`
    (`OZAKI_WHEEL_WITH_MPFR=1` / `OZAKI_WHEEL_WITH_OMP=1`).
    """
    if env_var in os.environ:
        raw = os.environ[env_var].strip()
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_dir() else None
    if allow_autodetect or _env_truthy(opt_in_env):
        for cand in candidates:
            p = Path(cand)
            if p.is_dir():
                return p
    return None


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def _is_up_to_date(target: Path, deps: list[Path]) -> bool:
    if not target.is_file():
        return False
    target_mtime = target.stat().st_mtime
    return all((not d.exists()) or d.stat().st_mtime <= target_mtime for d in deps)


def _header_deps(repo_root: Path) -> list[Path]:
    deps: list[Path] = []
    for pattern in (
        "csrc/include/*.h", "csrc/*.h", "csrc/metal/*.h", "csrc/interpose/*.h",
        "csrc/sme/*.h",
    ):
        deps.extend(sorted(repo_root.glob(pattern)))
    return deps


def _parse_version_tuple(raw: str) -> tuple[int, int, int]:
    """Parse a macOS version string (`M`, `M.m`, or `M.m.p`) into `(major, minor, patch)`."""
    match = _VERSION_RE.match(raw.strip())
    if not match:
        raise ValueError(f"Invalid macOS deployment target version: {raw!r}")
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    if major < 10:
        raise ValueError(f"Unsupported macOS deployment target version: {raw!r}")
    return (major, minor, patch)


def _validate_deployment_target_tuple(ver: tuple[int, int, int], raw: str) -> tuple[int, int, int]:
    """Reject macOS 11+ minor/patch deployment targets that conflict with pip's `<major>_0` wheel tags."""
    major, minor, patch = ver
    if major >= 11 and (minor != 0 or patch != 0):
        raise ValueError(
            f"Unsupported macOS 11+ MACOSX_DEPLOYMENT_TARGET={raw!r}: pip's macOS 11+ "
            f"wheel compatibility tags use '<major>_0' granularity (e.g., macosx_{major}_0_arm64), "
            f"so a non-zero minor or patch target would produce either an uninstallable wheel tag "
            f"or a tag that understates the bundled Mach-O minos. Target '{major}.0' "
            f"(or an earlier '<major>.0' such as '{major - 1}.0') instead."
        )
    return ver


def _format_deployment_target(ver: tuple[int, int, int]) -> str:
    if ver[2] > 0:
        return f"{ver[0]}.{ver[1]}.{ver[2]}"
    return f"{ver[0]}.{ver[1]}"


def _wheel_version_for_minos(ver: tuple[int, int, int]) -> tuple[int, int]:
    """Map a `(major, minor, patch)` Mach-O minos to a pip-valid wheel `(major, minor)` >= minos.

    PEP 425 / pip macOS 11+ compatibility tags only use `<major>_0` granularity, so any
    macOS 11+ binary carrying a non-zero minor or patch minos rounds up to `(major + 1, 0)`
    to stay both pip-supported and honest (>= minos). Legacy macOS 10.x retains `<10>_<minor>`.
    """
    major, minor, patch = ver
    if major >= 11:
        if minor > 0 or patch > 0:
            return (major + 1, 0)
        return (major, 0)
    if patch > 0:
        return (major, minor + 1)
    return (major, minor)


def _detect_sdk_version() -> tuple[int, int, int] | None:
    """Return the active macOS SDK version from `xcrun --show-sdk-version`, or None."""
    try:
        out = subprocess.check_output(
            ["xcrun", "--show-sdk-version"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return _parse_version_tuple(out) if out else None
    except Exception:
        return None


def _detect_host_macos_version() -> tuple[int, int, int] | None:
    """Return the running macOS version from `platform.mac_ver()`, or None."""
    raw = platform.mac_ver()[0].strip()
    if not raw:
        return None
    try:
        return _parse_version_tuple(raw)
    except ValueError:
        return None


def _resolve_deployment_target() -> tuple[str | None, bool]:
    """Resolve the macOS deployment target and whether it was set via `MACOSX_DEPLOYMENT_TARGET`.

    - When `MACOSX_DEPLOYMENT_TARGET` is non-empty, validates and returns it with `is_explicit=True`.
    - Otherwise on darwin, derives a `<major>.0` deployment target (for macOS >= 11, matching
      PEP 425 / pip wheel tag granularity; `<major>.<minor>` for macOS 10.x) from
      `min(sdk_version, host_version)` so compiled dylibs never embed a higher SDK minor
      version (e.g. `27.2`) than the `<major>_0` wheel platform tag (`macosx_27_0_arm64`).
    """
    raw_env = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip()
    if raw_env:
        ver = _validate_deployment_target_tuple(_parse_version_tuple(raw_env), raw_env)
        return (_format_deployment_target(ver), True)

    if sys.platform != "darwin":
        return (None, False)

    candidates = [v for v in (_detect_sdk_version(), _detect_host_macos_version()) if v is not None]
    if not candidates:
        return (None, False)
    base = min(candidates)
    if base[0] >= 11:
        return (f"{base[0]}.0", False)
    return (f"{base[0]}.{base[1]}", False)


def _decode_macho_version(packed: int) -> tuple[int, int, int]:
    return ((packed >> 16) & 0xFFFF, (packed >> 8) & 0xFF, packed & 0xFF)


def _read_macho_slice_minos(fh, offset: int) -> tuple[int, int, int] | None:
    fh.seek(offset)
    hdr = fh.read(32)
    if len(hdr) < 28:
        return None
    magic_be = struct.unpack_from(">I", hdr, 0)[0]
    if magic_be == _MACHO_MH_MAGIC:
        endian, hdr_size = ">", 28
    elif magic_be == _MACHO_MH_CIGAM:
        endian, hdr_size = "<", 28
    elif magic_be == _MACHO_MH_MAGIC_64:
        endian, hdr_size = ">", 32
    elif magic_be == _MACHO_MH_CIGAM_64:
        endian, hdr_size = "<", 32
    else:
        return None
    if len(hdr) < hdr_size:
        return None
    _, _, _, _, ncmds, sizeofcmds = struct.unpack_from(f"{endian}IIIIII", hdr, 0)
    if sizeofcmds > 16 * 1024 * 1024:
        return None
    fh.seek(offset + hdr_size)
    cmd_bytes = fh.read(sizeofcmds)
    if len(cmd_bytes) < sizeofcmds:
        return None
    pos = 0
    for _ in range(ncmds):
        if pos + 8 > len(cmd_bytes):
            break
        cmd, cmdsize = struct.unpack_from(f"{endian}II", cmd_bytes, pos)
        if cmdsize < 8 or pos + cmdsize > len(cmd_bytes):
            break
        if cmd == _MACHO_LC_BUILD_VERSION and cmdsize >= 24:
            plat_id, minos = struct.unpack_from(f"{endian}II", cmd_bytes, pos + 8)
            if plat_id == _MACHO_PLATFORM_MACOS:
                return _decode_macho_version(minos)
        elif cmd == _MACHO_LC_VERSION_MIN_MACOSX and cmdsize >= 16:
            (ver,) = struct.unpack_from(f"{endian}I", cmd_bytes, pos + 8)
            return _decode_macho_version(ver)
        pos += cmdsize
    return None


def _read_macho_minos(path: Path) -> tuple[int, int, int] | None:
    """Extract the macOS `LC_BUILD_VERSION` / `LC_VERSION_MIN_MACOSX` minos from a Mach-O binary."""
    try:
        with path.open("rb") as fh:
            head = fh.read(8)
            if len(head) < 8:
                return None
            magic_be, nfat = struct.unpack(">II", head)
            if magic_be in (_MACHO_FAT_MAGIC, _MACHO_FAT_MAGIC_64):
                if nfat == 0 or nfat > 64:
                    return None
                is_fat64 = magic_be == _MACHO_FAT_MAGIC_64
                arch_sz = 32 if is_fat64 else 20
                table = fh.read(nfat * arch_sz)
                if len(table) < nfat * arch_sz:
                    return None
                versions: list[tuple[int, int, int]] = []
                for idx in range(nfat):
                    entry_off = idx * arch_sz
                    if is_fat64:
                        _, _, slice_off, _, _, _ = struct.unpack_from(">IIQQII", table, entry_off)
                    else:
                        _, _, slice_off, _, _ = struct.unpack_from(">IIIII", table, entry_off)
                    ver = _read_macho_slice_minos(fh, slice_off)
                    if ver is not None:
                        versions.append(ver)
                return max(versions) if versions else None
            return _read_macho_slice_minos(fh, 0)
    except OSError:
        return None


def _max_bundled_macho_minos(search_roots: list[Path]) -> tuple[int, int, int] | None:
    """Return the highest macOS minos across all staged `.dylib` / `.so` binaries."""
    max_ver: tuple[int, int, int] | None = None
    seen: set[Path] = set()
    for root in search_roots:
        pkg_dir = root / "metal_ozaki"
        if not pkg_dir.is_dir():
            continue
        for binary in pkg_dir.rglob("*"):
            if binary.suffix not in (".dylib", ".so") or not binary.is_file():
                continue
            resolved = binary.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            ver = _read_macho_minos(resolved)
            if ver is not None and (max_ver is None or ver > max_ver):
                max_ver = ver
    return max_ver


def _align_macosx_platform_tag(plat: str, search_roots: list[Path]) -> str:
    """Align macOS wheel platform tag with `MACOSX_DEPLOYMENT_TARGET` and clamp >= bundled minos."""
    match = _MACOSX_PLAT_RE.match(plat)
    if not match:
        return plat
    plat_maj, plat_min, arch = int(match.group(1)), int(match.group(2)), match.group(3)
    base_tag_ver = _wheel_version_for_minos((plat_maj, plat_min, 0))

    raw_env = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip()
    env_tag_ver: tuple[int, int] | None = None
    if raw_env:
        ver = _validate_deployment_target_tuple(_parse_version_tuple(raw_env), raw_env)
        env_tag_ver = _wheel_version_for_minos(ver)

    max_minos = _max_bundled_macho_minos(search_roots)
    minos_tag_ver = _wheel_version_for_minos(max_minos) if max_minos is not None else None

    final_ver = env_tag_ver if env_tag_ver is not None else base_tag_ver
    if minos_tag_ver is not None and minos_tag_ver > final_ver:
        final_ver = minos_tag_ver

    return f"macosx_{final_ver[0]}_{final_ver[1]}_{arch}"


def _has_compiled_mlx_extension(search_roots: list[Path]) -> bool:
    """Return True if any candidate build/staging root contains `_ozaki_mlx*.so`."""
    for root in search_roots:
        pkg_dir = root / "metal_ozaki"
        if pkg_dir.is_dir() and list(pkg_dir.glob("_ozaki_mlx*.so")):
            return True
    return False


def _compute_wheel_tag(
    bdist_cmd,
    py_tag: str,
    abi_tag: str,
    plat: str,
) -> tuple[str, str, str]:
    """Compute wheel tag, aligning macOS platform version and checking for `_ozaki_mlx*.so`."""
    search_roots: list[Path] = []
    for cmd_name in ("build_py", "build_ext"):
        try:
            cmd_obj = bdist_cmd.get_finalized_command(cmd_name)
            bl = getattr(cmd_obj, "build_lib", None)
            if bl:
                search_roots.append(Path(bl))
        except Exception:
            pass
    bdist_dir = getattr(bdist_cmd, "bdist_dir", None)
    if bdist_dir:
        search_roots.append(Path(bdist_dir))
    aligned_plat = _align_macosx_platform_tag(plat, search_roots)
    if _has_compiled_mlx_extension(search_roots):
        return (py_tag, abi_tag, aligned_plat)
    return ("py3", "none", aligned_plat)


def _resolve_setuptools_temp_build_dir(cmd) -> Path:
    raw_temp = getattr(cmd, "build_temp", None)
    if not raw_temp:
        try:
            build_cmd = cmd.get_finalized_command("build")
            raw_temp = getattr(build_cmd, "build_temp", None)
        except Exception:
            raw_temp = None
    if raw_temp:
        return Path(raw_temp).resolve() / "ozaki_native_build"
    build_lib = getattr(cmd, "build_lib", None)
    if build_lib:
        return Path(build_lib).resolve().parent / "temp_ozaki_native"
    return _REPO_ROOT / "build" / "temp_ozaki_native"


def _ensure_native_built_and_staged(cmd, pkg_dest: Path) -> None:
    """Compile native dylibs once per Distribution into `build_temp` and stage into `pkg_dest`."""
    dist = cmd.distribution
    force_flag = bool(getattr(cmd, "force", False))

    artifacts = getattr(dist, "_ozaki_native_artifacts", None)
    native_build_dir = getattr(dist, "_ozaki_native_build_dir", None)
    if artifacts is None or native_build_dir is None or (
        force_flag and not getattr(dist, "_ozaki_native_built_forced", False)
    ):
        native_build_dir = _resolve_setuptools_temp_build_dir(cmd)
        artifacts = build_native_libraries(
            _REPO_ROOT, native_build_dir, force=force_flag
        )
        dist._ozaki_native_artifacts = artifacts
        dist._ozaki_native_build_dir = native_build_dir
        if force_flag:
            dist._ozaki_native_built_forced = True

    staged_dests: set[Path] = getattr(dist, "_ozaki_staged_dests", set())
    dest_key = pkg_dest.resolve()
    if dest_key not in staged_dests:
        stage_native_bundle(_REPO_ROOT, artifacts, pkg_dest / "_native")
        maybe_build_mlx_extension(
            _REPO_ROOT, native_build_dir, pkg_dest, force=force_flag
        )
        staged_dests.add(dest_key)
        dist._ozaki_staged_dests = staged_dests


def build_native_libraries(
    repo_root: Path | None = None,
    build_dir: Path | None = None,
    native_dir: Path | None = None,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """Compile all Metal-Ozaki-FP64 shared libraries and optionally stage `_native/`.

    Defaults to portable zero-Homebrew-dependency builds (`MPFR_DIR=""`,
    `LIBOMP_DIR=""`). Opt into optional Homebrew MPFR/GMP or libomp via
    `OZAKI_WHEEL_WITH_MPFR=1` / `OZAKI_WHEEL_WITH_OMP=1` or explicit non-empty
    `MPFR_DIR` / `LIBOMP_DIR` environment variables.
    """
    if sys.platform != "darwin":
        raise RuntimeError("metal-ozaki-fp64 native Metal libraries require macOS (darwin).")

    deployment_target, _ = _resolve_deployment_target()
    min_os_flags = [f"-mmacosx-version-min={deployment_target}"] if deployment_target else []

    root = (repo_root or _REPO_ROOT).resolve()
    manifest = json.loads((root / "build_manifest.json").read_text(encoding="utf-8"))
    out_dir = (build_dir or (root / "build")).resolve()
    obj_dir = out_dir / "obj_pkg"
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    cc_cmd = shlex.split(os.environ.get("CC", "")) or ["clang"]
    cxx_cmd = shlex.split(os.environ.get("CXX", "")) or ["clang++"]
    archflags = shlex.split(os.environ.get("ARCHFLAGS", ""))

    mpfr_dir = _resolve_opt_prefix(
        "MPFR_DIR",
        "OZAKI_WHEEL_WITH_MPFR",
        ("/opt/homebrew/opt/mpfr", "/usr/local/opt/mpfr"),
    )
    gmp_dir = _resolve_opt_prefix(
        "GMP_DIR",
        "OZAKI_WHEEL_WITH_MPFR",
        ("/opt/homebrew/opt/gmp", "/usr/local/opt/gmp"),
        allow_autodetect=(mpfr_dir is not None),
    )
    libomp_dir = _resolve_opt_prefix(
        "LIBOMP_DIR",
        "OZAKI_WHEEL_WITH_OMP",
        ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"),
    )

    cflags_base = [
        *archflags,
        *min_os_flags,
        "-std=c11",
        "-O3",
        "-Wall",
        "-Wextra",
        "-I",
        str(root / "csrc/include"),
        "-fPIC",
    ]
    ldflags_opt: list[str] = []
    if mpfr_dir is not None and gmp_dir is not None:
        mpfr_flags = [
            "-DOZAKI_HAVE_MPFR",
            f"-I{mpfr_dir / 'include'}",
            f"-I{gmp_dir / 'include'}",
        ]
        cflags_base.extend(mpfr_flags)
        ldflags_opt.extend([
            f"-L{mpfr_dir / 'lib'}",
            "-lmpfr",
            f"-L{gmp_dir / 'lib'}",
            "-lgmp",
            f"-Wl,-rpath,{mpfr_dir / 'lib'}",
            f"-Wl,-rpath,{gmp_dir / 'lib'}",
        ])

    omp_cflags: list[str] = []
    omp_ldflags: list[str] = []
    if libomp_dir is not None:
        omp_cflags = [
            "-DOZAKI_USE_OPENMP",
            "-Xpreprocessor",
            "-fopenmp",
            f"-I{libomp_dir / 'include'}",
        ]
        omp_ldflags = [
            f"-L{libomp_dir / 'lib'}",
            "-lomp",
            f"-Wl,-rpath,{libomp_dir / 'lib'}",
        ]

    # Fingerprint build flags so toggling MPFR/OMP/deployment target/compiler invalidates stale `.o` files.
    build_fingerprint = {
        "cc": cc_cmd,
        "cxx": cxx_cmd,
        "host_arch": os.uname().machine,
        "archflags": archflags,
        "deployment_target": deployment_target or "",
        "min_os_flags": min_os_flags,
        "mpfr_dir": str(mpfr_dir) if mpfr_dir is not None else "",
        "gmp_dir": str(gmp_dir) if gmp_dir is not None else "",
        "libomp_dir": str(libomp_dir) if libomp_dir is not None else "",
        "cflags_base": cflags_base,
        "omp_cflags": omp_cflags,
        "ldflags_opt": ldflags_opt,
        "omp_ldflags": omp_ldflags,
        "sources": manifest,
    }

    flags_file = obj_dir / _BUILD_FLAGS_FINGERPRINT_NAME
    prev_fingerprint = None
    if flags_file.is_file():
        try:
            prev_fingerprint = json.loads(flags_file.read_text(encoding="utf-8"))
        except Exception:
            prev_fingerprint = None

    config_changed = prev_fingerprint != build_fingerprint
    effective_force = bool(force or config_changed)
    if config_changed:
        # Remove stale object files and old fingerprint so partial failure never leaves bad cache.
        flags_file.unlink(missing_ok=True)
        for old_obj in obj_dir.glob("*.o"):
            old_obj.unlink(missing_ok=True)

    headers = _header_deps(root)

    # 1. Core libmetal_ozaki_core.dylib (zero Accelerate linkage)
    core_strict = manifest["csrc_strict"]
    core_objs: list[Path] = []
    for rel in core_strict + manifest["csrc_rest"]:
        src = root / rel
        obj = obj_dir / (src.stem + ".o")
        core_objs.append(obj)
        if effective_force or not _is_up_to_date(obj, [src] + headers):
            flags = list(cflags_base)
            if rel in core_strict:
                flags.append("-ffp-contract=off")
            flags.extend(omp_cflags)
            _run_cmd([*cc_cmd, *flags, "-c", str(src), "-o", str(obj)], cwd=root)

    # SME instructions are emitted only by the Darwin arm64 assembly slice.
    for rel in manifest["sme_asm"]:
        src = root / rel
        obj = obj_dir / (src.stem + ".o")
        core_objs.append(obj)
        if effective_force or not _is_up_to_date(obj, [src]):
            _run_cmd([*cc_cmd, *archflags, *min_os_flags, "-c", str(src), "-o", str(obj)], cwd=root)

    lib_core = out_dir / "libmetal_ozaki_core.dylib"
    if effective_force or not _is_up_to_date(lib_core, core_objs):
        _run_cmd(
            [
                *cc_cmd, *archflags, *min_os_flags, "-shared", "-o", str(lib_core),
                *[str(o) for o in core_objs],
                "-ldl", "-lm", *ldflags_opt, *omp_ldflags,
                "-Wl,-install_name,@rpath/libmetal_ozaki_core.dylib",
            ],
            cwd=root,
        )

    # 2. Metal libmetal_ozaki.dylib (re-exports libmetal_ozaki_core.dylib, zero Accelerate linkage)
    metal_objs: list[Path] = []
    for rel in manifest["metal_objs"]:
        src = root / rel
        obj = obj_dir / (src.stem + ".o")
        metal_objs.append(obj)
        if effective_force or not _is_up_to_date(obj, [src] + headers):
            warnings = ["-Werror"] if rel in manifest["phase678_strict_objs"] else []
            _run_cmd(
                [
                    *cxx_cmd, *archflags, *min_os_flags, "-std=c++17", "-O3", "-ffp-contract=off",
                    "-Wall", "-Wextra", *warnings, "-fPIC", "-fobjc-arc",
                    "-I", str(root / "csrc/include"),
                    '-DOZAKI_DEFAULT_SHADER_DIR="csrc/metal/shaders"',
                    "-c", str(src), "-o", str(obj),
                ],
                cwd=root,
            )

    lib_metal = out_dir / "libmetal_ozaki.dylib"
    if effective_force or not _is_up_to_date(lib_metal, metal_objs + [lib_core]):
        _run_cmd(
            [
                *cxx_cmd, *archflags, *min_os_flags, "-shared", "-o", str(lib_metal),
                *[str(o) for o in metal_objs],
                f"-Wl,-reexport_library,{lib_core}",
                "-Wl,-rpath,@loader_path",
                "-framework", "Metal",
                "-framework", "Foundation",
                "-ldl", "-lm",
                "-Wl,-install_name,@rpath/libmetal_ozaki.dylib",
            ],
            cwd=root,
        )

    # 3. Optional DYLD_INTERPOSE libraries.
    interpose_lib_names = {
        "ozaki_interpose_accelerate": "libmetal_ozaki_interpose_accelerate",
        "ozaki_interpose_openblas": "libmetal_ozaki_interpose_openblas",
    }
    artifacts = {"libmetal_ozaki_core": lib_core, "libmetal_ozaki": lib_metal}
    for rel in manifest["interpose_sources"]:
        src = root / rel
        name = interpose_lib_names.get(src.stem, f"libmetal_{src.stem}")
        dylib = out_dir / f"{name}.dylib"
        artifacts[name] = dylib
        if effective_force or not _is_up_to_date(dylib, [src] + headers):
            frameworks = (
                ["-framework", "Accelerate"]
                if name == "libmetal_ozaki_interpose_accelerate"
                else []
            )
            _run_cmd(
                [
                    *cc_cmd, *archflags, *min_os_flags, "-std=c11", "-O3", "-ffp-contract=off",
                    "-Wall", "-Wextra", "-fPIC",
                    "-I", str(root / "csrc/include"),
                    "-shared", str(src), "-o", str(dylib),
                    *frameworks, "-ldl", "-lm",
                    f"-Wl,-install_name,@rpath/{dylib.name}",
                    "-Wl,-rpath,@loader_path",
                ],
                cwd=root,
            )

    flags_file.write_text(
        json.dumps(build_fingerprint, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    if native_dir is not None:
        stage_native_bundle(root, artifacts, native_dir)

    return artifacts


def stage_native_bundle(
    repo_root: Path,
    artifacts: dict[str, Path],
    native_dir: Path,
) -> Path:
    """Copy compiled dylibs, Metal shaders, and shared headers into `_native/`."""
    native_dir.mkdir(parents=True, exist_ok=True)
    shaders_dst = native_dir / "shaders"
    shaders_dst.mkdir(parents=True, exist_ok=True)

    for dylib in artifacts.values():
        shutil.copy2(dylib, native_dir / dylib.name)

    for shared_hdr in sorted((repo_root / "csrc/metal").glob("*shared*.h")):
        shutil.copy2(shared_hdr, native_dir / shared_hdr.name)

    shaders = sorted((repo_root / "csrc/metal/shaders").glob("*.metal"))
    shader_names = {src.name for src in shaders}
    for staged in shaders_dst.glob("*.metal"):
        if staged.name not in shader_names:
            staged.unlink()
    for metal_src in shaders:
        shutil.copy2(metal_src, shaders_dst / metal_src.name)

    return native_dir


def _purge_staged_mlx_extensions(repo_root: Path, pkg_dest_dir: Path) -> None:
    """Remove stale `_ozaki_mlx*.so` from staged build output when MLX build is skipped."""
    src_pkg_dir = (repo_root / "wrappers/python/metal_ozaki").resolve()
    if pkg_dest_dir.resolve() == src_pkg_dir or not pkg_dest_dir.is_dir():
        return
    for stale in pkg_dest_dir.glob("_ozaki_mlx*.so"):
        stale.unlink(missing_ok=True)


def maybe_build_mlx_extension(
    repo_root: Path,
    build_dir: Path,
    pkg_dest_dir: Path,
    *,
    force: bool = False,
) -> Path | None:
    """Optionally build the native C++/ObjC++ `_ozaki_mlx` nanobind extension via CMake.

    Triggered ONLY when `OZAKI_BUILD_MLX=1` is set explicitly or when `mlx`, `nanobind`,
    and `cmake` are all available. Never breaks default non-MLX builds.
    """
    raw_flag = os.environ.get("OZAKI_BUILD_MLX", "").strip().lower()
    if raw_flag in ("0", "false", "no", "off"):
        _purge_staged_mlx_extensions(repo_root, pkg_dest_dir)
        return None
    explicit = raw_flag in ("1", "true", "yes", "on")

    mlx_src_dir = repo_root / "extensions" / "mlx"
    if not (mlx_src_dir / "CMakeLists.txt").is_file():
        if explicit:
            raise RuntimeError(
                f"OZAKI_BUILD_MLX=1 requested, but {mlx_src_dir / 'CMakeLists.txt'} is missing."
            )
        _purge_staged_mlx_extensions(repo_root, pkg_dest_dir)
        return None

    cmake_bin = shutil.which("cmake")
    has_mlx = importlib.util.find_spec("mlx") is not None
    has_nanobind = importlib.util.find_spec("nanobind") is not None
    missing = [
        name
        for name, ok in (
            ("cmake", cmake_bin is not None),
            ("mlx", has_mlx),
            ("nanobind", has_nanobind),
        )
        if not ok
    ]
    if missing:
        if explicit:
            raise RuntimeError(
                f"OZAKI_BUILD_MLX=1 requested, but required build tool(s) are missing: "
                f"{', '.join(missing)}. A pip isolated build does not see MLX or nanobind "
                'installed in your environment. From the repository root, run '
                '`python -m pip install "setuptools>=68" wheel "mlx>=0.32.5" '
                '"nanobind>=2.4" cmake "numpy>=2.0" "scipy-openblas32>=0.3.28"`, then '
                '`OZAKI_BUILD_MLX=1 python -m pip install --no-build-isolation --no-deps ".[mlx]"`.'
            )
        _purge_staged_mlx_extensions(repo_root, pkg_dest_dir)
        return None

    deployment_target, _ = _resolve_deployment_target()
    cmake_build_dir = build_dir / "mlx_ext"
    target_stamp = cmake_build_dir / ".ozaki_deployment_target"
    prev_target = target_stamp.read_text(encoding="utf-8").strip() if target_stamp.is_file() else None
    if cmake_build_dir.exists() and (force or prev_target != (deployment_target or "")):
        shutil.rmtree(cmake_build_dir)
    cmake_build_dir.mkdir(parents=True, exist_ok=True)
    pkg_dest_dir.mkdir(parents=True, exist_ok=True)

    cmake_configure_cmd = [
        str(cmake_bin),
        "-S", str(mlx_src_dir),
        "-B", str(cmake_build_dir),
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DOZAKI_BUILD_DIR={build_dir}",
        f"-DOZAKI_MLX_INSTALL_DIR={pkg_dest_dir}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if deployment_target:
        cmake_configure_cmd.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={deployment_target}")

    try:
        _run_cmd(cmake_configure_cmd, cwd=repo_root)
        _run_cmd(
            [str(cmake_bin), "--build", str(cmake_build_dir), "--parallel"],
            cwd=repo_root,
        )
        _run_cmd(
            [str(cmake_bin), "--install", str(cmake_build_dir)],
            cwd=repo_root,
        )
    except RuntimeError as exc:
        if explicit:
            raise
        _purge_staged_mlx_extensions(repo_root, pkg_dest_dir)
        sys.stderr.write(
            f"[ozaki setup.py] Optional _ozaki_mlx CMake build skipped ({exc}); "
            "Python mx.custom_function fallback remains available.\n"
        )
        return None

    target_stamp.write_text((deployment_target or "") + "\n", encoding="utf-8")
    built = sorted(pkg_dest_dir.glob("_ozaki_mlx*.so"))
    return built[0] if built else None


def _import_bdist_wheel():
    """Import `bdist_wheel` from setuptools first (PEP 517 >=70.1), falling back to wheel."""
    try:
        from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel

        return _bdist_wheel
    except ImportError:
        pass
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

        return _bdist_wheel
    except ImportError:
        return None


def _build_cmdclass() -> tuple[type, dict[str, type]]:
    from setuptools import Distribution
    from setuptools.command.build_ext import build_ext
    from setuptools.command.build_py import build_py

    class OzakiDistribution(Distribution):
        def has_ext_modules(self) -> bool:
            return True

    class OzakiBuildExt(build_ext):
        def run(self) -> None:
            if self.inplace:
                pkg_dest = _REPO_ROOT / "wrappers/python/metal_ozaki"
            else:
                pkg_dest = Path(self.build_lib) / "metal_ozaki"
            _ensure_native_built_and_staged(self, pkg_dest)
            super().run()

    class OzakiBuildPy(build_py):
        def run(self) -> None:
            super().run()
            pkg_dest = Path(self.build_lib) / "metal_ozaki"
            # Setuptools copies current modules but can leave old modules in a reused build_lib.
            modules = {
                name for _, name, _ in self.find_package_modules("metal_ozaki", self.get_package_dir("metal_ozaki"))
            }
            for staged in pkg_dest.glob("*.py"):
                if staged.stem not in modules:
                    staged.unlink()
            _ensure_native_built_and_staged(self, pkg_dest)

    cmdclass: dict[str, type] = {
        "build_ext": OzakiBuildExt,
        "build_py": OzakiBuildPy,
    }

    _bdist_wheel = _import_bdist_wheel()
    if _bdist_wheel is not None:
        class OzakiBdistWheel(_bdist_wheel):
            def finalize_options(self) -> None:
                super().finalize_options()
                if sys.platform == "darwin":
                    _resolve_deployment_target()
                self.root_is_pure = False

            def get_tag(self) -> tuple[str, str, str]:
                py_tag, abi_tag, plat = super().get_tag()
                return _compute_wheel_tag(self, py_tag, abi_tag, plat)

        cmdclass["bdist_wheel"] = OzakiBdistWheel

    return OzakiDistribution, cmdclass


def _run_setuptools() -> None:
    from setuptools import setup

    distclass, cmdclass = _build_cmdclass()
    setup(
        distclass=distclass,
        cmdclass=cmdclass,
    )


if __name__ == "__main__":
    _run_setuptools()
