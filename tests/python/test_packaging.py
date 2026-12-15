"""Source distribution, portable wheels and native deployment targets."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import packaging.tags as tags
from packaging.utils import parse_wheel_filename
import pytest

from _binding_checks import load_setup

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS wheel tests")
ROOT = Path(__file__).resolve().parents[2]
DEPLOY = "MACOSX_DEPLOYMENT_TARGET"
LIBRARIES = {
    "libmetal_ozaki_core.dylib", "libmetal_ozaki.dylib",
    "libmetal_ozaki_interpose_accelerate.dylib", "libmetal_ozaki_interpose_openblas.dylib",
}


@pytest.fixture
def build(monkeypatch):
    for name in (DEPLOY, "MPFR_DIR", "GMP_DIR", "LIBOMP_DIR", "OZAKI_WHEEL_WITH_MPFR", "OZAKI_WHEEL_WITH_OMP"):
        monkeypatch.delenv(name, raising=False)
    return load_setup()


def test_source_manifest_and_entry_points():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    build_reqs = pyproject["build-system"]["requires"]
    assert any(r.startswith("setuptools") for r in build_reqs)
    assert any(r.startswith("wheel") for r in build_reqs)

    scripts = pyproject["project"]["scripts"]
    assert scripts["metal-ozaki-doctor"] == "metal_ozaki.cli:main_doctor"
    assert scripts["metal-ozaki-run"] == "metal_ozaki.cli:main_run"
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert any(d.startswith("mlx") for d in opt_deps["mlx"])
    assert any(d.startswith("nanobind") for d in opt_deps["mlx"])
    assert any(d.startswith("pytest") for d in opt_deps["dev"])

    manifest = (ROOT / "MANIFEST.in").read_text().splitlines()
    assert all("AGENTS.md" not in line for line in manifest)
    required = {
        "recursive-include csrc *", "recursive-include extensions/mlx *", "recursive-include examples *",
        "prune build", "prune archive", "prune tools", "prune wrappers/python/metal_ozaki/_native",
    }
    required.update(f"include {name}" for name in (
        "Makefile", "README.md", "README_zh-CN.md", "README_ja.md",
        "CITATION.cff", "build_manifest.json", "pyproject.toml", "setup.py",
    ))
    assert required <= set(manifest)
    assert "wrappers/python/metal_ozaki/_native/" in (ROOT / ".gitignore").read_text()


class Wheel:
    """Simulate the build directories available before bdist_wheel copies files."""

    def __init__(self, root):
        self.lib = root / "build_lib"
        self.native = self.lib / "metal_ozaki" / "_native"
        self.native.mkdir(parents=True)
        empty = root / "empty_bdist"
        empty.mkdir()
        self.bdist_dir = str(empty)

    def get_finalized_command(self, name):
        if name not in ("build_py", "build_ext"):
            raise KeyError(name)
        return SimpleNamespace(build_lib=str(self.lib))

    def tag(self, build, base="macosx_11_0_arm64"):
        return build._compute_wheel_tag(self, "cp312", "cp312", base)


def test_extension_selects_python_abi(build, tmp_path):
    wheel = Wheel(tmp_path)
    base = "macosx_15_0_arm64"
    assert wheel.tag(build, base) == ("py3", "none", base)
    (wheel.native.parent / "_ozaki_mlx.cpython-312-darwin.so").touch()
    assert wheel.tag(build, base) == ("cp312", "cp312", base)
    if importlib.util.find_spec("setuptools") is not None:
        distribution, commands = build._build_cmdclass()
        if "bdist_wheel" in commands:
            dist = distribution({"name": "metal-ozaki-fp64", "version": "2.0.0"})
            dist.cmdclass = commands
            cmd = commands["bdist_wheel"](dist)
            cmd.bdist_dir = wheel.bdist_dir
            for name in ("build_py", "build_ext"):
                sub = dist.get_command_obj(name)
                sub.build_lib = str(wheel.lib)
                sub.ensure_finalized()
            cmd.ensure_finalized()
            py, abi, _ = cmd.get_tag()
            assert py != "py3" and abi != "none"


def test_build_py_and_build_ext_compile_and_stage_once(build, tmp_path, monkeypatch):
    lib, temp = tmp_path / "lib", tmp_path / "temp"
    dist = SimpleNamespace()
    builds, stages = [], []

    def compile_native(repo, dest, **kwargs):
        builds.append(dest)
        return {name: dest / name for name in LIBRARIES}

    def stage(repo, files, dest):
        assert set(files) == LIBRARIES
        stages.append(dest)
        return dest

    monkeypatch.setattr(build, "build_native_libraries", compile_native)
    monkeypatch.setattr(build, "stage_native_bundle", stage)
    monkeypatch.setattr(build, "maybe_build_mlx_extension", lambda *a, **kw: None)
    for _ in range(2):
        cmd = SimpleNamespace(distribution=dist, build_lib=str(lib), build_temp=str(temp), force=False)
        build._ensure_native_built_and_staged(cmd, lib / "metal_ozaki")
    assert len(builds) == 1 and builds[0].is_relative_to(temp.resolve())
    assert stages == [lib / "metal_ozaki" / "_native"]


def test_reused_wheel_stage_drops_retired_python_modules(tmp_path, monkeypatch):
    """A second build in an old build_lib must not reinstall removed Python modules."""
    pytest.importorskip("setuptools")
    setup = load_setup()
    monkeypatch.setattr(setup, "_ensure_native_built_and_staged", lambda cmd, dest: None)
    monkeypatch.chdir(tmp_path)
    source = Path("src/metal_ozaki")
    staged = Path("stage/metal_ozaki")
    source.mkdir(parents=True)
    staged.mkdir(parents=True)
    for module in (ROOT / "wrappers/python/metal_ozaki").glob("*.py"):
        shutil.copy2(module, source)
    for name in ("api.py", "_oracle.py", "_lib.py", "mxp.py"):
        (staged / name).write_text("raise ImportError('retired module')")
    distribution, commands = setup._build_cmdclass()
    dist = distribution({
        "name": "metal-ozaki-fp64", "version": "2.0.0", "script_name": "setup.py",
        "packages": ["metal_ozaki"], "package_dir": {"": "src"}, "include_package_data": False,
    })
    dist.cmdclass = commands
    build_py = dist.get_command_obj("build_py")
    build_py.build_lib = str(staged.parent)
    build_py.ensure_finalized()
    build_py.run()
    assert {p.name for p in staged.glob("*.py")} == {
        "__init__.py", "_abi.py", "_validation.py", "cli.py", "linalg.py", "mlx_ext.py",
    }



def _fake_cmake(build, patch):
    patch.setattr(build.shutil, "which", lambda name: "/usr/bin/cmake" if name == "cmake" else None)
    patch.setattr(build.importlib.util, "find_spec", lambda name: object())
    patch.delenv("OZAKI_BUILD_MLX", raising=False)


@pytest.mark.parametrize("disabled", [True, False])
def test_staging_discards_stale_optional_extension(build, monkeypatch, tmp_path, disabled):
    staged = tmp_path / "staged" / "metal_ozaki"
    staged.mkdir(parents=True)
    stale = staged / "_ozaki_mlx.cpython-312-darwin.so"
    stale.write_bytes(b"stale")
    calls = []

    def fail(cmd, *args, **kwargs):
        calls.append(cmd)
        raise RuntimeError("cmake fail 71")

    if disabled:
        monkeypatch.setenv("OZAKI_BUILD_MLX", "0")
    else:
        _fake_cmake(build, monkeypatch)
    monkeypatch.setattr(build, "_run_cmd", fail)
    assert build.maybe_build_mlx_extension(ROOT, tmp_path / "build", staged) is None
    assert bool(calls) == (not disabled)
    assert not stale.exists()


def test_compiler_command_and_deployment_flags(build, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("CC", "ccache clang")
    monkeypatch.setenv("CXX", "")
    monkeypatch.setattr(build, "_run_cmd", lambda cmd, cwd: calls.append(list(cmd)))
    build.build_native_libraries(ROOT, tmp_path / "split", force=True)
    assert any(cmd[:2] == ["ccache", "clang"] for cmd in calls)
    assert any(cmd[0] == "clang++" for cmd in calls)

    monkeypatch.setenv(DEPLOY, "26.0")
    calls.clear()
    build.build_native_libraries(ROOT, tmp_path / "target", force=True)
    assert len(calls) >= 6
    for cmd in calls:
        assert "-mmacosx-version-min=26.0" in cmd
    calls.clear()
    _fake_cmake(build, monkeypatch)
    build.maybe_build_mlx_extension(ROOT, tmp_path / "target", tmp_path / "pkg", force=True)
    assert "-DCMAKE_OSX_DEPLOYMENT_TARGET=26.0" in calls[0]


def test_deployment_target_parsing(build, tmp_path, monkeypatch):
    for raw, value in (("26", "26.0"), ("26.0", "26.0"), ("27.0.0", "27.0"), ("10.15", "10.15")):
        monkeypatch.setenv(DEPLOY, raw)
        assert build._resolve_deployment_target() == (value, True)
    monkeypatch.setenv(DEPLOY, "invalid-ver")
    with pytest.raises(ValueError):
        build._resolve_deployment_target()
    wheel = Wheel(tmp_path)
    (wheel.native / "libmetal_ozaki.dylib").write_bytes(_make_synthetic_macho64((27, 0, 0)))
    for bad in ("27.2", "15.2.1", "27.0.1", "11.1"):
        monkeypatch.setenv(DEPLOY, bad)
        with pytest.raises(ValueError, match="<major>_0"):
            build._resolve_deployment_target()
        with pytest.raises(ValueError, match="<major>_0"):
            wheel.tag(build, "macosx_27_0_arm64")
        with pytest.raises(ValueError, match="<major>_0"):
            build.build_native_libraries(ROOT, tmp_path / bad, force=True)
        assert not (tmp_path / bad).exists()


def _parse_otool_minos(dylib):
    """Read minimum OS versions independently of the wheel builder."""
    lines = subprocess.check_output(["otool", "-l", str(dylib)], text=True).splitlines()
    fields = {"cmd LC_BUILD_VERSION": "minos ", "cmd LC_VERSION_MIN_MACOSX": "version "}
    for idx, line in enumerate(lines):
        field = fields.get(line.strip())
        if field:
            for part in lines[idx + 1:idx + 8]:
                if part.strip().startswith(field):
                    numbers = [int(n) for n in part.split()[1].split(".")]
                    return tuple((numbers + [0, 0])[:3])
    raise AssertionError(f"No minimum OS version in {dylib}")



def _make_synthetic_macho64(minos: tuple[int, int, int]) -> bytes:
    """Construct a minimal valid 64-bit little-endian Mach-O header carrying `LC_BUILD_VERSION`."""
    import struct

    packed_minos = (minos[0] << 16) | (minos[1] << 8) | minos[2]
    # mach_header_64 (32B): magic, cputype, cpusubtype, filetype, ncmds=1, sizeofcmds=24, flags, reserved
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, 1, 24, 0, 0)
    # build_version_command (24B): cmd=LC_BUILD_VERSION(0x32), cmdsize=24, platform=1(macOS), minos, sdk, ntools=0
    lc = struct.pack("<IIIIII", 0x32, 24, 1, packed_minos, packed_minos, 0)
    return hdr + lc

def _wheel_tags(tag):
    name = "metal_ozaki_fp64-2.0.0-" + "-".join(tag) + ".whl"
    return parse_wheel_filename(name)[3]


def _check_installable(build, tag, minimum):
    assert _wheel_tags(tag) & set(tags.sys_tags())
    platform = build._MACOSX_PLAT_RE.match(tag[2])
    assert platform is not None
    major, minor = int(platform[1]), int(platform[2])
    assert major < 11 or minor == 0
    assert (major, minor, 0) >= minimum


def test_wheel_covers_bundled_native_minimum(build, monkeypatch, tmp_path):
    host = build._parse_version_tuple(build._resolve_deployment_target()[0])
    wheel = Wheel(tmp_path)
    lib = wheel.native / "libmetal_ozaki.dylib"
    assert not (_wheel_tags(("py3", "none", "macosx_27_2_arm64")) & set(tags.sys_tags()))
    # macOS 11 and newer distribute whole-major tags. If any binary
    # requires a later minor or patch, round up to the next viable tag.
    for minimum, target, base, expected in (
        ((27, 0, 0), "27.0", "11_0_arm64", "27_0_arm64"),
        ((10, 15, 0), "10.15", "10_14_x86_64", "10_15_x86_64"),
        ((27, 2, 0), None, "27_0_arm64", "28_0_arm64"),
        ((27, 2, 0), "26.0", "26_0_arm64", "28_0_arm64"),
        ((26, 1, 3), None, "26_0_arm64", "27_0_arm64"),
    ):
        lib.write_bytes(_make_synthetic_macho64(minimum))
        if target:
            monkeypatch.setenv(DEPLOY, target)
        else:
            monkeypatch.delenv(DEPLOY, raising=False)
        actual = wheel.tag(build, f"macosx_{base}")
        assert actual == ("py3", "none", f"macosx_{expected}")
        if host >= (27, 0, 0) and expected == "27_0_arm64":
            _check_installable(build, actual, minimum)
    assert "macosx_28_0_arm64" in set(tags.mac_platforms((28, 0), "arm64"))


def _check_binary_versions(build, wheel, minimum, bases):
    for name in LIBRARIES:
        binary = wheel.native / name
        assert build._read_macho_minos(binary) == _parse_otool_minos(binary) == minimum
    for base in bases:
        tag = wheel.tag(build, f"macosx_{base}_0_arm64")
        assert tag == ("py3", "none", f"macosx_{minimum[0]}_{minimum[1]}_arm64")
        _check_installable(build, tag, minimum)


def test_live_portable_wheel_and_flag_changes(build, tmp_path, monkeypatch):
    """Build once by default, then exercise cache invalidation in that same directory."""
    wheel = Wheel(tmp_path)
    native = wheel.native
    shader_dir = ROOT / "csrc/metal/shaders"
    stale = native / "shaders" / "ozaki_batched_proto.metal"
    stale.parent.mkdir()
    stale.touch()
    stale.with_suffix(".metal.h").touch()
    work = tmp_path / "live_build"

    def rebuild(*, force=False, omp=False):
        artifacts = build.build_native_libraries(ROOT, work, native, force=force)
        assert len(artifacts) == 4 and {p.name for p in artifacts.values()} == LIBRARIES
        flags = json.loads((work / "obj_pkg/.ozaki_build_flags.json").read_text())
        params = "csrc/metal/shaders/ozaki_fastmm_params.metal.h"
        assert flags["headers"][params] == sha256((ROOT / params).read_bytes()).hexdigest()
        for name in LIBRARIES:
            links = subprocess.check_output(["otool", "-L", str(native / name)], text=True)
            assert "libmpfr" not in links and "libgmp" not in links
            if name != "libmetal_ozaki_interpose_accelerate.dylib":
                assert "Accelerate" not in links
            if not omp:
                assert "/opt/homebrew/" not in links and "libomp" not in links
            elif name == "libmetal_ozaki_core.dylib":
                assert "libomp" in links

    default, explicit = build._resolve_deployment_target()
    assert default and not explicit
    version = build._parse_version_tuple(default)
    if version[0] >= 11:
        assert version[1:] == (0, 0)
    rebuild(force=True)
    _check_binary_versions(build, wheel, version, [11])
    for header in ("ozaki_metal_shared.h", "ozaki_metal_zgemm_shared.h"):
        assert (native / header).read_bytes() == (shader_dir.parent / header).read_bytes()
    expected = {src.name: src.read_bytes() for src in shader_dir.iterdir()
                if src.name.endswith((".metal", ".metal.h"))}
    assert {"ozaki_gemm_mpp.metal", "ozaki_crt.metal", "ozaki_crt_high_s.metal", "ozaki_batched.metal"} <= expected.keys()
    assert any(name.endswith(".metal.h") for name in expected)
    assert {p.name: p.read_bytes() for p in stale.parent.iterdir()} == expected

    # Even a stale MPFR flag must never turn a runtime wheel into an oracle build.
    brew = Path("/opt/homebrew/opt")
    mpfr = (brew / "mpfr").is_dir() and (brew / "gmp").is_dir()
    omp = (brew / "libomp").is_dir()
    if mpfr or omp:
        with monkeypatch.context() as patch:
            if mpfr:
                patch.setenv("OZAKI_WHEEL_WITH_MPFR", "1")
            if omp:
                patch.setenv("OZAKI_WHEEL_WITH_OMP", "1")
            rebuild(omp=omp)
        rebuild()
        _check_binary_versions(build, wheel, version, [11])

    monkeypatch.setenv(DEPLOY, "26.0")
    rebuild()
    _check_binary_versions(build, wheel, (26, 0, 0), [11, 27])
