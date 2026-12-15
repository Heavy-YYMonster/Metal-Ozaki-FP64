"""Check the build graph from an empty, isolated output directory."""

import ast
import json
import os
import shlex
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = {
    "libmetal_ozaki_core.dylib",
    "libmetal_ozaki.dylib",
    "libmetal_ozaki_interpose_accelerate.dylib",
    "libmetal_ozaki_interpose_openblas.dylib",
}


def run_make(build_dir, *args, cwd=ROOT):
    env = os.environ.copy()
    for option in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES"):
        env.pop(option, None)
    return subprocess.run(
        ["make", f"BUILD_DIR={build_dir}", *args], cwd=cwd, env=env,
        capture_output=True, text=True,
    )


def dry_run(build_dir, *targets):
    result = run_make(build_dir, "-n", *targets)
    assert result.returncode == 0, result.stderr
    assert not build_dir.exists()
    return result.stdout


@pytest.mark.parametrize("targets", [(), ("build",)])
def test_default_build_only_outputs_production_libraries(tmp_path, targets):
    build_dir = tmp_path / "build"
    output = dry_run(build_dir, *targets)
    compiled = {Path(path) for path in re.findall(r" -o (\S+)", output)}
    assert {path.name for path in compiled if path.parent == build_dir} == PRODUCTION
    assert " -DOZAKI_ENABLE_TEST_HOOKS" not in output
    assert "ar rcs" not in output
    assert "tests/c/oracle/" not in output and "OZAKI_HAVE_MPFR" not in output and "-lmpfr" not in output


def test_validation_targets_keep_native_prerequisites(tmp_path):
    build_dir = tmp_path / "build"
    full_test = dry_run(build_dir, "test")
    for fixture in ("test_quantized", "test_metal_compile", "test_solver"):
        assert f" -o {build_dir / fixture} " in full_test
    assert "benchmarks/" not in full_test
    assert "libmetal_ozaki_oracle.a" in full_test and "libmetal_ozaki_oracle.dylib" in full_test
    assert "for suite in " in full_test

    check = dry_run(build_dir, "check")
    assert " -O -m pytest " in check
    assert "/test_core" in check
    assert f"{build_dir / 'test_crt'} || status=" in check
    assert "Metal CRT check skipped (no Metal device)" in check
    assert f"{build_dir / 'libmetal_ozaki.dylib'}" not in check
    assert " -DOZAKI_ENABLE_TEST_HOOKS" not in check
    for graph in (check, dry_run(build_dir, str(build_dir / "test_soft_fp64"))):
        assert "libmetal_ozaki.a" not in graph
        assert re.findall(r"-c csrc/metal/(\w+)\.mm", graph) == ["ozaki_metal_compile"]

    verify = dry_run(build_dir, "verify")
    assert f' -o {build_dir / "test_quantized"} ' in verify
    assert " -O -m pytest -v" in verify
    assert "tools/verify_build.py linkage " in verify
    assert "tools/verify_build.py native " in verify

    bench = dry_run(build_dir, "bench", "BENCH_ARGS=--long")
    assert f'PYTHONPATH=wrappers/python:tools/bench OZAKI_BUILD_DIR="{build_dir}"' in bench
    assert "-m bench_v2 --long" in bench


def test_clean_preserves_unrelated_files_and_rejects_source_dir(tmp_path):
    project = tmp_path / "project"
    (project / "tools").mkdir(parents=True)
    for name in ("Makefile", "build_manifest.json", "tools/verify_build.py"):
        shutil.copyfile(ROOT / name, project / name)
    build_dir = project / "build"
    build_dir.mkdir()
    known_output = build_dir / "libmetal_ozaki_core.dylib"
    known_output.touch()
    unrelated = build_dir / "notes.txt"
    unrelated.write_text("preserve\n")

    result = run_make(build_dir, "clean", cwd=project)
    assert result.returncode == 0, result.stderr
    assert not known_output.exists()
    assert unrelated.read_text() == "preserve\n"

    result = run_make(project, "clean", cwd=project)
    assert result.returncode != 0
    assert "BUILD_DIR contains the source tree" in result.stderr

    known_output.touch()
    result = subprocess.run(
        [sys.executable, "tools/verify_build.py", "clean", str(build_dir),
         known_output.name, "../Makefile"],
        cwd=project, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Output path escapes BUILD_DIR" in result.stderr
    assert known_output.is_file()
    assert (project / "Makefile").read_bytes() == (ROOT / "Makefile").read_bytes()


@pytest.mark.parametrize("nested_in_git", [False, True])
def test_sources_validate_exports_without_using_parent_git(tmp_path, nested_in_git):
    if nested_in_git:
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    export_dir = tmp_path / "export"
    metal = export_dir / "csrc/metal"
    metal.mkdir(parents=True)
    for name in ("ozaki_metal_shared.h", "ozaki_metal_zgemm_shared.h"):
        (metal / name).write_text("// minimal shared header\n")

    custom_build = export_dir / "custom-build"
    for generated in (custom_build, export_dir / ".venv", export_dir / "archive"):
        generated.mkdir()
        (generated / "ignored.json").write_text("NaN")
    command = [
        sys.executable, str(ROOT / "tools/verify_build.py"), "sources",
        "--build-dir", str(custom_build),
    ]
    result = subprocess.run(command, cwd=export_dir, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Git-only checks skipped" in result.stdout
    assert "exported tree hygiene" in result.stdout

    header = metal / "ozaki_metal_zgemm_shared.h"
    for expr in ("double", "exp2(x)", "fast :: sin(x)", "mulhi(x, reciprocal)"):
        header.write_text(f"// double\nulong x, reciprocal;\n{expr};\n")
        result = subprocess.run(command, cwd=export_dir, capture_output=True, text=True)
        assert result.returncode != 0
        assert f"{header.name}:3:" in result.stderr and "token in Metal source" in result.stderr
    header.write_text("// minimal shared header\n")

    (export_dir / "data.json").write_text("NaN")
    result = subprocess.run(command, cwd=export_dir, capture_output=True, text=True)
    assert result.returncode != 0
    assert "data.json: Invalid JSON number NaN" in result.stderr


def test_sdists_include_clean_helper_after_pruning_other_tools():
    manifests = [ROOT / "MANIFEST.in"]
    overlay = ROOT / "release/overlay/MANIFEST.in"
    if overlay.is_file():
        manifests.append(overlay)
    for manifest in manifests:
        lines = manifest.read_text().splitlines()
        assert lines.index("prune tools") < lines.index("include tools/verify_build.py")


@pytest.mark.parametrize("rel_path", [
    str(p.relative_to(ROOT))
    for directory in ("wrappers/python/metal_ozaki", "tools/bench", "tools")
    for p in sorted((ROOT / directory).glob("*.py"))
])
def test_no_bare_asserts_in_production_python(rel_path: str):
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"Bare assert found in {rel_path} at lines {asserts}"


def test_build_manifest_matches_default_make_sources_and_flags():
    manifest = json.loads((ROOT / "build_manifest.json").read_text(encoding="utf-8"))
    groups = {"csrc_strict", "sme_asm", "metal_objs", "interpose_sources"}
    assert set(manifest) == groups | {"metal_test_hooks"}
    expected = {path for group in groups for path in manifest[group]}
    assert len(expected) == sum(len(manifest[group]) for group in groups)
    hooks = manifest["metal_test_hooks"]
    assert sorted(hooks) == sorted(str(p.relative_to(ROOT))
                                   for p in (ROOT / "tests/c").glob("ozaki_hooks_*.mm"))
    assert not expected.intersection(hooks)
    assert set(manifest["metal_objs"]) == {
        str(p.relative_to(ROOT)) for p in (ROOT / "csrc/metal").glob("*.mm")
    }

    output = subprocess.check_output(["make", "-Bn", "all"], cwd=ROOT, text=True)
    assert "archive/" not in output and "tools/bench/" not in output
    compiled = {}
    for line in output.splitlines():
        if not line.startswith(("clang ", "clang++ ")):
            continue
        argv = shlex.split(line)
        if "-DOZAKI_ENABLE_TEST_HOOKS" in argv or "-DOZAKI_SME_ABI_TEST" in argv:
            continue
        for source in argv:
            if source.startswith("csrc/") and Path(source).suffix in {".c", ".S", ".mm"}:
                assert source not in compiled
                compiled[source] = argv

    assert set(compiled) == expected
    for path in manifest["csrc_strict"] + manifest["metal_objs"] + manifest["interpose_sources"]:
        assert "-ffp-contract=off" in compiled[path], path
    assert {path for path in manifest["metal_objs"] if "-Werror" in compiled[path]} == set(manifest["metal_objs"])
