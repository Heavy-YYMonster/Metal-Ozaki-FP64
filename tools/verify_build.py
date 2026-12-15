"""Build cleanup and independent correctness checks used by Make."""

import argparse
import ast
import errno
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


ACCELERATE_EXCEPTIONS = {"libmetal_ozaki_interpose_accelerate.dylib"}
C_NON_CODE = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.DOTALL
)
HOME_PATH = re.compile(rb"/(?:Users|home)/[a-zA-Z0-9._-]+/")
GENERATED_DIRS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "archive", "build", "dist", "local-audits", ".idea", ".vscode",
}
GENERATED_DIR_SUFFIXES = (".dSYM", ".egg-info")
GENERATED_FILE_SUFFIXES = (
    ".o", ".a", ".dylib", ".so", ".air", ".metallib", ".pyc", ".pyo",
    ".pdf", ".bin", ".npy", ".npz", ".lock",
    ".aux", ".log", ".fls", ".fdb_latexmk", ".out", ".synctex.gz", ".blg", ".toc",
    ".DS_Store", ".swp", ".swo",
)


def clean_build_dir(build_dir, outputs):
    if build_dir.is_symlink():
        raise ValueError(f"BUILD_DIR is a symlink: {build_dir}")
    root = build_dir.resolve()
    repo = Path.cwd().resolve()
    if root == repo or root in repo.parents:
        raise ValueError(f"BUILD_DIR contains the source tree: {root}")
    paths = [root / output for output in outputs]
    for path in paths:
        if root not in path.parents or path.parent.resolve() != path.parent:
            raise ValueError(f"Output path escapes BUILD_DIR: {path}")
        if path.is_dir() and not path.is_symlink():
            raise ValueError(f"Expected a build output file: {path}")
    for path in paths:
        path.unlink(missing_ok=True)
    directories = {root}
    for path in paths:
        directories.update(p for p in path.parents if root in p.parents)
    for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise


def verify_linkage(binaries):
    for binary in binaries:
        links = subprocess.check_output(["otool", "-L", str(binary)], text=True)
        # The first line names the inspected binary. Only indented lines list dependencies.
        links_accelerate = any(
            line.startswith("\t") and "/Accelerate.framework/" in line
            for line in links.splitlines()
        )
        if links_accelerate != (binary.name in ACCELERATE_EXCEPTIONS):
            raise ValueError(f"Unexpected Accelerate linkage for {binary}:\n{links}")
    print(f"Linkage verified for {len(binaries)} Mach-O files", flush=True)


def reject_json_constant(token):
    raise ValueError(f"Invalid JSON number {token}")


def git_tree_root():
    if not Path(".git").exists():
        return False
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
    )
    return result.returncode == 0 and Path(result.stdout.rstrip("\n")).resolve() == Path.cwd().resolve()


def verify_shader(path):
    code = C_NON_CODE.sub(lambda m: " " + "\n" * m[0].count("\n"), path.read_text())
    # The only supported mulhi is the 32-bit quotient estimate in modular reduction.
    # Match the typed parameters and first statement together, before any shadowing.
    reduction = r"\buint\s+\w+\s*\(\s*uint\s+x\s*,\s*uint\s+m\s*,\s*uint\s+reciprocal\s*\)"
    reduction += r"\s*\{\s*uint\s+r\s*=\s*x\s*-\s*mulhi\s*\(\s*x\s*,\s*reciprocal\s*\)"
    code = re.sub(reduction, lambda m: m[0].replace("mulhi", "u32_high"), code)
    invalid = re.search(r"\b(?:double|exp2|mulhi)\b|\bfast\s*::", code)
    if invalid:
        line = code.count("\n", 0, invalid.start()) + 1
        raise ValueError(f"{path}:{line}: {invalid[0]} token in Metal source")


def export_paths(build_dir, start=Path(".")):
    excluded = {
        build_dir.resolve(),
        Path("results/raw").resolve(),
        Path("wrappers/python/metal_ozaki/_native").resolve(),
    }
    for directory, names, files in os.walk(start):
        root = Path(directory)
        absolute_root = root.resolve()
        names[:] = [
            name for name in names
            if name not in GENERATED_DIRS
            and not name.endswith(GENERATED_DIR_SUFFIXES)
            and absolute_root / name not in excluded
        ]
        for name in files:
            if not name.endswith(GENERATED_FILE_SUFFIXES):
                yield root / name


def verify_sources(build_dir):
    wrappers = Path("wrappers/python/metal_ozaki")
    for path in sorted(export_paths(build_dir, wrappers)):
        if path.suffix != ".py" or path.is_symlink():
            continue
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Assert):
                raise ValueError(f"{path}:{node.lineno}: runtime validation uses assert")

    shaders = Path("csrc/metal/shaders")
    shader_sources = sorted(
        path for path in export_paths(build_dir, shaders)
        if path.name.endswith((".metal", ".metal.h")) and not path.is_symlink()
    )
    # These shared ABI headers are inlined before Metal compilation.
    shader_sources.extend(shaders.parent / name for name in (
        "ozaki_metal_shared.h", "ozaki_metal_zgemm_shared.h",
    ))
    for path in shader_sources:
        verify_shader(path)

    in_git = git_tree_root()
    if in_git:
        tracked = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0")
        paths = (Path(os.fsdecode(name)) for name in filter(None, tracked))
    else:
        print("Git-only checks skipped (tracked PDFs and git diff --check): no checkout at the source root",
              flush=True)
        paths = export_paths(build_dir)
    for path in paths:
        if path.parts[0] == "archive":
            continue
        if path.suffix.lower() == ".pdf":
            if in_git:
                raise ValueError(f"Tracked PDF: {path}")
            continue
        if not path.is_file() or path.is_symlink():
            continue
        content = path.read_bytes()
        if b"\0" not in content and HOME_PATH.search(content):
            raise ValueError(f"Absolute home path in {path}")
        if path.suffix.lower() == ".json":
            try:
                json.loads(content, parse_constant=reject_json_constant)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    if in_git:
        subprocess.run(["git", "diff", "--check", "--", ".", ":(exclude)archive"], check=True)
        subprocess.run(["git", "diff", "--cached", "--check", "--", ".", ":(exclude)archive"], check=True)
    scope = "tracked checkout" if in_git else "exported tree"
    print(f"Source checks passed for {len(shader_sources)} Metal sources and {scope} hygiene", flush=True)


def verify_native(args):
    cpu_tests = ["test_core", "test_cpu_blas", "test_interpose"]
    sanitizer_tests = args.suites
    expected = {p.stem for p in Path("tests/c").glob("test_*") if p.suffix in (".c", ".cpp", ".mm")}
    if set(sanitizer_tests) != expected or len(sanitizer_tests) != len(expected):
        raise ValueError("Makefile native suites do not match tests/c/")
    # Use new artifact directories and a separate Make invocation for each configuration.
    env = os.environ.copy()
    for option in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES"):
        env.pop(option, None)
    if args.openblas and not env.get("OPENBLAS_DYLIB"):
        env["OPENBLAS_DYLIB"] = args.openblas
    with TemporaryDirectory(prefix="ozaki-verify-") as temp:
        for label, sanitizer, tests in (
            ("no-MPFR", "", cpu_tests),
            ("ASan+UBSan", "address,undefined", sanitizer_tests),
            ("TSan", "thread", sanitizer_tests),
        ):
            print(f"=== {label} ===", flush=True)
            native_dir = Path(temp) / label
            native_env = {**env, "OZAKI_BUILD_DIR": str(native_dir)}
            flags = ""
            options = [f"BUILD_DIR={native_dir}", "MPFR_DIR=", f"PYTHON={args.python}"]
            if sanitizer:
                flags = f" -g -fno-omit-frame-pointer -fsanitize={sanitizer}"
                options.append("LIBOMP_DIR=")
                for key in ("ASAN_OPTIONS", "UBSAN_OPTIONS", "TSAN_OPTIONS"):
                    existing = native_env.get(key)
                    native_env[key] = f"{existing}:halt_on_error=1" if existing else "halt_on_error=1"
            binaries = [native_dir / name for name in tests]
            interposer = native_dir / "libmetal_ozaki_interpose_openblas.dylib"
            subprocess.run(
                [args.make, f"-j{args.jobs}", *options, f"CC={args.cc}{flags}",
                 f"CXX={args.cxx}{flags}", *binaries, interposer],
                env=native_env, check=True,
            )
            verify_linkage([*binaries, interposer])
            for binary in binaries:
                if binary.name == "test_core":
                    result = subprocess.run([binary], env=native_env, stdout=subprocess.PIPE, text=True)
                    print(result.stdout, end="", flush=True)
                    result.check_returncode()
                    if not re.search(r"^version=.+, mpfr=0,", result.stdout, re.MULTILINE):
                        raise ValueError(f"{label}: C11 core did not report mpfr=0")
                else:
                    subprocess.run([binary], env=native_env, check=True)
            print(f"{label} passed ({len(binaries)} native tests)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("clean")
    clean.add_argument("directory", type=Path)
    clean.add_argument("outputs", nargs="+")
    linkage = commands.add_parser("linkage")
    linkage.add_argument("binaries", type=Path, nargs="+")
    sources = commands.add_parser("sources")
    sources.add_argument("--build-dir", type=Path, default=Path("build"))
    native = commands.add_parser("native")
    native.add_argument("--suites", nargs="+", required=True)
    native.add_argument("--make", required=True)
    native.add_argument("--jobs", type=int, required=True)
    native.add_argument("--cc", required=True)
    native.add_argument("--cxx", required=True)
    native.add_argument("--python", required=True)
    native.add_argument("--openblas", default="")
    args = parser.parse_args()
    try:
        if args.command == "clean":
            clean_build_dir(args.directory, args.outputs)
        elif args.command == "linkage":
            verify_linkage(args.binaries)
        elif args.command == "sources":
            verify_sources(args.build_dir)
        else:
            verify_native(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")


if __name__ == "__main__":
    main()
