"""Regression tests for atomic staging and validation in scripts/export_release.py."""

from __future__ import annotations

import errno
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tarfile
import threading
import xml.etree.ElementTree as ET

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPORT_SCRIPT = _REPO_ROOT / "scripts" / "export_release.py"

pytestmark = pytest.mark.skipif(
    not _EXPORT_SCRIPT.is_file(),
    reason="scripts/export_release.py is excluded from exported public trees",
)


def _load_export_module():
    spec = importlib.util.spec_from_file_location("ozaki_export_release_test", _EXPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_synthetic_repo(repo_dir: Path, *, include_extra_pdf: bool = False) -> None:
    """Create a minimal committed git repo satisfying scripts/export_release.py rules."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "Test Author")
    _git(repo_dir, "config", "user.email", "test@example.com")

    files: dict[str, bytes] = {
        "AGENTS.md": b"# Internal governance\n",
        "release/EXPORT_EXCLUDE": b"AGENTS.md\nrelease/\n",
        "release/overlay/MANIFEST.in": b"recursive-include wrappers/python/metal_ozaki *.py\n",
        "CITATION.cff": b"cff-version: 1.2.0\ntitle: Metal-Ozaki-FP64\n",
        "LICENSE": b"Apache License, Version 2.0\n",
        "MANIFEST.in": b"include AGENTS.md\nrecursive-include wrappers/python/metal_ozaki *.py\n",
        "README.md": b"# Metal-Ozaki-FP64\n\nClean overview.\n",
        "README_zh-CN.md": b"# Metal-Ozaki-FP64\n\nOverview.\n",
        "docs/evaluation_contract.md": b"# Evaluation Contract\n\nMetrics.\n",
        "examples/quickstart.py": b"import metal_ozaki\n",
        "examples/quickstart_c.c": b"int main(void) { return 0; }\n",
        "paper/arxiv/README.md": b"# arXiv Package\n",
        "paper/arxiv/main.bbl": b"\\begin{thebibliography}{1}\\end{thebibliography}\n",
        "paper/arxiv/main.tex": b"\\documentclass{article}\\begin{document}Hi\\end{document}\n",
        "paper/arxiv/refs.bib": b"@article{ref1, title={Test}}\n",
        "pyproject.toml": b"[project]\nname = 'metal-ozaki-fp64'\n",
        "results/figures/demo.svg": b'<svg xmlns="http://www.w3.org/2000/svg"></svg>\n',
        "wrappers/python/metal_ozaki/__init__.py": b"__version__ = '1.2.0'\n",
    }
    if include_extra_pdf:
        files["paper/unexpected_extra.pdf"] = b"%PDF-1.7\n% forbidden extra\n"

    for rel, content in files.items():
        dst = repo_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)

    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "synthetic release fixture")


def _leftover_staging_entries(parent: Path) -> list[str]:
    return [
        p.name
        for p in parent.iterdir()
        if ".staging-" in p.name or ".backup-" in p.name
    ]


def test_export_release_clean_pass_and_atomic_replace_on_valid_tree(tmp_path: Path) -> None:
    """Valid tree exports cleanly, creates arXiv tarball, and --clean replaces existing output."""
    out_parent = tmp_path / "out_parent"
    out_parent.mkdir()
    out_dir = out_parent / "public_export"
    tar_path = out_parent / "arxiv_src.tar.gz"

    proc = subprocess.run(
        [
            sys.executable,
            str(_EXPORT_SCRIPT),
            "--ref",
            "HEAD",
            "--arxiv-tar",
            str(tar_path),
            str(out_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert (out_dir / "README.md").is_file()
    assert (out_dir / "wrappers" / "python" / "metal_ozaki" / "__init__.py").is_file()
    assert not (out_dir / "AGENTS.md").exists()
    assert not (out_dir / "scripts" / "export_release.py").exists()
    assert tar_path.is_file()
    head_fig_paths = [
        line.removeprefix("paper/arxiv/")
        for line in _git(
            _REPO_ROOT, "ls-tree", "-r", "--name-only", "HEAD", "paper/arxiv/figures"
        ).splitlines()
        if line.endswith(".tex")
    ]
    expected_tar_entries = sorted(
        (["figures"] if head_fig_paths else []) + ["main.bbl", "main.tex"] + head_fig_paths
    )
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        assert sorted(names) == expected_tar_entries
        if head_fig_paths:
            fig_dir_idx = names.index("figures")
            assert members[fig_dir_idx].isdir()
            assert members[fig_dir_idx].mode == 0o755
            for fig_rel in head_fig_paths:
                assert fig_dir_idx < names.index(fig_rel)
        assert all(m.mtime > 0 for m in members)
    assert _leftover_staging_entries(out_parent) == []

    # Existing output without --clean must fail and keep existing sentinel untouched.
    sentinel = out_dir / "SENTINEL_KEEP.txt"
    sentinel.write_text("keep-me\n", encoding="utf-8")
    proc_no_clean = subprocess.run(
        [sys.executable, str(_EXPORT_SCRIPT), "--ref", "HEAD", str(out_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc_no_clean.returncode != 0
    assert sentinel.read_text(encoding="utf-8") == "keep-me\n"
    assert _leftover_staging_entries(out_parent) == []

    # Re-exporting a valid tree with --clean replaces destination cleanly without leftover temp dirs.
    proc_clean = subprocess.run(
        [sys.executable, str(_EXPORT_SCRIPT), "--ref", "HEAD", "--clean", str(out_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc_clean.returncode == 0, f"stdout:\n{proc_clean.stdout}\nstderr:\n{proc_clean.stderr}"
    assert not sentinel.exists()
    assert (out_dir / "README.md").is_file()
    assert _leftover_staging_entries(out_parent) == []


def test_export_release_clean_preserves_existing_output_on_validation_failure(tmp_path: Path) -> None:
    """Validation failure under --clean must preserve sentinel output and leak zero temp dirs."""
    export_mod = _load_export_module()

    bad_repo = tmp_path / "bad_repo"
    _create_synthetic_repo(bad_repo, include_extra_pdf=True)

    out_parent = tmp_path / "dest_parent"
    out_parent.mkdir()
    existing_out = out_parent / "existing_release"
    existing_out.mkdir()
    sentinel = existing_out / "SENTINEL.txt"
    sentinel.write_text("previous-good-export\n", encoding="utf-8")
    nested = existing_out / "subdir" / "nested_sentinel.txt"
    nested.parent.mkdir()
    nested.write_text("do-not-clobber\n", encoding="utf-8")
    tar_path = out_parent / "should_not_exist.tar.gz"

    rc = export_mod.export_release(
        repo_root=bad_repo,
        ref="HEAD",
        exclude_file="release/EXPORT_EXCLUDE",
        out_dir=existing_out,
        clean=True,
        arxiv_tar=tar_path,
    )
    assert rc == 1
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "previous-good-export\n"
    assert nested.is_file() and nested.read_text(encoding="utf-8") == "do-not-clobber\n"
    assert not (existing_out / "README.md").exists()
    assert not (existing_out / "paper" / "unexpected_extra.pdf").exists()
    assert not tar_path.exists()
    assert _leftover_staging_entries(out_parent) == []

    # When destination does not exist yet, validation failure must neither create it nor leak temp dirs.
    fresh_out = out_parent / "never_created"
    rc_fresh = export_mod.export_release(
        repo_root=bad_repo,
        ref="HEAD",
        exclude_file="release/EXPORT_EXCLUDE",
        out_dir=fresh_out,
        clean=True,
        arxiv_tar=None,
    )
    assert rc_fresh == 1
    assert not fresh_out.exists()
    assert _leftover_staging_entries(out_parent) == []

    # Sanity check: same synthetic repo without the forbidden extra PDF passes cleanly.
    good_repo = tmp_path / "good_repo"
    _create_synthetic_repo(good_repo, include_extra_pdf=False)
    rc_good = export_mod.export_release(
        repo_root=good_repo,
        ref="HEAD",
        exclude_file="release/EXPORT_EXCLUDE",
        out_dir=existing_out,
        clean=True,
        arxiv_tar=tar_path,
    )
    assert rc_good == 0
    assert not sentinel.exists()
    assert (existing_out / "README.md").is_file()
    assert tar_path.is_file()
    assert _leftover_staging_entries(out_parent) == []


def _make_publish_pair(tmp_path: Path, name: str = "case") -> tuple[Path, Path, Path]:
    parent = tmp_path / name
    parent.mkdir(parents=True, exist_ok=True)
    out_dir = parent / "public_export"
    out_dir.mkdir()
    (out_dir / "SENTINEL.txt").write_text("previous-valid-export\n", encoding="utf-8")
    nested = out_dir / "nested" / "marker.txt"
    nested.parent.mkdir()
    nested.write_text("keep-intact\n", encoding="utf-8")

    stage_dir = parent / ".public_export.staging-test"
    stage_dir.mkdir()
    (stage_dir / "NEW_EXPORT.txt").write_text("new-release\n", encoding="utf-8")
    return parent, out_dir, stage_dir


def _leftover_backup_entries(parent: Path) -> list[str]:
    return [p.name for p in parent.iterdir() if ".backup-" in p.name]


def test_publish_staged_dir_single_rename_failure_restores_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single rename EIO on publish restores previous output cleanly with no backup left behind."""
    export_mod = _load_export_module()
    parent, out_dir, stage_dir = _make_publish_pair(tmp_path, "single_eio")
    real_rename = os.rename
    calls = 0

    def fake_rename(src, dst):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.EIO, "simulated publish I/O error")
        return real_rename(src, dst)

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(OSError) as exc_info:
        export_mod._publish_staged_dir(stage_dir, out_dir, clean=True)
    assert exc_info.value.errno == errno.EIO
    assert calls == 3
    assert (out_dir / "SENTINEL.txt").read_text(encoding="utf-8") == "previous-valid-export\n"
    assert (out_dir / "nested" / "marker.txt").read_text(encoding="utf-8") == "keep-intact\n"
    assert not (out_dir / "NEW_EXPORT.txt").exists()
    assert stage_dir.is_dir()
    assert _leftover_backup_entries(parent) == []


def test_publish_staged_dir_double_rename_failure_preserves_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Double rename EIO (publish + rollback) preserves backup intact and names backup_path."""
    export_mod = _load_export_module()
    parent, out_dir, stage_dir = _make_publish_pair(tmp_path, "double_eio")
    real_rename = os.rename
    calls = 0
    captured_backup: Path | None = None

    def fake_rename(src, dst):
        nonlocal calls, captured_backup
        calls += 1
        if calls == 1:
            captured_backup = Path(dst)
            return real_rename(src, dst)
        if calls == 2:
            raise OSError(errno.EIO, "simulated publish I/O error")
        raise OSError(errno.EIO, "simulated rollback I/O error")

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(RuntimeError) as exc_info:
        export_mod._publish_staged_dir(stage_dir, out_dir, clean=True)
    assert calls == 3
    assert captured_backup is not None
    assert str(captured_backup) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, OSError)
    assert not out_dir.exists()
    assert captured_backup.is_dir()
    assert (captured_backup / "SENTINEL.txt").read_text(encoding="utf-8") == "previous-valid-export\n"
    assert (captured_backup / "nested" / "marker.txt").read_text(encoding="utf-8") == "keep-intact\n"


def test_publish_staged_dir_keyboard_interrupt_rollback_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KeyboardInterrupt on publish rename rolls back old output cleanly and leaves no backup."""
    export_mod = _load_export_module()
    parent, out_dir, stage_dir = _make_publish_pair(tmp_path, "kbint_ok")
    real_rename = os.rename
    calls = 0

    def fake_rename(src, dst):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("simulated Ctrl-C during publish")
        return real_rename(src, dst)

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(KeyboardInterrupt):
        export_mod._publish_staged_dir(stage_dir, out_dir, clean=True)
    assert calls == 3
    assert (out_dir / "SENTINEL.txt").read_text(encoding="utf-8") == "previous-valid-export\n"
    assert (out_dir / "nested" / "marker.txt").read_text(encoding="utf-8") == "keep-intact\n"
    assert not (out_dir / "NEW_EXPORT.txt").exists()
    assert _leftover_backup_entries(parent) == []


@pytest.mark.parametrize(
    "rollback_exc_factory",
    [
        lambda: OSError(errno.EIO, "simulated rollback I/O error"),
        lambda: KeyboardInterrupt("simulated second Ctrl-C during rollback"),
    ],
)
def test_publish_staged_dir_keyboard_interrupt_rollback_fails_preserves_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rollback_exc_factory,
) -> None:
    """KeyboardInterrupt + rollback failure preserves backup intact and logs backup_path to stderr."""
    export_mod = _load_export_module()
    parent, out_dir, stage_dir = _make_publish_pair(tmp_path, "kbint_fail")
    real_rename = os.rename
    calls = 0
    captured_backup: Path | None = None

    def fake_rename(src, dst):
        nonlocal calls, captured_backup
        calls += 1
        if calls == 1:
            captured_backup = Path(dst)
            return real_rename(src, dst)
        if calls == 2:
            raise KeyboardInterrupt("simulated Ctrl-C during publish")
        raise rollback_exc_factory()

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(KeyboardInterrupt):
        export_mod._publish_staged_dir(stage_dir, out_dir, clean=True)
    err_out = capsys.readouterr().err
    assert calls == 3
    assert captured_backup is not None
    assert str(captured_backup) in err_out
    assert not out_dir.exists()
    assert captured_backup.is_dir()
    assert (captured_backup / "SENTINEL.txt").read_text(encoding="utf-8") == "previous-valid-export\n"
    assert (captured_backup / "nested" / "marker.txt").read_text(encoding="utf-8") == "keep-intact\n"


def test_export_release_double_rename_failure_preserves_backup_and_cleans_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end export_release cleans staging dir while preserving backup on rollback failure."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "good_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)

    out_parent = tmp_path / "out_parent"
    out_parent.mkdir()
    out_dir = out_parent / "existing_release"
    out_dir.mkdir()
    (out_dir / "SENTINEL.txt").write_text("original-end-to-end\n", encoding="utf-8")

    real_rename = os.rename
    calls = 0
    captured_backup: Path | None = None

    def fake_rename(src, dst):
        nonlocal calls, captured_backup
        calls += 1
        if calls == 1:
            captured_backup = Path(dst)
            return real_rename(src, dst)
        raise OSError(errno.EIO, f"simulated EIO on call {calls}")

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(RuntimeError) as exc_info:
        export_mod.export_release(
            repo_root=repo_dir,
            ref="HEAD",
            exclude_file="release/EXPORT_EXCLUDE",
            out_dir=out_dir,
            clean=True,
            arxiv_tar=None,
        )
    assert captured_backup is not None
    assert str(captured_backup) in str(exc_info.value)
    assert (captured_backup / "SENTINEL.txt").read_text(encoding="utf-8") == "original-end-to-end\n"
    leftover_stages = [p.name for p in out_parent.iterdir() if ".staging-" in p.name]
    assert leftover_stages == []


def test_export_release_tar_creation_failure_preserves_old_out_dir_and_tar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tar creation failure leaves both existing out_dir and existing arxiv_tar untouched."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "good_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)

    out_parent = tmp_path / "out_parent"
    out_parent.mkdir()
    out_dir = out_parent / "existing_release"
    out_dir.mkdir()
    (out_dir / "SENTINEL.txt").write_text("old-out-dir\n", encoding="utf-8")
    tar_path = out_parent / "arxiv_src.tar.gz"
    tar_path.write_bytes(b"OLD-TAR-CONTENT")

    def fail_build(_source_dir: Path) -> bytes:
        raise OSError(errno.ENOSPC, "simulated tar creation disk full")

    monkeypatch.setattr(export_mod, "_build_arxiv_tarball_bytes", fail_build)

    with pytest.raises(OSError) as exc_info:
        export_mod.export_release(
            repo_root=repo_dir,
            ref="HEAD",
            exclude_file="release/EXPORT_EXCLUDE",
            out_dir=out_dir,
            clean=True,
            arxiv_tar=tar_path,
        )
    assert exc_info.value.errno == errno.ENOSPC
    assert (out_dir / "SENTINEL.txt").read_text(encoding="utf-8") == "old-out-dir\n"
    assert not (out_dir / "README.md").exists()
    assert tar_path.read_bytes() == b"OLD-TAR-CONTENT"
    assert _leftover_staging_entries(out_parent) == []


@pytest.mark.parametrize(
    "tar_exc_factory,expected_exc_type",
    [
        (lambda: OSError(errno.EIO, "simulated tar publish EIO"), OSError),
        (lambda: KeyboardInterrupt("simulated Ctrl-C on tar publish"), KeyboardInterrupt),
    ],
)
def test_export_release_tar_publish_failure_rolls_back_both_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tar_exc_factory,
    expected_exc_type,
) -> None:
    """Failure publishing arxiv_tar rolls back BOTH out_dir and arxiv_tar with zero split-brain."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "good_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)

    out_parent = tmp_path / "out_parent"
    out_parent.mkdir()
    out_dir = out_parent / "existing_release"
    out_dir.mkdir()
    (out_dir / "SENTINEL.txt").write_text("old-out-dir\n", encoding="utf-8")
    tar_path = out_parent / "arxiv_src.tar.gz"
    tar_path.write_bytes(b"OLD-TAR-CONTENT")
    # Pre-existing sibling .tmp must never be clobbered because tar staging uses a unique temp file.
    preexisting_dot_tmp = tar_path.with_suffix(tar_path.suffix + ".tmp")
    preexisting_dot_tmp.write_bytes(b"KEEP-EXISTING-TMP")

    real_rename = os.rename
    calls = 0

    def fake_rename(src, dst):
        nonlocal calls
        calls += 1
        # Call 1: out -> out_backup; Call 2: stage_dir -> out; Call 3: tar -> tar_backup;
        # Call 4: staged_tar -> tar (inject failure here!).
        if calls == 4:
            raise tar_exc_factory()
        return real_rename(src, dst)

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(expected_exc_type):
        export_mod.export_release(
            repo_root=repo_dir,
            ref="HEAD",
            exclude_file="release/EXPORT_EXCLUDE",
            out_dir=out_dir,
            clean=True,
            arxiv_tar=tar_path,
        )

    assert (out_dir / "SENTINEL.txt").read_text(encoding="utf-8") == "old-out-dir\n"
    assert not (out_dir / "README.md").exists()
    assert tar_path.read_bytes() == b"OLD-TAR-CONTENT"
    assert preexisting_dot_tmp.read_bytes() == b"KEEP-EXISTING-TMP"
    assert _leftover_staging_entries(out_parent) == []


def test_export_release_tar_publish_and_rollback_failure_preserves_both_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If tar publish AND rollbacks fail, both backup artifacts stay intact and are named in error."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "good_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)

    out_parent = tmp_path / "out_parent"
    out_parent.mkdir()
    out_dir = out_parent / "existing_release"
    out_dir.mkdir()
    (out_dir / "SENTINEL.txt").write_text("old-out-dir\n", encoding="utf-8")
    tar_path = out_parent / "arxiv_src.tar.gz"
    tar_path.write_bytes(b"OLD-TAR-CONTENT")

    real_rename = os.rename
    calls = 0
    out_backup_captured: Path | None = None
    tar_backup_captured: Path | None = None

    def fake_rename(src, dst):
        nonlocal calls, out_backup_captured, tar_backup_captured
        calls += 1
        if calls == 1:
            out_backup_captured = Path(dst)
            return real_rename(src, dst)
        if calls == 2:
            return real_rename(src, dst)
        if calls == 3:
            tar_backup_captured = Path(dst)
            return real_rename(src, dst)
        # Call 4 (staged_tar -> tar) and all subsequent rollback renames fail!
        raise OSError(errno.EIO, f"simulated EIO on rename #{calls}")

    monkeypatch.setattr(export_mod.os, "rename", fake_rename)

    with pytest.raises(RuntimeError) as exc_info:
        export_mod.export_release(
            repo_root=repo_dir,
            ref="HEAD",
            exclude_file="release/EXPORT_EXCLUDE",
            out_dir=out_dir,
            clean=True,
            arxiv_tar=tar_path,
        )

    assert out_backup_captured is not None and tar_backup_captured is not None
    err_msg = str(exc_info.value)
    assert str(out_backup_captured) in err_msg
    assert str(tar_backup_captured) in err_msg
    assert (out_backup_captured / "SENTINEL.txt").read_text(encoding="utf-8") == "old-out-dir\n"
    assert tar_backup_captured.read_bytes() == b"OLD-TAR-CONTENT"
    leftover_stages = [p.name for p in out_parent.iterdir() if ".staging-" in p.name]
    assert leftover_stages == []


def test_publish_staged_artifacts_serializes_concurrent_publishers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent publishers targeting the same out_dir and arxiv_tar serialize with zero split-brain."""
    export_mod = _load_export_module()
    parent = tmp_path / "concurrent_publish"
    parent.mkdir()
    out_dir = parent / "public_export"
    out_dir.mkdir()
    (out_dir / "MARKER.txt").write_text("OLD", encoding="utf-8")
    tar_path = parent / "arxiv_src.tar.gz"
    tar_path.write_bytes(b"OLD-TAR")

    stage_a = parent / ".public_export.staging-a"
    stage_a.mkdir()
    (stage_a / "MARKER.txt").write_text("A", encoding="utf-8")
    staged_tar_a = parent / ".arxiv_src.tar.gz.staging-a.tmp"
    staged_tar_a.write_bytes(b"TAR-A")

    stage_b = parent / ".public_export.staging-b"
    stage_b.mkdir()
    (stage_b / "MARKER.txt").write_text("B", encoding="utf-8")
    staged_tar_b = parent / ".arxiv_src.tar.gz.staging-b.tmp"
    staged_tar_b.write_bytes(b"TAR-B")

    real_rename = os.rename
    a_paused_after_out = threading.Event()
    b_started = threading.Event()
    b_entered_rename = threading.Event()
    b_tid: list[int | None] = [None]
    b_interleaved_during_a: list[bool] = [False]
    flock_held_checks: list[bool] = []
    errors: list[tuple[str, BaseException]] = []

    def _is_flock_held(target: Path) -> bool:
        key = export_mod._canonical_publish_target(target)
        lock_path = export_mod._publish_lock_file_path(key)
        fd = os.open(os.fspath(lock_path), os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
                return False
        finally:
            os.close(fd)

    def hooked_rename(src, dst):
        if b_tid[0] is not None and threading.get_ident() == b_tid[0]:
            b_entered_rename.set()
        res = real_rename(src, dst)
        if Path(src) == stage_a and Path(dst) == out_dir:
            flock_held_checks.append(_is_flock_held(out_dir))
            flock_held_checks.append(_is_flock_held(tar_path))
            a_paused_after_out.set()
            assert b_started.wait(timeout=5.0), "Publisher B failed to start in time"
            b_interleaved_during_a[0] = b_entered_rename.wait(timeout=0.15)
        return res

    monkeypatch.setattr(export_mod.os, "rename", hooked_rename)

    def run_a() -> None:
        try:
            export_mod._publish_staged_artifacts(
                stage_a,
                out_dir,
                clean=True,
                staged_tar=staged_tar_a,
                resolved_tar=tar_path,
            )
        except BaseException as exc:  # pragma: no cover - asserted empty below
            errors.append(("A", exc))

    def run_b() -> None:
        b_tid[0] = threading.get_ident()
        b_started.set()
        try:
            export_mod._publish_staged_artifacts(
                stage_b,
                out_dir,
                clean=True,
                staged_tar=staged_tar_b,
                resolved_tar=tar_path,
            )
        except BaseException as exc:  # pragma: no cover - asserted empty below
            errors.append(("B", exc))

    thread_a = threading.Thread(target=run_a, name="publisher-a")
    thread_b = threading.Thread(target=run_b, name="publisher-b")
    thread_a.start()
    assert a_paused_after_out.wait(timeout=5.0), "Publisher A did not reach post-out-rename pause"
    thread_b.start()

    thread_a.join(timeout=10.0)
    thread_b.join(timeout=10.0)
    assert not thread_a.is_alive() and not thread_b.is_alive()
    assert errors == []
    assert flock_held_checks == [True, True]
    assert not b_interleaved_during_a[0]
    assert b_entered_rename.is_set()

    out_marker = (out_dir / "MARKER.txt").read_text(encoding="utf-8")
    tar_bytes = tar_path.read_bytes()
    assert (out_marker, tar_bytes) in {("A", b"TAR-A"), ("B", b"TAR-B")}
    assert (out_marker, tar_bytes) == ("B", b"TAR-B")
    assert _leftover_staging_entries(parent) == []
    assert _leftover_backup_entries(parent) == []
    assert sorted(p.name for p in parent.iterdir()) == ["arxiv_src.tar.gz", "public_export"]


def test_publish_staged_artifacts_concurrent_no_clean_rejects_second_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When clean=False, a second concurrent publisher fails cleanly without touching first output."""
    export_mod = _load_export_module()
    parent = tmp_path / "concurrent_no_clean"
    parent.mkdir()
    out_dir = parent / "public_export"
    tar_path = parent / "arxiv_src.tar.gz"

    stage_a = parent / ".public_export.staging-a"
    stage_a.mkdir()
    (stage_a / "MARKER.txt").write_text("A", encoding="utf-8")
    staged_tar_a = parent / ".arxiv_src.tar.gz.staging-a.tmp"
    staged_tar_a.write_bytes(b"TAR-A")

    stage_b = parent / ".public_export.staging-b"
    stage_b.mkdir()
    (stage_b / "MARKER.txt").write_text("B", encoding="utf-8")
    staged_tar_b = parent / ".arxiv_src.tar.gz.staging-b.tmp"
    staged_tar_b.write_bytes(b"TAR-B")

    real_rename = os.rename
    a_paused_after_out = threading.Event()
    b_started = threading.Event()
    errors_a: list[BaseException] = []
    errors_b: list[BaseException] = []

    def hooked_rename(src, dst):
        res = real_rename(src, dst)
        if Path(src) == stage_a and Path(dst) == out_dir:
            a_paused_after_out.set()
            assert b_started.wait(timeout=5.0)
            # Give Publisher B time to block on the publish lock before A completes.
            threading.Event().wait(timeout=0.05)
        return res

    monkeypatch.setattr(export_mod.os, "rename", hooked_rename)

    def run_a() -> None:
        try:
            export_mod._publish_staged_artifacts(
                stage_a,
                out_dir,
                clean=False,
                staged_tar=staged_tar_a,
                resolved_tar=tar_path,
            )
        except BaseException as exc:  # pragma: no cover - asserted empty below
            errors_a.append(exc)

    def run_b() -> None:
        b_started.set()
        try:
            export_mod._publish_staged_artifacts(
                stage_b,
                out_dir,
                clean=False,
                staged_tar=staged_tar_b,
                resolved_tar=tar_path,
            )
        except BaseException as exc:
            errors_b.append(exc)

    thread_a = threading.Thread(target=run_a, name="publisher-a-noclean")
    thread_b = threading.Thread(target=run_b, name="publisher-b-noclean")
    thread_a.start()
    assert a_paused_after_out.wait(timeout=5.0)
    thread_b.start()
    thread_a.join(timeout=10.0)
    thread_b.join(timeout=10.0)
    assert not thread_a.is_alive() and not thread_b.is_alive()

    assert errors_a == []
    assert len(errors_b) == 1 and isinstance(errors_b[0], RuntimeError)
    assert "already exists" in str(errors_b[0])
    assert (out_dir / "MARKER.txt").read_text(encoding="utf-8") == "A"
    assert tar_path.read_bytes() == b"TAR-A"
    assert _leftover_backup_entries(parent) == []


def test_arxiv_tarball_includes_figures_tex_deterministically(tmp_path: Path) -> None:
    export_mod = _load_export_module()
    arxiv_dir = tmp_path / "paper" / "arxiv"
    figs_dir = arxiv_dir / "figures"
    figs_dir.mkdir(parents=True)
    for name in ("README.md", "main.bbl", "main.tex", "refs.bib"):
        (arxiv_dir / name).write_text(f"% {name}\n", encoding="utf-8")
    (figs_dir / "fig2_arch.tex").write_text("% fig2\n", encoding="utf-8")
    (figs_dir / "fig1_head.tex").write_text("% fig1\n", encoding="utf-8")
    (figs_dir / "ignore.txt").write_text("not a tex figure\n", encoding="utf-8")

    payload1 = export_mod._build_arxiv_tarball_bytes(tmp_path)
    payload2 = export_mod._build_arxiv_tarball_bytes(tmp_path)
    assert payload1 == payload2

    import io

    with tarfile.open(fileobj=io.BytesIO(payload1), mode="r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
    assert names == [
        "figures",
        "figures/fig1_head.tex",
        "figures/fig2_arch.tex",
        "main.bbl",
        "main.tex",
    ]
    assert members[0].isdir() and members[0].mode == 0o755
    assert all(m.mtime > 0 for m in members)
    assert "README.md" not in names and "refs.bib" not in names


def test_scan_text_file_allows_ai_disclosure_only_in_main_tex_acknowledgments(
    tmp_path: Path,
) -> None:
    export_mod = _load_export_module()
    tok_a = "Gem" + "ini"
    tok_b = "Cla" + "ude"
    main_tex = tmp_path / "paper" / "arxiv" / "main.tex"
    main_tex.parent.mkdir(parents=True)
    main_tex.write_text(
        "\\section{Intro}\nClean body.\n\n"
        "\\paragraph{Acknowledgments.}\n"
        f"AI assistance: {tok_a} and {tok_b} helped edit.\n\n"
        "\\section{After}\nStill clean.\n",
        encoding="utf-8",
    )
    assert export_mod._scan_text_file(tmp_path, "paper/arxiv/main.tex") == []

    # Outside Acknowledgments in main.tex must still fail.
    main_tex.write_text(
        f"\\section{{Intro}}\nAccidental {tok_b} mention.\n\n"
        "\\paragraph{Acknowledgments.}\n"
        f"AI assistance: {tok_a} helped.\n",
        encoding="utf-8",
    )
    violations = export_mod._scan_text_file(tmp_path, "paper/arxiv/main.tex")
    assert len(violations) == 1
    assert "paper/arxiv/main.tex:2" in violations[0]

    # Other files must never get the Acknowledgments exemption.
    other = tmp_path / "docs" / "note.md"
    other.parent.mkdir(parents=True)
    other.write_text(f"\\paragraph{{Acknowledgments.}}\n{tok_a}\n", encoding="utf-8")
    other_violations = export_mod._scan_text_file(tmp_path, "docs/note.md")
    assert len(other_violations) == 1
    assert "docs/note.md:2" in other_violations[0]


def test_internal_commit_labels_are_unique_and_non_hex() -> None:
    export_mod = _load_export_module()
    labels = list(export_mod.INTERNAL_COMMIT_LABELS.values())
    assert labels, "expected populated INTERNAL_COMMIT_LABELS map"
    assert len(set(labels)) == len(labels)
    for sha, label in export_mod.INTERNAL_COMMIT_LABELS.items():
        assert len(sha) == 40 and all(ch in "0123456789abcdef" for ch in sha)
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", label), f"invalid label: {label!r}"
        assert export_mod._HEX_COMMIT_CANDIDATE_RE.search(label) is None
        assert export_mod._HEX_COMMIT_CANDIDATE_RE.search(label.replace("-", "_")) is None


def test_export_release_sanitizes_internal_commit_shas_and_preserves_integrity(
    tmp_path: Path,
) -> None:
    """Export-time sanitization rewrites internal SHAs in results/tests/tools cleanly."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "sha_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)
    base_commit = _git(repo_dir, "rev-parse", "HEAD")
    short7 = base_commit[:7]
    short10 = base_commit[:10]
    checksum64 = (base_commit + "0123456789abcdef01234567")[:64]

    # Commit #2 adds archives, SVG, C/Python tests, and tools referencing commit #1.
    added_files: dict[str, str] = {
        "results/bench.json": json.dumps(
            {
                "commit": base_commit,
                "commit_short": short7,
                f"metric_{short7}": 123,
                "output_sha256": checksum64,
                "median_ms": 1.25,
            },
            indent=2,
        )
        + "\n",
        "results/report.md": (
            f"# Report (`{short7}`)\n\n"
            f"Measured at `{base_commit}` (prefix `{short10}`), SHA256 `{checksum64}`.\n"
        ),
        "results/figures/demo.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            f"<text>Archive: {short7}</text></svg>\n"
        ),
        "tests/test_sample.py": (
            f"def test_audit_{short7}_case() -> str:\n"
            f'    return "{short7}"\n'
        ),
        "tests/test_sample.c": (
            f"static void test_audit_{short7}_case(void) {{}}\n"
            "int main(void) {\n"
            f"    test_audit_{short7}_case();\n"
            "    return 0;\n"
            "}\n"
        ),
        "tools/helper.py": (
            f'"""Historical schema note ({short7})."""\n'
            "VALUE = 42\n"
        ),
    }
    for rel, content in added_files.items():
        dst = repo_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "add archives and tests citing prior commit")

    out_dir = tmp_path / "public_out"
    tar_path = tmp_path / "arxiv.tar.gz"
    rc = export_mod.export_release(
        repo_root=repo_dir,
        ref="HEAD",
        exclude_file="release/EXPORT_EXCLUDE",
        out_dir=out_dir,
        clean=True,
        arxiv_tar=tar_path,
    )
    assert rc == 0

    # Private source repo must remain 100% untouched.
    assert base_commit in (repo_dir / "results" / "bench.json").read_text(encoding="utf-8")
    assert short7 in (repo_dir / "tests" / "test_sample.c").read_text(encoding="utf-8")

    # Exported JSON parses strictly, has 0 commit SHAs outside the 64-hex SHA-256, and preserves data.
    exported_json_text = (out_dir / "results" / "bench.json").read_text(encoding="utf-8")
    assert checksum64 in exported_json_text
    json_without_checksum = exported_json_text.replace(checksum64, "")
    assert base_commit not in json_without_checksum
    assert short7 not in json_without_checksum
    parsed = json.loads(exported_json_text, parse_constant=export_mod._reject_nonfinite_json_constant)
    assert parsed["commit"] == "dev-snapshot-01"
    assert parsed["commit_short"] == "dev-snapshot-01"
    assert parsed["metric_dev_snapshot_01"] == 123
    assert parsed["output_sha256"] == checksum64
    assert parsed["median_ms"] == 1.25

    # Exported Markdown and SVG have 0 commit SHAs (while preserving 64-hex SHA-256) and stay valid.
    exported_md = (out_dir / "results" / "report.md").read_text(encoding="utf-8")
    assert checksum64 in exported_md
    md_without_checksum = exported_md.replace(checksum64, "")
    assert base_commit not in md_without_checksum
    assert short10 not in md_without_checksum
    assert short7 not in md_without_checksum

    exported_svg = (out_dir / "results" / "figures" / "demo.svg").read_text(encoding="utf-8")
    assert short7 not in exported_svg
    assert "dev-snapshot-01" in exported_svg
    assert ET.fromstring(exported_svg).tag.endswith("svg")

    # Exported Python files compile cleanly with py_compile and keep valid identifiers.
    pyc_dir = tmp_path / "pyc_check"
    pyc_dir.mkdir()
    for py_rel in ("tests/test_sample.py", "tools/helper.py"):
        py_path = out_dir / py_rel
        py_text = py_path.read_text(encoding="utf-8")
        assert short7 not in py_text
        py_compile.compile(str(py_path), cfile=str(pyc_dir / f"{py_path.stem}.pyc"), doraise=True)
    assert "def test_audit_dev_snapshot_01_case()" in (
        out_dir / "tests" / "test_sample.py"
    ).read_text(encoding="utf-8")

    # Exported C file keeps matching underscore-safe identifier in definition and call.
    c_text = (out_dir / "tests" / "test_sample.c").read_text(encoding="utf-8")
    assert short7 not in c_text
    assert "static void test_audit_dev_snapshot_01_case(void)" in c_text
    assert "test_audit_dev_snapshot_01_case();" in c_text

    # Re-validating against all local commits passes with 0 violations.
    local_commits = export_mod.collect_local_git_commits(repo_dir)
    violations, _ = export_mod.validate_exported_tree(
        out_dir,
        exclude_rules=[],
        rule_hits={},
        exclude_errors=[],
        local_commits=local_commits,
    )
    assert violations == []


def test_validate_exported_tree_rejects_leaked_commit_sha_and_avoids_false_positives(
    tmp_path: Path,
) -> None:
    """Hard post-export check catches full/short internal SHAs while ignoring non-SHA hex."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "leak_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)
    base_commit = _git(repo_dir, "rev-parse", "HEAD")
    short7 = base_commit[:7]

    # End-to-end export MUST FAIL if an internal SHA leaks into README.md (outside sanitize scope).
    (repo_dir / "README.md").write_text(
        f"# Metal-Ozaki-FP64\n\nLeaked commit `{short7}`.\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", "README.md")
    _git(repo_dir, "commit", "-m", "leak commit sha in readme")

    out_dir = tmp_path / "should_fail"
    rc = export_mod.export_release(
        repo_root=repo_dir,
        ref="HEAD",
        exclude_file="release/EXPORT_EXCLUDE",
        out_dir=out_dir,
        clean=True,
        arxiv_tar=None,
    )
    assert rc == 1
    assert not out_dir.exists()

    # Direct validate_exported_tree checks on a clean materialized tree.
    clean_repo = tmp_path / "clean_repo"
    _create_synthetic_repo(clean_repo, include_extra_pdf=False)
    clean_out = tmp_path / "clean_out"
    assert (
        export_mod.export_release(
            repo_root=clean_repo,
            ref="HEAD",
            exclude_file="release/EXPORT_EXCLUDE",
            out_dir=clean_out,
            clean=True,
            arxiv_tar=None,
        )
        == 0
    )

    synthetic_commit_hex = "c0ffee1234567890abcdef1234567890abcdef12"
    synthetic_commit_digits = "1234567abcdef1234567890abcdef12345678901"
    commits = (synthetic_commit_hex, synthetic_commit_digits)

    # Non-SHA contexts MUST NOT false-positive: 64-hex SHA-256, 0x hex constant, CSS #rrggbbaa, float.
    safe_doc = clean_out / "docs" / "safe_hex.md"
    safe_doc.write_text(
        "# Safe Hex Contexts\n"
        f"- sha256: {synthetic_commit_hex}0123456789abcdef01234567\n"
        f"- hex literal: 0x{synthetic_commit_hex[:8]}\n"
        f"- css color: #{synthetic_commit_hex[:8]}\n"
        f"- float value: 0.{synthetic_commit_digits[:7]} and {synthetic_commit_digits[:7]}.25\n",
        encoding="utf-8",
    )
    violations_safe, _ = export_mod.validate_exported_tree(
        clean_out,
        exclude_rules=[],
        rule_hits={},
        exclude_errors=[],
        local_commits=commits,
    )
    assert violations_safe == []

    # Leaking a 7-char prefix or full 40-char SHA MUST fail validation.
    safe_doc.write_text(
        f"# Leak\nshort={synthetic_commit_hex[:7]}\nfull={synthetic_commit_digits}\n",
        encoding="utf-8",
    )
    violations_leak, _ = export_mod.validate_exported_tree(
        clean_out,
        exclude_rules=[],
        rule_hits={},
        exclude_errors=[],
        local_commits=commits,
    )
    sha_violations = [v for v in violations_leak if v.startswith("[internal-commit-sha]")]
    assert len(sha_violations) == 2

    # When not in a git repo and local_commits is omitted, commit check skips cleanly.
    non_git_dir = tmp_path / "not_a_git_repo"
    non_git_dir.mkdir()
    violations_nogit, _ = export_mod.validate_exported_tree(
        clean_out,
        exclude_rules=[],
        rule_hits={},
        exclude_errors=[],
        repo_root=non_git_dir,
    )
    assert violations_nogit == []


def test_validate_exported_tree_rejects_invalid_json_and_python_syntax(tmp_path: Path) -> None:
    """Post-export checks catch broken RFC 8259 JSON and invalid Python syntax."""
    export_mod = _load_export_module()
    repo_dir = tmp_path / "syntax_repo"
    _create_synthetic_repo(repo_dir, include_extra_pdf=False)
    out_dir = tmp_path / "syntax_out"
    assert (
        export_mod.export_release(
            repo_root=repo_dir,
            ref="HEAD",
            exclude_file="release/EXPORT_EXCLUDE",
            out_dir=out_dir,
            clean=True,
            arxiv_tar=None,
        )
        == 0
    )

    (out_dir / "results" / "bad.json").write_text('{"metric": NaN}\n', encoding="utf-8")
    (out_dir / "examples" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    violations, _ = export_mod.validate_exported_tree(
        out_dir,
        exclude_rules=[],
        rule_hits={},
        exclude_errors=[],
        local_commits=(),
    )
    assert any(v.startswith("[json-valid] results/bad.json:") for v in violations)
    assert any(v.startswith("[python-syntax] examples/broken.py:") for v in violations)
