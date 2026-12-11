"""Shared filesystem helpers for report writers."""

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, nullcontext, suppress
import fcntl
import os
from pathlib import Path
from secrets import token_hex
import stat


@contextmanager
def archive_lock(path: Path):
    """Serialize publishers on a persistent lock inode, even under a restrictive umask."""
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        fd = os.open(path, flags | os.O_CREAT, 0o666)
    except PermissionError:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise
        # Older publishers could leave an unreadable sidecar. Repair it in place
        # so existing holders and new writers keep using the same inode.
        mode = stat.S_IMODE(info.st_mode)
        if not mode & stat.S_IRUSR:
            path.chmod(mode | stat.S_IRUSR, follow_symlinks=False)
        fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if info.st_uid == os.getuid() and not info.st_mode & stat.S_IRUSR:
            os.fchmod(fd, stat.S_IMODE(info.st_mode) | stat.S_IRUSR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


@contextmanager
def _staged_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        target_mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        target_mode = None

    # For a new report the kernel applies umask during exclusive creation.
    # Keep an existing report's temporary private until its contents are written.
    creation_mode = 0o666 if target_mode is None else 0o600
    while True:
        temporary = path.with_name(f".ozaki-{token_hex(8)}.tmp")
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, creation_mode)
        except FileExistsError:
            continue
        break

    try:
        try:
            with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
                handle.write(text)
            if target_mode is not None:
                os.fchmod(fd, target_mode)
        finally:
            os.close(fd)
        yield temporary
    finally:
        with suppress(OSError):
            temporary.unlink()


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically replace a UTF-8 report, preserving existing permission bits."""
    with _staged_text(path, text) as temporary:
        os.replace(temporary, path)


def write_file_bundle(
    items: Sequence[tuple[Path, str]],
    *,
    lock_path: Path,
    lock_held: bool = False,
) -> None:
    """Atomically publish a bundle of UTF-8 files under one lock, rolling back on failure.

    If a rollback ``os.replace(previous, target)`` itself raises ``OSError``,
    the ``.previous`` backup is preserved on disk rather than deleted.
    """
    if not items:
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = nullcontext() if lock_held else archive_lock(lock_path)
    with lock, ExitStack() as stack:
        staged_items: list[tuple[Path, Path]] = []
        for path, text in items:
            staged_items.append((path, stack.enter_context(_staged_text(path, text))))

        backups: list[tuple[Path, Path, Path | None]] = []
        keep_backups: set[Path] = set()
        replaced: list[tuple[Path, Path | None]] = []
        try:
            for path, staged in staged_items:
                previous = staged.with_suffix(".previous")
                try:
                    os.link(path, previous, follow_symlinks=False)
                except FileNotFoundError:
                    previous = None
                backups.append((path, staged, previous))

            try:
                for path, staged, previous in backups:
                    os.replace(staged, path)
                    replaced.append((path, previous))
            except OSError as primary_exc:
                rollback_exc: OSError | None = None
                for path, previous in reversed(replaced):
                    if previous is not None:
                        try:
                            os.replace(previous, path)
                        except OSError as exc:
                            keep_backups.add(previous)
                            if rollback_exc is None:
                                rollback_exc = exc
                    else:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError as exc:
                            if rollback_exc is None:
                                rollback_exc = exc
                if rollback_exc is not None:
                    raise rollback_exc from primary_exc
                raise
        finally:
            for _, _, previous in backups:
                if previous is not None and previous not in keep_backups:
                    with suppress(OSError):
                        previous.unlink()


def write_report_pair(
    json_path: Path, json_text: str, md_path: Path, markdown: str, *, lock_held: bool = False,
) -> None:
    """Publish both reports under the JSON archive lock, rolling back a failed second replace."""
    # A read/merge/write caller already holds this lock across the archive read.
    write_file_bundle(
        ((json_path, json_text), (md_path, markdown)),
        lock_path=json_path.with_name(f".{json_path.name}.lock"),
        lock_held=lock_held,
    )
