"""Shared filesystem helpers for report writers."""

from contextlib import contextmanager, suppress
import os
from pathlib import Path
from secrets import token_hex
import stat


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
