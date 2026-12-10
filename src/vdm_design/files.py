from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import stat
from typing import Iterator, TextIO


@contextmanager
def atomic_text_writer(
    path: str | os.PathLike[str], *, encoding: str = "utf-8", newline: str | None = None
) -> Iterator[TextIO]:
    """Replace a file after writing; follow destination symlinks as open does.

    Atomic replacement creates a new inode and is not a durability guarantee.
    """
    destination = Path(path).resolve()
    # Match ordinary open(..., 'w') permissions for a new destination, without
    # reading or changing the process-wide umask in this multithreaded program.
    while True:
        temporary = destination.parent / f".{destination.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            break
        except FileExistsError:
            continue
    try:
        try:
            mode = stat.S_IMODE(destination.stat().st_mode)
        except FileNotFoundError:
            mode = None
        if mode is not None:
            os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as handle:
            fd = -1
            yield handle
        os.replace(temporary, destination)
    finally:
        if fd != -1:
            os.close(fd)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
