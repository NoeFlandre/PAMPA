"""Write a file whole or not at all, so a reader (another job, a rerun after a crash) never sees half of it.

``replacing(path)`` hands out a temporary file beside ``path``. When the block ends, the temporary file
replaces ``path`` in one rename. When the block raises, ``path`` stays as it was and the temporary file is
deleted. Each process has a temporary file of its own, so two can replace the same file at once: the last to
end wins. A killed process cannot delete its temporary file, so the next write in the same folder does.
``path`` can be a folder too: the block makes the temporary one. The old folder is deleted just before the
rename, so two processes must not replace the same folder at once.
``save`` and ``save_text`` do it for one call. The lint rule ``whole-files`` (``.github/rules``) asks for them
wherever a file is written. Standard library only, so the Grid'5000 helpers can use it.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Concatenate, ParamSpec

from pampa_common import clock

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

Options = ParamSpec("Options")

# The process and the machine that write it. The file's type is not last, so a glob for the type skips it.
_TEMPORARY = re.compile(r"\.(?P<process>\d+)@(?P<machine>[^@]+)\.tmp$")
# A process of another machine cannot be looked up: its temporary file is left over once unchanged for a day.
_LEFT_OVER_AFTER = 24 * 3600


def _running(process: int) -> bool:
    """Whether this machine runs the process of that number."""
    try:
        os.kill(process, 0)  # signal 0 only checks that the process is there
    except ProcessLookupError:
        return False
    return True


def _left_over(temporary: Path) -> bool:
    """Whether ``temporary`` is one of ours that no process will finish."""
    name = _TEMPORARY.search(temporary.name)
    if not name:
        return False
    if name["machine"] == socket.gethostname():
        return not _running(int(name["process"]))
    return clock.now().timestamp() - temporary.stat().st_mtime > _LEFT_OVER_AFTER


def _delete(temporary: Path) -> None:
    """Delete a temporary file or folder, if the block made it."""
    if temporary.is_dir():
        shutil.rmtree(temporary)
    else:
        temporary.unlink(missing_ok=True)


def _clean(folder: Path) -> None:
    """Delete the temporary files that killed processes left in ``folder``."""
    for temporary in folder.glob("*.tmp"):
        with suppress(OSError):  # gone since, or someone else's: never a reason to stop a write
            if _left_over(temporary):
                _delete(temporary)


@contextmanager
def replacing(path: Path) -> Generator[Path]:
    """A temporary file beside ``path``, this process's own: it replaces ``path`` when the block succeeds."""
    _clean(path.parent)
    temporary = path.with_name(f"{path.name}.{os.getpid()}@{socket.gethostname()}.tmp")
    _delete(temporary)  # left by a killed process that had the same number
    try:
        yield temporary
    except BaseException:
        _delete(temporary)
        raise
    if temporary.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    temporary.replace(path)


def save(
    path: Path,
    write: Callable[Concatenate[Path, Options], object],
    *args: Options.args,
    **options: Options.kwargs,
) -> None:
    """Write ``path`` whole with ``write(file, ...)``, such as ``save(path, frame.write_csv)``."""
    with replacing(path) as temporary:
        write(temporary, *args, **options)


def save_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole, in UTF-8."""
    with replacing(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
