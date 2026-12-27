"""Write a file whole or not at all, so a reader (another job, a rerun after a crash) never sees half of it.

``replacing(path)`` hands out a temporary file beside ``path``. When the block ends, the temporary file
replaces ``path`` in one rename. When the block raises, ``path`` stays as it was and the temporary file is
deleted. ``save`` and ``save_text`` do it for one call. The lint rule ``whole-files`` (``.github/rules``)
asks for them wherever a file is written. Standard library only, so the Grid'5000 helpers can use it.
"""

from __future__ import annotations

import os
import secrets
from contextlib import contextmanager
from typing import TYPE_CHECKING, Concatenate, ParamSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

Options = ParamSpec("Options")


@contextmanager
def replacing(path: Path) -> Generator[Path]:
    """A temporary file beside ``path``: it replaces ``path`` when the block succeeds.

    Its name is new each time, so two jobs that write ``path`` at once do not write in the same file.
    """
    temporary = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        yield temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(path)


def save(
    path: Path,
    write: Callable[Concatenate[Path, Options], object],
    *args: Options.args,
    **options: Options.kwargs,
) -> None:
    """Write ``path`` whole with ``write(file, ...)``, such as ``save(path, frame.write_parquet)``."""
    with replacing(path) as temporary:
        write(temporary, *args, **options)


def save_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole, in UTF-8."""
    with replacing(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
