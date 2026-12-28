"""Kill a real process in the middle of each Parquet file it writes, then start it again.

A step that is killed leaves half a file. The danger is the next run, which can take that file for a finished
one. ``check_restart`` runs a step in a process of its own, once to its end and once for each file it writes:
the process cuts that file in two and dies by SIGKILL, as when a job's time is up. What is left must be
readable, and a second run must give the same tables as the run nobody stopped.

Each package's tests link to this file (``tests/killed.py``).
"""

from __future__ import annotations

import importlib.util
import os
import runpy
import signal
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Callable

TIMEOUT_S = 120


def _writers() -> list[tuple[Any, str]]:
    """Every function that ends a Parquet file, by the object that holds it."""
    found: list[tuple[Any, str]] = [(pl.DataFrame, "write_parquet"), (pl.LazyFrame, "sink_parquet")]
    if importlib.util.find_spec("pyarrow") is None:  # the Assessment has Polars only
        return found
    pq = importlib.import_module("pyarrow.parquet")
    return [*found, (pq, "write_table"), (pq.ParquetWriter, "close")]


def _die_with_half(file: Path) -> None:
    os.truncate(file, file.stat().st_size // 2)
    os.kill(os.getpid(), signal.SIGKILL)


def _dying(write: Callable[..., Any], at: int, written: set[Path]) -> Callable[..., Any]:
    """``write``, that dies once ``written`` holds ``at`` files."""

    def call(*args: Any, **options: Any) -> Any:
        result = write(*args, **options)
        named = [*args, *(getattr(arg, "where", None) for arg in args)]  # a ParquetWriter knows its file
        for file in (Path(arg) for arg in named if isinstance(arg, str | Path)):
            written.add(file)
            if len(written) == at:
                _die_with_half(file)
        return result

    return call


def arm(at: int) -> None:
    """Make this process die in the middle of the ``at``-th Parquet file it writes (0: never)."""
    written: set[Path] = set()
    for holder, name in _writers():
        setattr(holder, name, _dying(getattr(holder, name), at, written))


def _run(step: str, folder: Path, at: int) -> int:
    """Run ``step`` in ``folder`` in a new process; returns its exit code."""
    folder.mkdir(parents=True, exist_ok=True)
    script = folder.with_name(f"{folder.name}-step.py")
    script.write_text(step, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, __file__, str(at), str(folder), str(script)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        capture_output=True, text=True, check=False, timeout=TIMEOUT_S,
    )  # fmt: skip
    assert done.returncode in {0, -signal.SIGKILL}, done.stderr
    return done.returncode


def tables(folder: Path) -> dict[str, pl.DataFrame]:
    """Every table under ``folder``, by its path there, but those of a temporary folder."""
    paths = (path.relative_to(folder) for path in sorted(folder.rglob("*.parquet")))
    real = [path for path in paths if not any(part.endswith(".tmp") for part in path.parts)]
    return {path.as_posix(): pl.read_parquet(folder / path) for path in real}


def check_restart(step: str, tmp_path: Path, results: str = "") -> int:
    """Check ``step``, Python code that writes in ``folder``, killed in each file. Returns how many.

    Its tables are those of ``results`` in ``folder``: a job's queue also holds empty files named after them.
    """
    assert _run(step, tmp_path / "whole", 0) == 0
    whole = tables(tmp_path / "whole" / results)
    assert whole, "the step wrote no table"
    at = 1
    while _run(step, tmp_path / str(at), at) != 0:
        tables(tmp_path / str(at) / results)  # half a table under its real name cannot be read
        assert _run(step, tmp_path / str(at), 0) == 0
        again = tables(tmp_path / str(at) / results)
        assert again.keys() == whole.keys()
        assert all(again[name].equals(table) for name, table in whole.items())
        at += 1
    return at - 1


if __name__ == "__main__":  # the process that dies
    number, where, code = sys.argv[1:]
    arm(int(number))
    runpy.run_path(code, init_globals={"folder": Path(where)})
