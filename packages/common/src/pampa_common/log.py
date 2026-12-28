"""Job logs: one timestamped line per step, and one folder per package that old logs leave.

``say`` is the one way a PAMPA job reports progress: a line on standard output, led by the UTC
time and flushed at once, so OAR's ``.out`` file shows where a long job is and when it got there.
A step that can take more than a minute says where it is with ``stage`` (one piece of work) or
``counted`` (many items), so that a slow step is never taken for a stuck one.
Command-line results stay plain ``print`` or ``typer.echo`` output. Every Grid'5000 job writes its
OAR logs to ``~/pampa-logs/<repo>/<job id>.{out,err}``, on whatever site it
runs; the cleanup step of each package then runs ``python -m pampa_common.log prune`` so that
logs older than ``KEEP_DAYS`` go. Stdlib only.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections.abc import Sized
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pampa_common import clock

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

T = TypeVar("T")

KEEP_DAYS = 30
MINUTE_S = 60.0
EVERY_S = MINUTE_S  # between two lines of ``counted``: a long log stays short enough to read


def unattended() -> bool:
    """True in a Grid'5000 job and a GitHub workflow: nobody watches, and only the log stays."""
    return "OAR_JOB_ID" in os.environ or "CI" in os.environ


def say(*parts: object) -> None:
    """Write one line to the job's log, led by the UTC time and flushed at once."""
    print(f"{clock.now():%Y-%m-%dT%H:%M:%SZ}", *parts, flush=True)  # noqa: T201 (the one place jobs print)


def duration(seconds: float) -> str:
    """How long something took, to read: ``45 s``, ``12 min``, ``1 h 05 min``."""
    if round(seconds) < MINUTE_S:
        return f"{round(seconds)} s"
    hours, minutes = divmod(round(seconds / MINUTE_S), 60)
    return f"{hours} h {minutes:02} min" if hours else f"{minutes} min"


@contextmanager
def stage(name: str) -> Generator[None]:
    """Say when the work in the block starts, and how long it took.

    It also goes above a function that is one stage: ``@stage("search index")``. Not above a generator: that
    would time its creation, not its work. A stage that fails never says it is done.
    """
    say(f"{name}: started")
    start = time.monotonic()
    yield
    say(f"{name}: done in {duration(time.monotonic() - start)}")


class Count:
    """How many items are done, said at most once every ``every`` seconds.

    For items that finish out of order or in a callback: ``add`` each one, then ``finish``. A loop over the
    items is simpler with ``counted``. ``total`` is None when nobody knows how many there are.
    """

    def __init__(self, name: str, total: int | None = None, *, every: float = EVERY_S) -> None:
        self.name, self.total, self.every = name, total, every
        self.done = 0
        self._lock = threading.Lock()
        self.start = self.last = time.monotonic()
        say(f"{name}: started" if total is None else f"{name}: started, {total:,} to do")

    def add(self, items: int = 1) -> None:
        """Count ``items`` more as done. Threads may call it at once."""
        with self._lock:
            self.done += items
            now = time.monotonic()
            if now - self.last >= self.every:
                self.last = now
                of = "" if self.total is None else f" of {self.total:,}"
                say(f"{self.name}: {self.done:,}{of} in {duration(now - self.start)}")

    def finish(self) -> None:
        """Say how many were done, and how long they took."""
        say(f"{self.name}: {self.done:,} done in {duration(time.monotonic() - self.start)}")


def counted(
    items: Iterable[T], name: str, *, total: int | None = None, every: float = EVERY_S
) -> Generator[T]:
    """The ``items``, saying how many are done and for how long, at most once every ``every`` seconds.

    ``total`` is how many there are, for a stream that does not know its length (``pool.map``, a generator).
    """
    count = Count(name, len(items) if total is None and isinstance(items, Sized) else total, every=every)
    for item in items:
        yield item
        count.add()
    count.finish()


def prune(root: Path, days: float = KEEP_DAYS) -> list[Path]:
    """Delete the files under ``root`` last written more than ``days`` ago; return them."""
    cutoff = (clock.now() - timedelta(days=days)).timestamp()
    old = sorted(path for path in root.rglob("*") if path.is_file() and path.stat().st_mtime < cutoff)
    for path in old:
        path.unlink()
    return old


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m pampa_common.log prune [ROOT] [--days N]``: prune the job logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prune"])
    parser.add_argument("root", nargs="?", type=Path, default=Path.home() / "pampa-logs")
    parser.add_argument("--days", type=float, default=KEEP_DAYS)
    args = parser.parse_args(argv)
    say(f"pruned {len(prune(args.root, args.days))} log files older than {args.days:g} days")


if __name__ == "__main__":
    main()
