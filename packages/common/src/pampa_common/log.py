"""Job logs: one timestamped line per step, and one folder per package that old logs leave.

``say`` is the one way a PAMPA job reports progress: a line on standard output, led by the UTC
time and flushed at once, so OAR's ``.out`` file shows where a long job is and when it got there.
Command-line results stay plain ``print`` or ``typer.echo`` output. Every Grid'5000 job writes its
OAR logs to ``~/pampa-logs/<repo>/<job id>.{out,err}``, on whatever site it
runs; the cleanup step of each package then runs ``python -m pampa_common.log prune`` so that
logs older than ``KEEP_DAYS`` go. Stdlib only.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

KEEP_DAYS = 30
DAY_SECONDS = 86_400


def unattended() -> bool:
    """True in a Grid'5000 job and a GitHub workflow: nobody watches, and only the log stays."""
    return "OAR_JOB_ID" in os.environ or "CI" in os.environ


def say(*parts: object) -> None:
    """Write one line to the job's log, led by the UTC time and flushed at once."""
    print(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}", *parts, flush=True)  # noqa: T201 (the one place jobs print)


def prune(root: Path, days: float = KEEP_DAYS) -> list[Path]:
    """Delete the files under ``root`` last written more than ``days`` ago; return them."""
    cutoff = time.time() - days * DAY_SECONDS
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
