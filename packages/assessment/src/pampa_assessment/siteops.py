"""Small queue operations the controller runs on a site frontend over ssh.

Usage: ``python3 -m pampa_assessment.siteops <root> <command> [args]``
with ``snapshot``, ``enqueue <i,j,...>``, ``dequeue <i,j,...>`` or
``release <job,...>``. Every command prints one JSON object. Standard library
only, so the system Python of a frontend can run it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pampa_assessment.workqueue import dequeue, enqueue, release, snapshot

if TYPE_CHECKING:
    from collections.abc import Callable


def parse_numbers(text: str) -> list[int]:
    """Read a comma-separated list of integers; an empty text gives no numbers."""
    return [int(part) for part in text.split(",") if part]


def parse_names(text: str) -> list[str]:
    """Read a comma-separated list of names."""
    return [part for part in text.split(",") if part]


def describe(root: Path, read_jobs: Callable[[], str]) -> dict[str, object]:
    """Return the site snapshot and the account's jobs as one JSON-ready dict.

    The folders are listed before the jobs, so a claim is never matched against
    a job list older than the claim.
    """
    found = snapshot(root)
    jobs_json = read_jobs()
    return {
        "queue": sorted(found.queue),
        "claimed": {job: sorted(items) for job, items in found.claimed.items()},
        "outbox": sorted(found.outbox),
        "jobs": json.loads(jobs_json) if jobs_json.strip() else {},
    }


def execute(
    root: Path,
    command: str,
    argument: str,
    read_jobs: Callable[[], str],
) -> dict[str, object]:
    """Run one command and return its JSON-ready result."""
    if command == "snapshot":
        return describe(root, read_jobs)
    handler = HANDLERS.get(command)
    if handler is None:
        msg = f"unknown command: {command}"
        raise ValueError(msg)
    return handler(root, argument)


def _enqueue(root: Path, argument: str) -> dict[str, object]:
    items = parse_numbers(argument)
    enqueue(root, items)
    return {"enqueued": items}


def _dequeue(root: Path, argument: str) -> dict[str, object]:
    return {"dequeued": dequeue(root, parse_numbers(argument))}


def _release(root: Path, argument: str) -> dict[str, object]:
    return {"released": {job: release(root, job) for job in parse_names(argument)}}


HANDLERS: dict[str, Callable[[Path, str], dict[str, object]]] = {
    "enqueue": _enqueue,
    "dequeue": _dequeue,
    "release": _release,
}


def _oarstat() -> str:
    result = subprocess.run(
        ["oarstat", "-u", "-J"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    return result.stdout


def main(argv: list[str]) -> int:
    """Entry point: ``siteops <root> <command> [argument]``."""
    root, command, *rest = argv
    result = execute(Path(root).expanduser(), command, "".join(rest), _oarstat)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
