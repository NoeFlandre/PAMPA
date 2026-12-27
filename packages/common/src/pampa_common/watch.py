"""Measure the memory and the time of a command, and stop it when it goes over a limit.

``python -m pampa_common.watch --gigabytes 16 --minutes 90 -- pampa-corpus explorer-build ...`` runs the
command, then writes one line on what it used. It exits with the command's own status, or with ``OVER`` when
it stopped the command. Without a limit, it only measures. ``pampa_common.limits`` watches a package's heavy
steps with it.

Memory is what the process and its children hold, without the files that the system keeps in its cache: that
part is given back when another program needs it. It is read from ``/proc``, so this runs on Linux only.
"""

import argparse
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

GIGABYTE = 10**9
EVERY = 0.05  # seconds between two readings of the memory
HELD = ("RssAnon:", "RssShmem:", "VmSwap:")  # the lines of /proc/<pid>/status that count
OVER = 124  # the exit status of a command stopped at a limit, as timeout(1) gives it


@dataclass(frozen=True)
class Limit:
    """The most memory and time that a process may take."""

    gigabytes: float = math.inf
    minutes: float = math.inf


@dataclass(frozen=True)
class Use:
    """What a process used, and why it stopped: ``memory``, ``time``, ``error``, or None when it went well."""

    peak: int
    seconds: float
    stopped: str | None


def _read(path: Path) -> str:
    """A file of ``/proc``, empty once its process is gone."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _processes(pid: int) -> Iterator[int]:
    """A process and all those it started, itself first."""
    yield pid
    for thread in Path(f"/proc/{pid}/task").glob("*"):
        for child in _read(thread / "children").split():
            yield from _processes(int(child))


def _held(pid: int) -> int:
    """The bytes that one process holds."""
    lines = _read(Path(f"/proc/{pid}/status")).splitlines()
    return sum(int(line.split()[1]) * 1024 for line in lines if line.startswith(HELD))


def memory(pid: int) -> int:
    """The bytes that a process and its children hold."""
    return sum(map(_held, _processes(pid)))


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Kill a process and its children."""
    for pid in list(_processes(process.pid)):
        with suppress(ProcessLookupError):  # it ended meanwhile
            os.kill(pid, signal.SIGKILL)
    process.wait()


def _over(limit: Limit, peak: int, seconds: float) -> str | None:
    """The limit that a process went over, if any."""
    if peak > limit.gigabytes * GIGABYTE:
        return "memory"
    return "time" if seconds > limit.minutes * 60 else None


def watch(process: subprocess.Popen[bytes], limit: Limit) -> Use:
    """Wait for ``process``, and stop it when it goes over ``limit``."""
    start, peak = time.monotonic(), 0
    while process.poll() is None:
        peak = max(peak, memory(process.pid))
        if stopped := _over(limit, peak, time.monotonic() - start):
            _stop(process)
            return Use(peak, time.monotonic() - start, stopped)
        time.sleep(EVERY)
    return Use(peak, time.monotonic() - start, "error" if process.returncode else None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pampa_common.watch", description="Measure the memory and the time of a command."
    )
    parser.add_argument("--gigabytes", type=float, default=math.inf, help="stop it over this memory")
    parser.add_argument("--minutes", type=float, default=math.inf, help="stop it after this time")
    parser.add_argument("command", nargs="+", help="the command and its options, after --")
    return parser


def main(argv: Sequence[str]) -> int:
    """Run a command, say what it used, and return its exit status, or ``OVER``."""
    options = _parser().parse_args(argv)
    process = subprocess.Popen(options.command)  # noqa: S603  the command that the caller gives
    use = watch(process, Limit(options.gigabytes, options.minutes))
    over = use.stopped not in {None, "error"}
    sys.stderr.write(
        f"used {use.peak / GIGABYTE:.1f} GB of memory and {use.seconds / 60:.1f} minutes"
        f"{f', stopped over its {use.stopped} limit' if over else ''}\n"
    )
    return OVER if over else process.wait()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
