"""The chain of launcher jobs: each one queues the next, so a launcher outlives its walltime and its node.

`python3 -m pampa_common.dispatch.relay start NAME --script SCRIPT` submits the first launcher job of NAME,
unless one is there already. SCRIPT, run from the home folder, wraps the launcher's command line in

    python3 -m pampa_common.dispatch.relay run NAME --script SCRIPT -- COMMAND...

which steps aside for an older launcher, queues its successor (it starts when this job ends, for whatever
reason), and runs COMMAND. The exit status of COMMAND decides what follows:

  0       done: the successor is cancelled
  4       done, except the work given up after its crashes: the successor is cancelled. `start` tries it again
  3       the time is spent: the successor takes over
  other   a failure: the successor tries again, MAX_FAILURES times in a row at most

Standard library only: a CPU node runs it with its own Python, before anything is installed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pampa_common.dispatch.grid import Grid, GridError
from pampa_common.dispatch.launcher import DONE, GAPS, HAND_OVER
from pampa_common.dispatch.oar import LAUNCHER, Request
from pampa_common.files import save_text
from pampa_common.log import say

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pampa_common.dispatch.oar import Job

STATE_DIR = Path(".cache/pampa-dispatch")  # under the home folder
MAX_FAILURES = 5
TRIES = 15
RETRY_S = 60.0

T = TypeVar("T")


def this_site() -> str:
    """The Grid'5000 site of this machine, from its full name (`gres-1.nancy.grid5000.fr`)."""
    name = subprocess.run(["hostname", "-f"], capture_output=True, text=True, check=True, timeout=60).stdout
    return name.split(".")[1]


def insist(action: Callable[[], T], sleep: Callable[[float], None] = time.sleep) -> T:
    """The answer of the frontend, asked again every RETRY_S when it is silent: the chain hangs on it."""
    for _ in range(TRIES - 1):
        try:
            return action()
        except GridError as error:
            say(f"trying again in {RETRY_S:.0f} s: {error}")
            sleep(RETRY_S)
    return action()


@dataclass
class Relay:
    """The chain of the launcher `name` on its home site."""

    name: str
    script: str
    logs: str
    hours: int
    grid: Grid
    site: str
    home: Path

    @property
    def failures(self) -> Path:
        """The file that counts the launchers that failed in a row."""
        return self.home / STATE_DIR / f"{self.name}.failures"

    def _launchers(self, but: int | None = None) -> list[Job]:
        return [job for job in self.grid.jobs(self.site) if job.role(self.name) == LAUNCHER and job.id != but]

    def _submit(self, after: int | None = None) -> int:
        request = Request(
            name=f"{self.name}.{LAUNCHER}",
            command=self.script,
            queue="abaca",
            resources="core=4",
            where="gpu_count=0",
            walltime=timedelta(hours=self.hours),
            logs=self.logs,
            after=after,
        )
        number = self.grid.submit(self.site, request)
        if number is None:
            raise GridError(f"{self.site} refused the launcher {self.name}")
        return number

    def start(self) -> None:
        """Submit the first launcher, unless one is running or waiting."""
        if there := self._launchers():
            say(f"{self.name}: launcher {there[0].id} is already {there[0].state.lower()}")
            return
        self.failures.unlink(missing_ok=True)
        say(f"{self.name}: launcher submitted, OAR_JOB_ID={self._submit()}")

    def run(self, own: int, command: Callable[[], int]) -> int:
        """Queue the successor of the launcher job `own`, run `command`, and act on its status."""
        others = insist(lambda: self._launchers(but=own))
        if any(not job.waiting and job.id < own for job in others):
            say(f"{self.name}: an older launcher is running, leaving")
            return DONE
        successor = self._successor(own, others)
        say(f"{self.name}: launcher {own}, successor {successor}")
        status = command()
        say(f"{self.name}: launcher {own} stopped with status {status}")
        if self._ends(status):
            insist(lambda: self.grid.cancel(self.site, [successor]))
        return {HAND_OVER: DONE}.get(status, status)

    def _successor(self, own: int, others: Sequence[Job]) -> int:
        """The launcher that waits already, or a new one that starts when `own` ends."""
        waiting = [job.id for job in others if job.waiting]
        return waiting[0] if waiting else insist(lambda: self._submit(after=own))

    def _ends(self, status: int) -> bool:
        """Whether the chain ends here: nothing is left to do, or too many launchers failed in a row."""
        if status in (DONE, GAPS):
            return True
        if status == HAND_OVER:
            self.failures.unlink(missing_ok=True)
            return False
        return self._failed_too_often()

    def _failed_too_often(self) -> bool:
        """Count one more failure in a row, up to MAX_FAILURES."""
        count = int(self.failures.read_text(encoding="utf-8")) if self.failures.exists() else 0
        self.failures.parent.mkdir(parents=True, exist_ok=True)
        save_text(self.failures, str(count + 1))
        if count + 1 < MAX_FAILURES:
            return False
        say(f"{self.name}: {MAX_FAILURES} launchers in a row failed. Fix the cause above and start it again")
        self.failures.unlink()
        return True


def parser() -> argparse.ArgumentParser:
    """Return the command line's parser: `start NAME` and `run NAME -- COMMAND...`."""
    out = argparse.ArgumentParser(prog="python3 -m pampa_common.dispatch.relay")
    out.add_argument("action", choices=["start", "run"])
    out.add_argument("name")
    out.add_argument("--script", required=True, help="the job's command line, from the home folder")
    out.add_argument("--logs", required=True, help="the folder of the job's logs, from the home folder")
    out.add_argument("--hours", type=int, default=12, help="the walltime of a launcher job")
    return out


def main(argv: Sequence[str], grid: Grid | None = None) -> int:
    """Run one of the two actions."""
    at = argv.index("--") if "--" in argv else len(argv)
    args = parser().parse_args(argv[:at])
    relay = Relay(args.name, args.script, args.logs, args.hours, grid or Grid(), this_site(), Path.home())
    if args.action == "start":
        relay.start()
        return DONE
    command = argv[at + 1 :]
    # The launcher ends by itself before the walltime of its job.
    # ast-grep-ignore: timeouts
    return relay.run(int(os.environ["OAR_JOB_ID"]), lambda: subprocess.run(command, check=False).returncode)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
