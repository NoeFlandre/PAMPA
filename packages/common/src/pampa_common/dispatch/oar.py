"""OAR, the batch scheduler of Grid'5000: the jobs `oarstat` shows and the lines `oarsub` takes.

A launcher's jobs are named `<launcher>.<role>`: the cluster of a worker, `prepare` for the job that prepares
a site, `launcher` for the launcher itself. The name alone tells whose job it is, so launchers can share a
site and a launcher that lost its state finds its jobs again. Standard library only: the nodes run it with
their own Python.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datetime import timedelta

PREPARE = "prepare"
LAUNCHER = "launcher"
OAR_ID = re.compile(r"OAR_JOB_ID=(\d+)")
WAITING_STATES = frozenset({"Waiting", "Hold", "toLaunch", "toAckReservation"})
ENDED_STATES = frozenset({"Terminated", "Error", "toError"})


@dataclass(frozen=True)
class Job:
    """One job of the user that has not ended, whichever tool submitted it."""

    id: int
    name: str
    state: str
    queue: str
    walltime_s: int = 0

    @property
    def waiting(self) -> bool:
        """Whether the job has not started yet."""
        return self.state in WAITING_STATES

    @property
    def launches(self) -> bool:
        """Whether it is a launcher: it runs on a CPU for the others, so it takes no room from them."""
        return self.name.endswith(f".{LAUNCHER}")

    def role(self, launcher: str) -> str | None:
        """What the job does for `launcher` (a cluster, `prepare` or `launcher`), None for another's job."""
        name, _, role = self.name.rpartition(".")
        return role if name == launcher else None


@dataclass(frozen=True)
class Request:
    """A job to submit. `resources` is OAR's (`gpu=1`), `where` its property filter."""

    name: str
    command: str
    queue: str
    resources: str
    where: str
    walltime: timedelta
    logs: str
    exotic: bool = False
    after: int | None = None

    def argv(self) -> list[str]:
        """The arguments of `oarsub`. The logs go to `<logs>/<job id>.{out,err}`, from the home folder."""
        minutes = int(self.walltime.total_seconds() // 60)
        return [
            "oarsub",
            "-q",
            self.queue,
            *(["-t", "exotic"] if self.exotic else []),
            *([] if self.after is None else ["-a", str(self.after)]),
            "-n",
            self.name,
            "-p",
            self.where,
            "-l",
            f"{self.resources},walltime={minutes // 60}:{minutes % 60:02d}",
            "-O",
            f"{self.logs}/%jobid%.out",
            "-E",
            f"{self.logs}/%jobid%.err",
            self.command,
        ]


def parse_jobs(text: str) -> list[Job]:
    """The jobs that have not ended in the output of `oarstat -u -J`, which is empty when there is none."""
    raw = json.loads(text) if text.strip() else {}
    jobs = [_job(int(number), entry) for number, entry in raw.items()]
    return [job for job in jobs if job.state not in ENDED_STATES]


def _job(number: int, entry: dict[str, Any]) -> Job:
    return Job(
        number, entry.get("name") or "", entry["state"], _queue(entry), int(entry.get("walltime") or 0)
    )


def _queue(entry: dict[str, Any]) -> str:
    """The queue of a job. The production queues (abaca, production, p1 to p4) are all "abaca"."""
    if "besteffort" in entry.get("types", []):
        return "besteffort"
    return {None: "default", "default": "default", "besteffort": "besteffort"}.get(
        entry.get("queue"), "abaca"
    )


def submitted_id(output: str) -> int | None:
    """The id of the job that `oarsub` printed, or None when it refused the job."""
    match = OAR_ID.search(output)
    return int(match.group(1)) if match else None
