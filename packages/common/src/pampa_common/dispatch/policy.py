"""When and in which queue a job may run: the Grid'5000 usage policy, for every launcher.

https://www.grid5000.fr/w/Grid5000:UsagePolicy and https://www.grid5000.fr/w/Production, as of 2026-11:

* Abaca (production) queue: no daily quota, jobs at any time.
* Default queue: on working days from 09:00 to 19:00 (Paris time) usage is capped per cluster and jobs must
  not cross 09:00 or 19:00. A job of one hour or less is exempt from the cap when it is submitted less than 10
  minutes before it starts. Public holidays are treated as working days, which is the stricter reading.
* Besteffort queue: jobs run on idle resources and are killed when others need them.

Two launching plans follow it. `free` submits one-hour jobs onto GPUs that are free now (`crosses_boundary`).
`feed` submits long workers that wait in the queue (`slot`, `must_cancel`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from time import time as unix_time
from zoneinfo import ZoneInfo

PARIS = ZoneInfo("Europe/Paris")
SATURDAY = 5  # date.weekday(): Monday is 0
DAY_START = time(9)
DAY_END = time(19)
MIN_WALLTIME = timedelta(hours=1)
SUBMIT_MARGIN = timedelta(minutes=30)  # a long default-queue job is submitted to end this long before 09:00
CANCEL_MARGIN = timedelta(minutes=10)  # and cancelled, still waiting, this long before it could cross


@dataclass(frozen=True)
class Pool:
    """The GPUs of one cluster, and the queue they are used through: "abaca", "default" or "besteffort"."""

    site: str
    cluster: str
    gpu_model: str
    memory_gb: int
    queue: str
    bf16: bool = True
    exotic: bool = False

    @property
    def place(self) -> str:
        """Its name in the logs and in the health record: `site/cluster`."""
        return f"{self.site}/{self.cluster}"


def paris_now() -> datetime:
    """The current time in Paris, the clock of the usage policy."""
    return datetime.fromtimestamp(unix_time(), PARIS)


def crosses_boundary(start: datetime, walltime: timedelta) -> bool:
    """Whether a job from `start` would run over a 09:00 or a 19:00, weekends included.

    Stricter than the policy: a default-queue job submitted at 08:27 on a Saturday was once scheduled for
    09:03.
    """
    local, end = start.astimezone(PARIS), start + walltime
    days = [local.date() + timedelta(days=n) for n in range(walltime.days + 2)]
    boundaries = [datetime.combine(day, hour, tzinfo=PARIS) for day in days for hour in (DAY_START, DAY_END)]
    return any(start < boundary < end for boundary in boundaries)


def restricted(now: datetime) -> bool:
    """Whether `now` is in the default queue's restricted time: working days, 09:00 to 19:00, Paris."""
    local = now.astimezone(PARIS)
    return local.weekday() < SATURDAY and DAY_START <= local.time() < DAY_END


def next_restricted_start(now: datetime) -> datetime:
    """The first 09:00 of a working day after `now`, in Paris time."""
    local = now.astimezone(PARIS)
    day = local.date() if local.time() < DAY_START else local.date() + timedelta(days=1)
    while day.weekday() >= SATURDAY:
        day += timedelta(days=1)
    return datetime.combine(day, DAY_START, tzinfo=PARIS)


def _default_walltime(now: datetime, walltime: timedelta) -> timedelta | None:
    """The walltime of a default-queue job submitted now, at most `walltime`, or None when none may be."""
    if restricted(now):
        return None
    left = next_restricted_start(now) - now.astimezone(PARIS) - SUBMIT_MARGIN
    allowed = min(walltime, timedelta(minutes=int(left.total_seconds() // 60)))
    return allowed if allowed >= min(MIN_WALLTIME, walltime) else None


def slot(queue: str, now: datetime, walltime: timedelta) -> tuple[str, timedelta]:
    """The queue and the walltime of a job submitted now on a cluster of `queue`, wanting `walltime`.

    A default-queue cluster is used through besteffort while its own queue is closed to the job.
    """
    if queue != "default":
        return queue, walltime
    allowed = _default_walltime(now, walltime)
    return ("besteffort", walltime) if allowed is None else ("default", allowed)


def must_cancel(queue: str, walltime: timedelta, now: datetime) -> bool:
    """Whether a waiting job must be cancelled: a default-queue job that could still cross 09:00."""
    if queue != "default":
        return False
    return restricted(now) or now + walltime > next_restricted_start(now) - CANCEL_MARGIN
