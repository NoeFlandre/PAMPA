"""The launcher: keeps a project's jobs running on Grid'5000 until its work is done.

Every project uses this loop. What differs is the plan: `free` puts one-hour jobs on GPUs that are free now,
`feed` keeps long workers queued and brings them their work. Each cycle:

* looks at every site: what the plan needs to know there, then the user's jobs
* updates its jobs, takes back those it had lost track of (their names say they are its own), and gives those
  that ended to the plan, which counts what failed (`health`)
* applies the plan: queue moves, cancellations, submissions.

A site that does not answer is left out of the cycle, and its jobs keep the state they had. A site whose home
is nearly full (`storage`) gets nothing new until there is room again. The state is saved before anything is
submitted, so a killed launcher never counts an ended job twice. A cycle that fails is tried again at the next
one.

Work that keeps crashing is given up, so that the launcher can end. It is listed in every report, and the next
launcher tries it again.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from pampa_common.dispatch import status
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.policy import paris_now
from pampa_common.dispatch.state import State, Tracked
from pampa_common.dispatch.storage import RESERVE_GB
from pampa_common.files import save_text
from pampa_common.log import say

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime
    from pathlib import Path

    from pampa_common.dispatch.grid import Grid
    from pampa_common.dispatch.health import Health
    from pampa_common.dispatch.oar import Job, Request

DONE, FAILED, HAND_OVER, GAPS = 0, 1, 3, 4  # the exit statuses `relay` reads
MAX_FAILED_CYCLES = 5  # cycles failing in a row, with none that ever worked, before the launcher stops
GRACE_S = 600.0  # a job of a silent site is forgotten this long after its walltime

Seen = TypeVar("Seen")


@dataclass(frozen=True)
class View(Generic[Seen]):
    """What a site shows in one cycle: what the plan looked at, the jobs (no launchers), and the storage."""

    seen: Seen
    jobs: list[Job]
    room_gb: float

    @property
    def spare_gb(self) -> float:
        """What may still be written in the home: its room, less the reserve."""
        return self.room_gb - RESERVE_GB


@dataclass(frozen=True)
class Move:
    """One command for the work folder `root` of a site (`worksite.run`)."""

    site: str
    root: str
    command: str
    items: Sequence[str]


@dataclass(frozen=True)
class Submission:
    """One job to submit on a site, for its cluster or `prepare` (`role`) and maybe one work item (`key`)."""

    site: str
    role: str
    request: Request
    key: str = ""
    progress: int = 0


@dataclass(frozen=True)
class Plan:
    """What one cycle does. `done`: nothing is left to do, now or later, except the work `given_up`."""

    done: bool
    given_up: list[str] = field(default_factory=list)
    full: list[str] = field(default_factory=list)  # the sites that get nothing new for lack of storage
    moves: list[Move] = field(default_factory=list)
    cancel: list[Tracked] = field(default_factory=list)
    submit: list[Submission] = field(default_factory=list)


class Planner(Protocol[Seen]):  # pragma: no mutate block (signatures only)
    """What a way of launching decides. Only `look`, `digest` and `close` may reach a site or the Hub."""

    def look(self, grid: Grid, site: str) -> Seen:
        """What the plan needs to know of a site."""

    def digest(
        self,
        ended: Sequence[Tracked],
        views: Mapping[str, View[Seen]],
        health: Health,
        now: float,
    ) -> None:
        """Take in what changed: the results to collect, and how the jobs that ended did."""

    def plan(self, views: Mapping[str, View[Seen]], state: State, now: datetime) -> Plan:
        """What to do now."""

    def progress(self) -> dict[str, tuple[int, int]]:
        """Units done and units in all, per group of work."""

    def close(self) -> None:
        """Bring what was collected to its final place: the launcher stops."""


class Launcher(Generic[Seen]):
    """The launcher `name` on `sites`, with its state file and its progress report (`status`)."""

    def __init__(
        self,
        name: str,
        sites: Sequence[str],
        planner: Planner[Seen],
        grid: Grid,
        *,
        state_file: Path,
        status_file: Path | None = None,
    ) -> None:
        self.name, self.sites, self.planner, self.grid = name, sorted(set(sites)), planner, grid
        self.state_file, self.status_file = state_file, status_file
        self.state = State.load(state_file)
        self.given_up: list[str] = []

    def _try(self, what: str, action: Callable[[], object]) -> None:
        try:
            action()
        except GridError as error:
            say(f"{what}: {error}")

    def _look(self) -> dict[str, View[Seen]]:
        """Every site that answers. Its jobs come last, so a claim is never newer than the job list."""
        views: dict[str, View[Seen]] = {}
        for site in self.sites:
            self._try(site, lambda site=site: views.update({site: self._view(site)}))
        return views

    def _view(self, site: str) -> View[Seen]:
        seen = self.planner.look(self.grid, site)
        jobs = [job for job in self.grid.jobs(site) if not job.launches]
        return View(seen, jobs, self.grid.room_gb(site))

    def _own(self, view: View[Seen]) -> dict[int, tuple[str, Job]]:
        """The jobs of this launcher on a site, with their roles."""
        roles = ((job, job.role(self.name)) for job in view.jobs)
        return {job.id: (role, job) for job, role in roles if role is not None}

    def _update(self, site: str, view: View[Seen], now: float) -> list[Tracked]:
        """Take in the jobs of a site, and return those that ended."""
        own, tracked = self._own(view), self.state.on(site)
        for number, (role, job) in own.items():
            if number not in tracked:
                tracked[number] = Tracked(number, site, role, job.queue, job.walltime_s, now, now)
                self.state.jobs.append(tracked[number])
            tracked[number].update(job, now)
        return [job for number, job in tracked.items() if number not in own]

    def _lost(self, views: Mapping[str, View[Seen]], now: float) -> list[Tracked]:
        """The jobs of silent sites that must have ended since: nobody can say how they did."""
        return [
            job
            for job in self.state.jobs
            if job.site not in views and now - job.seen > job.walltime_s + GRACE_S
        ]

    def cycle(self, now: datetime) -> bool:
        """One cycle. True once nothing is left to do."""
        clock = now.timestamp()
        views = self._look()
        ended = [job for site, view in views.items() for job in self._update(site, view, clock)]
        self.planner.digest(ended, views, self.state.health, clock)
        gone = [*ended, *self._lost(views, clock)]
        self.state.jobs = [job for job in self.state.jobs if job not in gone]
        plan = self.planner.plan(views, self.state, now)
        self.given_up = plan.given_up
        self._report(views, plan, now)
        self.state.save(self.state_file)
        self._apply(plan, clock)
        self.state.save(self.state_file)
        return plan.done

    def preview(self, now: datetime) -> list[str]:
        """What a cycle would submit now, one line per job. Nothing is submitted, cancelled or saved."""
        views = self._look()
        self.planner.digest([], views, self.state.health, now.timestamp())
        plan = self.planner.plan(views, self.state, now)
        return [f"{job.site}/{job.role} ({job.request.queue}): {job.request.command}" for job in plan.submit]

    def _apply(self, plan: Plan, now: float) -> None:
        for move in plan.moves:
            self._try(
                f"{move.site}: {move.command}",
                lambda m=move: self.grid.folder(m.site, m.root, m.command, m.items),
            )
        by_site: dict[str, list[Tracked]] = defaultdict(list)
        for job in plan.cancel:
            by_site[job.site].append(job)
        for site, jobs in by_site.items():
            self._try(f"{site}: cancel", lambda s=site, j=jobs: self._cancel(s, j))
        for submission in plan.submit:
            self._try(submission.site, lambda s=submission: self._submit(s, now))

    def _cancel(self, site: str, jobs: list[Tracked]) -> None:
        for job in jobs:
            job.cancelled = True
        self.grid.cancel(site, [job.id for job in jobs])

    def _submit(self, new: Submission, now: float) -> None:
        """Submit a job and track it. A refusal is a failure of its cluster."""
        number = self.grid.submit(new.site, new.request)
        say(f"{new.site}/{new.role} ({new.request.queue}): {number or 'refused'}")
        if number is None:
            self.state.health.fail(f"{new.site}/{new.role}", now)
            return
        walltime = int(new.request.walltime.total_seconds())
        self.state.jobs.append(
            Tracked(
                number,
                new.site,
                new.role,
                new.request.queue,
                walltime,
                now,
                now,
                key=new.key,
                progress=new.progress,
            )
        )

    def _report(self, views: Mapping[str, View[Seen]], plan: Plan, now: datetime) -> None:
        """Log the cycle in one line, and write the progress report for `python3 status.py`."""
        groups, state = self.planner.progress(), self.state
        report = status.summary(
            self.name,
            groups,
            state,
            now,
            silent=sorted(set(self.sites) - set(views)),
            full=plan.full,
            given_up=plan.given_up,
        )
        state.history = status.record(state.history, now.timestamp(), report["done"])
        started = sum(job.started for job in state.jobs)
        waiting = len(state.jobs) - started
        say(f"{report['done']}/{report['total']} done, jobs running {started}, waiting {waiting}")
        for note in status.notes(report):
            say(note)
        self._write(report)

    def _write(self, report: dict[str, Any]) -> None:
        if self.status_file is not None:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            save_text(self.status_file, json.dumps(report, indent=1))

    def run(
        self,
        *,
        budget_s: float,
        poll_s: float,
        clock: Callable[[], datetime] = paris_now,
        sleep: Callable[[float], None] = time.sleep,
    ) -> int:
        """Cycle every `poll_s` seconds until done (0) or until `budget_s` seconds have passed (3).

        Status 4 when all is done except work that was given up.
        Status 1 when the first MAX_FAILED_CYCLES cycles all failed: another launcher would fail too.
        """
        start, worked, failed = clock(), False, 0
        while (clock() - start).total_seconds() < budget_s:
            outcome = self._attempt(clock())
            if outcome:
                return self._finish()
            worked |= outcome is not None
            failed += outcome is None
            if failed >= MAX_FAILED_CYCLES and not worked:
                return FAILED
            sleep(poll_s)
        self.planner.close()
        return HAND_OVER

    def _finish(self) -> int:
        self.planner.close()
        self.state_file.unlink(missing_ok=True)  # the next run starts afresh
        return GAPS if self.given_up else DONE

    def _attempt(self, now: datetime) -> bool | None:
        """A cycle's answer, None when it failed."""
        try:
            return self.cycle(now)
        except Exception as error:  # noqa: BLE001 (the Hub or the project's own command: try again)
            say(f"cycle failed, trying again: {error!r}")
            return None
