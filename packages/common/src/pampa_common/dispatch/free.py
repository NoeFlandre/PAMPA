"""The launching plan of one-hour GPU jobs on GPUs that are free now, for work that lives in one place.

The project is a TOML file (`load`). Its `pending` command prints the work left as JSON, and its jobs find
their work by themselves. Each cycle:

* cancels the jobs still waiting after STALE_WAIT_S: another queue has their GPU. That is a failure of the
  cluster
* submits jobs onto free GPUs, up to one per `items_per_job` units left and the caps, which count every job
  of the user, whichever tool submitted it. Between 09:00 and 19:00 boundaries only besteffort pools are used.

A job of one hour that starts at once is exempt from the daytime quota (`policy`).

Two things are given up. The `pending` command names the units that crash their jobs again and again. And a
work item is given up as a whole after MAX_NO_PROGRESS jobs in a row ended without progress, besteffort jobs
excepted: their site may stop them at any time. When a run ends with units given up, `pending --try-again`
tells the project to forget their crashes.
"""

from __future__ import annotations

import json
import math
import subprocess
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from itertools import islice
from typing import TYPE_CHECKING, Any

from pampa_common.dispatch.health import FOREVER
from pampa_common.dispatch.launcher import Plan, Submission
from pampa_common.dispatch.oar import Request
from pampa_common.dispatch.policy import Pool, crosses_boundary
from pampa_common.log import say

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime
    from pathlib import Path

    from pampa_common.dispatch.grid import Grid
    from pampa_common.dispatch.health import Health
    from pampa_common.dispatch.launcher import View
    from pampa_common.dispatch.state import State, Tracked

WALLTIME = timedelta(hours=1)
STALE_WAIT_S = 540.0
PENDING_TIMEOUT_S = 1800  # listing the work takes minutes at most
MAX_NO_PROGRESS = 3


@dataclass(frozen=True)
class Limits:
    """Caps on the user's jobs (per site, in total, in besteffort), on an item's, and units per job."""

    per_site: int = 24
    total: int = 60
    besteffort: int = 4
    per_item: int = 6
    items_per_job: int = 4

    def jobs_for(self, item: Item, busy: int) -> int:
        """How many jobs an item needs on top of the `busy` ones. A claimed unit needs no other job."""
        parallel = min(self.per_item, math.ceil(item.remaining / self.items_per_job))
        return min(parallel - busy, math.ceil((item.remaining - item.claimed) / self.items_per_job))


@dataclass(frozen=True)
class Project:
    """A project's settings.

    `pending` prints the work items, `job` runs on a GPU node, and `ready` is a shell test that passes on a
    site's frontend once the site can run `job`. The jobs log to `logs`, from the home folder.
    """

    name: str
    pending: str
    job: str
    ready: str
    logs: str
    pools: tuple[Pool, ...]
    limits: Limits = field(default_factory=Limits)


@dataclass(frozen=True)
class Item:
    """Work of one kind, as the `pending` command reports it: `remaining` units left, `done` finished.

    Of those left, `claimed` belong to a job already, which may have died since: no other job can take them
    yet. The units `given_up` are not among those left.
    """

    key: str
    memory_gb: int
    remaining: int
    done: int
    fp16_ok: bool = False
    claimed: int = 0
    given_up: Sequence[str] = ()


def _pool(entry: dict[str, Any]) -> Pool:
    return Pool(
        entry["site"],
        entry["cluster"],
        entry["gpu_model"],
        entry["memory_gb"],
        entry.get("queue", "default"),
        bf16=entry.get("bf16", True),
    )


def load(path: Path) -> Project:
    """Read a project's settings."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Project(
        name=raw["name"],
        pending=raw["pending"],
        job=raw["job"],
        ready=raw["ready"],
        logs=raw["logs"],
        pools=tuple(_pool(entry) for entry in raw["sites"]),
        limits=Limits(**raw.get("limits", {})),
    )


def pending(command: str) -> list[Item]:
    """The work items the project's `pending` command prints, in priority order."""
    out = subprocess.run(  # noqa: S602 (the project's own command)
        command, shell=True, capture_output=True, text=True, check=True, timeout=PENDING_TIMEOUT_S
    )
    return [Item(**item) for item in json.loads(out.stdout)]


def _name(key: str) -> str:
    """The name of an item in the health record."""
    return f"item:{key}"


class Filler:
    """The plan of one project."""

    def __init__(self, project: Project, read: Callable[[str], list[Item]] = pending) -> None:
        self.project, self._read = project, read
        self.items: list[Item] = []
        self._over = False

    def look(self, grid: Grid, site: str) -> Counter[str]:
        """The free GPUs of a site per ``cluster|gpu_model``, none when it cannot run the jobs."""
        say(f"policy {site}: {grid.usage(site)}")
        return grid.free_gpus(site) if grid.passes(site, self.project.ready) else Counter()

    def digest(
        self,
        ended: Sequence[Tracked],
        views: Mapping[str, View[Counter[str]]],  # noqa: ARG002 (the pending command says how the jobs did)
        health: Health,
        now: float,
    ) -> None:
        """Read the work left, and judge the jobs that ended by it."""
        self.items = self._read(self.project.pending)
        done = {item.key: item.done for item in self.items}
        for job in ended:
            progressed = done.get(job.key, math.inf) > job.progress
            if job.started or progressed:  # a short job starts and ends between two looks
                health.succeed(job.place)
                self._judge(job, health, now, progressed=progressed)
            else:
                health.fail(job.place, now)

    @staticmethod
    def _judge(job: Tracked, health: Health, now: float, *, progressed: bool) -> None:
        """A job made progress when its item's count grew since it was submitted, or when the item is gone."""
        if progressed:
            health.succeed(_name(job.key))
        elif job.queue != "besteffort":
            health.fail(_name(job.key), now, strikes=MAX_NO_PROGRESS, pause_s=FOREVER)

    def progress(self) -> dict[str, tuple[int, int]]:
        """Units done and in all, per item."""
        return {item.key: (item.done, item.done + item.remaining + len(item.given_up)) for item in self.items}

    def close(self) -> None:
        """Forget the crashes when the run is over. The jobs bring their results home themselves."""
        if self._over and any(item.given_up for item in self.items):
            self._read(f"{self.project.pending} --try-again")

    def plan(self, views: Mapping[str, View[Counter[str]]], state: State, now: datetime) -> Plan:
        """Cancel the jobs that did not start at once, and fill the free GPUs."""
        clock = now.timestamp()
        items, stuck = self._left(state.health, clock)
        self._over = not items
        return Plan(
            done=self._over,
            given_up=[unit for item in self.items for unit in item.given_up] + stuck,
            full=_full(views),
            cancel=[job for job in state.jobs if _stale(job, clock)],
            submit=self._fill(items, views, state, now),
        )

    def _left(self, health: Health, now: float) -> tuple[list[Item], list[str]]:
        """The items with work left, and a line for each of those given up as a whole."""
        items: list[Item] = []
        stuck: list[str] = []
        for item in (item for item in self.items if item.remaining > 0):
            if health.ok(_name(item.key), now):
                items.append(item)
            else:
                stuck.append(f"all of {item.key} ({MAX_NO_PROGRESS} jobs in a row without progress)")
        return items, stuck

    def _fill(
        self, items: list[Item], views: Mapping[str, View[Counter[str]]], state: State, now: datetime
    ) -> list[Submission]:
        """Jobs for the items in their order, each on the best free GPU that suits it."""
        usable = (pool for pool in self.project.pools if self._usable(pool, state.health, now))
        open_pools = sorted(usable, key=_preference)
        room = _Room(self.project.limits, views, state)
        return [job for item in items for job in self._jobs_for(item, open_pools, room, state)]

    def _jobs_for(self, item: Item, pools: list[Pool], room: _Room, state: State) -> list[Submission]:
        """The new jobs of an item: as many as it still wants, on the pools that suit it."""
        fitting = [pool for pool in pools if _fits(pool, item)]
        wanted = self.project.limits.jobs_for(item, state.busy_on(item.key))
        return [self._submission(item, pool) for pool in room.fill(fitting, wanted)]

    @staticmethod
    def _usable(pool: Pool, health: Health, now: datetime) -> bool:
        daytime = crosses_boundary(now, WALLTIME)
        return (pool.queue == "besteffort" or not daytime) and health.ok(pool.place, now.timestamp())

    def _submission(self, item: Item, pool: Pool) -> Submission:
        request = Request(
            name=f"{self.project.name}.{pool.cluster}",
            command=f"DTYPE={'bfloat16' if pool.bf16 else 'float16'} {self.project.job}",
            queue=pool.queue,
            resources="gpu=1",
            where=f"cluster='{pool.cluster}'",
            walltime=WALLTIME,
            logs=self.project.logs,
        )
        return Submission(pool.site, pool.cluster, request, key=item.key, progress=item.done)


def _stale(job: Tracked, now: float) -> bool:
    """Whether the job did not start at once, and must be cancelled."""
    return not (job.started or job.cancelled) and now - job.submitted > STALE_WAIT_S


def _full(views: Mapping[str, View[Any]]) -> list[str]:
    return [site for site, view in views.items() if view.spare_gb < 0]


def _fits(pool: Pool, item: Item) -> bool:
    """Whether the work fits in the GPU's memory and suits its dtype: Turing GPUs have no bf16."""
    return pool.memory_gb >= item.memory_gb and (pool.bf16 or item.fp16_ok)


def _preference(pool: Pool) -> tuple[bool, bool, int, str, str]:
    """Smallest first: default queue, then bf16, then the smallest GPU, so the large ones stay free."""
    return (pool.queue == "besteffort", not pool.bf16, pool.memory_gb, pool.site, pool.cluster)


def _every_job(views: Mapping[str, View[Any]], state: State) -> list[tuple[str, str]]:
    """The site and the queue of the user's jobs, those last seen on a site that is silent now included."""
    seen = [(site, job.queue) for site, view in views.items() for job in view.jobs]
    return seen + [(job.site, job.queue) for job in state.jobs if job.site not in views]


class _Room:
    """The free GPUs per pool, and the user's jobs against the caps."""

    def __init__(self, limits: Limits, views: Mapping[str, View[Any]], state: State) -> None:
        self.limits = limits
        jobs = _every_job(views, state)
        self.per_site = Counter(site for site, _ in jobs)
        self.besteffort = sum(queue == "besteffort" for _, queue in jobs)
        self.free = {site: view.seen for site, view in views.items() if view.spare_gb >= 0}
        self.waiting = state.waiting()

    def fill(self, pools: Sequence[Pool], wanted: int) -> list[Pool]:
        """The pools of up to `wanted` new jobs: every free GPU of the first pool, then of the second..."""
        gpus = (pool for pool in pools for _ in range(self._free(pool)))
        return list(islice((pool for pool in gpus if self._take(pool)), max(0, wanted)))

    def _free(self, pool: Pool) -> int:
        """The free GPUs of a pool, less the jobs that wait for one."""
        gpus = self.free.get(pool.site, Counter())[f"{pool.cluster}|{pool.gpu_model}"]
        return max(0, gpus - self.waiting[pool.place])

    def _take(self, pool: Pool) -> bool:
        """Count one more job on `pool`, if the caps allow it."""
        if not self._allowed(pool):
            return False
        self.waiting[pool.place] += 1
        self.per_site[pool.site] += 1
        self.besteffort += pool.queue == "besteffort"
        return True

    def _allowed(self, pool: Pool) -> bool:
        return (
            self.per_site[pool.site] < self.limits.per_site
            and self.per_site.total() < self.limits.total
            and (pool.queue != "besteffort" or self.besteffort < self.limits.besteffort)
        )
