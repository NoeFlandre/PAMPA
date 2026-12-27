"""Keep one-hour GPU jobs running on free Grid'5000 GPUs until a project reports no pending work.

Each cycle: ask the project what is pending, drop ended jobs (counting those that made no progress),
cancel jobs left waiting, then place new jobs on free GPUs within the caps of
``pampa_common.dispatch.policy``.
Between 09:00 and 19:00 boundaries only besteffort pools are used. State is a small JSON file, saved
before any job is submitted so a killed dispatcher never counts an ended job twice.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pampa_common.dispatch import oar
from pampa_common.dispatch.config import Config, Pool, WorkItem, work_items
from pampa_common.dispatch.policy import (
    GpuPool,
    Pending,
    Placement,
    choose_placements,
    crosses_boundary,
    jobs_for,
    paris_now,
)
from pampa_common.files import save_text
from pampa_common.log import say

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime
    from pathlib import Path

STALE_WAIT_S = 540  # a job still waiting after this was not started at once: cancel it
MAX_NO_PROGRESS = 3  # jobs of an item ending without progress before the item is given up
MAX_FAILURES_PER_CLUSTER = 2  # refused submissions before a cluster is left alone
POLL_S = 300
PENDING_TIMEOUT_S = 1800  # listing the work takes minutes at most


@dataclass
class Grid:
    """The Grid'5000 calls the loop makes; tests replace them."""

    jobs: Callable[[str], list[oar.Job]] = oar.user_jobs
    free: Callable[[str], Counter[str]] = oar.free_gpus
    ready: Callable[[str, str], bool] = oar.ready
    submit: Callable[[str, str], int | None] = oar.submit
    cancel: Callable[[str, int], None] = oar.cancel
    usage: Callable[[str], str] = oar.usage


@dataclass
class State:
    """What the dispatcher remembers between cycles: its jobs, and the failures that stop it retrying."""

    jobs: list[dict[str, Any]] = field(default_factory=list)
    failures: dict[str, int] = field(default_factory=dict)
    no_progress: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> State:
        """Read the state file, or start empty."""
        return cls(**json.loads(path.read_bytes())) if path.exists() else cls()

    def save(self, path: Path) -> None:
        """Write the state file."""
        path.parent.mkdir(parents=True, exist_ok=True)  # pragma: no mutate (idempotent setup)
        save_text(path, json.dumps(self.__dict__, indent=2))


def pending(command: str) -> list[WorkItem]:
    """Run the project's ``pending`` command and parse its work items."""
    out = subprocess.run(  # noqa: S602 (the project's own command)
        command, shell=True, capture_output=True, text=True, check=True, timeout=PENDING_TIMEOUT_S
    ).stdout
    return work_items(out)


def refresh(
    state: State, active: dict[str, list[oar.Job]], progress: dict[str, int], now: float
) -> list[tuple[str, int]]:
    """Drop ended jobs and count those without progress; return the waiting jobs to cancel.

    A job left waiting counts as a failure of its cluster: one that shows free GPUs but does not start
    this user's jobs (another queue has them) is left alone after ``MAX_FAILURES_PER_CLUSTER``.
    """
    live = _drop_ended(state, _states(active), progress)
    _forgive(state, live)
    state.jobs, stale = _split_stale(live, now)
    for job in stale:
        _fail(state, f"{job['site']}/{job['cluster']}")
    return [_ref(job) for job in stale]


def _fail(state: State, cluster: str) -> None:
    state.failures[cluster] = state.failures.get(cluster, 0) + 1


def _forgive(state: State, live: list[dict[str, Any]]) -> None:
    """A cluster that runs one of the jobs is healthy again: only consecutive failures drop it."""
    for job in live:
        if job["state"] == "Running":
            state.failures.pop(f"{job['site']}/{job['cluster']}", None)


def _states(active: dict[str, list[oar.Job]]) -> dict[tuple[str, int], str]:
    return {(site, job.id): job.state for site, job in _flat(active)}


def _split_stale(live: list[dict[str, Any]], now: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Jobs to keep, and those waiting too long."""
    return [job for job in live if not _stale(job, now)], [job for job in live if _stale(job, now)]


def _flat(active: dict[str, list[oar.Job]]) -> list[tuple[str, oar.Job]]:
    return [(site, job) for site, jobs in active.items() for job in jobs]


def _ref(job: dict[str, Any]) -> tuple[str, int]:
    return str(job["site"]), int(job["id"])


def _drop_ended(
    state: State, states: dict[tuple[str, int], str], progress: dict[str, int]
) -> list[dict[str, Any]]:
    """Count the progress of jobs no longer listed; the others with their current state."""
    for job in state.jobs:
        if _ref(job) not in states:
            _count_progress(state, job, progress)
    return [{**job, "state": states[_ref(job)]} for job in state.jobs if _ref(job) in states]


def _stale(job: dict[str, Any], now: float) -> bool:
    return bool(job["state"] == "Waiting" and now - job["submitted"] > STALE_WAIT_S)


def _count_progress(state: State, job: dict[str, Any], progress: dict[str, int]) -> None:
    key = job["key"]
    progressed = progress.get(key, -math.inf) < job["progress_at_submit"]
    state.no_progress[key] = 0 if progressed else state.no_progress.get(key, 0) + 1


def orphans(name: str, state: State, active: dict[str, list[oar.Job]]) -> list[tuple[str, int]]:
    """Waiting jobs named like this dispatcher's that it does not track: they would never be cancelled."""
    tracked = {_ref(job) for job in state.jobs}
    return [
        (site, job.id)
        for site, job in _flat(active)
        if _ours_waiting(job, name) and (site, job.id) not in tracked
    ]


def _ours_waiting(job: oar.Job, name: str) -> bool:
    return job.name == name and job.state == "Waiting"


def gpu_pools(config: Config, state: State, free: dict[str, Counter[str]], *, daytime: bool) -> list[GpuPool]:
    """Free GPUs per usable pool; only besteffort pools by day."""
    usable = [pool for pool in config.pools if pool.site in free and _usable(pool, state, daytime=daytime)]
    return [_gpu_pool(pool, free[pool.site], state) for pool in usable]


def _usable(pool: Pool, state: State, *, daytime: bool) -> bool:
    healthy = state.failures.get(f"{pool.site}/{pool.cluster}", 0) < MAX_FAILURES_PER_CLUSTER
    return healthy and (pool.besteffort or not daytime)


def _gpu_pool(pool: Pool, free: Counter[str], state: State) -> GpuPool:
    waiting = sum(
        job["site"] == pool.site and job["cluster"] == pool.cluster and job["state"] == "Waiting"
        for job in state.jobs
    )
    count = max(0, free[f"{pool.cluster}|{pool.gpu_model}"] - waiting)
    return GpuPool(pool.site, pool.cluster, pool.memory_gb, count, pool.bf16, pool.besteffort)


def wanted(config: Config, items: list[WorkItem], state: State) -> list[Pending]:
    """New jobs per item: enough to reach its target, none for an exclusive item still running."""
    running = Counter(job["key"] for job in state.jobs)
    counts = [(item, _new_jobs(item, running[item.key], config, state)) for item in items]
    return [Pending(item.key, item.memory_gb, item.fp16_ok, new) for item, new in counts if new > 0]


def _open(item: WorkItem, state: State) -> bool:
    """True while an item has work left and has not been given up."""
    return item.remaining > 0 and state.no_progress.get(item.key, 0) < MAX_NO_PROGRESS


def _new_jobs(item: WorkItem, running: int, config: Config, state: State) -> int:
    if not _open(item, state) or (item.exclusive and running):
        return 0
    return jobs_for(item.remaining, config.limits) - running


def job_env(item: WorkItem, placement: Placement) -> dict[str, str]:
    """A job's environment: the item's own variables, its key, dtype and shard."""
    return {
        **item.env,
        "WORK_KEY": item.key,
        "DTYPE": placement.dtype,
        "SHARD_INDEX": str(placement.shard_index),
        "SHARD_COUNT": str(placement.shard_count),
    }


def launch(
    config: Config,
    grid: Grid,
    state: State,
    placements: list[Placement],
    *,
    items: list[WorkItem],
    now: float,
) -> None:
    """Submit the placed jobs and track each one that OAR accepted; a refusal counts against its cluster."""
    by_key = {item.key: item for item in items}
    for placement in placements:
        item = by_key[placement.key]
        line = oar.submit_command(
            config.name,
            placement.cluster,
            placement.queue,
            minutes=config.minutes,
            env=job_env(item, placement),
            command=config.job,
        )
        job_id = grid.submit(placement.site, line)
        cluster = f"{placement.site}/{placement.cluster}"
        say(f"-> {placement.key} on {cluster} ({placement.queue}): {job_id or 'refused'}")
        if job_id is None:
            _fail(state, cluster)
            continue
        state.jobs.append(
            {
                "id": job_id,
                "site": placement.site,
                "cluster": placement.cluster,
                "key": placement.key,
                "submitted": now,
                "state": "Waiting",
                "progress_at_submit": item.progress,
                "queue": placement.queue,
            }
        )


def finished(items: list[WorkItem], state: State) -> bool:
    """True once every item is done or given up after jobs that made no progress."""
    return not any(_open(item, state) for item in items)


def summary(items: list[WorkItem], state: State, placements: list[Placement]) -> str:
    """One log line: the work left, the jobs tracked and the jobs placed this cycle."""
    remaining = ", ".join(f"{item.key} {item.remaining}" for item in items)
    return f"remaining {remaining or 'none'}; tracked jobs {len(state.jobs)}; new {len(placements)}"


@dataclass
class Dispatcher:
    """The dispatcher of one project: its settings, state file and Grid'5000 calls."""

    config: Config
    state_file: Path
    grid: Grid = field(default_factory=Grid)
    dry_run: bool = False

    def cycle(self, now: datetime) -> bool:
        """One pass; returns True when nothing is left to do."""
        state = State.load(self.state_file)
        items = pending(self.config.pending)
        active = self._active()
        stale = refresh(state, active, {item.key: item.progress for item in items}, now.timestamp())
        state.save(self.state_file)
        for site, job_id in dict.fromkeys(stale + orphans(self.config.name, state, active)):
            self.grid.cancel(site, job_id)
        placements = self._placements(state, items, active, now)
        say(summary(items, state, placements))
        self._launch(state, placements, items, now)
        for site in active:
            say(f"policy {site}: {self.grid.usage(site)}")
        return finished(items, state)

    def _active(self) -> dict[str, list[oar.Job]]:
        """The user's active jobs on every ready site."""
        sites = [site for site in self.config.sites if self.grid.ready(site, self.config.ready)]
        return {site: self.grid.jobs(site) for site in sites}

    def _launch(
        self, state: State, placements: list[Placement], items: list[WorkItem], now: datetime
    ) -> None:
        if not self.dry_run:
            launch(self.config, self.grid, state, placements, items=items, now=now.timestamp())
            state.save(self.state_file)

    def _placements(
        self, state: State, items: list[WorkItem], active: dict[str, list[oar.Job]], now: datetime
    ) -> list[Placement]:
        free = {site: self.grid.free(site) for site in active}
        return choose_placements(
            wanted(self.config, items, state),
            gpu_pools(self.config, state, free, daytime=crosses_boundary(now, self.config.minutes)),
            limits=self.config.limits,
            running_per_site={site: len(jobs) for site, jobs in active.items()},
            running_besteffort=sum(job.besteffort for jobs in active.values() for job in jobs),
        )

    def run(
        self, clock: Callable[[], datetime] = paris_now, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        """Cycle every ``POLL_S`` seconds until nothing is left; a failed cycle is retried."""
        while True:
            try:
                if self.cycle(clock()) or self.dry_run:
                    return
            except Exception as error:  # noqa: BLE001 (ssh, OAR or the project's command failing: retry next cycle)
                say(f"cycle failed, retrying in {POLL_S}s: {error!r}")
            sleep(POLL_S)
