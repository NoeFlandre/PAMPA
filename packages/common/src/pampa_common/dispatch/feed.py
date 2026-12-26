"""The launching plan of long GPU workers that take their work from a queue in their site's home (`worksite`).

The work is a list of items. An item is finished once its result is collected or in an outbox, in flight while
queued on a site or claimed by a worker, and unassigned otherwise. Each cycle:

* gives up the items that crashed MAX_CRASHES workers (`worksite`)
* collects the outboxes (`Store`)
* gives the items of ended workers back to their site's queue
* takes back the queued items that are finished, and those beyond `queue_depth` per running worker of the
  site, so idle sites never hold work that busy sites could do. A site also holds no more items than its home
  has room for, once each has its result (`item_gb`)
* tops up the queue of every site with running workers
* cancels the waiting workers of the sites without room for the items of one more worker, those the work left
  does not need, newest first, and default-queue workers that could cross 09:00
* submits workers while the work left gives each `items_per_worker` items: one per cluster of a prepared
  site, then a second one, up to `waiting_per_cluster` waiting jobs per cluster and the cap of each queue
* submits the job that prepares a site, when the project has one, the site is not ready and its home has room.
  Meanwhile the site gets no items.

A worker that ended without a finished item although there was work for it, or that never started, is a
failure of its cluster.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from itertools import islice
from typing import TYPE_CHECKING, Protocol

from pampa_common.dispatch.launcher import Move, Plan, Submission
from pampa_common.dispatch.oar import PREPARE, Request
from pampa_common.dispatch.policy import must_cancel, slot
from pampa_common.dispatch.worksite import MAX_CRASHES

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
    from datetime import datetime

    from pampa_common.dispatch.grid import Grid
    from pampa_common.dispatch.health import Health
    from pampa_common.dispatch.launcher import View
    from pampa_common.dispatch.policy import Pool
    from pampa_common.dispatch.state import State, Tracked

    Slot = tuple[Pool, str, timedelta]  # where a worker may go, in which queue and for how long

PREPARE_WALLTIME = timedelta(hours=1)
PREPARE_PAUSE_S = 1800.0  # a site whose preparation failed is not prepared again for this long


@dataclass(frozen=True)
class Limits:
    """Caps on the launcher's jobs per queue (running and waiting), and how far ahead it submits and feeds."""

    abaca: int = 60
    besteffort: int = 0
    default: int = 0
    waiting_per_cluster: int = 2  # so the queues are not flooded
    items_per_worker: int = 4  # no new worker unless the work left gives each worker this many items
    queue_depth: int = 12  # items queued on a site per running worker: a full batch and the next one

    def cap(self, queue: str) -> int:
        """The cap of a queue."""
        return {"abaca": self.abaca, "besteffort": self.besteffort, "default": self.default}[queue]


@dataclass(frozen=True)
class Project:
    """The workers of a project: where they run, their work folder in each home, and their commands.

    `worker` gives a worker's command from the minutes of its walltime. `prepare`, when given, is the command
    of the job that makes a site ready, which then writes `version` to the folder's READY file. It adds up to
    `prepare_gb` to the home.
    """

    name: str
    root: str
    logs: str
    pools: tuple[Pool, ...]
    limits: Limits
    walltime: timedelta
    item_gb: float  # the size of the largest result
    worker: Callable[[int], str]
    prepare: str = ""
    version: str | None = None
    prepare_gb: float = 0.0


class Store(Protocol):  # pragma: no mutate block (signatures only)
    """Where the results of a project go."""

    finished: set[str]

    def collect(self, site: str, outbox: list[str], now: float) -> None:
        """Take the results of a site's outbox, and add to `finished` those that are safe."""

    def close(self) -> None:
        """Bring the collected results to their final place: the launcher stops."""


@dataclass(frozen=True)
class Shelf:
    """The work folder of a site (`WorkSite.snapshot`)."""

    queue: list[str] = field(default_factory=list)
    claimed: dict[str, list[str]] = field(default_factory=dict)
    outbox: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    crashes: dict[str, int] = field(default_factory=dict)
    ready: str | None = None

    def held(self) -> int:
        """The items claimed by its workers."""
        return sum(map(len, self.claimed.values()))


@dataclass(frozen=True)
class _Work:
    """The items with a result (collected or in an outbox), given up, or on no site, and how many are left."""

    done: set[str]
    given_up: set[str]
    unassigned: list[str]
    left: int


def _union(sets: Iterable[Iterable[str]]) -> set[str]:
    return {item for items in sets for item in items}


def _without(items: Iterable[str], excluded: set[str]) -> list[str]:
    return [item for item in items if item not in excluded]


def _work(items: Sequence[str], finished: set[str], shelves: Iterable[Shelf]) -> _Work:
    seen = list(shelves)
    done = finished | _union(shelf.outbox for shelf in seen)
    claimed = _union(claims for shelf in seen for claims in shelf.claimed.values())
    given_up = _crashing(seen) - done - claimed
    flying = (_union(shelf.queue for shelf in seen) | claimed) - given_up
    unassigned = _without(items, done | flying | given_up)
    return _Work(done, given_up, unassigned, len(unassigned) + len(flying - done))


def _crashing(shelves: Iterable[Shelf]) -> set[str]:
    """The items that crashed MAX_CRASHES workers, all sites together."""
    crashes: Counter[str] = Counter()
    for shelf in shelves:
        crashes.update(shelf.crashes)
    return {item for item, count in crashes.items() if count >= MAX_CRASHES}


class Feeder:
    """The plan of one project: `items`, in the order they should run, end in `store`."""

    def __init__(self, project: Project, items: Sequence[str], store: Store) -> None:
        self.project, self.items, self.store = project, list(items), store

    def look(self, grid: Grid, site: str) -> Shelf:
        """The work folder of a site."""
        return Shelf(**grid.folder(site, self.project.root, "snapshot"))

    def digest(
        self,
        ended: Sequence[Tracked],
        views: Mapping[str, View[Shelf]],
        health: Health,
        now: float,
    ) -> None:
        """Collect the outboxes, and judge the jobs that ended."""
        for site, view in views.items():
            self.store.collect(site, view.seen.outbox, now)
        for job in ended:
            if not job.cancelled:
                judge = self._judge_preparation if job.role == PREPARE else self._judge_worker
                judge(job, views[job.site].seen, health, now)

    def _judge_preparation(self, job: Tracked, shelf: Shelf, health: Health, now: float) -> None:
        if not self._ready(shelf):
            health.fail(job.place, now, strikes=1, pause_s=PREPARE_PAUSE_S)

    @staticmethod
    def _judge_worker(job: Tracked, shelf: Shelf, health: Health, now: float) -> None:
        if shelf.stats.get(str(job.id), 0):
            health.succeed(job.place)
        elif not job.started or shelf.queue or str(job.id) in shelf.claimed:
            health.fail(job.place, now)

    def _ready(self, shelf: Shelf) -> bool:
        return not self.project.prepare or shelf.ready == self.project.version

    def progress(self) -> dict[str, tuple[int, int]]:
        """Items collected and items in all, per group (`<group>/<file>`)."""
        total = Counter(item.rpartition("/")[0] for item in {*self.items, *self.store.finished})
        done = Counter(item.rpartition("/")[0] for item in self.store.finished)
        return {group: (done[group], count) for group, count in sorted(total.items())}

    def close(self) -> None:
        """Bring the collected results to their final place."""
        self.store.close()

    def plan(self, views: Mapping[str, View[Shelf]], state: State, now: datetime) -> Plan:
        """What to do now, on the sites that answered."""
        shelves = {site: views[site].seen for site in sorted(views)}
        fed = self._fed(views, state)
        work = _work(self.items, self.store.finished, shelves.values())
        workers = [job for job in _workers_on(views, state) if not job.cancelled]
        useful = math.ceil(work.left / self.project.limits.items_per_worker)
        cancel = _spare(workers, useful, fed, now)
        if not work.left:
            return self._last(shelves, work, cancel)
        return Plan(
            done=False,
            given_up=sorted(work.given_up),
            full=self._full(views, fed),
            moves=self._moves(views, state, work),
            cancel=cancel,
            submit=[
                *self._workers(fed, state, useful - len(workers), now),
                *self._preparations(views, state, now),
            ],
        )

    def _last(self, shelves: Mapping[str, Shelf], work: _Work, cancel: list[Tracked]) -> Plan:
        """No work is left. Once every result is collected, the crashes are forgotten for the next run."""
        done = self.store.finished.issuperset(_without(self.items, work.given_up))
        moves = [
            move
            for site, shelf in shelves.items()
            for move in self._orders(site, {"dequeue": shelf.queue, "forget-crashes": list(shelf.crashes)})
        ]
        return Plan(done, given_up=sorted(work.given_up), moves=moves if done else [], cancel=cancel)

    def _orders(self, site: str, items: Mapping[str, list[str]]) -> list[Move]:
        """The commands of a site's work folder that have items to work on."""
        return [Move(site, self.project.root, command, some) for command, some in items.items() if some]

    def _fits(self, view: View[Shelf]) -> float:
        """How many items a site may hold, queued or claimed, so that all their results fit in its home."""
        return view.spare_gb / self.project.item_gb

    def _fed(self, views: Mapping[str, View[Shelf]], state: State) -> dict[str, Shelf]:
        """The work folders of the sites with room for the items of one more worker."""
        depth = self.project.limits.queue_depth
        return {
            site: view.seen
            for site, view in views.items()
            if self._fits(view) >= depth * (_running(site, state) + 1)
        }

    def _moves(self, views: Mapping[str, View[Shelf]], state: State, work: _Work) -> list[Move]:
        """Per site: the claims to give back, the queued items to take back, and those to add."""
        left = iter(work.unassigned)
        moves: list[Move] = []
        for site, view in sorted(views.items()):
            shelf = view.seen
            fed = 0 if _preparing(site, state) else _running(site, state)
            keep = min(self.project.limits.queue_depth * fed, self._fits(view) - shelf.held())
            moves += _reclaim(site, self.project.root, shelf, _workers_on({site}, state))
            moves += self._refill(site, shelf.queue, work.done | work.given_up, max(0, int(keep)), left)
        return moves

    def _refill(
        self, site: str, queue: list[str], done: set[str], keep: int, left: Iterator[str]
    ) -> list[Move]:
        """Bring the queue of a site to `keep` items that still have to be done, taken from `left`."""
        useful = _without(queue, done)
        extra = _without(queue, set(useful[:keep]))
        added = list(islice(left, max(0, keep - len(useful))))
        return self._orders(site, {"dequeue": extra, "enqueue": added})

    def _workers(
        self, shelves: Mapping[str, Shelf], state: State, budget: int, now: datetime
    ) -> list[Submission]:
        """New workers, at most `budget`: round after round over the clusters, in the order of the pools."""
        slots = [
            (pool, *slot(pool.queue, now, self.project.walltime))
            for pool in self.project.pools
            if self._usable(pool, shelves, state.health, now)
        ]
        rounds = slots * self.project.limits.waiting_per_cluster
        placed = _Room(self.project.limits, state).fill(rounds, max(0, budget))
        return [self._worker(*one) for one in placed]

    def _usable(self, pool: Pool, shelves: Mapping[str, Shelf], health: Health, now: datetime) -> bool:
        shelf = shelves.get(pool.site)
        return shelf is not None and self._ready(shelf) and health.ok(pool.place, now.timestamp())

    def _worker(self, pool: Pool, queue: str, walltime: timedelta) -> Submission:
        request = Request(
            name=f"{self.project.name}.{pool.cluster}",
            command=self.project.worker(int(walltime.total_seconds() // 60)),
            queue=queue,
            resources="gpu=1",
            where=f"cluster='{pool.cluster}'",
            walltime=walltime,
            logs=self.project.logs,
            exotic=pool.exotic,
        )
        return Submission(pool.site, pool.cluster, request)

    def _full(self, views: Mapping[str, View[Shelf]], fed: Container[str]) -> list[str]:
        """The sites whose home has no room for one more worker, or for their preparation."""
        return [
            site
            for site, view in sorted(views.items())
            if site not in fed or not (self._ready(view.seen) or self._can_prepare(view))
        ]

    def _can_prepare(self, view: View[Shelf]) -> bool:
        """Whether what the preparation adds fits beside the results of the items the site holds."""
        items = len(view.seen.queue) + view.seen.held()
        return view.spare_gb >= self.project.prepare_gb + items * self.project.item_gb

    def _preparations(
        self, views: Mapping[str, View[Shelf]], state: State, now: datetime
    ) -> list[Submission]:
        """The job that prepares each site that needs it and has room, unless one is there or just failed."""
        return [
            self._preparation(site, now)
            for site, view in sorted(views.items())
            if not self._ready(view.seen) and self._can_prepare(view) and _may_prepare(site, state, now)
        ]

    def _preparation(self, site: str, now: datetime) -> Submission:
        """A CPU node, in the Abaca queue when the site has Abaca pools."""
        queues = {pool.queue for pool in self.project.pools if pool.site == site}
        queue, walltime = slot("abaca" if "abaca" in queues else "default", now, PREPARE_WALLTIME)
        request = Request(
            name=f"{self.project.name}.{PREPARE}",
            command=self.project.prepare,
            queue=queue,
            resources="host=1",
            where="gpu_count=0",
            walltime=walltime,
            logs=self.project.logs,
        )
        return Submission(site, PREPARE, request)


class _Room:
    """The jobs waiting per cluster and the jobs per queue, against their caps."""

    def __init__(self, limits: Limits, state: State) -> None:
        self.limits = limits
        self.waiting = state.waiting()
        self.per_queue = Counter(job.queue for job in state.jobs)

    def fill(self, slots: Iterable[Slot], count: int) -> list[Slot]:
        """The first `count` slots that the caps allow."""
        return list(islice((one for one in slots if self.take(one[0], one[1])), count))

    def take(self, pool: Pool, queue: str) -> bool:
        """Count one more job of `pool` in `queue`, if both caps allow it."""
        if self.waiting[pool.place] >= self.limits.waiting_per_cluster:
            return False
        if self.per_queue[queue] >= self.limits.cap(queue):
            return False
        self.waiting[pool.place] += 1
        self.per_queue[queue] += 1
        return True


def _workers_on(sites: Container[str], state: State) -> list[Tracked]:
    return [job for job in state.jobs if job.site in sites and job.role != PREPARE]


def _running(site: str, state: State) -> int:
    return sum(job.started for job in _workers_on({site}, state))


def _preparing(site: str, state: State) -> bool:
    return any(job.role == PREPARE for job in state.on(site).values())


def _may_prepare(site: str, state: State, now: datetime) -> bool:
    """Whether no job prepares the site, and none failed to just now."""
    return not _preparing(site, state) and state.health.ok(f"{site}/{PREPARE}", now.timestamp())


def _reclaim(site: str, root: str, shelf: Shelf, here: list[Tracked]) -> list[Move]:
    """Give back every claim but those of the site's workers, when there is one to give back."""
    live = [str(job.id) for job in here]
    return [Move(site, root, "reclaim", live)] if set(shelf.claimed) - set(live) else []


def _spare(workers: list[Tracked], useful: int, fed: Container[str], now: datetime) -> list[Tracked]:
    """Waiting workers to cancel: those outside the `fed` sites or crossing 09:00, then the newest extra."""
    waiting = [job for job in workers if not job.started]
    groups: dict[bool, list[Tracked]] = {True: [], False: []}
    for job in sorted(waiting, key=lambda job: (job.submitted, job.id), reverse=True):
        crossing = must_cancel(job.queue, timedelta(seconds=job.walltime_s), now)
        groups[crossing or job.site not in fed].append(job)
    never, others = groups[True], groups[False]
    return never + others[: max(0, len(workers) - len(never) - useful)]
