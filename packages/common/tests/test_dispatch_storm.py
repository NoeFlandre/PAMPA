"""The dispatcher on an invented Grid'5000 where clusters refuse jobs, leave them waiting or cut them.

Ten of its past bugs were decisions that looked right one cycle at a time: jobs that nobody cancelled, work
given up while it advanced, a cluster dropped for good. So here whole runs are played, and what must always
hold is checked at each cycle.
"""

import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pampa_common.dispatch import loop
from pampa_common.dispatch.config import Config, Pool, WorkItem
from pampa_common.dispatch.oar import Job
from pampa_common.dispatch.policy import PARIS, Limits, jobs_for

MOODY = Pool("rennes", "moody", "A40", 48)
POOLS = (
    Pool("nancy", "sound", "L40S", 48),
    Pool("nancy", "small", "Tesla T4", 16, bf16=False),
    MOODY,
    Pool("sophia", "shared", "A100", 40, besteffort=True),
)
LIMITS = Limits(per_site=3, total=5, besteffort=1, per_item=4, items_per_job=2)
CONFIG = Config("storm", "pending", "bash job.sh", "true", POOLS, LIMITS)
ALONE = replace(CONFIG, pools=(MOODY,), limits=replace(LIMITS, per_item=1))
START = datetime(2026, 11, 14, 20, 0, tzinfo=PARIS)
MOODS = st.sampled_from(["runs", "refuses", "waits", "cuts"])


@dataclass
class World:
    """The clusters, and the units of work left. A job of a sound cluster does one unit in a cycle."""

    left: dict[str, int]
    crashing: str
    moods: list[str]
    jobs: dict[int, dict[str, str]] = field(default_factory=dict)
    tried: int = 0
    forgotten: bool = False  # the dispatcher lost its state file, and with it the jobs that run
    waited: Counter[int] = field(default_factory=Counter)
    submitted: Counter[str] = field(default_factory=Counter)
    done: Counter[str] = field(default_factory=Counter)

    def submit(self, site: str, line: str) -> int | None:
        pool = next(pool for pool in POOLS if pool.site == site and pool.cluster in line)
        key = next(key for key in self.left if f"WORK_KEY={key}" in line)
        self.tried += 1
        running = sum(job["key"] == key for job in self.jobs.values())
        assert self.forgotten or running < jobs_for(self.left[key], LIMITS)
        if self.mood(pool.cluster) == "refuses":
            return None
        number = sum(self.submitted.values()) + 1
        self.submitted[key] += 1
        self.jobs[number] = {"site": site, "cluster": pool.cluster, "key": key, "state": "Waiting"}
        return number

    def report(self) -> list[WorkItem]:
        """What the project's ``pending`` command says."""
        needs = {"large": (40, False), "crash": (16, True)}
        return [
            WorkItem(key, needs[key][0], left, fp16_ok=needs[key][1], done=self.done[key])
            for key, left in self.left.items()
        ]

    def mood(self, cluster: str) -> str:
        return "runs" if cluster in ("sound", "small", "shared") else self.moods[0]

    def cancel(self, _site: str, number: int) -> None:
        del self.jobs[number]

    def listed(self, site: str) -> list[Job]:
        shared = {"shared"}
        return [
            Job(number, "storm", job["state"], besteffort=job["cluster"] in shared)
            for number, job in self.jobs.items()
            if job["site"] == site
        ]

    def free(self, site: str) -> Counter[str]:
        used = Counter(job["cluster"] for job in self.jobs.values() if job["state"] == "Running")
        return Counter({f"{p.cluster}|{p.gpu_model}": 2 - used[p.cluster] for p in POOLS if p.site == site})

    def pass_time(self) -> None:
        """Running jobs do their unit and end; waiting ones start, where their cluster lets them."""
        for number, job in list(self.jobs.items()):
            if job["state"] == "Running":
                del self.jobs[number]
                if (
                    job["key"] != self.crashing
                    and self.mood(job["cluster"]) != "cuts"
                    and self.left[job["key"]]
                ):
                    self.left[job["key"]] -= 1
                    self.done[job["key"]] += 1
            elif self.mood(job["cluster"]) == "waits":
                self.waited[number] += 1
            else:
                job["state"] = "Running"
        self.moods.append(self.moods.pop(0))


@settings(deadline=None, max_examples=60)
@given(moods=st.lists(MOODS, min_size=1, max_size=6), work=st.integers(1, 9), forgets=st.integers(0, 12))
def test_the_work_ends_within_the_limits_whatever_the_clusters_do(moods, work, forgets):
    """One cluster stays sound, so all the work that can be done is."""
    world = World({"large": work, "crash": 5}, crashing="crash", moods=moods)
    assert _play(world, CONFIG, forgets)
    assert world.left["large"] == 0
    assert world.submitted["crash"] <= 2 * (loop.MAX_NO_PROGRESS + LIMITS.per_item)


@pytest.mark.parametrize("trouble", ["refuses", "waits", "cuts"])
def test_a_cluster_with_trouble_now_and_then_does_all_the_work(trouble):
    """Only troubles in a row drop a cluster or a work item."""
    world = World({"large": 20}, crashing="", moods=[trouble, *["runs"] * 4])
    assert _play(world, ALONE)
    assert world.left["large"] == 0


@pytest.mark.parametrize("trouble", ["refuses", "waits"])
def test_a_cluster_with_nothing_but_trouble_is_left_alone(trouble):
    world = World({"large": 30}, crashing="", moods=[trouble])
    assert not _play(world, ALONE)
    assert world.tried <= loop.MAX_FAILURES_PER_CLUSTER + LIMITS.per_item
    assert not world.jobs


def _play(world: World, config: Config, forgets: int = -1) -> bool:
    """Whether the dispatcher ended by itself within 80 cycles. It loses its state at cycle ``forgets``."""
    grid = loop.Grid(
        jobs=world.listed,
        free=world.free,
        ready=lambda _site, _test: True,
        submit=world.submit,
        cancel=world.cancel,
        usage=lambda _site: "OK",
    )
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr(loop, "pending", lambda _command: world.report())
        state = Path(folder) / "state.json"
        dispatcher = loop.Dispatcher(config, state, grid)
        for cycle in range(80):
            if cycle == forgets:  # another machine takes over
                state.unlink(missing_ok=True)
                world.forgotten = True
            if dispatcher.cycle(START + timedelta(seconds=loop.POLL_S * cycle)):
                return True
            _within_the_limits(world)
            world.pass_time()
    return False


def _within_the_limits(world: World) -> None:
    assert len(world.jobs) <= LIMITS.total
    assert max(Counter(job["site"] for job in world.jobs.values()).values(), default=0) <= LIMITS.per_site
    assert sum(job["cluster"] == "shared" for job in world.jobs.values()) <= LIMITS.besteffort
    assert all(world.waited[number] <= 2 for number in world.jobs)
    assert not any(job["key"] == "large" and job["cluster"] == "small" for job in world.jobs.values())
