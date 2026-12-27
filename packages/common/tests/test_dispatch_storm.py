"""The launcher of one-hour jobs on an invented Grid'5000 where clusters refuse jobs, delay them or cut them.

Ten of its past bugs were decisions that looked right one cycle at a time: jobs that nobody cancelled, work
given up while it advanced, a cluster dropped for good. So here whole runs are played, and what must always
hold is checked at each cycle.
"""

import math
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pampa_common.dispatch.free import MAX_NO_PROGRESS, Filler, Item, Limits, Project
from pampa_common.dispatch.health import PAUSE_S, STRIKES
from pampa_common.dispatch.launcher import Launcher
from pampa_common.dispatch.oar import Job, Request
from pampa_common.dispatch.policy import PARIS, Pool

MOODY = Pool("rennes", "moody", "A40", 48, "default")
POOLS = (
    Pool("nancy", "sound", "L40S", 48, "default"),
    Pool("nancy", "small", "Tesla T4", 16, "default", bf16=False),
    MOODY,
    Pool("sophia", "shared", "A100", 40, "besteffort"),
)
LIMITS = Limits(per_site=3, total=5, besteffort=1, per_item=4, items_per_job=2)
PROJECT = Project("storm", "pending", "bash job.sh", "true", "logs", POOLS, LIMITS)
ALONE = replace(PROJECT, pools=(MOODY,), limits=replace(LIMITS, per_item=1))
POLL_S = 300
CYCLES = 80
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
    accepted: int = 0
    forgotten: bool = False  # the launcher lost its state file, and with it the jobs that run
    waited: Counter[int] = field(default_factory=Counter)
    submitted: Counter[str] = field(default_factory=Counter)
    done: Counter[str] = field(default_factory=Counter)

    def pending(self, _command: str) -> list[Item]:
        """What the project's `pending` command says."""
        needs = {"large": (40, False), "crash": (16, True)}
        return [
            Item(key, needs[key][0], left, self.done[key], fp16_ok=needs[key][1])
            for key, left in self.left.items()
        ]

    def mood(self, cluster: str) -> str:
        return "runs" if cluster in ("sound", "small", "shared") else self.moods[0]

    # What the launcher asks of the sites.

    def submit(self, site: str, request: Request) -> int | None:
        cluster = request.name.removeprefix("storm.")
        self.tried += 1
        if self.mood(cluster) == "refuses":
            return None
        self.accepted += 1
        self.jobs[self.accepted] = {
            "site": site,
            "cluster": cluster,
            "queue": request.queue,
            "state": "Waiting",
        }
        return self.accepted

    def cancel(self, _site: str, numbers: Sequence[int]) -> None:
        for number in numbers:
            del self.jobs[number]

    def jobs_on(self, site: str) -> list[Job]:
        return [
            Job(number, f"storm.{job['cluster']}", job["state"], job["queue"], 3600)
            for number, job in self.jobs.items()
            if job["site"] == site
        ]

    def free_gpus(self, site: str) -> Counter[str]:
        used = Counter(job["cluster"] for job in self.jobs.values() if job["state"] == "Running")
        return Counter({f"{p.cluster}|{p.gpu_model}": 2 - used[p.cluster] for p in POOLS if p.site == site})

    def take_note(self, launcher: Launcher[Counter[str]]) -> None:
        """Which work each new job is for: only the launcher knows. No work gets more jobs than it needs."""
        new = {
            job.id: job.key for job in launcher.state.jobs if "key" not in self.jobs.get(job.id, {"key": ""})
        }
        for number, key in new.items():
            self.jobs[number]["key"] = key
            self.submitted[key] += 1
        for key in set(new.values()):
            running = sum(job["key"] == key for job in self.jobs.values())
            needed = min(LIMITS.per_item, math.ceil(self.left[key] / LIMITS.items_per_job))
            assert self.forgotten or running <= needed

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
    assert _play(world, PROJECT, forgets)
    assert world.left["large"] == 0
    assert world.submitted["crash"] <= 2 * (MAX_NO_PROGRESS + LIMITS.per_item)


@pytest.mark.parametrize("trouble", ["refuses", "waits", "cuts"])
def test_a_cluster_with_trouble_now_and_then_does_all_the_work(trouble):
    """Only troubles in a row pause a cluster or give up a work item."""
    world = World({"large": 20}, crashing="", moods=[trouble, *["runs"] * 4])
    assert _play(world, ALONE)
    assert world.left["large"] == 0


@pytest.mark.parametrize("trouble", ["refuses", "waits"])
def test_a_cluster_with_nothing_but_trouble_is_tried_again_only_after_each_pause(trouble):
    world = World({"large": 30}, crashing="", moods=[trouble])
    assert not _play(world, ALONE)
    pauses = CYCLES * POLL_S // PAUSE_S
    assert STRIKES * pauses <= world.tried <= STRIKES * (pauses + 1)


def _play(world: World, project: Project, forgets: int = -1) -> bool:
    """Whether the launcher ended by itself within CYCLES cycles. It loses its state at cycle ``forgets``."""
    grid: Any = SimpleNamespace(
        jobs=world.jobs_on,
        free_gpus=world.free_gpus,
        passes=lambda _site, _test: True,
        submit=world.submit,
        cancel=world.cancel,
        usage=lambda _site: "OK",
        room_gb=lambda _site: 24.0,
    )
    with tempfile.TemporaryDirectory() as folder:
        state = Path(folder) / "state.json"
        for cycle in range(CYCLES):
            if cycle == forgets:
                state.unlink(missing_ok=True)
                world.forgotten = True
            # Another launcher job goes on from the state file each time.
            planner = Filler(project, world.pending)
            launcher = Launcher(
                "storm", [pool.site for pool in project.pools], planner, grid, state_file=state
            )
            if launcher.cycle(START + timedelta(seconds=POLL_S * cycle)):
                return True
            world.take_note(launcher)
            _within_the_limits(world)
            world.pass_time()
    return False


def _within_the_limits(world: World) -> None:
    assert len(world.jobs) <= LIMITS.total
    assert max(Counter(job["site"] for job in world.jobs.values()).values(), default=0) <= LIMITS.per_site
    assert sum(job["cluster"] == "shared" for job in world.jobs.values()) <= LIMITS.besteffort
    patience = 4 if world.forgotten else 2  # a launcher that lost its state counts the wait of a job again
    assert all(world.waited[number] <= patience for number in world.jobs)
    assert not any(job["key"] == "large" and job["cluster"] == "small" for job in world.jobs.values())
