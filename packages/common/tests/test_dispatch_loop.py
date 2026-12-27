import json
import subprocess
from collections import Counter
from datetime import datetime

import pytest

from pampa_common.dispatch import loop, oar
from pampa_common.dispatch.config import Config, Pool, WorkItem
from pampa_common.dispatch.oar import Job
from pampa_common.dispatch.policy import PARIS, GpuPool, Limits, Pending, Placement

NIGHT = datetime(2026, 11, 15, 22, 0, tzinfo=PARIS)
DAY = datetime(2026, 11, 16, 18, 30, tzinfo=PARIS)
POOLS = (Pool("nancy", "gres", "L40S", 48), Pool("sophia", "esterel", "A40", 48, besteffort=True))
CONFIG = Config(
    "tr", "pending-cmd", "bash job.sh", "test -d src", POOLS, Limits(per_item=10, items_per_job=1)
)


class Out(list[str]):
    """The lines the loop logged, each through ``pampa_common.log.say``."""

    def lines(self):
        return list(self)


@pytest.fixture
def out(monkeypatch):
    """The loop's log lines."""
    lines = Out()
    monkeypatch.setattr(loop, "say", lambda *parts: lines.append(" ".join(map(str, parts))))
    return lines


def _job(**overrides):
    job = {
        "id": 1,
        "site": "nancy",
        "cluster": "gres",
        "key": "w",
        "submitted": 0.0,
        "state": "Running",
        "progress_at_submit": 3,
        "queue": "default",
    }
    return {**job, **overrides}


def test_state_round_trips_and_defaults_when_missing(tmp_path):
    path = tmp_path / "d" / "state.json"
    assert loop.State.load(path) == loop.State()
    state = loop.State(jobs=[_job()], failures={"a/b": 1}, no_progress={"w": 2})
    state.save(path)
    assert loop.State.load(path) == state
    assert path.read_text(encoding="utf-8").startswith('{\n  "jobs": [\n    {\n      "id": 1,')


def test_pending_runs_the_command_and_parses_its_items():
    assert loop.pending("""echo '[{"key": "w", "memory_gb": 16, "remaining": 2}]'""") == [
        WorkItem("w", 16, 2)
    ]


def test_pending_fails_when_the_command_fails():
    with pytest.raises(subprocess.CalledProcessError):
        loop.pending("echo '[]'; exit 3")


def test_pending_reads_the_output_as_text(monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        return subprocess.CompletedProcess(command, 0, stdout="[]")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    assert loop.pending("p") == []
    asked = {"shell": True, "capture_output": True, "text": True, "check": True}
    assert seen == {"command": "p", **asked, "timeout": loop.PENDING_TIMEOUT_S}


def test_refresh_drops_ended_jobs_and_counts_progress():
    state = loop.State(jobs=[_job(id=1), _job(id=2, key="v")], no_progress={"w": 2, "v": 1})
    stale = loop.refresh(state, {"nancy": []}, {"w": 2, "v": 3}, now=0.0)
    assert (stale, state.jobs) == ([], [])
    assert state.no_progress == {"w": 0, "v": 2}


def test_refresh_counts_a_missing_item_as_progress():
    state = loop.State(jobs=[_job(progress_at_submit=1)], no_progress={"w": 2})
    loop.refresh(state, {}, {}, now=0.0)
    assert state.no_progress == {"w": 0}


def test_refresh_counts_a_first_job_without_progress():
    state = loop.State(jobs=[_job(progress_at_submit=1)])
    loop.refresh(state, {}, {"w": 1}, now=0.0)
    assert state.no_progress == {"w": 1}


def test_refresh_keeps_live_jobs_and_returns_stale_waiting_ones():
    active = {
        "nancy": [
            Job(1, "tr", "Running", besteffort=False),
            Job(2, "tr", "Waiting", besteffort=False),
            Job(3, "tr", "Waiting", besteffort=False),
        ]
    }
    now = loop.STALE_WAIT_S + 10.0
    state = loop.State(jobs=[_job(id=1), _job(id=2, submitted=9.0), _job(id=3, submitted=10.0)])
    assert loop.refresh(state, active, {"w": 3}, now) == [("nancy", 2)]
    assert [(job["id"], job["state"]) for job in state.jobs] == [(1, "Running"), (3, "Waiting")]
    assert state.no_progress == {}
    assert state.failures == {"nancy/gres": 1}


def test_stale_jobs_add_up_as_failures_of_their_cluster():
    active = {"nancy": [Job(1, "tr", "Waiting", besteffort=False), Job(2, "tr", "Waiting", besteffort=False)]}
    state = loop.State(jobs=[_job(id=1), _job(id=2, cluster="gruss")], failures={"nancy/gres": 1})
    assert loop.refresh(state, active, {"w": 3}, now=loop.STALE_WAIT_S + 1.0) == [("nancy", 1), ("nancy", 2)]
    assert state.failures == {"nancy/gres": 2, "nancy/gruss": 1}


def test_a_running_job_clears_the_failures_of_its_cluster_only():
    active = {"nancy": [Job(1, "tr", "Running", besteffort=False), Job(2, "tr", "Waiting", besteffort=False)]}
    state = loop.State(
        jobs=[_job(id=1, cluster="gruss"), _job(id=2, cluster="grue")],
        failures={"nancy/gres": 1, "nancy/gruss": 5, "nancy/grue": 1},
    )
    loop.refresh(state, active, {"w": 3}, now=0.0)
    assert state.failures == {"nancy/gres": 1, "nancy/grue": 1}
    loop.refresh(state, active, {"w": 3}, now=0.0)
    assert state.failures == {"nancy/gres": 1, "nancy/grue": 1}


def test_orphans_are_untracked_waiting_jobs_of_this_dispatcher():
    active = {
        "nancy": [
            Job(1, "tr", "Waiting", besteffort=False),
            Job(2, "tr", "Waiting", besteffort=False),
            Job(3, "other", "Waiting", besteffort=False),
            Job(4, "tr", "Running", besteffort=False),
        ]
    }
    assert loop.orphans("tr", loop.State(jobs=[_job(id=1)]), active) == [("nancy", 2)]


def test_gpu_pools_subtract_waiting_jobs_skip_failed_clusters_and_keep_besteffort_by_day():
    free = {"nancy": Counter({"gres|L40S": 3}), "sophia": Counter({"esterel|A40": 2})}
    free["nancy"]["gres|L40S"] = 5
    jobs = [
        _job(state="Waiting"),
        _job(id=4, state="Waiting"),
        _job(id=2),
        _job(id=3, cluster="x", state="Waiting"),
    ]
    state = loop.State(jobs=jobs)
    assert loop.gpu_pools(CONFIG, state, free, daytime=False) == [
        GpuPool("nancy", "gres", 48, 3, bf16=True, besteffort=False),
        GpuPool("sophia", "esterel", 48, 2, bf16=True, besteffort=True),
    ]
    assert loop.gpu_pools(CONFIG, state, free, daytime=True) == [
        GpuPool("sophia", "esterel", 48, 2, bf16=True, besteffort=True)
    ]
    failed = loop.State(failures={"nancy/gres": loop.MAX_FAILURES_PER_CLUSTER - 1, "sophia/esterel": 2})
    assert [p.site for p in loop.gpu_pools(CONFIG, failed, free, daytime=False)] == ["nancy"]
    assert loop.gpu_pools(CONFIG, loop.State(), {"sophia": Counter()}, daytime=False) == [
        GpuPool("sophia", "esterel", 48, 0, bf16=True, besteffort=True)
    ]


def test_gpu_pools_use_a_cluster_without_failures(monkeypatch):
    monkeypatch.setattr(loop, "MAX_FAILURES_PER_CLUSTER", 1)
    free = {"nancy": Counter({"gres|L40S": 1})}
    assert loop.gpu_pools(CONFIG, loop.State(), free, daytime=False) == [
        GpuPool("nancy", "gres", 48, 1, bf16=True, besteffort=False)
    ]


def test_wanted_tops_items_up_to_their_target():
    items = [
        WorkItem("w", 16, 5, fp16_ok=True),
        WorkItem("done", 16, 0),
        WorkItem("full", 8, 2),
        WorkItem("one", 8, 2),
    ]
    jobs = [_job(key="w"), _job(id=2, key="full"), _job(id=3, key="full"), _job(id=4, key="one")]
    assert loop.wanted(CONFIG, items, loop.State(jobs=jobs)) == [
        Pending("w", 16, fp16_ok=True, jobs=4),
        Pending("one", 8, fp16_ok=False, jobs=1),
    ]


def test_wanted_keeps_items_without_jobs_that_failed(monkeypatch):
    monkeypatch.setattr(loop, "MAX_NO_PROGRESS", 1)
    assert loop.wanted(CONFIG, [WorkItem("w", 8, 1)], loop.State()) == [
        Pending("w", 8, fp16_ok=False, jobs=1)
    ]


def test_wanted_skips_running_exclusive_items_and_given_up_ones():
    items = [WorkItem("x", 8, 3, exclusive=True), WorkItem("y", 8, 2, exclusive=True), WorkItem("z", 8, 1)]
    state = loop.State(
        jobs=[_job(key="x")], no_progress={"z": loop.MAX_NO_PROGRESS, "y": loop.MAX_NO_PROGRESS - 1}
    )
    assert loop.wanted(CONFIG, items, state) == [Pending("y", 8, fp16_ok=False, jobs=2)]


def test_job_env_adds_the_placement_to_the_items_env():
    env = loop.job_env(
        WorkItem("w", 8, 1, env={"MODEL": "m"}), Placement("w", "nancy", "gres", "float16", "default", 1, 3)
    )
    assert env == {"MODEL": "m", "WORK_KEY": "w", "DTYPE": "float16", "SHARD_INDEX": "1", "SHARD_COUNT": "3"}


class FakeGrid(loop.Grid):
    """``ids`` are the replies to the submissions in turn; ``None``, or none left, is a refusal."""

    def __init__(self, jobs=None, free=None, ids=None, ready=("nancy", "sophia")):
        self.submitted, self.cancelled, self.checks = [], [], []
        self._ids = list(ids or [])
        super().__init__(
            jobs=lambda site: (jobs or {}).get(site, []),
            free=lambda site: (free or {}).get(site, Counter()),
            ready=lambda site, check: self.checks.append((site, check)) or site in ready,
            submit=lambda site, line: (
                self.submitted.append((site, line)) or (self._ids.pop(0) if self._ids else None)
            ),
            cancel=lambda site, job_id: self.cancelled.append((site, job_id)),
            usage=lambda site: f"ok at {site}",
        )


def test_launch_records_jobs_and_counts_refusals(out):
    grid = FakeGrid(ids=[None, 11])
    state = loop.State(failures={"sophia/esterel": 1})
    placements = [Placement("w", "sophia", "esterel", queue="besteffort"), Placement("w", "nancy", "gres")]
    item = WorkItem("w", 8, 4, env={"MODEL": "m"})
    loop.launch(CONFIG, grid, state, placements, items=[item], now=5.0)
    assert state.jobs == [
        {
            "id": 11,
            "site": "nancy",
            "cluster": "gres",
            "key": "w",
            "submitted": 5.0,
            "state": "Waiting",
            "progress_at_submit": 4,
            "queue": "default",
        }
    ]
    assert state.failures == {"sophia/esterel": 2}
    assert grid.submitted == [
        (
            site,
            oar.submit_command(
                "tr", cluster, queue, minutes=60, env=loop.job_env(item, placement), command="bash job.sh"
            ),
        )
        for (site, cluster, queue), placement in zip(
            [("sophia", "esterel", "besteffort"), ("nancy", "gres", "default")], placements, strict=True
        )
    ]
    assert out.lines() == [
        "-> w on sophia/esterel (besteffort): refused",
        "-> w on nancy/gres (default): 11",
    ]


def test_launch_counts_a_first_refusal(out):
    state = loop.State()
    loop.launch(
        CONFIG, FakeGrid(), state, [Placement("w", "nancy", "gres")], items=[WorkItem("w", 8, 4)], now=5.0
    )
    assert (state.jobs, state.failures) == ([], {"nancy/gres": 1})


def test_finished_once_every_item_is_done_or_given_up():
    state = loop.State(no_progress={"b": loop.MAX_NO_PROGRESS})
    assert loop.finished([WorkItem("a", 8, 0), WorkItem("b", 8, 3)], state)
    assert not loop.finished([WorkItem("a", 8, 1)], state)
    assert not loop.finished([WorkItem("b", 8, 3)], loop.State(no_progress={"b": loop.MAX_NO_PROGRESS - 1}))


def test_summary_lists_what_remains():
    items = [WorkItem("a", 8, 1), WorkItem("b", 8, 2)]
    state = loop.State(jobs=[_job()])
    assert loop.summary(items, state, [Placement("a", "nancy", "gres")]) == (
        "remaining a 1, b 2; tracked jobs 1; new 1"
    )
    assert loop.summary([], loop.State(), []) == "remaining none; tracked jobs 0; new 0"


def _dispatcher(tmp_path, monkeypatch, items, grid, *, dry_run=False, config=CONFIG):
    monkeypatch.setattr(loop, "pending", lambda command: items if command == config.pending else None)
    return loop.Dispatcher(config, tmp_path / "state.json", grid, dry_run=dry_run)


def test_a_night_cycle_places_jobs_on_free_gpus_and_saves_them(tmp_path, monkeypatch, out):
    loop.State(jobs=[_job(id=7, progress_at_submit=5)]).save(tmp_path / "state.json")
    grid = FakeGrid(
        jobs={"nancy": [Job(9, "other", "Running", besteffort=False)], "sophia": []},
        free={"nancy": Counter({"gres|L40S": 2}), "sophia": Counter({"esterel|A40": 1})},
        ids=[21, 22, 23],
    )
    dispatcher = _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid)
    assert dispatcher.cycle(NIGHT) is False
    assert [site for site, _ in grid.submitted] == ["nancy", "nancy", "sophia"]
    assert grid.checks == [("nancy", "test -d src"), ("sophia", "test -d src")]
    saved = json.loads((tmp_path / "state.json").read_text())
    assert [(job["id"], job["submitted"]) for job in saved["jobs"]] == [
        (21, NIGHT.timestamp()),
        (22, NIGHT.timestamp()),
        (23, NIGHT.timestamp()),
    ]
    assert saved["no_progress"] == {"w": 1}
    assert out.lines() == [
        "remaining w 5; tracked jobs 0; new 3",
        "-> w on nancy/gres (default): 21",
        "-> w on nancy/gres (default): 22",
        "-> w on sophia/esterel (besteffort): 23",
        "policy nancy: ok at nancy",
        "policy sophia: ok at sophia",
    ]


def test_caps_count_every_job_of_the_user(tmp_path, monkeypatch):
    config = Config(
        "tr", "p", "j", "r", POOLS, Limits(per_site=1, besteffort=1, per_item=10, items_per_job=1)
    )
    grid = FakeGrid(
        jobs={
            "nancy": [Job(9, "other", "Running", besteffort=False)],
            "sophia": [Job(8, "x", "Running", besteffort=True)],
        },
        free={"nancy": Counter({"gres|L40S": 2}), "sophia": Counter({"esterel|A40": 2})},
        ids=[1, 2],
    )
    monkeypatch.setattr(loop, "pending", lambda command: [WorkItem("w", 16, 5)])
    loop.Dispatcher(config, tmp_path / "s.json", grid).cycle(NIGHT)
    assert grid.submitted == []


def test_the_besteffort_cap_counts_besteffort_jobs_on_other_sites(tmp_path, monkeypatch):
    config = Config("tr", "p", "j", "r", POOLS, Limits(besteffort=1, per_item=10, items_per_job=1))
    grid = FakeGrid(
        jobs={"nancy": [Job(8, "x", "Running", besteffort=True)], "sophia": []},
        free={"sophia": Counter({"esterel|A40": 2})},
        ids=[1, 2],
    )
    _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid, config=config).cycle(NIGHT)
    assert grid.submitted == []


def test_a_cycle_ignores_sites_that_are_not_ready_and_cancels_stale_and_orphan_jobs(tmp_path, monkeypatch):
    loop.State(jobs=[_job(id=1, state="Waiting")]).save(tmp_path / "state.json")
    grid = FakeGrid(
        jobs={
            "nancy": [Job(1, "tr", "Waiting", besteffort=False), Job(2, "tr", "Waiting", besteffort=False)]
        },
        free={"nancy": Counter({"gres|L40S": 1})},
        ready=("nancy",),
    )
    dispatcher = _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 0)], grid)
    assert dispatcher.cycle(NIGHT) is True
    assert grid.cancelled == [("nancy", 1), ("nancy", 2)]
    assert grid.submitted == []


def test_a_day_cycle_uses_only_besteffort_pools(tmp_path, monkeypatch):
    grid = FakeGrid(
        jobs={"nancy": [], "sophia": []},
        free={"nancy": Counter({"gres|L40S": 2}), "sophia": Counter({"esterel|A40": 1})},
        ids=[5],
    )
    _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid).cycle(DAY)
    assert [site for site, _ in grid.submitted] == ["sophia"]


def test_a_short_job_ending_at_the_boundary_may_use_any_pool(tmp_path, monkeypatch):
    config = Config("tr", "p", "j", "r", POOLS, Limits(per_item=10, items_per_job=1), minutes=30)
    grid = FakeGrid(jobs={"nancy": []}, free={"nancy": Counter({"gres|L40S": 1})}, ids=[5], ready=("nancy",))
    _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid, config=config).cycle(DAY)
    assert [site for site, _ in grid.submitted] == ["nancy"]


def test_a_dry_run_submits_nothing(tmp_path, monkeypatch, out):
    grid = FakeGrid(jobs={"nancy": []}, free={"nancy": Counter({"gres|L40S": 2})}, ready=("nancy",))
    dispatcher = _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid, dry_run=True)
    dispatcher.run(clock=lambda: NIGHT, sleep=lambda s: pytest.fail("a dry run does one cycle"))
    assert grid.submitted == []
    assert out.lines() == ["remaining w 5; tracked jobs 0; new 2", "policy nancy: ok at nancy"]


def test_run_retries_failed_cycles_until_done(tmp_path, monkeypatch, out):
    outcomes = iter([RuntimeError("ssh down"), False, True])

    def cycle(self, now):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(loop.Dispatcher, "cycle", cycle)
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > 2:
            pytest.fail("run went on after its work was done")

    loop.Dispatcher(CONFIG, tmp_path / "s.json", FakeGrid()).run(clock=lambda: NIGHT, sleep=sleep)
    assert sleeps == [loop.POLL_S, loop.POLL_S]
    assert out.lines() == ["cycle failed, retrying in 300s: RuntimeError('ssh down')"]


def test_progress_is_the_done_count_when_given():
    assert WorkItem("w", 8, remaining=5).progress == 5
    assert WorkItem("w", 8, remaining=5, done=7).progress == -7


def test_a_job_progressed_when_done_grew_even_if_remaining_grew_too():
    state = loop.State(jobs=[_job(progress_at_submit=-10), _job(id=2, key="v", progress_at_submit=-4)])
    items = [WorkItem("w", 8, remaining=900, done=11), WorkItem("v", 8, remaining=1, done=4)]
    loop.refresh(state, {}, {item.key: item.progress for item in items}, now=0.0)
    assert state.no_progress == {"w": 0, "v": 1}


def test_launch_records_the_progress_count(tmp_path):
    grid = FakeGrid(ids=[3])
    state = loop.State()
    loop.launch(
        CONFIG, grid, state, [Placement("w", "nancy", "gres")], items=[WorkItem("w", 8, 4, done=9)], now=1.0
    )
    assert state.jobs[0]["progress_at_submit"] == -9
