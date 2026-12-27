import subprocess
from collections import Counter
from dataclasses import replace
from datetime import timedelta

import pytest
from dispatch_fakes import DAY, NIGHT, FakeGrid, minutes

from pampa_common.dispatch import free
from pampa_common.dispatch.free import Filler, Item, Limits, Project
from pampa_common.dispatch.launcher import GAPS, Launcher
from pampa_common.dispatch.oar import Job
from pampa_common.dispatch.policy import Pool

GRES = Pool("nancy", "gres", "L40S", 48, "default")
GRANITE = Pool("nancy", "granite", "RTX PRO", 96, "default")
GRUE = Pool("nancy", "grue", "T4", 16, "default", bf16=False)
ESTEREL = Pool("sophia", "esterel", "A40", 48, "besteffort")
POOLS = (GRANITE, GRES, GRUE, ESTEREL)


class Work:
    """The project's pending command: what it prints now."""

    def __init__(self, *items):
        self.items = list(items)

    def __call__(self, command):
        assert command == "bash pending.sh"
        return self.items


@pytest.fixture
def grid(tmp_path):
    grid = FakeGrid(tmp_path)
    grid.gpus["nancy"].update({"gres|L40S": 2, "granite|RTX PRO": 1, "grue|T4": 1})
    grid.gpus["sophia"].update({"esterel|A40": 9})
    return grid


@pytest.fixture
def make(grid, tmp_path):
    def make(work, limits=None):
        limits = limits or Limits(per_item=20, items_per_job=1)
        project = Project("tr", "bash pending.sh", "bash job.sh", "test -d src", "logs", POOLS, limits)
        return Launcher(
            "tr", ["nancy", "sophia"], Filler(project, work), grid, state_file=tmp_path / "tr.json"
        )

    return make


def item(remaining=20, done=0, **more):
    return replace(Item("w", 16, remaining, done), **more)


def test_free_gpus_are_filled_best_fit_first_and_besteffort_last(make, grid):
    make(Work(item(fp16_ok=True))).cycle(NIGHT)
    assert grid.clusters() == [
        *("nancy/gres", "nancy/gres", "nancy/granite", "nancy/grue"),
        *["sophia/esterel"] * 4,  # the besteffort cap
    ]
    requests = [request for _, request in grid.submitted]
    assert [request.queue for request in requests] == ["default"] * 4 + ["besteffort"] * 4
    assert requests[0].command == "DTYPE=bfloat16 bash job.sh"
    assert requests[3].command == "DTYPE=float16 bash job.sh"
    assert requests[0].argv()[9:11] == ["-O", "logs/%jobid%.out"]
    assert requests[0].walltime == timedelta(hours=1)
    assert (requests[0].resources, requests[0].where) == ("gpu=1", "cluster='gres'")


def test_only_besteffort_gpus_are_used_when_the_job_would_cross_a_boundary(make, grid):
    make(Work(item())).cycle(DAY.replace(hour=18, minute=30))
    assert set(grid.clusters()) == {"sophia/esterel"}


def test_work_goes_to_gpus_that_suit_it(make, grid):
    make(Work(item(memory_gb=80, remaining=3))).cycle(NIGHT)
    assert grid.clusters() == ["nancy/granite"]


def test_an_item_gets_as_many_jobs_as_its_work_needs_running_ones_included(make, grid):
    launcher = make(Work(item(remaining=5)), Limits(per_item=2, items_per_job=2))
    launcher.cycle(NIGHT)
    launcher.cycle(NIGHT)
    assert grid.clusters() == ["nancy/gres"] * 2


def test_one_unit_left_still_needs_a_job(make, grid):
    make(Work(item(remaining=1)), Limits(items_per_job=4)).cycle(NIGHT)
    assert len(grid.submitted) == 1


def test_the_items_are_served_in_their_order(make, grid):
    work = Work(item(key="a", remaining=2), item(key="b", remaining=1), item(key="c", remaining=0))
    launcher = make(work)
    launcher.cycle(NIGHT)
    assert [job.key for job in launcher.state.jobs] == ["a", "a", "b"]


@pytest.mark.parametrize("limits", [{"per_site": 3}, {"total": 4, "besteffort": 0}])
def test_the_caps_count_every_job_of_the_user(make, grid, limits):
    for number in range(2):
        grid.add("nancy", Job(number, "by hand", "Running", "default"))
    grid.add("lille", Job(9, "elsewhere", "Running", "default"))
    make(Work(item()), replace(Limits(per_item=20, items_per_job=1, besteffort=0), **limits)).cycle(NIGHT)
    assert len(grid.submitted) == (1 if "per_site" in limits else 2)


def test_a_launcher_and_its_successor_take_no_room_from_the_gpu_jobs(make, grid):
    for number, state in enumerate(["Running", "Waiting"]):
        grid.add("nancy", Job(number, "other.launcher", state, "abaca"))
    make(Work(item()), Limits(per_item=20, items_per_job=1, besteffort=0, per_site=2)).cycle(NIGHT)
    assert len(grid.submitted) == 2


def test_the_jobs_of_a_silent_site_still_count(make, grid):
    launcher = make(Work(item()), Limits(per_item=20, items_per_job=1, total=9, besteffort=4))
    launcher.cycle(NIGHT)
    assert len(grid.submitted) == 7
    grid.submitted.clear()
    grid.down = {"sophia"}
    grid.gpus["nancy"]["gres|L40S"] = 9
    launcher.cycle(NIGHT)
    assert grid.clusters() == ["nancy/gres"] * 2


def test_a_site_that_cannot_run_the_jobs_gets_none(make, grid):
    grid.ready = False
    assert not make(Work(item())).cycle(NIGHT)
    assert grid.submitted == []


def test_a_job_that_does_not_start_at_once_is_cancelled_and_counts_against_its_cluster(make, grid):
    launcher = make(Work(item(remaining=1)))
    launcher.cycle(NIGHT)
    grid.gpus["nancy"]["gres|L40S"] = 0
    launcher.cycle(NIGHT + minutes(9))
    assert grid.cancelled == []
    launcher.cycle(NIGHT + minutes(10))
    assert grid.cancelled == [("nancy", [100])]
    launcher.cycle(NIGHT + minutes(11))
    assert launcher.state.health.strikes == {"nancy/gres": 1}
    assert grid.clusters() == ["nancy/gres", "nancy/granite"]


def test_a_cluster_that_failed_twice_is_left_alone(make, grid):
    launcher = make(Work(item(remaining=2)))
    launcher.cycle(NIGHT)
    grid.end("nancy")
    launcher.cycle(NIGHT)
    assert grid.clusters()[2:] == ["nancy/granite", "sophia/esterel"]


def _end_one_job(launcher, grid):
    launcher.cycle(NIGHT)
    grid.start("nancy")
    launcher.cycle(NIGHT)
    grid.end("nancy")


def test_a_job_too_short_to_be_seen_running_is_judged_by_its_progress(make, grid):
    work = Work(item(remaining=2))
    launcher = make(work)
    launcher.cycle(NIGHT)
    grid.end("nancy")
    work.items = [item(remaining=1, done=1)]
    launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {}


def test_an_item_whose_jobs_make_no_progress_is_given_up(make, grid, capsys):
    launcher = make(Work(item(remaining=1)))
    for _ in range(free.MAX_NO_PROGRESS):
        _end_one_job(launcher, grid)
    assert launcher.cycle(NIGHT)
    assert len(grid.submitted) == free.MAX_NO_PROGRESS
    assert (
        "given up, tried again by the next start: all of w (3 jobs in a row without progress)"
        in capsys.readouterr().out
    )


def test_progress_forgives_the_jobs_before(make, grid):
    work = Work(item(remaining=1))
    launcher = make(work)
    for _ in range(free.MAX_NO_PROGRESS - 1):
        _end_one_job(launcher, grid)
    launcher.cycle(NIGHT)
    grid.start("nancy")
    launcher.cycle(NIGHT)
    work.items = [item(remaining=1, done=1)]
    grid.end("nancy")
    assert not launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {}


def test_a_job_whose_item_is_gone_made_progress_and_nothing_pending_is_the_end(make, grid):
    work = Work(item(remaining=1))
    launcher = make(work)
    _end_one_job(launcher, grid)
    work.items = []
    assert launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {}
    launcher.planner.close()


def test_progress_is_reported_per_item(make):
    launcher = make(Work(item(remaining=3, done=1)))
    launcher.cycle(NIGHT)
    assert launcher.planner.progress() == {"w": (1, 4)}


def test_the_pending_command_prints_the_items_and_its_failure_is_one():
    out = """echo '[{"key": "w", "memory_gb": 16, "remaining": 2, "done": 1, "fp16_ok": true}]'"""
    assert free.pending(out) == [Item("w", 16, 2, 1, fp16_ok=True)]
    with pytest.raises(subprocess.CalledProcessError):
        free.pending("echo '[]'; exit 3")


def test_a_project_is_read_from_its_file(tmp_path):
    path = tmp_path / "tr.toml"
    path.write_text(
        """
name = "tr"
pending = "p"
job = "j"
ready = "r"
logs = "l"
[limits]
per_item = 60
[[sites]]
site = "nancy"
cluster = "grue"
gpu_model = "T4"
memory_gb = 16
bf16 = false
[[sites]]
site = "sophia"
cluster = "esterel"
gpu_model = "A40"
memory_gb = 48
queue = "besteffort"
""",
        encoding="utf-8",
    )
    assert free.load(path) == Project("tr", "p", "j", "r", "l", (GRUE, ESTEREL), Limits(per_item=60))
    path.write_text('name = "n"\npending = ""\njob = ""\nready = ""\nlogs = ""\nsites = []\n')
    assert free.load(path).limits == Limits()


def test_a_site_without_a_free_gpu_of_a_pool_gets_none(make, grid):
    grid.gpus["nancy"] = Counter()
    make(Work(item(remaining=1)), Limits(besteffort=0)).cycle(NIGHT)
    assert grid.submitted == []


def test_a_nearly_full_site_gets_no_job(make, grid):
    grid.room = {"nancy": 0.5}
    make(Work(item())).cycle(NIGHT)
    assert set(grid.clusters()) == {"sophia/esterel"}


def test_units_a_job_has_claimed_need_no_other_job(make, grid):
    launcher = make(Work(item(remaining=3, claimed=2)))
    assert not launcher.cycle(NIGHT)
    assert len(grid.submitted) == 1
    launcher.planner._read.items = [
        item(remaining=2, claimed=2)
    ]  # their job has died: they are free again later
    assert not launcher.cycle(NIGHT)
    assert len(grid.submitted) == 1


def test_a_besteffort_job_without_progress_does_not_count(make, grid):
    grid.gpus["nancy"].clear()
    launcher = make(Work(item(remaining=1)))
    for minute in range(4):
        assert not launcher.cycle(NIGHT + minutes(minute))
        grid.start("sophia")
        assert not launcher.cycle(NIGHT + minutes(minute))
        grid.end("sophia")
    assert len(grid.submitted) == 4
    assert launcher.given_up == []


def test_units_given_up_are_listed_counted_and_forgotten_at_the_end(make, tmp_path):
    asked = []

    def read(command):
        asked.append(command)
        return [item(remaining=0, done=9, given_up=["fra/1"])]

    launcher = make(read)
    assert launcher.run(budget_s=60, poll_s=1, clock=lambda: NIGHT) == GAPS
    assert launcher.given_up == ["fra/1"]
    assert launcher.planner.progress() == {"w": (9, 10)}
    assert asked == ["bash pending.sh", "bash pending.sh --try-again"]


def test_crashes_are_not_forgotten_while_work_is_left(make):
    launcher = make(Work(item(given_up=["fra/1"])))
    launcher.cycle(NIGHT)
    launcher.planner.close()  # `Work` refuses any other command
    assert launcher.given_up == ["fra/1"]


def test_the_list_of_the_work_may_take_half_an_hour(monkeypatch):
    asked = []

    def run(command, **options):
        asked.append((command, options))
        return subprocess.CompletedProcess(command, 0, stdout="[]")

    monkeypatch.setattr(free.subprocess, "run", run)
    assert free.pending("list") == []
    options = {"shell": True, "capture_output": True, "text": True, "check": True, "timeout": 1800}
    assert asked == [("list", options)]


def test_a_site_is_asked_its_policy_and_the_check_of_the_project(make, grid, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(grid, "usage", lambda site: asked.append(site) or f"{site} is fine")
    monkeypatch.setattr(grid, "passes", lambda site, check: asked.append((site, check)) or False)
    launcher = make(Work())
    assert (launcher.planner.items, launcher.planner._over) == ([], False)
    assert launcher.planner.look(grid, "nancy") == Counter()
    assert asked == ["nancy", ("nancy", "test -d src")]
    assert "policy nancy: nancy is fine" in capsys.readouterr().out


def test_a_job_remembers_the_progress_of_its_item(make):
    launcher = make(Work(item(remaining=1, done=7)))
    launcher.cycle(NIGHT)
    assert [job.progress for job in launcher.state.jobs] == [7]


def test_an_item_without_work_is_not_among_those_given_up(make):
    launcher = make(Work(item(remaining=0)))
    launcher.state.health.fail("item:w", NIGHT.timestamp(), strikes=1, pause_s=free.FOREVER)
    assert launcher.cycle(NIGHT)
    assert launcher.given_up == []


def test_an_item_given_up_stays_so(make, grid):
    launcher = make(Work(item(remaining=1)))
    for _ in range(free.MAX_NO_PROGRESS):
        _end_one_job(launcher, grid)
    launcher.cycle(NIGHT)
    assert launcher.cycle(NIGHT + timedelta(days=30))


@pytest.mark.parametrize(("room_gb", "jobs"), [(0.9, 0), (1.0, 2), (1.5, 2)])
def test_a_home_is_full_when_it_has_less_than_its_reserve(make, grid, monkeypatch, room_gb, jobs):
    grid.gpus["sophia"].clear()
    grid.room = {"nancy": room_gb}
    launcher = make(Work(item()))
    plans = []
    plan = launcher.planner.plan
    monkeypatch.setattr(launcher.planner, "plan", lambda *args: plans.append(plan(*args)) or plans[-1])
    launcher.cycle(NIGHT)
    assert grid.clusters().count("nancy/gres") == jobs
    assert plans[0].full == ([] if jobs else ["nancy"])


def test_jobs_that_wait_for_a_gpu_take_it_from_the_new_ones(make, grid):
    grid.gpus["nancy"] = Counter({"gres|L40S": 3})
    launcher = make(Work(item()), Limits(per_item=2, items_per_job=1, besteffort=0))
    launcher.cycle(NIGHT)
    assert grid.clusters() == ["nancy/gres"] * 2
    launcher.planner._read = Work(item(key="b"), item(key="c"))
    launcher.cycle(NIGHT)
    assert grid.clusters() == ["nancy/gres"] * 3


def test_two_items_share_the_free_gpus_of_a_cluster(make, grid):
    grid.gpus["nancy"] = Counter({"gres|L40S": 3})
    work = Work(*(item(key=key, remaining=1) for key in "abcde"))
    make(work, Limits(besteffort=0)).cycle(NIGHT)
    assert grid.clusters() == ["nancy/gres"] * 3


def test_only_besteffort_jobs_fill_the_besteffort_cap(make, grid):
    grid.gpus["nancy"].clear()
    for number in range(3):
        grid.add("nancy", Job(number, "by hand", "Running", "default"))
    make(Work(item()), Limits(per_item=20, items_per_job=1, besteffort=3)).cycle(NIGHT)
    assert grid.clusters() == ["sophia/esterel"] * 3


def test_an_item_with_many_units_per_job_gets_few_jobs(make, grid):
    make(Work(item(remaining=8, claimed=2)), Limits(per_item=20, items_per_job=3)).cycle(NIGHT)
    assert len(grid.submitted) == 2
