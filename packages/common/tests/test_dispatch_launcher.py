import json
from datetime import UTC, datetime, timedelta

import pytest
from dispatch_fakes import GRES, NIGHT, FakeGrid, minutes

from pampa_common.dispatch import launcher as module
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.launcher import (
    DONE,
    FAILED,
    GAPS,
    HAND_OVER,
    Launcher,
    Move,
    Plan,
    Submission,
    View,
)
from pampa_common.dispatch.oar import Job, Request
from pampa_common.dispatch.policy import PARIS
from pampa_common.dispatch.state import State


def request(cluster="gres"):
    return Request(f"p.{cluster}", "bash job.sh", "abaca", "gpu=1", "", timedelta(hours=1), "logs")


class Script:
    """A plan that follows a list, and remembers what the launcher told it."""

    def __init__(self, *plans):
        self.plans, self.ended, self.closed = list(plans), [], 0
        self.seen = []

    def look(self, grid, site):
        grid.jobs(site)
        return f"looked at {site}"

    def digest(self, ended, views, health, now):
        self.ended += [job.id for job in ended]
        self.seen.append({site: view.seen for site, view in views.items()})

    def plan(self, views, state, now):
        step = self.plans.pop(0) if self.plans else Plan(done=False)
        if isinstance(step, Exception):
            raise step
        return step

    def progress(self):
        return {"": (1, 4)}

    def close(self):
        self.closed += 1


@pytest.fixture
def grid(tmp_path):
    return FakeGrid(tmp_path / "sites", sites=("nancy", "sophia"))


@pytest.fixture
def make(grid, tmp_path):
    def make(*plans, **more):
        return Launcher(
            "p", ["sophia", "nancy", "nancy"], Script(*plans), grid, state_file=tmp_path / "s/p.json", **more
        )

    return make


def submit(*clusters, site="nancy"):
    return Plan(done=False, submit=[Submission(site, name, request(name), "k", 3) for name in clusters])


def test_a_submitted_job_is_tracked_until_it_ends(make, grid):
    launcher = make(submit("gres"))
    launcher.cycle(NIGHT)
    (job,) = launcher.state.jobs
    assert (job.id, job.place, job.key, job.progress, job.started) == (100, "nancy/gres", "k", 3, False)
    grid.start("nancy")
    launcher.cycle(NIGHT + minutes(1))
    assert job.started
    assert launcher.planner.ended == []
    grid.end("nancy")
    launcher.cycle(NIGHT + minutes(2))
    assert launcher.planner.ended == [100]
    assert launcher.state.jobs == []


def test_a_refused_job_is_a_failure_of_its_cluster_only(make, grid):
    grid.refuse = {"gres"}
    launcher = make(submit("gres", "gruss"))
    launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {"nancy/gres": 1}
    assert [job.role for job in launcher.state.jobs] == ["gruss"]


def test_a_silent_site_keeps_its_jobs_and_fails_nothing(make, grid):
    launcher = make(submit("gres"), submit("gres"))
    launcher.cycle(NIGHT)
    grid.down = {"nancy"}
    launcher.cycle(NIGHT + minutes(1))
    assert [job.id for job in launcher.state.jobs] == [100]
    assert launcher.planner.ended == []
    assert launcher.planner.seen[-1] == {"sophia": "looked at sophia"}
    assert launcher.state.health.strikes == {}


def test_a_job_of_a_site_silent_for_longer_than_its_walltime_is_forgotten(make, grid):
    launcher = make(submit("gres"))
    launcher.cycle(NIGHT)
    grid.down = {"nancy"}
    launcher.cycle(NIGHT + minutes(70))
    assert len(launcher.state.jobs) == 1
    launcher.cycle(NIGHT + minutes(71))
    assert launcher.state.jobs == []
    assert launcher.planner.ended == []


def test_a_launcher_finds_again_the_jobs_it_has_lost_track_of(make, grid):
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    grid.add("nancy", Job(8, "p.launcher", "Running", "abaca", 60))
    grid.add("nancy", Job(9, "other.gres", "Running", "abaca", 60))
    launcher = make()
    launcher.cycle(NIGHT)
    assert [(job.id, job.role, job.started) for job in launcher.state.jobs] == [(7, "gres", True)]


def test_two_jobs_with_the_same_id_on_two_sites_are_two_jobs(make, grid):
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    grid.add("sophia", Job(7, "p.musa", "Running", "abaca", 60))
    launcher = make()
    launcher.cycle(NIGHT)
    grid.end("nancy")
    launcher.cycle(NIGHT)
    assert [job.place for job in launcher.state.jobs] == ["sophia/musa"]


def test_jobs_are_cancelled_per_site_and_marked(make, grid):
    launcher = make(submit("gres", "gruss"))
    launcher.cycle(NIGHT)
    jobs = list(launcher.state.jobs)
    launcher.planner.plans = [Plan(done=False, cancel=jobs)]
    launcher.cycle(NIGHT)
    assert grid.cancelled == [("nancy", [100, 101])]
    assert all(job.cancelled for job in jobs)


def test_the_moves_of_the_work_folders_are_made(make, grid):
    make(Plan(done=False, moves=[Move("nancy", "work", "enqueue", ["a"])])).cycle(NIGHT)
    assert grid.site("nancy").snapshot()["queue"] == ["a"]


def test_a_site_that_stops_answering_halfway_does_not_stop_the_cycle(make, grid, monkeypatch):
    def silent(*_args):
        raise GridError("gone")

    monkeypatch.setattr(grid, "folder", silent)
    monkeypatch.setattr(grid, "submit", silent)
    plan = Plan(done=False, moves=[Move("nancy", "work", "enqueue", ["a"])], submit=submit("gres").submit)
    launcher = make(plan)
    assert not launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {}


def test_the_state_is_saved_before_anything_is_submitted(make, grid, tmp_path, monkeypatch):
    launcher = make(submit("gres"))
    saved = []
    monkeypatch.setattr(grid, "submit", lambda *_: saved.append(State.load(tmp_path / "s/p.json")) or 5)
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    launcher.cycle(NIGHT)
    assert [job.id for job in saved[0].jobs] == [7]
    assert [job.id for job in make().state.jobs] == [7, 5]


def test_ended_jobs_are_judged_again_when_the_judgement_failed(make, grid, monkeypatch):
    launcher = make(submit("gres"))
    launcher.cycle(NIGHT)
    grid.end("nancy")
    real = launcher.planner.digest
    monkeypatch.setattr(launcher.planner, "digest", lambda *_: (_ for _ in ()).throw(OSError("Hub")))
    with pytest.raises(OSError, match="Hub"):
        launcher.cycle(NIGHT)
    monkeypatch.setattr(launcher.planner, "digest", real)
    launcher.cycle(NIGHT)
    assert launcher.planner.ended == [100]


def test_each_cycle_writes_the_report(make, tmp_path, capsys):
    launcher = make(submit("gres"), status_file=tmp_path / "r/status.json")
    launcher.cycle(NIGHT)
    launcher.cycle(NIGHT + minutes(1))
    report = json.loads((tmp_path / "r/status.json").read_text(encoding="utf-8"))
    assert (report["done"], report["total"], report["jobs"]) == (1, 4, {"nancy/gres": [0, 1]})
    assert report["rate_per_hour"] == 0.0
    assert "1/4 done, jobs running 0, waiting 1" in capsys.readouterr().out


def test_a_preview_changes_nothing(make, grid, tmp_path):
    assert make(submit("gres")).preview(NIGHT) == ["nancy/gres (abaca): bash job.sh"]
    assert grid.submitted == []
    assert not (tmp_path / "s").exists()


class Clock:
    def __init__(self, now=NIGHT):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now = (self.now.astimezone(UTC) + timedelta(seconds=seconds)).astimezone(PARIS)


def run(launcher, clock, budget_s=600):
    return launcher.run(budget_s=budget_s, poll_s=60, clock=clock, sleep=clock.sleep)


def test_a_run_ends_when_the_work_is_done_and_forgets_its_state(make, tmp_path):
    launcher, clock = make(Plan(done=False), Plan(done=True)), Clock()
    assert run(launcher, clock) == DONE
    assert clock.now == NIGHT + minutes(1)
    assert launcher.planner.closed == 1
    assert not (tmp_path / "s/p.json").exists()


def test_a_run_hands_over_when_its_time_is_spent(make, tmp_path):
    launcher, clock = make(), Clock()
    assert run(launcher, clock) == HAND_OVER
    assert clock.now == NIGHT + minutes(10)
    assert launcher.planner.closed == 1
    assert (tmp_path / "s/p.json").exists()


def test_a_run_lasts_as_long_on_the_night_the_clocks_go_back(make):
    clock = Clock(datetime(2026, 10, 25, 2, 30, tzinfo=PARIS))
    assert run(make(), clock, budget_s=3600) == HAND_OVER
    assert clock.now.astimezone(UTC) == datetime(2026, 10, 25, 1, 30, tzinfo=UTC)


def test_a_failed_cycle_is_tried_again(make, capsys):
    launcher = make(OSError("Hub"), Plan(done=True))
    assert run(launcher, Clock()) == DONE
    assert "cycle failed, trying again: OSError('Hub')" in capsys.readouterr().out


def test_a_launcher_whose_first_cycles_all_fail_stops(make):
    clock = Clock()
    assert run(make(*[OSError("Hub")] * 9), clock) == FAILED
    assert clock.now == NIGHT + minutes(module.MAX_FAILED_CYCLES - 1)


def test_a_launcher_that_has_worked_once_keeps_trying(make):
    assert run(make(Plan(done=False), *[OSError("Hub")] * 8, Plan(done=True)), Clock()) == DONE


def test_a_pool_knows_its_place():
    assert GRES.place == "nancy/gres"


def test_a_home_keeps_a_reserve():
    assert View("seen", [], 3.0).spare_gb == 2.0


def test_a_run_that_gave_up_on_some_work_ends_with_its_own_status_and_lists_it(make, tmp_path, capsys):
    launcher = make(Plan(done=True, given_up=["a", "b"]), status_file=tmp_path / "status.json")
    assert launcher.run(budget_s=60, poll_s=1, clock=lambda: NIGHT) == GAPS
    assert launcher.planner.closed == 1
    assert not launcher.state_file.exists()
    assert json.loads((tmp_path / "status.json").read_text())["given_up"] == ["a", "b"]
    assert "given up, tried again by the next start: a, b" in capsys.readouterr().out


def test_a_nearly_full_site_is_reported(make, tmp_path):
    make(Plan(done=False, full=["nancy"]), status_file=tmp_path / "status.json").cycle(NIGHT)
    assert json.loads((tmp_path / "status.json").read_text())["full"] == ["nancy"]


def test_a_silent_site_a_failed_move_and_a_failed_job_are_said(make, grid, monkeypatch, capsys):
    launcher = make(submit("gres"))
    launcher.cycle(NIGHT)
    plan = submit("gres", site="sophia").submit
    move = Move("nancy", "work", "enqueue", ["a"])
    launcher.planner.plans = [Plan(done=False, moves=[move], cancel=list(launcher.state.jobs), submit=plan)]

    def silent(*_args):
        raise GridError("gone")

    for name in ("folder", "submit", "cancel"):
        monkeypatch.setattr(grid, name, silent)
    capsys.readouterr()
    launcher.cycle(NIGHT)
    grid.down = {"sophia"}
    launcher.cycle(NIGHT)
    out = capsys.readouterr().out
    for line in ("nancy: enqueue: gone", "nancy: cancel: gone", "sophia: gone", "sophia: sophia is down"):
        assert line in out


def test_each_submission_and_the_jobs_that_run_are_said(make, grid, capsys):
    grid.refuse = {"gruss"}
    launcher = make(submit("gres", "gruss", "grat"))
    assert launcher.given_up == []
    launcher.cycle(NIGHT)
    grid.start("nancy", 100)
    launcher.cycle(NIGHT)
    out = capsys.readouterr().out
    for line in ("nancy/gres (abaca): 100", "nancy/gruss (abaca): refused", "jobs running 1, waiting 1"):
        assert line in out


def test_the_report_names_its_launcher_and_its_files_are_easy_to_read(make, tmp_path):
    launcher = make(submit("gres"), status_file=tmp_path / "status.json")
    launcher.cycle(NIGHT)
    assert (tmp_path / "status.json").read_text().startswith('{\n "name": "p",\n')
    assert (tmp_path / "s/p.json").read_text().startswith('{\n "jobs": [\n  {\n')


def test_the_state_file_remembers_when_a_job_was_seen_and_the_speed(make, grid, tmp_path):
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    launcher = make()
    launcher.cycle(NIGHT)
    assert launcher.state.jobs[0].seen == NIGHT.timestamp()
    grid.add("nancy", Job(7, "p.gres", "Waiting", "abaca", 60))
    launcher.cycle(NIGHT + minutes(1))
    later = (NIGHT + minutes(1)).timestamp()
    assert (launcher.state.jobs[0].seen, launcher.state.jobs[0].started) == (later, True)
    assert State.load(tmp_path / "s/p.json").history == [(NIGHT.timestamp(), 1), (later, 1)]


def test_a_preview_asks_the_plan_what_a_cycle_asks(make, monkeypatch):
    launcher = make()
    asked = []
    monkeypatch.setattr(launcher.planner, "digest", lambda *args: asked.append(args))
    monkeypatch.setattr(launcher.planner, "plan", lambda *args: asked.append(args) or Plan(done=False))
    launcher.preview(NIGHT)
    (ended, views, health, clock), (seen, state, now) = asked
    assert (ended, health, clock) == ([], launcher.state.health, NIGHT.timestamp())
    assert (set(views), set(seen)) == ({"nancy", "sophia"}, {"nancy", "sophia"})
    assert (state, now) == (launcher.state, NIGHT)


def test_a_state_counts_the_jobs_of_an_item_that_are_not_cancelled(make, grid):
    launcher = make(submit("gres", "gruss", "grat"))
    launcher.cycle(NIGHT)
    launcher.state.jobs[0].cancelled = True
    launcher.state.jobs[1].key = "other"
    assert launcher.state.busy_on("k") == 1


def test_a_run_without_a_state_file_ends_too(make):
    launcher = make()
    assert launcher._finish() == DONE
