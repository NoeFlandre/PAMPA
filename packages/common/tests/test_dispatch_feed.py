import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from dispatch_fakes import CHUC, DAY, GRES, GRUSS, MUSA, NIGHT, FakeGrid, minutes

from pampa_common.dispatch import feed
from pampa_common.dispatch.feed import Feeder, Limits, Project
from pampa_common.dispatch.health import PAUSE_S
from pampa_common.dispatch.launcher import Launcher
from pampa_common.dispatch.oar import Job
from pampa_common.dispatch.state import Tracked

ITEMS = [f"flickr/shard-{n:05d}.parquet" for n in range(20)]
LIMITS = Limits(abaca=10, besteffort=2, default=3, waiting_per_cluster=2, items_per_worker=1, queue_depth=2)


class Store:
    """Results are safe as soon as they are seen and leave the outbox, unless the store is `slow`."""

    def __init__(self, finished=(), *, slow=False):
        self.finished: set[str] = set(finished)
        self.closed, self.slow = False, slow
        self.grid = FakeGrid(Path("set by make"))

    def collect(self, site, outbox, now):
        if self.slow:
            return
        self.finished |= set(outbox)
        self.grid.folder(site, "work", "remove-outbox", outbox)

    def close(self):
        self.closed = True


@pytest.fixture
def grid(tmp_path):
    return FakeGrid(tmp_path / "sites")


@pytest.fixture
def make(grid, tmp_path):
    def make(items=ITEMS, store=None, pools=(GRES, GRUSS, MUSA), limits=LIMITS, prepare=""):
        project = Project(
            name="p",
            root="work",
            logs="logs",
            pools=pools,
            limits=limits,
            walltime=timedelta(hours=4),
            item_gb=0.1,
            worker=lambda minutes: f"bash worker.sh {minutes}",
            prepare=prepare,
            version="v1" if prepare else None,
        )
        store = store or Store()
        store.grid = grid
        planner = Feeder(project, items, store)
        return Launcher("p", [p.site for p in pools], planner, grid, state_file=tmp_path / "p.json")

    return make


def write(path):
    path.write_text("x")


def finish(grid, site, job, count=1):
    """The worker `job` finishes items of its site's queue."""
    work = grid.site(site)
    for _ in range(count):
        work.complete(str(job), work.claim(str(job)), write)


def test_one_worker_per_cluster_then_a_second_one(make, grid):
    make().cycle(NIGHT)
    assert grid.clusters() == ["nancy/gres", "nancy/gruss", "sophia/musa"] * 2
    request = grid.submitted[0][1]
    assert request.argv() == [
        *("oarsub", "-q", "abaca", "-n", "p.gres", "-p", "cluster='gres'", "-l", "gpu=1,walltime=4:00"),
        *("-O", "logs/%jobid%.out", "-E", "logs/%jobid%.err", "bash worker.sh 240"),
    ]


def test_a_full_queue_gets_no_more_jobs(make, grid):
    launcher = make()
    launcher.cycle(NIGHT)
    grid.submitted.clear()
    launcher.cycle(NIGHT + minutes(1))
    assert grid.submitted == []


def test_no_more_workers_than_the_work_left_needs(make, grid):
    launcher = make(ITEMS[:5], limits=Limits(items_per_worker=2))
    launcher.cycle(NIGHT)
    assert len(grid.submitted) == 3
    grid.start("nancy")
    launcher.cycle(NIGHT)
    assert len(grid.submitted) == 3


def test_the_cap_of_a_queue_counts_every_worker(make, grid):
    launcher = make(limits=Limits(abaca=4, items_per_worker=1))
    launcher.cycle(NIGHT)
    grid.start("nancy")
    grid.start("sophia")
    launcher.cycle(NIGHT)
    assert len(grid.submitted) == 4


def test_a_default_cluster_is_used_through_besteffort_by_day(make, grid):
    launcher = make(pools=(CHUC,))
    launcher.cycle(DAY)
    assert [request.queue for _, request in grid.submitted] == ["besteffort", "besteffort"]


def test_a_default_cluster_is_used_through_its_own_queue_by_night(make, grid):
    make(pools=(CHUC,)).cycle(NIGHT)
    assert [request.queue for _, request in grid.submitted] == ["default", "default"]


def test_a_waiting_default_job_that_could_cross_nine_is_cancelled(make, grid):
    grid.add("lille", Job(7, "p.chuc", "Waiting", "default", 4 * 3600))
    grid.add("lille", Job(8, "p.chuc", "Running", "default", 4 * 3600))
    make(pools=(CHUC,)).cycle(NIGHT.replace(hour=6))
    assert grid.cancelled == [("lille", [7])]


def test_sites_with_running_workers_get_items_and_the_others_none(make, grid):
    launcher = make()
    launcher.cycle(NIGHT)
    grid.start("nancy", 100)
    launcher.cycle(NIGHT)
    assert grid.site("nancy").snapshot()["queue"] == ITEMS[:2]
    assert grid.site("sophia").snapshot()["queue"] == []


def test_an_item_is_given_to_one_site_only(make, grid):
    grid.site("nancy").enqueue(ITEMS[:1])
    grid.site("sophia").enqueue(ITEMS[1:2])
    grid.site("sophia").claim("8")
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    grid.add("sophia", Job(8, "p.musa", "Running", "abaca", 60))
    make().cycle(NIGHT)
    assert grid.site("nancy").snapshot()["queue"] == [ITEMS[0], ITEMS[2]]
    assert grid.site("sophia").snapshot()["queue"] == ITEMS[3:5]


def test_finished_and_spare_items_leave_the_queues(make, grid):
    grid.site("nancy").enqueue(ITEMS[:4])
    grid.site("sophia").enqueue(ITEMS[4:5])
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    make(store=Store(ITEMS[:1])).cycle(NIGHT)
    assert grid.site("nancy").snapshot()["queue"] == ITEMS[1:3]
    assert grid.site("sophia").snapshot()["queue"] == []


def test_the_items_of_a_dead_worker_go_back_to_the_queue(make, grid):
    work = grid.site("nancy")
    work.enqueue(ITEMS[:2])
    for job in ("7", "9"):
        work.claim(job)
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    kept = work.snapshot()["claimed"]["7"]
    make().cycle(NIGHT)
    assert work.snapshot()["claimed"] == {"7": kept}
    assert len(work.snapshot()["queue"]) == 1 + 2  # given back, and the site filled to its depth


def test_a_worker_being_cancelled_keeps_its_items(make, grid, monkeypatch):
    launcher = make(ITEMS[:1])
    monkeypatch.setattr(grid, "cancel", lambda *_: None)
    grid.add("nancy", Job(7, "p.gres", "Waiting", "abaca", 60))
    grid.add("nancy", Job(6, "p.gres", "Waiting", "abaca", 60))
    launcher.cycle(NIGHT)
    assert [job.id for job in launcher.state.jobs if job.cancelled] == [7]
    grid.start("nancy", 7)
    grid.site("nancy").enqueue(ITEMS[:1])
    grid.site("nancy").claim("7")
    launcher.cycle(NIGHT)
    assert grid.site("nancy").snapshot()["claimed"] == {"7": ITEMS[:1]}


def test_spare_waiting_workers_are_cancelled_newest_first(make, grid):
    launcher = make(ITEMS[:3], store=Store())
    launcher.cycle(NIGHT)
    launcher.planner.store.finished |= {ITEMS[0], ITEMS[1]}
    launcher.cycle(NIGHT + minutes(1))
    assert grid.cancelled == [("sophia", [102]), ("nancy", [101])]


def test_the_run_is_done_once_every_result_is_collected(make, grid):
    launcher = make(ITEMS[:2])
    launcher.cycle(NIGHT)
    grid.start("nancy", 100)
    launcher.cycle(NIGHT)
    finish(grid, "nancy", 100, count=2)
    assert launcher.cycle(NIGHT)
    assert launcher.planner.progress() == {"flickr": (2, 2)}
    launcher.planner.close()
    assert launcher.planner.store.closed


def test_results_still_in_an_outbox_are_neither_given_again_nor_done(make, grid):
    launcher = make(ITEMS[:1], store=Store(slow=True))
    grid.site("nancy").enqueue(ITEMS[:1])
    finish(grid, "nancy", 7)
    grid.add("nancy", Job(8, "p.gres", "Waiting", "abaca", 60))
    assert not launcher.cycle(NIGHT)
    assert grid.submitted == []
    assert grid.cancelled == [("nancy", [8])]


def test_progress_counts_items_finished_before_this_run(make):
    launcher = make([*ITEMS[:2], "item"], store=Store(["old/shard-1.parquet"]))
    assert launcher.planner.progress() == {"": (0, 1), "flickr": (0, 2), "old": (1, 1)}


def test_a_cluster_whose_workers_end_twice_without_an_item_is_left_alone_for_a_while(make, grid):
    launcher = make(pools=(GRES,), limits=Limits(waiting_per_cluster=1, items_per_worker=1))
    for _ in range(2):
        launcher.cycle(NIGHT)
        grid.start("nancy")
        launcher.cycle(NIGHT)
        grid.end("nancy")
    grid.submitted.clear()
    launcher.cycle(NIGHT)
    assert launcher.state.health.left_alone(NIGHT.timestamp()) == ["nancy/gres"]
    assert grid.submitted == []
    launcher.cycle(NIGHT + timedelta(seconds=PAUSE_S))
    assert grid.clusters() == ["nancy/gres"]


def test_jobs_that_vanish_before_they_are_seen_running_are_failures(make, grid):
    launcher = make(pools=(GRES,))
    launcher.cycle(NIGHT)
    grid.end("nancy")
    launcher.cycle(NIGHT)
    assert launcher.state.health.left_alone(NIGHT.timestamp()) == ["nancy/gres"]


def test_a_worker_that_finished_items_clears_the_failures(make, grid):
    launcher = make(pools=(GRES,))
    launcher.state.health.fail("nancy/gres", 0.0)
    launcher.cycle(NIGHT)
    grid.start("nancy", 100)
    launcher.cycle(NIGHT)
    finish(grid, "nancy", 100)
    grid.end("nancy", 100)
    launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {}


def test_a_worker_that_found_no_work_is_no_failure(make, grid):
    launcher = make(pools=(GRES,))
    launcher.cycle(NIGHT)
    grid.start("nancy", 100)
    launcher.cycle(NIGHT)
    grid.site("nancy").dequeue(ITEMS)
    grid.end("nancy", 100)
    launcher.cycle(NIGHT)
    assert launcher.state.health.strikes == {}


def test_a_cancelled_worker_is_no_failure(make, grid):
    launcher = make(ITEMS[:1], pools=(GRES,))
    launcher.cycle(NIGHT)
    launcher.planner.store.finished |= set(ITEMS[:1])
    launcher.cycle(NIGHT)
    launcher.cycle(NIGHT)
    assert grid.cancelled == [("nancy", [100])]
    assert launcher.state.health.strikes == {}


def test_a_site_that_is_not_ready_is_prepared_first(make, grid):
    launcher = make(pools=(GRES,), prepare="bash prepare.sh v1")
    launcher.cycle(NIGHT)
    ((site, request),) = grid.submitted
    assert (site, request.name, request.command) == ("nancy", "p.prepare", "bash prepare.sh v1")
    assert (request.queue, request.resources, request.where) == ("abaca", "host=1", "gpu_count=0")
    launcher.cycle(NIGHT)
    assert len(grid.submitted) == 1
    root = grid.site("nancy").root
    root.mkdir(parents=True)
    (root / "READY").write_text("v1")
    grid.end("nancy")
    launcher.cycle(NIGHT)
    assert grid.clusters()[1:] == ["nancy/gres", "nancy/gres"]
    assert launcher.state.health.left_alone(NIGHT.timestamp()) == []


def test_a_failed_preparation_is_tried_again_later(make, grid):
    launcher = make(pools=(GRES,), prepare="bash prepare.sh v1")
    launcher.cycle(NIGHT)
    grid.start("nancy")
    grid.end("nancy")
    launcher.cycle(NIGHT)
    assert len(grid.submitted) == 1
    launcher.cycle(NIGHT + timedelta(seconds=feed.PREPARE_PAUSE_S))
    assert len(grid.submitted) == 2


def test_a_site_of_the_default_queue_is_prepared_in_besteffort_by_day(make, grid):
    make(pools=(CHUC,), prepare="bash prepare.sh v1").cycle(DAY)
    assert [request.queue for _, request in grid.submitted] == ["besteffort"]


def test_a_silent_site_gets_nothing_and_its_items_go_elsewhere(make, grid):
    grid.site("sophia").enqueue(ITEMS[:1])
    grid.down = {"sophia"}
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 60))
    make().cycle(NIGHT)
    assert {site for site, _ in grid.submitted} == {"nancy"}
    assert grid.site("nancy").snapshot()["queue"] == ITEMS[:2]


def crash(grid, site, item, times):
    """`item` crashes this many workers of a site, and goes back to its queue."""
    path = grid.site(site).root / "crashes" / item
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("0\n" * times)


def test_an_item_that_crashed_three_workers_is_given_up_and_the_run_ends_without_it(make, grid):
    store = Store(finished=ITEMS[1:])
    launcher = make(store=store)
    grid.site("nancy").enqueue([ITEMS[0]])
    crash(grid, "nancy", ITEMS[0], 2)
    assert not launcher.cycle(NIGHT)
    assert launcher.given_up == []
    crash(grid, "sophia", ITEMS[0], 1)
    assert launcher.cycle(NIGHT)
    assert launcher.given_up == [ITEMS[0]]
    for site in ("nancy", "sophia"):  # the next run starts afresh
        assert (grid.site(site).snapshot()["queue"], grid.site(site).snapshot()["crashes"]) == ([], {})


def test_an_item_given_up_leaves_the_queue_while_the_others_go_on(make, grid):
    launcher = make(ITEMS[:3], pools=(GRES,))
    launcher.cycle(NIGHT)
    grid.start("nancy")
    grid.site("nancy").enqueue([ITEMS[0]])
    crash(grid, "nancy", ITEMS[0], 3)
    assert not launcher.cycle(NIGHT)
    assert launcher.given_up == [ITEMS[0]]
    seen = grid.site("nancy").snapshot()
    assert (seen["queue"], seen["crashes"]) == (ITEMS[1:3], {ITEMS[0]: 3})


def test_an_item_is_not_given_up_while_a_worker_tries_it_nor_once_it_is_done(make, grid):
    launcher = make(ITEMS[:2], pools=(GRES,), store=Store(finished=ITEMS[1:2]))
    launcher.cycle(NIGHT)
    grid.start("nancy")
    grid.site("nancy").enqueue([ITEMS[0]])
    grid.site("nancy").claim("100")
    for item in ITEMS[:2]:
        crash(grid, "nancy", item, 3)
    assert not launcher.cycle(NIGHT)
    assert launcher.given_up == []


def test_a_nearly_full_site_gets_nothing_new_and_its_queue_goes_to_the_others(make, grid):
    launcher = make(ITEMS[:4], pools=(GRES, MUSA), limits=Limits(items_per_worker=1, queue_depth=2))
    launcher.cycle(NIGHT)
    grid.start("nancy", 100)
    grid.start("sophia", 101)
    launcher.cycle(NIGHT)
    assert grid.site("nancy").snapshot()["queue"] == ITEMS[:2]
    grid.room = {"nancy": 0.5}
    grid.submitted.clear()
    for minute in (1, 2):
        launcher.cycle(NIGHT + minutes(minute))
    assert grid.site("nancy").snapshot()["queue"] == []
    assert grid.cancelled == [("nancy", [102])]  # it only waited, the running one finishes
    assert set(grid.clusters()) <= {"sophia/musa"}
    grid.end("sophia")
    grid.room = {}
    grid.submitted.clear()
    launcher.cycle(NIGHT + minutes(3))
    assert "nancy/gres" in grid.clusters()


@pytest.mark.parametrize(("room", "prepared"), [(20.5, False), (21.0, True)])
def test_a_site_is_prepared_only_when_the_environment_fits(make, grid, room, prepared):
    launcher = make(pools=(GRES,), prepare="bash prepare.sh")
    launcher.planner.project = replace(launcher.planner.project, prepare_gb=20.0)
    grid.room = {"nancy": room}
    launcher.cycle(NIGHT)
    assert bool(grid.submitted) is prepared


def test_a_worker_being_cancelled_does_not_count_and_is_not_cancelled_twice(make, grid):
    launcher = make(ITEMS[:2], pools=(GRES,))
    launcher.cycle(NIGHT)
    for job in launcher.state.jobs:
        job.cancelled = True  # oardel was asked, and OAR still lists the job
    grid.room = {"nancy": 0.5}
    launcher.cycle(NIGHT)
    assert grid.cancelled == []


def test_a_site_holds_no_more_items_than_its_home_has_room_for(make, grid):
    """Three workers would keep 6 items. At 0.1 GB an item, 0.55 GB above the reserve hold 5."""
    launcher = make(pools=(GRES, GRUSS))
    launcher.cycle(NIGHT)
    grid.start("nancy")
    for number in list(grid.queue["nancy"])[3:]:
        grid.end("nancy", number)
    grid.room = {"nancy": 1.55}
    launcher.cycle(NIGHT + minutes(1))
    assert len(grid.site("nancy").snapshot()["queue"]) == 5
    grid.site("nancy").claim("100")
    launcher.cycle(NIGHT + minutes(2))
    seen = grid.site("nancy").snapshot()
    assert len(seen["queue"]) == 4  # and the one that is claimed
    grid.room = {"nancy": 1.25}  # other files came in
    launcher.cycle(NIGHT + minutes(3))
    assert len(grid.site("nancy").snapshot()["queue"]) == 1


def test_a_preparation_leaves_room_for_the_results_of_the_items_the_site_holds(make, grid, tmp_path):
    launcher = make(pools=(GRES,), prepare="bash prepare.sh")
    launcher.planner.project = replace(launcher.planner.project, prepare_gb=20.0)
    launcher.status_file = tmp_path / "status.json"
    launcher.state.jobs.append(Tracked(7, "nancy", "gres", "abaca", 3600, NIGHT.timestamp(), 0, started=True))
    grid.add("nancy", Job(7, "p.gres", "Running", "abaca", 3600))
    grid.site("nancy").enqueue(ITEMS[:1])
    grid.site("nancy").claim("7")
    grid.room = {"nancy": 21.05}
    launcher.cycle(NIGHT)
    assert grid.submitted == []
    assert json.loads((tmp_path / "status.json").read_text())["full"] == ["nancy"]
    grid.room = {"nancy": 21.35}
    launcher.cycle(NIGHT + minutes(1))
    assert grid.clusters() == ["nancy/prepare"]


def test_a_site_being_prepared_gets_no_items(make, grid):
    launcher = make(pools=(GRES,), prepare="bash prepare.sh")
    for number, role in ((7, "gres"), (8, "prepare")):
        launcher.state.jobs.append(
            Tracked(number, "nancy", role, "abaca", 3600, NIGHT.timestamp(), 0, started=True)
        )
        grid.add("nancy", Job(number, f"p.{role}", "Running", "abaca", 3600))
    grid.site("nancy").enqueue(ITEMS[:1])
    launcher.cycle(NIGHT)
    assert grid.site("nancy").snapshot()["queue"] == []


def test_no_worker_is_added_beyond_those_whose_results_fit(make, grid):
    """At 2 items of 0.1 GB a worker, 0.35 GB above the reserve is enough for one worker."""
    grid.room = {"nancy": 1.35}
    launcher = make(pools=(GRES, GRUSS))
    launcher.cycle(NIGHT)
    grid.start("nancy", next(iter(grid.queue["nancy"])))
    launcher.cycle(NIGHT + minutes(1))
    assert [job.state for job in grid.queue["nancy"].values()] == ["Running"]
