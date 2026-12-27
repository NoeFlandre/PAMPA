import shutil
from datetime import timedelta
from pathlib import Path
from typing import override

import pytest
from pampa_common.dispatch.feed import Feeder
from pampa_common.dispatch.grid import Grid, GridError

from pampa_assessment import settings
from pampa_assessment.answer import launch
from support import make_order

ITEMS = ["item-00000.parquet", "item-00001.parquet"]


class FakeGrid(Grid):
    """The outboxes of the sites, as local folders."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root, self.down, self.pulls = root, False, 0

    def answer(self, site: str, item: str, text: str = "x") -> None:
        path = self.root / site / "gr-eval" / "outbox" / item
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    @override
    def pull(self, site: str, source: str, dest: Path) -> None:
        self.pulls += 1
        if self.down:
            msg = "down"
            raise GridError(msg)
        shutil.copytree(self.root / site / source, dest, dirs_exist_ok=True)


@pytest.fixture
def grid(tmp_path: Path) -> FakeGrid:
    return FakeGrid(tmp_path / "sites")


def test_the_answers_are_copied_once_and_stay_in_the_outbox(grid: FakeGrid, tmp_path: Path) -> None:
    store = launch.FolderStore(grid, "gr-eval", tmp_path / "results")
    grid.answer("nancy", ITEMS[0])
    for _ in range(2):
        store.collect("nancy", ITEMS[:1], 0)
    store.close()
    assert (store.finished, grid.pulls) == ({ITEMS[0]}, 1)
    assert (tmp_path / "results" / ITEMS[0]).read_text() == "x"
    assert (grid.root / "nancy" / "gr-eval" / "outbox" / ITEMS[0]).exists()


def test_the_answers_of_a_site_that_fails_are_copied_later(
    grid: FakeGrid, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = launch.FolderStore(grid, "gr-eval", tmp_path / "results")
    grid.answer("nancy", ITEMS[0])
    grid.down = True
    store.collect("nancy", ITEMS[:1], 0)
    assert store.finished == set()
    assert "nancy: outbox not copied: down" in capsys.readouterr().out
    grid.down = False
    store.collect("nancy", ITEMS[:1], 60)
    assert store.finished == {ITEMS[0]}


def test_the_next_launcher_starts_from_the_answers_collected(grid: FakeGrid, tmp_path: Path) -> None:
    root = tmp_path / "gr-eval-no"
    (root / "results").mkdir(parents=True)
    (root / "results" / ITEMS[1]).touch()
    make_order(settings.ITEM_SIZE + 1).write_parquet(root / "order.parquet")  # the last item may be short
    made = launch.launcher("run", root, grid, tmp_path)
    assert isinstance(made.planner, Feeder)
    assert (made.planner.items, made.planner.store.finished) == (ITEMS, {ITEMS[1]})
    assert made.planner.project.root == "gr-eval-no"
    assert set(made.sites) == {"grenoble", "nancy", "rennes", "sophia"}
    assert made.state_file == tmp_path / ".cache/pampa-dispatch/run.json"
    assert made.status_file == tmp_path / ".cache/pampa-dispatch/run.status.json"


def test_a_worker_runs_the_code_of_its_root_for_its_walltime() -> None:
    project = launch.project("run", "gr-eval-no")
    assert project.worker(180) == "GR_ROOT=gr-eval-no bash gr-eval-no/code/scripts/g5k/worker.sh 180"
    assert project.walltime == timedelta(hours=3)
    assert (project.name, project.logs) == ("run", "pampa-logs/PAMPA-Assessment")


def test_the_model_fits_on_every_cluster_and_the_sites_take_turns() -> None:
    assert all(pool.memory_gb >= 24 and pool.queue == "abaca" for pool in launch.POOLS)
    assert len({pool.place for pool in launch.POOLS}) == len(launch.POOLS)
    assert len({pool.site for pool in launch.POOLS[:4]}) == 4
