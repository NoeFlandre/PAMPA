"""A real worker killed in the middle of each file it writes starts again, and gives the same answers."""

from pathlib import Path

import polars as pl

from killed import check_restart

WORK = """
import polars as pl
from support import CONFIG, FakeEngine, make_order
from pampa_assessment.legend import load_legend
from pampa_assessment.answer.worker import Limits, WorkerJob, work
from pampa_common.dispatch.worksite import WorkSite

site = WorkSite(folder)
if not (folder / "queue").exists():
    site.enqueue([f"item-{number:05d}.parquet" for number in range(3)])
site.give_back("7")  # as the launcher does for a job that died
legend = load_legend(pl.read_parquet(folder.parent / "legend.parquet"))
job = WorkerJob(make_order(10), legend, FakeEngine(), site, "7", CONFIG, item_size=4)
times = iter(range(1000))
limits = Limits(deadline=900, idle_seconds=3, claim_count=2)
work(job, limits, lambda: next(times), lambda _: None, lambda: "t")
"""


def test_the_items_of_a_killed_worker_are_answered_again(tmp_path: Path, legend_table: pl.DataFrame) -> None:
    legend_table.write_parquet(tmp_path / "legend.parquet")
    assert check_restart(WORK, tmp_path, "outbox") == 3
