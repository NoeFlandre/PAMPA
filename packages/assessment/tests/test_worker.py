from collections.abc import Sequence
from pathlib import Path
from typing import override

import polars as pl
import pytest
from pampa_common.dispatch.worksite import WorkSite

from pampa_assessment.legend import Legend
from pampa_assessment.pipeline import Generation
from pampa_assessment.worker import (
    Limits,
    WorkerJob,
    claim_count,
    item_name,
    item_rows,
    work,
)
from support import CONFIG, FakeEngine, make_order


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def make_job(tmp_path: Path, legend: Legend, engine: FakeEngine) -> WorkerJob:
    return WorkerJob(make_order(10), legend, engine, WorkSite(tmp_path), "7", CONFIG, item_size=4)


def test_claim_count_covers_twice_the_engine_batch() -> None:
    assert claim_count(256, 250) == 3
    assert claim_count(1, 250) == 1


def test_item_rows_are_a_block_of_positions() -> None:
    assert item_rows(make_order(10), item_name(2), 4)["position"].to_list() == [8, 9]


def test_worker_answers_every_item_then_leaves_when_idle(tmp_path: Path, legend: Legend) -> None:
    items = [item_name(index) for index in range(3)]
    WorkSite(tmp_path).enqueue(items)
    engine = FakeEngine()
    clock = Clock()
    limits = Limits(deadline=1e9, idle_seconds=30, claim_count=2, poll_seconds=20)
    finished = work(make_job(tmp_path, legend, engine), limits, clock, clock.sleep, lambda: "t")
    assert sorted(finished) == items
    assert engine.calls == 2
    assert WorkSite(tmp_path).snapshot()["outbox"] == items
    rows = pl.read_parquet(tmp_path / "outbox" / "item-00002.parquet")
    assert rows["position"].to_list() == [8, 9]
    assert WorkSite(tmp_path).snapshot()["claimed"] == {}
    assert clock.now == 40


def test_worker_claims_nothing_after_the_deadline(tmp_path: Path, legend: Legend) -> None:
    WorkSite(tmp_path).enqueue([item_name(0)])
    clock = Clock()
    clock.now = 5.0
    limits = Limits(deadline=5.0, idle_seconds=30, claim_count=1)
    job = make_job(tmp_path, legend, FakeEngine())
    assert work(job, limits, clock, clock.sleep, lambda: "t") == []
    assert WorkSite(tmp_path).snapshot()["queue"] == [item_name(0)]


class BrokenEngine(FakeEngine):
    @override
    def generate(self, prompts: Sequence[list[dict[str, str]]]) -> list[Generation]:
        raise MemoryError


def test_a_worker_whose_engine_fails_keeps_its_claims_for_the_guard(tmp_path: Path, legend: Legend) -> None:
    items = [item_name(0), item_name(1)]
    WorkSite(tmp_path).enqueue(items)
    job, clock = make_job(tmp_path, legend, BrokenEngine()), Clock()
    limits = Limits(deadline=1.0, idle_seconds=30, claim_count=2)
    with pytest.raises(MemoryError):
        work(job, limits, clock, clock.sleep, lambda: "t")
    assert WorkSite(tmp_path).snapshot()["claimed"] == {job.job_id: items}
