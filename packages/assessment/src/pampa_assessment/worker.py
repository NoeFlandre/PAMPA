"""GPU worker: claim items from the site queue and answer their sentences.

A worker claims a few items at a time, so one engine call holds about twice as
many prompts as the engine decodes at once. It stops claiming at its deadline,
leaves after a while with an empty queue, and always gives back unfinished
claims when it stops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from pampa_assessment.pipeline import build_prompts, build_rows
from pampa_assessment.workqueue import OUTBOX, claim, deliver, release

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pampa_assessment.legend import Legend
    from pampa_assessment.pipeline import Engine, RunConfig


@dataclass(frozen=True)
class Limits:
    """When to stop claiming, how long to wait idle, how many items per call."""

    deadline: float
    idle_seconds: float
    claim_count: int
    poll_seconds: float = 15.0


def claim_count(max_num_seqs: int, item_size: int) -> int:
    """Return how many items make about twice the engine's batch."""
    return max(1, math.ceil(2 * max_num_seqs / item_size))


def item_rows(order: pl.DataFrame, index: int, item_size: int) -> pl.DataFrame:
    """Return the sentences of one item: a block of consecutive positions."""
    start = index * item_size
    return order.filter((pl.col("position") >= start) & (pl.col("position") < start + item_size))


@dataclass(frozen=True)
class WorkerJob:
    """What one worker job needs to answer items."""

    order: pl.DataFrame
    legend: Legend
    engine: Engine
    root: Path
    job_id: str
    config: RunConfig
    item_size: int


def process(job: WorkerJob, items: list[int], created_at: str) -> None:
    """Answer the sentences of several items in one engine call."""
    batches = [item_rows(job.order, index, job.item_size) for index in items]
    prompts = build_prompts(pl.concat(batches), job.legend, job.config.task)
    generations = job.engine.generate(prompts)
    offset = 0
    for index, batch in zip(items, batches, strict=True):
        answers = generations[offset : offset + batch.height]
        offset += batch.height
        rows = build_rows(batch, answers, job.legend, job.config, created_at)
        # `deliver` renames it into place, or drops it when another job was first.
        # ast-grep-ignore: one-temporary-name
        written = job.root / OUTBOX / f".item-{index:05d}.{job.job_id}.tmp"
        written.parent.mkdir(parents=True, exist_ok=True)
        # The same file.
        # ast-grep-ignore: whole-files
        rows.write_parquet(written)
        deliver(job.root, job.job_id, index, written)


def work(
    job: WorkerJob,
    limits: Limits,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    timestamp: Callable[[], str],
) -> list[int]:
    """Process items until the deadline or a long idle spell; return the items."""
    finished: list[int] = []
    idle_since = clock()
    try:
        while clock() < limits.deadline:
            items = claim(job.root, job.job_id, limits.claim_count)
            if items:
                process(job, items, timestamp())
                finished.extend(items)
                idle_since = clock()
            elif clock() - idle_since >= limits.idle_seconds:
                break
            else:
                sleep(limits.poll_seconds)
    finally:
        release(job.root, job.job_id)
    return finished
