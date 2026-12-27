"""GPU worker: claim items from the site queue and answer their sentences.

An item is a block of consecutive positions of the sentence order, named by its result file. The queue is a
folder in the site's home (``pampa_common.dispatch.worksite``), which the launcher fills and collects.
A worker claims a few items at a time, so one engine call holds about twice as
many prompts as the engine decodes at once. It stops claiming at its deadline and
leaves after a while with an empty queue. When it crashes, what runs it
(``pampa_common.dispatch.guard``) notes the items it still holds and gives them back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING

import polars as pl
from pampa_common import parquet
from pampa_common.log import stage

from pampa_assessment.answer.pipeline import build_prompts, build_rows

if TYPE_CHECKING:
    from collections.abc import Callable

    from pampa_common.dispatch.worksite import WorkSite

    from pampa_assessment.answer.pipeline import Engine, RunConfig
    from pampa_assessment.legend import Legend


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


def item_name(index: int) -> str:
    """Return the name of an item, for example ``item-00042.parquet``."""
    return f"item-{index:05d}.parquet"


def item_rows(order: pl.DataFrame, item: str, item_size: int) -> pl.DataFrame:
    """Return the sentences of one item: a block of consecutive positions."""
    start = int(item.removeprefix("item-").removesuffix(".parquet")) * item_size
    return order.filter((pl.col("position") >= start) & (pl.col("position") < start + item_size))


@dataclass(frozen=True)
class WorkerJob:
    """What one worker job needs to answer items."""

    order: pl.DataFrame
    legend: Legend
    engine: Engine
    site: WorkSite
    job_id: str
    config: RunConfig
    item_size: int


def process(job: WorkerJob, items: list[str], created_at: str) -> None:
    """Answer the sentences of several items in one engine call."""
    batches = [item_rows(job.order, item, job.item_size) for item in items]
    prompts = build_prompts(pl.concat(batches), job.legend, job.config.task)
    generations = job.engine.generate(prompts)
    offset = 0
    for item, batch in zip(items, batches, strict=True):
        answers = generations[offset : offset + batch.height]
        offset += batch.height
        rows = build_rows(batch, answers, job.legend, job.config, created_at)
        job.site.complete(job.job_id, item, partial(parquet.save, table=rows))


def work(
    job: WorkerJob,
    limits: Limits,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    timestamp: Callable[[], str],
) -> list[str]:
    """Process items until the deadline or a long idle spell; return the items."""
    finished: list[str] = []
    idle_since = clock()
    while clock() < limits.deadline:
        items = list(islice(job.site.claims(job.job_id), limits.claim_count))
        if items:
            with stage(f"answers of items {', '.join(items)}"):
                process(job, items, timestamp())
            finished.extend(items)
            idle_since = clock()
        elif clock() - idle_since >= limits.idle_seconds:
            break
        else:
            sleep(limits.poll_seconds)
    return finished
