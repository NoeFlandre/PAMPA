"""``work`` and ``dispatch``: GPU workers answer the queued items, the launcher keeps them going."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer
from pampa_common import clock
from pampa_common.log import say, stage

from pampa_assessment import settings
from pampa_assessment.cli.options import Folder, Pool, Root, Workers
from pampa_assessment.cli.runs import finish
from pampa_assessment.layout import LLM_PREDICTIONS

app = typer.Typer()


STOP_BEFORE_END_MINUTES = 20


IDLE_MINUTES = 10


@app.command("work", help="Answer queued items on one GPU")
def _work(
    root: Root,
    job: Annotated[str, typer.Option()],
    model_dir: Folder,
    walltime_minutes: Workers,
    gpu_memory_mib: Workers,
    gpu: Annotated[str, typer.Option()],
) -> None:
    import polars as pl
    from pampa_common import parquet
    from pampa_common.dispatch.guard import ends_at_once
    from pampa_common.dispatch.worksite import WorkSite

    from pampa_assessment.answer.engine import VllmEngine, max_num_seqs
    from pampa_assessment.answer.pipeline import RunConfig
    from pampa_assessment.answer.worker import Limits, WorkerJob, claim_count, work
    from pampa_assessment.legend import load_legend
    from pampa_assessment.publish.record import RunRecord

    started = time.monotonic()
    record = RunRecord.read(root)
    parquet.reads(root.glob("*.parquet"))
    engine = VllmEngine(model_dir, gpu_memory_mib)
    worker = WorkerJob(
        order=pl.read_parquet(root / "order.parquet"),
        legend=load_legend(pl.read_parquet(root / "legend.parquet")),
        engine=engine,
        site=WorkSite(root),
        job_id=job,
        config=RunConfig(
            model=settings.MODEL_ID,
            model_revision=settings.MODEL_REVISION,
            source_revision=record.read_revision,
            seed=settings.SEED,
            engine=settings.ENGINE,
            gpu=gpu,
            task=record.task,
        ),
        item_size=settings.ITEM_SIZE,
    )
    limits = Limits(
        deadline=started + (walltime_minutes - STOP_BEFORE_END_MINUTES) * 60,
        idle_seconds=IDLE_MINUTES * 60,
        claim_count=claim_count(max_num_seqs(gpu_memory_mib), settings.ITEM_SIZE),
    )
    with ends_at_once():
        finished = work(worker, limits, time.monotonic, time.sleep, _now)
        say(f"finished items: {finished}")


def _now() -> str:
    return clock.now().isoformat()


@app.command("dispatch", help="Run the launcher of a run, then score and publish it")
def _dispatch(
    root: Root,
    name: Annotated[str, typer.Option(help="The launcher's name, the first part of its jobs' names")],
    budget_minutes: Annotated[float, typer.Option(help="Stop after this long")],
    poll_seconds: Annotated[float, typer.Option(help="The time between two looks at the sites")] = 60.0,
    publish: Annotated[
        bool, typer.Option(help="Publish when every item is in, else only score (COLLECTED)")
    ] = True,
) -> None:
    from pampa_common.dispatch.grid import Grid
    from pampa_common.dispatch.launcher import DONE

    from pampa_assessment.answer import launch

    launcher = launch.launcher(name, root, Grid(), Path.home())
    status = launcher.run(budget_s=budget_minutes * 60, poll_s=poll_seconds)
    if status == DONE:
        finish(root, publish=publish)
    raise typer.Exit(status)


@app.command("answers-check", help="Compare a run's answers with a pool's published ones (exit 1 on a miss)")
def _answers_check(root: Root, pool: Pool) -> None:
    import polars as pl
    from pampa_common.hub import Hub
    from pampa_common.marks import settle

    from pampa_assessment.neighbours.agreement import answer_marks
    from pampa_assessment.publish.pools import result_files

    path = f"{pool}/{LLM_PREDICTIONS}"
    with stage("answers compared with the published ones"):
        published = pl.scan_parquet(Hub().snapshot(settings.RESULTS_DATASET, [path]) / path)
        sample = pl.read_parquet(root / "order.parquet", columns=["id"])
        marks = answer_marks(sample, pl.read_parquet(result_files(root / "results")), published)
    settle(marks)
