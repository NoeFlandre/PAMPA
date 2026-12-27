"""``work`` and ``control``: GPU workers answer the queued items, the controller keeps them going."""

from __future__ import annotations

import json
import math
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from pampa_common.hub import Hub
from pampa_common.log import say
from pampa_common.marks import settle

from pampa_assessment import settings
from pampa_assessment.agreement import answer_marks
from pampa_assessment.cli.files import write_atomic
from pampa_assessment.cli.options import Folder, Pool, Root, Workers
from pampa_assessment.cli.runs import finish
from pampa_assessment.control import Setup, cycle
from pampa_assessment.controller import dump_memory, load_memory
from pampa_assessment.engine import max_num_seqs
from pampa_assessment.g5k import CommandError, Grid, home_relative
from pampa_assessment.layout import LLM_PREDICTIONS
from pampa_assessment.legend import load_legend
from pampa_assessment.pipeline import RunConfig
from pampa_assessment.publish import result_files
from pampa_assessment.record import RunRecord
from pampa_assessment.worker import Limits, WorkerJob, claim_count, work

app = typer.Typer()


CYCLE_SECONDS = 60


STOP_BEFORE_END_MINUTES = 20


IDLE_MINUTES = 10


@app.command("work", help="Answer queued items on one GPU")
def _work(
    root: Root,
    job: Annotated[str, typer.Option()],
    model_dir: Folder,
    walltime_minutes: Workers,
    memory_mib: Workers,
    gpu: Annotated[str, typer.Option()],
) -> None:
    from pampa_assessment.engine import VllmEngine

    started = time.monotonic()
    record = RunRecord.read(root)
    engine = VllmEngine(model_dir, memory_mib)
    worker = WorkerJob(
        order=pl.read_parquet(root / "order.parquet"),
        legend=load_legend(pl.read_parquet(root / "legend.parquet")),
        engine=engine,
        root=root,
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
        claim_count=claim_count(max_num_seqs(memory_mib), settings.ITEM_SIZE),
    )
    finished = work(worker, limits, time.monotonic, time.sleep, _now)
    say(f"finished items: {finished}")


def _now() -> str:
    return datetime.now(tz=UTC).isoformat()


def _run(command: list[str]) -> str:
    try:
        result = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, check=True, timeout=300
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise CommandError(str(error)) from error
    return result.stdout


@app.command("control", help="Run the controller loop")
def _control(
    root: Root,
    hours: Annotated[float, typer.Option()],
    publish: Annotated[
        bool, typer.Option(help="Publish when every item is in, else only score (COLLECTED)")
    ] = True,
) -> None:
    sentences = pl.scan_parquet(root / "order.parquet").select(pl.len()).collect().item()
    setup = Setup(
        items=math.ceil(sentences / settings.ITEM_SIZE),
        item_size=settings.ITEM_SIZE,
        results=root / "results",
        clusters=settings.CLUSTERS,
    )
    setup.results.mkdir(parents=True, exist_ok=True)
    grid = Grid(run=_run, root=home_relative(root, Path.home()))
    memory_file = root / "controller.json"
    stop_at = time.monotonic() + hours * 3600
    while time.monotonic() < stop_at:
        memory = load_memory(memory_file.read_text() if memory_file.exists() else "")
        report = cycle(grid, setup, memory, datetime.now().astimezone())
        write_atomic(memory_file, dump_memory(memory))
        write_atomic(root / "status.json", json.dumps(report, indent=1))
        if report["finished"]:
            finish(root, publish=publish)
            return
        time.sleep(CYCLE_SECONDS)


@app.command("answers-check", help="Compare a run's answers with a pool's published ones (exit 1 on a miss)")
def _answers_check(root: Root, pool: Pool) -> None:
    path = f"{pool}/{LLM_PREDICTIONS}"
    published = pl.scan_parquet(Hub().snapshot(settings.RESULTS_DATASET, [path]) / path)
    sample = pl.read_parquet(root / "order.parquet", columns=["id"])
    settle(answer_marks(sample, pl.read_parquet(result_files(root / "results")), published))
