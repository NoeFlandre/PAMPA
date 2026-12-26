"""One run's results: ``fetch``, ``finalize`` and ``publish``."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import typer
from pampa_common.hub import Hub
from pampa_common.log import say

from pampa_assessment import settings
from pampa_assessment.card import KnnResults
from pampa_assessment.cli.files import read_shapes, run_pool
from pampa_assessment.cli.hub_io import commit_to_hub
from pampa_assessment.cli.options import PullRequest, Root
from pampa_assessment.comparison import Variant
from pampa_assessment.layout import (
    KNN_DIR,
    LLM_METRICS,
    LLM_PREDICTIONS,
    METRICS,
    PLACES_DIR,
)
from pampa_assessment.legend import load_legend
from pampa_assessment.publish import RunInputs, finalize, operations
from pampa_assessment.record import RunRecord
from pampa_assessment.scoring import Summary

app = typer.Typer()


def finish(root: Path, *, publish: bool) -> None:
    """Score the collected run, publish it unless held, and mark the root."""
    _finalize(root)
    if publish:
        _publish(root)
    (root / ("PUBLISHED" if publish else "COLLECTED")).touch()


@app.command("fetch", help="Download the published results")
def _fetch(root: Root) -> None:  # pragma: no cover
    # The published answers become the one result item that finalize reads.
    path = f"{RunRecord.read(root).prefix}{LLM_PREDICTIONS}"
    Hub().snapshot(settings.RESULTS_DATASET, [path], dest=root / "published")
    (root / "results").mkdir(exist_ok=True)
    (root / "published" / path).rename(root / "results" / "item-00000.parquet")


@app.command("finalize", help="Score the answers and draw the maps")
def _finalize(root: Root) -> None:
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    record = RunRecord.read(root)
    pool = record.pool or run_pool(root, ["id"]).height
    knn = _knn(root)
    order = pl.read_parquet(root / "order.parquet")
    sources = order.select("id", "source_text", "language") if "language" in order.columns else None
    inputs = RunInputs(
        legend,
        pool,
        landuse=record.landuse,
        regions=knn.regions if knn else None,
        labelling_round=record.labelling_round,
        unit=record.unit,
        captioner=record.captioner,
        source_revision=record.read_revision,
        task=record.task,
        shapes=read_shapes(root),
        sentences=record.sentences,
        sources=sources,
    )
    final = root / "final"
    metrics = finalize(root / "results", final, inputs)
    typer.echo(metrics)


def _knn(root: Path) -> KnnResults | None:
    """Return the nearest neighbours of a run root, or ``None`` before their job ran."""
    folder = root / KNN_DIR
    if not (folder / METRICS).exists():
        return None
    return KnnResults(pl.read_parquet(folder / METRICS), pl.read_parquet(folder / "regions.parquet"))


def variant_of(root: Path) -> Variant:
    """Return what the root card reads from a finalized run root."""
    record = json.loads((root / "final" / "summary.json").read_text(encoding="utf-8"))
    run = RunRecord.read(root)
    places = root / PLACES_DIR / METRICS
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(root / "final" / LLM_METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=_knn(root),
        places=pl.read_parquet(places) if places.exists() else None,
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        # A pool in a land-use folder has no folder of its own on the root card.
        folder=run.prefix if run.folder else "",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
    )


@app.command("publish", help="Upload one pool to the Hub, in one pull request")
def _publish(root: Root, pr: PullRequest = None) -> None:
    record = RunRecord.read(root)
    uploads = operations(root / "final", experiment_folders(root), prefix=record.prefix)
    say(commit_to_hub(uploads, record.commit_message, pr=pr))


def experiment_folders(root: Path) -> list[Path]:
    """Return the run's experiment folders that exist: nearest neighbours, places."""
    return [folder for folder in (root / KNN_DIR, root / PLACES_DIR) if folder.is_dir()]
