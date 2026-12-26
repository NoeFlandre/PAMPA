"""One run's results: ``fetch``, ``finalize`` and ``publish``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import typer
from pampa_common.log import say

from pampa_assessment import hub, settings
from pampa_assessment.card import KnnResults, PlaceResults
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
    SUMMARY,
)
from pampa_assessment.legend import load_legend
from pampa_assessment.publish import CardInputs, finalize, operations
from pampa_assessment.record import RunRecord
from pampa_assessment.scoring import Summary

if TYPE_CHECKING:
    from collections.abc import Callable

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
    hub.snapshot(settings.RESULTS_DATASET, [path], local_dir=root / "published")
    (root / "results").mkdir(exist_ok=True)
    (root / "published" / path).rename(root / "results" / "item-00000.parquet")


@app.command("finalize", help="Score and write the card")
def _finalize(root: Root) -> None:
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    record = RunRecord.read(root)
    pool = record.pool or run_pool(root, ["id"]).height
    knn, places = _knn_and_places(root)
    order = pl.read_parquet(root / "order.parquet")
    sources = order.select("id", "source_text", "language") if "language" in order.columns else None
    inputs = CardInputs(
        legend,
        pool,
        landuse=record.landuse,
        knn=knn,
        places=places,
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


def _knn_and_places(
    root: Path,
) -> tuple[KnnResults | None, PlaceResults | None]:
    knn, places = root / KNN_DIR, root / PLACES_DIR
    return (
        _read(knn, lambda m, s: KnnResults(m, s, pl.read_parquet(knn / "regions.parquet"))),
        _read(places, PlaceResults),
    )


def variant_of(root: Path) -> Variant:
    """Return what the root card reads from a finalized run root."""
    record = json.loads((root / "final" / "summary.json").read_text(encoding="utf-8"))
    run = RunRecord.read(root)
    knn, places = _knn_and_places(root)
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(root / "final" / LLM_METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=knn,
        places=places,
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        # A pool in a land-use folder has no folder of its own on the root card.
        folder=run.prefix if run.folder else "",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
    )


def _read[T](folder: Path, make: Callable[[pl.DataFrame, dict[str, Any]], T]) -> T | None:
    if not (folder / METRICS).exists():
        return None
    summary = json.loads((folder / SUMMARY).read_text())
    return make(pl.read_parquet(folder / METRICS), summary)


@app.command("publish", help="Upload one pool to the Hub, in one pull request")
def _publish(root: Root, pr: PullRequest = None) -> None:
    record = RunRecord.read(root)
    uploads = operations(root / "final", experiment_folders(root), prefix=record.prefix)
    say(commit_to_hub(uploads, record.commit_message, pr=pr))


def experiment_folders(root: Path) -> list[Path]:
    """Return the run's experiment folders that exist: nearest neighbours, places."""
    return [folder for folder in (root / KNN_DIR, root / PLACES_DIR) if folder.is_dir()]
