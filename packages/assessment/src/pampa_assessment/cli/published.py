"""Commands that rework the published pools from one download, then commit once."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from huggingface_hub import CommitOperationAdd, HfApi
from pampa_common.log import say

from pampa_assessment import hub, root_files, settings
from pampa_assessment.balanced import PAIRS, balanced_scores, write_balanced
from pampa_assessment.cli.files import published_record
from pampa_assessment.cli.hub_io import (
    commit_to_hub,
    hub_token,
    load_legends,
    polygon_shapes,
    snapshot_head,
    uploads_of,
)
from pampa_assessment.cli.options import Snapshot
from pampa_assessment.configs import method_tables, tagged_operations
from pampa_assessment.held_out import held_out_scores, read_answers, write_held_out
from pampa_assessment.layout import (
    KNN_DIR,
    LLM_PREDICTIONS,
    PREDICTIONS,
    SUMMARY,
)
from pampa_assessment.legend import Legend
from pampa_assessment.publish import redraw_operations, sample_places
from pampa_assessment.root_card import (
    ROOT_POOLS,
    SMALL_FILES,
    folder_operations,
    publish_root_card,
)

app = typer.Typer()


@app.command("redraw-maps", help="Redraw every published map, in one pull request")
def _redraw_maps(
    snapshot: Snapshot,
    pr: Annotated[
        str | None, typer.Option(help="Add to this open Hub pull request (refs/pr/N) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    # One download of the files the maps need, then one pull request of every map, for the owner to merge.
    hub.snapshot(
        settings.RESULTS_DATASET,
        [f"*/{LLM_PREDICTIONS}", f"*/{SUMMARY}", f"*/{KNN_DIR}/regions.parquet"],
        local_dir=snapshot,
    )
    import shapely

    polygons = {
        folder: list(shapely.from_wkb(polygon_shapes(wanted, revision, complete=True)["geometry"].to_list()))
        for folder, (wanted, revision) in sample_places(snapshot).items()
    }
    uploads = redraw_operations(snapshot, polygons)
    say(f"maps {len(uploads)}")
    say(
        commit_to_hub(uploads, "Redraw every map in the shared style of the PAMPA maps", pr=True, revision=pr)
    )


@app.command(
    "refresh-card",
    help="Redraw the root card's charts, the results table and the folder cards, as a Hub pull request",
)
def _refresh_card(
    pr: Annotated[
        str | None, typer.Option(help="Add to this open Hub pull request (refs/pr/N) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    typer.echo(publish_root_card(pr))


@app.command(
    "folder-cards",
    help="Rewrite every pool folder's short card and delete retired files, as one Hub pull request",
)
def _folder_cards(snapshot: Snapshot) -> None:  # pragma: no cover
    # One download of the small files at the head, one pull request that leaves the root card as it is.
    head = snapshot_head(snapshot, list(SMALL_FILES))
    files = HfApi(token=hub_token()).list_repo_files(
        settings.RESULTS_DATASET, repo_type="dataset", revision=head
    )
    operations = folder_operations(snapshot, files)
    typer.echo(
        commit_to_hub(operations, "Rewrite the folder cards and delete retired files", parent=head, pr=True)
    )


@app.command("root-files", help="Write the root CITATION.cff and STAC Collection into a download")
def _root_files(
    snapshot: Snapshot, version: Annotated[str, typer.Option(help="The dataset version, as v2.2")]
) -> None:  # pragma: no cover
    folders = [*snapshot.glob(f"*/sentences/*/*/{PREDICTIONS}"), *snapshot.glob(f"*/photos/*/{PREDICTIONS}")]
    points = pl.concat([pl.scan_parquet(path).select("lat", "lon") for path in folders])
    for path in root_files.write(snapshot, points, version):
        say(str(path))


@app.command("retag", help="Tag every table of a method other than the language model again, one commit")
def _retag(
    snapshot: Snapshot,
    pr: Annotated[str | None, typer.Option(help="Commit to this Hub pull request (refs/pr/N)")] = None,
) -> None:  # pragma: no cover
    # One download of those tables and the summaries, then one commit of the tables tagged again.
    api = HfApi(token=hub_token())
    target = pr or "main"
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    tables = method_tables(api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head))
    hub.snapshot(settings.RESULTS_DATASET, [*tables, f"*/{SUMMARY}"], revision=head, local_dir=snapshot)
    uploads = [CommitOperationAdd(path, str(snapshot / path)) for path in tables]
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(
            uploads, lambda where: json.loads((snapshot / where / SUMMARY).read_text(encoding="utf-8"))
        ),
        commit_message="Name the model that answers each table: the embedding model for nearest neighbours",
        parent_commit=head,
        revision=target,
    )
    say(info.oid)


# The published files of a pool that its held-out scores are read from.
HELD_OUT_INPUTS = (SUMMARY, LLM_PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}")


@app.command("held-out", help="Score the language model on the nearest neighbours' test texts, one commit")
def _held_out(
    snapshot: Snapshot,
    pr: Annotated[str | None, typer.Option(help="Commit to this Hub pull request (refs/pr/N)")] = None,
) -> None:  # pragma: no cover
    # One download of both methods' answers, then one commit of a table per pool.
    api = HfApi(token=hub_token())
    target = pr or "main"
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    patterns = [f"*/{path}" for path in HELD_OUT_INPUTS]
    hub.snapshot(settings.RESULTS_DATASET, patterns, revision=head, local_dir=snapshot)
    legends = load_legends(snapshot)
    written: list[Path] = []
    for name in ROOT_POOLS:
        folder = snapshot / name
        model, knn = read_answers(folder / LLM_PREDICTIONS, folder / KNN_DIR / PREDICTIONS)
        if knn is not None:
            legend = legends[published_record(folder).task]
            written.append(write_held_out(folder, held_out_scores(model, knn, legend)))
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(
            uploads_of(written, snapshot),
            lambda where: json.loads((snapshot / where / SUMMARY).read_text(encoding="utf-8")),
        ),
        commit_message="Score the language model on the nearest neighbours' test texts alone",
        parent_commit=head,
        revision=target,
    )
    say(info.oid)


# The labellers whose sentence pools come in pairs.
LABELLERS = ("lfm25", "gemma4")


@app.command(
    "balanced", help="Score each pair of sentence pools on the cells both hold, at one class mix, one commit"
)
def _balanced(
    snapshot: Snapshot,
    pr: Annotated[str | None, typer.Option(help="Commit to this Hub pull request (refs/pr/N)")] = None,
) -> None:  # pragma: no cover
    # One download of the sentence answers, then one commit of a table per pool.
    api = HfApi(token=hub_token())
    target = pr or "main"
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    patterns = [f"*/sentences/*/*/{path}" for path in (SUMMARY, LLM_PREDICTIONS)]
    hub.snapshot(settings.RESULTS_DATASET, patterns, revision=head, local_dir=snapshot)
    legends = load_legends(snapshot)
    written = [
        path
        for task, labeller, pair in product(legends, LABELLERS, PAIRS)
        for path in _write_balanced_pair(snapshot / task / "sentences", pair, labeller, legends[task])
    ]
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(
            uploads_of(written, snapshot),
            lambda where: json.loads((snapshot / where / SUMMARY).read_text(encoding="utf-8")),
        ),
        commit_message="Score each pair of sentence pools on the cells both hold, at one class mix",
        parent_commit=head,
        revision=target,
    )
    say(info.oid)


def _write_balanced_pair(
    sentences: Path, pair: tuple[str, str], labeller: str, legend: Legend
) -> list[Path]:  # pragma: no cover
    """Score the pools ``pair`` under ``sentences`` on the cells both hold, at one mix; write each."""
    folders = [sentences / kind / labeller for kind in pair]
    columns = ["cell", "gold_identifiers", "predicted"]
    first, second = (pl.read_parquet(folder / LLM_PREDICTIONS, columns=columns) for folder in folders)
    scores = balanced_scores(first, second, legend)
    return [write_balanced(folder, table) for folder, table in zip(folders, scores, strict=True)]
