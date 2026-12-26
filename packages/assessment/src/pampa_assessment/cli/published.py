"""Commands that rework the published pools from one download, then commit once."""

from __future__ import annotations

import tempfile
from itertools import product
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from huggingface_hub import CommitOperationAdd, HfApi
from pampa_common.crosscheck import crosscheck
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
from pampa_assessment.cli.options import PullRequest, Snapshot
from pampa_assessment.configs import method_tables
from pampa_assessment.crosscheck import checks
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
    refresh_operations,
)

app = typer.Typer()


@app.command("crosscheck", help="Check that a release's tables agree with each other and with its card")
def _crosscheck(
    folder: Annotated[Path, typer.Option(help="Where to download the release, or where it already is")],
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset")] = "main",
) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        legends = load_legends(Path(scratch))
    crosscheck(
        folder,
        checks(legends),
        lambda patterns: hub.snapshot(
            settings.RESULTS_DATASET, patterns, revision=revision, local_dir=folder
        ),
        embeddings=False,
    )


@app.command("redraw-maps", help="Redraw every published map, in one pull request")
def _redraw_maps(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:  # pragma: no cover
    # One download of the files the maps need, then one pull request of every map, for the owner to merge.
    hub.snapshot(
        settings.RESULTS_DATASET,
        [f"*/{LLM_PREDICTIONS}", f"*/{SUMMARY}", f"*/{KNN_DIR}/regions.parquet"],
        revision=pr,
        local_dir=snapshot,
    )
    import shapely

    polygons = {
        folder: list(shapely.from_wkb(polygon_shapes(wanted, revision, complete=True)["geometry"].to_list()))
        for folder, (wanted, revision) in sample_places(snapshot).items()
    }
    uploads = redraw_operations(snapshot, polygons)
    say(f"maps {len(uploads)}")
    say(commit_to_hub(uploads, "Redraw every map in the shared style of the PAMPA maps", pr=pr))


@app.command(
    "refresh-card",
    help="Redraw the root card's charts, the results table and the folder cards, as a Hub pull request",
)
def _refresh_card(
    pr: PullRequest = None,
) -> None:  # pragma: no cover
    # Refused if the dataset moved since its small files were read.
    api = HfApi(token=hub_token())
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=pr).sha
    root = hub.snapshot(settings.RESULTS_DATASET, list(SMALL_FILES), revision=head)
    files = api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head)
    message = "Refresh the figures, the results table and the folder cards from the published pools"
    typer.echo(commit_to_hub(refresh_operations(root, files), message, parent=head, pr=pr))


@app.command(
    "folder-cards",
    help="Rewrite every pool folder's short card and delete retired files, as one Hub pull request",
)
def _folder_cards(snapshot: Snapshot, pr: PullRequest = None) -> None:  # pragma: no cover
    # One download of the small files at the head, one pull request that leaves the root card as it is.
    head = snapshot_head(snapshot, list(SMALL_FILES), pr)
    files = HfApi(token=hub_token()).list_repo_files(
        settings.RESULTS_DATASET, repo_type="dataset", revision=head
    )
    operations = folder_operations(snapshot, files)
    typer.echo(
        commit_to_hub(operations, "Rewrite the folder cards and delete retired files", parent=head, pr=pr)
    )


@app.command("root-files", help="Write the root CITATION.cff and STAC Collection into a download")
def _root_files(
    snapshot: Snapshot, version: Annotated[str, typer.Option(help="The dataset version, as v2.2")]
) -> None:
    folders = [
        *snapshot.glob(f"*/sentences/*/*/{LLM_PREDICTIONS}"),
        *snapshot.glob(f"*/photos/*/{LLM_PREDICTIONS}"),
    ]
    points = pl.concat([pl.scan_parquet(path).select("lat", "lon") for path in folders])
    for path in root_files.write(snapshot, points, version):
        say(str(path))


@app.command(
    "retag", help="Tag every table of a method other than the language model again, one pull request"
)
def _retag(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:  # pragma: no cover
    # One download of those tables and the summaries, then one commit of the tables tagged again.
    api = HfApi(token=hub_token())
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=pr).sha
    tables = method_tables(api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head))
    hub.snapshot(settings.RESULTS_DATASET, [*tables, f"*/{SUMMARY}"], revision=head, local_dir=snapshot)
    uploads = [CommitOperationAdd(path, str(snapshot / path)) for path in tables]
    say(
        commit_to_hub(
            uploads,
            "Name the model that answers each table: the embedding model for nearest neighbours",
            parent=head,
            pr=pr,
        )
    )


# The published files of a pool that its held-out scores are read from.
HELD_OUT_INPUTS = (SUMMARY, LLM_PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}")


@app.command(
    "held-out", help="Score the language model on the nearest neighbours' test texts, one pull request"
)
def _held_out(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:  # pragma: no cover
    # One download of both methods' answers, then one commit of a table per pool.
    patterns = [f"*/{path}" for path in HELD_OUT_INPUTS]
    head = snapshot_head(snapshot, patterns, pr)
    legends = load_legends(snapshot)
    written: list[Path] = []
    for name in ROOT_POOLS:
        folder = snapshot / name
        model, knn = read_answers(folder / LLM_PREDICTIONS, folder / KNN_DIR / PREDICTIONS)
        if knn is not None:
            legend = legends[published_record(folder).task]
            written.append(write_held_out(folder, held_out_scores(model, knn, legend)))
    say(
        commit_to_hub(
            uploads_of(written, snapshot),
            "Score the language model on the nearest neighbours' test texts alone",
            parent=head,
            pr=pr,
        )
    )


# The labellers whose sentence pools come in pairs.
LABELLERS = ("lfm25", "gemma4")


@app.command(
    "balanced",
    help="Score each pair of sentence pools on the cells both hold, at one class mix, one pull request",
)
def _balanced(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:  # pragma: no cover
    # One download of the sentence answers, then one commit of a table per pool.
    patterns = [f"*/sentences/*/*/{path}" for path in (SUMMARY, LLM_PREDICTIONS)]
    head = snapshot_head(snapshot, patterns, pr)
    legends = load_legends(snapshot)
    written = [
        path
        for task, labeller, pair in product(legends, LABELLERS, PAIRS)
        for path in _write_balanced_pair(snapshot / task / "sentences", pair, labeller, legends[task])
    ]
    say(
        commit_to_hub(
            uploads_of(written, snapshot),
            "Score each pair of sentence pools on the cells both hold, at one class mix",
            parent=head,
            pr=pr,
        )
    )


def _write_balanced_pair(
    sentences: Path, pair: tuple[str, str], labeller: str, legend: Legend
) -> list[Path]:  # pragma: no cover
    """Score the pools ``pair`` under ``sentences`` on the cells both hold, at one mix; write each."""
    folders = [sentences / kind / labeller for kind in pair]
    columns = ["cell", "gold_identifiers", "predicted"]
    first, second = (pl.read_parquet(folder / LLM_PREDICTIONS, columns=columns) for folder in folders)
    scores = balanced_scores(first, second, legend)
    return [write_balanced(folder, table) for folder, table in zip(folders, scores, strict=True)]
