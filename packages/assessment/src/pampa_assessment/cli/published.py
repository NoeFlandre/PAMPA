"""Commands that rework the published pools from one download, then commit once."""

from __future__ import annotations

import json
import tempfile
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from pampa_common.log import counted, say

from pampa_assessment import settings
from pampa_assessment.cli.options import PullRequest, Snapshot, choice
from pampa_assessment.layout import (
    GEO_PLACES_DIR,
    KNN_DIR,
    LLM_PREDICTIONS,
    PLACES_DIR,
    PREDICTIONS,
    ROOT_POOLS,
    SUMMARY,
)

if TYPE_CHECKING:
    import polars as pl

    from pampa_assessment.legend import Legend

app = typer.Typer()


@app.command("crosscheck", help="Check that a release's tables agree with each other and with its card")
def _crosscheck(
    folder: Annotated[Path, typer.Option(help="Where to download the release, or where it already is")],
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset")] = "main",
) -> None:
    from pampa_common.crosscheck import crosscheck
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import load_legends
    from pampa_assessment.publish.crosscheck import checks

    with tempfile.TemporaryDirectory() as scratch:
        legends = load_legends(Path(scratch))
    crosscheck(
        folder,
        checks(legends),
        lambda patterns: Hub().snapshot(settings.RESULTS_DATASET, patterns, revision=revision, dest=folder),
        embeddings=False,
    )


@app.command("rebuild-check", help="Make some pools again from the maps and the sample, and compare them")
def _rebuild_check(
    pool: Annotated[
        list[str], choice(ROOT_POOLS, "--pool", help_text="A pool to make again. Repeat it for more")
    ],
    region: Annotated[str, typer.Option(help="The region whose true classes are read on the maps again")],
    work: Annotated[Path, typer.Option(help="The folder of the downloads. The maps in it are used again")],
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset")] = "main",
) -> None:
    from pampa_assessment.cli.hub_io import load_legends
    from pampa_assessment.publish import rebuild_check

    work.mkdir(parents=True, exist_ok=True)
    if rebuild_check.check(revision, work, load_legends(work), pools=pool, region=region):
        raise typer.Exit(1)


@app.command("redraw-maps", help="Redraw every published map, in one pull request")
def _redraw_maps(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import commit_to_hub, polygon_shapes
    from pampa_assessment.publish.pools import redraw_operations, sample_places

    # One download of the files the maps need, then one pull request of every map, for the owner to merge.
    Hub().snapshot(
        settings.RESULTS_DATASET,
        [f"*/{LLM_PREDICTIONS}", f"*/{SUMMARY}", f"*/{KNN_DIR}/regions.parquet"],
        revision=pr,
        dest=snapshot,
    )
    import shapely

    polygons = {
        folder: list(
            shapely.from_wkb(
                polygon_shapes(wanted, settings.POLYGONS_REVISION, complete=True)["geometry"].to_list()
            )
        )
        for folder, wanted in sample_places(snapshot).items()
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
) -> None:
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import commit_to_hub
    from pampa_assessment.publish.root_card import SMALL_FILES, refresh_operations

    # Refused if the dataset moved since its small files were read.
    head = Hub().revision(settings.RESULTS_DATASET, pr)
    root = Hub().snapshot(settings.RESULTS_DATASET, SMALL_FILES, revision=head)
    files = Hub().list_repo_files(settings.RESULTS_DATASET, revision=head)
    message = "Refresh the figures, the results table and the folder cards from the published pools"
    typer.echo(commit_to_hub(refresh_operations(root, files), message, parent=head, pr=pr))


@app.command(
    "folder-cards",
    help="Rewrite every pool folder's short card and delete retired files, as one Hub pull request",
)
def _folder_cards(snapshot: Snapshot, pr: PullRequest = None) -> None:
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import commit_to_hub, snapshot_head
    from pampa_assessment.publish.root_card import SMALL_FILES, folder_operations

    # One download of the small files at the head, one pull request that leaves the root card as it is.
    head = snapshot_head(snapshot, list(SMALL_FILES), pr)
    files = Hub().list_repo_files(settings.RESULTS_DATASET, revision=head)
    operations = folder_operations(snapshot, files)
    typer.echo(
        commit_to_hub(operations, "Rewrite the folder cards and delete retired files", parent=head, pr=pr)
    )


@app.command("root-files", help="Write the root CITATION.cff and STAC Collection into a download")
def _root_files(
    snapshot: Snapshot, version: Annotated[str, typer.Option(help="The dataset version, as v2.2")]
) -> None:
    import polars as pl

    from pampa_assessment.publish import root_files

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
) -> None:
    from pampa_common.hub import CommitOperationAdd, Hub

    from pampa_assessment.cli.hub_io import commit_to_hub
    from pampa_assessment.publish.configs import method_tables

    # One download of those tables and the summaries, then one commit of the tables tagged again.
    head = Hub().revision(settings.RESULTS_DATASET, pr)
    tables = method_tables(Hub().list_repo_files(settings.RESULTS_DATASET, revision=head))
    Hub().snapshot(settings.RESULTS_DATASET, [*tables, f"*/{SUMMARY}"], revision=head, dest=snapshot)
    uploads = [CommitOperationAdd(path, str(snapshot / path)) for path in tables]
    say(
        commit_to_hub(
            uploads,
            "Name the model that answers each table: the embedding model for nearest neighbours",
            parent=head,
            pr=pr,
        )
    )


KNN_PREDICTIONS = f"{KNN_DIR}/{PREDICTIONS}"
# The published files of a pool that its held-out scores are read from.
HELD_OUT_INPUTS = (SUMMARY, LLM_PREDICTIONS, KNN_PREDICTIONS)


@app.command(
    "held-out", help="Score the language model on the nearest neighbours' test texts, one pull request"
)
def _held_out(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:
    from pampa_assessment.cli.files import published_record
    from pampa_assessment.cli.hub_io import commit_to_hub, load_legends, snapshot_head, uploads_of
    from pampa_assessment.score.held_out import held_out_scores, read_answers, write_held_out

    # One download of both methods' answers, then one commit of a table per pool.
    patterns = [f"*/{path}" for path in HELD_OUT_INPUTS]
    head = snapshot_head(snapshot, patterns, pr)
    legends = load_legends(snapshot)
    written: list[Path] = []
    for name in counted(ROOT_POOLS, "pools scored"):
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


@app.command(
    "polygon-ids",
    help="Name the polygons of every pool of sentences by their ids in the Corpus of today, one pull request",
)
def _polygon_ids(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:
    import polars as pl

    from pampa_assessment.cli.hub_io import commit_as_is, polygons_of, snapshot_head, uploads_of

    # One download of the answers, one read of the Corpus, then one commit where only the ids change.
    head = snapshot_head(snapshot, [f"*/sentences/*/*/{path}" for path in POLYGON_TABLES], pr)
    answers = pl.concat(
        pl.read_parquet(snapshot / pool / LLM_PREDICTIONS, columns=["id", "polygon_id"])
        for pool in SENTENCE_POOLS
    ).unique()
    found = polygons_of(answers, settings.POLYGONS_REVISION)
    written = [path for pool in SENTENCE_POOLS for path in _write_polygon_ids(snapshot / pool, found)]
    message = "Name each polygon by its OpenStreetMap id, as the Corpus does"
    say(commit_as_is(uploads_of(written, snapshot), message, head, pr=pr))


SENTENCE_POOLS = tuple(pool for pool in ROOT_POOLS if "/sentences/" in pool)
# The published tables that name polygons: of the texts, then of the places.
PLACE_TABLES = (f"{PLACES_DIR}/{PREDICTIONS}", f"{GEO_PLACES_DIR}/{PREDICTIONS}")
POLYGON_TABLES = (LLM_PREDICTIONS, *PLACE_TABLES)


def _write_polygon_ids(folder: Path, found: pl.DataFrame) -> list[Path]:
    """Write the ids ``found`` in the tables of a pool that name polygons; return the tables that changed."""
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.publish.polygon_ids import name_places, name_sentences

    old = {path: pl.read_parquet(folder / path) for path in POLYGON_TABLES}
    of_pool = found.join(old[LLM_PREDICTIONS], on=["id", "polygon_id"], how="semi")
    new = {path: name_places(old[path], of_pool) for path in PLACE_TABLES}
    new[LLM_PREDICTIONS] = name_sentences(old[LLM_PREDICTIONS], of_pool)
    return [
        parquet.save(folder / path, table, facts=parquet.footer(folder / path))
        for path, table in new.items()
        if not table.equals(old[path])
    ]


@app.command("captioners", help="Compare the two captioners on the same test photos, one pull request")
def _captioners(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import commit_to_hub, load_legends, snapshot_head, uploads_of
    from pampa_assessment.publish.captioners import INPUTS, captioner_scores
    from pampa_assessment.publish.pools import CAPTIONER_SCORES

    # One download of the answers to the captions, then one commit of the table.
    head = snapshot_head(snapshot, list(INPUTS), pr)
    table = snapshot / CAPTIONER_SCORES
    table.parent.mkdir(parents=True, exist_ok=True)
    parquet.save(table, captioner_scores(snapshot, load_legends(snapshot)))
    say(
        commit_to_hub(
            uploads_of([table], snapshot),
            "Compare the two captioners on the same test photos",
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
) -> None:
    from pampa_assessment.cli.hub_io import commit_to_hub, load_legends, snapshot_head, uploads_of
    from pampa_assessment.score.balanced import PAIRS

    # One download of the sentence answers, then one commit of a table per pool.
    patterns = [f"*/sentences/*/*/{path}" for path in (SUMMARY, LLM_PREDICTIONS)]
    head = snapshot_head(snapshot, patterns, pr)
    legends = load_legends(snapshot)
    written = [
        path
        for task, labeller, pair in counted(list(product(legends, LABELLERS, PAIRS)), "pairs of pools scored")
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


def _write_balanced_pair(sentences: Path, pair: tuple[str, str], labeller: str, legend: Legend) -> list[Path]:
    """Score the pools ``pair`` under ``sentences`` on the cells both hold, at one mix; write each."""
    import polars as pl

    from pampa_assessment.score.balanced import balanced_scores, write_balanced

    folders = [sentences / kind / labeller for kind in pair]
    columns = ["cell", "gold_identifiers", "predicted"]
    first, second = (pl.read_parquet(folder / LLM_PREDICTIONS, columns=columns) for folder in folders)
    scores = balanced_scores(first, second, legend)
    return [write_balanced(folder, table) for folder, table in zip(folders, scores, strict=True)]


@app.command(
    "balanced-neighbours",
    help="Print how much the nearest neighbours' micro F1 changes within each pair of sentence pools, on the "
    "test texts of the cells both hold, at one class mix",
)
def _balanced_neighbours(snapshot: Snapshot) -> None:
    import polars as pl

    from pampa_assessment.cli.hub_io import load_legends, snapshot_head
    from pampa_assessment.score.balanced import PAIRS, balanced_gap

    # The neighbours' answers do not say the cell of a text: the model's do.
    snapshot_head(snapshot, [f"*/sentences/*/*/{path}" for path in (LLM_PREDICTIONS, KNN_PREDICTIONS)])
    legends = load_legends(snapshot)
    rows = [
        {"task": task, "labeller": labeller, "reference": pair[0], "group": pair[1]}
        | balanced_gap(
            *(_neighbours_answers(snapshot / task / "sentences" / kind / labeller) for kind in pair),
            legends[task],
        )
        for task, labeller, pair in counted(list(product(legends, LABELLERS, PAIRS)), "pairs of pools scored")
    ]
    for row in pl.DataFrame(rows).with_columns(pl.selectors.float().round(4)).iter_rows(named=True):
        typer.echo(json.dumps(row))


def _neighbours_answers(folder: Path) -> pl.DataFrame:
    """Return what the neighbours of a pool answer at the card's k, with the cell of each text."""
    import polars as pl

    from pampa_assessment.neighbours.knn import CARD_K

    answers = pl.read_parquet(folder / KNN_PREDICTIONS).filter(pl.col("k") == CARD_K)
    cells = pl.read_parquet(folder / LLM_PREDICTIONS, columns=["id", "cell"])
    return answers.join(cells, on="id", validate="1:1", maintain_order="left")


@app.command("sources", help="Score the land-use sentences per source, one pull request")
def _sources(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import (
        commit_to_hub,
        load_legends,
        snapshot_head,
        text_sources,
        uploads_of,
    )
    from pampa_assessment.publish import sources

    # One download of the answers, one lookup per version of the Corpus, then one commit of two tables.
    pools = sources.source_pools()
    head = snapshot_head(snapshot, [f"{pool}/{path}" for pool in pools for path in sources.INPUTS], pr)
    texts = pl.concat(
        pl.read_parquet(snapshot / pool / LLM_PREDICTIONS, columns=["id", "source_revision"])
        for pool in pools
    ).unique()
    found = pl.concat(
        text_sources(group["id"], revision)
        for (revision,), group in texts.sort("source_revision", "id").group_by(
            "source_revision", maintain_order=True
        )
    )
    written = [snapshot / sources.TEXT_SOURCES, snapshot / sources.SOURCE_SCORES]
    written[0].parent.mkdir(parents=True, exist_ok=True)
    parquet.save(written[0], found.unique().sort("id"))
    parquet.save(written[1], sources.scores_per_source(snapshot, pools, load_legends(snapshot)))
    say(
        commit_to_hub(
            uploads_of(written, snapshot),
            "Score the land-use sentences per source, as sampled and at one class mix",
            parent=head,
            pr=pr,
        )
    )
