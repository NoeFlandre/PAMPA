"""Nearest neighbours: vectors, polygons, the search per text and per place, the location baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from pampa_common.files import save_text
from pampa_common.log import say

from pampa_assessment import settings
from pampa_assessment.cli.options import Folder, Pool, PullRequest, Root, Snapshot, Workers, choice
from pampa_assessment.identifiers import Cell
from pampa_assessment.layout import KNN_DIR, LLM_PREDICTIONS, METRICS, PLACES_DIR, ROOT_POOLS, SUMMARY

if TYPE_CHECKING:
    import polars as pl

    from pampa_assessment.legend import Legend
    from pampa_assessment.neighbours.knn import Nearest, Sets

app = typer.Typer()
# The run's 100,000-text sample: every nearest-neighbour method tests and trains on it alone.
ORDER = "order.parquet"
# The computer that runs the search. The published results come from a GPU, so it is the default.
DEVICES = ("gpu", "cpu")
Device = Annotated[str, choice(DEVICES, help_text="Search on one GPU, or on the processor of any computer")]


def _search(device: str) -> Nearest:
    from pampa_assessment.neighbours.search import CpuNearest, GpuNearest

    return GpuNearest() if device == "gpu" else CpuNearest()


@app.command("knn-vectors", help="Keep the sample's vectors")
def _knn_vectors(
    root: Root,
    limit: Annotated[
        int | None,
        typer.Option(help="Read only the first files of the folder: enough for knn-compare, not for knn"),
    ] = None,
) -> None:
    """Keep the corpus vectors of the sample's texts, from one pass over their folder."""
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import kept_rows, source_files
    from pampa_assessment.neighbours.knn import VECTOR_FOLDERS, fill_by_text, text_keys, vectors_by_key
    from pampa_assessment.publish.record import RunRecord

    parquet.reads(root.glob("*.parquet"))
    sample = pl.read_parquet(root / ORDER, columns=["id", "text"])
    sentences = RunRecord.read(root).sentences
    folder, key = VECTOR_FOLDERS.get(sentences, VECTOR_FOLDERS["original"])
    names = source_files(f"{folder}/", settings.EMBEDDINGS_REVISION)[:limit]
    keys = text_keys(sample)
    stored = kept_rows(names, settings.EMBEDDINGS_REVISION, key, keys["key"].unique())
    vectors = vectors_by_key(keys, stored.rename({key: "key"}))
    parquet.save(root / "vectors.parquet", fill_by_text(sample, vectors))


@app.command("sample-shapes", help="Keep the polygons of the sample, for its map (CPU)")
def _sample_shapes(root: Root) -> None:
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.cli.files import SHAPES_FILE
    from pampa_assessment.cli.hub_io import polygon_shapes

    parquet.reads(root.glob("*.parquet"))
    wanted = pl.read_parquet(root / ORDER)["polygon_id"].unique()
    shapes = polygon_shapes(wanted, settings.SOURCE_DATASET_REVISION)
    parquet.save(root / SHAPES_FILE, shapes)
    say(f"shapes {shapes.height:,} of {wanted.len():,} polygons")


@app.command("knn-embed", help="Embed the sample sentences with no stored vector (GPU)")
def _knn_embed(
    root: Root,
    model_dir: Folder,
    # Photo captions are embedded up to 4,096 tokens, as in the photo dataset.
    max_tokens: Workers = 512,
) -> None:
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.neighbours.embedding import (
        VllmEncoder,
        embed_missing,
    )

    parquet.reads(root.glob("*.parquet"))
    sample = pl.read_parquet(root / ORDER, columns=["id", "text"])
    stored = root / "vectors.parquet"
    vectors = pl.read_parquet(stored) if stored.exists() else pl.DataFrame(schema={"id": pl.String})
    filled, record = embed_missing(sample, vectors, VllmEncoder(model_dir, max_tokens))
    parquet.save(stored, filled)
    save_text(root / "embedded.json", json.dumps(record, indent=1))
    say(record)


def sample_area(sample: pl.DataFrame) -> frozenset[Cell]:
    """Return the test regions of a sample, drawn with the seed every run shares."""
    from pampa_assessment.neighbours.knn import TEST_SHARE, choose_test_area, with_parent

    return choose_test_area(with_parent(sample)["parent"].to_list(), settings.SEED, TEST_SHARE)


def neighbour_sets(root: Path, legend: Legend, *, located: bool = False) -> Sets:
    """Return the split of the root's sample; ``located``: each text's vector is its place, not its words."""
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.neighbours.knn import build_sets, read_vectors
    from pampa_assessment.neighbours.location import sphere_vectors

    parquet.reads(root.glob("*.parquet"))
    sample = pl.read_parquet(root / ORDER)
    return build_sets(
        sample,
        sphere_vectors(sample) if located else read_vectors(root),
        legend=legend,
        area=sample_area(sample),
        by_text=not located,
    )


def _write(folder: Path, tables: dict[str, pl.DataFrame], summary: dict[str, Any]) -> None:
    from pampa_common import parquet

    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        parquet.save(folder / f"{name}.parquet", table)
    save_text(folder / "summary.json", json.dumps(summary, indent=1))
    typer.echo(f"{summary}\n{tables['metrics']}")


@app.command("knn", help="Run the KNN evaluation on one GPU, or on the processor")
def _knn(root: Root, device: Device = "gpu") -> None:
    import polars as pl

    from pampa_assessment.legend import load_legend
    from pampa_assessment.neighbours.knn import run_knn, score_languages
    from pampa_assessment.score.scoring import top_languages

    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    sets = neighbour_sets(root, legend)
    report = run_knn(sets, legend=legend, nearest=_search(device))
    tables = {
        "predictions": report.predictions,
        "neighbours": report.neighbours,
        "metrics": report.metrics,
        "regions": sets.regions,
    }
    if "language" in sets.test.columns:
        order = pl.read_parquet(root / ORDER, columns=["language"])
        languages = top_languages(order)
        tables["languages"] = score_languages(report.predictions, sets.test, legend, languages)
    _write(root / KNN_DIR, tables, sets.summary)


@app.command("knn-places", help="Run the per-place KNN on one GPU, or on the processor")
def _knn_places(root: Root, device: Device = "gpu") -> None:
    import polars as pl

    from pampa_assessment.legend import load_legend
    from pampa_assessment.neighbours.places import run_places

    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    report = run_places(neighbour_sets(root, legend), legend=legend, nearest=_search(device))
    tables = {"predictions": report.predictions, "metrics": report.metrics}
    _write(root / PLACES_DIR, tables, report.summary)


# What a published answer keeps of the sample's row.
SAMPLE_COLUMNS = (
    *("id", "text", "source_text", "language", "region", "polygon_id"),
    *("cell", "lat", "lon", "gold_codes", "round", "position"),
)


@app.command("knn-root", help="Set up a run root from a published pool, for its nearest neighbours")
def _knn_root(
    root: Root,
    pool: Pool,
    limit: Annotated[int, typer.Option(help="Keep only the first rows of the sample")] = settings.LIMIT,
    broken: Annotated[
        bool, typer.Option("--broken", help="Take the true classes of the last row away: its item crashes")
    ] = False,
) -> None:
    """Rebuild a pool's sample, with its true classes, from the language model's published answers."""
    import polars as pl
    import polars.selectors as cs
    from pampa_common import parquet
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import eunis_legend
    from pampa_assessment.prepare.worldcover import legend_table as worldcover_legend
    from pampa_assessment.publish.record import write_record

    names = [f"{pool}/{name}" for name in (LLM_PREDICTIONS, SUMMARY)]
    answers, summary = (Hub().snapshot(settings.RESULTS_DATASET, names) / name for name in names)
    root.mkdir(parents=True, exist_ok=True)
    sample = pl.scan_parquet(answers).head(limit)  # published in the order of the sample
    if broken:
        sample = sample.with_columns(pl.when(pl.int_range(pl.len()) < pl.len() - 1).then("gold_codes"))
    parquet.save(root / ORDER, sample.select(cs.by_name(SAMPLE_COLUMNS, require_all=False)))
    record = json.loads(summary.read_text(encoding="utf-8"))
    legend = worldcover_legend() if record["task"] == "worldcover" else eunis_legend(root)
    parquet.save(root / "legend.parquet", legend)
    del record["summary"]  # the language model's results
    write_record(root, {**record, "folder": pool})


@app.command("knn-compare", help="Compare the processor's search with a pool's published neighbours")
def _knn_compare(root: Root, pool: Pool) -> None:
    import polars as pl
    from pampa_common.hub import Hub

    from pampa_assessment.neighbours.agreement import neighbour_gaps, score_gaps
    from pampa_assessment.neighbours.knn import read_vectors, split
    from pampa_assessment.neighbours.search import CpuNearest

    names = [f"{pool}/{KNN_DIR}/{name}" for name in ("neighbours.parquet", METRICS)]
    folder = Hub().snapshot(settings.RESULTS_DATASET, names)
    neighbours, metrics = (pl.read_parquet(folder / name) for name in names)
    sample, vectors = pl.read_parquet(root / ORDER), read_vectors(root)
    parts = split(sample, sample_area(sample))
    train, test = (rows.join(vectors, on="id", maintain_order="left") for rows in (parts.train, parts.test))
    typer.echo(json.dumps(neighbour_gaps(train, test, neighbours, CpuNearest()), indent=1))
    ours = root / KNN_DIR / METRICS
    if ours.exists():
        typer.echo(score_gaps(pl.read_parquet(ours), metrics))


@app.command("knn-geo", help="Run and publish the location-only nearest neighbours of one root (CPU)")
def _knn_geo(
    root: Root,
    pool: Pool,
    pr: PullRequest = None,
) -> None:
    import polars as pl
    from pampa_common.hub import CommitOperationAdd

    from pampa_assessment.cli.hub_io import commit_to_hub
    from pampa_assessment.legend import load_legend
    from pampa_assessment.neighbours.location import run_located

    # The pool is named, not read from the root: early roots record folder names of an earlier layout.
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    # Photos are their own places: only sentence pools have a place test.
    written = run_located(
        neighbour_sets(root, legend, located=True), legend, root, places="/sentences/" in pool
    )
    # Each root commits its own folders, so jobs on several roots do not conflict.
    uploads = [
        CommitOperationAdd(f"{pool}/{path.relative_to(root).as_posix()}", str(path)) for path in written
    ]
    say(commit_to_hub(uploads, f"Location-only nearest neighbours of {pool}", pr=pr))


@app.command(
    "location-gap", help="Compare text and location-only neighbours at the card's k, one pull request"
)
def _location_gap(
    snapshot: Snapshot,
    pr: PullRequest = None,
) -> None:
    from pampa_assessment.cli.hub_io import commit_to_hub, load_legends, snapshot_head, uploads_of
    from pampa_assessment.neighbours.knn import CARD_K
    from pampa_assessment.neighbours.location import compare_pools, location_inputs

    # One download of both tests' answers, then one commit of every gap table.
    head = snapshot_head(snapshot, location_inputs(ROOT_POOLS), pr)
    _, written = compare_pools(snapshot, ROOT_POOLS, load_legends(snapshot))
    say(
        commit_to_hub(
            uploads_of(written, snapshot),
            f"Compare text and location-only neighbours at k = {CARD_K}, fixed in advance",
            parent=head,
            pr=pr,
        )
    )
