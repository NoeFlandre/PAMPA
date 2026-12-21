"""Score the collected results, write the card and publish everything in one commit.

The language model's answers go to ``llm/`` (``layout``), with the maps, the per-source and
gold tables and the README; each experiment folder given (``knn/``, ``knn_places/``) is
uploaded under its name. The maps of a folder
can also be redrawn alone from its published files.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from importlib.resources import files
from typing import TYPE_CHECKING, cast

import polars as pl
from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from pampa_common.skeleton import changes, missing_legends

from pampa_assessment import contracts, settings
from pampa_assessment.card import render, render_photo_card, render_worldcover_card
from pampa_assessment.layout import (
    KNN_DIR,
    KNN_MAP,
    LLM_DIR,
    LLM_LANGUAGES,
    LLM_METRICS,
    LLM_PREDICTIONS,
    MAP,
    POLYGON_MAP,
    SUMMARY,
)
from pampa_assessment.scoring import (
    PREFIXES,
    Summary,
    language_scores,
    most_frequent_gold,
    score_prefixes,
    summarize,
    top_languages,
)
from pampa_assessment.workqueue import item_index
from pampa_assessment.worldmap import draw, draw_polygons, draw_split

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from huggingface_hub import CommitOperation
    from shapely.geometry.base import BaseGeometry

    from pampa_assessment.card import KnnResults, PlaceResults
    from pampa_assessment.legend import Legend

EXTRAS = (LLM_PREDICTIONS, LLM_METRICS, LLM_LANGUAGES, "README.md", SUMMARY, MAP)
# The hand-drawn eval at the top of the root card: drawn by common/tools/hero, shipped in
# the package, and committed with the card at the same path.
HERO = "assets/pipeline.png"
KEPT_AT_ROOT = ("README.md", ".gitattributes", "CITATION.cff", HERO)
# The root card's frozen structure (headings in order, table columns), shipped in the
# package. Only generated numbers change between releases: a change of structure
# rewrites this file in the same pull request (`python -m pampa_common.skeleton write`).
SKELETON = "assets/card.skeleton"
EUNIS_FOLDER = "eunis/"
WORLDCOVER_FOLDER = "worldcover/"
ASSETS_FOLDER = "assets/"  # every figure of the root card, one subfolder per section
RESULT_FIGURES = f"{ASSETS_FOLDER}results/"  # the root card's result charts
STAC_FOLDER = "stac/"  # the dataset's STAC collection
# What the dataset keeps besides the root files; anything else is an earlier layout.
RESULTS_FOLDER = "results/"  # every pool's headline scores in one table (`results`)
RESULTS = f"{RESULTS_FOLDER}metrics.parquet"
TOP_FOLDERS = (
    EUNIS_FOLDER,
    WORLDCOVER_FOLDER,
    RESULTS_FOLDER,
    STAC_FOLDER,
    RESULT_FIGURES,
)


def result_files(results: Path) -> list[Path]:
    """Return the item result files, in item order."""
    files = [path for path in results.iterdir() if item_index(path.name) is not None]
    return sorted(files, key=lambda path: path.name)


@dataclass(frozen=True)
class CardInputs:
    """What the card needs besides the results: legend, pool size, KNN."""

    legend: Legend
    pool: int
    landuse: str
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND
    unit: str = "sentence"
    captioner: str = ""
    source_revision: str = ""
    task: str = "eunis"
    shapes: Sequence[BaseGeometry] = ()
    sentences: str = "original"
    # Columns joined to the answers by ``id``: the translated runs' ``source_text``
    # and ``language``.
    sources: pl.DataFrame | None = None


def _card(
    metrics: pl.DataFrame,
    summary: Summary,
    inputs: CardInputs,
    languages: pl.DataFrame | None = None,
) -> str:
    if inputs.unit == "photo":
        return render_photo_card(
            metrics,
            summary,
            inputs.pool,
            inputs.captioner,
            inputs.source_revision,
            task=inputs.task,
            knn=inputs.knn,
        )
    if inputs.task == "worldcover":
        return render_worldcover_card(
            metrics,
            summary,
            inputs.pool,
            inputs.labelling_round,
            inputs.landuse,
            sentences=inputs.sentences,
            source_revision=inputs.source_revision or settings.SOURCE_DATASET_REVISION,
            languages=languages,
            knn=inputs.knn,
            places=inputs.places,
        )
    return render(
        metrics,
        summary,
        inputs.legend,
        inputs.pool,
        knn=inputs.knn,
        places=inputs.places,
        landuse=inputs.landuse,
        labelling_round=inputs.labelling_round,
        sentences=inputs.sentences,
        source_revision=inputs.source_revision or settings.SOURCE_DATASET_REVISION,
        languages=languages,
    )


def answers_revision(rows: pl.DataFrame) -> str:
    """Return the one source revision the answers were read at, or nothing."""
    revisions = rows["source_revision"].unique() if "source_revision" in rows else []
    revision = revisions[0] if len(revisions) == 1 else ""
    return cast("str", revision)  # pragma: no mutate (types only)


def by_language(rows: pl.DataFrame, legend: Legend) -> pl.DataFrame | None:
    """Score the answers per source language, or ``None`` for English sentences."""
    if "language" not in rows.columns:
        return None
    baseline, _ = most_frequent_gold(rows)
    return language_scores(rows, legend, top_languages(rows), baseline)


def finalize(
    results: Path,
    out: Path,
    inputs: CardInputs,
    prefixes: tuple[int, ...] = PREFIXES,
) -> pl.DataFrame:
    """Write the metrics, maps, README and summary to ``out``; return the metrics."""
    rows = pl.read_parquet(result_files(results)).sort("position")
    inputs = replace(inputs, source_revision=inputs.source_revision or answers_revision(rows))
    if inputs.sources is not None:
        rows = rows.join(inputs.sources, on="id", how="left", maintain_order="left")
    metrics = score_prefixes(rows, inputs.legend, prefixes)
    languages = by_language(rows, inputs.legend)
    summary = summarize(rows)
    (out / LLM_DIR).mkdir(parents=True, exist_ok=True)
    rows.write_parquet(out / LLM_PREDICTIONS)
    metrics.write_parquet(out / LLM_METRICS)
    if languages is not None:
        languages.write_parquet(out / LLM_LANGUAGES)
    regions = inputs.knn.regions if inputs.knn else None
    draw_maps(rows, out, Maps(inputs.unit, regions, inputs.shapes))
    card = _card(metrics, summary, inputs, languages)
    (out / "README.md").write_text(card, encoding="utf-8")
    record = {
        "landuse": inputs.landuse,
        "labelling_round": inputs.labelling_round,
        "unit": inputs.unit,
        "captioner": inputs.captioner,
        "source_revision": inputs.source_revision,
        "task": inputs.task,
        "sentences": inputs.sentences,
        "model": settings.MODEL_ID,
        "model_revision": settings.MODEL_REVISION,
        "pool": inputs.pool,
        "summary": asdict(summary),
    }
    (out / SUMMARY).write_text(json.dumps(record, indent=1), encoding="utf-8")
    return metrics


@dataclass(frozen=True)
class Maps:
    """What a folder's maps need besides its rows: unit, regions, places."""

    unit: str = "sentence"
    regions: pl.DataFrame | None = None
    shapes: Sequence[BaseGeometry] = ()


def draw_maps(rows: pl.DataFrame, out: Path, maps: Maps) -> list[Path]:
    """Draw a folder's maps into ``out``: units, then places and KNN split if any."""
    drawn = [draw(rows, out / MAP, maps.unit)]
    if maps.shapes:
        drawn.append(draw_polygons(maps.shapes, out / POLYGON_MAP))
    if maps.regions is not None:
        test = pl.col("test")
        drawn.append(
            draw_split(
                maps.regions.filter(~test)["parent"].to_list(),
                maps.regions.filter(test)["parent"].to_list(),
                out / KNN_MAP,
            )
        )
    return drawn


PLACES = "*/sentences/*/*"  # the folders with a places (polygons) map of their sample


def sample_places(snapshot: Path, pattern: str = PLACES) -> dict[str, tuple[pl.Series, str]]:
    """The polygons each places map needs, by folder path: its sample's polygon ids and their corpus revision.

    Both come from the folder's published ``llm/predictions.parquet``: one row per sampled unit.
    """
    places: dict[str, tuple[pl.Series, str]] = {}
    for predictions in sorted(snapshot.glob(f"{pattern}/{LLM_PREDICTIONS}")):
        rows = pl.read_parquet(predictions, columns=["polygon_id", "source_revision"])
        folder = predictions.parent.parent.relative_to(snapshot).as_posix()
        places[folder] = (rows["polygon_id"].unique().sort(), rows["source_revision"][0])
    return places


def redraw_operations(
    snapshot: Path,
    shapes: Mapping[str, Sequence[BaseGeometry]],
) -> list[CommitOperationAdd]:
    """Redraw the maps of every folder of a dataset snapshot; return their commit.

    Each folder's maps come from its published files: ``llm/predictions.parquet``,
    ``summary.json`` and ``knn/regions.parquet``. The places map needs the
    folder's polygons, given in ``shapes`` by folder path. A baseline folder
    (``location/``, ``location_places/``) has no ``llm/predictions.parquet`` and no maps.
    """
    uploads: list[CommitOperationAdd] = []
    for summary in sorted(snapshot.glob(f"**/{SUMMARY}")):
        folder = summary.parent
        if not (folder / LLM_PREDICTIONS).exists():  # a baseline (location/, location_places/): no maps
            continue
        regions = folder / KNN_DIR / "regions.parquet"
        maps = Maps(
            json.loads(summary.read_text(encoding="utf-8")).get("unit", "sentence"),
            pl.read_parquet(regions) if regions.exists() else None,
            shapes.get(folder.relative_to(snapshot).as_posix(), ()),
        )
        rows = pl.read_parquet(folder / LLM_PREDICTIONS, columns=["cell", "lon", "lat"])
        uploads += [
            CommitOperationAdd(path.relative_to(snapshot).as_posix(), str(path))
            for path in draw_maps(rows, folder, maps)
        ]
    return uploads


def variant_prefix(landuse: str, labelling_round: str = settings.DEFAULT_ROUND) -> str:
    """Return the folder of one EUNIS pool: eunis/sentences/<yes|no>/<model>/."""
    model = settings.ROUND_FOLDERS.get(labelling_round, labelling_round)
    return f"{EUNIS_FOLDER}sentences/{landuse}/{model}/"


def worldcover_folder(landuse: str, labelling_round: str) -> str:
    """Return the folder of a WorldCover run: worldcover/sentences/<yes|no>/<model>."""
    model = settings.ROUND_FOLDERS[labelling_round]
    return f"{WORLDCOVER_FOLDER}sentences/{landuse}/{model}"


def photo_folder(captioner: str, task: str) -> str:
    """Return a photo run's folder: eunis/photos/<captioner>, or the WorldCover one."""
    top = WORLDCOVER_FOLDER if task == "worldcover" else EUNIS_FOLDER
    return f"{top}photos/{captioner}"


def sentences_folder(task: str, sentences: str, labelling_round: str) -> str:
    """Return the folder of a yes pool's run on other sentences than the English.

    ``sentences`` is ``translated`` or ``matched`` (``card.SENTENCES``), for example
    ``eunis/sentences/translated/lfm25`` or ``worldcover/sentences/matched/gemma4``.
    """
    model = settings.ROUND_FOLDERS[labelling_round]
    top = WORLDCOVER_FOLDER if task == "worldcover" else EUNIS_FOLDER
    return f"{top}sentences/{sentences}/{model}"


def operations(out: Path, folders: Sequence[Path] = (), prefix: str = "") -> list[CommitOperationAdd]:
    """Return the commit: predictions, metrics, card, the maps made, and each folder.

    Every path is placed under ``prefix``, the folder of one pool. Results that break their data contracts
    raise ``contracts.ContractError``, so no commit is made of them.
    """
    contracts.enforce([out, *folders])
    uploads = _made(out, prefix)
    for folder in folders:
        uploads += [
            CommitOperationAdd(f"{prefix}{folder.name}/{path.name}", str(path))
            for path in sorted(folder.glob("*.parquet"))
        ]
    return uploads


def legacy_deletions(paths: Iterable[str]) -> list[CommitOperationDelete]:
    """Return deletions of superseded root files and of retired folders."""
    legacy = [path for path in sorted(paths) if _is_legacy(path)]
    return [CommitOperationDelete(path) for path in legacy]


def _is_legacy(path: str) -> bool:
    """Return True for a file outside the layout: an earlier folder, or a stale file."""
    if path in KEPT_AT_ROOT:
        return False
    return not path.startswith(TOP_FOLDERS)


def comparison_operations(readme: str) -> list[CommitOperationAdd]:
    """Return the root README, the comparison card, and the image at its top."""
    return [
        CommitOperationAdd("README.md", readme.encode("utf-8")),
        CommitOperationAdd(HERO, files(__package__).joinpath(HERO).read_bytes()),
    ]


class CardStructureError(ValueError):
    """A root card whose structure differs from the frozen :data:`SKELETON`, or that lacks a legend."""


def locked(commit_operations: Sequence[CommitOperation]) -> Sequence[CommitOperation]:
    """Return ``commit_operations``, refused if the root card they upload breaks the card's rules.

    The card keeps the structure of :data:`SKELETON`, and every table and figure has an intro
    before it and a ``*Table: …*`` or ``*Figure: …*`` caption after it.

    Raises:
        CardStructureError: with the headings and table rows added (+) or dropped (-), and the
            first line of each table or figure without a legend.
    """
    if found := [problem for card in _root_cards(commit_operations) for problem in _broken_rules(card)]:
        raise CardStructureError("\n".join(found))
    return commit_operations


def _root_cards(commit_operations: Sequence[CommitOperation]) -> list[str]:
    """Return the text of the root card each operation uploads: none, or one."""
    return [
        cast("bytes", operation.path_or_fileobj).decode("utf-8")
        for operation in commit_operations
        if isinstance(operation, CommitOperationAdd) and operation.path_in_repo == "README.md"
    ]


def _broken_rules(card: str) -> list[str]:
    """Return how ``card`` leaves :data:`SKELETON`, then each table or figure without a legend."""
    snapshot = files(__package__).joinpath(SKELETON).read_text(encoding="utf-8")
    return changes(card, snapshot) + [f"no legend: {line}" for line in missing_legends(card)]


def _made(out: Path, prefix: str) -> list[CommitOperationAdd]:
    made = (*EXTRAS, KNN_MAP, POLYGON_MAP)
    names = [name for name in made if (out / name).exists()]
    return [CommitOperationAdd(f"{prefix}{name}", str(out / name)) for name in names]
