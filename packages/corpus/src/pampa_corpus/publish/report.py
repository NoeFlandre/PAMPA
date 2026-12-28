"""Compute the card's stats and figures from the published files, then write README.md."""

import json
import shutil
from dataclasses import replace
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import polars as pl
from pampa_common.card import code_reference
from pampa_common.files import save, save_text
from pampa_common.log import stage

from pampa_corpus.build.pipeline import Layout
from pampa_corpus.build.release import CODE_URL
from pampa_corpus.label import agreement, attach
from pampa_corpus.publish import card, citation, geo, stac, stats, themes

# Sentence maps after the full dataset (map.png): file name -> rows drawn.
SENTENCE_MAPS = {
    "map_landuse.png": pl.col("landuse"),
    "map_website.png": pl.col("source") == "website",
    "map_description.png": pl.col("source") == "osm_description",
    "map_wikimedia.png": pl.col("source").is_in(["wikipedia", "wikivoyage"]),
}
HERO = files("pampa_corpus.publish").joinpath("assets/hero.svg")


def partitions(out: Path) -> list[tuple[str, str]]:
    """The ``(source, language)`` folders of the release's data, sorted."""
    return sorted((d.parent.name, d.name) for d in out.glob("data/*/*"))


def cell_counts(points: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each H3 cell holding points, and its count."""
    counts = geo.hex_counts(points)
    return counts["cell"].to_numpy(), counts["n"].to_numpy()


MAP_LABEL = f"Sentences per H3 cell (resolution {geo.CELL_RESOLUTION}). Light grey: land with no sentence."


@stage("maps of the sentences")
def draw_maps(data: pl.LazyFrame, out: Path) -> None:
    """The map of every sentence (map.png), then one map per subset of SENTENCE_MAPS."""
    from pampa_common import worldmap

    maps = out / "assets"
    worldmap.counts_map(*cell_counts(stats.points(data)), maps / "map.png", MAP_LABEL)
    for name, rows in SENTENCE_MAPS.items():
        worldmap.counts_map(*cell_counts(stats.points(data.filter(rows))), maps / name, MAP_LABEL)


VECTOR_COUNTS = "vectors.json"  # in ``work``: the vectors of each folder of the release (``pca.render``)


def vector_counts(work: Path) -> dict[str, int]:
    """How many vectors each folder of the release holds, by its name; empty when nobody counted them."""
    counts = work / VECTOR_COUNTS
    if not counts.is_file():
        return {}
    return {folder: int(rows) for folder, rows in json.loads(counts.read_text(encoding="utf-8")).items()}


def theme_context(work: Path, out: Path) -> tuple[card.Themes, ...]:
    """Maps of each embeddings PCA computed in ``work/themes``, with how many vectors its folder holds."""
    return tuple(
        replace(
            themes.render(work, out / "assets", corpus),
            vectors=vector_counts(work)[corpus.folder],
        )
        for corpus in themes.CORPORA.values()
        if (work / "themes" / corpus.name / "summary.json").is_file()
    )


TRANSLATION_COLUMNS = ["source", "language", "translation", "translation_language", "translation_flags"]


class TranslationSummary(TypedDict):
    """``work/translation.json``: how many texts were translated, by which model, from which score on."""

    distinct: int
    model: str
    revision: str
    threshold: float


def translation_context(out: Path, work: Path) -> card.Translation | None:
    """Stats of the English translations (``work/translation.json`` and the shards), if they were added."""
    summary = work / "translation.json"
    if not summary.is_file():
        return None
    rows = pl.scan_parquet(out / "data" / "*" / "*" / "*.parquet").select(TRANSLATION_COLUMNS)
    meta = cast("TranslationSummary", json.loads(summary.read_text(encoding="utf-8")))
    languages, sentences = stats.redetected_languages(rows)
    return card.Translation(
        kinds=stats.translation_kinds(rows),
        flags=stats.translation_flags(rows),
        distinct=meta["distinct"],
        languages=stats.translation_languages(rows),
        redetected=languages,
        redetected_sentences=sentences,
        model=meta["model"],
        revision=meta["revision"],
        threshold=meta["threshold"],
    )


def _rows(lazy: pl.LazyFrame) -> int:
    return int(lazy.select(pl.len()).collect().item())


def extras_context(out: Path) -> card.Extras | None:
    """Counts of the polygons' EUNIS labels (``polygons/eunis``), if the release has them."""
    folder = out / card.EUNIS_DIR
    if not folder.is_dir():
        return None
    shares = pl.scan_parquet(folder / "*.parquet")
    return card.Extras(labelled=_rows(shares.filter(pl.col("max_eunis_share_code").is_not_null())))


def worldcover_context(out: Path) -> card.WorldCover | None:
    """Counts of the polygons' WorldCover labels (``polygons/worldcover``), if the release has them."""
    folder = out / card.WORLDCOVER_DIR
    if not folder.is_dir():
        return None
    labels = pl.scan_parquet(folder / "*.parquet")
    return card.WorldCover(labelled=_rows(labels.filter(pl.col("max_worldcover_share_code").is_not_null())))


def english_context(work: Path) -> card.English | None:
    """Counts of the English translations' vectors (``embeddings_en``), if the release has them."""
    embedded = vector_counts(work).get("embeddings_en")
    return card.English(embedded=embedded) if embedded else None


@stage("comparison of the labelling rounds")
def labels_context(out: Path) -> agreement.Agreement | None:
    """Both labelling rounds compared, written to ``labels/agreement.json``, if the release has both."""
    rounds = [attach.folder(name) for name in (attach.CURRENT, attach.GEMMA)]
    if not all((out / name / "decisions.parquet").is_file() for name in rounds):
        return None
    labels = agreement.read(out, *rounds)
    save_text(out / agreement.PATH, labels.json())
    return labels


@stage("figures, statistics and card")
def build_card(layout: Layout, repo_id: str) -> Path:
    """Draw the figures, compute the statistics, write the STAC Collection and the card; return its path."""
    from pampa_corpus.publish import figures

    data = attach.corpus(layout.out, layout.work)
    draw_maps(data, layout.out)
    figures.language_bars(
        stats.top_languages(data, card.TOP_LANGUAGES), layout.out / "assets" / "languages.png"
    )
    polygons = pl.scan_parquet(layout.out / "polygons" / "shapes" / "*.parquet")
    labels = labels_context(layout.out)
    texts = stats.with_text(data, polygons)
    areas = stats.polygon_areas(texts)
    figures.area_histogram(
        stats.area_histogram(texts), areas["p50"].item(), layout.out / "assets" / "areas.png"
    )
    context = card.Context(
        repo_id=repo_id,
        by_source=stats.by_source(data),
        continents=stats.by_continent(data),
        partitions=partitions(layout.out),
        polygons=polygons.select(pl.len()).collect().item(),
        areas=areas,
        code_url=code_reference(CODE_URL),
        labels=labels,
        themes=theme_context(layout.work, layout.out),
        translation=translation_context(layout.out, layout.work),
        extras=extras_context(layout.out),
        english=english_context(layout.work),
        worldcover=worldcover_context(layout.out),
    )
    save(layout.out / "assets" / "pipeline.svg", partial(shutil.copyfile, str(HERO)))
    stac.write(data.select("lat", "lon"), layout.out, repo_id)
    citation.write(context, layout.out)
    readme = layout.out / "README.md"
    save_text(readme, card.render(context))
    return readme
