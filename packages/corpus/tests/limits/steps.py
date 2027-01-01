"""The heavy steps of the Corpus on large made-up data, with the memory and the time that each may take.

``make limits`` runs them (``pampa_common.limits``), and so does the Limits workflow every week.
``tests/test_limits.py`` runs them on tiny data, so that a change of the code or of the tables shows at once.

The data have the columns, the types and the proportions of a release: how often a text comes back, how many
texts a place has, how many extracts hold a polygon. The texts and the vectors come from small pools, so that
the files stay small on the disk. In memory they take the same room as the real ones.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import shapely
from pampa_common import countries
from pampa_common.limits import Step
from pampa_common.made_up import N, numbered, rows_in, text, world, write, write_vectors
from pampa_common.text_keys import text_key
from pampa_common.watch import Limit

from pampa_corpus import explorer, facts, geofabrik, pca, rebuild
from pampa_corpus.hub import Revision
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN
from pampa_corpus.publish import themes

FILE_ROWS = 300_000  # a multiple of 10, so that a text and its copy are in one file
DIMS = 1024


def _name(numbers: pl.Expr) -> pl.Expr:
    """32 characters for each number, in no order: an ``id``."""
    halves = [numbers.hash(seed=seed).cast(pl.String).str.zfill(20) for seed in (1, 2)]
    return pl.concat_str(halves).str.slice(4, 32)


# --- A release: its sentences, their labels and their vectors -----------------------------------------------

PARTITIONS = (("website", "eng_Latn"), ("wikipedia", "fra_Latn"), ("website", "deu_Latn"))
PLACE_TEXTS = 180  # relevant texts of a place, far from the next one
PLACE_POLYGONS = 36  # the polygons that share them


def _sentences(numbers: pl.DataFrame, places: int, source: str, language: str) -> pl.DataFrame:
    """Rows of ``data/`` with their decision: six in ten are relevant, one in ten repeats another's text."""
    number = pl.when(N % 10 == 9).then(N - 9).otherwise(N)
    polygon = N.hash(seed=3) % (places * PLACE_POLYGONS)
    place, near = polygon // PLACE_POLYGONS, polygon % PLACE_POLYGONS
    english = language == "eng_Latn"
    return numbers.with_columns(id=_name(N), n=number).select(
        "id",
        text=text(language),
        language=pl.lit(language),
        source=pl.lit(source),
        lat=-55 + place.hash(seed=4) % 125_000 / 1000 + near / 10_000,
        lon=-180 + place.hash(seed=5) % 359_000 / 1000 + near / 10_000,
        name=pl.format("Place {}", polygon),
        osm_tag=pl.lit("landuse=forest"),
        url=pl.format("https://example.org/{}/page-{}", N // 20, N // 20),
        text_en=text("eng_Latn"),
        translation=pl.lit("original" if english else "nllb"),
        translation_flags=pl.lit([], pl.List(pl.String)),
        decision=pl.when(N % 2 == 0).then(pl.lit("yes")).otherwise(pl.lit("no")),
    )


def _write_vectors(texts: pl.Series, path: Path) -> None:
    """A vector for each of ``texts``, in no order of theirs."""
    keys = texts.to_frame("text").select(text_key().alias(KEY_COLUMN[path.parent.name]))
    write_vectors(keys.sort(keys.columns), path, DIMS)


def make_release(folder: Path, size: int) -> None:
    """A release of ``size`` sentences: ``data/``, the current labels, and both folders of vectors."""
    decisions = []
    places = max(1, size // 2 // PLACE_TEXTS)
    for file, numbers in numbered(size, FILE_ROWS):
        name, relevant = f"train-{file:05d}.parquet", []
        for number, (source, language) in enumerate(PARTITIONS):
            part = numbers.filter(N // 10 % len(PARTITIONS) == number)
            rows = _sentences(part, places, source, language)
            labels = dict.fromkeys(attach.COLUMNS.values(), "decision")
            write(rows.with_columns(**labels).drop("decision"), folder / "data" / source / language / name)
            decisions.append(rows.select("id", text_key().alias("text_sha256"), "decision"))
            relevant.append(rows.filter(decision="yes").unique("text"))
        texts = pl.concat(relevant)
        _write_vectors(texts["text"], folder / "embeddings" / name)
        _write_vectors(texts.filter(translation="nllb")["text_en"], folder / "embeddings_en" / name)
    write(pl.concat(decisions), folder / attach.folder(attach.CURRENT) / "decisions.parquet")


def explorer_build(folder: Path) -> int:
    """``explorer-build`` after its download, with a sample as large a part of the release as the real one."""
    rows = rows_in(folder / attach.folder(attach.CURRENT) / "decisions.parquet")
    target = rows * 3 // 80  # 1.5 million of 20 million relevant texts, which are half of the rows here
    factory = explorer.FACTORY if target > explorer.TRAIN else "IDMap,Flat"  # its training needs many vectors
    explorer.build(folder, folder / "out", Revision("0" * 40), target, factory)
    return rows_in(folder / "out" / "sentences.parquet")


def pca_compute(folder: Path) -> int:
    """``pca-compute`` between its downloads and its uploads: both maps."""
    scratch, cells = folder / "scratch", 0
    landuse, translated = pca.sentence_shards(attach.corpus(folder), folder, scratch)
    for name, sentences, vectors, languages in pca.pools(landuse, translated, folder):
        out = themes.compute(sentences, vectors, folder, themes.CORPORA[name], languages=languages)
        cells += rows_in(out / "hexagons.parquet")
    return cells


# --- The rebuild from the extracts --------------------------------------------------------------------------

PAGE_ROWS = 20  # sentences of a web page
EXTRACTS = 40
STEMS = [f"region-{extract:02d}{rebuild.SUFFIX}" for extract in range(EXTRACTS)]


def _outlines(count: int) -> pl.Series:
    """Polygons of 50 corners, about 0.9 kB each, as the real ones on average."""
    angles = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)]) / 1000
    centres = np.random.default_rng(count).uniform((-170, -60), (170, 70), size=(count, 2))
    shapes = shapely.multipolygons(shapely.polygons(centres[:, None] + ring)[:, None])
    return pl.Series("geometry", shapely.to_wkb(shapes), dtype=pl.Binary)


def _polygons(numbers: pl.Series, stem: str) -> pl.DataFrame:
    """The polygons ``numbers`` as ``rebuild.stage`` leaves them for the extract ``stem``."""
    n, place = pl.col("n"), np.random.default_rng(len(numbers))
    return numbers.to_frame("n").select(
        polygon_id=pl.format("way/{}", n),
        name=pl.format("Place {}", n),
        osm_tag=pl.lit("landuse=forest"),
        lat=pl.lit(pl.Series(place.uniform(-60, 70, len(numbers)))),
        lon=pl.lit(pl.Series(place.uniform(-170, 170, len(numbers)))),
        area_m2=n % 10_000 + 1.0,
        geometry=pl.lit(_outlines(len(numbers))),
        source=pl.lit("website"),
        stem=pl.lit(stem),
    )


def _placed(numbers: pl.DataFrame) -> pl.DataFrame:
    """Rows of the release before the rebuild: each page's sentences, at a place that the rebuild replaces."""
    return (
        _sentences(numbers, 1, "website", "eng_Latn")
        .with_columns(
            polygon_ids=pl.lit(["way/1"]),
            region=pl.lit("old"),
            continent=pl.lit("Europe"),
            area_m2=pl.lit(1.0),
            license=pl.lit("other"),
        )
        .drop("decision")
    )


def make_rebuild(folder: Path, size: int) -> None:
    """What the rebuild reads after the extracts: ``size`` website sentences, and the polygons.

    Every page has a polygon. Three polygons in ten are in two extracts.
    """
    pages, polygons = -(-size // PAGE_ROWS), max(EXTRACTS, size * 2 // 7)
    every = pl.int_range(0, polygons, eager=True)
    for extract, stem in enumerate(STEMS):
        again = (every % 10 < 3) & (every // EXTRACTS % EXTRACTS == extract)
        held = every.filter((every % EXTRACTS == extract) | again)
        write(_polygons(held, stem), folder / "work/stage" / f"{stem}.parquet")
        links = (
            held.filter(held < pages)
            .to_frame("n")
            .select(
                doc_key=pl.format("https://example.org/{}/page-{}", N, N), polygon_id=pl.format("way/{}", N)
            )
        )
        write(links, folder / "work/links" / f"{stem}.parquet")
        items = pl.DataFrame(schema={"polygon_id": pl.String, "wikidata": pl.String})
        write(items, folder / "work/items" / f"{stem}.parquet")
    for file, numbers in numbered(size, FILE_ROWS):
        write(_placed(numbers), folder / "release/data/website/eng_Latn" / f"train-{file:05d}.parquet")
    published = (
        _polygons(every.head(1000), "old")
        .drop("source", "stem")
        .with_columns(
            osm_type=pl.lit("way"),
            osm_id=pl.int_range(1000),
            region=pl.lit("old"),
            continent=pl.lit("Europe"),
        )
    )
    write(published, folder / "release/polygons/shapes/train-00000.parquet")
    string, number = pl.String, pl.Int64
    documents = {"document_id": string, "language": string, "project": string, "revision_id": number}
    tags = {
        "description_identity": string,
        "osm_type": string,
        "osm_id": number,
        "sentences": pl.List(string),
    }
    empty = {
        "wikipedia/documents": documents,
        "wikivoyage/documents": documents,
        "osm/wiki_links": {"polygon_id": string, "document_id": string, "osm_type": string, "osm_id": number},
        "osm/descriptions": tags,
        "wikidata/facts": dict.fromkeys(facts.READ, string) | {"numeric_value": pl.Float64},
    }
    for table, schema in empty.items():
        write(pl.DataFrame(schema=schema), folder / "texts/texts" / table / "train-00000.parquet")


def rebuild_all(folder: Path) -> int:
    """``rebuild`` once the extracts are staged, and before its upload."""
    with patch.object(countries, "natural_earth", world):  # the real borders are a download
        report = rebuild.build(0, folder / "work", folder / "texts", folder / "release")
    if report["problems"]:
        raise ValueError(report["problems"])
    return sum(row["rows"] for row in report["rows"])


# --- The map of the raw extracts ----------------------------------------------------------------------------


def make_cells(folder: Path, size: int) -> None:
    """The cells of ``size`` polygons in ``EXTRACTS`` files. One polygon in four is in two of them."""
    cells = pl.Series(geofabrik.geo.h3_cells(*np.random.default_rng(0).uniform(-60, 60, (2, 200_000)), 5))
    for extract, stem in enumerate(STEMS):
        own = pl.int_range(extract, size, EXTRACTS, eager=True)
        shared = own.filter(own % (4 * EXTRACTS) < EXTRACTS)
        numbers = pl.concat([own, (shared + 1) % size]).to_frame("n")
        rows = numbers.select(
            osm_type=pl.lit("way", geofabrik.OSM_TYPE),
            osm_id=N,
            cell=pl.lit(cells).gather(N.hash(seed=6) % len(cells)),
        )
        write(rows, folder / f"{stem}.parquet")


def map_counts(folder: Path) -> int:
    """The counts of ``geofabrik-map``, each polygon once."""
    return int(geofabrik.cell_counts(sorted(folder.glob("*.parquet")))[1].sum())


STEPS = {
    "explorer-build": Step(
        "The data of the Corpus Explorer", make_release, explorer_build, 10_000_000, Limit(8, 90)
    ),
    "pca-compute": Step("The PCA maps of the card", make_release, pca_compute, 10_000_000, Limit(5, 20)),
    "rebuild": Step(
        "The largest table and the polygons, after the extracts",
        make_rebuild,
        rebuild_all,
        5_000_000,
        Limit(4.5, 10),
    ),
    "geofabrik-map": Step(
        "The polygons of the raw extracts per cell", make_cells, map_counts, 160_000_000, Limit(1.5, 10)
    ),
}
