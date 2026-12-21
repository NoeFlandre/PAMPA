"""What places talk about: PCA of the mean text embedding per H3 cell, one per corpus.

Three corpora: the relevant sentences (``LANDUSE``), the same in English only (``ENGLISH``, on the same
vectors) and the English pool (``ENGLISH_POOL``, original and translated). A corpus' texts come in shards
(``id``, ``language``, ``lat``, ``lon``), each lined up row for row with a file of vectors. ``compute``
reads the shards twice: the texts' H3 cells, then the cells' mean vectors, whose PCA it fits. Each text
counts once, in its cell of ``geo.CELL_RESOLUTION``. ``render`` turns its outputs into the maps.
"""

import json
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from pampa_common import worldmap

from pampa_corpus.publish import card, geo, stats

COMPONENTS = 3
MODEL = "microsoft/harrier-oss-v1-0.6b"
MODEL_REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"  # the revision that embedded the corpus
PROMPT = "Instruct: Identify the land use or land cover described\nQuery: "
MAX_TOKENS = 512  # longest input
PCS = [f"pc{i}" for i in range(1, COMPONENTS + 1)]
AHEAD = 1  # shards loading in the background while one is processed
CHUNK_ROWS = 65_536  # vectors summed at a time: bounds the memory of a shard
LANDUSE = card.Corpus(
    name="landuse",
    source="data/*/*/*.parquet",
    folder="embeddings",
    what="relevant sentences",
    unit="sentences",
    selection="distinct `text` of the sentences LFM2.5 labelled relevant",
    min_texts=20,
    placement="in the H3 cell of its location",
    key="text_sha256",
    coverage=" It also holds the sentences that Gemma labelled relevant where LFM2.5 has no answer.",
)
# The relevant sentences' vectors, English only: what is left of the map without language.
ENGLISH = replace(
    LANDUSE,
    name="english",
    what="relevant sentences in English",
    selection="relevant sentences in English (`language` `eng_Latn`)",
    only_language="eng_Latn",
    suffix="_english",
)
# The relevant sentences in English, original and translated, pooled. Original English vectors are LANDUSE's
# (``embeddings``), translations are ``embeddings_en``.
ENGLISH_POOL = replace(
    LANDUSE,
    name="english_pool",
    what="relevant sentences in English, original and translated",
    selection="relevant sentences in English: those labelled so, and the English translations of the rest",
    only_language="",
    suffix="_english_pool",
)
CORPORA = {corpus.name: corpus for corpus in (LANDUSE, ENGLISH, ENGLISH_POOL)}


KEYS = ("id", "text_sha256", "text_en_sha256")  # what a vectors shard is keyed by, older layouts first


def read_vectors(source: object) -> tuple[pl.Series, np.ndarray]:
    """Read a vectors shard: its keys and its vectors.

    The key (``id``, or the SHA-256 of its text) comes back as ``id``, and the vectors as a float16 matrix
    (summed in float64 by chunks).
    """
    names = pq.read_schema(source).names
    key = next(name for name in KEYS if name in names)
    table = pq.read_table(source, columns=[key, "vector"])
    column = table.column("vector").combine_chunks()
    vectors = column.values.to_numpy(zero_copy_only=False).reshape(len(column), -1)
    ids = pl.Series("id", table.column(key).combine_chunks())
    return ids, vectors


def _prefetched[T, R](load: Callable[[T], R], items: Iterable[T], ahead: int = AHEAD) -> Iterator[R]:
    """``load(item)`` for each item, in order, with up to ``ahead`` more loading in the background."""
    with ThreadPoolExecutor(ahead) as pool:
        pending: deque[Future[R]] = deque()
        for item in items:
            pending.append(pool.submit(load, item))
            if len(pending) > ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _rows(text: Path, language: str) -> pl.DataFrame:
    """A sentence shard, only its rows in ``language`` if given."""
    rows = pl.read_parquet(text)
    return rows.filter(language=language) if language else rows


def _pairs(
    sentences: list[Path], embeddings: Sequence[object], languages: list[str]
) -> Iterator[tuple[pl.DataFrame, np.ndarray]]:
    """Each sentence shard and the vectors of its rows; only the rows in its ``language`` if given.

    A vectors shard may hold more keys than its sentence shard (texts without a place on this map): those
    are left out, and the rest must then match the sentence shard row for row.
    """

    def load(triple: tuple[Path, object, str]) -> tuple[pl.DataFrame, np.ndarray]:
        text, source, language = triple
        rows = pl.read_parquet(text)
        ids, vectors = read_vectors(source)
        if ids.len() != rows.height:
            keep = ids.is_in(rows["id"].implode()).to_numpy()
            ids, vectors = ids.filter(keep), vectors[keep]
        if not rows["id"].equals(ids, check_names=False):
            raise ValueError(f"{source} does not match {text} row for row")
        if language:
            keep = (rows["language"] == language).to_numpy()
            rows, vectors = rows.filter(keep), vectors[keep]
        return rows, vectors

    yield from _prefetched(load, zip(sentences, embeddings, languages, strict=True))


@dataclass(frozen=True)
class _Cells:
    """The H3 cells the texts count in, at ``geo.CELL_RESOLUTION``, and the number of texts."""

    ids: np.ndarray  # sorted cell ids
    placements: list[tuple[np.ndarray, np.ndarray]]  # per shard: row index, then index in ``ids``
    texts: np.ndarray  # texts per cell
    total: int  # texts, each counted once


def _locate(sentences: list[Path], languages: list[str]) -> _Cells:
    """First pass, without vectors: each text's H3 cell."""
    index, cells, total = [], [], 0
    for text, language in zip(sentences, languages, strict=True):
        rows = _rows(text, language)
        total += rows.height
        index.append(np.arange(rows.height))
        cells.append(geo.h3_cells(rows["lon"].to_numpy(), rows["lat"].to_numpy(), geo.CELL_RESOLUTION))
    ids = np.unique(np.concatenate(cells))
    positions = tuple(np.searchsorted(ids, c) for c in cells)
    texts = np.bincount(np.concatenate(positions), minlength=len(ids))
    return _Cells(ids, list(zip(index, positions, strict=True)), texts, total)


def _cell_means(pairs: Iterable[tuple[pl.DataFrame, np.ndarray]], cells: _Cells) -> np.ndarray:
    """Second pass: each cell's mean vector, summed ``CHUNK_ROWS`` rows at a time."""
    sums = None
    for (_, vectors), (index, cell) in zip(pairs, cells.placements, strict=True):
        sums = np.zeros((len(cells.ids), vectors.shape[1])) if sums is None else sums
        for start in range(0, len(index), CHUNK_ROWS):
            rows = slice(start, start + CHUNK_ROWS)
            present, part, _ = stats.group_sums(cell[rows], vectors[index[rows]])
            sums[present] += part
    return np.asarray(sums) / cells.texts[:, None]


def _display(cells: _Cells, values: np.ndarray, minimum: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cells with ``minimum`` texts or more: their ids, ``values`` rows and number of texts."""
    kept = cells.texts >= minimum
    return cells.ids[kept], values[kept], cells.texts[kept].astype(np.int64)


def _with_scores(rows: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    """``rows`` with one column per axis of ``PCS``."""
    return rows.with_columns([pl.Series(name, scores[:, i]) for i, name in enumerate(PCS)])


def compute(
    sentences: list[Path],
    embeddings: Sequence[object],
    work: Path,
    corpus: card.Corpus = LANDUSE,
    languages: list[str] | None = None,
) -> Path:
    """Each cell's mean vector, then the PCA of the cells with enough texts, in ``work/themes/<corpus>``.

    ``languages``: the language each sentence shard is filtered to (empty: all its rows); by default, the
    corpus' ``only_language`` for every shard.

    ``cells.parquet`` keeps every cell's scores on the axes.
    """
    languages = languages or [corpus.only_language] * len(sentences)
    cells = _locate(sentences, languages)
    means = _cell_means(_pairs(sentences, embeddings, languages), cells)
    kept, display_means, texts = _display(cells, means, corpus.min_texts)
    fit = stats.pca(display_means, COMPONENTS)
    out = work / "themes" / corpus.name
    out.mkdir(parents=True, exist_ok=True)
    _with_scores(pl.DataFrame({"hexagon": kept, "n": texts}), fit.scores(display_means)).write_parquet(
        out / "hexagons.parquet"
    )
    cell_scores = pl.DataFrame(
        {"cell": cells.ids, "n": cells.texts}, schema={"cell": pl.UInt64, "n": pl.Int64}
    )
    _with_scores(cell_scores, fit.scores(means)).write_parquet(out / "cells.parquet")
    summary = {"sentences": cells.total, "cells": len(cells.ids), "explained": fit.explained.tolist()}
    (out / "summary.json").write_text(json.dumps(summary))
    return out


def _layers(corpus: card.Corpus) -> str:
    return f"Mean embedding of the {corpus.what} per H3 cell (resolution {geo.CELL_RESOLUTION})"


def render(work: Path, assets: Path, corpus: card.Corpus = LANDUSE) -> card.Themes:
    """A corpus: maps of its cells (RGB, then one per axis) in ``assets``; its PCA's facts for the card."""
    out = work / "themes" / corpus.name
    hexagons = pl.read_parquet(out / "hexagons.parquet")
    summary = json.loads((out / "summary.json").read_text())
    scores = hexagons.select(PCS).to_numpy()
    index = hexagons["hexagon"].to_numpy()
    axes = card.Themes(
        corpus=corpus,
        model=MODEL,
        prompt=PROMPT,
        texts=summary["sentences"],
        hexagons=hexagons.height,
        explained=summary["explained"],
    )
    rgb = stats.unit_scale(scores)
    grey = (
        f"grey: land with fewer than {corpus.min_texts} {corpus.unit}"
        f" per resolution-{geo.CELL_RESOLUTION} cell"
    )
    caption = (
        f"{_layers(corpus)}. Red, green, blue: principal components 1, 2, 3 (2nd to 98th percentile)\n{grey}"
    )
    worldmap.rgb_map(index, rgb, assets / f"map_pca{corpus.suffix}.png", caption)
    for i in range(COMPONENTS):
        label = f"PC{i + 1} ({card.pct(axes.explained[i])} of variance) ({grey})"
        values = scores[:, i]
        path = assets / f"map_pc{i + 1}{corpus.suffix}.png"
        worldmap.diverging_map(index, values, stats.symmetric_limit(values), label, path)
    return axes
