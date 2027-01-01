"""K-nearest-neighbour evaluation over a geographic train/test split of the sample.

Each sentence's H3 resolution-5 cell has one resolution-2 parent (about
87,000 km²). A seeded share of the sample's parents is the test area: test
sentences are the sample sentences inside it, training sentences are the other
sample sentences, so no test place has a training neighbour in its region and
every method learns from the texts the language model reads. Training sentences
whose text also appears in test are dropped, so a test answer never comes from
a copy of itself. A test sentence takes every class
held by at least a share of its k nearest training sentences, or the most held
class when none reaches that share.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import h3
import numpy as np
import polars as pl
from pampa_common.log import stage
from pampa_common.text_keys import text_key

from pampa_assessment import settings
from pampa_assessment.identifiers import Cell
from pampa_assessment.prepare.sampling import stable_key
from pampa_assessment.score.scoring import (
    LevelRow,
    language_scores,
    most_frequent_gold,
    score_rows,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from pampa_assessment.legend import Legend

SPLIT_RESOLUTION = 2
TEST_SHARE = 0.2
KS = (1, 5, 10, 25, 50)
# The k every card shows, for every method and eval: fixed in advance at the middle of ``KS``, not
# tuned on the test texts. The tables keep every k.
CARD_K = 25
VOTE_SHARE = 0.5
# Where the corpus keeps each kind of sentence's vectors: folder and key column, the
# SHA-256 of the text embedded (``text``, or the translation ``text_en``).
VECTOR_FOLDERS = {
    "original": ("embeddings", "text_sha256"),
    "translated": ("embeddings_en", "text_en_sha256"),
}


def parent_cell(cell: Cell) -> Cell:
    """Return the resolution-2 ancestor of an H3 cell."""
    return Cell(h3.cell_to_parent(cell, SPLIT_RESOLUTION))


def choose_test_area(parents: Iterable[Cell], seed: int, share: float) -> frozenset[Cell]:
    """Return a seeded share of the distinct parent cells: the test area."""
    distinct = sorted(set(parents), key=lambda parent: stable_key(seed, parent))
    return frozenset(distinct[: round(len(distinct) * share)])


def with_parent(frame: pl.DataFrame) -> pl.DataFrame:
    """Add the resolution-2 ``parent`` of each row's ``cell``."""
    parents = [parent_cell(cell) for cell in frame["cell"].to_list()]
    return frame.with_columns(pl.Series("parent", parents, dtype=pl.String))


def sample_area(sample: pl.DataFrame) -> frozenset[Cell]:
    """Return the test regions of a sample, drawn with the seed every run shares."""
    return choose_test_area(with_parent(sample)["parent"].to_list(), settings.SEED, TEST_SHARE)


@dataclass(frozen=True)
class Split:
    """Training rows, test rows, and the training copies dropped."""

    train: pl.DataFrame
    test: pl.DataFrame
    dropped_copies: int


def split(sample: pl.DataFrame, area: frozenset[Cell]) -> Split:
    """Return the sample rows outside the test area, without copies of a test text, and those inside."""
    in_test = pl.col("parent").is_in(list(area))
    rows = with_parent(sample)
    test, outside = rows.filter(in_test), rows.filter(~in_test)
    train = outside.join(test.select("text").unique(), on="text", how="anti", maintain_order="left")
    return Split(train, test, outside.height - train.height)


def text_keys(texts: pl.DataFrame) -> pl.DataFrame:
    """Return ``id`` and ``key``, the SHA-256 (hex) of each sentence's ``text``."""
    return texts.select("id", key=text_key())


def read_vectors(root: Path) -> pl.DataFrame:
    """Return every vector of a root as one table."""
    return pl.read_parquet(root / "vectors.parquet")


def vectors_by_key(keys: pl.DataFrame, stored: pl.DataFrame) -> pl.DataFrame:
    """Return ``id`` and ``vector`` of each sentence whose key has a stored vector."""
    return keys.join(stored.unique("key"), on="key").select("id", "vector")


def fill_by_text(texts: pl.DataFrame, vectors: pl.DataFrame) -> pl.DataFrame:
    """Give rows without a stored vector the vector of a row with the same text.

    The corpus stores one vector per distinct text, under its first id.
    """
    by_text = texts.join(vectors, on="id").select("text", "vector").unique("text")
    return texts.join(by_text, on="text").select("id", "vector")


def vote(neighbour_labels: Sequence[Sequence[str]], share: float) -> list[str]:
    """Return the classes held by at least ``share`` of the neighbours."""
    counts = _holders(neighbour_labels)
    needed = share * len(neighbour_labels)
    chosen = sorted(label for label, count in counts.items() if count >= needed)
    return chosen or [min(counts.items(), key=lambda item: (-item[1], item[0]))[0]]


def predict(
    test: pl.DataFrame,
    train: pl.DataFrame,
    neighbours: np.ndarray,
    ks: Sequence[int],
    share: float,
) -> pl.DataFrame:
    """Return one row per test sentence and k, with its predicted classes.

    ``neighbours`` holds, for each test row, training row indices nearest first.
    """
    if max(ks) > neighbours.shape[1]:
        msg = "k is larger than the neighbours found"
        raise ValueError(msg)
    labels = train["gold_identifiers"].to_list()
    rows = [
        {
            "id": sentence_id,
            "k": k,
            "gold_identifiers": gold,
            "predicted": vote([labels[i] for i in nearest[:k]], share),
        }
        for sentence_id, gold, nearest in zip(
            test["id"].to_list(),
            test["gold_identifiers"].to_list(),
            neighbours.tolist(),
            strict=True,
        )
        for k in ks
    ]
    return pl.DataFrame(rows)


def _holders(neighbour_labels: Sequence[Sequence[str]]) -> Counter[str]:
    """Count, for each class, how many neighbours hold it."""
    return Counter(label for labels in neighbour_labels for label in set(labels))


def default_baseline(predictions: pl.DataFrame) -> str:
    """Return the most frequent true class among the smallest-k predictions."""
    baseline, _ = most_frequent_gold(predictions.filter(pl.col("k") == predictions["k"].min()))
    return baseline


class KnnRow(LevelRow):
    """The scores of the nearest neighbours at one k and level: a row of ``knn/metrics.parquet``."""

    k: int


def score_knn(predictions: pl.DataFrame, legend: Legend, baseline: str | None = None) -> pl.DataFrame:
    """Return one row per k and level, against the most frequent class."""
    if baseline is None:
        baseline = default_baseline(predictions)
    rows: list[KnnRow] = [
        {"k": k, **row}
        for k in sorted(predictions["k"].unique().to_list())
        for row in score_rows(predictions.filter(pl.col("k") == k), legend, baseline)
    ]
    return pl.DataFrame(rows)


def score_languages(
    predictions: pl.DataFrame,
    test: pl.DataFrame,
    legend: Legend,
    languages: list[str],
) -> pl.DataFrame:
    """Return the scores per k and source language, with ``score_knn``'s baseline.

    ``test`` gives each test sentence's ``language``.
    """
    rows = predictions.join(test.select("id", "language"), on="id")
    baseline = default_baseline(predictions)
    return pl.concat(
        language_scores(rows.filter(pl.col("k") == k), legend, languages, baseline)
        .with_columns(pl.lit(k).alias("k"))
        .select("k", pl.exclude("k"))
        for k in sorted(predictions["k"].unique().to_list())
    )


class Nearest(Protocol):  # pragma: no mutate block (signatures only)
    """Return, for each query row, its k most similar keys and their similarities."""

    def __call__(self, queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search ``keys`` for every row of ``queries``, nearest first."""
        ...


@dataclass(frozen=True)
class Sets:
    """The sentences of one split, each with its vector and gold classes."""

    train: pl.DataFrame
    test: pl.DataFrame
    summary: dict[str, int]
    regions: pl.DataFrame


@dataclass(frozen=True)
class Report:
    """Everything one KNN run produces."""

    predictions: pl.DataFrame
    neighbours: pl.DataFrame
    metrics: pl.DataFrame


def regions(sample: pl.DataFrame, area: frozenset[str]) -> pl.DataFrame:
    """Return every parent cell of the sample and whether it is a test region."""
    parents = sorted(set(with_parent(sample)["parent"].to_list()))
    return pl.DataFrame({"parent": parents, "test": [p in area for p in parents]})


def build_sets(
    sample: pl.DataFrame,
    vectors: pl.DataFrame,
    *,
    legend: Legend,
    area: frozenset[Cell],
    by_text: bool = True,
) -> Sets:
    """Split the sample by region and attach each sentence's vector from ``vectors``.

    ``by_text``: the vectors are stored once per text (``fill_by_text``); otherwise
    every row has its own, as a place does.

    Every test text needs a vector: one without would leave the test set silently
    smaller than the sample's texts in the test regions, so it is refused, and
    ``knn-embed`` must run first. Neighbours without one are only counted.
    """
    sample = _with_gold(sample, legend)
    parts = split(sample, area)
    filled = fill_by_text(sample.select("id", "text"), vectors) if by_text else vectors.select("id", "vector")
    # In the sample's order: the search gives a tie to the earlier row, so a rerun finds the same neighbours.
    train, test = (rows.join(filled, on="id", maintain_order="left") for rows in (parts.train, parts.test))
    missing = parts.test.height - test.height
    if missing:
        noun = "text has" if missing == 1 else "texts have"
        message = f"{missing:,} test {noun} no vector: run knn-embed first"
        raise ValueError(message)
    summary = {
        "test_sentences": test.height,
        "train_sentences": train.height,
        "train_dropped_copies": parts.dropped_copies,
        "train_without_vector": parts.train.height - train.height,
        "test_cells": parts.test["parent"].n_unique(),
        "train_cells": parts.train["parent"].n_unique(),
    }
    return Sets(train, test, summary, regions(sample, area))


def evaluate(
    train: pl.DataFrame,
    test: pl.DataFrame,
    *,
    nearest: Nearest,
    ks: Sequence[int] = KS,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the predictions per test row and k, and each test row's neighbours."""
    found, similarities = nearest(matrix(test), matrix(train), max(ks))
    with stage("votes of the neighbours"):
        predictions = predict(test, train, found, ks, VOTE_SHARE)
    neighbours = pl.DataFrame(
        {
            "id": test["id"],
            "neighbours": np.asarray(train["id"].to_list())[found].tolist(),
            "similarities": similarities.astype(np.float32).tolist(),
        }
    )
    return predictions, neighbours


def run_knn(sets: Sets, *, legend: Legend, nearest: Nearest, ks: Sequence[int] = KS) -> Report:
    """Experiment 2: each test sentence against the sentences of other regions."""
    predictions, neighbours = evaluate(sets.train, sets.test, nearest=nearest, ks=ks)
    return Report(predictions, neighbours, score_knn(predictions, legend))


def _with_gold(frame: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    gold = [sorted(legend.identifiers_for_codes(codes)) for codes in frame["gold_codes"].to_list()]
    return frame.with_columns(pl.Series("gold_identifiers", gold, dtype=pl.List(pl.String)))


def matrix(frame: pl.DataFrame) -> np.ndarray:
    """Return the ``vector`` column as one 2-D float32 array.

    Stored as fixed-width arrays, or as lists of one width (the photo shards).
    """
    column = frame["vector"]
    if isinstance(column.dtype, pl.List):
        column = column.cast(pl.Array(pl.Float32, len(column[0])))
    return column.to_numpy()
