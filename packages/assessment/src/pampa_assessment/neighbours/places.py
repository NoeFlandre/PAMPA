"""Experiment 3: nearest neighbours per place instead of per sentence.

A place is one OpenStreetMap polygon. Its vector is the mean of its sentences'
vectors, normalised again, and its gold classes are the polygon's. Test places
are the polygons of the experiment 2 test sentences, rebuilt from their sample
sentences; neighbour places are built the same way from the training sentences,
and a test polygon is never a neighbour. Scores are
reported for all places and by how many sentences a place has.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from pampa_common.vectors import unit_rows

from pampa_assessment.neighbours.knn import KS, default_baseline, evaluate, score_knn

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pampa_assessment.legend import Legend
    from pampa_assessment.neighbours.knn import Nearest, Sets

ALL = "all"
BUCKETS = ((1, "1"), (2, "2-4"), (5, "5-19"), (20, "20+"))


@dataclass(frozen=True)
class PlaceReport:
    """Predictions per place and k, scores per k, bucket and level, and counts."""

    predictions: pl.DataFrame
    metrics: pl.DataFrame
    summary: dict[str, int]


def bucket(sentences: int) -> str:
    """Return the size group of a place with this many sentences."""
    return next(name for low, name in reversed(BUCKETS) if sentences >= low)


def to_places(sentences: pl.DataFrame) -> pl.DataFrame:
    """Return one row per polygon: its mean vector, gold classes and sentence count."""
    ordered = sentences.sort("polygon_id", maintain_order=True)
    places = ordered.group_by("polygon_id", maintain_order=True).agg(
        pl.col("gold_identifiers").first(), pl.len().alias("sentences")
    )
    counts = places["sentences"].to_numpy().astype(np.int64)
    starts = np.cumsum(counts) - counts
    sums = np.add.reduceat(ordered["vector"].to_numpy().astype(np.float32), starts)
    means = unit_rows(sums)  # a zero sum stays zero
    return places.rename({"polygon_id": "id"}).with_columns(
        pl.Series("vector", means, dtype=pl.Array(pl.Float32, means.shape[1]))
    )


def run_places(sets: Sets, *, legend: Legend, nearest: Nearest, ks: Sequence[int] = KS) -> PlaceReport:
    """Score every test place against the places of the other regions."""
    test = to_places(sets.test)
    tested = test["id"].to_list()
    train = to_places(sets.train.filter(~pl.col("polygon_id").is_in(tested)))
    predictions, _ = evaluate(train, test, nearest=nearest, ks=ks)
    sizes = test.select(
        "id",
        "sentences",
        pl.col("sentences").map_elements(bucket, return_dtype=pl.String).alias("bucket"),
        polygon_id="id",
    )
    predictions = predictions.join(sizes, on="id")
    summary = {"test_places": test.height, "train_places": train.height}
    return PlaceReport(predictions, score_places(predictions, legend), summary)


def score_places(predictions: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Score all places and each size group, with one shared baseline class."""
    baseline = default_baseline(predictions)
    groups = [(ALL, predictions)] + [
        (name, predictions.filter(pl.col("bucket") == name)) for _, name in BUCKETS
    ]
    return pl.concat(
        score_knn(rows, legend, baseline).with_columns(pl.lit(name).alias("bucket"))
        for name, rows in groups
        if rows.height
    )
