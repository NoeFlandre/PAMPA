"""Two sets of answers to the same texts, scored side by side.

Both sets are resampled together: each bootstrap resample draws the same texts for both, so the interval of
their difference leaves out how much easier or harder the drawn texts are.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np
import polars as pl

from pampa_assessment.score.metrics import (
    CONFIDENCE,
    bootstrap_draws,
    label_counts_by_level,
    weighted_f1,
)
from pampa_assessment.score.scoring import label_sets

if TYPE_CHECKING:
    from pampa_assessment.legend import Legend

METRICS = ("micro_f1", "macro_f1")


class PairedRow(TypedDict):
    """Both scores of one metric at one level, and their difference with its 95% interval."""

    level: int
    metric: str
    texts: int
    ours: float
    theirs: float
    gap: float
    gap_low: float
    gap_high: float


def paired_scores(ours: pl.DataFrame, theirs: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Return a ``PairedRow`` per level and metric. Both tables must answer the same texts, once each."""
    ours, theirs = ours.sort("id"), theirs.sort("id")
    if ours["id"].to_list() != theirs["id"].to_list():
        msg = "the two sets of answers are not on the same texts"
        raise ValueError(msg)
    gold = label_sets(ours["gold_identifiers"])
    ours_counts = dict(label_counts_by_level(gold, label_sets(ours["predicted"]), legend))
    theirs_counts = dict(label_counts_by_level(gold, label_sets(theirs["predicted"]), legend))
    rows: list[PairedRow] = []
    for level in legend.levels:
        point, low, high = paired_bootstrap(ours_counts[level], theirs_counts[level])
        for column, metric in enumerate(METRICS):
            rows.append(
                {
                    "level": level,
                    "metric": metric,
                    "texts": ours.height,
                    "ours": float(point[0, column]),
                    "theirs": float(point[1, column]),
                    "gap": float(point[0, column] - point[1, column]),
                    "gap_low": float(low[column]),
                    "gap_high": float(high[column]),
                }
            )
    return pl.DataFrame(rows)


def paired_bootstrap(ours: np.ndarray, theirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return both scores (2, metrics) and the interval of their difference, each resample shared."""
    texts = ours.shape[0]
    whole = np.ones((1, texts), dtype=np.float32)
    point = np.concatenate([weighted_f1(ours, whole), weighted_f1(theirs, whole)])
    differences = [
        weighted_f1(ours, weights) - weighted_f1(theirs, weights) for weights in bootstrap_draws(texts)
    ]
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(np.concatenate(differences), [tail, 1 - tail], axis=0)
    return point, low, high
