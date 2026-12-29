"""The held-out texts scored per source: as sampled, and with the same mix of classes.

A sentence comes from a Wikipedia article, a website, an OpenStreetMap description or a Wikivoyage page.
Each source describes other places, so its scores as sampled also say how common its classes are: a group
with many built-up places is easier. The three large sources are therefore scored twice:

- ``sampled``: the texts of the source as they are, beside all the texts together.
- ``same``: each text weighted so that the three sources have the same mix of level-1 class sets
  (``balanced.mix_weights``). Wikivoyage has too few texts and is left out.

The neighbours of a text come from every source in both cases. Micro and macro F1 are those of level 1.

The texts of one region are not independent, and a source can lean on a few regions. The 95% intervals so
resample the held-out regions, with replacement, and not the texts as elsewhere. Every source is scored on
the same draws of regions, which gives the interval of its gap to Wikipedia.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from pampa_assessment.score.balanced import class_sets, heaviest_class, level_one, mix_weights
from pampa_assessment.score.metrics import (
    CONFIDENCE,
    RESAMPLES,
    SEED,
    label_counts,
    resample_weights,
    weighted_f1,
)
from pampa_assessment.score.scoring import most_frequent_gold

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray

    from pampa_assessment.legend import Legend

LEVEL = 1
ALL = "all"
REFERENCE = "wikipedia"
COMPARED = (REFERENCE, "website", "osm_description")
SOURCES = (*COMPARED, "wikivoyage")
MAJORITY = "majority"
# The columns of the answers, by method.
ANSWERS = ("location", "knn", "llm")
METHODS = (MAJORITY, *ANSWERS)
METRICS = ("micro_f1", "macro_f1")
SAMPLED, SAME = "sampled", "same"
# One row per mix, source and method. A gap is empty for the reference and for the sources not compared.
SCHEMA = {
    "mix": pl.String,
    "source": pl.String,
    "method": pl.String,
    "level": pl.Int64,
    "texts": pl.Int64,
    "texts_weighted": pl.Int64,
    **{f"{metric}{end}": pl.Float64 for metric in METRICS for end in ("", "_low", "_high")},
    **{f"{metric}_gap{end}": pl.Float64 for metric in METRICS for end in ("", "_low", "_high")},
}


@dataclass(frozen=True)
class Group:
    """The texts of a source, each with its weight, and the class that the majority baseline answers."""

    source: str
    texts: pl.DataFrame
    weights: np.ndarray
    majority: frozenset[str]


@dataclass(frozen=True)
class Scored:
    """The scores of one method on one group, and those of each draw of regions: (1, 2) and (draws, 2)."""

    point: np.ndarray
    draws: np.ndarray

    def __sub__(self, other: Scored) -> Scored:
        """The gap between two groups, draw by draw."""
        return Scored(self.point - other.point, self.draws - other.draws)

    def columns(self, name: str = "") -> dict[str, float]:
        """The two scores, each with the ends of its interval. ``name`` follows the metric."""
        tail = (1 - CONFIDENCE) / 2
        low, high = np.quantile(self.draws, [tail, 1 - tail], axis=0)
        ends = (("", self.point[0]), ("_low", low), ("_high", high))
        return {
            f"{metric}{name}{end}": float(values[place])
            for place, metric in enumerate(METRICS)
            for end, values in ends
        }


def source_scores(held_out: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Score each source of the held-out texts, one row per mix, source and method (``SCHEMA``).

    ``held_out`` has one row per text: its ``source``, its region (``parent``), its ``gold_identifiers`` and
    the classes that each method of ``ANSWERS`` gives it.
    """
    texts = held_out.with_columns(pl.col("parent").rank("dense").cast(pl.Int64) - 1)
    regions = texts["parent"].n_unique()
    draws = resample_weights(np.random.default_rng(SEED), RESAMPLES, regions)
    rows = [
        {"mix": mix, **row}
        for mix, groups in ((SAMPLED, _sampled(texts, legend)), (SAME, _same_mix(texts, legend)))
        for row in _rows(groups, draws, legend)
    ]
    return pl.DataFrame(rows, schema=SCHEMA)


def _sampled(texts: pl.DataFrame, legend: Legend) -> list[Group]:
    """All the texts, then each source, every text counted once.

    As in the other tables, the baseline is the most common finest class of the group.
    """
    parts = [(ALL, texts), *((source, texts.filter(source=source)) for source in SOURCES)]
    return [
        Group(source, part, np.ones(part.height), legend.roll_up([most_frequent_gold(part)[0]], LEVEL))
        for source, part in parts
    ]


def _same_mix(texts: pl.DataFrame, legend: Legend) -> list[Group]:
    """The three large sources, weighted to the same mix of level-1 class sets."""
    parts = [texts.filter(source=source) for source in COMPARED]
    gold = [level_one(part["gold_identifiers"], legend) for part in parts]
    weights = mix_weights([class_sets(truths) for truths in gold])
    return [
        Group(source, part, weight, frozenset({heaviest_class(truths, weight)}))
        for source, part, truths, weight in zip(COMPARED, parts, gold, weights, strict=True)
    ]


def _rows(groups: Iterable[Group], draws: NDArray[np.float32], legend: Legend) -> Iterable[dict[str, object]]:
    """One row per group and method. The gaps are to the group of ``REFERENCE``."""
    scored = {group.source: (group, _methods(group, draws, legend)) for group in groups}
    for source, (group, methods) in scored.items():
        for method, scores in methods.items():
            yield {
                "source": source,
                "method": method,
                "level": LEVEL,
                "texts": group.texts.height,
                "texts_weighted": int((group.weights > 0).sum()),
                **scores.columns(),
                **_gap(source, scores, scored[REFERENCE][1][method]),
            }


def _gap(source: str, scores: Scored, reference: Scored) -> dict[str, float]:
    """The gap of a source to the reference. Empty for the reference and for what is not compared."""
    compared = source in COMPARED and source != REFERENCE
    return (scores - reference).columns("_gap") if compared else {}


def _methods(group: Group, draws: NDArray[np.float32], legend: Legend) -> dict[str, Scored]:
    """The scores of each method on a group."""
    gold = level_one(group.texts["gold_identifiers"], legend)
    answers = {method: level_one(group.texts[method], legend) for method in ANSWERS}
    answers = {MAJORITY: [group.majority] * len(gold), **answers}
    regions = group.texts["parent"].to_numpy()
    return {
        method: _scored(label_counts(gold, predicted), group.weights, regions, draws)
        for method, predicted in answers.items()
    }


def _scored(
    counts: NDArray[np.float32], weights: np.ndarray, regions: np.ndarray, draws: NDArray[np.float32]
) -> Scored:
    """The scores of weighted texts, and those of each draw of regions.

    The counts of a region's texts are added up first: a region drawn twice counts all its texts twice.
    """
    by_region = np.zeros((draws.shape[1], *counts.shape[1:]), dtype=np.float32)
    np.add.at(by_region, regions, (counts * weights[:, None, None]).astype(np.float32))
    whole = np.ones((1, draws.shape[1]), dtype=np.float32)
    return Scored(weighted_f1(by_region, whole), weighted_f1(by_region, draws))
