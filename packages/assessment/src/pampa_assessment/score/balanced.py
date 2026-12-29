"""Two groups of sentences scored like for like: on the cells both hold, at one class mix.

The root card sets two groups of sentences side by side: those labelled as describing land use
against the others, and non-English sentences machine-translated into English against English
ones. Each group is its own sample, so their places and true classes differ. To compare them
on the same footing, both are scored again from their published answers:

- **Same cells.** Only the texts in H3 cells (``pool.H3_RESOLUTION``) that hold texts of both
  groups are kept.
- **Same class mix.** Each text's *class set* is its set of level-1 true classes. A text weighs
  its class set's share among both groups' kept texts together, divided by that set's share in
  its own group, so both groups end with the same mix of class sets. A class set found in one
  group only weighs 0.

Micro and macro F1 at level 1 then count each text with its weight; their 95% intervals
resample the texts, each keeping its weight (``metrics.weighted_intervals``). The majority
class is the class the most weight holds, answered for every text and scored the same way.
Each pool folder keeps its group's row in ``analyses/balanced/metrics.parquet``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from pampa_common import parquet

from pampa_assessment.layout import BALANCED
from pampa_assessment.score.metrics import (
    F1Scores,
    LevelScores,
    label_counts,
    weighted_f1,
    weighted_intervals,
)
from pampa_assessment.score.scoring import ScoreRow, label_sets

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.legend import Legend

__all__ = [
    "BALANCED",
    "PAIRS",
    "balanced_scores",
    "class_sets",
    "heaviest_class",
    "level_one",
    "mix_weights",
    "read_balanced",
    "write_balanced",
]

# The two groups of each comparison, as the pool kinds of their folders: the reference first.
PAIRS = (("no", "yes"), ("matched", "translated"))
LEVEL = 1


class BalancedRow(ScoreRow):
    """One group's scores on the cells it shares with the other, each text weighted to give one class mix."""

    cells: int
    sentences_weighted: int


def balanced_scores(first: pl.DataFrame, second: pl.DataFrame, legend: Legend) -> list[pl.DataFrame]:
    """Score two groups' answers (``cell``, ``gold_identifiers``, ``predicted``) on shared cells, one mix."""
    cells = set(first["cell"].to_list()) & set(second["cell"].to_list())
    kept = [group.filter(pl.col("cell").is_in(list(cells))) for group in (first, second)]
    groups = [
        (level_one(group["gold_identifiers"], legend), level_one(group["predicted"], legend))
        for group in kept
    ]
    weights = mix_weights([class_sets(gold) for gold, _ in groups])
    return [
        pl.DataFrame([_scored(gold, predicted, weight, len(cells))])
        for (gold, predicted), weight in zip(groups, weights, strict=True)
    ]


def class_sets(gold: list[frozenset[str]]) -> list[str]:
    """Return the name of each text's class set, for ``mix_weights``."""
    return [",".join(sorted(truth)) for truth in gold]


def mix_weights(groups: list[list[str]]) -> list[np.ndarray]:
    """Return each text's weight so every group has the class-set mix of all groups together.

    A class set that some group lacks weighs 0 everywhere.
    """
    counts = [Counter(sets) for sets in groups]
    target = _pooled_shares(counts)
    return [_group_weights(sets, count, target) for sets, count in zip(groups, counts, strict=True)]


def _pooled_shares(counts: list[Counter[str]]) -> dict[str, float]:
    """Return each class set every group holds, with its share among all groups' texts of such sets."""
    common = set.intersection(*map(set, counts))
    pooled = sum((Counter({key: count[key] for key in common}) for count in counts), Counter())
    total = pooled.total()
    return {key: held / total for key, held in pooled.items()}


def _group_weights(sets: list[str], count: Counter[str], target: dict[str, float]) -> np.ndarray:
    """Return a group's weights: each class set's target share over its share among the kept texts."""
    kept = sum(count[key] for key in target)
    return np.array([target.get(key, 0.0) * kept / count[key] for key in sets])


def level_one(classes: pl.Series, legend: Legend) -> list[frozenset[str]]:
    """Return each text's set of level-1 classes."""
    return [legend.roll_up(labels, LEVEL) for labels in label_sets(classes)]


def _scored(
    gold: list[frozenset[str]], predicted: list[frozenset[str]], weights: np.ndarray, cells: int
) -> BalancedRow:
    """Return the weighted scores of the answers and of the majority class, with their intervals."""
    majority = heaviest_class(gold, weights)
    model = _weighted(gold, predicted, weights)
    guess = _weighted(gold, [frozenset({majority})] * len(gold), weights)
    return {
        "level": LEVEL,
        "cells": cells,
        "sentences": len(gold),
        "sentences_weighted": int((weights > 0).sum()),
        "baseline": majority,
        "micro_f1": model.scores.micro_f1,
        "micro_f1_low": model.micro.low,
        "micro_f1_high": model.micro.high,
        "macro_f1": model.scores.macro_f1,
        "macro_f1_low": model.macro.low,
        "macro_f1_high": model.macro.high,
        "baseline_micro_f1": guess.scores.micro_f1,
        "baseline_micro_f1_low": guess.micro.low,
        "baseline_micro_f1_high": guess.micro.high,
        "baseline_macro_f1": guess.scores.macro_f1,
        "baseline_macro_f1_low": guess.macro.low,
        "baseline_macro_f1_high": guess.macro.high,
    }


def _weighted(gold: list[frozenset[str]], answers: list[frozenset[str]], weights: np.ndarray) -> LevelScores:
    """Return the weighted scores of ``answers``, with their intervals."""
    counts = label_counts(gold, answers)
    micro, macro = weighted_f1(counts, weights[None, :].astype(np.float32))[0]
    scores = F1Scores(micro_f1=float(micro), macro_f1=float(macro), labels=counts.shape[2])
    return LevelScores(scores, *weighted_intervals(counts, weights.astype(np.float32)))


def heaviest_class(gold: list[frozenset[str]], weights: np.ndarray) -> str:
    """Return the class the most weight holds, ties by name."""
    held: defaultdict[str, float] = defaultdict(float)
    for truth, weight in zip(gold, weights, strict=True):
        for label in truth:
            held[label] += float(weight)
    return min(held, key=lambda label: (-held[label], label))


def write_balanced(folder: Path, scores: pl.DataFrame) -> Path:
    """Write a group's scores under ``folder``; return their path."""
    path = folder / BALANCED
    path.parent.mkdir(parents=True, exist_ok=True)
    parquet.save(path, scores)
    return path


def read_balanced(folder: Path) -> pl.DataFrame | None:
    """Read a folder's scores, or ``None`` when it has none."""
    path = folder / BALANCED
    return pl.read_parquet(path) if path.exists() else None
