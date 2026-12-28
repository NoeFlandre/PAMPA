"""Multilabel F1 scores, computed at each EUNIS level, with bootstrap intervals."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from pampa_assessment.legend import MAX_LEVEL

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray

    from pampa_assessment.legend import Legend

# Percentile bootstrap: resamples of the texts, with replacement, at a fixed seed.
RESAMPLES = 1000
CONFIDENCE = 0.95
SEED = 0
# Resample weights held in memory at once (resamples x texts).
BATCH_CELLS = 10_000_000


@dataclass(frozen=True)
class F1Scores:
    """Micro and macro F1 over one set of predictions."""

    micro_f1: float
    macro_f1: float
    labels: int


def score(counts: NDArray[np.float32]) -> F1Scores:
    """Return the micro and macro F1 of ``label_counts``, every text counted once."""
    texts, _, labels = counts.shape
    micro, macro = weighted_f1(counts, np.ones((1, texts), dtype=np.float32))[0]
    return F1Scores(micro_f1=float(micro), macro_f1=float(macro), labels=labels)


@dataclass(frozen=True)
class Interval:
    """A confidence interval."""

    low: float
    high: float


@dataclass(frozen=True)
class LevelScores:
    """The F1 scores at one level, with the intervals of micro and macro F1."""

    scores: F1Scores
    micro: Interval
    macro: Interval


def weighted_intervals(
    counts: NDArray[np.float32],
    weights: NDArray[np.float32] | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[Interval, Interval]:
    """Return the 95% percentile bootstrap intervals of micro and macro F1, texts weighted by ``weights``.

    ``counts`` comes from ``label_counts``. Each resample draws the texts with replacement and
    keeps each drawn text's weight (1 without ``weights``). No texts gives zero intervals.
    """
    if not counts.shape[0]:
        return Interval(0.0, 0.0), Interval(0.0, 0.0)
    draws = bootstrap_draws(counts.shape[0], resamples, seed)
    scores = np.concatenate(
        [weighted_f1(counts, batch if weights is None else batch * weights) for batch in draws]
    )
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(scores, [tail, 1 - tail], axis=0)
    return Interval(float(low[0]), float(high[0])), Interval(float(low[1]), float(high[1]))


def label_counts(gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]]) -> NDArray[np.float32]:
    """Return each text's true positives, false positives and false negatives.

    The shape is (texts, 3, labels).
    """
    column = {label: index for index, label in enumerate(sorted(set().union(*gold, *predicted)))}
    truth, guess = _membership(gold, column), _membership(predicted, column)
    # float32 holds every count exactly (below 2**24) at half the memory.
    return np.stack([truth & guess, guess & ~truth, truth & ~guess], axis=1).astype(np.float32)


def _membership(sets: Sequence[frozenset[str]], column: dict[str, int]) -> NDArray[np.bool_]:
    """Return which labels each text holds, shape (texts, labels)."""
    held = np.zeros((len(sets), len(column)), dtype=np.bool_)
    rows = np.repeat(np.arange(len(sets)), [len(labels) for labels in sets])
    held[rows, [column[label] for labels in sets for label in labels]] = True
    return held


@lru_cache(maxsize=1)
def bootstrap_draws(
    texts: int, resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[NDArray[np.float32], ...]:
    """Return the bootstrap weights of ``texts`` texts, in batches of rows.

    The seed is fixed, so every table of as many texts is resampled alike: the last draws are kept
    (400 MB for 100,000 texts) and the levels, the baseline and each k read them again.
    """
    rng = np.random.default_rng(seed)
    batch = max(1, BATCH_CELLS // texts)
    return tuple(
        resample_weights(rng, min(batch, resamples - start), texts) for start in range(0, resamples, batch)
    )


def resample_weights(rng: np.random.Generator, draws: int, texts: int) -> NDArray[np.float32]:
    """Return ``draws`` bootstrap weights: how often each text is drawn, with replacement."""
    picks = rng.integers(0, texts, size=(draws, texts))
    offsets = (np.arange(draws) * texts)[:, None]
    counts = np.bincount((picks + offsets).ravel(), minlength=draws * texts)
    return counts.astype(np.float32).reshape(draws, texts)


def weighted_f1(counts: NDArray[np.float32], weights: NDArray[np.float32]) -> NDArray[np.float64]:
    """Return the micro and macro F1 of each row of ``weights``, shape (rows, 2).

    ``counts`` comes from ``label_counts``; a weight is how many times a text counts,
    so a 0/1 row scores a subset of the texts and a bootstrap row a resample.
    """
    texts, kinds, labels = counts.shape
    rows = weights.shape[0]
    totals = (weights @ counts.reshape(texts, kinds * labels)).astype(np.float64)
    totals = totals.reshape(rows, kinds, labels)
    true_positive, false_positive, false_negative = (
        totals[:, 0],
        totals[:, 1],
        totals[:, 2],
    )
    per_label = 2 * true_positive + false_positive + false_negative
    present = per_label > 0
    label_f1 = np.divide(2 * true_positive, per_label, out=np.zeros_like(per_label), where=present)
    overall = per_label.sum(axis=1)
    micro = np.divide(
        2 * true_positive.sum(axis=1),
        overall,
        out=np.zeros_like(overall),
        where=overall > 0,
    )
    found = present.sum(axis=1)
    macro = np.divide(
        label_f1.sum(axis=1),
        found,
        out=np.zeros_like(overall),
        where=found > 0,
    )
    return np.stack([micro, macro], axis=1)


def score_levels(
    legend: Legend,
    gold: Sequence[frozenset[str]],
    predicted: Sequence[frozenset[str]],
) -> dict[int, LevelScores]:
    """Score the same predictions at every EUNIS level, rolling labels up, with bootstrap intervals.

    Levels below the legend's deepest one repeat it, as their labels do.
    """
    computed = {
        level: LevelScores(score(counts), *weighted_intervals(counts))
        for level, counts in label_counts_by_level(gold, predicted, legend)
    }
    deepest = max(computed)
    return {level: computed[min(level, deepest)] for level in range(1, MAX_LEVEL + 1)}


def label_counts_by_level(
    gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]], legend: Legend
) -> Iterator[tuple[int, NDArray[np.float32]]]:
    """Yield the label counts (see ``label_counts``) at each level of ``legend``, one level in memory."""
    for level in legend.levels:
        yield level, label_counts(_rolled_up(legend, gold, level), _rolled_up(legend, predicted, level))


def _rolled_up(legend: Legend, sets: Sequence[frozenset[str]], level: int) -> list[frozenset[str]]:
    """Roll every text's labels up to ``level``, each distinct set once."""
    rolled = {labels: legend.roll_up(labels, level) for labels in set(sets)}
    return [rolled[labels] for labels in sets]
