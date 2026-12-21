"""Multilabel F1 scores, computed at each EUNIS level, with bootstrap intervals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pampa_assessment.legend import MAX_LEVEL

if TYPE_CHECKING:
    from collections.abc import Sequence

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


def f1(true_positive: int, false_positive: int, false_negative: int) -> float:
    """Return the F1 score, or 0.0 when no label is present on either side."""
    denominator = 2 * true_positive + false_positive + false_negative
    if denominator == 0:
        return 0.0
    return 2 * true_positive / denominator


def score(
    gold: Sequence[frozenset[str]],
    predicted: Sequence[frozenset[str]],
) -> F1Scores:
    """Compute micro and macro F1 over paired gold and predicted label sets."""
    true_positive: Counter[str] = Counter()
    false_positive: Counter[str] = Counter()
    false_negative: Counter[str] = Counter()
    for truth, guess in zip(gold, predicted, strict=True):
        true_positive.update(truth & guess)
        false_positive.update(guess - truth)
        false_negative.update(truth - guess)
    labels = set(true_positive) | set(false_positive) | set(false_negative)
    micro = f1(
        sum(true_positive.values()),
        sum(false_positive.values()),
        sum(false_negative.values()),
    )
    macro = (
        sum(f1(true_positive[label], false_positive[label], false_negative[label]) for label in labels)
        / len(labels)
        if labels
        else 0.0
    )
    return F1Scores(micro_f1=micro, macro_f1=macro, labels=len(labels))


@dataclass(frozen=True)
class Interval:
    """A confidence interval."""

    low: float
    high: float


def bootstrap_f1(
    gold: Sequence[frozenset[str]],
    predicted: Sequence[frozenset[str]],
    resamples: int = RESAMPLES,
) -> tuple[Interval, Interval]:
    """Return the 95% percentile bootstrap intervals of micro and macro F1.

    Texts are drawn with replacement, ``resamples`` times, at the fixed ``SEED``, and
    each draw is scored as :func:`score` does. No texts gives zero intervals.
    """
    if not gold:
        return Interval(0.0, 0.0), Interval(0.0, 0.0)
    counts = label_counts(gold, predicted)
    return weighted_intervals(counts, np.ones(len(gold), dtype=np.float32), resamples, SEED)


def weighted_intervals(
    counts: NDArray[np.float32],
    weights: NDArray[np.float32],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[Interval, Interval]:
    """Return the 95% percentile bootstrap intervals of micro and macro F1, texts weighted by ``weights``.

    ``counts`` comes from ``label_counts``. Each resample draws the texts with replacement and
    keeps each drawn text's weight.
    """
    rng = np.random.default_rng(seed)
    texts = counts.shape[0]
    batch = max(1, BATCH_CELLS // texts)
    scores = np.concatenate(
        [
            weighted_f1(counts, resample_weights(rng, min(batch, resamples - start), texts) * weights)
            for start in range(0, resamples, batch)
        ]
    )
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(scores, [tail, 1 - tail], axis=0)
    return Interval(float(low[0]), float(high[0])), Interval(float(low[1]), float(high[1]))


def bootstrap_levels(
    legend: Legend,
    gold: Sequence[frozenset[str]],
    predicted: Sequence[frozenset[str]],
) -> dict[int, tuple[Interval, Interval]]:
    """Return the micro and macro F1 intervals at every level, as ``score_levels``.

    Labels are rolled up to each level of the legend. Levels below its deepest
    one repeat it, as their labels do, so they are not resampled again.
    """
    computed = {
        level: bootstrap_f1(
            [legend.roll_up(truth, level) for truth in gold],
            [legend.roll_up(guess, level) for guess in predicted],
        )
        for level in legend.levels
    }
    deepest = max(computed)
    return {level: computed[min(level, deepest)] for level in range(1, MAX_LEVEL + 1)}


def label_counts(gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]]) -> NDArray[np.float32]:
    """Return each text's true positives, false positives and false negatives.

    The shape is (texts, 3, labels).
    """
    labels = sorted(set().union(*gold, *predicted))
    column = {label: index for index, label in enumerate(labels)}
    # float32 holds every count exactly (below 2**24) at half the memory.
    counts = np.zeros((len(gold), 3, len(labels)), dtype=np.float32)
    for row, (truth, guess) in enumerate(zip(gold, predicted, strict=True)):
        for kind, found in enumerate((truth & guess, guess - truth, truth - guess)):
            counts[row, kind, [column[label] for label in found]] = 1
    return counts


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
    texts = counts.shape[0]
    rows = weights.shape[0]
    totals = (weights @ counts.reshape(texts, -1)).astype(np.float64).reshape(rows, 3, -1)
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
    labels = present.sum(axis=1)
    macro = np.divide(
        label_f1.sum(axis=1),
        labels,
        out=np.zeros_like(overall),
        where=labels > 0,
    )
    return np.stack([micro, macro], axis=1)


def score_levels(
    legend: Legend,
    gold: Sequence[frozenset[str]],
    predicted: Sequence[frozenset[str]],
) -> dict[int, F1Scores]:
    """Score the same predictions at every EUNIS level, rolling labels up."""
    return {
        level: score(
            [legend.roll_up(truth, level) for truth in gold],
            [legend.roll_up(guess, level) for guess in predicted],
        )
        for level in range(1, MAX_LEVEL + 1)
    }


def label_counts_by_level(
    gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]], legend: Legend
) -> dict[int, NDArray[np.float32]]:
    """Return the label counts (see ``label_counts``) at every level of ``legend``."""
    return {
        level: label_counts(
            [legend.roll_up(truth, level) for truth in gold],
            [legend.roll_up(guess, level) for guess in predicted],
        )
        for level in legend.levels
    }
