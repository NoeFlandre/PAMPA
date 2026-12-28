"""Score result rows per EUNIS level, on growing prefixes of the sentence order.

Because the order is round-robin across H3 cells, the first 1,000 or 10,000
positions are balanced samples in their own right, so one 100,000-sentence run
also gives the 1,000- and 10,000-sentence scores. The baseline predicts the
most frequent finest-level gold class for every sentence.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

import polars as pl

from pampa_assessment.score.metrics import score_levels

if TYPE_CHECKING:
    from pampa_assessment.legend import Legend

PREFIXES = (1_000, 10_000, 100_000)
# Translated runs are also scored per source language, for the most common ones.
TOP_LANGUAGES = 8


@dataclass(frozen=True)
class Summary:
    """Counts that describe a whole run, kept in its ``summary.json``."""

    sentences: int
    truncated: int
    gold_per_sentence: float
    predicted_per_sentence: float
    baseline_class: str
    baseline_share: float


class ScoreRow(TypedDict):
    """One row of a table of scores: the answers and the one-class baseline, each F1 with its interval."""

    sentences: int
    level: int
    micro_f1: float
    micro_f1_low: float
    micro_f1_high: float
    macro_f1: float
    macro_f1_low: float
    macro_f1_high: float
    baseline_micro_f1: float
    baseline_micro_f1_low: float
    baseline_micro_f1_high: float
    baseline_macro_f1: float
    baseline_macro_f1_low: float
    baseline_macro_f1_high: float
    baseline: str


class LevelRow(ScoreRow):
    """The scores of a set of texts at one level, and how many classes they cover."""

    labels: int


class PrefixRow(LevelRow):
    """The scores of the first ``prefix`` texts of a run at one level: a row of ``llm/metrics.parquet``."""

    prefix: int
    truncated: int


def label_sets(column: pl.Series) -> list[frozenset[str]]:
    """Return each row's labels as a set."""
    return [frozenset(values) for values in column.to_list()]


def _mean_length(column: pl.Series) -> float:
    mean = sum(column.list.len().to_list()) / column.len()
    return cast("float", mean)  # pragma: no mutate (types only)


def most_frequent_gold(results: pl.DataFrame) -> tuple[str, float]:
    """Return the most frequent gold class and the share of sentences that have it."""
    counts: Counter[str] = Counter()
    for labels in label_sets(results["gold_identifiers"]):
        counts.update(labels)
    label, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
    return label, count / results.height


def score_prefixes(
    results: pl.DataFrame,
    legend: Legend,
    prefixes: tuple[int, ...] = PREFIXES,
) -> pl.DataFrame:
    """Return one row per fully covered prefix and level, model and baseline."""
    baseline, _ = most_frequent_gold(results)
    rows = []
    for prefix in prefixes:
        subset = results.filter(pl.col("position") < prefix)
        if subset.height == prefix:
            rows.extend(_score_subset(subset, legend, prefix, baseline))
    return pl.DataFrame(rows)


def _score_subset(subset: pl.DataFrame, legend: Legend, prefix: int, baseline: str) -> list[PrefixRow]:
    truncated = int((subset["parse_error"] == "truncated").sum())
    return [{"prefix": prefix, **row, "truncated": truncated} for row in score_rows(subset, legend, baseline)]


def score_rows(rows: pl.DataFrame, legend: Legend, baseline: str) -> list[LevelRow]:
    """Score ``predicted`` and the one-class baseline against the gold, per level.

    Every F1 comes with its 95% bootstrap interval (see ``metrics.weighted_intervals``).
    """
    gold = label_sets(rows["gold_identifiers"])
    predicted = label_sets(rows["predicted"])
    guesses = [frozenset({baseline})] * rows.height
    model, guess = score_levels(legend, gold, predicted), score_levels(legend, gold, guesses)
    return [
        {
            "sentences": rows.height,
            "level": level,
            "micro_f1": found.scores.micro_f1,
            "micro_f1_low": found.micro.low,
            "micro_f1_high": found.micro.high,
            "macro_f1": found.scores.macro_f1,
            "macro_f1_low": found.macro.low,
            "macro_f1_high": found.macro.high,
            "baseline_micro_f1": guess[level].scores.micro_f1,
            "baseline_micro_f1_low": guess[level].micro.low,
            "baseline_micro_f1_high": guess[level].micro.high,
            "baseline_macro_f1": guess[level].scores.macro_f1,
            "baseline_macro_f1_low": guess[level].macro.low,
            "baseline_macro_f1_high": guess[level].macro.high,
            "baseline": baseline,
            "labels": found.scores.labels,
        }
        for level, found in model.items()
    ]


def summarize(results: pl.DataFrame) -> Summary:
    """Return the run-level counts shown on the dataset card."""
    baseline, share = most_frequent_gold(results)
    return Summary(
        sentences=results.height,
        truncated=int((results["parse_error"] == "truncated").sum()),
        gold_per_sentence=_mean_length(results["gold_identifiers"]),
        predicted_per_sentence=_mean_length(results["predicted"]),
        baseline_class=baseline,
        baseline_share=share,
    )


def top_languages(rows: pl.DataFrame, count: int = TOP_LANGUAGES) -> list[str]:
    """Return the ``count`` most common values of ``language``, ties by name."""
    counts = rows.group_by("language").len()
    ranked = counts.sort(["len", "language"], descending=[True, False])
    languages = ranked.head(count)["language"].to_list()
    return cast("list[str]", languages)  # pragma: no mutate (types only)


def language_scores(rows: pl.DataFrame, legend: Legend, languages: list[str], baseline: str) -> pl.DataFrame:
    """Score the rows of each language, against the whole run's baseline class.

    A language with no rows is left out.
    """
    scored = []
    for language in languages:
        subset = rows.filter(pl.col("language") == language)
        if subset.height:
            scored += [{"language": language, **row} for row in score_rows(subset, legend, baseline)]
    return pl.DataFrame(scored)
