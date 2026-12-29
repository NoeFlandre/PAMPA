"""Two sets of answers to the same texts, and the interval of their difference."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from pampa_assessment.score.metrics import bootstrap_draws, weighted_f1
from pampa_assessment.score.paired import paired_bootstrap, paired_scores

if TYPE_CHECKING:
    from pampa_assessment.legend import Legend

GOLD = [["URBAN"], ["MA211"]] * 10


def answers(predicted: list[list[str]]) -> pl.DataFrame:
    """One answer per text of ``GOLD``."""
    ids = [f"t{i}" for i in range(len(GOLD))]
    return pl.DataFrame({"id": ids, "gold_identifiers": GOLD, "predicted": predicted})


def test_the_first_answers_are_compared_with_the_second_at_every_level(legend: Legend) -> None:
    table = paired_scores(answers(GOLD), answers([["URBAN"]] * 20), legend)

    assert table.select("level", "metric").rows() == [
        (level, metric) for level in (1, 2, 3) for metric in ("micro_f1", "macro_f1")
    ]
    row = table.row(0, named=True)
    assert (row["texts"], row["ours"], row["theirs"]) == (20, 1.0, 0.5)
    assert row["gap"] == pytest.approx(0.5)
    assert 0 < row["gap_low"] < row["gap"] < row["gap_high"] < 1
    # Macro F1: one class at 2/3 and one at 0.
    assert table["theirs"][1] == pytest.approx(1 / 3)


def test_the_order_of_the_answers_does_not_matter(legend: Legend) -> None:
    ours, theirs = answers(GOLD), answers([["URBAN"]] * 20)
    assert paired_scores(ours.reverse(), theirs, legend).equals(paired_scores(ours, theirs, legend))


def test_answers_on_other_texts_are_refused(legend: Legend) -> None:
    with pytest.raises(ValueError, match="same texts"):
        paired_scores(answers(GOLD), answers(GOLD).head(3), legend)


def test_the_interval_of_a_difference_holds_95_percent_of_the_resamples() -> None:
    """60 right answers of 100 against none: the share right varies as a binomial, 1.96 deviations a side."""
    right = np.arange(100) < 60
    ours = np.stack([right, ~right, ~right], axis=1)[:, :, None].astype(np.float32)
    theirs = np.broadcast_to(np.array([[0], [1], [1]], np.float32), ours.shape)
    point, low, high = paired_bootstrap(ours, theirs)
    np.testing.assert_allclose(point, [[0.6, 0.6], [0, 0]], atol=1e-6)
    side = 1.96 * math.sqrt(0.6 * 0.4 / 100)
    np.testing.assert_allclose([low, high], [[0.6 - side] * 2, [0.6 + side] * 2], atol=0.015)


def test_the_interval_of_a_difference_holds_95_percent_of_the_shared_resamples() -> None:
    random = np.random.default_rng(5)
    ours, theirs = random.integers(0, 2, size=(2, 30, 3, 4)).astype(np.float32)

    _, low, high = paired_bootstrap(ours, theirs)

    gaps = np.concatenate(
        [weighted_f1(ours, draw) - weighted_f1(theirs, draw) for draw in bootstrap_draws(30)]
    )
    np.testing.assert_allclose([low, high], np.quantile(gaps, [0.025, 0.975], axis=0))
