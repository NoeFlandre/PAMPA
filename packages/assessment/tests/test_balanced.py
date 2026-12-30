"""Two groups of sentences scored on the cells both hold, at one class mix."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from pampa_assessment.score.balanced import (
    BALANCED,
    balanced_gap,
    balanced_scores,
    mix_weights,
    read_balanced,
    write_balanced,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.legend import Legend


def test_both_groups_are_weighted_to_the_mix_of_the_two_together() -> None:
    first, second = mix_weights([["a", "a", "b"], ["a", "b", "b", "c"]])

    np.testing.assert_allclose(first, [0.75, 0.75, 1.5])
    np.testing.assert_allclose(second, [1.5, 0.75, 0.75, 0.0])
    # Each group now holds a and b in equal weight, and c, which one group lacks, weighs nothing.
    assert first[:2].sum() == first[2:].sum() == second[:1].sum() == second[1:3].sum()


def group(cells: list[str], gold: list[str], predicted: list[str]) -> pl.DataFrame:
    """Return answers of one text per cell, each with one true and one predicted class."""
    return pl.DataFrame(
        {"cell": cells, "gold_identifiers": [[g] for g in gold], "predicted": [[p] for p in predicted]}
    )


def test_each_group_is_scored_on_the_shared_cells_at_one_mix(legend: Legend) -> None:
    first = group(["c1", "c2", "c3"], ["URBAN", "MA2", "MA2"], ["URBAN", "URBAN", "MA2"])
    second = group(["c1", "c2", "c9"], ["MA2", "URBAN", "URBAN"], ["MA2", "URBAN", "URBAN"])

    one, two = (table.to_dicts()[0] for table in balanced_scores(first, second, legend))

    assert (one["cells"], one["sentences"], two["sentences"]) == (2, 2, 2)
    assert (one["sentences_weighted"], two["sentences_weighted"]) == (2, 2)
    assert one["micro_f1"] == pytest.approx(0.5)
    assert two["micro_f1"] == 1.0
    assert two["micro_f1_low"] <= two["micro_f1"] <= two["micro_f1_high"]
    assert one["baseline"] == two["baseline"] == "MA2"
    assert one["baseline_micro_f1"] == pytest.approx(0.5)


def test_the_scores_are_written_read_back_and_replaced(tmp_path: Path) -> None:
    assert read_balanced(tmp_path) is None
    for score in (0.5, 0.25):
        written = pl.DataFrame({"level": [1], "micro_f1": [score]})
        assert write_balanced(tmp_path, written) == tmp_path / BALANCED
        scores = read_balanced(tmp_path)
        assert scores is not None
        assert scores.equals(written)


def test_a_class_set_one_group_lacks_weighs_nothing_and_counts_no_text(legend: Legend) -> None:
    first = group(["c1", "c2"], ["URBAN", "MA2"], ["URBAN", "URBAN"])
    second = group(["c1", "c2"], ["URBAN", "URBAN"], ["URBAN", "URBAN"])

    one, two = (table.to_dicts()[0] for table in balanced_scores(first, second, legend))

    assert one["level"] == two["level"] == 1
    assert (one["sentences"], one["sentences_weighted"]) == (2, 1)
    assert one["baseline"] == "URBAN"
    assert one["micro_f1"] == 1.0


def test_the_majority_is_the_class_with_the_most_weight_not_the_most_texts(legend: Legend) -> None:
    first = group(["c1", "c1", "c1", "c2"], ["MA2", "MA2", "MA2", "URBAN"], ["MA2"] * 4)
    second = group(["c1"] + ["c2"] * 5, ["MA2"] + ["URBAN"] * 5, ["MA2"] * 6)

    one, two = (table.to_dicts()[0] for table in balanced_scores(first, second, legend))

    # MA2 has the most texts in the first group, but URBAN holds 6 of the 10 texts in all.
    assert one["baseline"] == two["baseline"] == "URBAN"


def test_a_text_that_weighs_nothing_changes_neither_the_scores_nor_their_intervals(legend: Legend) -> None:
    first = group(["c1"] * 21, ["URBAN"] * 20 + ["MA2"], ["URBAN"] * 21)
    second = group(["c1"], ["URBAN"], ["URBAN"])

    one, _ = (table.to_dicts()[0] for table in balanced_scores(first, second, legend))

    ends = ("", "_low", "_high")
    assert [one[f"{metric}_f1{end}"] for metric in ("micro", "macro") for end in ends] == [1.0] * 6


def test_the_gap_is_the_second_group_minus_the_first_at_the_mix_of_the_balanced_scores(
    legend: Legend,
) -> None:
    first = group(["c1", "c2", "c3"], ["URBAN", "MA2", "MA2"], ["URBAN", "URBAN", "MA2"])
    second = group(["c1", "c2", "c9"], ["MA2", "URBAN", "URBAN"], ["MA2", "URBAN", "URBAN"])

    gap = balanced_gap(first, second, legend)

    one, two = (table.to_dicts()[0] for table in balanced_scores(first, second, legend))
    assert (gap["cells"], gap["reference_texts"], gap["texts"]) == (2, 2, 2)
    assert (gap["reference_f1"], gap["micro_f1"]) == (one["micro_f1"], two["micro_f1"])
    assert gap["gap"] == pytest.approx(0.5)
    assert gap["gap_low"] <= gap["gap"] <= gap["gap_high"]


def test_the_interval_of_the_gap_draws_the_texts_of_each_group_on_their_own(legend: Legend) -> None:
    half = group(["c1"] * 40, ["URBAN"] * 40, ["URBAN", "MA2"] * 20)

    gap = balanced_gap(half, half, legend)

    # The same draws for both groups would give a gap of 0 every time. Two groups of 40 texts that are half
    # right have a standard error of 0.11, so an interval of about 0.22 on each side.
    assert gap["gap"] == 0.0
    assert gap["gap_low"] == pytest.approx(-0.22, abs=0.03)
    assert gap["gap_high"] == pytest.approx(0.22, abs=0.03)
