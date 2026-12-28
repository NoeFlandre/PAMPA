import numpy as np
import pytest

from pampa_assessment.legend import Legend
from pampa_assessment.score import metrics
from pampa_assessment.score.metrics import (
    F1Scores,
    Interval,
    LevelScores,
    bootstrap_draws,
    label_counts,
    score_levels,
    weighted_f1,
    weighted_intervals,
)


def score(gold: list[frozenset[str]], predicted: list[frozenset[str]]) -> F1Scores:
    return metrics.score(label_counts(gold, predicted))


def bootstrap_f1(gold: list[frozenset[str]], predicted: list[frozenset[str]]) -> tuple[Interval, Interval]:
    return weighted_intervals(label_counts(gold, predicted))


def test_score_is_perfect_when_predictions_match() -> None:
    gold = [frozenset({"a"}), frozenset({"a", "b"})]
    result = score(gold, gold)
    assert result.micro_f1 == pytest.approx(1.0)
    assert result.macro_f1 == pytest.approx(1.0)
    assert result.labels == 2


def test_micro_and_macro_differ_with_unbalanced_labels() -> None:
    gold = [frozenset({"common"}), frozenset({"common"}), frozenset({"rare"})]
    predicted = [frozenset({"common"}), frozenset({"common"}), frozenset()]
    result = score(gold, predicted)
    assert result.micro_f1 == pytest.approx(4 / 5)
    assert result.macro_f1 == pytest.approx((1.0 + 0.0) / 2)


def test_score_of_empty_input_is_zero() -> None:
    result = score([], [])
    assert result.micro_f1 == 0.0
    assert result.macro_f1 == 0.0
    assert result.labels == 0


def test_score_levels_rolls_up_before_scoring(legend: Legend) -> None:
    gold = [frozenset({"MA211"})]
    predicted = [frozenset({"MA22"})]
    scores = score_levels(legend, gold, predicted)
    assert scores[1].scores.micro_f1 == pytest.approx(1.0)
    assert scores[3].scores.micro_f1 == pytest.approx(0.0)


def test_bootstrap_interval_of_a_perfect_slice_is_a_point() -> None:
    gold = [frozenset({"a"}), frozenset({"b"}), frozenset({"a", "b"})]

    micro, macro = bootstrap_f1(gold, gold)

    assert (micro.low, micro.high) == (1.0, 1.0)
    assert (macro.low, macro.high) == (1.0, 1.0)


def test_bootstrap_interval_brackets_the_score() -> None:
    gold = [frozenset({"common"})] * 30 + [frozenset({"rare"})] * 10
    predicted = [frozenset({"common"})] * 25 + [frozenset({"rare"})] * 15
    point = score(gold, predicted)

    micro, macro = bootstrap_f1(gold, predicted)

    assert micro.low < point.micro_f1 < micro.high
    assert macro.low < point.macro_f1 < macro.high
    assert micro.low >= 0.0
    assert micro.high <= 1.0


def test_bootstrap_interval_narrows_with_more_texts() -> None:
    def width(copies: int) -> float:
        gold = [frozenset({"a"}), frozenset({"b"})] * copies
        predicted = [frozenset({"a"}), frozenset({"a"})] * copies
        micro, _ = bootstrap_f1(gold, predicted)
        return micro.high - micro.low

    assert width(200) < width(10) / 2


def test_bootstrap_is_reproducible() -> None:
    gold = [frozenset({"a"}), frozenset({"b"}), frozenset({"c"})] * 5
    predicted = [frozenset({"a"}), frozenset({"c"}), frozenset()] * 5

    assert bootstrap_f1(gold, predicted) == bootstrap_f1(gold, predicted)


def test_bootstrap_of_no_texts_is_zero() -> None:
    micro, macro = bootstrap_f1([], [])

    assert (micro.low, micro.high, macro.low, macro.high) == (0.0, 0.0, 0.0, 0.0)


def test_score_levels_gives_each_level_the_scores_and_intervals_of_its_labels(legend: Legend) -> None:
    gold = [frozenset({"MA211"}), frozenset({"URBAN"})] * 5
    predicted = [frozenset({"MA22"}), frozenset({"URBAN"})] * 5

    levels = score_levels(legend, gold, predicted)

    assert sorted(levels) == [1, 2, 3]
    for level, found in levels.items():
        truth = [legend.roll_up(labels, level) for labels in gold]
        guess = [legend.roll_up(labels, level) for labels in predicted]
        assert found == LevelScores(score(truth, guess), *bootstrap_f1(truth, guess))
    # At level 1 both answers are right; at level 3 MA22 misses MA211.
    assert levels[1].micro.low == 1.0
    assert levels[3].micro.high < 1.0


def test_bootstrap_draws_pick_as_many_texts_as_there_are_in_every_resample() -> None:
    draws = np.concatenate(bootstrap_draws(50, 30))

    assert draws.shape == (30, 50)
    np.testing.assert_array_equal(draws.sum(axis=1), 50)


def test_bootstrap_draws_are_made_once_for_tables_of_as_many_texts() -> None:
    assert bootstrap_draws(7) is bootstrap_draws(7)


def test_bootstrap_draws_in_small_batches_cover_every_resample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "BATCH_CELLS", 40)

    assert [len(batch) for batch in bootstrap_draws(10, 9, seed=3)] == [4, 4, 1]


def test_label_counts_mark_each_true_positive_false_positive_and_false_negative_once() -> None:
    counts = label_counts([frozenset({"a", "b"})], [frozenset({"a", "c"})])

    # Labels a, b, c: a found, c guessed wrongly, b missed.
    np.testing.assert_array_equal(counts, [[[1, 0, 0], [0, 0, 1], [0, 1, 0]]])


def test_a_text_weighing_less_than_one_still_scores() -> None:
    counts = label_counts([frozenset({"a"})], [frozenset({"a"})])

    np.testing.assert_array_equal(weighted_f1(counts, np.array([[0.25]], dtype=np.float32)), [[1.0, 1.0]])


def test_the_micro_and_macro_intervals_are_kept_apart() -> None:
    # One text, drawn in every resample: micro F1 2/3, macro F1 (1 + 0) / 2.
    counts = label_counts([frozenset({"a", "b"})], [frozenset({"a"})])

    micro, macro = weighted_intervals(counts, np.ones(1, dtype=np.float32), resamples=10)

    assert (micro.low, micro.high) == pytest.approx((2 / 3, 2 / 3))
    assert (macro.low, macro.high) == pytest.approx((0.5, 0.5))


def test_the_intervals_hold_95_percent_of_the_resamples_each_text_at_its_weight() -> None:
    random = np.random.default_rng(5)
    counts = random.integers(0, 2, size=(40, 3, 4)).astype(np.float32)
    weights = random.random(40).astype(np.float32)

    micro, macro = weighted_intervals(counts, weights, resamples=200, seed=3)

    scores = np.concatenate([weighted_f1(counts, draw * weights) for draw in bootstrap_draws(40, 200, 3)])
    low, high = np.quantile(scores, [0.025, 0.975], axis=0)
    assert (micro.low, macro.low) == pytest.approx(tuple(low))
    assert (micro.high, macro.high) == pytest.approx(tuple(high))
    assert weighted_intervals(counts, weights, resamples=200, seed=4) != (micro, macro)
