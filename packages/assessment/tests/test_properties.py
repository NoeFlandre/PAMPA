"""Properties of the core logic, checked on many generated inputs (Hypothesis) rather than a few examples.

Each test states a rule that must hold for any input: the seeded keys and the round-robin order, the F1
scores and their bootstrap, the answer parser, the KNN vote and the test area.
"""

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from pampa_assessment.answer.parsing import parse_prediction
from pampa_assessment.identifiers import Cell
from pampa_assessment.neighbours.knn import choose_test_area, vote
from pampa_assessment.prepare.sampling import round_robin, stable_key
from pampa_assessment.score import metrics
from support import counted_scores

LABELS = st.sampled_from(["MA2", "MA21", "MA211", "T1", "T12", "URBAN"])
label_sets = st.frozensets(LABELS, max_size=3)
pairs = st.lists(st.tuples(label_sets, label_sets), max_size=40)
seeds = st.integers(0, 2**31)


# --- The seeded order -----------------------------------------------------------


@given(seeds, st.text())
def test_a_stable_key_is_the_same_64_bit_number_on_every_call(seed, value):
    key = stable_key(seed, value)
    assert 0 <= key < 2**64
    assert key == stable_key(seed, value)


@st.composite
def pools(draw: st.DrawFn) -> pl.DataFrame:
    cells = draw(st.lists(st.sampled_from([f"c{i}" for i in range(8)]), min_size=1, max_size=60))
    return pl.DataFrame({"id": [f"s{i}" for i in range(len(cells))], "cell": cells})


@given(pools(), seeds, st.randoms())
def test_the_order_is_one_position_per_sentence_whatever_the_input_order(pool, seed, random):
    order = round_robin(pool, seed)
    assert sorted(order["position"]) == list(range(pool.height))
    shuffled = pool.sample(fraction=1.0, shuffle=True, seed=random.randint(0, 2**31))
    assert round_robin(shuffled, seed).sort("position").equals(order.sort("position"))


@given(pools(), seeds)
def test_every_prefix_of_the_order_is_balanced_across_cells(pool, seed):
    order = round_robin(pool, seed).sort("position")
    sizes = pool.group_by("cell").len()
    for end in range(1, order.height + 1):
        taken = order.head(end).group_by("cell").len().rename({"len": "taken"})
        counts = sizes.join(taken, on="cell", how="left").fill_null(0)
        # A cell that still has sentences left is at most one behind any other cell.
        open_cells = counts.filter(pl.col("taken") < pl.col("len"))
        if open_cells.height:
            assert counts["taken"].max() - open_cells["taken"].min() <= 1


# --- Scores ---------------------------------------------------------------------


@given(pairs)
def test_f1_scores_are_shares_and_do_not_care_which_side_is_gold(rows):
    gold, predicted = [g for g, _ in rows], [p for _, p in rows]
    scores = metrics.score(metrics.label_counts(gold, predicted))
    assert 0 <= scores.micro_f1 <= 1
    assert 0 <= scores.macro_f1 <= 1
    assert scores == metrics.score(metrics.label_counts(predicted, gold))


@given(pairs)
def test_scores_are_what_counting_text_by_text_gives(rows):
    gold, predicted = [g for g, _ in rows], [p for _, p in rows]
    fast, slow = metrics.score(metrics.label_counts(gold, predicted)), counted_scores(gold, predicted)
    np.testing.assert_allclose([fast.micro_f1, fast.macro_f1], [slow.micro_f1, slow.macro_f1], atol=1e-12)
    assert fast.labels == slow.labels


@given(st.lists(label_sets.filter(bool), min_size=1, max_size=40))
def test_perfect_answers_score_one(gold):
    assert metrics.score(metrics.label_counts(gold, gold)) == metrics.F1Scores(
        1.0, 1.0, len(set().union(*gold))
    )


@settings(deadline=None)
@given(pairs)
def test_bootstrap_intervals_are_shares_in_order(rows):
    gold, predicted = [g for g, _ in rows], [p for _, p in rows]
    for interval in metrics.weighted_intervals(metrics.label_counts(gold, predicted), resamples=50):
        assert 0 <= interval.low <= interval.high <= 1


@settings(deadline=None)
@given(st.lists(st.tuples(label_sets, label_sets), min_size=1, max_size=30), seeds, st.integers(1, 20))
def test_the_vectorised_resamples_score_as_counting_does_on_each_draw(rows, seed, draws):
    """Differential: the bootstrap's numpy scoring of a draw against ``counted_scores`` on the same texts."""
    gold, predicted = [g for g, _ in rows], [p for _, p in rows]
    resampled = metrics.resample_weights(np.random.default_rng(seed), draws, len(rows))
    fast = metrics.weighted_f1(metrics.label_counts(gold, predicted), resampled)
    picks = np.random.default_rng(seed).integers(0, len(rows), size=(draws, len(rows)))
    for draw, chosen in zip(fast, picks, strict=True):
        slow = counted_scores([gold[i] for i in chosen], [predicted[i] for i in chosen])
        np.testing.assert_allclose(draw, [slow.micro_f1, slow.macro_f1], atol=1e-6)


# --- Answers, the KNN vote and the test area -----------------------------------


@given(st.lists(LABELS), st.lists(st.sampled_from(["X9", "foo"])), st.text(alphabet="abc \n"))
def test_the_last_final_line_gives_its_valid_labels_once_in_order(labels, unknown, thinking):
    valid = frozenset(["MA2", "MA21", "MA211", "T1", "T12", "URBAN"])
    answer = f"{thinking}FINAL: draft</think>Reasoning.\nFINAL: {', '.join([*labels, *unknown])}"
    prediction = parse_prediction(answer, valid)
    assert prediction.identifiers == tuple(dict.fromkeys(labels))
    assert prediction.invalid == tuple(dict.fromkeys(unknown))
    assert prediction.error is None


@given(st.lists(st.lists(LABELS, min_size=1, max_size=3), min_size=1, max_size=15), st.floats(0.01, 1.0))
def test_the_vote_keeps_the_classes_enough_neighbours_hold_else_the_most_held(neighbours, share):
    chosen = vote(neighbours, share)
    holders = {
        label: sum(label in set(n) for n in neighbours) for label in {x for n in neighbours for x in n}
    }
    enough = sorted(label for label, count in holders.items() if count >= share * len(neighbours))
    assert chosen == (enough or [max(sorted(holders), key=holders.__getitem__)])


@given(st.lists(st.text(min_size=1).map(Cell), max_size=30), seeds, st.floats(0.0, 1.0), st.randoms())
def test_the_test_area_is_a_seeded_share_of_the_parents_whatever_their_order(parents, seed, share, random):
    area = choose_test_area(parents, seed, share)
    assert area <= set(parents)
    assert len(area) == round(len(set(parents)) * share)
    shuffled = random.sample(parents, len(parents))
    assert choose_test_area(shuffled, seed, share) == area
