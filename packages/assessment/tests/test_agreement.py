"""How far a run is from the published one."""

import polars as pl
import pytest
from pampa_common.marks import Mark

from pampa_assessment.neighbours.agreement import SAME_CLASSES, answer_marks, neighbour_gaps, score_gaps
from support import nearest_by_dot


def _vectors(**vectors: list[float]) -> pl.DataFrame:
    rows = pl.Series(list(vectors.values()), dtype=pl.Array(pl.Float32, 2))
    return pl.DataFrame({"id": list(vectors), "vector": rows})


TRAIN = _vectors(a=[1.0, 0.0], b=[0.8, 0.6], c=[0.0, 1.0])
TEST = _vectors(q=[1.0, 0.0], r=[0.0, 1.0])


def _published(q: list[str], r: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"id": ["q", "r"], "neighbours": [q, r], "similarities": [[0.99, 0.75], [1.0, 0.6]]})


def test_the_same_neighbours_are_all_found_again_with_their_similarity_gaps() -> None:
    gaps = neighbour_gaps(TRAIN, TEST, _published(["a", "b"], ["c", "b"]), nearest_by_dot)

    assert gaps == {
        "test_texts": 2,
        "neighbours": 4,
        "found_again": 1.0,
        "similarity_gap_mean": pytest.approx((0.01 + 0.05) / 4, abs=1e-6),
        "similarity_gap_max": pytest.approx(0.05, abs=1e-6),
    }


def test_another_neighbour_lowers_the_share_found_again() -> None:
    gaps = neighbour_gaps(TRAIN, TEST, _published(["a", "c"], ["c", "b"]), nearest_by_dot)

    assert (gaps["neighbours"], gaps["found_again"]) == (4, 0.75)


def test_a_part_of_the_vectors_compares_only_the_neighbours_in_it() -> None:
    # r has one published neighbour among the training texts, so only its nearest one counts. s has none.
    test = pl.concat([TEST, _vectors(s=[1.0, 0.0])])

    gaps = neighbour_gaps(TRAIN, test, _published(["a", "b"], ["c", "elsewhere"]), nearest_by_dot)

    assert (gaps["test_texts"], gaps["neighbours"], gaps["found_again"]) == (2, 3, 1.0)


def test_score_gaps_are_the_run_minus_the_published_scores_per_k_and_level() -> None:
    published = pl.DataFrame(
        {"k": [5, 1], "level": [1, 1], "micro_f1": [0.5, 0.25], "macro_f1": [0.5, 0.5], "baseline": "URBAN"}
    )
    ours = published.with_columns(pl.col("micro_f1") + 0.125).reverse()

    assert score_gaps(ours, published).to_dict(as_series=False) == {
        "k": [1, 5],
        "level": [1, 1],
        "micro_f1": [0.125, 0.125],
        "macro_f1": [0.0, 0.0],
    }


def test_answers_count_as_the_same_by_their_classes_not_their_words() -> None:
    published = pl.DataFrame(
        {
            "id": ["a", "b", "c", "other"],
            "predicted": [["MA2"], ["R1", "R2"], [], ["MA2"]],
            "raw_output": ["MA2", "R1 R2", "?", "MA2"],
        }
    )
    ours = published.head(2).with_columns(raw_output=pl.Series(["it is MA2", "R1 R2"]))
    marks = answer_marks(published.select("id").head(3), ours, published.lazy())
    assert marks == [
        Mark("texts answered", 2 / 3, at_least=1.0),
        Mark("answers with the published classes", 1.0, at_least=SAME_CLASSES),
        Mark("answers with the published words", 0.5),
    ]
    assert [mark.passes for mark in marks] == [False, True, True]
