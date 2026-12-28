"""The pass marks of a comparison with the published results."""

import math

import numpy as np
import pytest

from pampa_common.marks import Mark, settle, share, vector_marks


@pytest.mark.parametrize(
    ("mark", "line"),
    [
        (Mark("same answers", 0.95, 0.95), "PASS: same answers: 0.9500 (at least 0.95)"),
        (Mark("same answers", 0.9499, 0.95), "FAIL: same answers: 0.9499 (at least 0.95)"),
        (Mark("lowest cosine", math.nan, 0.99), "FAIL: lowest cosine: nan (at least 0.99)"),
        (Mark("same captions", 0.0), "NOTE: same captions: 0.0000"),
    ],
)
def test_a_mark_says_whether_it_passes(mark, line):
    assert mark.line == line


def test_a_share_of_nothing_never_passes():
    assert (share(3, 4), share(0, 0)) == (0.75, 0.0)


def test_vectors_are_compared_row_by_row_whatever_their_length():
    published = np.array([[1, 0], [0, 2]], dtype=np.float16)
    made = np.array([[3, 0], [3, 4]], dtype=np.float16)
    assert [mark.line for mark in vector_marks(published, made)] == [
        "FAIL: lowest cosine with the published vector: 0.8000 (at least 0.99)",
        "FAIL: mean cosine with the published vector: 0.9000 (at least 0.999)",
    ]
    assert all(mark.passes for mark in vector_marks(published, 5 * published))


def test_no_vector_never_passes():
    nothing = np.zeros((0, 2), dtype=np.float32)
    assert not any(mark.passes for mark in vector_marks(nothing, nothing))


def test_every_mark_is_told_before_one_that_fails_ends_the_command(capsys):
    with pytest.raises(SystemExit) as stopped:
        settle(iter([Mark("first", 0.0, 1.0), Mark("second", 1.0, 1.0)]))
    assert stopped.value.code == 1
    out = capsys.readouterr().out
    assert "FAIL: first" in out
    assert "PASS: second" in out


def test_marks_that_all_pass_end_well(capsys):
    settle([Mark("first", 1.0, 1.0), Mark("told", 0.0)])
    assert "NOTE: told" in capsys.readouterr().out
