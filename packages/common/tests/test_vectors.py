import numpy as np
import pyarrow as pa
import pytest

from pampa_common import vectors
from pampa_common.vectors import Sums, prefetched, unit_rows, vector_column


@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_rows_get_length_one_and_a_row_of_zeros_stays_zeros(kind):
    made = unit_rows(np.array([[3, 4], [0, 0], [0, -2]], dtype=kind))
    np.testing.assert_allclose(made, [[0.6, 0.8], [0, 0], [0, -1]], rtol=1e-6)
    assert made.dtype == kind


def test_a_vector_column_has_one_list_per_row_in_float16():
    column = vector_column(np.array([[0.5, 1], [2, 3], [4, 5]], np.float32))
    assert column.type == pa.list_(pa.float16(), 2)
    assert column.to_pylist() == [[0.5, 1], [2, 3], [4, 5]]


def test_a_vector_column_can_keep_float32_and_have_no_row():
    column = vector_column(np.zeros((0, 3), np.float32), np.float32)
    assert (column.type, len(column)) == (pa.list_(pa.float32(), 3), 0)


def test_prefetched_keeps_order_whatever_the_lookahead():
    items = list(range(7))
    for ahead in (1, 3, 10):
        assert list(prefetched(lambda x: x * x, items, ahead)) == [x * x for x in items]


def test_prefetched_reads_no_further_than_its_lookahead():
    taken = []

    def items():
        for i in range(6):
            taken.append(i)
            yield i

    loaded = prefetched(str, items(), 2)
    assert next(loaded) == "0"
    assert taken == [0, 1, 2]  # the one given, and two more in the background
    assert list(loaded) == ["1", "2", "3", "4", "5"]


def test_prefetched_looks_one_item_ahead_by_default():
    taken = []
    loaded = prefetched(str, (taken.append(i) or i for i in range(3)))
    assert next(loaded) == "0"
    assert taken == [0, 1]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sums_skip_the_vectors_without_a_row_and_give_a_zero_mean_to_a_row_without_vectors(dtype):
    sums = Sums(3, 1, dtype)
    sums.add(np.array([1, -1, 0, 1]), np.array([[1.0], [100.0], [4.0], [5.0]], np.float16))
    sums.add(np.array([1]), np.array([[3.0]], np.float16))
    assert sums.counts.tolist() == [1, 3, 0]
    means = sums.means()
    assert means.tolist() == [[4.0], [3.0], [0.0]]
    assert means.dtype == dtype


def test_sums_are_in_double_precision_by_default():
    assert Sums(1, 1).totals.dtype == np.float64


def test_the_counts_are_whole_numbers_and_prefetched_uses_few_threads(monkeypatch):
    assert Sums(1, 1).counts.dtype == np.int64
    asked = []
    real = vectors.ThreadPoolExecutor
    monkeypatch.setattr(vectors, "ThreadPoolExecutor", lambda count: asked.append(count) or real(count))
    assert list(prefetched(str, [1], 2)) == ["1"]
    assert asked == [2]
