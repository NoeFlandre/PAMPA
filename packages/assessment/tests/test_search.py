"""The CPU search against a plain dot product and a full sort."""

import numpy as np
import pytest

from pampa_assessment.neighbours import search
from pampa_assessment.neighbours.search import CpuNearest
from support import nearest_by_dot


def _unit(count: int, seed: int) -> np.ndarray:
    vectors = np.random.default_rng(seed).standard_normal((count, 16), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.mark.parametrize("queries", [1, 7, 8, 20])
def test_the_cpu_search_finds_the_keys_a_full_sort_finds(
    queries: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search, "CPU_QUERY_CHUNK", 8)
    asked, keys = _unit(queries, 1), _unit(300, 2)

    found, similarities = CpuNearest()(asked, keys, 10)

    expected, expected_similarities = nearest_by_dot(asked, keys, 10)
    assert found.tolist() == expected.tolist()
    assert similarities == pytest.approx(expected_similarities, abs=1e-6)


def test_the_cpu_search_gives_a_tie_to_the_earlier_key() -> None:
    near, far = [1.0, 0.0], [0.0, 1.0]
    keys = np.array([far, near, near, far, near], dtype=np.float32)

    found, similarities = CpuNearest()(np.array([near], dtype=np.float32), keys, 2)

    assert found.tolist() == [[1, 2]]
    assert similarities.tolist() == [[1.0, 1.0]]
    assert CpuNearest()(np.array([near], dtype=np.float32), keys, 5)[0].tolist() == [[1, 2, 4, 0, 3]]


def test_the_cpu_search_scores_stored_half_precision_vectors_in_single_precision() -> None:
    asked, keys = _unit(5, 3).astype(np.float16), _unit(50, 4).astype(np.float16)

    _, similarities = CpuNearest()(asked, keys, 3)

    exact = np.sort(asked.astype(np.float64) @ keys.astype(np.float64).T, axis=1)[:, ::-1][:, :3]
    assert similarities.dtype == np.float32
    assert np.abs(similarities - exact).max() < 1e-6
