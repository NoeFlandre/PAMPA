"""The explorers' cache under a crowd. Shared by both Spaces (each links it into its tests/)."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from explorer_base.cache import Kept
from explorer_base.encoder import with_fallback

CROWD = 8


def crowd(ask) -> list:
    """What ``ask`` answers to eight visitors at the same moment."""
    together = threading.Barrier(CROWD)

    def visitor(_: int):
        together.wait()
        return ask()

    with ThreadPoolExecutor(CROWD) as pool:
        return list(pool.map(visitor, range(CROWD)))


def test_a_crowd_that_asks_for_the_same_map_makes_it_once():
    made = []

    def make(size: int) -> int:
        threading.Event().wait(0.05)
        made.append(size)
        return size * 10

    maps = Kept(make, 2)
    assert crowd(lambda: maps(4)) == [40] * CROWD
    assert made == [4]


def test_the_answer_used_longest_ago_goes_first():
    made = []
    maps = Kept(lambda size: made.append(size) or size, 2)
    for size in (1, 2, 1, 3, 1, 2):
        maps(size)
    assert made == [1, 2, 3, 2]


def test_a_kept_answer_does_not_wait_for_one_being_made():
    started, finish = threading.Event(), threading.Event()

    def make(size: int) -> int:
        if size == 6:
            started.set()
            assert finish.wait(5)
        return size

    maps = Kept(make, 2)
    maps(2)
    with ThreadPoolExecutor(1) as pool:
        slow = pool.submit(maps, 6)
        assert started.wait(5)
        assert maps(2) == 2
        assert not slow.done()
        finish.set()
        assert slow.result() == 6


def test_a_failure_is_not_kept():
    answers = iter([ValueError("no"), 5])

    def make() -> int:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    maps = Kept(make, 1)
    with pytest.raises(ValueError, match="no"):
        maps()
    assert maps() == 5


def test_a_crowd_with_no_gpu_loads_the_cpu_model_once():
    loads = []

    def gpu(query: str):
        raise RuntimeError("ZeroGPU quota exceeded")

    def load():
        threading.Event().wait(0.05)
        loads.append(1)
        return str.upper

    encode = with_fallback(gpu, load, lambda message: None)
    assert crowd(lambda: encode("sea")) == ["SEA"] * CROWD
    assert loads == [1]
