"""Work split into chunks, in this process or over several."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Self

import pytest

from pampa_assessment import chunks

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator


@pytest.mark.parametrize(
    ("count", "workers", "sizes"),
    [(10, 3, [4, 4, 2]), (8, 4, [2, 2, 2, 2]), (3, 8, [1, 1, 1]), (5, 1, [5]), (0, 4, [])],
)
def test_each_worker_gets_one_slice_and_none_is_left_out(count: int, workers: int, sizes: list[int]) -> None:
    items = list(range(count))

    slices = [items[part] for part in chunks.parts(count, workers)]

    assert [len(part) for part in slices] == sizes
    assert [item for part in slices for item in part] == items


class _Pool:
    """A pool of processes that only notes how it was asked for, and works in this process."""

    asked: list[tuple[int, str]]

    def __init__(self, workers: int, *, mp_context: Any) -> None:
        self.asked.append((workers, mp_context.get_start_method()))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def map(self, work: Callable[[int], list[int]], items: Iterable[int]) -> Iterator[list[int]]:
        return map(work, items)


@pytest.fixture
def pools(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, str]]:
    """The pools that were started: how many workers, and how each one starts."""
    monkeypatch.setattr(_Pool, "asked", [], raising=False)
    monkeypatch.setattr(chunks, "ProcessPoolExecutor", _Pool)
    return _Pool.asked


def test_one_worker_is_this_process(pools: list[tuple[int, str]]) -> None:
    assert chunks.map_chunks(lambda item: [item, os.getpid()], [1, 2], 1) == [1, os.getpid(), 2, os.getpid()]
    assert pools == []


def test_several_workers_start_from_a_fork_server(pools: list[tuple[int, str]]) -> None:
    assert chunks.map_chunks(lambda item: [item, -item], [1, 2, 3], 2) == [1, -1, 2, -2, 3, -3]
    assert pools == [(2, "forkserver")]
