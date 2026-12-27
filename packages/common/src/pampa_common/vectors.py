"""Averages of many vectors by group, for the steps that read more vectors than the memory holds.

`Sums` adds vectors to the row of their group, piece by piece. `prefetched` prepares the next piece in the
background while one is added. Needs numpy, which the packages bring.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, TypeVar

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator


T = TypeVar("T")
R = TypeVar("R")


def prefetched(load: Callable[[T], R], items: Iterable[T], ahead: int = 1) -> Iterator[R]:
    """``load(item)`` for each item, in order, with up to ``ahead`` more loading in the background."""
    with ThreadPoolExecutor(ahead) as pool:
        pending: deque[Future[R]] = deque()
        for item in items:
            pending.append(pool.submit(load, item))
            if len(pending) > ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


class Sums:
    """The sum and the count of the vectors of each of some ``rows``."""

    def __init__(self, rows: int, dims: int, dtype: type[np.floating] = np.float64) -> None:
        self.totals = np.zeros((rows, dims), dtype)
        self.counts = np.zeros(rows, np.int64)

    def add(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        """Add each of ``vectors`` to its row of ``rows``, but not those whose row is negative."""
        kept = np.flatnonzero(rows >= 0)
        for row, at in zip(rows[kept].tolist(), kept.tolist(), strict=True):  # faster than add.at, reduceat
            total = self.totals[row]
            total += vectors[at]
        np.add.at(self.counts, rows[kept], 1)

    def means(self) -> np.ndarray:
        """The mean of each row, zero without a vector. It takes the place of the sums, to spare memory."""
        self.totals /= np.maximum(self.counts, 1)[:, None].astype(self.totals.dtype)
        return self.totals
