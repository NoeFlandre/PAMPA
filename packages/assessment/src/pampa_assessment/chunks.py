"""Split a list of work into contiguous chunks and run them in this process or over worker processes.

Used by both raster jobs (``worldcover`` and ``eunis``): each chunk is a contiguous, ordered slice of
the items, so a process reads neighbouring polygons (and so the same raster blocks) together, and the
results come back in the items' order.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

from pampa_common.log import counted

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def parts(count: int, workers: int) -> list[slice]:
    """Split ``count`` items into one contiguous slice per worker, keeping order."""
    size = max(1, -(-count // workers))
    return [slice(start, start + size) for start in range(0, count, size)]


def map_chunks[C, T](work: Callable[[C], list[T]], chunks: list[C], workers: int) -> list[T]:
    """Run ``work`` on each chunk, in this process or over ``workers`` processes; flatten in order.

    The processes start from a fork server, not a fork of this process: polars and GDAL hold threads, which a
    fork can deadlock.
    """
    if workers == 1:
        return _flatten(counted(map(work, chunks), "slices of the places labelled", total=len(chunks)))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        return _flatten(counted(pool.map(work, chunks), "slices of the places labelled", total=len(chunks)))


def _flatten[T](results: Iterable[list[T]]) -> list[T]:
    return [item for result in results for item in result]
