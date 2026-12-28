"""Reads of many files at once that say how many are done, once a minute (`pampa_common.log.Count`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pampa_common.log import Count

from pampa_photos import hub

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyarrow as pa


def each[T](
    paths: list[str], one: Callable[[str], T], workers: int = hub.READ_WORKERS, *, name: str
) -> list[T]:
    """`hub.each`, with the files called `name` in the log."""
    count = Count(name, len(paths))

    def counted(path: str) -> T:
        found = one(path)
        count.add()
        return found

    found = hub.each(paths, counted, workers)
    count.finish()
    return found


def read_each(
    fs: hub.HubFs,
    paths: list[str],
    columns: list[str] | None = None,
    workers: int = hub.READ_WORKERS,
    revision: hub.Revision | None = None,
    *,
    name: str,
) -> list[pa.Table]:
    """`hub.read_each`, with the files called `name` in the log."""

    def read(path: str) -> pa.Table:
        return hub.read_columns(fs, path, columns, revision)

    return each(paths, read, workers, name=name)
