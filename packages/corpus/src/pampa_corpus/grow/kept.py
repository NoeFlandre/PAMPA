"""Read many addresses and keep what they gave in a file, so that a run that starts again goes on."""

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import counted, say

READERS = 16  # addresses read at once
SAVED_EVERY = 100


def kept[T: tuple[object, ...]](
    file: Path,
    urls: Iterable[str],
    schema: Mapping[str, pl.DataType | type[pl.DataType]],
    read: Callable[[str], T],
) -> pl.DataFrame:
    """The row that ``read`` gives for each of ``urls``, by ``url``. Those of ``file`` are not read again.

    ``schema`` has a ``url`` and a ``text_status``.
    """
    asked = sorted(set(urls))
    rows = pl.read_parquet(file) if file.exists() else pl.DataFrame(schema=schema)
    left = [url for url in asked if url not in set(rows["url"])]
    with ThreadPoolExecutor(READERS) as pool:
        for some in batched(left, SAVED_EVERY, strict=False):
            found = list(counted(pool.map(read, some), f"addresses read for {file.stem}", total=len(some)))
            rows = pl.concat([rows, pl.DataFrame(found, schema=schema, orient="row")])
            parquet.save(file, rows)
    return _told(rows.filter(pl.col("url").is_in(asked)).sort("url"), file.stem)


def _told(rows: pl.DataFrame, name: str) -> pl.DataFrame:
    """``rows``, once it has said how many have each status."""
    for status, count in rows.group_by("text_status").len().sort("text_status").iter_rows():
        say(f"{name}: {count:,} {status}")
    return rows
