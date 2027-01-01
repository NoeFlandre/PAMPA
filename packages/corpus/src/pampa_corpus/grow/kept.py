"""Read many addresses and keep what they gave in a file, so that a run that starts again goes on."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import counted, say

READERS = 64  # addresses read at once: most wait for a site that is slow or does not answer
SAVED_EVERY = 100
SAVES = 100  # the most in one run: each writes the whole file again


def _apart(urls: Iterable[str]) -> list[str]:
    """``urls`` with those of one site far apart, since a site is asked one address at a time."""
    seen = Counter[str]()

    def turn(url: str) -> int:
        site = url.split("://", 1)[-1].split("/", 1)[0]
        seen[site] += 1
        return seen[site]

    return sorted(urls, key=turn)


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
    known = set(rows["url"])
    left = _apart(url for url in asked if url not in known)
    with ThreadPoolExecutor(READERS) as pool:
        for some in batched(left, max(SAVED_EVERY, len(left) // SAVES), strict=False):
            found = list(counted(pool.map(read, some), f"addresses read for {file.stem}", total=len(some)))
            rows = pl.concat([rows, pl.DataFrame(found, schema=schema, orient="row")])
            parquet.save(file, rows)
    return _told(rows.filter(pl.col("url").is_in(asked)).sort("url"), file.stem)


def _told(rows: pl.DataFrame, name: str) -> pl.DataFrame:
    """``rows``, once it has said how many have each status."""
    for status, count in rows.group_by("text_status").len().sort("text_status").iter_rows():
        say(f"{name}: {count:,} {status}")
    return rows
