"""Large made-up tables, for the heavy steps that ``limits`` watches.

Their values come from small pools, so the files stay small on the disk. In memory they take the same room as
the real ones.
"""

from collections.abc import Iterator
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from pampa_common.countries import Borders, borders_from
from pampa_common.files import save
from pampa_common.vectors import unit_rows

N = pl.col("n")  # the number of a row
POOL = 8192  # different vectors
REPEATED = 128  # different vectors in a page of a file, which its compression finds again
PAGE = 4096  # vectors in a page of 1,024 dimensions
PAGE_BYTES = 1 << 23
GROUP = 20_000  # rows of a row group, as in the datasets
ENDINGS = pl.Series([f" near river {i}, where the fields meet the old forest." * 3 for i in range(200)])


def numbered(count: int, size: int) -> Iterator[tuple[int, pl.DataFrame]]:
    """The numbers up to ``count`` in frames of ``size`` rows (``n``), each with its own number."""
    for file, start in enumerate(range(0, count, size)):
        yield file, pl.DataFrame({"n": pl.int_range(start, min(start + size, count), eager=True)})


def _placed(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write(rows: pl.DataFrame, path: Path) -> None:
    """Write a table, and create its folder."""
    save(_placed(path), rows.write_parquet)


def text(start: str) -> pl.Expr:
    """A text of about 170 characters for each number, different for each ``start``."""
    return pl.format("{} {}{}", pl.lit(start), N, pl.lit(ENDINGS).gather(N % len(ENDINGS)))


@cache
def _pool(dims: int) -> np.ndarray:
    drawn = np.random.default_rng(0).normal(size=(POOL, dims)).astype(np.float32)
    return unit_rows(drawn).astype(np.float16)


def write_vectors(keys: pl.DataFrame, path: Path, dims: int) -> None:
    """Write ``keys`` with a unit ``vector`` of ``dims`` float16 for each row, as the datasets store them."""
    rows = np.arange(keys.height)
    vectors = _pool(dims)[(rows // PAGE * REPEATED + rows % REPEATED) % POOL]
    table = keys.with_columns(vector=pl.Series(vectors))
    save(_placed(path), table.write_parquet, row_group_size=GROUP, data_page_size=PAGE_BYTES)


def rows_in(path: Path) -> int:
    """The number of rows of a table, without reading them."""
    return int(pl.scan_parquet(path).select(pl.len()).collect().item())


@cache
def world() -> Borders:
    """One country that covers the world: the real borders are a download."""
    square = [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]]
    properties = {"ADMIN": "Testland", "CONTINENT": "Europe"}
    return borders_from([{"properties": properties, "geometry": {"type": "Polygon", "coordinates": square}}])
