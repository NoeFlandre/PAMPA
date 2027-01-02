"""Packed files: the rows of consecutive shards in one Parquet file, named after the range it covers.

The steps write one file per photo shard (`shard-NNNNN.parquet`). The dataset holds small files folded into
packs, `shards-AAAAA-BBBBB.parquet`: files of at most 40 MB that hold the rows of shards AAAAA to BBBBB, each
row with its photo shard in a `shard` column, written as in the index: `<source>/shard-NNNNN.parquet`. A step
treats a shard as done when any file covers it, and only works on single files, so it never reads a pack.
The index alone counts parts of its own table (`part-NNNNN.parquet`).

Files that always go together are a family: the captions of a model and their embeddings, the photo embeddings
and their scores. A family is packed with the same ranges in every folder, so its files keep matching names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import pyarrow as pa

_NAME = re.compile(r"^(shard|part)(s?)-(\d{5})(?:-(\d{5}))?\.parquet$")


@dataclass(frozen=True)
class Covered:
    """What one file name covers: its unit (shard or part), and the first and last numbers."""

    unit: str
    first: int
    last: int
    packed: bool

    def names(self) -> list[str]:
        """The single file names this file covers."""
        return [f"{self.unit}-{n:05d}.parquet" for n in range(self.first, self.last + 1)]


def parse(name: str) -> Covered | None:
    """What the file `name` covers, or None for a name that is neither a single file nor a pack."""
    match = _NAME.match(name)
    if match is None:
        return None
    unit, plural, first, last = match.groups()
    if bool(plural) != (last is not None):
        return None
    start = int(first)
    return Covered(unit, start, int(last) if last else start, packed=bool(plural))


def is_single(path: str) -> bool:
    """Whether the file at `path` holds one shard (or part), not a pack."""
    covered = parse(Path(path).name)
    return covered is not None and not covered.packed


def done_names(paths: Iterable[str]) -> set[str]:
    """The single file names covered by `paths`: a single file covers itself, a pack its range."""
    names: set[str] = set()
    for path in paths:
        covered = parse(Path(path).name)
        if covered is not None:
            names.update(covered.names())
    return names


def expand(paths: Iterable[str]) -> set[str]:
    """`paths` with every pack replaced by the single files it covers, in the same folder."""
    out: set[str] = set()
    for path in paths:
        folder, _, name = path.rpartition("/")
        covered = parse(name)
        names = covered.names() if covered is not None else [name]
        out.update(f"{folder}/{n}" if folder else n for n in names)
    return out


_SHARD = r"([^/]+)/shard-(\d{5})\.parquet$"  # the source and number of a `shard` value, with or without data/


def split_offsets(sizes: Sequence[int], budget: int) -> list[tuple[int, int]]:
    """(start, length) of consecutive pieces. An item joins a piece while the piece stays within `budget`.

    A new piece starts when the next item would overflow the budget. An item bigger than the budget is a piece
    of its own. The last piece may be short.
    """
    pieces: list[tuple[int, int]] = []
    start = total = 0
    for i, size in enumerate(sizes):
        if i > start and total + size > budget:
            pieces.append((start, i - start))
            start, total = i, 0
        total += size
    if start < len(sizes):
        pieces.append((start, len(sizes) - start))
    return pieces


def pack(table: pa.Table, max_rows: int) -> list[tuple[str, pa.Table]]:
    """`table` cut into packs of whole shards of at most `max_rows` rows (unless one shard has more).

    Each row names its photo shard in `shard`. Returns (`<source>/shards-AAAAA-BBBBB.parquet`, rows) per pack,
    by source then shard number, the rows of a pack ordered by shard number then photo_id.
    """
    keys = pl.DataFrame(table.select(["shard", "photo_id"]))
    order = (
        keys.with_row_index("row")
        .with_columns(
            source=pl.col("shard").str.extract(_SHARD, 1),
            number=pl.col("shard").str.extract(_SHARD, 2).cast(pl.Int32),
        )
        .sort("source", "number", "photo_id")
    )
    ordered = table.take(order["row"].to_arrow())
    packs: list[tuple[str, pa.Table]] = []
    offset = 0
    for (source,), rows in order.group_by("source", maintain_order=True):
        shards = rows.group_by("number", maintain_order=True).len()
        numbers, sizes = shards["number"].to_list(), shards["len"].to_list()
        for first, count in split_offsets(sizes, max_rows):
            length = sum(sizes[first : first + count])
            name = f"{source}/shards-{numbers[first]:05d}-{numbers[first + count - 1]:05d}.parquet"
            packs.append((name, ordered.slice(offset, length)))
            offset += length
    return packs
