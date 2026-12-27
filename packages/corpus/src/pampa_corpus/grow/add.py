"""Add the rows of new documents to ``data/``, and leave every published row as it is.

A row goes into the file of its source and language that holds its region, or the one just before it, so that
few files change and a reader still finds a region in few row groups. The other files are not read.

Each file is read again once written: without the new rows it must be the published file, in the same order.
What the models give (translation, labels) stays empty until their jobs run.
"""

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.layout import shard_file

from pampa_corpus.build.assemble import META_COLUMNS
from pampa_corpus.build.write import write_table
from pampa_corpus.tables import LICENSES


def placed(sentences: pl.DataFrame, places: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``sentences`` (``grow.split``) with the ``places`` of their document and their licence.

    ``places`` has one row per document (``build.assemble.doc_meta``). Two documents can share an address: an
    article that two entries of Wikidata name. A sentence whose document has no place is an error.
    """
    rows = sentences.join(
        places.select("doc_key", *META_COLUMNS), on="doc_key", how="left", maintain_order="left"
    )
    if lost := rows.filter(pl.col("polygon_ids").is_null())["doc_key"].unique().sort().to_list():
        raise ValueError(f"{len(lost)} documents have no polygon, such as {lost[0]}")
    return rows.with_columns(license=pl.col("source").replace_strict(LICENSES, return_dtype=pl.String))


def file_of(region: str, firsts: Sequence[str]) -> int:
    """Which file takes the rows of ``region``, given the first region of each file, in order."""
    return max(bisect_right(firsts, region) - 1, 0)


def _merge(old: pl.DataFrame, new: pl.DataFrame, path: Path) -> None:
    """Write ``old`` and ``new`` to ``path`` by region, and check that ``old`` is still there as it was."""
    if new.join(old, on="id", how="semi").height:
        raise ValueError(f"{path}: some new rows have the id of a published one")
    rows = pl.concat([old, new.select(c for c in old.columns if c in new.columns)], how="diagonal")
    write_table(rows.sort("region", maintain_order=True).to_arrow(), path)
    kept = pl.read_parquet(path).join(new, on="id", how="anti", maintain_order="left")
    if not kept.equals(old):
        raise ValueError(f"{path}: the published rows changed")


def _by_file(new: pl.DataFrame, files: Sequence[Path]) -> Iterator[tuple[Path | None, pl.DataFrame]]:
    """The rows of ``new`` for each of ``files`` that takes some, or for none when there is no file."""
    if not files:
        yield None, new
        return
    firsts = [pl.scan_parquet(file).select(pl.col("region").min()).collect().item() for file in files]
    numbers = [file_of(region, firsts) for region in new["region"]]
    for number in sorted(set(numbers)):
        yield files[number], new.filter(pl.Series(numbers) == number)


def add(new: pl.DataFrame, release: Path, out: Path) -> list[Path]:
    """Write to ``out`` the files of ``data/`` that change when ``new`` joins those of ``release``.

    ``release`` holds the files that may change, at least one. A language without a file gets one.
    """
    published = sorted(release.glob("data/*/*/*.parquet"))
    parquet.reads(published)
    empty = pl.read_parquet(published[0], n_rows=0)
    written: list[Path] = []
    for rows in new.partition_by("source", "language", maintain_order=True):
        folder = Path("data", *rows.select("source", "language").row(0))
        for file, part in _by_file(rows, sorted((release / folder).glob("*.parquet"))):
            old = pl.read_parquet(file) if file else empty
            written.append(out / folder / (file.name if file else shard_file(0, 1)))
            _merge(old, part, written[-1])
    return written
