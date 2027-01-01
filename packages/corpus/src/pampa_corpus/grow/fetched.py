"""The texts of the new places as tables of the dataset, in ``texts/added``.

``grow.reading`` keeps many small files. ``write`` makes three tables of them:

- ``pages``: each web page, with why it has no text when it has none;
- ``articles``: each article of Wikipedia and Wikivoyage with its sections, or why there is none;
- ``known``: the new places of texts that the release already has.

Every address of the lists that was read is there once, and each text keeps the ``polygon_ids`` of its places.
Each page is checked again by ``grow.foreign``: a page can be read before one of its expressions is added.
"""

from collections.abc import Sequence
from itertools import batched
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.failures import CannotRunError
from pampa_common.layout import shard_file
from pampa_common.log import counted

from pampa_corpus.grow.foreign import foreign
from pampa_corpus.grow.reading import FILES, READ

FOLDER = "texts/added"
FILES_PER_SHARD = 64  # about 64,000 articles
_ROWS = 5_000  # in a row group: a reader of a few articles does not load them all


def _owned(pages: pl.DataFrame) -> pl.DataFrame:
    """The ``pages``, without the text of those that are someone else's."""
    found = pages["text"].map_elements(foreign, return_dtype=pl.String)  # skips a page without a text
    return pages.with_columns(
        text=pl.when(found.is_null()).then("text"),
        text_status=pl.when(found.is_null()).then("text_status").otherwise(pl.lit("fetch_error")),
        reason=pl.coalesce(found, "reason"),
    )


def _shards(files: Sequence[Path], listed: pl.DataFrame, out: Path) -> pl.DataFrame:
    """Write the rows of ``files`` with what ``listed`` says of their address; return their status."""
    parts = list(batched(files, FILES_PER_SHARD, strict=False))
    told = []
    for number, part in enumerate(counted(parts, f"tables of {out.name} written")):
        rows = pl.concat(pl.read_parquet(file) for file in part)
        rows = _owned(rows) if out.name == "pages" else rows
        rows = rows.join(listed, on="url", validate="1:1").sort("url")
        parquet.save(out / shard_file(number, len(parts)), rows, row_group_size=_ROWS)
        told.append(rows.select("url", "text_status"))
    return pl.concat(told)


def write(folder: Path, out: Path) -> dict[str, int]:
    """Write the tables of ``folder`` (``grow.listed``) in ``out``, and return their counts."""
    counts: dict[str, int] = {}
    for name in FILES:
        files = sorted((folder / READ / name).glob("*.parquet"))
        if not files:
            raise CannotRunError(f"No {name} were read in {folder}.", "Run gained-read first.")
        table = out / FOLDER / name
        listed = pl.read_parquet(folder / f"{name}.parquet")
        told = _shards(files, listed, table)
        counts[f"{name} with a text"] = told.filter(text_status="success").height
        counts[f"{name} without one"] = told.filter(pl.col("text_status") != "success").height
        counts[f"{name} still to read"] = listed.height - told.height
    known = pl.read_parquet(folder / "known.parquet")
    parquet.save(out / FOLDER / "known" / shard_file(0, 1), known)
    return counts | {"links to known texts": known.height}
