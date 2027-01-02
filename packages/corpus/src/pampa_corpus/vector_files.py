"""A folder of vectors, sorted by the region of their texts.

The vectors take most of a download, and a reader often wants those of one place. So each row names its
``region``, as in ``data/``, and the rows of a region follow each other: a filter on ``region`` skips the
others. A text written in more than one region is stored once, under ``SEVERAL``. Those texts come first, so
the reader of a region takes them too with one more piece of a file.

The same vectors always give the same files: in a region, they are in the order of their keys.
"""

import math
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
from pampa_common import harrier
from pampa_common.layout import code_commit, provenance, shard_file
from pampa_common.log import counted
from pampa_common.text_keys import text_key
from pampa_common.vectors import vector_column

from pampa_corpus.build.write import VECTOR_ROW_GROUP, write_table

SEVERAL = "several"  # the region of a text written in more than one
ROWS_PER_FILE = 9 * VECTOR_ROW_GROUP  # about 300 MB


def homes(texts: pl.LazyFrame) -> pl.DataFrame:
    """The distinct ``text`` of ``texts``, as its ``key`` (``text_key``), and its ``region``, sorted."""
    one = pl.col("region").min() == pl.col("region").max()
    region = pl.when(one).then(pl.col("region").min()).otherwise(pl.lit(SEVERAL))
    distinct = texts.drop_nulls("text").group_by("text").agg(region=region)
    found = distinct.select(text_key().alias("key"), "region").collect(engine="streaming")
    return found.sort(pl.col("region") != SEVERAL, "region", "key")


class _Parts:
    """The vectors of each file to write, put aside on the disk in the order they are found."""

    def __init__(self, folder: Path, files: int) -> None:
        self.paths = [folder / f"{i}.bin" for i in range(files)]
        self.rows: list[list[np.ndarray]] = [[] for _ in range(files)]

    def add(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        """Put each of ``vectors`` aside for its row of ``rows``, which are in order."""
        cuts = np.searchsorted(rows, np.arange(1, len(self.paths)) * ROWS_PER_FILE)
        parts = zip(self.paths, self.rows, np.split(rows, cuts), np.split(vectors, cuts), strict=True)
        for path, held, some, theirs in parts:
            held.append(some)
            # It waits in a temporary folder, which no other run reads.
            # ast-grep-ignore: whole-files
            with path.open("ab") as file:
                file.write(theirs.tobytes())

    def take(self, number: int) -> pa.Array:
        """The vectors of the file ``number``, in the order of its rows."""
        order = np.argsort(np.concatenate(self.rows[number]))
        vectors = np.fromfile(self.paths[number], np.float16).reshape(len(order), -1)[order]
        self.paths[number].unlink()
        return vector_column(vectors)


def write(tables: Iterable[pa.Table], texts: pl.DataFrame, key: str, out: Path) -> list[Path]:
    """The vector files of ``texts`` (``homes``) in ``out``, from the ``key`` and ``vector`` of ``tables``.

    The column of keys is named ``key`` in the files. A vector that no text needs is left out, the first one
    of a text is kept, and a text without any is an error. Only one table and one file are in memory at a
    time: the vectors wait on the disk, beside ``out``, where they take 2 kB each.
    """
    footer = provenance(model=harrier.MODEL, model_revision=harrier.REVISION, code_commit=code_commit())
    at = texts.select("key").with_row_index("at")
    waiting = np.ones(texts.height, dtype=bool)
    files = math.ceil(texts.height / ROWS_PER_FILE)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        parts = _Parts(Path(scratch), files)
        for table in tables:
            found = (
                pl.DataFrame(table.select(["key"])).with_row_index("row").join(at, on="key").sort("at", "row")
            )
            found = found.filter(pl.Series(waiting[found["at"]])).unique(
                "at", keep="first", maintain_order=True
            )
            waiting[found["at"]] = False
            column = table.column("vector").combine_chunks()
            vectors = column.values.to_numpy(zero_copy_only=False).reshape(-1, column.type.list_size)
            parts.add(found["at"].to_numpy(), vectors[found["row"]])
        if waiting.any():
            raise RuntimeError(f"{waiting.sum():,} of the {texts.height:,} texts have no vector")
        paths = [out / shard_file(number, files) for number in range(files)]
        for number, path in enumerate(counted(paths, "vector files written")):
            some = texts.slice(number * ROWS_PER_FILE, ROWS_PER_FILE).rename({"key": key}).to_arrow()
            table = some.append_column("vector", parts.take(number)).replace_schema_metadata(footer)
            write_table(table, path, row_group_size=VECTOR_ROW_GROUP)
    return paths
