"""Change some files of a published folder: a few columns of one, or its files renumbered for new ones."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import parquet
from pampa_common.layout import shard_file

from pampa_corpus.build.write import COMPRESSION


@dataclass(frozen=True)
class Layout:
    """How one folder's files change: Hub copies, rewrites and new files (new name -> old name)."""

    copies: dict[str, str]
    rewrites: dict[str, str]
    added: list[str]
    deletes: list[str]


def _names(folder: str, total: int) -> list[str]:
    """The ``total`` file names of ``folder``."""
    return [f"{folder}/{shard_file(i, total)}" for i in range(total)]


def layout(folder: str, old: list[str], dirty: set[str], new_files: int) -> Layout:
    """``old`` files renumbered for ``new_files`` more: ``dirty`` ones rewritten, the others copied."""
    names = _names(folder, len(old) + new_files)
    renamed = set(zip(names, old, strict=False))
    clean = {(new, was) for new, was in renamed if was not in dirty}
    return Layout(
        copies=dict(sorted(clean - set(zip(old, old, strict=True)))),
        rewrites=dict(sorted(renamed - clean)),
        added=names[len(old) :],
        deletes=sorted(set(old) - set(names)),
    )


def write_columns(path: Path, old: pa.Table, columns: Mapping[str, pl.Series]) -> None:
    """Rewrite the data file at ``path`` (read as ``old``) with ``columns`` replaced, as it was otherwise.

    Each column keeps its type, the file its metadata, row groups and compression.
    """
    table = old
    for name, column in columns.items():
        index = table.schema.get_field_index(name)
        table = table.set_column(index, table.field(name), column.to_arrow().cast(table.field(name).type))
    row_group = pq.ParquetFile(path).metadata.row_group(0).num_rows
    table = table.replace_schema_metadata(old.schema.metadata)
    parquet.save(path, table, row_group_size=row_group, compression=COMPRESSION)
