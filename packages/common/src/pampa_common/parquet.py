"""The one way to write a Parquet file: whole or not at all, and it says what made it.

``save(path, table)`` takes a Polars frame, a Polars query or an Arrow table. ``writer(path, schema)`` is for
a table too large for the memory. ``footer(file)`` reads back what a file says of itself. The lint rule
``one-way-to-write-parquet`` (``.github/rules``) refuses any other way.

The facts are those of ``pampa_common.made_by``, in the footer of the file, so they stay with the data
wherever it is copied. No reader sees them as a column, and two files with the same rows compare equal.

A step that reads files another step wrote on this machine calls ``reads`` on them: their inputs become
its own.

It needs Polars, and PyArrow for an Arrow table.
"""

from __future__ import annotations

import io
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import polars as pl

from pampa_common import made_by
from pampa_common.files import replacing

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

_ARROW = "ARROW:schema"  # how Arrow keeps its own types, no fact of ours


def footer(file: Path | bytes | BinaryIO) -> dict[str, str]:
    """What the footer of a Parquet file says, without the schema that Arrow keeps there."""
    source = io.BytesIO(file) if isinstance(file, bytes) else file
    return {key: value for key, value in pl.read_parquet_metadata(source).items() if key != _ARROW}


def reads(files: Iterable[Path]) -> None:
    """Take over the inputs of ``files``, written by an earlier step and read by this one."""
    for file in files:
        made_by.note_record(footer(file))


def stamped(schema: pa.Schema) -> pa.Schema:
    """``schema`` with what makes a file now in its metadata, for a writer that is not one of these."""
    old = {key.decode(): value.decode() for key, value in (schema.metadata or {}).items()}
    return schema.with_metadata(made_by.after(old))


def _write(
    table: pl.DataFrame | pl.LazyFrame | pa.Table,
    file: Path | io.BytesIO,
    facts: Mapping[str, str],
    options: Mapping[str, Any],
) -> None:
    if isinstance(table, pl.LazyFrame):
        table.sink_parquet(file, metadata=made_by.after(facts), **options)
    elif isinstance(table, pl.DataFrame):
        table.write_parquet(file, metadata=made_by.after(facts), **options)
    else:
        import pyarrow.parquet as pq  # noqa: PLC0415 (the Assessment has Polars only)

        given = {key.encode(): value for key, value in facts.items()}
        schema = table.schema.with_metadata({**(table.schema.metadata or {}), **given})
        pq.write_table(table.replace_schema_metadata(stamped(schema).metadata), file, **options)


def save(
    path: Path,
    table: pl.DataFrame | pl.LazyFrame | pa.Table,
    *,
    facts: Mapping[str, str] | None = None,
    **options: Any,  # noqa: ANN401 (those of write_parquet, sink_parquet or write_table)
) -> Path:
    """Write ``table`` to ``path`` whole, with what made it in the footer; returns ``path``.

    The folder is made if it is missing.

    ``facts`` go in the footer too: the footer of the file it was read from, or what only this step knows. An
    Arrow table brings its own. ``options`` are those of the library that writes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(path) as temporary:
        _write(table, temporary, facts or {}, options)
    return path


def to_bytes(table: pl.DataFrame, *, facts: Mapping[str, str] | None = None) -> bytes:
    """The Parquet file of ``table`` in memory, with the same footer as ``save``."""
    buffer = io.BytesIO()
    _write(table, buffer, facts or {}, {})
    return buffer.getvalue()


@contextmanager
def writer(path: Path, schema: pa.Schema, **options: Any) -> Generator[pq.ParquetWriter]:  # noqa: ANN401 (those of ParquetWriter)
    """A writer of ``path`` in several parts of the same ``schema``: the file appears once the block ends."""
    import pyarrow.parquet as pq  # noqa: PLC0415 (the Assessment has Polars only)

    path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(path) as temporary, pq.ParquetWriter(temporary, stamped(schema), **options) as file:
        yield cast("pq.ParquetWriter", file)  # pragma: no mutate (types only)
