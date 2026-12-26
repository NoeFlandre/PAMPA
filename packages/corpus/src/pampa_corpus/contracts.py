"""Data contracts: what every table of a release must hold before any of it is pushed to the Hub.

A table is the Parquet files of one folder (``data/wikipedia/fra_Latn``, ``polygons/shapes``, ...). Each
table must have all its ``train-XXXXX-of-YYYYY`` shards, one schema, and values that keep the rules of the
columns it has: identifiers present and unique, coordinates present and on the globe, texts present, licences
known. A column without a rule is free, so the same contract checks every folder, from rows to vectors. A
table that ``pampa_corpus.tables`` describes must also keep what it says: the columns that are never empty and
the allowed values.

``enforce`` runs before a whole folder is uploaded, so a job that wrote a broken release fails loudly instead
of publishing.
"""

import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.tables import Column, Table

from pampa_corpus.tables import DATASET, LICENSES

NOT_NULL = ("id", "polygon_id", "text", "lat", "lon", "license")
ON_THE_GLOBE = {"lat": 90, "lon": 180}  # the bound of each coordinate, either side of zero
UNIQUE = ("id", "polygon_id")
_KNOWN = sorted(set(LICENSES.values()))
# Each rule: the column it applies to, what breaks it, and the count of the rows that do.
RULES: tuple[tuple[str, str, Callable[[pl.Expr], pl.Expr]], ...] = (
    *((name, "null", pl.Expr.null_count) for name in NOT_NULL),
    *(
        (name, f"outside [-{bound}, {bound}]", lambda c, bound=bound: (c.abs() > bound).sum())
        for name, bound in ON_THE_GLOBE.items()
    ),
    # Hashes, not the text of the ids: those of a table of 100 million rows do not fit in 16 GB.
    *((name, "repeated", lambda c: c.len() - c.hash().n_unique()) for name in UNIQUE),
    ("license", f"not in {', '.join(_KNOWN)}", lambda c: (~c.is_in(_KNOWN)).sum()),
)
_SHARD = re.compile(r"train-(\d{5})-of-(\d{5})\.parquet")


class ContractError(ValueError):
    """A release breaks its data contracts: it must not be pushed."""


def _rules(columns: list[str]) -> dict[str, pl.Expr]:
    """The rules that apply to a table of ``columns``: ``"<column>: {} <what breaks it>"`` to its count."""
    ruled = _ruled(columns)
    by_name = {f"{name}: {{}} {what}": count(pl.col(name)) for name, what, count in RULES if name in ruled}
    table = DATASET.holding(columns)
    return by_name | (_table_rules(table) if table else {})


def _ruled(columns: list[str]) -> list[str]:
    """``columns`` without ``polygon_id`` in a table that links polygons to documents: it repeats there."""
    links = "document_id" in columns
    return [name for name in columns if name != "polygon_id" or not links]


def _table_rules(table: Table) -> dict[str, pl.Expr]:
    """The rules that the description of ``table`` sets on its columns."""
    return dict(rule for column in table.columns for rule in _described(column))


def _described(column: Column) -> list[tuple[str, pl.Expr]]:
    """The rules that the description of ``column`` sets: never empty, and one of its allowed values."""
    values, known = pl.col(column.name), sorted(column.values)
    if column.type.startswith("list["):
        values = values.explode()
    return [
        *([(f"{column.name}: {{}} null", pl.col(column.name).null_count())] if column.required else []),
        *(
            [(f"{column.name}: {{}} not in {', '.join(known)}", (~values.is_in(known)).sum())]
            if known
            else []
        ),
    ]


def _shards(files: list[Path]) -> list[str]:
    """What is wrong with the ``train-XXXXX-of-YYYYY`` names among ``files``: a shard missing."""
    found = _numbers(files)
    expected = {(f"{i:05d}", total) for _, total in found for i in range(int(total))}
    missing = sorted(expected - found)
    return [f"shards {_names(sorted(found))}; {_names(missing)} missing"] if missing else []


def _numbers(files: list[Path]) -> set[tuple[str, str]]:
    """``(index, total)`` of each of ``files`` named ``train-<index>-of-<total>.parquet``."""
    return {(match[1], match[2]) for match in map(_SHARD.fullmatch, (file.name for file in files)) if match}


def _names(shards: list[tuple[str, str]]) -> str:
    """``00000, 00002 of 00003``, or ``00000 of 00001, 00001 of 00002`` when the totals differ."""
    if len({total for _, total in shards}) == 1:
        return f"{', '.join(index for index, _ in shards)} of {shards[0][1]}"
    return ", ".join(f"{index} of {total}" for index, total in shards)


def _table(files: list[Path]) -> list[str]:
    """What is wrong with the table made of ``files``: its shards, its schema, then its values."""
    first, *others = files
    schema = pq.read_schema(first)
    odd: list[str] = []
    for file in others:
        merged = _merge(schema, pq.read_schema(file))
        odd += [f"{file.name} has another schema than {first.name}"] if merged is None else []
        schema = merged or schema
    return _shards(files) + (odd or _values(files, schema.names))


def _merge(schema: pa.Schema, other: pa.Schema) -> pa.Schema | None:
    """The schema of both tables, or ``None`` when they differ: in their columns, or in a column's type.

    A column that holds only nulls (in a shard of rows that have none of its values) fits any type.
    """
    if schema.names != other.names:
        return None
    try:
        return pa.unify_schemas([schema, other], promote_options="default")
    except pa.ArrowTypeError:
        return None


def _values(files: list[Path], columns: list[str]) -> list[str]:
    """The rules of ``columns`` that the rows of ``files`` break, read in one streaming pass."""
    if not (rules := _rules(columns)):
        return []
    counts = pl.scan_parquet(files).select(pl.concat_list(*rules.values()).alias("broken"))
    row = counts.collect(engine="streaming")["broken"][0]
    # pragma: no mutate start (one count per rule: strict or not, the pairs are the same)
    return [rule.format(n) for rule, n in zip(rules, row, strict=True) if n]
    # pragma: no mutate end


def problems(folder: Path, *, per_file: bool = False) -> list[str]:
    """Every broken contract of the release in ``folder``, as ``<table>: <problem>``; empty when it holds.

    A table is the files of one folder, or with ``per_file`` each file on its own (the explorer's data).
    """
    tables: defaultdict[Path, list[Path]] = defaultdict(list)
    for file in sorted(folder.rglob("*.parquet")):
        tables[file if per_file else file.parent].append(file)
    return [f"{table.relative_to(folder)}: {p}" for table, files in tables.items() for p in _table(files)]


def enforce(folder: Path, *, per_file: bool = False) -> None:
    """Raise ``ContractError`` with every problem of the release in ``folder`` (see ``problems``), if any."""
    if found := problems(folder, per_file=per_file):
        raise ContractError("the release breaks its data contracts, nothing was pushed:\n" + "\n".join(found))
