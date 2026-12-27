"""One description of each published table, for the checks, the dataset cards and the docs.

A package describes its dataset in its ``tables.py``, as one ``Dataset`` named ``DATASET``: each table that a
config of the card loads, with the name, the type, the meaning and the allowed values of its columns. Then:

- the nightly card check compares it with the files and with the live card (``pampa_common.card_check``);
- the data contracts read the allowed values and which columns are never empty;
- the card's column tables (``card_table``) and the docs page of the tables (``page``) are made from it.

A type is written ``string``, ``bool``, ``int64``, ``float16``, ``binary``, ``list[<type>]``,
``list[<type>, <length>]`` for a list of fixed length, or ``struct[<name>: <type>, ...]``.

Usage, standard library only: ``python -m pampa_common.tables <module> <page.md>`` writes the docs page.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pampa_common.card import table as markdown_table
from pampa_common.files import save_text

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

WITH_TYPE = ("Field", "Type", "Description")  # the header of a card table that gives the types
_DOCS_HEADER = ("Column", "Type", "Can be empty", "Meaning", "Allowed values")
_SIZE = re.compile(r"\b(float|int|uint)\d+")
_SECTION_LINK = re.compile(r"\[([^\]]+)\]\(#[^)]*\)")  # a link to a section of the card


@dataclass(frozen=True)
class Column:
    """One column: its type, its allowed values (none listed: any), and whether it is never empty."""

    name: str
    type: str
    values: tuple[str, ...] = ()
    required: bool = False


class Field:
    """The columns that share one meaning, on one line of the card. ``on_card`` is False off the card."""

    def __init__(self, meaning: str, *columns: Column, on_card: bool = True) -> None:
        self.meaning = meaning
        self.columns = columns
        self.on_card = on_card

    @property
    def names(self) -> str:
        """The columns as a card names them: ```lat`, `lon```."""
        return ", ".join(f"`{column.name}`" for column in self.columns)

    @property
    def type(self) -> str:
        """The one type of the columns as a card writes it, without the size of the numbers."""
        types = sorted({_SIZE.sub(r"\1", column.type) for column in self.columns})
        if len(types) > 1:
            msg = f"{self.names} share a card line but have the types {', '.join(types)}"
            raise ValueError(msg)
        return types[0]


@dataclass(frozen=True)
class Table:
    """The table of one config: the files it loads, what one row is, and its fields."""

    config: str
    files: tuple[str, ...]
    row: str
    fields: tuple[Field, ...]

    def __post_init__(self) -> None:
        """Refuse a column described twice."""
        names = Counter(column.name for column in self.columns)
        if twice := [name for name, count in names.items() if count > 1]:
            msg = f"{self.config} describes {', '.join(twice)} twice"
            raise ValueError(msg)

    @property
    def columns(self) -> tuple[Column, ...]:
        """Every column, in order."""
        return tuple(column for field in self.fields for column in field.columns)

    def differences(self, held: Mapping[str, str]) -> list[str]:
        """How the columns that a file holds (name to type) differ from the described ones, in any order."""
        described = {column.name: column.type for column in self.columns}
        found = (_difference(name, described.get(name), held.get(name)) for name in {**described, **held})
        return [difference for difference in found if difference]


def _difference(name: str, described: str | None, held: str | None) -> str:
    """How the type a file holds for the column ``name`` differs from the described one, or nothing."""
    if held is None:
        return f"`{name}` ({described}) is missing"
    if described is None:
        return f"`{name}` ({held}) is not described"
    return "" if held == described else f"`{name}` is {held}, described as {described}"


@dataclass(frozen=True)
class Dataset:
    """A Hub dataset: the tables of its configs, and the column tables that its card shows."""

    repo: str
    tables: tuple[Table, ...]
    card_tables: tuple[str, ...] = ()

    def holding(self, columns: Collection[str]) -> Table | None:
        """The first table whose columns are all among ``columns``, if any."""
        return next((t for t in self.tables if {c.name for c in t.columns} <= set(columns)), None)


def card_table(fields: Iterable[Field], header: tuple[str, ...]) -> str:
    """A card's column table: one line per field, with its type when ``header`` has three columns.

    A line that two tables share (the same names and meaning) is written once.
    """
    typed = len(header) == len(WITH_TYPE)
    shown = (field for field in fields if field.on_card)
    rows = ((f.names, f.type, f.meaning) if typed else (f.names, f.meaning) for f in shown)
    return markdown_table(header, dict.fromkeys(rows), left=len(header))


def _docs_row(field: Field, column: Column) -> tuple[str, ...]:
    """The line of ``column`` in the docs. A link to a section of the card keeps its text only."""
    values = (f"`{value}`" if value else "empty text" for value in column.values)
    return (
        f"`{column.name}`",
        column.type,
        "no" if column.required else "yes",
        _SECTION_LINK.sub(r"\1", field.meaning),
        ", ".join(values) or "any",
    )


def _section(table: Table) -> str:
    """The docs section of one table: what a row is, its files, and a line per column."""
    rows = [_docs_row(field, column) for field in table.fields for column in field.columns]
    files = ", ".join(f"`{path}`" for path in table.files)
    columns = markdown_table(_DOCS_HEADER, rows, left=len(_DOCS_HEADER))
    return f"## `{table.config}`\n\n{table.row}. Files: {files}.\n\n{columns}\n"


def page(dataset: Dataset) -> str:
    """The docs page of a dataset's tables, in Markdown."""
    intro = (
        "# Tables\n\nEvery table that a config of "
        f"[`{dataset.repo}`](https://huggingface.co/datasets/{dataset.repo}) loads, with all its columns.\n"
        "This page is generated from the package's `tables.py`.\n"
    )
    return "\n".join([intro, *(_section(table) for table in dataset.tables)])


def load(module: str) -> Dataset:
    """The ``DATASET`` that ``module`` describes, for example ``pampa_corpus.tables``."""
    dataset = importlib.import_module(module).DATASET
    if not isinstance(dataset, Dataset):
        msg = f"{module}.DATASET is not a Dataset"
        raise TypeError(msg)
    return dataset


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.tables <module> <page.md>`` writes the docs page."""
    module, path = argv
    save_text(Path(path), page(load(module)))
    return 0


if __name__ == "__main__":
    # The package describes its dataset with the classes of ``pampa_common.tables``, not of ``__main__``.
    raise SystemExit(importlib.import_module("pampa_common.tables").main(sys.argv[1:]))
