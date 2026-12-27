"""What the data contracts of the three datasets are made of.

A contract says what a table must hold before it is sent to the Hub. Each package lists its own rules in its
``contracts.py``, because each dataset promises other things. This module gives them the common rules, counts
the rows that break them, and refuses the tables with the same message.

A rule is a column, what breaks it, and the count of the rows that do. It applies where the column exists.
Needs Polars, which the packages bring.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

Rule = tuple[str, str, Callable[[pl.Expr], pl.Expr]]


class ContractError(ValueError):
    """Tables break their data contracts: they must not be sent."""


def not_null(*names: str) -> tuple[Rule, ...]:
    """Each of the columns ``names`` has a value on every row."""
    return tuple((name, "null", pl.Expr.null_count) for name in names)


def within(low: int, high: int, *names: str) -> tuple[Rule, ...]:
    """The values of each of the columns ``names`` are from ``low`` to ``high``. A missing one passes."""
    return tuple(
        (name, f"outside [{low}, {high}]", lambda c: (~c.is_between(low, high)).sum()) for name in names
    )


COORDINATES = (*within(-90, 90, "lat"), *within(-180, 180, "lon"))  # on the globe


def applied(rules: Iterable[Rule], columns: Iterable[str]) -> dict[str, pl.Expr]:
    """The ``rules`` of a table with these ``columns``: ``"<column>: {} <what breaks it>"`` to its count."""
    present = set(columns)
    return {f"{name}: {{}} {what}": count(pl.col(name)) for name, what, count in rules if name in present}


def one_row_per(*key: str) -> dict[str, pl.Expr]:
    """The rule that no two rows have the same values in the columns ``key``."""
    return {f"{', '.join(key)}: {{}} repeated": pl.len() - pl.struct(key).n_unique()}


def broken(table: Path | list[Path], counts: Mapping[str, pl.Expr]) -> list[str]:
    """The rules that the rows of ``table`` (a file, or its shards) break, read in one streaming pass."""
    if not counts:
        return []
    row = pl.scan_parquet(table).select(pl.concat_list(*counts.values()).alias("broken"))
    found = row.collect(engine="streaming")["broken"][0]
    # pragma: no mutate start (one count per rule: strict or not, the pairs are the same)
    return [rule.format(n) for rule, n in zip(counts, found, strict=True) if n]
    # pragma: no mutate end


def refuse(problems: Iterable[str]) -> None:
    """Raise ``ContractError`` with every one of ``problems``, if any."""
    if found := list(problems):
        raise ContractError("the tables break their data contracts, nothing was sent:\n" + "\n".join(found))
