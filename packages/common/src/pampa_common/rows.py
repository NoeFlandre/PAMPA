"""The rows of a table as typed dictionaries, so that the type check knows their columns."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar, cast

if TYPE_CHECKING:
    import polars as pl

Row = TypeVar("Row")


def rows(frame: pl.DataFrame, kind: type[Row]) -> list[Row]:
    """The rows of ``frame``, each a ``kind``: a ``TypedDict`` whose keys must all be columns of ``frame``."""
    if missing := sorted(getattr(kind, "__required_keys__", frozenset()) - set(frame.columns)):
        msg = f"a {kind.__name__} needs the columns that the table does not have: {', '.join(missing)}"
        raise ValueError(msg)
    return cast("list[Row]", cast("object", frame.to_dicts()))  # pragma: no mutate (types only)
