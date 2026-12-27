"""The key of a text, as a polars expression: how a table is joined to its vectors and decisions.

A separate module from ``digest``, which only needs the standard library.
"""

import polars as pl

from pampa_common.digest import sha256_text


def _hashed(texts: pl.Series) -> pl.Series:
    return pl.Series([None if text is None else sha256_text(text) for text in texts], dtype=pl.String)


def text_key(column: str = "text") -> pl.Expr:
    """The SHA-256 of each text of ``column``, null where the text is. A stream reads it in small batches."""
    return pl.col(column).map_batches(_hashed, return_dtype=pl.String, is_elementwise=True)
