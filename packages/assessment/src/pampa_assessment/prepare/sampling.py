"""Round-robin ordering of sentences across H3 cells.

Each round takes one sentence from every cell that still has sentences left.
Any prefix of the resulting order therefore holds cells with counts that
differ by at most one, so partial results stay balanced across the area.
The order is fully determined by the seed and the input rows.
"""

from __future__ import annotations

import hashlib

import polars as pl
import polars.selectors as cs

_KEY_BYTES = 8


def stable_key(seed: int, value: str) -> int:
    """Return a reproducible 64-bit key for a value under a seed."""
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:_KEY_BYTES], "big")


def round_robin(pool: pl.DataFrame | pl.LazyFrame, seed: int, limit: int | None = None) -> pl.DataFrame:
    """Order the pool round-robin across cells, and keep the first ``limit`` rows (all by default).

    ``pool`` needs ``id`` and ``cell`` columns. The result adds ``round``
    (0-based, the rank of the row within its cell) and ``position`` (index in the
    final order). The order is found on two keys and the cell of each row, then the
    rows kept are read: a pool scanned from the disk never loads its texts.
    """
    rows = pool.lazy().with_row_index("row")
    ranked = (
        rows.select("row", "cell", _key("id", seed).alias("row_key"))
        .collect(engine="streaming")
        .with_columns((pl.col("row_key").rank("ordinal").over("cell") - 1).cast(pl.Int64).alias("round"))
    )
    cells = ranked.select("cell").unique().with_columns(_key("cell", seed).alias("cell_key"))
    order = (
        ranked.lazy()
        .join(cells.lazy(), on="cell")
        .sort("round", "cell_key", "cell", "row_key")
        .head(ranked.height if limit is None else limit)
        .select("row", "round")
        .with_row_index("position")
    )
    kept = own_texts(rows.join(order, on="row")).sort("position").drop("row").collect(engine="streaming")
    return kept.select("position", pl.exclude("position", "round"), "round")


def own_texts(rows: pl.LazyFrame) -> pl.LazyFrame:
    """Copy the texts of the rows kept by a filter or a join.

    Polars otherwise keeps every text it read in memory, for the few that the rows still point to.
    """
    return rows.with_columns(cs.string() + "")


def _key(column: str, seed: int) -> pl.Expr:
    """Return the ``stable_key`` of each value of a text column."""
    return pl.col(column).map_elements(lambda value: stable_key(seed, value), return_dtype=pl.UInt64)


def matched_order(
    pool: pl.DataFrame | pl.LazyFrame, sample: pl.DataFrame, seed: int, limit: int | None = None
) -> pl.DataFrame:
    """Order the pool's sentences that lie in the cells of ``sample``, round-robin.

    This matches another sample's places with other sentences: the English
    sentences of the cells a translated sample covers, for example.
    """
    cells = sample["cell"].unique().implode()
    return round_robin(pool.filter(pl.col("cell").is_in(cells)), seed, limit)
