"""The H3 cell of the rows of a table, from their coordinates.

Needs polars and h3, which the packages bring.
"""

import h3
import polars as pl


def with_cells(rows: pl.DataFrame, resolution: int, column: str = "cell") -> pl.DataFrame:
    """``rows``, in order, with the H3 cell of their ``lat`` and ``lon`` at ``resolution`` in ``column``.

    The cell is a hex string. Each distinct place is looked up once: many rows share theirs.
    """
    places = rows.select("lat", "lon").unique()
    cells = [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in places.iter_rows()]
    lookup = places.with_columns(pl.Series(column, cells, dtype=pl.String))
    return rows.join(lookup, on=["lat", "lon"], how="left", maintain_order="left")
