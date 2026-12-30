"""OpenStreetMap ids, as polars expressions.

Needs polars, which the packages bring.
"""

import polars as pl


def area_polygon_id(area_id: pl.Expr) -> pl.Expr:
    """The ``polygon_id`` of a libosmium area id: 2 x a way's id, or 2 x a relation's id + 1 (#226)."""
    osm_type = pl.when(area_id % 2 == 0).then(pl.lit("way/")).otherwise(pl.lit("relation/"))
    return osm_type + (area_id // 2).cast(pl.String)
