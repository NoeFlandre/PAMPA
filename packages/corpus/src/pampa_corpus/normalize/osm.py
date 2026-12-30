"""Vectorized helpers shared by all sources: ids, primary tags."""

import polars as pl

# First key found wins; ordered from land-use specific to generic.
PRIMARY_KEYS = (
    "landuse",
    "natural",
    "leisure",
    "amenity",
    "tourism",
    "historic",
    "shop",
    "office",
    "craft",
    "man_made",
    "aeroway",
    "railway",
    "highway",
    "waterway",
    "water",
    "military",
    "power",
    "sport",
    "healthcare",
    "public_transport",
    "emergency",
    "place",
    "boundary",
    "building",
    "barrier",
)


def polygon_id(osm_type: pl.Expr, osm_id: pl.Expr) -> pl.Expr:
    """``way/123`` style id, stable across regions and sources."""
    return pl.concat_str(osm_type, pl.lit("/"), osm_id.cast(pl.String))


def area_polygon_id(area_id: pl.Expr) -> pl.Expr:
    """The ``polygon_id`` of a libosmium area id: 2 x a way's id, or 2 x a relation's id + 1 (#226)."""
    osm_type = pl.when(area_id % 2 == 0).then(pl.lit("way")).otherwise(pl.lit("relation"))
    return polygon_id(osm_type, area_id // 2)


def primary_tag(tags_json: pl.Expr) -> pl.Expr:
    """``key=value`` of the first ``PRIMARY_KEYS`` key present in a JSON tag object, the value as tagged."""
    tags = tags_json.str.json_decode(pl.Struct(dict.fromkeys(PRIMARY_KEYS, pl.String)))
    return pl.coalesce(pl.concat_str(pl.lit(f"{key}="), tags.struct.field(key)) for key in PRIMARY_KEYS)
