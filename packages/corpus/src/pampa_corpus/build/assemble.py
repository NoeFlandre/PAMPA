"""The build's pure transforms: one row per polygon, one copy per document, row ids."""

import hashlib

import polars as pl

from pampa_corpus.normalize.regions import PLACED, SUFFIX

SOURCE_RANK = {"wiki": 0, "website": 1, "description": 2}
META_COLUMNS = [
    "polygon_ids",
    "region",
    "country",
    "continent",
    "lat",
    "lon",
    "name",
    "osm_tag",
    "area_m2",
]
POLYGON_COLUMNS = [
    "polygon_id",
    "osm_type",
    "osm_id",
    "name",
    "osm_tag",
    "region",
    "country",
    "continent",
    "lat",
    "lon",
    "area_m2",
    "geometry",
]


def region_priority(counts: pl.LazyFrame) -> pl.LazyFrame:
    """Rank extracts so the smallest (most specific) wins overlaps: ``centro`` over ``italy``."""
    return counts.sort("n", "stem").select("stem", priority=pl.int_range(pl.len()))


def pick_polygons(candidates: pl.LazyFrame, priority: pl.LazyFrame) -> pl.LazyFrame:
    """One row per polygon: best region first, then the source with the best attributes.

    Its ``source`` stays, which finds its geometry in the candidates (``rebuild.shapes``): the geometry itself
    is left out, as it takes most of the memory. ``normalize.regions.located`` then adds its country and
    continent.
    """
    rank = pl.col("source").replace_strict(SOURCE_RANK)
    region = pl.col("stem").str.strip_suffix(SUFFIX)
    osm = pl.col("polygon_id").str.split_exact("/", 1)  # pragma: no mutate (ids hold one "/")
    return (
        candidates.join(priority, on="stem")
        .sort("priority", rank)
        .unique(
            "polygon_id", keep="first"
        )  # pragma: no mutate (keep='first' is required; polars' 'any' only matches by luck)
        .with_columns(region=region)
        .with_columns(
            osm_type=osm.struct.field("field_0"),
            osm_id=osm.struct.field("field_1").cast(pl.Int64),
        )
        .select(*(c for c in POLYGON_COLUMNS if c not in {*PLACED, "geometry"}), "source")
    )


def doc_meta(links: pl.LazyFrame, polygons: pl.LazyFrame) -> pl.LazyFrame:
    """Per document: sorted ``polygon_ids`` and the attributes of the first one."""
    known = links.unique().join(polygons.select("polygon_id"), on="polygon_id")
    ids = known.group_by("doc_key").agg(pl.col("polygon_id").sort().alias("polygon_ids"))
    primary = ids.with_columns(polygon_id=pl.col("polygon_ids").list.first())
    return primary.join(polygons, on="polygon_id").select("doc_key", *META_COLUMNS)


def hashed(keys: pl.Series) -> pl.Series:
    """The 128-bit hex BLAKE2b of each key: the ids of the rows."""
    return pl.Series([hashlib.blake2b(k.encode(), digest_size=16).hexdigest() for k in keys])


def row_id() -> pl.Expr:
    """Stable 128-bit hex id of (source, document, position)."""
    parts = pl.col("source"), pl.col("doc_key"), pl.col("position")
    key = pl.concat_str(*parts, separator="\x1f")  # pragma: no mutate (\x1F is the same character)
    return key.map_batches(hashed, return_dtype=pl.String).alias("id")  # pragma: no mutate (lazy schema)
