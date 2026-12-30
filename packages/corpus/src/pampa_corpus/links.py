"""``texts/osm``: the places of each text, by the same ``polygon_id`` as ``polygons/shapes``.

Up to v5.5 ``wiki_links`` had the number that libosmium gives an area: twice the id of a way, or twice that
of a relation plus one (#226). ``descriptions`` had its id in two columns, and nothing said which places a web
page is of (#520). ``write`` gives the three tables one key. It can run again on its own output: a real id
stays as it is.
"""

from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.layout import shard_file
from pampa_common.osm import area_polygon_id

from pampa_corpus.build.write import ROW_GROUP_SIZE
from pampa_corpus.normalize.osm import polygon_id

FOLDER = "texts/osm"
WIKI, DESCRIPTIONS, WEBSITES = "wiki_links", "descriptions", "website_links"
_REAL = r"^(way|relation)/\d+$"


def article_place() -> pl.Expr:
    """The ``polygon_id`` of a row of ``wiki_links``, from its area id (``osm_id``) unless it is there."""
    known = pl.col("polygon_id")
    return pl.when(known.str.contains(_REAL)).then(known).otherwise(area_polygon_id(pl.col("osm_id")))


def articles(links: pl.DataFrame) -> pl.DataFrame:
    """``wiki_links`` with the ids of OpenStreetMap. Every row stays, in its order."""
    place = article_place()
    parts = place.str.split_exact("/", 1).struct
    osm_type, osm_id = parts.field("field_0"), parts.field("field_1").cast(pl.Int64)
    return links.with_columns(polygon_id=place, osm_type=osm_type, osm_id=osm_id)


def descriptions(tags: pl.DataFrame) -> pl.DataFrame:
    """``descriptions`` with the ``polygon_id`` that its ``osm_type`` and ``osm_id`` make."""
    place = polygon_id(pl.col("osm_type"), pl.col("osm_id")).alias("polygon_id")
    return tags.select(place, pl.exclude("polygon_id"))


def websites(tagged: pl.DataFrame, carried: pl.DataFrame) -> pl.DataFrame:
    """``website_links``: each polygon and the address that it is tagged with, its page read or not.

    ``tagged`` has the tags of the extracts. ``carried`` are the published sentences whose page is on none of
    them, with the ``polygon_ids`` that they keep.
    """
    kept = carried.filter(source="website").select("url", polygon_id="polygon_ids").explode("polygon_id")
    return (
        pl.concat([tagged.select(url="doc_key", polygon_id="polygon_id"), kept])
        .select("polygon_id", "url")
        .unique()
        .sort("url", "polygon_id")
    )


def write(texts: Path, tagged: pl.DataFrame, carried: pl.DataFrame, out: Path) -> None:
    """Write the three tables to ``out``, given the published ``texts`` (see ``websites`` for the others)."""
    published = lambda name: pl.read_parquet(texts / FOLDER / name / "*.parquet")  # noqa: E731
    tables = {
        WIKI: lambda: articles(published(WIKI)),
        DESCRIPTIONS: lambda: descriptions(published(DESCRIPTIONS)),
        WEBSITES: lambda: websites(tagged, carried),
    }
    for name, table in tables.items():  # one in memory at a time
        parquet.save(out / FOLDER / name / shard_file(0, 1), table(), row_group_size=ROW_GROUP_SIZE)
