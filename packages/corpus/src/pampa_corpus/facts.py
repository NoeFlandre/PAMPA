"""``polygons/wikidata``: each polygon with the facts of the Wikidata items that its ``wikidata`` tag names.

``texts/wikidata/facts`` has statements such as "Q107564824, instance of, farmhouse", but not the polygon of
an item (#407). ``table`` joins them, so a reader can filter the polygons by what they are. The facts stay as
they were fetched. Two things are made plain:

* names: one fact in four has a code (``P31``) for its property or its value. It gets the English name that
  the other facts give the same code, or none when no fact has it;
* dates and heights: ``+1400-00-00T00:00:00Z`` is the year ``1400``, and a height is in metres.
"""

from collections.abc import Sequence
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.layout import shard_file

from pampa_corpus.build.write import ROW_GROUP_SIZE

FACTS = "texts/wikidata/facts"
FOLDER = "polygons/wikidata"
READ = [  # what ``table`` reads of a fact: its names in all languages are most of the file
    "wikidata",
    "property_id",
    "property_label_en",
    "value_type",
    "value_entity_id",
    "value_label_en",
    "value_text",
    "numeric_value",
    "unit_entity_id",
    "rank",
]
PLAIN = ["polygon_id", "wikidata", "property_id", "property", "value_id", "value"]
METRES = {"Q11573": 1.0, "Q3710": 0.3048}  # the units of a height: metre and foot
_CODE = r"^[PQ]\d+$"
_DATE = r"^\+?(-?\d+)-(\d{2})-(\d{2})T"


def items(extracted: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """(``polygon_id``, ``wikidata``) of the polygons of ``extract.SCHEMA`` whose tag has only valid ids."""
    ids = pl.col("tags").str.json_path_match("$.wikidata").str.split(";")
    named = pl.concat(
        frame.select(polygon_id=pl.format("{}/{}", "osm_type", "osm_id"), wikidata=ids) for frame in extracted
    )
    rows = named.drop_nulls().with_columns(pl.col("wikidata").list.eval(pl.element().str.strip_chars()))
    valid = pl.col("wikidata").list.eval(pl.element().str.contains(r"^Q[1-9]\d*$")).list.all()
    return rows.filter(valid).explode("wikidata").unique().sort("polygon_id", "wikidata")


def _names(facts: pl.DataFrame, code: str, name: str) -> pl.DataFrame:
    """The name that most facts give each ``code``, for the codes that have one."""
    named = facts.select(code, name).filter((pl.col(name) != "") & ~pl.col(name).str.contains(_CODE))
    counted = named.group_by(code, name).len().sort("len", name, descending=[True, False])
    return counted.unique(code, keep="first", maintain_order=True).drop("len")


def _date() -> pl.Expr:
    """The part of a Wikidata date that is known: a year, a month or a day."""
    year, month, day = (pl.col("value_text").str.extract(_DATE, part) for part in (1, 2, 3))
    return (
        pl.when(month == "00")
        .then(year)
        .when(day == "00")
        .then(pl.format("{}-{}", year, month))
        .otherwise(pl.format("{}-{}-{}", year, month, day))
    )


def _height() -> pl.Expr:
    """A height in metres, to the centimetre. None for a number with another unit."""
    metres = pl.col("unit_entity_id").replace_strict(METRES, default=None, return_dtype=pl.Float64)
    return (pl.col("numeric_value") * metres).round(2).cast(pl.String)


def table(polygons: pl.DataFrame, facts: pl.DataFrame) -> pl.DataFrame:
    """``PLAIN``: a row for each fact of each of ``polygons`` (``items``), given the ``facts`` (``READ``).

    A fact that Wikidata itself calls wrong (``deprecated``) is left out.
    """
    properties = _names(facts, "property_id", "property_label_en").rename({"property_label_en": "property"})
    values = _names(facts.filter(value_type="wikibase-item"), "value_entity_id", "value_label_en")
    plain = (
        facts.filter(pl.col("rank") != "deprecated")
        .drop("property_label_en", "value_label_en")
        .join(properties, on="property_id", how="left")
        .join(values, on="value_entity_id", how="left")
        .with_columns(
            value_id=pl.col("value_entity_id").replace("", None),
            value=pl.when(value_type="time")
            .then(_date())
            .when(value_type="quantity")
            .then(_height())
            .otherwise("value_label_en"),
        )
    )
    return polygons.join(plain, on="wikidata").select(PLAIN).unique().sort(PLAIN)


def write(texts: Path, polygons: pl.DataFrame, out: Path) -> None:
    """Write ``polygons/wikidata`` to ``out``: the facts of ``texts`` on ``polygons`` (``items``)."""
    facts = pl.read_parquet(texts / FACTS / "*.parquet", columns=READ)
    parquet.save(out / FOLDER / shard_file(0, 1), table(polygons, facts), row_group_size=ROW_GROUP_SIZE)
