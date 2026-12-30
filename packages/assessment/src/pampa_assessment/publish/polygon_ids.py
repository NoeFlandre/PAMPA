"""The polygons of the published answers, by the ids that the Corpus gives them today.

Before its v5.0, the Corpus named the polygons of Wikipedia and Wikivoyage by libosmium's area ids
(``pampa_common.osm``) and the others by OpenStreetMap's. The pools were made then. An id alone does not say
which of the two it is, and both can exist, so each sentence is looked up in the Corpus of today.
"""

from __future__ import annotations

import polars as pl
from pampa_common.osm import area_polygon_id


def _readings(answers: pl.DataFrame) -> pl.DataFrame:
    """The ``id`` and ``polygon_id`` of ``answers``, and in ``converted`` the polygon if this is an area's."""
    number = pl.col("polygon_id").str.split("/").list.last().cast(pl.Int64)
    return answers.select("id", "polygon_id").unique().with_columns(converted=area_polygon_id(number))


def possible_ids(answers: pl.DataFrame) -> pl.Series:
    """Every id that a polygon of ``answers`` may have: the published one and the converted one."""
    read = _readings(answers)
    return pl.concat([read["polygon_id"], read["converted"]]).unique()


def current_ids(answers: pl.DataFrame, corpus: pl.DataFrame, shapes: pl.Series) -> pl.DataFrame:
    """The ``current`` id of the polygon of each sentence of ``answers``, beside its published ``polygon_id``.

    ``corpus`` has the ``polygon_ids`` of the sentences that it still holds. For the others, ``shapes`` lists
    the polygons that exist: one of the two readings must be there, and only one. A sentence that neither
    settles is an error.
    """
    known = pl.col("polygon_ids")
    here, there = (pl.col(name).is_in(shapes.implode()) for name in ("polygon_id", "converted"))
    gone = known.is_null()
    found = (
        _readings(answers)
        .join(corpus.select("id", "polygon_ids"), on="id", how="left")
        .select(
            "id",
            "polygon_id",
            current=pl.when(known.list.contains(pl.col("polygon_id")) | (gone & here & ~there))
            .then("polygon_id")
            .when(known.list.contains(pl.col("converted")) | (gone & there & ~here))
            .then("converted"),
        )
    )
    if lost := found["current"].null_count():
        msg = f"{lost} sentences have a polygon that the Corpus does not settle"
        raise ValueError(msg)
    return found


def name_sentences(answers: pl.DataFrame, found: pl.DataFrame) -> pl.DataFrame:
    """``answers`` with the ``current`` id of each polygon (see ``current_ids``), all else as it was."""
    current = found.select("id", "current")
    joined = answers.join(current, on="id", how="left", validate="1:1", maintain_order="left")
    return joined.with_columns(polygon_id="current").drop("current")


def name_places(places: pl.DataFrame, found: pl.DataFrame) -> pl.DataFrame:
    """``places`` with the ``polygon_id`` of each, from the sentences of its pool in ``found``.

    ``id`` stays: the scores depend on it. Two places of a run can be one polygon, once under each id. A
    place whose sentences come from two polygons has no ``polygon_id``.
    """
    polygons = pl.col("current").unique()
    names = found.group_by("polygon_id").agg(current=pl.when(polygons.len() == 1).then(polygons.first()))
    named = places if "polygon_id" in places.columns else places.with_columns(polygon_id="id")
    joined = named.join(names, on="polygon_id", how="left", validate="m:1", maintain_order="left")
    return joined.with_columns(polygon_id="current").drop("current")
