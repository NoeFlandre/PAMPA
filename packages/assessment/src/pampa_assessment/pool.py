"""Build the evaluation pool from sentences and EUNIS polygon labels."""

from __future__ import annotations

import h3
import polars as pl

GOLD_MIN_SHARE = 0.1
H3_RESOLUTION = 5
# Where a sentence's English comes from (the corpus' ``translation`` column): written
# in English, or machine-translated into English by NLLB-200.
ORIGINAL = "original"
NLLB = "nllb"
# The pool's single-polygon rule: a sentence whose document is linked to one polygon only, so
# that its polygon's gold is the place it is about.
ONE_POLYGON = pl.col("polygon_ids").list.len() == 1


def landuse_ids(decisions: pl.LazyFrame, decision: str, among: pl.Series) -> pl.DataFrame:
    """Return the ids of ``among`` that the labelling round gave this decision (yes or no).

    A round decides on every sentence of the corpus, so its table is read as a stream: only the ids found
    are ever held in memory.
    """
    decided = decisions.filter(pl.col("decision") == decision).select("id")
    return decided.join(pl.LazyFrame({"id": among}), on="id", how="semi").collect(engine="streaming")


def select_sentences(
    sentences: pl.DataFrame, landuse: pl.DataFrame, translation: str = ORIGINAL
) -> pl.DataFrame:
    """Keep the land-use sentences of one ``translation`` linked to exactly one polygon.

    ``landuse`` holds the ids of the land-use sentences (see ``landuse_ids``). With
    ``NLLB``, ``text`` is the English translation (the corpus' ``text_en``), and the
    sentence as written and its NLLB source language are kept as ``source_text`` and
    ``language``.
    """
    kept = sentences.join(landuse, on="id", how="semi").filter(
        (pl.col("translation") == translation) & ONE_POLYGON,
    )
    source = (
        []
        if translation == ORIGINAL
        else [
            pl.col("text").alias("source_text"),
            pl.col("translation_language").alias("language"),
        ]
    )
    text = pl.col("text") if translation == ORIGINAL else pl.col("text_en")
    return kept.select(
        "id",
        text.alias("text"),
        "region",
        "lat",
        "lon",
        pl.col("polygon_ids").list.first().alias("polygon_id"),
        *source,
    )


def attach_gold(pool: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Join EUNIS labels and keep codes whose share reaches the minimum.

    ``labels`` needs ``polygon_id``, ``eunis_code`` and ``eunis_shares``.
    Polygons whose shares all fall below the minimum are dropped, because
    they have no gold label to score against.
    """
    joined = pool.join(
        labels.select("polygon_id", "eunis_code", "eunis_shares"),
        on="polygon_id",
        how="inner",
    )
    gold = [
        [code for code, share in zip(codes, shares, strict=True) if share >= GOLD_MIN_SHARE]
        for codes, shares in zip(
            joined["eunis_code"].to_list(),
            joined["eunis_shares"].to_list(),
            strict=True,
        )
    ]
    return (
        joined.with_columns(pl.Series("gold_codes", gold, dtype=pl.List(pl.Int64)))
        .filter(pl.col("gold_codes").list.len() > 0)
        .drop("eunis_code", "eunis_shares")
    )


def add_cells(pool: pl.DataFrame) -> pl.DataFrame:
    """Add the H3 cell of each sentence from its coordinates."""
    return pool.with_columns(
        pl.struct("lat", "lon")
        .map_elements(
            lambda point: h3.latlng_to_cell(point["lat"], point["lon"], H3_RESOLUTION),
            return_dtype=pl.String,
        )
        .alias("cell"),
    )
