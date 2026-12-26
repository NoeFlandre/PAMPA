"""Geotagged photos as eval units: paired captions, EUNIS gold, the sample.

A photo plays the part a sentence plays for the corpus. It is kept when it is
stored, has both captions finished within the token budget, and its point falls
on a classified pixel of the EUNIS raster. Its gold is the single class of that
pixel, from the same raster as the corpus labels. The sample follows the corpus
sampler: round-robin over H3 cells.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from pampa_assessment.labelling import point_codes
from pampa_assessment.pool import add_cells
from pampa_assessment.sampling import own_texts

if TYPE_CHECKING:
    from pathlib import Path

BUDGET_CUT = "length"
PHOTO = ["platform", "photo_id"]  # what names a photo in every table
# Captioner key -> (name on the card, model repository). The photo dataset keeps each
# model's captions under ``captions/<model name>/`` and writes the model in every row.
CAPTIONERS = {
    "gemma4": ("Gemma 4 E4B-it", "google/gemma-4-E4B-it"),
    "lfm3_vl": ("LFM3-VL-2B", "LiquidAI/LFM3-VL-2B"),
}


def caption_folder(captioner: str) -> str:
    """Return the folder of a captioner's captions: its model's name, without the owner."""
    return CAPTIONERS[captioner][1].rsplit("/", 1)[-1]


def _photos_glob(folder: Path, prefix: str, model: str | None = None) -> str:
    stem = f"{prefix}__{model}__*" if model else f"{prefix}__*"
    return str(folder / f"{stem}.parquet")


def stored_index(folder: Path) -> pl.LazyFrame:
    """Return one row per stored-or-not photo: platform, id, coordinates, status."""
    return pl.scan_parquet(_photos_glob(folder, "index")).select(*PHOTO, "lat", "lon", "status")


def captions_of(folder: Path, captioner: str) -> pl.LazyFrame:
    """Return one captioner's caption rows: platform, id, caption, finish reason."""
    files = pl.scan_parquet(_photos_glob(folder, "captions", caption_folder(captioner)))
    return files.select(*PHOTO, "caption", "finish_reason")


def _finished(captions: pl.LazyFrame) -> pl.LazyFrame:
    return captions.filter(
        pl.col("caption").is_not_null()
        & (pl.col("caption").str.len_chars() > 0)
        & (pl.col("finish_reason") != BUDGET_CUT)
    ).select(PHOTO)


def paired_photos(index: pl.LazyFrame, gemma: pl.LazyFrame, lfm: pl.LazyFrame) -> pl.DataFrame:
    """Return the stored photos that have both captions finished within the budget.

    The captions themselves stay on the disk: ``with_captions`` reads those of the sample.
    """
    stored = index.filter(
        (pl.col("status") == "ok") & pl.col("lat").is_not_null() & pl.col("lon").is_not_null()
    ).select(*PHOTO, "lat", "lon")
    paired = stored
    for captions in (gemma, lfm):
        paired = paired.join(_finished(captions), on=PHOTO, how="semi", maintain_order="left")
    # A shard fetched twice under two names must not give a photo twice.
    return paired.collect(engine="streaming").unique(PHOTO, keep="first", maintain_order=True)


def with_captions(order: pl.DataFrame, gemma: pl.LazyFrame, lfm: pl.LazyFrame) -> pl.DataFrame:
    """Add the captions of both captioners to the photos of ``order``, as ``gemma4`` and ``lfm3_vl``."""
    for name, captions in (("gemma4", gemma), ("lfm3_vl", lfm)):
        named = captions.select(_unit().alias("id"), pl.col("caption").alias(name))
        wanted = named.filter(pl.col("id").is_in(order["id"].implode()))
        texts = own_texts(wanted).collect(engine="streaming")
        order = order.join(texts.unique("id"), on="id", how="left", maintain_order="left")
    return order


def _unit() -> pl.Expr:
    return pl.concat_str(PHOTO, separator="/")


def with_gold(photos: pl.DataFrame, codes: list[int | None]) -> pl.DataFrame:
    """Keep the photos whose point is on a classified pixel; the code is their gold."""
    return photos.with_columns(pl.Series("code", codes, dtype=pl.Int64)).filter(pl.col("code").is_not_null())


def gold_codes_of(photos: pl.DataFrame, raster_path: Path) -> pl.DataFrame:
    """Attach the raster code under each photo, dropping photos on nodata."""
    codes = point_codes(photos["lon"].to_list(), photos["lat"].to_list(), raster_path)
    return with_gold(photos, codes)


def eligible_pool(photos: pl.DataFrame) -> pl.DataFrame:
    """Return the id, H3 cell, unit id and gold of each eligible photo, without text."""
    return keyed_photos(photos.with_columns(pl.concat_list([pl.col("code")]))).select(
        "id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon"
    )


def keyed_photos(photos: pl.DataFrame) -> pl.DataFrame:
    """Return each photo's id, H3 cell, unit id, region and point (gold if given)."""
    keyed = add_cells(photos).with_columns(unit=_unit())
    gold = [pl.col("code").alias("gold_codes")] if "code" in photos.columns else []
    return keyed.select(
        pl.col("unit").alias("id"),
        pl.col("cell"),
        pl.col("unit").alias("polygon_id"),
        *gold,
        pl.col("platform").alias("region"),
        pl.col("lat"),
        pl.col("lon"),
    )


def labelled_head(head: pl.DataFrame, codes: list[int | None], limit: int) -> pl.DataFrame:
    """Keep the ordered photos that have a code, the first ``limit``, as gold.

    Positions are renumbered from 0 so the work items stay contiguous blocks.
    """
    return (
        head.with_columns(pl.Series("code", codes, dtype=pl.Int64))
        .filter(pl.col("code").is_not_null())
        .head(limit)
        .with_columns(pl.concat_list([pl.col("code")]).alias("gold_codes"))
        .drop("code", "position")
        .with_row_index("position")
        .with_columns(pl.col("position").cast(pl.Int64))
    )


def for_captioner(order: pl.DataFrame, captioner: str) -> pl.DataFrame:
    """Return the order with one captioner's text, in the layout the workers read."""
    return order.select(
        "id",
        pl.col(captioner).alias("text"),
        "region",
        "polygon_id",
        "cell",
        "lat",
        "lon",
        "gold_codes",
        "round",
        "position",
    )
