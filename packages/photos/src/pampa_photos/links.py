"""The public link (`url`) of each photo.

The source photo table gives a path on its author's machine for five platforms. Wikimedia's photos are the
Google Landmarks Dataset v2 train set, whose `train.csv` (`GLDV2_URL`, pinned by `GLDV2_SHA256`) gives each
photo's file on Wikimedia Commons: that is its `url`, in https. The camera-trap platforms publish no link per
photo (their archives are listed on the card), so their `url` is empty. A Mapillary photo's `url` is its
page on mapillary.com, which does not expire like the signed image links that were downloaded (kept in
`fetch_url`). Other links are kept as they are.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common import pinned

from pampa_photos.config import work_root

if TYPE_CHECKING:
    from pathlib import Path

GLDV2_URL = "https://s3.amazonaws.com/google-landmark/metadata/train.csv"
GLDV2_SHA256 = "7145a591aef7a705c800f1dfdc57bc39289fed99d540dbf9a77c5520c9a82df3"
WIKIMEDIA = "wikimedia"
MAPILLARY = "mapillary"
MAPILLARY_PAGE = "https://www.mapillary.com/app/?pKey="
NO_LINK = ("iwildcam", "snapshotusa", "wildlife_insights", "wildobs")


def read_wikimedia(path: Path) -> pl.DataFrame:
    """(photo_id, url) of every photo of the Google Landmarks v2 train set, its link in https."""
    table = pl.read_csv(path, columns=["id", "url"], schema_overrides={"id": pl.String, "url": pl.String})
    return table.select(
        photo_id=pl.col("id"), url=pl.col("url").str.replace(r"^http://", "https://", literal=False)
    )


def wikimedia_links() -> pl.DataFrame:  # pragma: no cover
    """The Wikimedia links of the pinned Google Landmarks v2 train set, downloaded once."""
    return read_wikimedia(pinned.fetch(GLDV2_URL, GLDV2_SHA256, work_root() / "gldv2"))


def public(frame: pl.DataFrame, wikimedia: pl.DataFrame) -> pl.DataFrame:
    """`frame` with each photo's public `url`: Commons for Wikimedia, a page for Mapillary, none if absent."""
    joined = frame.join(
        wikimedia.rename({"url": "_commons"}).with_columns(platform=pl.lit(WIKIMEDIA)),
        on=["platform", "photo_id"],
        how="left",
    )
    url = (
        pl.when(pl.col("platform") == WIKIMEDIA)
        .then(pl.col("_commons"))
        .when(pl.col("platform") == MAPILLARY)
        .then(pl.lit(MAPILLARY_PAGE) + pl.col("photo_id"))
        .when(pl.col("platform").is_in(NO_LINK))
        .then(None)
        .otherwise(pl.col("url"))
    )
    return joined.with_columns(url=url).drop("_commons").select(frame.columns)
