"""The list of photos the pipeline starts from: the source table, or the index of the published dataset.

The source table is private. With PHOTOS_INPUTS it is read from `raw/geo_space_cleaned.parquet` in that
folder. Without, `index/` of the published dataset takes its place, so that anyone can run the steps. It
holds the photos kept after the cap of 1,000 per H3 cell. The photos that the cap left out are only in the
source table, so the first list and that choice cannot be made again from public data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common.log import stage

from pampa_photos import hub
from pampa_photos.config import inputs_root, work_root
from pampa_photos.fetch.links import MAPILLARY, MAPILLARY_PAGE
from pampa_photos.layout import PUBLISHED

if TYPE_CHECKING:
    from collections.abc import Sequence

RAW_RENAME = {
    "Platform": "platform",
    "Photo_ID": "photo_id",
    "Image_URL": "url",
    "Latitude": "lat",
    "Longitude": "lon",
    "Captured_At": "captured_at",
    "License": "license",
}
RAW_COLUMNS = list(RAW_RENAME)
MLY_PREFIX = "mapillary://"  # how the source table names a Mapillary photo that has no link of its own


def table(columns: Sequence[str]) -> pl.DataFrame:
    """These columns of the source table, or of the published index under the same names."""
    inputs = inputs_root()
    if inputs is not None:
        with stage("private table read"):
            return pl.read_parquet(inputs / "raw" / "geo_space_cleaned.parquet", columns=list(columns))
    with stage("published index read"):
        folder = hub.download_files(["index/*.parquet"], work_root() / "published", hub.MAIN, PUBLISHED)
        return _as_source(pl.scan_parquet(folder / "index" / "*.parquet")).select(columns).collect()


def _as_source(index: pl.LazyFrame) -> pl.LazyFrame:
    """The index with the names of the source table, and the id of a Mapillary photo in place of its page."""
    page = pl.col("platform") == MAPILLARY
    url = pl.when(page).then(pl.col("url").str.replace(MAPILLARY_PAGE, MLY_PREFIX, literal=True))
    return index.with_columns(url=url.otherwise(pl.col("url"))).select(
        pl.col(name).alias(raw) for raw, name in RAW_RENAME.items()
    )
