"""The dataset's STAC Collection: where and when the stored photos were taken, for Earth-observation tools.

A STAC Collection is metadata only. A catalogue or a client such as pystac-client finds the photos by area and
date through it, then reads them from the Hub as the card shows. `card` writes it from the index, beside the
card, at `PATH`.
"""

from __future__ import annotations

from datetime import UTC, datetime, time
from typing import TYPE_CHECKING

import polars as pl
from pampa_common import stac

from pampa_photos.curate import location

if TYPE_CHECKING:
    from pathlib import Path

PATH = stac.PATH
TITLE = "PAMPA Photos"
DESCRIPTION = (
    "Geotagged outdoor photos from Flickr, Mapillary, Wikimedia, an iNaturalist landscape subset and four "
    "camera-trap collections, each with its coordinates, date and license, image and caption embeddings, two "
    "captions, a landscape score and quality flags. Each photo keeps its own license: see the dataset card."
)
KEYWORDS = ["geospatial", "street-level-imagery", "landscape", "image-captioning", "photos"]
END_OF_DAY = time(23, 59, 59)


def extent(index: pl.LazyFrame, now: datetime) -> tuple[list[float], list[datetime]]:
    """Bbox (west, south, east, north) and interval of the stored photos of the index (`status` ok).

    The interval runs from the first to the end of the last day with a good date: not
    `location.bad_timestamp`. Dates are read alone, as that check does: iNaturalist gives bare dates.
    """
    stored = index.filter(pl.col("status") == "ok")
    lon, lat = pl.col("lon"), pl.col("lat")
    box = stored.select(west=lon.min(), south=lat.min(), east=lon.max(), north=lat.max())
    captured_at = pl.col("captured_at")
    day = captured_at.str.slice(0, len("2000-01-01")).str.to_date("%Y-%m-%d", strict=False)
    good = ~location.bad_timestamp(captured_at, now)
    days = stored.filter(good).select(first=day.min(), last=day.max())
    first, last = days.collect().row(0)
    interval = [datetime.combine(first, time(), UTC), datetime.combine(last, END_OF_DAY, UTC)]
    return list(box.collect().row(0)), interval


def collection(repo_id: str, bbox: list[float], interval: list[datetime]) -> dict[str, object]:
    """The Collection of the dataset `repo_id`, whose photos lie in `bbox` and were taken in `interval`.

    Its license is `other`: each photo keeps its own license, in its row, as the card's section says.
    """
    return stac.collection(
        repo_id=repo_id,
        title=TITLE,
        description=DESCRIPTION,
        bbox=bbox,
        interval=interval,
        keywords=KEYWORDS,
        licenses={"other": f"https://huggingface.co/datasets/{repo_id}#license"},
    )


def write(index: pl.LazyFrame, folder: Path, repo_id: str, now: datetime) -> Path:
    """Write the Collection of `repo_id`, from its `index`, to `folder / PATH`."""
    return stac.write(folder, collection(repo_id, *extent(index, now)))
