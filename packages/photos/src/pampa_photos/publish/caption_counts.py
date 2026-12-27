"""The card's density map: the captioned photos per H3 cell, all platforms pooled.

A photo is captioned when Gemma, LFM or both gave it a caption; it counts once. `main` downloads both caption
folders and the index at one revision, places each captioned photo in its H3 cell (maps.CELL_RESOLUTION) by
its coordinates and draws the counts into dataset/ (layout.CAPTION_COUNTS), where the card shows them.

Run:  PHOTOS_WORK=... python -m pampa_photos caption-counts
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common import worldmap
from pampa_common.log import say, stage

from pampa_photos import hub, layout
from pampa_photos.caption.caption_similarity import KEYS
from pampa_photos.config import work_root
from pampa_photos.publish import maps

if TYPE_CHECKING:
    from pathlib import Path

FOLDER = "captions"
LABEL = (
    f"Captioned photos per H3 cell (resolution {maps.CELL_RESOLUTION}), all platforms. "
    "Light grey: land with no photo."
)


@stage("captioned photos")
def captioned(folder: Path) -> pl.DataFrame:
    """KEYS of every photo with a caption by any model, once, from a local copy of `captions/`."""
    return (
        pl.scan_parquet(folder / "*" / "*" / "*.parquet")
        .filter(pl.col("caption").is_not_null())
        .select(*KEYS)
        .unique()
        .collect()
    )


def cell_counts(keys: pl.DataFrame, points: pl.DataFrame) -> pl.DataFrame:
    """`h3_cell` and its `photos`: the photos of `keys` placed by `points` (KEYS, lat, lon), by cell."""
    placed = maps.with_h3_cells(keys.join(points.select(*KEYS, "lat", "lon"), on=KEYS, how="inner"))
    return placed.group_by("h3_cell").agg(photos=pl.len()).sort("h3_cell")


@stage("map of the captioned photos")
def counts_map(cells: pl.DataFrame, path: Path, *, label: str = LABEL) -> Path:
    """`cell_counts` as a map, in log-spaced bins, with `label` under the key."""
    return worldmap.counts_map(
        cells["h3_cell"].to_numpy(), cells["photos"].to_numpy().astype(float), path, label
    )


def main() -> None:
    """Count the captioned photos per cell at the current revision and draw the card's map into dataset/."""
    work = work_root()
    revision = hub.Hub().revision(hub.REPO, hub.head())
    local = hub.download_folders([FOLDER, "index"], work / "caption-counts-hub", revision)
    keys = captioned(local / FOLDER)
    points = pl.scan_parquet(local / "index" / "*.parquet").select(*KEYS, "lat", "lon").collect()
    cells = cell_counts(keys, points)
    counts_map(cells, maps.ASSETS.parent / layout.CAPTION_COUNTS)
    placed = int(cells["photos"].sum())
    say(f"caption counts: {keys.height:,} captioned photos, {placed:,} placed in {cells.height:,} cells")
