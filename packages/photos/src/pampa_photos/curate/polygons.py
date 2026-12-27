"""The Corpus polygons that each photo was taken in: the `polygons` table, which joins the two datasets.

A photo is in a polygon when its point (`lat`, `lon`) is inside the shape that PAMPA Corpus publishes in
`polygons/shapes/`, or on its edge. The table has one row per photo and polygon, so a photo in a pond of a
park has two. The point is where the camera stood, or the landmark for some Wikimedia photos. It does not say
what the photo shows.

Only polygons of at most `MAX_AREA_M2` are read. Above, they are regions, countries and time zones: nearly
every photo is in several, and they say nothing of its place.

Each platform has one file, polygons/<source>/train-00000-of-00001.parquet, sorted by photo, the smallest
polygon first. Each run writes them all again. A platform with no photo in a polygon has no file.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos polygons
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common import parquet
from pampa_common.layout import shard_file
from pampa_common.log import counted, say, stage

from pampa_photos import hub
from pampa_photos.config import work_root
from pampa_photos.curate.location import KEYS

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

CORPUS = "NoeFlandre/PAMPA-Corpus"
CORPUS_VERSION = "v5.4"
MAX_AREA_M2 = 1e8  # 100 km²
POLYGONS_DIR = "polygons"


def read_shapes(file: Path) -> pl.DataFrame:
    """The polygons of one file of `polygons/shapes/` that are small enough: their id, area and shape."""
    shapes = pl.scan_parquet(file).filter(pl.col("area_m2") <= MAX_AREA_M2)
    return shapes.select("polygon_id", "area_m2", "geometry").collect()


def taken_in(photos: pl.DataFrame, points: np.ndarray, shapes: pl.DataFrame) -> pl.DataFrame:
    """A row for each photo and each polygon of `shapes` that holds it. `points` are those of `photos`."""
    import shapely
    from pampa_common.countries import holding

    photo, polygon = holding(points, shapely.STRtree(shapely.from_wkb(shapes["geometry"].to_numpy())))
    held = shapes.select("polygon_id", "area_m2")[polygon]
    return pl.concat([photos.select(*KEYS, "shard")[photo], held], how="horizontal")


@stage("photos in the Corpus polygons")
def compute(work: Path) -> pl.DataFrame:
    """The table of every stored photo, from one download of the index and of the Corpus' shapes."""
    import shapely

    index = hub.download_files(["index/*"], work / "polygons-hub", hub.head())
    corpus = hub.download_files(
        ["polygons/shapes/*"], work / "corpus", hub.Revision(CORPUS_VERSION), repo=CORPUS
    )
    stored = pl.scan_parquet(index / "index/*.parquet").filter(pl.col("status") == "ok")
    photos = stored.select(*KEYS, "shard", "lat", "lon").collect()
    points = shapely.points(photos["lon"].to_numpy(), photos["lat"].to_numpy())
    files = sorted((corpus / "polygons/shapes").glob("*.parquet"))
    found = [taken_in(photos, points, read_shapes(file)) for file in counted(files, "files of polygons read")]
    return pl.concat(found).sort(*KEYS, "area_m2", "polygon_id")


def main() -> None:
    """Write the table of every platform, and remove the files of those with no photo in a polygon."""
    api, _ = hub.connect()
    work = work_root()
    links = compute(work)
    adds = []
    for (source,), rows in links.group_by("platform", maintain_order=True):
        path = f"{POLYGONS_DIR}/{source}/{shard_file(0, 1)}"
        adds.append((parquet.save(work / path, rows, compression="zstd"), path))
    written = {path for _, path in adds}
    stale = [path for path in hub.list_files(api, f"{POLYGONS_DIR}/") if path not in written]
    hub.commit(api, adds, stale, "The Corpus polygons of each photo")
    say(f"polygons: {links.select(KEYS).n_unique():,} photos in {links['polygon_id'].n_unique():,} polygons")
