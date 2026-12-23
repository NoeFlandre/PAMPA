"""The iNaturalist landscape subset: its photos join the manifest as the `inaturalist` source.

The subset is the contrast_ge_0_04 selection of NoeFlandre/inat-landscape-filtering (UPSTREAM), with each
photo's 500 px image (url_medium). It is read from the copy kept in this dataset under sources/inaturalist/,
file for file as UPSTREAM had it at UPSTREAM_REVISION. The source lists a photo twice when it belongs to two
observations; the manifest keeps the first row of each photo.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos landscape
Downloads the subset to PHOTOS_WORK/landscape/ and replaces the inaturalist rows of
PHOTOS_WORK/manifest.parquet. Then run `python -m pampa_photos fetch --source inaturalist`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common import countries
from pampa_common.files import replacing
from pampa_common.log import say

from pampa_photos import hub
from pampa_photos.config import work_root
from pampa_photos.manifest import PHOTO_COLUMNS
from pampa_photos.schema import LANDSCAPE

if TYPE_CHECKING:
    from pathlib import Path

UPSTREAM = "NoeFlandre/inat-landscape-filtering"
UPSTREAM_REVISION = "74a16eef7d9d13a842a1178560224db085efe2ec"  # the revision sources/inaturalist/ copies
SUBSET_REPO = hub.REPO
SUBSET_FILE = "sources/inaturalist/data/contrast_ge_0_04/part-00000.parquet"
SUBSET_COLUMNS = [
    "photo_id",
    "latitude",
    "longitude",
    "observed_on",
    "license",
    "url_medium",
    "h3_cell",
    "cell_rank",
]


def upstream_file(path: str) -> str:
    """The file system path of `path` in UPSTREAM, at the pinned UPSTREAM_REVISION."""
    return f"datasets/{UPSTREAM}@{UPSTREAM_REVISION}/{path}"


def unique_photos(subset: pl.DataFrame) -> pl.DataFrame:
    """One row per photo, the first one listed."""
    return subset.unique("photo_id", keep="first", maintain_order=True)


def landscape_rows(subset: pl.DataFrame) -> pl.DataFrame:
    """The subset as manifest rows, one per photo, with the 500 px link and the location (no country yet)."""
    rows = unique_photos(subset).select(
        platform=pl.lit(LANDSCAPE),
        photo_id=pl.col("photo_id").cast(pl.String),
        url=pl.col("url_medium"),
        lat=pl.col("latitude"),
        lon=pl.col("longitude"),
        captured_at=pl.col("observed_on"),
        license=pl.col("license"),
    )
    return rows.select(PHOTO_COLUMNS)


def replace_landscape_rows(manifest: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """The manifest without its old landscape rows, plus `rows`: running it twice gives the same result."""
    kept = manifest.filter(pl.col("platform") != LANDSCAPE)
    return pl.concat([kept, rows.select(kept.columns)], how="vertical_relaxed")


def write_atomic(frame: pl.DataFrame, path: Path) -> None:
    """Write a Parquet file in one step: a reader sees the old file or the new one, never half of it."""
    with replacing(path) as temporary:
        frame.write_parquet(temporary, compression="zstd")


def main() -> None:  # pragma: no cover
    """Command line: download the landscape subset and write its manifest."""
    work = work_root()
    path = hub.download_file(SUBSET_REPO, SUBSET_FILE, work / "landscape")
    subset = pl.read_parquet(path, columns=SUBSET_COLUMNS)
    manifest_path = work / "manifest.parquet"
    rows = countries.place(landscape_rows(subset))
    manifest = replace_landscape_rows(pl.read_parquet(manifest_path), rows)
    write_atomic(manifest, manifest_path)
    say(f"{unique_photos(subset).height:,} photos in the landscape subset")
