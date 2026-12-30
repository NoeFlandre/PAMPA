"""Manifest: every photo with a public https link, from the source table and the cluster viewer data.

Run:  PHOTOS_WORK=... python -m pampa_photos manifest
Reads the index of the published dataset (`source`), without the photos whose license does not allow sharing
them: no step could store their images. Or, under PHOTOS_INPUTS when it is given, the private files:
    raw/geo_space_cleaned.parquet            source table: one row per photo, Image_URL
    ananthu/cluster_samples_k_40000_data.js  cluster viewer data: sample photos with platform ids
Writes PHOTOS_WORK/manifest.parquet, with each photo's country and continent from `pampa_common.countries`.
"""

from __future__ import annotations

import json

import polars as pl
from pampa_common import countries, parquet
from pampa_common.log import say, stage

from pampa_photos import attribution
from pampa_photos.config import inputs_root, work_root
from pampa_photos.fetch import source

PHOTO_COLUMNS = ["platform", "photo_id", "url", "lat", "lon", "captured_at", "license"]
MANIFEST_COLUMNS = [*PHOTO_COLUMNS, "country", "continent"]
_SAMPLE_SCHEMA = {
    "platform": pl.String,
    "photo_id": pl.String,
    "url": pl.String,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "captured_at": pl.String,
    "license": pl.String,
}


def normalize_raw(raw: pl.DataFrame) -> pl.DataFrame:
    """The source table with the manifest's column names."""
    return raw.rename(source.RAW_RENAME).select(PHOTO_COLUMNS)


def parse_cluster_samples(text: str) -> pl.DataFrame:
    """Sample photos with https links, from the `var CLUSTER_DATA = [...]` line of the cluster viewer data."""
    data, _ = json.JSONDecoder().raw_decode(text[text.index("=") + 1 :].strip())
    rows = [
        {
            "platform": s["platform"],
            "photo_id": str(s["id"]),
            "url": s["url"],
            "lat": float(s["lat"]),
            "lon": float(s["lon"]),
            "captured_at": s["captured_at"],
            "license": s["license"],
        }
        for c in data
        for s in c["samples"]
        if str(s.get("url", "")).startswith("https://")
    ]
    return pl.DataFrame(rows, schema=_SAMPLE_SCHEMA)


def build_manifest(raw: pl.DataFrame, samples: pl.DataFrame) -> pl.DataFrame:
    """One row per (platform, photo_id) with an https link. Source-table rows win over cluster samples."""
    raw_https = raw.filter(pl.col("url").str.starts_with("https://"))
    rows = pl.concat([raw_https.select(PHOTO_COLUMNS), samples.select(PHOTO_COLUMNS)], how="vertical_relaxed")
    return rows.unique(subset=["platform", "photo_id"], keep="first", maintain_order=True)


def shareable(photos: pl.DataFrame) -> pl.DataFrame:
    """The photos whose license allows sharing them. Says how many are left out."""
    is_open = [raw for raw in photos["license"].unique().sort().to_list() if attribution.is_open(raw)]
    kept = photos.filter(pl.col("license").is_in(is_open))
    say("left out, their license does not allow sharing them:", photos.height - kept.height)
    return kept


def candidates() -> pl.DataFrame:
    """The photos to download: from the private files when PHOTOS_INPUTS is given, else from the index."""
    raw = normalize_raw(source.table(source.RAW_COLUMNS))
    inputs = inputs_root()
    if inputs is None:
        return build_manifest(shareable(raw), raw.clear())
    text = (inputs / "ananthu" / "cluster_samples_k_40000_data.js").read_text(encoding="utf-8")
    return build_manifest(raw, parse_cluster_samples(text))


def main() -> None:
    """Command line: write the manifest of the photos to download."""
    photos = candidates()
    with stage("photos placed in their countries"):
        manifest = countries.place(photos)
    work = work_root()
    work.mkdir(parents=True, exist_ok=True)
    parquet.save(work / "manifest.parquet", manifest, compression="zstd")
    say(manifest.group_by("platform").len().sort("len", "platform", descending=True))
    say("total candidates:", manifest.height)
