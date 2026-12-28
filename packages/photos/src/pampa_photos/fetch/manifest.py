"""Manifest: every photo with a public https link, from the source table and the cluster viewer data.

Run:  PHOTOS_INPUTS=... PHOTOS_WORK=... python -m pampa_photos manifest
Reads, under PHOTOS_INPUTS:
    raw/geo_space_cleaned.parquet            source table: one row per photo, Image_URL
    ananthu/cluster_samples_k_40000_data.js  cluster viewer data: sample photos with platform ids
Writes PHOTOS_WORK/manifest.parquet, with each photo's country and continent from `pampa_common.countries`.
"""

from __future__ import annotations

import json

import polars as pl
from pampa_common import countries, parquet
from pampa_common.log import say, stage

from pampa_photos.config import inputs_root, work_root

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
    return raw.rename(RAW_RENAME).select(PHOTO_COLUMNS)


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


def main() -> None:
    """Command line: write the manifest of the photos to download."""
    audit = inputs_root()
    raw = normalize_raw(pl.read_parquet(audit / "raw" / "geo_space_cleaned.parquet", columns=RAW_COLUMNS))
    text = (audit / "ananthu" / "cluster_samples_k_40000_data.js").read_text(encoding="utf-8")
    with stage("photos placed in their countries"):
        manifest = countries.place(build_manifest(raw, parse_cluster_samples(text)))
    work = work_root()
    work.mkdir(parents=True, exist_ok=True)
    parquet.save(work / "manifest.parquet", manifest, compression="zstd")
    say(manifest.group_by("platform").len().sort("len", "platform", descending=True))
    say("total candidates:", manifest.height)
