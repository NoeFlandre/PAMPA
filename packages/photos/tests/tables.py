"""Small tables shared by the tests: photo shards and index rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from pampa_photos.schema import SCHEMA

if TYPE_CHECKING:
    from pathlib import Path

IMAGE_STRUCT = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])


def manifest(folder: Path, platforms: list[str], photo_ids: list[str]) -> None:
    """Write the manifest of `fetch` to `folder`: placed, licensed photos, so shards keep the contract."""
    pl.DataFrame(
        {
            "platform": platforms,
            "photo_id": photo_ids,
            "url": [f"https://{p[0]}/{i}.jpg" for p, i in zip(platforms, photo_ids, strict=True)],
            "lat": 45.0,
            "lon": 5.0,
            "captured_at": "2020-01-01",
            "license": "CC BY 4.0",
            "country": "France",
            "continent": "europe",
        }
    ).write_parquet(folder / "manifest.parquet")


def put(path: Path, table: pa.Table) -> Path:
    """Write `table` to `path`, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def data_shard(rows) -> pa.Table:
    """A placed, licensed photo shard with the Hub schema. rows: (platform, photo_id, image or None)."""
    return pa.Table.from_pylist(
        [
            {
                "image": None if data is None else {"bytes": data, "path": "x.jpg"},
                "platform": platform,
                "photo_id": photo_id,
                "status": "ok" if data is not None else "http_404",
                "lat": 45.0,
                "lon": 5.0,
                "license": "CC BY 4.0",
            }
            for platform, photo_id, data in rows
        ],
        schema=SCHEMA,
    )


def photo_table(rows) -> pa.Table:
    """A photo shard: rows of (platform, photo_id, status, image bytes or None)."""
    platform, photo_id, status, image = zip(*rows, strict=True)
    images = [None if b is None else {"bytes": b, "path": "x.jpg"} for b in image]
    return pa.table(
        {
            "platform": list(platform),
            "photo_id": list(photo_id),
            "status": list(status),
            "image": pa.array(images, type=IMAGE_STRUCT),
        }
    )


def card_index(**columns) -> pl.DataFrame:
    """A one-photo index as the card reads it, with `columns` added or replaced."""
    base = {
        "platform": ["flickr"],
        "photo_id": ["1"],
        "status": ["ok"],
        "bytes": [1],
        "license": ["CC0"],
        "embedded": [True],
        "shard": ["flickr/shard-00000.parquet"],
        "continent": ["Europe"],
    }
    return pl.DataFrame(base | columns)


def caption_embeddings(rows: list[tuple[str, list[float]]], platform: str = "flickr") -> pl.DataFrame:
    """A caption embedding file of one platform: photo ids with 2-number embeddings."""
    return pl.DataFrame(
        {
            "platform": [platform] * len(rows),
            "photo_id": [photo for photo, _ in rows],
            "vector": [vector for _, vector in rows],
        },
        schema={"platform": pl.String, "photo_id": pl.String, "vector": pl.Array(pl.Float16, 2)},
    )
