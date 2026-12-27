"""What the photo pipeline starts from: the source table, the sites it downloads from, and the older shards.

Photos lie on five spots of Testland, close enough to share the explorer's cells. Every platform has some. Two
photos of `CLOSED_PLATFORM` are on the Hub with a license that does not allow sharing them.
"""

from __future__ import annotations

import hashlib
import io
import json
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pyarrow as pa
import shapely
from photos import parquet
from PIL import Image

from pampa_photos.curate import location, polygons
from pampa_photos.embed import landscape_embeddings
from pampa_photos.embed.images import DIM
from pampa_photos.fetch import landscape, links, mapillary_fetch
from pampa_photos.fetch.manifest import RAW_RENAME
from pampa_photos.hub import REPO
from pampa_photos.layout import EXTRA_SOURCES
from pampa_photos.publish import explorer
from pampa_photos.schema import SCHEMA

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest
    from rehearsal.hub import FakeHub

SPOTS = ((2.0, 2.0), (2.0, 2.01), (2.01, 2.0), (8.0, 8.0), (5.0, 5.0))
FLICKR = tuple(f"f{number}" for number in range(24))
MAPILLARY = tuple(f"m{number}" for number in range(12))  # with a public link
KEYED = ("k0", "k1", "gone")  # Mapillary photos the table names by their id alone
OLDER = tuple(f"{number}" for number in range(10))  # the photos of each platform stored before the pipeline
INATURALIST = tuple(range(100, 112))
CLOSED_PLATFORM = "wildobs"
PANORAMA = "m0"
CLOSED = "All Rights Reserved"
TOKEN = "mapillary-token"  # noqa: S105 (a made-up token)


def picture(name: str) -> bytes:
    """A photo: noise drawn from its name, or a plain picture twice as wide as high for the 360° one."""
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
    pixels = np.random.default_rng(seed).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    if name == PANORAMA:
        pixels = np.full((400, 800, 3), 90, dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "JPEG")
    return out.getvalue()


def _row(platform: str, photo: str, url: str, number: int) -> dict[str, object]:
    lat, lon = SPOTS[number % len(SPOTS)]
    closed = platform == CLOSED_PLATFORM and number % 6 == 0
    values = (
        platform,
        photo,
        url,
        lat,
        lon,
        f"2020-05-0{number % 9 + 1}T10:00:00Z",
        CLOSED if closed else "CC BY 2.0",
    )
    return dict(zip(RAW_RENAME, values, strict=True))


def source_table() -> pl.DataFrame:
    """One row per photo of every platform but iNaturalist."""
    rows = [_row("flickr", name, f"https://live.test/{name}.jpg", i) for i, name in enumerate(FLICKR)]
    rows += [_row("mapillary", name, f"https://live.test/{name}.jpg", i) for i, name in enumerate(MAPILLARY)]
    rows += [
        _row("mapillary", name, f"{mapillary_fetch.MLY_PREFIX}{name}", i) for i, name in enumerate(KEYED)
    ]
    for platform in EXTRA_SOURCES:
        rows += [_row(platform, name, f"/data/{name}.jpg", i) for i, name in enumerate(OLDER)]
    return pl.DataFrame(rows)


def inputs(folder: Path) -> None:
    """The two files `manifest` reads."""
    (folder / "raw").mkdir(parents=True)
    source_table().write_parquet(folder / "raw" / "geo_space_cleaned.parquet")
    lat, lon = SPOTS[0]
    sample = {
        "platform": "flickr",
        "id": "extra",
        "url": "https://live.test/extra.jpg",
        "lat": lat,
        "lon": lon,
    }
    clusters = [{"samples": [{**sample, "captured_at": "2020-01-01", "license": "CC0"}]}]
    (folder / "ananthu").mkdir()
    (folder / "ananthu" / "cluster_samples_k_40000_data.js").write_text(
        f"var CLUSTER_DATA = {json.dumps(clusters)};"
    )


def _older(platform: str) -> pa.Table:
    """The shard of the photos of a platform stored before the pipeline."""
    rows = source_table().rename(RAW_RENAME).filter(platform=platform).to_dicts()
    images = ({"bytes": picture(platform + row["photo_id"]), "path": "x.jpg"} for row in rows)
    stored = [{**row, "image": image, "status": "ok"} for row, image in zip(rows, images, strict=True)]
    return pa.Table.from_pylist(stored, schema=SCHEMA)


def _inaturalist() -> pl.DataFrame:
    count = len(INATURALIST)
    return pl.DataFrame(
        {
            "photo_id": INATURALIST,
            "latitude": [SPOTS[i % 5][0] for i in range(count)],
            "longitude": [SPOTS[i % 5][1] for i in range(count)],
            "observed_on": "2021-06-01",
            "license": "CC-BY-NC",
            "url_medium": [f"https://live.test/{photo}.jpg" for photo in INATURALIST],
            "h3_cell": "85",
            "cell_rank": 1,
        }
    )


def publish(hub: FakeHub, private: str) -> None:
    """The dataset with the photos stored before, the private one, iNaturalist's and the source bucket."""
    files = {f"data/{platform}/shard-00000.parquet": parquet(_older(platform)) for platform in EXTRA_SOURCES}
    hub.publish(REPO, {**files, landscape.SUBSET_FILE: parquet(_inaturalist().to_arrow())})
    hub.publish(private, {".gitattributes": b""})
    square = shapely.to_wkb(shapely.box(1.9, 1.9, 2.1, 2.1))
    shapes = pl.DataFrame({"polygon_id": ["way/1"], "area_m2": [1e6], "geometry": [square]})
    path = "polygons/shapes/train-00000-of-00001.parquet"
    hub.publish(polygons.CORPUS, {path: parquet(shapes.to_arrow())}, tags=(polygons.CORPUS_VERSION,))
    vectors = np.random.default_rng(0).normal(size=(len(INATURALIST), DIM)).astype(np.float32)
    upstream = pl.DataFrame({"photo_id": INATURALIST, "vector": pl.Series(vectors)})
    path = f"{landscape_embeddings.SOURCE_PREFIX}part-00000.parquet"
    hub.publish(landscape.UPSTREAM, {path: parquet(upstream.to_arrow())}, tags=(landscape.UPSTREAM_REVISION,))
    _, owner, name, *rest = mapillary_fetch.BUCKET_FILE.split("/")
    stored = hub.bucket(f"{owner}/{name}").joinpath(*rest)
    stored.parent.mkdir(parents=True)
    source_table().write_parquet(stored)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sites(pages: dict[str, bytes | int], monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """What the other sites serve: the photos (by curl), Mapillary's API, the land, Wikimedia's two tables."""
    commons = "".join(f"{i},http://commons.test/{i}.jpg\n" for i in OLDER)
    pages[links.GLDV2_URL] = f"id,url\n{commons}".encode()
    monkeypatch.setattr(links, "GLDV2_SHA256", _sha256(f"id,url\n{commons}".encode()))
    authors = "".join(f"{i},http://commons.test/{i},Author {i}\n" for i in OLDER)
    pages[explorer.LANDMARKS_ATTRIBUTION] = f"id,url,author\n{authors}".encode()
    sha256 = _sha256(f"id,url,author\n{authors}".encode())
    monkeypatch.setattr(explorer, "LANDMARKS_ATTRIBUTION_SHA256", sha256)
    square = [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]
    land = json.dumps({"features": [{"geometry": {"type": "Polygon", "coordinates": square}}]}).encode()
    pages.update({url: land for url, _ in location.LAND_LAYERS})
    monkeypatch.setattr(location, "LAND_LAYERS", [(url, _sha256(land)) for url, _ in location.LAND_LAYERS])
    pages[f"{mapillary_fetch.GRAPH}/{KEYED[2]}?"] = 404
    for name in KEYED[:2]:
        thumb = f"https://thumbs.test/{name}.jpg"
        pages[f"{mapillary_fetch.GRAPH}/{name}?"] = json.dumps({"thumb_1024_url": thumb}).encode()
        pages[thumb] = picture(name)
    _curl(monkeypatch, folder, [*FLICKR[1:], *MAPILLARY, *map(str, INATURALIST), "extra"])


CURL = """#!/bin/sh
for word; do
  [ "$before" = "-o" ] && out=$word
  before=$word
done
if cp "{folder}/pages/${{before##*/}}" "$out" 2>/dev/null; then
  printf '200 image/jpeg'
else
  printf '404 text/html'
fi
"""


def _curl(monkeypatch: pytest.MonkeyPatch, folder: Path, names: Sequence[str]) -> None:
    """A `curl` that finds the photos `names` and nothing else."""
    (folder / "pages").mkdir(parents=True)
    for name in names:
        (folder / "pages" / f"{name}.jpg").write_bytes(picture(name))
    program = folder / "bin" / "curl"
    program.parent.mkdir()
    program.write_text(CURL.format(folder=folder))
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(program.parent), prepend=":")
