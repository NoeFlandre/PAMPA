"""A tiny PAMPA Photos: three photo shards of two platforms, their captions, and what the card reads."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tables import data_shard

from pampa_photos import layout
from pampa_photos.hub import REPO

if TYPE_CHECKING:
    from rehearsal.hub import FakeHub

PHOTOS = {
    "flickr/shard-00000.parquet": ["f1", "f2"],
    "flickr/shard-00001.parquet": ["f3"],
    "mapillary/shard-00000.parquet": ["m1", "m2", "m3"],
}
MODELS = ("caption/lfm.txt", "caption/harrier.txt", "caption/model.txt")  # a model and its revision


def parquet(table: pa.Table) -> bytes:
    """A table as the bytes of its Parquet file."""
    out = io.BytesIO()
    pq.write_table(table, out)
    return out.getvalue()


def rows(content: bytes) -> list[dict[str, Any]]:
    """The rows of a Parquet file."""
    return pq.read_table(io.BytesIO(content)).to_pylist()


def _jpeg(shade: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 48), (shade, 140, 60)).save(out, "JPEG")
    return out.getvalue()


def _captions(platform: str, photos: list[str]) -> pa.Table:
    return pa.table(
        {
            "platform": [platform] * len(photos),
            "photo_id": photos,
            "caption": [f"A field near a road, photo {photo}." for photo in photos],
            "finish_reason": ["stop"] * len(photos),
            "n_new_tokens": [9] * len(photos),
        }
    )


def _index() -> pa.Table:
    """The index: every stored photo, and one of iNaturalist that could not be fetched."""
    stored = [(shard, photo) for shard, photos in PHOTOS.items() for photo in photos]
    count = len(stored)
    return pa.table(
        {
            "platform": [shard.partition("/")[0] for shard, _ in stored] + ["inaturalist"],
            "photo_id": [photo for _, photo in stored] + ["i1"],
            "status": ["ok"] * count + ["http_404"],
            "bytes": [2000] * count + [0],
            "license": ["CC BY 4.0"] * (count + 1),
            "embedded": [True] * count + [False],
            "shard": [shard for shard, _ in stored] + [None],
            "continent": ["Europe"] * count + [None],
            "lat": [45.0] * (count + 1),
            "lon": [5.0] * (count + 1),
            "captured_at": ["2012-03-04"] * (count + 1),
        }
    )


def _flags() -> pa.Table:
    return pa.table({"platform": ["flickr", "flickr"], "edge_score": [2.0, None], "is_360": [True, False]})


def publish(hub: FakeHub) -> None:
    """Publish the dataset, and the models its jobs run at the revisions the code pins."""
    files = {"index/part-00000.parquet": parquet(_index())}
    files["flags/flickr/shards-00000-00001.parquet"] = parquet(_flags())
    for number, (shard, photos) in enumerate(PHOTOS.items()):
        platform = shard.partition("/")[0]
        files[f"data/{shard}"] = parquet(data_shard([(platform, photo, _jpeg(number)) for photo in photos]))
        for model in layout.CAPTION_MODELS:
            files[f"captions/{model}/{shard}"] = parquet(_captions(platform, photos))
    hub.publish(REPO, files)
    for name in MODELS:
        model, revision = (Path(layout.__file__).parent / name).read_text().strip().split("@")
        weights = {"model.safetensors": name.encode(), "config.json": b"{}"}
        hub.publish(model, weights, kind="model", tags=(revision,))
