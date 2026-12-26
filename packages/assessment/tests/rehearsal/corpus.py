"""A tiny Corpus, results dataset and models on the fake Hub: what the evaluation reads and writes."""

from __future__ import annotations

import hashlib
import io
import random
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import rasterio
import shapely
from rasterio.transform import from_origin
from rasterio.windows import Window
from rehearsal.inside import standins

from pampa_assessment import embedding, settings
from tests.conftest import LEGEND_ROWS

if TYPE_CHECKING:
    from pathlib import Path

    from rehearsal.hub import FakeHub

SENTENCES = 200
LIMIT = 80  # the sentences of a run
ITEM_SIZE = 20  # the sentences of a work item
SHAPES = [f"polygons/shapes/train-0000{part}-of-00002.parquet" for part in range(2)]


def parquet(frame: pl.DataFrame) -> bytes:
    """The bytes of a Parquet file."""
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    return buffer.getvalue()


def sentences() -> pl.DataFrame:
    """Sentences all over Europe, one polygon each: the first half about land use, the others not."""
    drawn = random.Random(7)  # noqa: S311 (places of a test)
    numbers = range(SENTENCES)
    return pl.DataFrame(
        {
            "id": [f"s{i:04d}" for i in numbers],
            "text": [f"Salt marsh and dunes, sentence {i}." for i in numbers],
            "translation": ["original"] * SENTENCES,
            "polygon_ids": [[f"way/{i}"] for i in numbers],
            "region": ["france"] * SENTENCES,
            "lat": [drawn.uniform(38, 60) for _ in numbers],
            "lon": [drawn.uniform(-5, 25) for _ in numbers],
        }
    )


def decisions() -> pl.DataFrame:
    """A labelling round's land-use decisions."""
    rows = sentences()
    return rows.select(
        "id", decision=pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit("yes")).otherwise(pl.lit("no"))
    )


def vectors() -> pl.DataFrame:
    """The stored vector of every second sentence about land use: `knn-embed` makes the others."""
    texts = sentences()["text"].to_list()[::4]
    keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    made = np.stack([standins.vector(embedding.PROMPT + text, 1024) for text in texts])
    return pl.DataFrame({"text_sha256": keys}).with_columns(vector=pl.Series(made))


def publish(hub: FakeHub) -> None:
    """Publish the Corpus at the revisions the code pins, an empty results dataset and both models."""
    rows = sentences()
    codes = pl.Series([[[1101], [1000], [0]][i % 3] for i in range(SENTENCES)], dtype=pl.List(pl.Int64))
    polygons = rows.select(pl.col("polygon_ids").list.first().alias("polygon_id"))
    labels = polygons.with_columns(eunis_code=codes, eunis_shares=pl.lit([1.0], dtype=pl.List(pl.Float64)))
    files = {
        **{f"data/website/eng_Latn/train-{i:05d}-of-00016.parquet": parquet(rows[i::16]) for i in range(16)},
        "polygons/eunis/train-00000-of-00001.parquet": parquet(labels),
        **{path: parquet(decisions()) for path in settings.LABELLING_ROUNDS.values()},
    }
    hub.publish(settings.SOURCE_DATASET, files, tags=(settings.SOURCE_DATASET_REVISION,))
    files["embeddings/train-00000-of-00001.parquet"] = parquet(vectors())
    hub.publish(settings.SOURCE_DATASET, files, tags=(settings.EMBEDDINGS_REVISION,))
    hub.publish(settings.RESULTS_DATASET, {"README.md": b"# PAMPA Assessment\n"})
    hub.publish(settings.MODEL_ID, {"model.safetensors": b"Qwen"}, "model", tags=(settings.MODEL_REVISION,))
    hub.publish(
        embedding.MODEL_ID, {"model.safetensors": b"Harrier"}, "model", tags=(embedding.MODEL_REVISION,)
    )


def legend_csv() -> str:
    """EUNIS's legend, as Zenodo serves it."""
    return pl.DataFrame(LEGEND_ROWS, infer_schema_length=None).write_csv()


def publish_shapes(hub: FakeHub, tile: Path) -> str:
    """A Corpus of two files of small squares on one map tile, half trees and half water, and its commit."""
    size, west, north = 36_000, 3, 48
    with rasterio.open(
        tile, "w", driver="GTiff", width=size, height=size, count=1, dtype="uint8", nodata=0,
        crs="EPSG:4326", transform=from_origin(west, north, 3 / size, 3 / size), compress="deflate",
        tiled=True, sparse_ok=True,
    ) as raster:  # fmt: skip
        for column, code in ((0, 10), (256, 80)):
            window = Window.from_slices((0, 512), (column, column + 256))
            raster.write(np.full((512, 256), code, np.uint8), 1, window=window)
    files = {}
    for part, name in enumerate(SHAPES):
        lon, lat = west + 0.005 + 0.0214 * part, north - 0.02
        square = shapely.to_wkb(shapely.box(lon, lat, lon + 0.004, lat + 0.004))
        row = {"polygon_id": [f"way/{part}"], "lat": [lat], "lon": [lon], "geometry": [square]}
        files[name] = parquet(pl.DataFrame(row))
    return hub.publish(settings.SOURCE_DATASET, files)
