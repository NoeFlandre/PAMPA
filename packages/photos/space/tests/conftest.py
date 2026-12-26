"""A small sample folder, written as `pampa-photos explorer assemble` writes it."""

from __future__ import annotations

import base64
import gzip
import io
import json
from typing import TYPE_CHECKING

import h3
import numpy as np
import polars as pl
import pytest
from PIL import Image

from photos_explorer import ui
from photos_explorer.corpus import Corpus

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

# Paris, Paris, Sydney, and a photo near the date line.
LATS = [48.85, 48.86, -33.86, 0.0]
LONS = [2.35, 2.36, 151.2, 179.9]
RESOLUTIONS = (2, 3, 4, 5, 6)
# The fixture's counts stand for the whole dataset: each photo counts this many times.
SCALE = 10


def webp(colour: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 6), colour).save(out, "WEBP")
    return out.getvalue()


def cell_of(lat: float, lon: float, resolution: int) -> str:
    return h3.latlng_to_cell(lat, lon, resolution)


def write_sample(folder: Path, n: int = 4) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    photos = pl.DataFrame(
        {
            "platform": ["flickr", "mapillary", "inaturalist", "wikimedia"][:n],
            "photo_id": [str(i) for i in range(n)],
            "lat": LATS[:n],
            "lon": LONS[:n],
            "license_name": ["CC BY 2.0", "CC BY-SA 4.0", "CC BY-NC", "CC BY-SA 3.0"][:n],
            "license_url": ["https://creativecommons.org/licenses/by/2.0/"] * n,
            "cell": [cell_of(a, b, 4) for a, b in zip(LATS[:n], LONS[:n], strict=True)],
            **{
                f"cell_r{r}": [cell_of(a, b, r) for a, b in zip(LATS[:n], LONS[:n], strict=True)]
                for r in RESOLUTIONS
                if r != 4
            },
            "page": [f"https://example.org/{i}" for i in range(n)],
            "credit": [
                "Author on Flickr",
                "© Mapillary contributors",
                "Author on iNaturalist",
                "A <b>, via X",
            ][:n],
            "caption_gemma4": ["A river. Trees.", "A street.", "A beach at dawn.", "A castle <script>."][:n],
            "caption_lfm3_vl": ["Water and trees on the banks.", "A road.", "Sand and sea.", "Stone walls."][
                :n
            ],
            "score_landscape": [0.5, 0.01, 0.9, None][:n],
        }
    )
    photos.write_parquet(folder / "photos.parquet")
    thumbs = [webp((i * 60, 100, 200)) for i in range(n)]
    photos.select("platform", "photo_id").with_columns(thumb=pl.Series(thumbs)).write_parquet(
        folder / "thumbs.parquet"
    )
    eye = np.eye(n, 4, dtype=np.float16)
    np.save(folder / "vectors-gemma4.npy", eye)
    np.save(folder / "vectors-lfm3_vl.npy", eye[[0, 2, 1, 3][:n]])
    meta = {"dataset": "NoeFlandre/PAMPA-Photos", "revision": "abc", "planned": n, "photos": n}
    (folder / "meta.json").write_text(json.dumps(meta | {"platforms": {"flickr": 1}}))
    write_counts_and_means(folder, photos, eye + eye[[0, 2, 1, 3][:n]])
    return folder


def write_counts_and_means(folder: Path, photos: pl.DataFrame, vectors: np.ndarray) -> None:
    """The fixture's counts and full-data means, per resolution, cell and platform, scaled to stand for the
    dataset, as `explorer counts` and `explorer means` write them."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    rows = []
    for r in RESOLUTIONS:
        column = "cell" if r == 4 else f"cell_r{r}"
        groups = photos.with_row_index("row").group_by(column, "platform", maintain_order=True)
        for (cell, platform), group in groups:
            rows.append((r, cell, platform, group.height * SCALE, unit[group["row"].to_list()].mean(axis=0)))
    write_means(folder, rows)


def write_means(folder: Path, rows: list[tuple]) -> None:
    """``counts.parquet`` and ``means.parquet`` from rows of (resolution, cell, platform, photos, vector)."""
    means = pl.DataFrame(
        [(r, c, p, n, np.asarray(v, dtype=np.float32).tolist()) for r, c, p, n, v in rows],
        schema=MEANS_SCHEMA,
        orient="row",
    )
    means.write_parquet(folder / "means.parquet")
    means.drop("vector").write_parquet(folder / "counts.parquet")


MEANS_SCHEMA = {
    "resolution": pl.UInt8,
    "cell": pl.String,
    "platform": pl.String,
    "photos": pl.Int64,
    "vector": pl.List(pl.Float32),
}


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    return write_sample(tmp_path / "data")


@pytest.fixture
def everywhere(sample: Path) -> tuple[ModuleType, ui.Explorer]:
    """The page's module and its events, for the robot visitor: the sample has cells of every size."""
    vectors = np.eye(4, dtype=np.float32)
    return ui, ui.Explorer(Corpus(sample), lambda query: vectors[len(query) % 4], np.random.default_rng(0))


def drawn(explorer: ui.Explorer, world: str) -> list[list]:
    """The cells the page draws for the map's state ``world``, asked for and unpacked as its script does."""
    return json.loads(gzip.decompress(base64.b64decode(explorer.cells(json.loads(world)))))
