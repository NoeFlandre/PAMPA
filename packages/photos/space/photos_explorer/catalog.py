"""The photos of the sample, as the Space reads them.

The folder holds what `python -m pampa_photos explorer assemble` writes: `photos.parquet` (one row per
photo, in H3 cell order), `thumbs.parquet` (a WebP thumbnail per photo, same order), `vectors-<model>.npy`
(the caption embeddings, same order) and `meta.json` (the dataset revision). A photo is known by its row.
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from PIL import Image

if TYPE_CHECKING:
    from pathlib import Path

MODELS = ("gemma4", "lfm3_vl")  # the caption models, by their aliases in the dataset


class Catalog:
    """Every photo of the sample, its thumbnail and its caption embeddings, held in memory."""

    def __init__(self, folder: Path) -> None:
        self.photos = pl.read_parquet(folder / "photos.parquet")
        self.thumbs = pq.read_table(folder / "thumbs.parquet", columns=["thumb"], memory_map=True)["thumb"]
        self.vectors = {m: np.load(folder / f"vectors-{m}.npy").astype(np.float32) for m in MODELS}
        self.revision: str = json.loads((folder / "meta.json").read_text())["revision"]
        sizes = {len(self.thumbs), *(len(v) for v in self.vectors.values())}
        if sizes != {self.photos.height}:
            raise ValueError(f"{folder}: {self.photos.height} photos, but thumbnails and vectors of {sizes}")
        # How much the two captions of a photo say the same thing: the cosine of their embeddings.
        self.agreement = np.einsum("ij,ij->i", *(self.vectors[m] for m in MODELS))

    def __len__(self) -> int:
        return self.photos.height

    def thumb(self, index: int) -> bytes:
        """The WebP thumbnail of a photo (its longest side is at most 384 pixels)."""
        return self.thumbs[index].as_py()

    def image(self, index: int) -> Image.Image:
        """The thumbnail of a photo, opened."""
        with Image.open(io.BytesIO(self.thumb(index))) as image:
            image.load()
            return image

    def density(self) -> list[tuple[str, int]]:
        """How many photos each H3 cell holds, for the map."""
        return list(self.photos.group_by("cell").len().iter_rows())

    def points(self, indices: list[int]) -> list[list[float]]:
        """[lon, lat, index] of each photo, for the map."""
        rows = self.photos[indices]
        return [[lon, lat, i] for lon, lat, i in zip(rows["lon"], rows["lat"], indices, strict=True)]

    def random(self, k: int, rng: np.random.Generator) -> list[int]:
        """`k` different photos drawn at random."""
        return rng.choice(len(self), size=k, replace=False).tolist()
