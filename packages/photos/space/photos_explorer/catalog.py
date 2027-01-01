"""The photos of the sample, as the Space reads them.

The folder holds what `python -m pampa_photos explorer assemble` writes: `photos.parquet` (one row per
photo, in H3 cell order), `thumbs.parquet` (a WebP thumbnail per photo, same order), `vectors-<model>.npy`
(the caption embeddings, same order) and `meta.json` (the dataset revision). A photo is known by its row.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pyarrow.parquet as pq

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

    def thumb(self, index: int) -> bytes:
        """The WebP thumbnail of a photo (its longest side is at most 384 pixels)."""
        return self.thumbs[index].as_py()
