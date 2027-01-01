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
CHUNK = 16_384  # photos whose vectors are read and normalised at once


def unit(vectors: np.ndarray) -> np.ndarray:
    """``vectors``, each row divided by its length."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _interleaved(files: list[np.ndarray]) -> np.ndarray:
    """The unit float32 rows of ``files``, which are of one shape: row i of the first, then of the next.

    The vectors are most of the Space's memory. They are read from the disk ``CHUNK`` rows at a time into the
    one array that stays, so that no second copy of them is ever held.
    """
    rows, dims = files[0].shape
    vectors = np.empty((rows * len(files), dims), dtype=np.float32)
    for start in range(0, rows, CHUNK):
        for place, file in enumerate(files):
            part = unit(file[start : start + CHUNK].astype(np.float32))
            first = start * len(files) + place
            vectors[first : first + len(part) * len(files) : len(files)] = part
    return vectors


class Catalog:
    """Every photo of the sample, its thumbnail and its caption vectors, held in memory."""

    def __init__(self, folder: Path) -> None:
        self.photos = pl.read_parquet(folder / "photos.parquet")
        self.thumbs = pq.read_table(folder / "thumbs.parquet", columns=["thumb"], memory_map=True)["thumb"]
        self.revision: str = json.loads((folder / "meta.json").read_text())["revision"]
        files = [np.load(folder / f"vectors-{model}.npy", mmap_mode="r") for model in MODELS]
        sizes = {len(self.thumbs), *(len(file) for file in files)}
        if sizes != {self.photos.height}:
            raise ValueError(f"{folder}: {self.photos.height} photos, but thumbnails and vectors of {sizes}")
        # Row 2*i is photo i's Gemma caption, row 2*i+1 its LFM caption.
        self.captions = _interleaved(files)

    def thumb(self, index: int) -> bytes:
        """The WebP thumbnail of a photo (its longest side is at most 384 pixels)."""
        return self.thumbs[index].as_py()
