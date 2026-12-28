"""How alike the two captions of each photo are: the cosine of their Harrier embeddings, a `flags` column.

`caption_similarity` is the cosine between the Gemma and the LFM caption embeddings of a photo (both
`caption_embeddings` configs, L2-normalised). It is a number, with no threshold: 1 when both captions say the
same, about 0.73 for the captions of two random photos of one platform. A low value often means that one
captioner saw a photograph where the other saw a map, a chart or a text graphic. Null for a photo without both
captions.

The two models pack their shards into files differently (`packs`), and new shards are not packed yet. So each
Gemma file is paired with the LFM files that share a shard with it: one file at a time in memory, never a
whole platform.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos caption-similarity  (`shape.compare_captions`)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from pampa_common.log import counted
from pampa_common.vectors import unit_rows

from pampa_photos import hub, layout, packs
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

KEYS = ["platform", "photo_id"]
FOLDER = "caption_embeddings"
COLUMNS = pl.Schema({"caption_similarity": pl.Float32})
_SCHEMA = pl.Schema({"platform": pl.String, "photo_id": pl.String, **COLUMNS})


def _unit(embeddings: pl.Series) -> np.ndarray:
    return unit_rows(embeddings.to_numpy().astype(np.float32))


def joined(gemma: pl.DataFrame, lfm: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """The photos with an embedding (`VECTOR`) in both frames, in Gemma's order: KEYS, both unit vectors."""
    pairs = gemma.select(*KEYS, VECTOR).join(
        lfm.select(*KEYS, pl.col(VECTOR).alias("other")), on=KEYS, how="inner", maintain_order="left"
    )
    return pairs.select(KEYS), _unit(pairs[VECTOR]), _unit(pairs["other"])


def cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Row-wise cosine of two arrays of unit vectors."""
    return np.einsum("ij,ij->i", left, right)


def similarity(gemma: pl.DataFrame, lfm: pl.DataFrame) -> pl.DataFrame:
    """KEYS and `caption_similarity` of each photo with an embedding in both frames."""
    keys, left, right = joined(gemma, lfm)
    return keys.with_columns(caption_similarity=pl.Series(cosine(left, right))).cast(dict(_SCHEMA))


def overlapping(name: str, others: list[str]) -> list[str]:
    """The names in `others` that cover a shard `name` covers: packs, or the file of one shard."""
    covered = packs.done_names([name])
    return [other for other in others if not covered.isdisjoint(packs.done_names([other]))]


def _source_pairs(gemma: Path, lfm: Path) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Each Gemma file of one platform folder, with the LFM files that overlap it (if any)."""
    lfm_names = sorted(path.name for path in lfm.glob("*.parquet"))
    for path in sorted(gemma.glob("*.parquet")):
        others = [pl.read_parquet(lfm / name) for name in overlapping(path.name, lfm_names)]
        if others:
            yield pl.read_parquet(path), pl.concat(others)


def file_pairs(folder: Path) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Each Gemma file of a local copy of `caption_embeddings/`, with the LFM files that overlap it.

    Platforms, then files, in name order: a fixed order, so a seeded draw over them is reproducible.
    """
    for source in sorted(path.name for path in (folder / layout.GEMMA).glob("*")):
        yield from _source_pairs(folder / layout.GEMMA / source, folder / layout.LFM / source)


def read(folder: Path) -> pl.DataFrame:
    """`similarity` of every photo of a local copy of `caption_embeddings/`, one Gemma file at a time."""
    frames = [similarity(gemma, lfm) for gemma, lfm in counted(file_pairs(folder), "caption files compared")]
    return pl.concat([pl.DataFrame(schema=_SCHEMA), *frames])


def download(work: Path, revision: hub.Revision) -> Path:
    """A local copy of both caption embedding folders at `revision`, as `caption_embeddings/`."""
    folders = [f"{FOLDER}/{model}" for model in layout.CAPTION_MODELS]
    return hub.download_folders(folders, work / "caption-similarity-hub", revision) / FOLDER


def compute(work: Path) -> pl.DataFrame:
    """`similarity` of every photo, from one download of both caption embedding folders."""
    return read(download(work, hub.head()))
