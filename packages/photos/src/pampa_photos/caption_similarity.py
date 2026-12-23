"""How alike the two captions of each photo are: the cosine of their Harrier embeddings, a `flags` column.

`caption_similarity` is the cosine between the Gemma and the LFM caption embeddings of a photo (both
`caption_embeddings` configs, L2-normalised). It is a number, with no threshold: 1 when both captions say the
same, about 0.73 for the captions of two random photos of one platform. A low value often means that one
captioner saw a photograph where the other saw a map, a chart or a text graphic. Null for a photo without both
captions.

The two models pack their shards into files differently (`shards-AAAAA-BBBBB.parquet`), so each Gemma file is
paired with the LFM files whose shard range overlaps its own: one file at a time, never a whole platform, in
memory.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos caption-similarity  (`shape.compare_captions`)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from pampa_photos import hub, layout
from pampa_photos.embed import normalise
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

KEYS = ["platform", "photo_id"]
FOLDER = "caption_embeddings"
COLUMNS = pl.Schema({"caption_similarity": pl.Float32})
_SCHEMA = pl.Schema({"platform": pl.String, "photo_id": pl.String, **COLUMNS})


def _unit(embeddings: pl.Series) -> np.ndarray:
    return normalise(embeddings.to_numpy().astype(np.float32))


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


def _span(name: str) -> tuple[int, int]:
    first, last = name.removeprefix("shards-").removesuffix(".parquet").split("-")
    return int(first), int(last)


def overlapping(name: str, others: list[str]) -> list[str]:
    """The names in `others` whose shard range meets that of `name` (all `shards-AAAAA-BBBBB.parquet`)."""
    first, last = _span(name)
    return [other for other in others if _span(other)[0] <= last and _span(other)[1] >= first]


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
    frames = [similarity(gemma, lfm) for gemma, lfm in file_pairs(folder)]
    return pl.concat([pl.DataFrame(schema=_SCHEMA), *frames])


def download(work: Path, revision: hub.Revision) -> Path:  # pragma: no cover
    """A local copy of both caption embedding folders at `revision`, as `caption_embeddings/`."""
    folders = [f"{FOLDER}/{model}" for model in layout.CAPTION_MODELS]
    return hub.download_folders(folders, work / "caption-similarity-hub", revision) / FOLDER


def compute(work: Path) -> pl.DataFrame:  # pragma: no cover
    """`similarity` of every photo, from one download of both caption embedding folders."""
    return read(download(work, hub.head()))
