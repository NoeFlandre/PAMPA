"""Columns of the Parquet files and the Hugging Face features that describe them."""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, TypedDict

import pyarrow as pa
from pampa_common.layout import code_commit, provenance

if TYPE_CHECKING:
    from collections.abc import Sequence

LANDSCAPE = "inaturalist"
SOURCES: tuple[str, ...] = ("mapillary", "flickr", LANDSCAPE)
# Sources of photo shards that only the caption and embedding steps know (the others skip them).
EXTRA_SOURCES: tuple[str, ...] = ("wikimedia", "iwildcam", "snapshotusa", "wildobs", "wildlife_insights")
ALL_SOURCES: tuple[str, ...] = (*SOURCES, *EXTRA_SOURCES)
VECTOR = "vector"  # the column of every vectors table, its name in all the PAMPA datasets
SHARD_IMAGE_BYTES = 40_000_000
MAX_FILE_BYTES = 50_000_000


def split_offsets(sizes: Sequence[int], budget: int) -> list[tuple[int, int]]:
    """(start, length) of consecutive pieces. An item joins a piece while the piece stays within `budget`.

    A new piece starts when the next item would overflow the budget. An item bigger than the budget is a piece
    of its own. The last piece may be short.
    """
    pieces: list[tuple[int, int]] = []
    start = total = 0
    for i, size in enumerate(sizes):
        if i > start and total + size > budget:
            pieces.append((start, i - start))
            start, total = i, 0
        total += size
    if start < len(sizes):
        pieces.append((start, len(sizes) - start))
    return pieces


_IMAGE = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])

COLUMNS: dict[str, tuple[pa.DataType, str | None]] = {
    "image": (_IMAGE, None),
    "platform": (pa.string(), "string"),
    "photo_id": (pa.string(), "string"),
    "status": (pa.string(), "string"),
    "url": (pa.string(), "string"),
    "fetch_url": (pa.string(), "string"),
    "bytes": (pa.int64(), "int64"),
    "lat": (pa.float64(), "float64"),
    "lon": (pa.float64(), "float64"),
    "captured_at": (pa.string(), "string"),
    "license": (pa.string(), "string"),
    "country": (pa.string(), "string"),
    "continent": (pa.string(), "string"),
}


class ImageFile(TypedDict):
    """The `image` of a row: the bytes of the photo, and the name of its file."""

    bytes: bytes | None
    path: str | None


class Link(TypedDict):
    """One photo to download: a row of the manifest."""

    platform: str
    photo_id: str
    url: str
    lat: float | None
    lon: float | None
    captured_at: str | None
    license: str | None
    country: str | None
    continent: str | None


class PhotoRow(Link):
    """One row of a shard, with the columns of `COLUMNS`: a link, and what its download gave."""

    image: ImageFile | None
    status: str
    fetch_url: str | None
    bytes: int | None


FEATURES: dict[str, dict[str, str]] = {
    name: {"_type": "Image"} if dtype is None else {"dtype": dtype, "_type": "Value"}
    for name, (_, dtype) in COLUMNS.items()
}

SCHEMA = pa.schema(
    [pa.field(name, arrow_type) for name, (arrow_type, _) in COLUMNS.items()],
    metadata={b"huggingface": json.dumps({"info": {"features": FEATURES}}).encode()},
)


def stamped(table: pa.Table, *, model: str, model_revision: str) -> pa.Table:
    """``table`` with the model, its revision and this code's commit in its footer, beside what it holds."""
    footer = provenance(model=model, model_revision=model_revision, code_commit=code_commit())
    return table.replace_schema_metadata({**(table.schema.metadata or {}), **footer})


def shard_name(number: int) -> str:
    """File name of a shard, e.g. 7 -> shard-00007.parquet."""
    return f"shard-{number:05d}.parquet"


FLAGS_DIR = "flags"  # the per-photo flags, packed by shard: flags/<source>/shards-AAAAA-BBBBB.parquet


def part_name(number: int) -> str:
    """File name of an index or embedding part, e.g. 3 -> part-00003.parquet."""
    return f"part-{number:05d}.parquet"


def shard_number(name: str) -> int:
    """The number of a shard or part file name or path: 42 for data/x/shard-00042.parquet."""
    return int(PurePosixPath(name).stem.rsplit("-", 1)[1])
