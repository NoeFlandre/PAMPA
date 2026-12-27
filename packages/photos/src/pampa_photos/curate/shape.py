"""The 360° check: which stored photos are equirectangular panoramas, kept in the `flags` table.

An equirectangular panorama is twice as wide as it is high, and it wraps around: its left edge and its right
edge show the same place. For each stored image at least MIN_WIDTH wide and within RATIO_TOLERANCE of 2:1,
`edge_score` is the difference between the two edge columns, divided by the typical difference between
neighbouring columns: low when the edges join.

One rule holds for every platform: a photo is a 360 (`is_360`) when it is 2:1 and its edge score is at most
the WRAP_QUANTILE quantile of the edge scores of the Mapillary 2:1 photos (REFERENCE), which are Mapillary's
360° captures. The threshold is computed again from the table at every write, so no photo is labelled by hand.

The table is one folder per platform, `flags/<source>/shards-AAAAA-BBBBB.parquet`, one row per stored photo
with a readable image (FLAGS_SCHEMA), each row with its photo shard in `shard`, written as in the index:
`<source>/shard-NNNNN.parquet`.
The location columns (see `location`) and `caption_similarity` (see `caption_similarity`) join the same rows:
`locate` and `compare_captions` compute them and write the table.

The sweep reads every stored shard that the table does not cover yet, so new fetches are included and a
rerun resumes where it stopped. It drops the rows of shards no longer on the Hub (resharded or removed), so
the table only names shards that exist, and it writes the table every CHECKPOINT_SHARDS shards, so a crash
loses little.
Nothing is committed when nothing changed.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos shape
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from pampa_common import clock, parquet
from pampa_common.log import counted, say
from PIL import Image

from pampa_photos import hub, packs, reads
from pampa_photos.caption import caption_similarity
from pampa_photos.config import work_root
from pampa_photos.curate import location
from pampa_photos.embed import images
from pampa_photos.schema import FLAGS_DIR

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from pampa_photos.hub import HubApi, HubFs
    from pampa_photos.schema import ImageFile

CHECKPOINT_SHARDS = 100
MIN_WIDTH = 400
RATIO_TOLERANCE = 0.02
SCORE_WIDTH = 1024
REFERENCE = "mapillary"
WRAP_QUANTILE = 0.98
PACK_ROWS = 1_000_000  # rows of one file of the table, a few MB
FLAGS_SCHEMA = pl.Schema(
    {
        "platform": pl.String,
        "photo_id": pl.String,
        "shard": pl.String,
        "width": pl.Int32,
        "height": pl.Int32,
        "edge_score": pl.Float64,
        "is_360": pl.Boolean,
        **location.COLUMNS,
        **caption_similarity.COLUMNS,
    }
)
_MEASURED = pl.Schema(list(FLAGS_SCHEMA.items())[: FLAGS_SCHEMA.names().index("is_360")])


def dimensions(image: bytes) -> tuple[int, int] | None:
    """Width and height from the image header, or None when the bytes are not a readable image."""
    try:
        # The header is enough, and quicker than embed.decode on millions of photos.
        # ast-grep-ignore: one-photo-reader
        return Image.open(io.BytesIO(image)).size
    except images.UNREADABLE:
        return None


def is_candidate(width: int, height: int) -> bool:
    """Wide enough, and twice as wide as high (within RATIO_TOLERANCE)."""
    return width >= MIN_WIDTH and abs(width / height - 2) <= RATIO_TOLERANCE


def edge_score(image: bytes) -> float | None:
    """Edge-column difference over the typical neighbour-column difference (see the module doc).

    None when the pixels cannot be decoded: such a photo is not a 360.
    """
    picture = images.readable(image)
    if picture is None:
        return None
    picture = picture.resize((SCORE_WIDTH, SCORE_WIDTH // 2), Image.Resampling.BILINEAR)
    pixels = np.asarray(picture, dtype=np.float32)
    edge = np.abs(pixels[:, 0] - pixels[:, -1]).mean()
    neighbours = np.abs(np.diff(pixels, axis=1)).mean()
    return float(edge / max(neighbours, 1e-6))


def _bytes(image: ImageFile | None) -> bytes | None:
    return None if image is None else image["bytes"]


def _measured(data: bytes | None) -> tuple[int, int, float | None] | None:
    """Width, height and edge score (None unless 2:1) of a photo, or None when it has no readable image."""
    if data is None:
        return None
    size = dimensions(data)
    if size is None:
        return None
    return (*size, edge_score(data) if is_candidate(*size) else None)


def check(table: pa.Table, shard: str) -> pl.DataFrame:
    """The measures of one shard: a row for every photo with a readable image; `is_360` is set by `decide`."""
    keys = zip(table["platform"].to_pylist(), table["photo_id"].to_pylist(), strict=True)
    measured = zip(keys, map(_measured, map(_bytes, table["image"].to_pylist())), strict=True)
    rows = [(*key, shard, *size) for key, size in measured if size is not None]
    return unset(pl.DataFrame(rows, schema=_MEASURED, orient="row"))


def unset(flags: pl.DataFrame) -> pl.DataFrame:
    """`flags` in FLAGS_SCHEMA, the checks it lacks set to null: a check not run is null, not false."""
    missing = [
        pl.lit(None, kind).alias(name) for name, kind in FLAGS_SCHEMA.items() if name not in flags.columns
    ]
    return flags.with_columns(missing).select(FLAGS_SCHEMA.names()).cast(dict(FLAGS_SCHEMA))


def wrap_max(flags: pl.DataFrame) -> float | None:
    """The edge-score threshold: the WRAP_QUANTILE quantile of the REFERENCE 2:1 photos (None without any)."""
    scores = flags.filter(pl.col("platform") == REFERENCE)["edge_score"].drop_nulls()
    return scores.quantile(WRAP_QUANTILE) if scores.len() else None


def decide(flags: pl.DataFrame) -> pl.DataFrame:
    """The table with `is_360` set on every row from the threshold of the whole table."""
    threshold = wrap_max(flags)
    within = (
        pl.lit(value=False) if threshold is None else (pl.col("edge_score") <= threshold).fill_null(False)
    )
    return flags.with_columns(is_360=within)


def read_flags(api: HubApi, fs: HubFs) -> pl.DataFrame:
    """The flags table on the Hub (empty before the first write)."""
    paths = hub.list_files(api, f"{FLAGS_DIR}/")
    if not paths:
        return pl.DataFrame(schema=FLAGS_SCHEMA)
    read = pl.concat(
        [pl.DataFrame(table) for table in reads.read_each(fs, paths, name="flags files read")],
        how="diagonal_relaxed",
    )
    # Up to v4.1.3 the table names its shards `data/<source>/...`, unlike every other table.
    return unset(read.with_columns(pl.col("shard").str.strip_prefix("data/")))


def pack(flags: pl.DataFrame, work: Path) -> list[tuple[Path, str]]:
    """Write the table as packs of whole shards, at most PACK_ROWS rows each unless one shard has more.

    Returns (local file, repo path) per pack: flags/<source>/shards-AAAAA-BBBBB.parquet.
    """
    return [
        (parquet.save(work / FLAGS_DIR / name, rows, compression="zstd"), f"{FLAGS_DIR}/{name}")
        for name, rows in packs.pack(flags.to_arrow(), PACK_ROWS)
    ]


def write(api: HubApi, flags: pl.DataFrame, work: Path) -> pl.DataFrame:
    """Decide `is_360`, commit the table as packs, and remove every other file of the table. Returns it."""
    decided = decide(flags)
    files = pack(decided, work / "flags")
    kept = {repo for _, repo in files}
    stale = [path for path in hub.list_files(api, f"{FLAGS_DIR}/") if path not in kept]
    hub.commit(api, files, stale, "flags")
    return decided


def _pending(flags: pl.DataFrame, shards: list[str]) -> list[str]:
    """The shards that the flags table does not cover yet."""
    seen = set(flags["shard"].unique().to_list())
    return [shard for shard in shards if shard not in seen]


def _checked(fs: HubFs, shards: list[str]) -> list[pl.DataFrame]:
    """The measures of each shard in `shards`, read in batches."""
    frames = []
    for start in counted(range(0, len(shards), hub.READ_BATCH), "batches of shards measured"):
        batch = shards[start : start + hub.READ_BATCH]
        frames.extend(
            check(table, shard)
            for table, shard in zip(hub.read_each(fs, [f"data/{s}" for s in batch]), batch, strict=True)
        )
    return frames


def _batches(pending: list[str], *, changed: bool) -> list[list[str]]:
    """The pending shards in batches of CHECKPOINT_SHARDS; one empty batch when only a write is due."""
    batches = [
        pending[start : start + CHECKPOINT_SHARDS] for start in range(0, len(pending), CHECKPOINT_SHARDS)
    ]
    return batches or ([[]] if changed else [])


def sweep(api: HubApi, fs: HubFs, work: Path) -> pl.DataFrame:
    """Measure every shard not yet in the flags table, drop the rows of shards gone, and write the table.

    Returns the full table, with `is_360` decided.
    """
    shards = [path.removeprefix("data/") for path in hub.list_shards(api)]
    read = read_flags(api, fs)
    flags = read.filter(pl.col("shard").is_in(shards))  # a resharded or removed shard leaves no stale rows
    for batch in _batches(_pending(flags, shards), changed=flags.height < read.height):
        flags = write(api, pl.concat([flags, *_checked(fs, batch)], how="vertical"), work)
    return decide(flags)


def with_found(flags: pl.DataFrame, found: pl.DataFrame) -> pl.DataFrame:
    """`flags` with the checks of `found` (KEYS, then checks) taken from it: null for a photo it lacks."""
    kept = flags.drop([name for name in found.columns if name not in location.KEYS])
    return unset(kept.join(found, on=location.KEYS, how="left"))


def locate() -> None:
    """Compute the location flags of every stored photo and write them into the table, with `is_360`."""
    api, fs = hub.connect()
    work = work_root()
    found = location.compute(work, clock.now())
    flags = write(api, with_found(read_flags(api, fs), found), work)
    counts = flags.select(pl.col(name).sum() for name, kind in location.COLUMNS.items() if kind == pl.Boolean)
    say(f"location: {counts.row(0, named=True)}")


def compare_captions() -> None:
    """Compute `caption_similarity` of every stored photo and write it into the table, with `is_360`."""
    api, fs = hub.connect()
    work = work_root()
    flags = write(api, with_found(read_flags(api, fs), caption_similarity.compute(work)), work)
    scored = flags["caption_similarity"]
    say(f"caption similarity: {scored.count():,} photos, mean {scored.mean()}")


def main() -> None:
    """Flag the 360 photos."""
    api, fs = hub.connect()
    flags = sweep(api, fs, work_root())
    say(f"flags: {int(flags['is_360'].sum()):,} photos are 360s, edge score at most {wrap_max(flags)}")
