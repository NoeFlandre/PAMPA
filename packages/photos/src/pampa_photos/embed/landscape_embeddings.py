"""Copy the SigLIP2 embeddings of the stored iNaturalist photos from NoeFlandre/inat-landscape-filtering.

The source embeds each photo with the same model as embed (google/siglip2-base-patch16-224), from its 240 px
image, stored as float16 and not scaled to unit length, read at the pinned UPSTREAM_REVISION. The copy keeps
one row per stored photo of the landscape subset (status ok in the index), scaled to unit length, in the same
packs as the other platforms:
embeddings/inaturalist/shards-AAAAA-BBBBB.parquet, float16, with the photo's data shard in `shard`.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos landscape-embeddings
Reads the index from the Hub, then replaces every file of embeddings/inaturalist/ in one commit.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, TYPE_CHECKING, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import parquet
from pampa_common.log import counted, say
from pampa_common.vectors import unit_rows, vector_column

from pampa_photos import hub, packs
from pampa_photos.config import work_root
from pampa_photos.embed.images import DIM, SCHEMA
from pampa_photos.fetch.index import INDEX_PREFIX
from pampa_photos.fetch.landscape import UPSTREAM, UPSTREAM_REVISION, upstream_file
from pampa_photos.layout import LANDSCAPE
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from pampa_photos.hub import HubApi

SOURCE_PREFIX = "embeddings/siglip2-base-patch16-224/small/"
OUT_PREFIX = f"embeddings/{LANDSCAPE}/"
PACK_ROWS = 26_000  # rows of one pack: about 37 MB, as the packs of the other platforms
PACK_SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field(VECTOR, pa.list_(pa.float16(), DIM)),
        pa.field("shard", pa.string()),
    ],
    metadata=SCHEMA.metadata,
)


def float_rows(column: pa.ChunkedArray, rows: list[int], dim: int = DIM) -> np.ndarray:
    """The embeddings at `rows` as float32 (one row of `dim` values each), in the order of `rows`."""
    if not rows:
        return np.zeros((0, dim), dtype=np.float32)
    matrix = column.combine_chunks().values.to_numpy(zero_copy_only=False).reshape(-1, dim)
    return matrix[rows].astype(np.float32)


def stored_photos(index: pl.DataFrame) -> dict[int, str]:
    """The data shard of each stored iNaturalist photo, by its id as the source writes it (an integer)."""
    stored = index.filter((pl.col("platform") == LANDSCAPE) & (pl.col("status") == "ok"))
    return dict(zip(stored["photo_id"].cast(pl.Int64).to_list(), stored["shard"].to_list(), strict=True))


def copy_source_file(table: pa.Table, remaining: set[int]) -> tuple[list[int], np.ndarray]:
    """(photo ids, normalised float16 rows) of the photos of one source file still `remaining`.

    Each photo is taken once: it is removed from `remaining`, so a second row of the same photo is skipped.
    """
    rows, copied = [], []
    for row, photo in enumerate(table["photo_id"].to_pylist()):
        if photo in remaining:
            remaining.discard(photo)
            rows.append(row)
            copied.append(photo)
    return copied, unit_rows(float_rows(table[VECTOR], rows)).astype(np.float16)


def copy_files(
    paths: Iterable[str], open_file: Callable[[str], IO[bytes]], remaining: set[int]
) -> tuple[list[int], np.ndarray]:
    """(photo ids, rows) of the wanted photos of each source file, in order, until none are left."""
    ids: list[int] = []
    chunks = [np.zeros((0, DIM), dtype=np.float16)]
    for path in paths:
        if not remaining:
            break
        with open_file(path) as handle:
            photo_ids = pq.read_table(handle, columns=["photo_id"])["photo_id"].to_pylist()
        if remaining.isdisjoint(photo_ids):
            continue
        with open_file(path) as handle:
            copied, vectors = copy_source_file(pq.read_table(handle, columns=["photo_id", VECTOR]), remaining)
        ids += copied
        chunks.append(vectors)
        say(f"{Path(path).name}: {len(copied)} copied, {len(remaining)} left")
    return ids, np.concatenate(chunks)


def embedding_table(ids: list[int], vectors: np.ndarray, shard_of: dict[int, str]) -> pa.Table:
    """The copied rows in PACK_SCHEMA, each with the data shard of its photo."""
    embedding = vector_column(vectors)
    columns = {
        "platform": [LANDSCAPE] * len(ids),
        "photo_id": [str(photo) for photo in ids],
        VECTOR: embedding,
        "shard": [shard_of[photo] for photo in ids],
    }
    return pa.table(columns, schema=PACK_SCHEMA)


def packed(ids: list[int], vectors: np.ndarray, shard_of: dict[int, str]) -> Iterator[tuple[str, pa.Table]]:
    """(`inaturalist/shards-AAAAA-BBBBB.parquet`, rows in PACK_SCHEMA) of each pack of the copied rows.

    The packs are cut on the photo ids and shards alone, so only one pack of embeddings is built at a time.
    """
    keys = pa.table(
        {"photo_id": [str(p) for p in ids], "shard": [shard_of[p] for p in ids], "row": range(len(ids))}
    )
    for name, part in packs.pack(keys, PACK_ROWS):
        rows = part["row"].to_numpy()
        yield name, embedding_table([ids[r] for r in rows], vectors[rows], shard_of)


def run(
    api: HubApi,
    shard_of: dict[int, str],
    source_paths: list[str],
    *,
    open_file: Callable[[str], IO[bytes]],
    work: Path,
) -> int:
    """Copy the embeddings of the photos of `shard_of` as packs that replace the folder. Returns the rows.

    The new packs and the deletion of every other file of the folder go in ONE commit.
    """
    ids, vectors = copy_files(source_paths, open_file, set(shard_of))
    files = counted(packed(ids, vectors, shard_of), "packs written")
    adds = [
        (
            parquet.save(work / OUT_PREFIX / name.removeprefix(f"{LANDSCAPE}/"), rows, compression="zstd"),
            f"embeddings/{name}",
        )
        for name, rows in files
    ]
    kept = {repo for _, repo in adds}
    stale = [path for path in hub.list_files(api, OUT_PREFIX) if path not in kept]
    hub.commit(api, adds, stale, "Embeddings of the stored iNaturalist photos")
    return len(ids)


def main() -> None:
    """Command line: copy the embeddings of the stored iNaturalist photos."""
    api, fs = hub.connect()
    columns = ["platform", "photo_id", "status", "shard"]
    index = pl.concat(pl.DataFrame(t) for t in hub.read_each(fs, hub.list_files(api, INDEX_PREFIX), columns))
    files = sorted(
        f
        for f in api.list_repo_files(UPSTREAM, repo_type="dataset", revision=UPSTREAM_REVISION)
        if f.startswith(SOURCE_PREFIX)
    )

    def open_file(path: str) -> IO[bytes]:
        opened = fs.open(upstream_file(path), "rb")
        return cast("IO[bytes]", opened)  # pragma: no mutate (types only)

    copied = run(api, stored_photos(index), files, open_file=open_file, work=work_root())
    say(f"landscape embeddings: {copied} copied")
