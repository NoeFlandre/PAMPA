"""Move the images whose license does not allow sharing them to the private repo.

A photo of a closed license ("All Rights Reserved", "Do not reuse", none: ``attribution.is_open`` is false)
keeps its public row, embedding, captions and scores; only its image moves. Each file that holds such images
is copied, those rows only, to the same path of the private repo (``hub.PRIVATE_REPO``), then rewritten in
the public repo with their ``image`` empty. A private commit always lands before the public one that empties
its images, so no image is lost; a file with no closed image left is skipped, so a run that stopped resumes.

Run `pampa-photos private --part K/N` for each part, then `pampa-photos private --check`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import polars as pl
from pampa_common import parquet
from pampa_common.log import counted, say

from pampa_photos import attribution, contracts, hub, reads, shards
from pampa_photos.config import job_work
from pampa_photos.fetch.index import INDEX_PREFIX
from pampa_photos.hub import PRIVATE_REPO

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    import pyarrow as pa

    from pampa_photos.hub import HubApi, HubFs

COMMIT_BYTES = hub.COMMIT_BYTES  # private bytes per commit pair
READ_BATCH = 2 * hub.READ_WORKERS  # files read at the same time
MESSAGE = "Move the images of photos whose license does not allow sharing them to the private repo"
KEY = ["platform", "photo_id"]


def split(table: pa.Table) -> tuple[pa.Table, pa.Table] | None:
    """The public table, with the closed images emptied, and the private one of those rows; None if none.

    Both keep the schema and its metadata (the Hub's Image feature).
    """
    closed = contracts.closed_images(table)
    if not closed.any():
        return None
    column = table.schema.get_field_index("image")
    field = table.schema.field(column)
    emptied = pl.DataFrame(table.select(["image"])).select(
        pl.when(pl.lit(closed)).then(None).otherwise(pl.col("image")).alias("image")
    )
    image = emptied.to_arrow()["image"].cast(field.type)
    return table.set_column(column, field, image), table.filter(closed.to_arrow())


def closed_rows(index: pa.Table) -> pl.DataFrame:
    """The stored photos of an index part whose license does not allow sharing them."""
    frame = pl.DataFrame(index).filter(pl.col("status") == "ok")
    licenses = frame["license"].unique().sort().to_list()
    return frame.filter(pl.col("license").is_in([raw for raw in licenses if not attribution.is_open(raw)]))


def targets(index: pl.DataFrame) -> list[str]:
    """The data shards that hold a stored photo of a closed license, each once, in order."""
    return [f"data/{shard}" for shard in sorted(closed_rows(index.to_arrow())["shard"].unique().to_list())]


def move(api: HubApi, fs: HubFs, closed_api: HubApi, paths: Sequence[str], work: Path) -> dict[str, int]:
    """Copy the closed images of each file to the private repo, then empty them in the public one.

    Returns how many files were moved or skipped (nothing left to move) and how many photos moved.
    """
    counts = {"moved": 0, "photos": 0, "skipped": 0}
    staged: list[tuple[Path, Path, str]] = []  # (private file, public file, repo path)
    for path, table in counted(_tables(fs, paths), "files checked", total=len(paths)):
        moved = _stage(table, path, work, staged)
        counts["moved" if moved else "skipped"] += 1
        counts["photos"] += moved
        if sum(local.stat().st_size for local, _, _ in staged) >= COMMIT_BYTES:
            _commit(api, closed_api, staged)
    _commit(api, closed_api, staged)
    return counts


def _tables(fs: HubFs, paths: Sequence[str]) -> Iterator[tuple[str, pa.Table]]:
    """Each path with its whole table, READ_BATCH files read at the same time."""
    for start in range(0, len(paths), READ_BATCH):
        batch = list(paths[start : start + READ_BATCH])
        yield from zip(batch, hub.each(batch, lambda p: hub.read_table(fs, p)), strict=True)


def _stage(table: pa.Table, path: str, work: Path, staged: list[tuple[Path, Path, str]]) -> int:
    """Write and stage the private and public files of one table; return how many photos it moves."""
    parts = split(table)
    if parts is None:
        return 0
    public, closed = parts
    staged.append(
        (
            parquet.save(work / "private" / path, closed, compression="zstd"),
            parquet.save(work / "public" / path, public, compression="zstd"),
            path,
        )
    )
    return cast("int", closed.num_rows)  # pragma: no mutate (types only)


def _commit(api: HubApi, closed_api: HubApi, staged: list[tuple[Path, Path, str]]) -> None:
    """Commit the private files, then the public ones, each to the pull request of its repo.

    Merge the private pull request first, so every image has its private copy before it leaves main.
    Free the local copies and empty `staged`.
    """
    if not staged:
        return
    hub.commit(closed_api, [(local, path) for local, _, path in staged], [], MESSAGE, repo=PRIVATE_REPO)
    hub.commit(api, [(local, path) for _, local, path in staged], [], MESSAGE)
    for private_file, public_file, _ in staged:
        private_file.unlink()
        public_file.unlink()
    staged.clear()


def check(fs: HubFs, closed_hub: HubFs, paths: Sequence[str]) -> dict[str, int]:
    """Compare the closed stored photos of the public files with the private repo, many files at once.

    ``missing`` are closed stored photos without a private copy, ``unexpected`` private rows that are not
    one, and ``public_closed_images`` the closed images still in the public files.
    """
    found = reads.each(list(paths), lambda path: _compare(fs, closed_hub, path), name="files compared")
    return {name: sum(counts[name] for counts in found) for name in COUNTS}


COUNTS = ("private_photos", "missing", "unexpected", "public_closed_images")


def _compare(fs: HubFs, closed_hub: HubFs, path: str) -> dict[str, int]:
    """The counts of `check` for one file."""
    public = hub.read_columns(fs, path, [*KEY, "license", "status", "image"])
    expected = closed_rows(public.drop_columns("image")).select(KEY)
    try:
        moved = pl.DataFrame(hub.read_columns(closed_hub, path, KEY, repo=PRIVATE_REPO))
    except FileNotFoundError:
        moved = expected.clear()
    return {
        "private_photos": moved.height,
        "missing": expected.join(moved, on=KEY, how="anti").height,
        "unexpected": moved.join(expected, on=KEY, how="anti").height,
        "public_closed_images": int(contracts.closed_images(public).sum()),
    }


def _closed_index(api: HubApi, fs: HubFs) -> pl.DataFrame:
    """The closed stored photos of the whole index, read a batch of parts at a time."""
    paths = hub.list_files(api, INDEX_PREFIX)
    columns = [*KEY, "license", "status", "shard"]
    found = [
        closed_rows(table)
        for start in counted(range(0, len(paths), READ_BATCH), "batches of index parts read")
        for table in hub.read_each(fs, paths[start : start + READ_BATCH], columns)
    ]
    return pl.concat(found)


def _paths(api: HubApi, fs: HubFs) -> list[str]:
    """The data shards of the closed photos: data/ is the only folder that holds images."""
    index = _closed_index(api, fs)
    say({"closed_photos": index.height, "by_platform": dict(index["platform"].value_counts().iter_rows())})
    return targets(index)


def main(*, part: tuple[int, int] = (0, 1), check_only: bool = False) -> None:
    """Move the closed images of one part of the files, or with `check_only` check every file."""
    api, fs = hub.connect()
    paths = _paths(api, fs)
    if check_only:
        say(check(fs, fs, paths))
        return
    mine = [path for path in paths if shards.in_part(path, part)]
    say({"files": len(mine)})
    say(move(api, fs, api, mine, job_work("private")))
