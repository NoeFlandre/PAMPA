"""Remove photos from the dataset: each file that holds them is rewritten without their rows.

A file left with no rows is deleted, and a file without any dropped row is not touched. The cap drop uses it
for every file with photos above the cap (shards, packs, scores), the flags and the index parts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
from pampa_common import parquet
from pampa_common.log import counted, say

from pampa_photos import hub, layout, packs, shards
from pampa_photos.config import job_work
from pampa_photos.curate import cap
from pampa_photos.curate.polygons import POLYGONS_DIR
from pampa_photos.fetch.index import INDEX_PREFIX
from pampa_photos.schema import FLAGS_DIR

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from pampa_photos.hub import HubApi, HubFs

COMMIT_FILES = 1000
FOLDERS: tuple[str, ...] = (
    "data",
    f"captions/{layout.GEMMA}",
    f"captions/{layout.LFM}",
    f"caption_embeddings/{layout.GEMMA}",
    f"caption_embeddings/{layout.LFM}",
    "embeddings",
    "scores",
    POLYGONS_DIR,
)


def dropped_shards(dropped: Iterable[tuple[str, str, str]]) -> list[str]:
    """The shards that hold a dropped photo, from (platform, photo id, shard) rows, each once, in order."""
    return sorted({shard for _, _, shard in dropped})


def holding(files: Iterable[str], wanted: set[str]) -> list[str]:
    """The `files` (`<source>/<name>`) that may hold rows of the `wanted` shards.

    A shard's own file, a pack that covers one, or a file named after no shard (the scores: one per source).
    """
    return [
        file
        for file in files
        if packs.parse(file.rpartition("/")[2]) is None or not wanted.isdisjoint(packs.expand([file]))
    ]


def keep_rows(table: pa.Table, dropped: set[tuple[str, str]]) -> pa.Table:
    """The rows of a table whose (platform, photo id) is not dropped. The schema and its metadata are kept."""
    pairs = zip(table["platform"].to_pylist(), table["photo_id"].to_pylist(), strict=True)
    keep = [pair not in dropped for pair in pairs]
    return table.filter(pa.array(keep, pa.bool_()))


def _apply(
    path: str,
    table: pa.Table,
    dropped: set[tuple[str, str]],
    work: Path,
    *,
    adds: list[tuple[Path, str]],
    deletes: list[str],
    counts: dict[str, int],
) -> None:
    """Queue one file: rewritten without its dropped rows, deleted when none is left, or left alone."""
    kept = keep_rows(table, dropped)
    removed = table.num_rows - kept.num_rows
    if removed == 0:
        counts["unchanged"] += 1
        return
    counts["rows_dropped"] += removed
    if kept.num_rows == 0:
        deletes.append(path)
        counts["deleted"] += 1
        return
    local = work / path
    parquet.save(local, kept)
    adds.append((local, path))
    counts["rewritten"] += 1


def rewrite(
    api: HubApi,
    fs: HubFs,
    paths: Sequence[str],
    dropped: set[tuple[str, str]],
    work: Path,
    *,
    message: str = "Density cap: remove the photos above the cap",
) -> dict[str, int]:
    """Rewrite each file that holds a dropped photo without its rows, and delete the files left empty.

    Files are committed COMMIT_FILES at a time. Returns how many files were rewritten, deleted or left alone,
    and how many rows were dropped.
    """
    counts = {"rewritten": 0, "deleted": 0, "unchanged": 0, "rows_dropped": 0}
    adds: list[tuple[Path, str]] = []
    deletes: list[str] = []

    for path in counted(paths, "files checked"):
        _apply(path, hub.read_table(fs, path), dropped, work, adds=adds, deletes=deletes, counts=counts)
        if len(adds) + len(deletes) >= COMMIT_FILES:
            _flush(api, adds, deletes, message)
    _flush(api, adds, deletes, message)
    return counts


def _flush(api: HubApi, adds: list[tuple[Path, str]], deletes: list[str], message: str) -> None:
    """Commit the staged files and deletions, then free the local copies and empty both lists."""
    hub.commit(api, adds, deletes, message)
    for local, _ in adds:
        local.unlink()
    adds.clear()
    deletes.clear()


def _targets(
    api: HubApi, drops: Iterable[tuple[str, str, str]], *, part: tuple[int, int], only_index: bool
) -> list[str]:
    """The files of this part that may hold a dropped photo, or with --only-index the index and the flags.

    A file belongs to one part, so two parts never rewrite the same pack. The index is rewritten last, by its
    own run: until then every part selects the same photos.
    """
    if only_index:
        return [*hub.list_files(api, INDEX_PREFIX), *hub.list_files(api, f"{FLAGS_DIR}/")]
    wanted = set(dropped_shards(drops))
    return [
        path for folder in FOLDERS for path in _holding(api, folder, wanted) if shards.in_part(path, part)
    ]


def _holding(api: HubApi, folder: str, wanted: set[str]) -> list[str]:
    """The files of a folder of the dataset that may hold rows of the `wanted` shards."""
    found: list[str] = []
    for source in sorted({shard.partition("/")[0] for shard in wanted}):
        paths = hub.list_files(api, f"{folder}/{source}/")
        names = holding((path.removeprefix(f"{folder}/") for path in paths), wanted)
        found += [f"{folder}/{name}" for name in names]
    return found


def main(*, part: tuple[int, int] = (0, 1), only_index: bool = False) -> None:
    """Drop the photos above the cap: the files of one part, or with --only-index the index and flags.

    Run as `pampa-photos rewrite-cap --part K/N` for each part, then `--only-index` last.
    """
    api, fs = hub.connect()
    drops = cap.dropped_photos(api, fs)
    dropped = {(p, i) for p, i, _ in drops}
    paths = _targets(api, drops, part=part, only_index=only_index)
    work = job_work("rewrite")
    say({"files": len(paths)})
    say(rewrite(api, fs, paths, dropped, work))
