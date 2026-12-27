"""The shards a job works on: its part of a source, the shards with no output yet, and its time budget.

Several jobs share a source by parts: part K/N takes the shards whose number is K modulo N.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from pampa_common.log import say

from pampa_photos import hub, packs
from pampa_photos.hub import CommitBuffer, HubApi

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyarrow as pa


class Part(NamedTuple):
    """Part K of N of the shards: those whose number is K modulo N."""

    index: int
    count: int


def parse_part(text: str) -> Part:
    """'K/N' as Part(K, N), with 0 <= K < N; a ValueError otherwise."""
    index, _, parts = text.partition("/")
    if not (parts.isdigit() and index.isdigit() and int(index) < int(parts) and int(parts) > 0):
        raise ValueError(f"expected K/N with 0 <= K < N, got {text!r}")
    return Part(int(index), int(parts))


def number(name: str) -> int:
    """The number of a shard or part file name: 42 for data/x/shard-00042.parquet."""
    return int(Path(name).stem.rsplit("-", 1)[1])


def in_part(name: str, part: tuple[int, int]) -> bool:
    """Whether the shard `name` belongs to part K of N: its number modulo N is K."""
    index, parts = part
    return number(name) % parts == index


def todo(paths: list[str], done: set[str], part: tuple[int, int]) -> list[str]:
    """The shard paths of `part` that have no output file yet, in order."""
    return [p for p in paths if Path(p).name not in done and in_part(Path(p).name, part)]


def deadline(budget_s: float | None) -> float | None:
    """The monotonic time at which the budget ends, or None for no budget."""
    return None if budget_s is None else time.monotonic() + budget_s


def budget_left(deadline: float | None) -> bool:
    """Whether a new shard may start: always when there is no deadline."""
    return deadline is None or time.monotonic() < deadline


def _done_names(api: HubApi, out_folder: str, source: str) -> set[str]:
    """The single file names that the outputs of a source cover: a pack covers its range."""
    return packs.done_names(hub.list_files(api, f"{out_folder}/{source}/"))


def _singles(api: HubApi, listing: str) -> list[str]:
    """The single-shard files of a Hub folder: packs are never inputs."""
    return [path for path in hub.list_files(api, listing) if packs.is_single(path)]


def run_shards(
    api: HubApi,
    source: str,
    *,
    build: Callable[[str], pa.Table],
    listing: str,
    out_folder: str,
    work: Path,
    label: str,
    verb: str,
    commit_bytes: int,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
    reverse: bool = False,
) -> int:
    """Build the output of every shard of `listing` in `part` that has none yet.

    `listing` is a Hub folder; a shard has its output when `out_folder/<source>/` holds a file for it (a
    pack there covers its range; packs in `listing` are never inputs). Each output is staged under work
    and committed in batches of `commit_bytes`.

    `build` takes the repo path of a shard and returns its output table.
    No new shard starts once the budget is spent. Returns the shards built.
    """
    ends_at = deadline(budget_s)
    done = _done_names(api, out_folder, source)
    buffer = CommitBuffer(api, label, limit=commit_bytes)
    pending = todo(_singles(api, listing), done, part)
    count = 0
    for path in reversed(pending) if reverse else pending:
        if not budget_left(ends_at):
            break
        name = Path(path).name
        local = hub.stage(build(path), work, f"{out_folder}/{source}", name)
        buffer.add(local, f"{out_folder}/{source}/{name}")
        count += 1
        say(f"{source} {name}: {verb} ({count} in this job)")
    buffer.flush()
    return count
