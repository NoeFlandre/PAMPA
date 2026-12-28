"""The shards a job works on: its part of a source, the shards with no output yet, and its time budget.

Several jobs share a source by parts (``pampa_common.cli.Part``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pampa_common import parquet
from pampa_common.log import say

from pampa_photos import hub, packs
from pampa_photos.hub import CommitBuffer, HubApi
from pampa_photos.schema import shard_number

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyarrow as pa


def in_part(name: str, part: tuple[int, int]) -> bool:
    """Whether the shard `name` belongs to part K of N: its number modulo N is K."""
    index, parts = part
    return shard_number(name) % parts == index


def todo(paths: list[str], done: set[str], part: tuple[int, int]) -> list[str]:
    """The shard paths of `part` that have no output file yet, in order."""
    return [p for p in paths if Path(p).name not in done and in_part(Path(p).name, part)]


@dataclass(frozen=True)
class Share:
    """The shards that one job takes: its part of them, for how long, and from which end.

    No new shard starts once `budget_minutes` have passed (None: no limit). With `reverse` the job starts from
    the last shard, so two jobs on one part meet in the middle.
    """

    part: tuple[int, int] = (0, 1)
    budget_minutes: float | None = None
    reverse: bool = False

    def deadline(self) -> float | None:
        """The monotonic time at which the budget ends when it starts now, or None for no budget."""
        return None if self.budget_minutes is None else time.monotonic() + self.budget_minutes * 60


WHOLE = Share()


@dataclass(frozen=True)
class Step:
    """Where a step reads and writes shards on the Hub, and how its commits and its log name them.

    `listing` is the folder of its inputs. `out_folder/<source>/` holds an output of the same name for each.
    The outputs are committed in batches of `commit_bytes` as `label`, and the log says `verb` of each shard.
    """

    listing: str
    out_folder: str
    label: str
    verb: str
    commit_bytes: int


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
    step: Step,
    build: Callable[[str], pa.Table],
    work: Path,
    *,
    share: Share = WHOLE,
) -> int:
    """Build the output of every shard of `share` that has none yet.

    A pack in the output folder covers its range of shards, and packs are never inputs. Each output is staged
    under work until its commit.

    `build` takes the repo path of a shard and returns its output table. Returns the shards built.
    """
    ends_at = share.deadline()
    done = _done_names(api, step.out_folder, source)
    buffer = CommitBuffer(api, step.label, limit=step.commit_bytes)
    pending = todo(_singles(api, step.listing), done, share.part)
    count = 0
    say(f"{source} shards: started, {len(pending):,} to do")
    for path in reversed(pending) if share.reverse else pending:
        if not budget_left(ends_at):
            break
        name = Path(path).name
        local = parquet.save(work / step.out_folder / source / name, build(path), compression="zstd")
        buffer.add(local, f"{step.out_folder}/{source}/{name}")
        count += 1
        say(f"{source} {name}: {step.verb} ({count} in this job)")
    buffer.flush()
    return count
