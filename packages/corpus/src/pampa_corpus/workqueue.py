"""Work shards in a bucket, shared by GPU jobs on any number of nodes.

A job claims a shard (a ``claims/`` file named with its start time), uploads its result under ``results/``,
then deletes the work shard and its claim, which frees their storage at once. A claim older than
``CLAIM_S`` belongs to a job that died, and its shard is taken again. A job that died between its upload
and its deletions leaves both, with the result: the next job deletes them
(``Worker.sweep``), so that no shard stays in the queue forever.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.files import replacing
from pampa_common.log import say

from pampa_corpus.bucket import Bucket

CLAIM_S = 75 * 60  # longer than a one-hour job


def shard_name(path: str) -> str:
    """``work/fra_Latn/00003.parquet`` -> ``fra_Latn/00003``."""
    return path.removeprefix("work/").removesuffix(".parquet")


def claims(paths: list[str], now: float) -> set[str]:
    """Shards claimed less than ``CLAIM_S`` ago (claim files ``claims/<shard>.<start time>``)."""
    live = set()
    for path in paths:
        shard, _, started = path.removeprefix("claims/").rpartition(".")
        if now - int(started) < CLAIM_S:
            live.add(shard)
    return live


def choose(work: list[str], taken: set[str], offset: int) -> str | None:
    """A shard not ``taken`` (claimed or done), starting ``offset`` into the list so that jobs spread out."""
    free = [shard_name(p) for p in work if shard_name(p) not in taken]
    return free[offset % len(free)] if free else None


def drain[T](
    take: Callable[[], T | None],
    process: Callable[[T, float], None],
    budget_s: float,
    clock: Callable[[], float] = time.time,
) -> int:
    """Run ``process(item, start time)`` on each item ``take`` gives, within ``budget_s``.

    Starts an item only while one as long as the longest so far still fits in the budget; stops when ``take``
    gives None. Returns how many were processed.
    """
    start, longest, done = clock(), 0.0, 0
    while clock() - start + longest < budget_s:
        item = take()
        if item is None:
            break
        began = clock()
        process(item, began)
        longest, done = max(longest, clock() - began), done + 1
    return done


def pending(bucket: Bucket, key: str, memory_gb: int, *, fp16_ok: bool = True) -> str:
    """The GPU dispatcher's work item of a job: the work shards left and the results done.

    Results only grow, so they measure progress; planning may still add work shards. ``fp16_ok`` False keeps
    the job on GPUs with bfloat16, the dtype of the stored vectors.
    """
    item = {
        "key": key,
        "memory_gb": memory_gb,
        "remaining": len(bucket.files("work/")),
        "fp16_ok": fp16_ok,  # float16 where the GPU has it, else float32 (see ``embedding.torch_dtype``)
        "done": len(bucket.files("results/")),
    }
    return json.dumps([item])


@dataclass
class Worker:
    """Claims work shards from the bucket, transforms them and uploads the results."""

    bucket: Bucket
    transform: Callable[[pl.DataFrame], pl.DataFrame | pa.Table]  # a work shard -> its result
    scratch: Path
    offset: int
    budget_s: float
    clock: Callable[[], float] = time.time
    folder: str = ""  # only the shards under work/<folder>

    def _done(self) -> set[str]:
        """The shards with a result."""
        results = self.bucket.files(f"results/{self.folder}")
        return {shard_name(path.replace("results/", "work/", 1)) for path in results}

    def next_shard(self) -> str | None:
        """A shard neither claimed nor done, or None."""
        claimed = claims(self.bucket.files(f"claims/{self.folder}"), self.clock())
        return choose(self.bucket.files(f"work/{self.folder}"), claimed | self._done(), self.offset)

    def sweep(self) -> None:
        """Delete what jobs that died left: their claims, and the work shards that have a result."""
        claimed, now = self.bucket.files(f"claims/{self.folder}"), self.clock()
        dead = [path for path in claimed if not claims([path], now)]
        finished = self._done() - claims(claimed, now)
        work = [path for path in self.bucket.files(f"work/{self.folder}") if shard_name(path) in finished]
        self.bucket.delete([*dead, *work])

    def run(self) -> int:
        """Process shards while time allows; returns how many were done."""
        self.sweep()
        return drain(self.next_shard, self.process, self.budget_s, self.clock)

    def process(self, shard: str, began: float) -> None:
        """Claim ``shard``, transform it and upload its result."""
        started = int(began)
        claim = f"claims/{shard}.{started}"
        self.bucket.put([(b"", claim)])
        local = self.scratch / "work.parquet"
        self.bucket.get([(f"work/{shard}.parquet", local)])
        result = self.scratch / "result.parquet"
        made = self.transform(pl.read_parquet(local))
        table = made.to_arrow() if isinstance(made, pl.DataFrame) else made
        with replacing(result) as part:
            pq.write_table(table, part, compression="zstd")  # pragma: no mutate (ZSTD is the same codec)
        self.bucket.put([(result, f"results/{shard}.parquet")])
        self.bucket.delete([f"work/{shard}.parquet", claim])
        seconds = self.clock() - started
        say(f"{shard}: {table.num_rows} texts in {seconds:.0f} s")
