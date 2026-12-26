"""The work folder of one site: a queue kept as files in the site's home, shared by the workers of the site.

An item is a file name, or `<group>/<file name>`, the same for the work and for its result. Under the root:

  queue/<item>               waiting for a worker of this site
  claimed/<job>/<item>       taken by the worker of OAR job <job> (one atomic rename from the queue)
  outbox/<item>              its result, ready to collect (written aside, then renamed)
  stats/<job>                how many items the worker of <job> finished
  crashes/<item>             when it crashed a worker: one time per line
  READY                      the version of the environment the site is prepared for, if the project has one

The launcher fills the queue, gives the items of ended jobs back to it, and collects the outbox. An item has
one worker at a time: a rename succeeds once. An item that crashed MAX_CRASHES workers is given up: nobody
takes it again until the launcher forgets its crashes, at the end of the run.

Standard library only: the launcher runs this file on the frontends with their own Python (`Grid.folder`).
"""

from __future__ import annotations

import json  # noqa: F401 (the line `Grid.folder` adds prints JSON)
import random
import time
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

MAX_PARTS = 2  # <group>/<file name>
MAX_CRASHES = 3
CLAIM_WINDOW = 32  # a worker picks at random among this many queued items, so workers rarely collide


def check(item: str) -> str:
    """The item itself, if it is a plain relative name of one or two parts, or ValueError otherwise."""
    parts = item.split("/")
    if len(parts) > MAX_PARTS or any(not part or part.startswith(".") for part in parts):
        raise ValueError(f"bad item {item!r}")
    return item


def _items(folder: Path) -> list[str]:
    """The items under `folder`, sorted, without the hidden files."""
    found = (path.relative_to(folder) for path in folder.rglob("*") if not path.is_dir())
    return sorted(path.as_posix() for path in found if not path.name.startswith("."))


def _folders(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else []


def _count(path: Path) -> int:
    text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    return int(text) if text.isdigit() else 0


def _queued_at(path: Path) -> int | None:
    """When an item was queued, None when a worker has just taken it."""
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


class WorkSite:
    """The work folder `root` of one site."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _queued(self, item: str) -> Path:
        return self.root / "queue" / check(item)

    def _claim_path(self, job: str, item: str) -> Path:
        return self.root / "claimed" / job / check(item)

    def outbox_file(self, item: str) -> Path:
        """The outbox path of an item."""
        return self.root / "outbox" / check(item)

    def _crash_file(self, item: str) -> Path:
        return self.root / "crashes" / check(item)

    def _crashes(self, item: str) -> int:
        """How many workers an item crashed on this site."""
        path = self._crash_file(item)
        return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0

    def enqueue(self, items: Iterable[str]) -> None:
        """Add items to the queue."""
        for item in items:
            path = self._queued(item)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def dequeue(self, items: Iterable[str]) -> None:
        """Take items out of the queue. Those a worker has just claimed stay with it."""
        for item in items:
            self._queued(item).unlink(missing_ok=True)

    def _line(self) -> list[str]:
        """The queued items, the first queued first."""
        dated = ((_queued_at(self._queued(item)), item) for item in _items(self.root / "queue"))
        return [item for _, item in sorted(pair for pair in dated if pair[0] is not None)]

    def _oldest(self, crashes: int) -> list[str]:
        """The CLAIM_WINDOW items queued first (the launcher queues them in the order they should run).

        Those with more than this many crashes are left out.
        """
        return list(islice((item for item in self._line() if self._crashes(item) <= crashes), CLAIM_WINDOW))

    def claim(
        self, job: str, rng: random.Random | None = None, *, crashes: int = MAX_CRASHES - 1
    ) -> str | None:
        """One queued item with at most this many `crashes` for the worker of `job`, or None without any."""
        candidates = self._oldest(crashes)
        (rng or random.Random()).shuffle(candidates)  # noqa: S311 (spreads workers, no secret)
        for item in candidates:
            target = self._claim_path(job, item)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._queued(item).rename(target)
            except FileNotFoundError:
                continue
            return item
        return None

    def claims(self, job: str) -> Iterator[str]:
        """Claim items one after the other, for a worker that does several at once.

        An item that crashed a worker before comes alone. If it crashes this one too, no other item is blamed.
        """
        item = self.claim(job)
        while item is not None:
            yield item
            item = None if self._crashes(item) else self.claim(job, crashes=0)

    def release(self, job: str, item: str) -> None:
        """Give a claimed item back to the queue."""
        self._queued(item).parent.mkdir(parents=True, exist_ok=True)
        self._claim_path(job, item).rename(self._queued(item))

    def complete(self, job: str, item: str, write: Callable[[Path], object]) -> None:
        """Write the result of a claimed item with `write(path)`, then drop the claim.

        The file appears in the outbox whole or not at all: it is written under a hidden name, then renamed.
        """
        final = self.outbox_file(item)
        final.parent.mkdir(parents=True, exist_ok=True)
        # The launcher sees no hidden file. This file imports no other of the package. An item has one worker.
        # ast-grep-ignore: one-temporary-name
        part = final.with_name(f".{final.name}.{job}.part")
        try:
            write(part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.replace(final)
        self._claim_path(job, item).unlink(missing_ok=True)
        stats = self.root / "stats" / job
        stats.parent.mkdir(parents=True, exist_ok=True)
        # Only its worker writes it, and an empty count reads as 0.
        # ast-grep-ignore: whole-files
        stats.write_text(str(_count(stats) + 1), encoding="utf-8")

    def give_back(self, job: str) -> None:
        """Queue again the items claimed by `job`, except those whose result is in the outbox."""
        for item in _items(self.root / "claimed" / job):
            if self.outbox_file(item).exists():
                self._claim_path(job, item).unlink()
            else:
                self.release(job, item)
        _remove_tree(self.root / "claimed" / job)

    def crashed(self, job: str) -> None:
        """Note that the worker of `job` crashed on the items it still holds, and queue them again."""
        for item in _items(self.root / "claimed" / job):
            path = self._crash_file(item)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as crashes:
                crashes.write(f"{time.time():.0f}\n")
        self.give_back(job)

    def forget_crashes(self, items: Iterable[str]) -> None:
        """Forget the crashes of items, so that they are tried again."""
        for item in items:
            self._crash_file(item).unlink(missing_ok=True)

    def reclaim(self, live: Iterable[str]) -> None:
        """Give the items claimed by jobs not in `live` back to the queue."""
        for job in _folders(self.root / "claimed"):
            if job.name not in set(live):
                self.give_back(job.name)

    def remove_outbox(self, items: Iterable[str]) -> None:
        """Remove results from the outbox."""
        for item in items:
            self.outbox_file(item).unlink(missing_ok=True)

    def _ready(self) -> str | None:
        ready = self.root / "READY"
        return ready.read_text(encoding="utf-8").strip() if ready.exists() else None

    def snapshot(self) -> dict[str, Any]:
        """The queue, the claims, the outbox, the workers' counts and the crashes, as JSON-ready data."""
        stats = self.root / "stats"
        return {
            "queue": _items(self.root / "queue"),
            "claimed": {job.name: items for job in _folders(self.root / "claimed") if (items := _items(job))},
            "outbox": _items(self.root / "outbox"),
            "stats": {name: _count(stats / name) for name in _items(stats)},
            "crashes": {item: self._crashes(item) for item in _items(self.root / "crashes")},
            "ready": self._ready(),
        }


def _remove_tree(folder: Path) -> None:
    """Remove a folder of empty folders (a job's claims once its items are gone), if it is there."""
    for sub in sorted(folder.rglob("*"), reverse=True):
        sub.rmdir()
    if folder.exists():
        folder.rmdir()


def run(root: str, command: str, items: list[str]) -> dict[str, Any]:
    """Run one of the launcher's commands on the work folder `root`. Only `snapshot` answers."""
    site = WorkSite(Path(root))
    if command == "snapshot":
        return site.snapshot()
    moves = {
        "enqueue": site.enqueue,
        "dequeue": site.dequeue,
        "reclaim": site.reclaim,
        "remove-outbox": site.remove_outbox,
        "forget-crashes": site.forget_crashes,
    }
    moves[command](items)
    return {}
