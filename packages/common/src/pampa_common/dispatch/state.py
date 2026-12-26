"""What a launcher remembers from one cycle, and from one launcher job, to the next: a small JSON file."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from pampa_common.dispatch.health import Health
from pampa_common.files import save_text

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_common.dispatch.oar import Job


@dataclass
class Tracked:
    """One of the launcher's jobs, as last seen. `role` is its cluster, or `prepare`."""

    id: int
    site: str
    role: str
    queue: str
    walltime_s: int
    submitted: float
    seen: float
    key: str = ""  # the work item it was submitted for
    progress: int = 0  # that item's progress at the time
    started: bool = False
    cancelled: bool = False

    @property
    def place(self) -> str:
        """The name of where it runs in the health record: `site/role`."""
        return f"{self.site}/{self.role}"

    def update(self, job: Job, now: float) -> None:
        """Take in what `oarstat` shows of it now."""
        self.seen = now
        self.started |= not job.waiting


@dataclass
class State:
    """The launcher's jobs, its health record, and the units done over the last hour (time, count)."""

    jobs: list[Tracked] = field(default_factory=list)
    health: Health = field(default_factory=Health)
    history: list[tuple[float, int]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> State:
        """Read the state file, or start empty."""
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            [Tracked(**job) for job in raw["jobs"]],
            Health(**raw["health"]),
            [(when, count) for when, count in raw["history"]],
        )

    def on(self, site: str) -> dict[int, Tracked]:
        """The jobs of a site, by their id."""
        return {job.id: job for job in self.jobs if job.site == site}

    def waiting(self) -> Counter[str]:
        """How many jobs wait, per place."""
        return Counter(job.place for job in self.jobs if not job.started)

    def busy_on(self, key: str) -> int:
        """How many jobs were submitted for a work item and not cancelled."""
        return sum(job.key == key and not job.cancelled for job in self.jobs)

    def save(self, path: Path) -> None:
        """Write the state file, whole or not at all."""
        path.parent.mkdir(parents=True, exist_ok=True)
        save_text(path, json.dumps(asdict(self), indent=1))
