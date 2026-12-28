"""The launcher of a labelling run: keeps GPU workers on Grid'5000 until every sentence has its answer.

It runs in an Abaca CPU job of the home site (scripts/g5k/dispatch.sh), one launcher per run root. What it
does each cycle is in ``pampa_common.dispatch`` (``feed`` for the plan). This module gives it the work
(the items of the run), the workers' command and clusters, and the place of the results, the root's folder
``results``.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl
from pampa_common.dispatch.feed import Feeder, Limits, Project
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.launcher import Launcher
from pampa_common.dispatch.policy import Pool
from pampa_common.dispatch.relay import STATE_DIR
from pampa_common.log import say

from pampa_assessment import settings
from pampa_assessment.answer.worker import item_name

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_common.dispatch.feed import Shelf
    from pampa_common.dispatch.grid import Grid

LOGS = "pampa-logs/PAMPA-Assessment"  # every PAMPA package logs under ~/pampa-logs/<name>
WALLTIME = timedelta(hours=3)
ITEM_GB = 0.001  # the answers to 250 sentences: 0.2 MB on average in the largest published run

# The Abaca clusters that accept this account's jobs (the others answer "only besteffort") with bfloat16
# (Ampere or newer) and room for the 18 GB model: at least 40 GB, except Grenoble's 24 GB L4 (vercors16),
# where the engine fits fewer sequences. Not graffiti (RTX 2080 Ti), grue (T4) nor grele (torch fails there).
# The sites take turns: the first workers go one per cluster, in this order.
POOLS = (
    Pool("nancy", "granite", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("grenoble", "vercors17", "L40S", 45, "abaca"),
    Pool("rennes", "abacus25", "A40", 45, "abaca"),
    Pool("sophia", "musa", "H100 NVL", 94, "abaca"),
    Pool("nancy", "gres", "L40S", 45, "abaca"),
    Pool("grenoble", "vercors16", "L4", 24, "abaca"),
    Pool("rennes", "abacus4", "A40", 45, "abaca"),
    Pool("sophia", "esterel41", "L40", 45, "abaca"),
    Pool("nancy", "gruss", "A40", 45, "abaca"),
    Pool("nancy", "grat", "A100-SXM4-40GB", 40, "abaca"),
)


class FolderStore:
    """The answers in the folder ``results`` of the home site. The outboxes keep their copy."""

    def __init__(self, grid: Grid, root: str, results: Path) -> None:
        self.grid, self.root, self.results = grid, root, results
        self.results.mkdir(parents=True, exist_ok=True)
        self.finished: set[str] = self._collected()

    def _collected(self) -> set[str]:
        return {path.name for path in self.results.glob("item-*.parquet")}

    def collect(self, site: str, outbox: list[str], now: float) -> None:  # noqa: ARG002 (`Store`)
        """Copy the new answers of a site."""
        if self.finished.issuperset(outbox):
            return
        try:
            self.grid.pull(site, f"{self.root}/outbox", self.results)
        except GridError as error:
            say(f"{site}: outbox not copied: {error}")
        self.finished |= self._collected()

    def close(self) -> None:
        """Do nothing: a copied answer is already in its final place."""


def project(name: str, root: str) -> Project:
    """Return the workers of the run whose folder is ``root`` in every home."""

    def worker(minutes: int) -> str:
        return f"GR_ROOT={root} bash {root}/code/scripts/g5k/worker.sh {minutes}"

    return Project(
        name=name,
        root=root,
        logs=LOGS,
        pools=POOLS,
        limits=Limits(),
        walltime=WALLTIME,
        item_gb=ITEM_GB,
        worker=worker,
    )


def launcher(name: str, root: Path, grid: Grid, home: Path) -> Launcher[Shelf]:
    """Return the launcher ``name`` of the run in ``root``, a folder of ``home``: the items of its order."""
    folder = str(root.relative_to(home))
    sentences = pl.read_parquet(root / "order.parquet", columns=["position"]).height
    items = [item_name(index) for index in range(math.ceil(sentences / settings.ITEM_SIZE))]
    store = FolderStore(grid, folder, root / "results")
    return Launcher(
        name,
        [pool.site for pool in POOLS],
        Feeder(project(name, folder), items, store),
        grid,
        state_file=home / STATE_DIR / f"{name}.json",
        status_file=home / STATE_DIR / f"{name}.status.json",
    )
