"""The launcher of the caption workers: keeps them running on Grid'5000 until every shard has its caption.

It runs in an Abaca CPU job (scripts/g5k/dispatch.sh), never on a frontend. What it does each cycle is in
`pampa_common.dispatch` (`feed` for the plan). This module gives it the work (the shards without a caption),
the workers' command and pools, and the place of the results: the launcher is the only process that writes to
the Hub. It commits the collected captions at most every PUBLISH_S seconds, COMMIT_FILES files per commit, far
within the Hub's 128 commits per hour. The captions go to one pull request, PHOTOS_PR. A trial runs a few
named shards, published or not, and keeps their captions in a folder: it writes nothing to the Hub.

  python -m pampa_photos dispatch --site nancy --budget-minutes 700 --stage /tmp/stage --code-commit abc
"""

from __future__ import annotations

import hashlib
import math
import shutil
from collections import Counter
from datetime import timedelta
from typing import TYPE_CHECKING

from pampa_common.dispatch.feed import Feeder, Project
from pampa_common.dispatch.grid import Grid, GridError
from pampa_common.dispatch.launcher import Launcher
from pampa_common.dispatch.relay import STATE_DIR
from pampa_common.files import replacing
from pampa_common.log import say

from pampa_photos import hub, packs
from pampa_photos.g5k import models
from pampa_photos.g5k.pools import LIMITS, POOLS

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pampa_photos.g5k.models import Profile
    from pampa_photos.hub import HubApi

NAME = "pampa-photos"
PUBLISH_S = 600
COMMIT_FILES = 1000
WALLTIME = timedelta(hours=4)
WORKER_MARGIN_MIN = 20  # a worker starts no shard in the last minutes of its walltime
ITEM_GB = 0.003  # a shard's result: at most 1.2 MB in the published captions and embeddings
PREPARE_GB = 20.0  # the virtualenv and the model files of one captioner
CODE = "pampa"  # the checkout of this package in each home
ROOT = "pampa-work"
LOGS = "pampa-logs/PAMPA-Photos"  # every PAMPA package logs under ~/pampa-logs/<name>
WORKER_SCRIPT = "pampa/scripts/g5k/caption_worker.sh"


def to_hub(api: HubApi, folder: str, stage: Path) -> Callable[[list[str]], None]:
    """What commits collected captions to `folder` of the dataset."""

    def send(items: list[str]) -> None:
        adds = [(stage / item, f"{folder}/{item}") for item in items]
        hub.commit(api, adds, [], f"Captions: {len(items)} shards")

    return send


def to_folder(folder: Path, stage: Path) -> Callable[[list[str]], None]:
    """What copies collected captions to a local folder."""

    def send(items: list[str]) -> None:
        for item in items:
            (folder / item).parent.mkdir(parents=True, exist_ok=True)
            with replacing(folder / item) as part:
                shutil.copyfile(stage / item, part)

    return send


class CaptionStore:
    """The captions of a run. They wait in `stage` until `send` brings them to their final place."""

    def __init__(
        self, grid: Grid, send: Callable[[list[str]], None], finished: set[str], stage: Path
    ) -> None:
        self.grid, self.send, self.finished, self.stage = grid, send, finished, stage
        self._staged: dict[str, set[str]] = {}  # the sites whose outbox has each caption file
        self._published = math.inf  # the first outbox starts the clock

    def collect(self, site: str, outbox: list[str], now: float) -> None:
        """Copy the new captions of a site, and publish the copies when it is time."""
        self._clear(site, sorted(self.finished.intersection(outbox)))  # a removal that failed before
        self._pull(site, [item for item in outbox if self._is_new(site, item)])
        self._published = min(self._published, now)
        if now - self._published >= PUBLISH_S:
            self.close()
            self._published = now

    def close(self) -> None:
        """Publish the collected captions, COMMIT_FILES at once, and clear them from their outboxes."""
        items = sorted(self._staged)
        for start in range(0, len(items), COMMIT_FILES):
            self._publish(items[start : start + COMMIT_FILES])

    def _is_new(self, site: str, item: str) -> bool:
        return item not in self.finished and site not in self._staged.get(item, ())

    def _pull(self, site: str, new: list[str]) -> None:
        if not new:
            return
        try:
            self.stage.mkdir(parents=True, exist_ok=True)
            self.grid.pull(site, f"{ROOT}/outbox", self.stage)
        except GridError as error:
            say(f"{site}: outbox not copied: {error}")
            return
        for item in new:
            self._staged.setdefault(item, set()).add(site)

    def _publish(self, chunk: list[str]) -> None:
        self.send(chunk)
        self.finished |= set(chunk)
        say(f"published {len(chunk)} caption shards")
        copied: dict[str, list[str]] = {}
        for item in chunk:
            (self.stage / item).unlink()
            for site in self._staged.pop(item):
                copied.setdefault(site, []).append(item)
        for site, items in copied.items():
            self._clear(site, items)

    def _clear(self, site: str, items: list[str]) -> None:
        if not items:
            return
        try:
            self.grid.folder(site, ROOT, "remove-outbox", items)
        except GridError as error:
            say(f"{site}: outbox not cleared: {error}")


def work_items(api: HubApi, profile: Profile) -> list[str]:
    """The Hub paths of the work items of a profile: photo shards, or the caption shards it embeds."""
    if profile.items == "data":
        return hub.list_shards(api)
    return [path for path in hub.list_files(api, f"{profile.items}/") if packs.is_single(path)]


def order(paths: Sequence[str], finished: set[str], prefix: str = "data/") -> list[str]:
    """The items (`<source>/<shard>`) under `prefix` not finished yet.

    The sources with the fewest left come first.
    """
    items = [path.removeprefix(prefix) for path in paths]
    left = [item for item in items if item not in finished]
    count = Counter(item.split("/")[0] for item in left)
    return sorted(left, key=lambda item: (count[item.split("/")[0]], item.split("/")[0]))


def fingerprint(code_dir: Path, profile: Profile) -> str:
    """The version of the caption environment: a hash of the files it is built from."""
    digest = hashlib.sha256()
    for name in profile.env_files:
        digest.update((code_dir / name).read_bytes())
    return digest.hexdigest()[:16]


def project(profile: Profile, version: str, code_commit: str) -> Project:
    """The workers of a profile, and the job that prepares a site for them."""

    def worker(minutes: int) -> str:
        return f"bash {WORKER_SCRIPT} {minutes - WORKER_MARGIN_MIN} {code_commit} {profile.name}"

    return Project(
        name=NAME,
        root=ROOT,
        logs=LOGS,
        pools=POOLS,
        limits=LIMITS,
        walltime=WALLTIME,
        worker=worker,
        prepare=f"bash {profile.prepare} {version} {profile.name}",
        version=version,
        prepare_gb=PREPARE_GB,
        item_gb=ITEM_GB,
    )


def push_code(grid: Grid, code_dir: Path, own: str) -> None:
    """Copy the code to every site but `own`. A silent site gets it from the next launcher job."""
    for site in sorted({pool.site for pool in POOLS} - {own}):
        try:
            grid.push_code(site, code_dir, CODE)
        except GridError as error:
            say(f"{site}: code not copied: {error}")


def whole_run(grid: Grid, profile: Profile, stage: Path) -> tuple[list[str], CaptionStore]:
    """Every shard with no caption on the Hub, and the store that publishes theirs."""
    api, _ = hub.connect()
    published = packs.expand(hub.list_files(api, f"{profile.folder}/"))
    finished = {path.removeprefix(f"{profile.folder}/") for path in published}
    items = order(work_items(api, profile), finished, prefix=f"{profile.items}/")
    return items, CaptionStore(grid, to_hub(api, profile.folder, stage), finished, stage)


def trial_run(grid: Grid, names: Sequence[str], folder: Path, stage: Path) -> tuple[list[str], CaptionStore]:
    """The shards `names` with no caption in `folder`, and the store that keeps theirs there."""
    finished = {name for name in names if (folder / name).exists()}
    items = [name for name in names if name not in finished]
    return items, CaptionStore(grid, to_folder(folder, stage), finished, stage)


def main(
    *,
    site: str,
    budget_minutes: float,
    stage: Path,
    model: str,
    poll_seconds: float,
    code_dir: Path,
    home: Path,
    code_commit: str,
    trial: str = "",
) -> int:
    """Run the workers of a captioner or of its embeddings. The exit status is the one `relay` reads."""
    grid = Grid()
    profile = models.PROFILES[model]
    if trial:
        items, store = trial_run(grid, trial.split(), home / ROOT / "trial" / model, stage)
    else:
        items, store = whole_run(grid, profile, stage)
    push_code(grid, code_dir, own=site)
    launcher = Launcher(
        NAME,
        [pool.site for pool in POOLS],
        Feeder(
            project(profile, fingerprint(code_dir, profile), code_commit),
            items,
            store,
        ),
        grid,
        state_file=home / STATE_DIR / f"{NAME}.json",
        status_file=home / STATE_DIR / f"{NAME}.status.json",
    )
    return launcher.run(budget_s=budget_minutes * 60, poll_s=poll_seconds)
